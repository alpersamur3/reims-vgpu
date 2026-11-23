//! The library's `log` logger: silent by default, stderr with `REIMS_VGPU_LOG`, or the host's
//! hook.
//!
//! The library writes its lines through the `log` crate's macros, each under its module's path as
//! its target (`reims_vgpu_core::fifo::thread`). Where they go:
//!
//! - a host that installed its own `log` logger gets them there, filtered as it filters;
//! - otherwise nowhere, unless `REIMS_VGPU_LOG` is set or the host gave a hook ([`set_hook`]).
//!   Then [`init`] or [`set_hook`] installs this module's logger, once per process, and each line
//!   goes to the hook if there is one, and to stderr otherwise, as
//!   `reims-vgpu <LEVEL> <target>: <message>`.
//!
//! `REIMS_VGPU_LOG` is a level (`off`, `error`, `warn`, `info`, `debug` or `trace`), optionally
//! followed by `,target=level` pairs: `warn,reims_vgpu_core::fifo=debug` ([`Filter::parse`]).
//! When it is set, its filter decides which lines are written, to the hook too; when it isn't,
//! the hook's own level does.
//!
//! `REIMS_VGPU_LOG_LINES` ([`LINES_VAR`]) bounds the lines that only a pair lets through, those
//! above the filter's lone level (`rest`): a positive decimal integer is the most of them
//! written. After that many one closing line (info level, target of this module) says the
//! per-target levels end there, and from then on each target is written up to the lower of its
//! level and the lone level: a pair that lowers a target stays lowered, none gets louder, and
//! `log`'s global level falls with it, so that the ended lines' arguments are no longer evaluated.
//! Lines at or below the lone level are never counted and never end: warnings, errors and the
//! rest go on. Unset, empty, `0` or not a number, there is no limit and nothing is counted.
//!
//! Which lines are written, and whether a line's arguments are evaluated, are diagnostics: a line
//! evaluates its arguments only when a logger takes it, so no argument has an effect. A value a
//! line shows that has one (a read of guest memory, a question to Metal) is read before the line,
//! whether or not it is written.

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use log::{Level, LevelFilter, Log, Metadata, Record};

use crate::sync::Mutex;

/// The environment variable that turns the stderr logger on, and holds its filter.
pub const ENV_VAR: &str = "REIMS_VGPU_LOG";

/// The environment variable that bounds the lines only a pair of `REIMS_VGPU_LOG` lets through.
pub const LINES_VAR: &str = "REIMS_VGPU_LOG_LINES";

/// The target of the line that ends the budget's lines: this module's.
const CLOSING_TARGET: &str = module_path!();

/// A host's receiver of lines: a line's level, target and message, on the thread that writes
/// the line.
pub type Hook = Box<dyn Fn(Level, &str, &str) + Send + Sync>;

/// A hook as the logger keeps it: its level, and the hook, shared with the lines being written.
type HookEntry = (LevelFilter, Arc<dyn Fn(Level, &str, &str) + Send + Sync>);

/// The level each target is written up to: a level per target prefix, and one for the rest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    rest: LevelFilter,
    targets: Vec<(String, LevelFilter)>,
}

impl Filter {
    /// Every target up to `level`.
    pub fn all(level: LevelFilter) -> Filter {
        Filter {
            rest: level,
            targets: Vec::new(),
        }
    }

    /// `spec`, read as `REIMS_VGPU_LOG` is: comma-separated entries, each a level (case aside)
    /// or `target=level`.
    ///
    /// - A lone level covers every target no pair names; without one, those are `off`.
    /// - A pair covers its target and the targets below it at a `::`: `reims_vgpu` covers
    ///   `reims_vgpu::fifo`. The longest covering target decides, and among equal ones the
    ///   last.
    /// - An entry that is neither is ignored.
    pub fn parse(spec: &str) -> Filter {
        let mut filter = Filter::all(LevelFilter::Off);
        for entry in spec.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            match entry.split_once('=') {
                Some((target, level)) => {
                    if let Ok(level) = level.trim().parse() {
                        filter.targets.push((target.trim().to_owned(), level));
                    }
                }
                None => {
                    if let Ok(level) = entry.parse() {
                        filter.rest = level;
                    }
                }
            }
        }
        filter
    }

    /// The level lines of `target` are written up to.
    pub fn level(&self, target: &str) -> LevelFilter {
        self.targets
            .iter()
            .filter(|(prefix, _)| covers(prefix, target))
            .max_by_key(|(prefix, _)| prefix.len())
            .map_or(self.rest, |(_, level)| *level)
    }

    /// The most verbose level any target is written up to.
    pub fn max(&self) -> LevelFilter {
        self.targets
            .iter()
            .map(|(_, level)| *level)
            .fold(self.rest, Ord::max)
    }
}

/// Whether the filter's `prefix` covers `target`: it is `target`, or `target`'s path above a `::`.
fn covers(prefix: &str, target: &str) -> bool {
    target
        .strip_prefix(prefix)
        .is_some_and(|below| below.is_empty() || below.starts_with("::"))
}

/// `REIMS_VGPU_LOG_LINES`'s value as a budget: the positive decimal integer it holds; `None`, no
/// limit, for an unset or empty value, `0`, or anything that is not such a number.
pub fn parse_line_budget(value: Option<&str>) -> Option<u64> {
    value?.trim().parse::<u64>().ok().filter(|&lines| lines > 0)
}

/// What a line that only a pair lets through gets (`Budget::turn`).
#[derive(Debug, PartialEq, Eq)]
enum Turn {
    /// The line is written.
    Deliver,
    /// The budget's lines are all written: this request writes the closing line in its place
    /// (the budget is the number of lines the levels ended after).
    Close(u64),
    /// The levels have ended: nothing is written.
    Ended,
}

/// The budget of `REIMS_VGPU_LOG_LINES` and the lines asked of it. With no limit nothing is
/// counted.
struct Budget {
    /// The limit, read from the environment on first use.
    limit: OnceLock<Option<u64>>,
    asked: AtomicU64,
}

impl Budget {
    /// A budget that reads `REIMS_VGPU_LOG_LINES` on first use.
    const fn new() -> Budget {
        Budget {
            limit: OnceLock::new(),
            asked: AtomicU64::new(0),
        }
    }

    fn limit(&self) -> Option<u64> {
        *self
            .limit
            .get_or_init(|| parse_line_budget(std::env::var(LINES_VAR).ok().as_deref()))
    }

    /// Count a line asked of the budget and say what it gets: the first `limit` are written, the
    /// next is the closing line (in its place), the rest nothing. Counted in one atomic, so
    /// threads asking together get distinct turns.
    fn turn(&self) -> Turn {
        let Some(limit) = self.limit() else {
            return Turn::Deliver;
        };
        match self.asked.fetch_add(1, Ordering::Relaxed) {
            asked if asked < limit => Turn::Deliver,
            asked if asked == limit => Turn::Close(limit),
            _ => Turn::Ended,
        }
    }

    /// Whether the closing line has been asked for: the per-target levels are over.
    fn ended(&self) -> bool {
        self.limit()
            .is_some_and(|limit| self.asked.load(Ordering::Relaxed) > limit)
    }
}

/// The closing line's message for a budget of `lines` lines.
fn closing_message(lines: u64) -> String {
    format!("the per-target levels end here after {lines} lines ({LINES_VAR})")
}

/// A line as stderr shows it, with its newline.
pub fn stderr_line(level: Level, target: &str, message: &str) -> String {
    format!("reims-vgpu {level} {target}: {message}\n")
}

/// The logger: the environment's filter, the host's hook, and stderr.
struct Logger {
    /// `REIMS_VGPU_LOG`'s filter, read on first use; `None` if it is not set.
    env: OnceLock<Option<Filter>>,
    hook: Mutex<Option<HookEntry>>,
    /// `REIMS_VGPU_LOG_LINES`: the lines only a pair of the filter lets through.
    lines: Budget,
}

impl Logger {
    const fn new() -> Logger {
        Logger {
            env: OnceLock::new(),
            hook: Mutex::new(None),
            lines: Budget::new(),
        }
    }

    fn env(&self) -> Option<&Filter> {
        self.env
            .get_or_init(|| std::env::var(ENV_VAR).ok().map(|spec| Filter::parse(&spec)))
            .as_ref()
    }

    /// The level lines of `target` are written up to, given the hook's level if there is a
    /// hook.
    fn level(&self, target: &str, hook: Option<LevelFilter>) -> LevelFilter {
        match (self.env(), hook) {
            // Once the budget's lines are used up a pair can only lower a target: no target is
            // written above the lone level.
            (Some(env), _) if self.lines.ended() => env.level(target).min(env.rest),
            (Some(env), _) => env.level(target),
            (None, Some(level)) => level,
            (None, None) => LevelFilter::Off,
        }
    }

    /// The most verbose level any line is written up to, given the hook's level.
    fn max_level(&self, hook: Option<LevelFilter>) -> LevelFilter {
        match (self.env(), hook) {
            (Some(env), _) if self.lines.ended() => env.rest,
            (Some(env), _) => env.max(),
            (None, Some(level)) => level,
            (None, None) => LevelFilter::Off,
        }
    }

    /// Writes a line to the hook where there is one, else to stderr.
    fn deliver(hook: Option<&HookEntry>, level: Level, target: &str, message: &str) {
        match hook {
            Some((_, hook)) => hook(level, target, message),
            None => {
                let line = stderr_line(level, target, message);
                // One write per line, so lines from different threads do not interleave.
                let _ = std::io::stderr().write_all(line.as_bytes());
            }
        }
    }
}

impl Log for Logger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        let hook = self.hook.lock().as_ref().map(|(level, _)| *level);
        metadata.level() <= self.level(metadata.target(), hook)
    }

    fn log(&self, record: &Record<'_>) {
        // The hook is called without the lock: it may write lines of its own, or be replaced.
        let hook = self.hook.lock().clone();
        if record.level() > self.level(record.target(), hook.as_ref().map(|(level, _)| *level)) {
            return;
        }
        // A line above the lone level passes only through a pair of the environment's filter:
        // it counts against `REIMS_VGPU_LOG_LINES`'s budget.
        if self.env().is_some_and(|env| record.level() > env.rest) {
            match self.lines.turn() {
                Turn::Deliver => {}
                Turn::Close(lines) => {
                    Self::deliver(
                        hook.as_ref(),
                        Level::Info,
                        CLOSING_TARGET,
                        &closing_message(lines),
                    );
                    // The levels are lower now: so is `log`'s global one.
                    refresh_max_level_of_process();
                    return;
                }
                Turn::Ended => return,
            }
        }
        let mut message = String::new();
        // A `Display` impl that fails leaves what it wrote.
        let _ = write!(message, "{}", record.args());
        Self::deliver(hook.as_ref(), record.level(), record.target(), &message);
    }

    fn flush(&self) {}
}

static LOGGER: Logger = Logger::new();

/// Whether this module's logger is the process's: `Some(true)` once installed, `Some(false)` if
/// the host's was there first, `None` before anything asked.
static OURS: OnceLock<bool> = OnceLock::new();

/// Installs this module's logger unless the process has one: once per process.
fn install() -> bool {
    *OURS.get_or_init(|| log::set_logger(&LOGGER).is_ok())
}

/// Sets `log`'s global level to what the logger writes now. `hook` is the hook's level, read
/// under the hook's lock so a concurrent [`set_hook`] cannot leave a stale level.
fn refresh_max_level(hook: Option<LevelFilter>) {
    if OURS.get() == Some(&true) {
        log::set_max_level(LOGGER.max_level(hook));
    }
}

/// [`refresh_max_level`] for the hook the process's logger has now, read under the hook's lock.
fn refresh_max_level_of_process() {
    let hook = LOGGER.hook.lock();
    refresh_max_level(hook.as_ref().map(|(level, _)| *level));
}

/// Installs the stderr logger if `REIMS_VGPU_LOG` is set, unless the process already has a
/// `log` logger (the host's). The product calls it when it makes its platform; a later call
/// changes nothing.
pub fn init() {
    if LOGGER.env().is_some() && install() {
        let hook = LOGGER.hook.lock();
        refresh_max_level(hook.as_ref().map(|(level, _)| *level));
    }
}

/// Sends every line up to `level` to `hook`, in place of stderr, from now on: the hook is called
/// synchronously on the thread that writes the line. When `REIMS_VGPU_LOG` is set, its filter
/// decides instead of `level`.
///
/// Installs this module's logger if it is not yet the process's. Answers false, and keeps no
/// hook, if the host installed its own `log` logger first: the lines go there.
pub fn set_hook(level: LevelFilter, hook: Hook) -> bool {
    if !install() {
        return false;
    }
    let mut slot = LOGGER.hook.lock();
    *slot = Some((level, Arc::from(hook)));
    refresh_max_level(Some(level));
    true
}

/// Removes the hook: lines go to stderr again if `REIMS_VGPU_LOG` is set, and nowhere otherwise.
/// A line being written on another thread may still reach the old hook.
pub fn clear_hook() {
    let mut slot = LOGGER.hook.lock();
    *slot = None;
    refresh_max_level(None);
}

#[cfg(test)]
mod tests {
    use super::*;

    type Seen = Arc<Mutex<Vec<(Level, String, String)>>>;

    /// A hook that keeps what it is given.
    fn recording_hook() -> (Seen, Hook) {
        let seen: Seen = Arc::default();
        let kept = Arc::clone(&seen);
        let hook: Hook = Box::new(move |level, target, message| {
            kept.lock()
                .push((level, target.to_owned(), message.to_owned()));
        });
        (seen, hook)
    }

    /// A logger that read `env` from the environment, with no hook yet.
    fn logger(env: Option<&str>) -> Logger {
        logger_with_lines(env, None)
    }

    /// A logger that read `env` from the environment, with the line budget `lines` (`None`, no
    /// limit), and no hook yet.
    fn logger_with_lines(env: Option<&str>, lines: Option<u64>) -> Logger {
        Logger {
            env: OnceLock::from(env.map(Filter::parse)),
            hook: Mutex::new(None),
            lines: Budget {
                limit: OnceLock::from(lines),
                asked: AtomicU64::new(0),
            },
        }
    }

    fn write(l: &Logger, level: Level, target: &str, text: &str) {
        l.log(
            &Record::builder()
                .args(format_args!("{text}"))
                .level(level)
                .target(target)
                .build(),
        );
    }

    fn enabled(l: &Logger, level: Level, target: &str) -> bool {
        l.enabled(&Metadata::builder().level(level).target(target).build())
    }

    /// A lone level covers every target; pairs cover their target and those below it
    #[test]
    fn filters_read_a_level_and_target_pairs() {
        let f = Filter::parse("warn,reims_vgpu::fifo=debug");
        assert_eq!(f.level("reims_vgpu::fifo"), LevelFilter::Debug);
        assert_eq!(f.level("reims_vgpu::fifo::thread"), LevelFilter::Debug);
        assert_eq!(f.level("reims_vgpu::fifos"), LevelFilter::Warn);
        assert_eq!(f.level("reims_vgpu::device"), LevelFilter::Warn);
        assert_eq!(f.max(), LevelFilter::Debug);

        let f = Filter::parse(" INFO , reims_vgpu = error , reims_vgpu::tasks=trace ");
        assert_eq!(f.level("other"), LevelFilter::Info);
        assert_eq!(f.level("reims_vgpu::fifo"), LevelFilter::Error);
        assert_eq!(f.level("reims_vgpu::tasks"), LevelFilter::Trace);
        assert_eq!(f.max(), LevelFilter::Trace);
    }

    /// Without a lone level the rest is off; unreadable entries are ignored; the last of equal
    /// pairs decides
    #[test]
    fn filters_default_to_off_and_skip_what_they_cannot_read() {
        let f = Filter::parse("reims_vgpu::fifo=info");
        assert_eq!(f.level("reims_vgpu::fifo"), LevelFilter::Info);
        assert_eq!(f.level("reims_vgpu::device"), LevelFilter::Off);
        assert_eq!(Filter::parse(""), Filter::all(LevelFilter::Off));
        assert_eq!(
            Filter::parse("loud,debug,x=loud,,=,y"),
            Filter::all(LevelFilter::Debug)
        );
        let f = Filter::parse("a=debug,a=error");
        assert_eq!(f.level("a"), LevelFilter::Error);
        assert_eq!(f.max(), LevelFilter::Debug);
    }

    /// A stderr line names the library, the level and the target
    #[test]
    fn stderr_lines_name_level_and_target() {
        assert_eq!(
            stderr_line(Level::Warn, "reims_vgpu::fifo", "stalled 3"),
            "reims-vgpu WARN reims_vgpu::fifo: stalled 3\n"
        );
    }

    /// With neither the variable nor a hook, nothing is enabled
    #[test]
    fn silent_without_the_variable_or_a_hook() {
        let l = logger(None);
        assert!(!enabled(&l, Level::Error, "reims_vgpu::device"));
        assert_eq!(l.max_level(None), LevelFilter::Off);
    }

    /// A hook takes every line up to its level; the variable's filter, when set, decides for it
    #[test]
    fn a_hook_takes_the_lines_its_filter_passes() {
        let l = logger(None);
        let (seen, hook) = recording_hook();
        *l.hook.lock() = Some((LevelFilter::Info, Arc::from(hook)));
        assert!(enabled(&l, Level::Info, "reims_vgpu::fifo"));
        assert!(!enabled(&l, Level::Debug, "reims_vgpu::fifo"));
        write(&l, Level::Warn, "reims_vgpu::fifo", "kept");
        write(&l, Level::Debug, "reims_vgpu::fifo", "dropped");
        assert_eq!(
            *seen.lock(),
            [(
                Level::Warn,
                "reims_vgpu::fifo".to_owned(),
                "kept".to_owned()
            )]
        );

        let l = logger(Some("error,reims_vgpu::tasks=debug"));
        let (seen, hook) = recording_hook();
        *l.hook.lock() = Some((LevelFilter::Trace, Arc::from(hook)));
        assert_eq!(l.max_level(Some(LevelFilter::Trace)), LevelFilter::Debug);
        write(&l, Level::Warn, "reims_vgpu::fifo", "dropped");
        write(&l, Level::Debug, "reims_vgpu::tasks", "kept");
        assert_eq!(
            *seen.lock(),
            [(
                Level::Debug,
                "reims_vgpu::tasks".to_owned(),
                "kept".to_owned()
            )]
        );
    }

    /// The marker that makes a test the child of `the_process_logger_*`.
    const CHILD: &str = "REIMS_VGPU_LOGGING_CHILD";

    /// Re-runs this binary on the test `name`, as a child, with `REIMS_VGPU_LOG` set to `env`.
    fn child(name: &str, env: Option<&str>) -> std::process::Output {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .env_remove(ENV_VAR);
        if let Some(env) = env {
            cmd.env(ENV_VAR, env);
        }
        cmd.output().unwrap()
    }

    /// With the variable set, init installs the stderr logger; a hook then takes the lines in
    /// its place, and stderr has them back once it is cleared
    #[test]
    fn the_process_logger_writes_stderr_until_a_hook_takes_over() {
        if std::env::var_os(CHILD).is_some() {
            init();
            init();
            assert_eq!(log::max_level(), LevelFilter::Debug);
            log::debug!(target: "reims_vgpu::fifo", "to stderr {}", 1);
            log::debug!(target: "reims_vgpu::device", "filtered");
            log::info!(target: "reims_vgpu::device", "to stderr {}", 2);
            let (seen, hook) = recording_hook();
            assert!(set_hook(LevelFilter::Error, hook));
            log::info!(target: "reims_vgpu::device", "to the hook");
            clear_hook();
            log::error!(target: "reims_vgpu::tasks", "to stderr {}", 3);
            assert_eq!(
                *seen.lock(),
                [(
                    Level::Info,
                    "reims_vgpu::device".to_owned(),
                    "to the hook".to_owned()
                )]
            );
            return;
        }
        let out = child(
            "logging::tests::the_process_logger_writes_stderr_until_a_hook_takes_over",
            Some("info,reims_vgpu::fifo=debug"),
        );
        assert!(out.status.success(), "{out:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        let lines: Vec<&str> = err
            .lines()
            .filter(|l| l.starts_with("reims-vgpu "))
            .collect();
        assert_eq!(
            lines,
            [
                "reims-vgpu DEBUG reims_vgpu::fifo: to stderr 1",
                "reims-vgpu INFO reims_vgpu::device: to stderr 2",
                "reims-vgpu ERROR reims_vgpu::tasks: to stderr 3",
            ],
            "{err}"
        );
    }

    /// Without the variable, init installs nothing and the process stays silent; a hook still
    /// gets the lines up to its own level
    #[test]
    fn the_process_logger_is_silent_without_the_variable() {
        if std::env::var_os(CHILD).is_some() {
            init();
            assert_eq!(log::max_level(), LevelFilter::Off);
            log::error!(target: "reims_vgpu::device", "nowhere");
            let (seen, hook) = recording_hook();
            assert!(set_hook(LevelFilter::Warn, hook));
            assert_eq!(log::max_level(), LevelFilter::Warn);
            log::warn!(target: "reims_vgpu::device", "hooked");
            log::info!(target: "reims_vgpu::device", "too fine");
            clear_hook();
            assert_eq!(log::max_level(), LevelFilter::Off);
            log::error!(target: "reims_vgpu::device", "nowhere again");
            assert_eq!(
                *seen.lock(),
                [(
                    Level::Warn,
                    "reims_vgpu::device".to_owned(),
                    "hooked".to_owned()
                )]
            );
            return;
        }
        let out = child(
            "logging::tests::the_process_logger_is_silent_without_the_variable",
            None,
        );
        assert!(out.status.success(), "{out:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!err.contains("reims-vgpu "), "{err}");
    }

    /// A logger the host installed first keeps the lines: init leaves it, and set_hook refuses
    #[test]
    fn the_process_logger_yields_to_the_hosts() {
        struct Host;
        impl Log for Host {
            fn enabled(&self, _: &Metadata<'_>) -> bool {
                true
            }
            fn log(&self, record: &Record<'_>) {
                eprintln!("host {}", record.args());
            }
            fn flush(&self) {}
        }
        static HOST: Host = Host;

        if std::env::var_os(CHILD).is_some() {
            log::set_logger(&HOST).unwrap();
            log::set_max_level(LevelFilter::Info);
            init();
            let (_, hook) = recording_hook();
            assert!(!set_hook(LevelFilter::Trace, hook));
            clear_hook();
            assert_eq!(log::max_level(), LevelFilter::Info);
            log::warn!(target: "reims_vgpu::device", "to the host");
            return;
        }
        let out = child(
            "logging::tests::the_process_logger_yields_to_the_hosts",
            Some("trace"),
        );
        assert!(out.status.success(), "{out:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("host to the host"), "{err}");
        assert!(!err.contains("reims-vgpu "), "{err}");
    }

    /// A positive decimal integer is the line budget; unset, empty, 0 or anything else is no limit
    #[test]
    fn a_positive_integer_is_the_line_budget_and_nothing_else_is() {
        assert_eq!(parse_line_budget(Some("50000")), Some(50_000));
        assert_eq!(parse_line_budget(Some(" 7 ")), Some(7));
        assert_eq!(parse_line_budget(None), None);
        for no_limit in [
            "",
            "0",
            "-5",
            "1.5",
            "many",
            "5 lines",
            "0x10",
            "99999999999999999999999",
        ] {
            assert_eq!(parse_line_budget(Some(no_limit)), None, "{no_limit:?}");
        }
    }

    /// The budget writes its lines, then asks for one closing line, then nothing; with no limit
    /// nothing is counted or ended
    #[test]
    fn the_budget_counts_its_lines_then_closes_once() {
        let l = logger_with_lines(Some("info,x=debug"), Some(2));
        assert_eq!(l.lines.turn(), Turn::Deliver);
        assert!(!l.lines.ended());
        assert_eq!(l.lines.turn(), Turn::Deliver);
        assert!(!l.lines.ended());
        assert_eq!(l.lines.turn(), Turn::Close(2));
        assert!(l.lines.ended());
        for _ in 0..10 {
            assert_eq!(l.lines.turn(), Turn::Ended);
        }

        for none in [None, parse_line_budget(Some("0"))] {
            let l = logger_with_lines(Some("info,x=debug"), none);
            for _ in 0..1000 {
                assert_eq!(l.lines.turn(), Turn::Deliver);
                assert!(!l.lines.ended());
            }
        }
    }

    /// The lines a pair lets through are written up to the budget, then one closing line goes to
    /// the hook, then no more of them; the lines at or below the lone level go on throughout
    #[test]
    fn a_budget_ends_the_pairs_lines_and_keeps_the_lone_levels() {
        let l = logger_with_lines(Some("info,reims_vgpu::tasks=debug"), Some(3));
        let (seen, hook) = recording_hook();
        *l.hook.lock() = Some((LevelFilter::Trace, Arc::from(hook)));
        assert_eq!(l.max_level(Some(LevelFilter::Trace)), LevelFilter::Debug);
        write(&l, Level::Info, "reims_vgpu::fifo", "info before");
        for i in 1..=5 {
            write(&l, Level::Debug, "reims_vgpu::tasks", &format!("debug {i}"));
            write(&l, Level::Warn, "reims_vgpu::fifo", &format!("warn {i}"));
        }
        write(
            &l,
            Level::Info,
            "reims_vgpu::tasks",
            "info of the pair's target",
        );
        write(
            &l,
            Level::Debug,
            "reims_vgpu::fifo",
            "debug of another target",
        );
        write(&l, Level::Error, "reims_vgpu::fifo", "error after");

        let lines: Vec<(Level, String, String)> = seen.lock().clone();
        let texts: Vec<&str> = lines.iter().map(|(_, _, text)| text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "info before",
                "debug 1",
                "warn 1",
                "debug 2",
                "warn 2",
                "debug 3",
                "warn 3",
                // The fourth debug line is the closing line's turn.
                "the per-target levels end here after 3 lines (REIMS_VGPU_LOG_LINES)",
                "warn 4",
                "warn 5",
                "info of the pair's target",
                "error after",
            ]
        );
        let closing = &lines[7];
        assert_eq!(closing.0, Level::Info);
        assert_eq!(closing.1, "reims_vgpu_core::logging");

        // Once ended, no target is written above the lone level, and the most verbose level of
        // all is that one.
        assert!(!enabled(&l, Level::Debug, "reims_vgpu::tasks"));
        assert!(enabled(&l, Level::Info, "reims_vgpu::tasks"));
        assert_eq!(l.max_level(Some(LevelFilter::Trace)), LevelFilter::Info);
    }

    /// After the budget a pair that lowered a target keeps it lowered, and none raises one
    #[test]
    fn after_the_budget_a_lowered_target_stays_lowered() {
        let l = logger_with_lines(Some("info,a=error,b=debug,c=trace"), Some(1));
        assert!(!enabled(&l, Level::Info, "a"));
        assert!(enabled(&l, Level::Error, "a"));
        assert!(enabled(&l, Level::Debug, "b"));
        assert!(enabled(&l, Level::Trace, "c"));
        assert_eq!(l.max_level(None), LevelFilter::Trace);
        let (_seen, hook) = recording_hook();
        *l.hook.lock() = Some((LevelFilter::Trace, Arc::from(hook)));
        write(&l, Level::Debug, "b", "the budget's line");
        write(&l, Level::Debug, "b", "the closing line's turn");
        assert!(l.lines.ended());
        assert!(!enabled(&l, Level::Info, "a"));
        assert!(enabled(&l, Level::Error, "a"));
        assert!(!enabled(&l, Level::Debug, "b"));
        assert!(enabled(&l, Level::Info, "b"));
        assert!(!enabled(&l, Level::Trace, "c"));
        assert!(enabled(&l, Level::Info, "c"));
        assert_eq!(l.max_level(None), LevelFilter::Info);
        // A target no pair names is where it was.
        assert!(enabled(&l, Level::Info, "other"));
        assert!(!enabled(&l, Level::Debug, "other"));
    }

    /// Lines at or below the lone level are never counted: a filter with only a lone level, or
    /// a pair that does not exceed it, never ends
    #[test]
    fn lines_at_or_below_the_lone_level_are_never_counted() {
        for spec in ["debug", "debug,x=info", "warn,z=error"] {
            let l = logger_with_lines(Some(spec), Some(1));
            let (seen, hook) = recording_hook();
            *l.hook.lock() = Some((LevelFilter::Trace, Arc::from(hook)));
            for i in 0..50 {
                write(&l, Level::Warn, "x", &format!("warn {i}"));
                write(&l, Level::Error, "y", &format!("error {i}"));
            }
            assert!(!l.lines.ended(), "{spec}");
            assert_eq!(seen.lock().len(), 100, "{spec}");
            assert_eq!(l.lines.asked.load(Ordering::Relaxed), 0, "{spec}");
        }
        // With no lone level the rest is off: every line a pair lets through is counted.
        let l = logger_with_lines(Some("x=warn"), Some(1));
        let (seen, hook) = recording_hook();
        *l.hook.lock() = Some((LevelFilter::Trace, Arc::from(hook)));
        write(&l, Level::Warn, "x", "counted");
        write(&l, Level::Error, "x", "closing turn");
        write(&l, Level::Error, "x", "ended");
        let texts: Vec<String> = seen.lock().iter().map(|(_, _, t)| t.clone()).collect();
        assert_eq!(
            texts,
            [
                "counted",
                "the per-target levels end here after 1 lines (REIMS_VGPU_LOG_LINES)"
            ]
        );
    }

    /// Where a hook is not set, the stderr logger writes the closing line too, once, and `log`'s
    /// global level falls to the lone level with it: an ended line's arguments are not evaluated.
    /// The budget is the process's, read once, so the test runs in a child of its own.
    #[test]
    fn the_process_logger_ends_the_pairs_lines_on_stderr() {
        if std::env::var_os(CHILD).is_some() {
            init();
            assert_eq!(log::max_level(), LevelFilter::Debug);
            let mut evaluated = 0;
            let mut eval = || {
                evaluated += 1;
                evaluated
            };
            for _ in 0..5 {
                log::debug!(target: "reims_vgpu::fifo", "debug {}", eval());
            }
            log::info!(target: "reims_vgpu::device", "info");
            assert_eq!(log::max_level(), LevelFilter::Info);
            // 2 written, the 3rd the closing line's turn: the 4th and 5th were not evaluated.
            assert_eq!(evaluated, 3);
            log::warn!(target: "reims_vgpu::fifo", "warn");
            return;
        }
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "logging::tests::the_process_logger_ends_the_pairs_lines_on_stderr",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env(ENV_VAR, "info,reims_vgpu::fifo=debug")
        .env(LINES_VAR, "2");
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        let lines: Vec<&str> = err
            .lines()
            .filter(|l| l.starts_with("reims-vgpu "))
            .collect();
        assert_eq!(
            lines,
            [
                "reims-vgpu DEBUG reims_vgpu::fifo: debug 1",
                "reims-vgpu DEBUG reims_vgpu::fifo: debug 2",
                "reims-vgpu INFO reims_vgpu_core::logging: the per-target levels end here after 2 \
                 lines (REIMS_VGPU_LOG_LINES)",
                "reims-vgpu INFO reims_vgpu::device: info",
                "reims-vgpu WARN reims_vgpu::fifo: warn",
            ],
            "{err}"
        );
    }
}
