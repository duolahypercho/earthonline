//! Resolve diagnostic switches before creating any output. A census uses
//! the same parser with empty settings and never opens the user's files.
use anyhow::{Result, ensure};
use eo_render::{
    devlog::Channel,
    perf_log::{self, LogOutput, Tag},
};

use crate::{devlog, perf_log as frames};

#[derive(Default)]
struct Options {
    dev: LogOutput,
    filter: Option<String>,
    override_dev: bool,
    perf: LogOutput,
    tags: Option<String>,
    hitch_ms: Option<f64>,
    interval_ms: Option<u64>,
    perf_off: bool,
}

pub(crate) fn take(flag: &str, next: Option<&str>) -> Result<Option<usize>> {
    let count = devlog::consume_cli_flag(flag, next).or_else(|| frames::consume_cli_flag(flag, next));
    let value = next.unwrap_or("");
    match flag {
        "--devlogs-filter" | "--perf-tags" => {
            ensure!(
                !value.trim().is_empty() && !value.starts_with("--"),
                "{flag} needs a list"
            );
        }
        "--perf-interval-ms" => {
            ensure!(
                value.parse::<u64>().is_ok_and(|ms| ms >= 100),
                "{flag} needs at least 100 ms"
            );
        }
        "--perf-hitch-ms" | "--slow-spots-ms" => {
            ensure!(
                value.parse::<f64>().is_ok_and(|ms| ms.is_finite() && ms > 0.0),
                "{flag} needs positive milliseconds"
            );
        }
        _ => {}
    }
    Ok(count)
}

impl Options {
    fn from_env() -> Self {
        Self {
            dev: LogOutput::from_env("EO_DEVLOGS"),
            override_dev: std::env::var_os("EO_DEVLOGS").is_some(),
            filter: std::env::var("EO_DEVLOGS_FILTER").ok(),
            perf: LogOutput::from_env("EO_PERF_LOG"),
            tags: std::env::var("EO_PERF_TAGS").ok(),
            hitch_ms: std::env::var("EO_PERF_HITCH_MS").ok().and_then(|s| s.parse().ok()),
            interval_ms: std::env::var("EO_PERF_INTERVAL_MS").ok().and_then(|s| s.parse().ok()),
            ..Self::default()
        }
    }

    fn resolve(mut self, raw: &[String]) -> Result<Self> {
        let mut args = raw.iter();
        while let Some(s) = args.next() {
            let Some(count) = take(s, args.as_slice().first().map(String::as_str))? else {
                continue;
            };
            let value = if count == 1 { args.next() } else { None };
            match s.as_str() {
                "--devlogs" | "--no-devlogs" | "--devlogs-filter" => {
                    self.override_dev = true;
                    self.dev.enabled = s != "--no-devlogs";
                    if s == "--devlogs-filter" {
                        self.filter = value.cloned();
                    } else if let Some(path) = value {
                        self.dev.path = Some(path.into());
                    }
                }
                "--perf-log" | "--no-perf-log" | "--perf-tags" => {
                    self.perf_off = s == "--no-perf-log";
                    self.perf.enabled = !self.perf_off;
                    if s == "--perf-tags" {
                        self.tags = value.cloned();
                    } else if let Some(path) = value {
                        self.perf.path = Some(path.into());
                    }
                }
                "--perf-hitch-ms" => self.hitch_ms = value.and_then(|n| n.parse().ok()),
                "--perf-interval-ms" => self.interval_ms = value.and_then(|n| n.parse().ok()),
                _ => {}
            }
        }
        // DevLogs can also start the performance logger. An explicit
        // disable applies to that channel even if the editor enables logging later.
        if self.perf_off || self.tags.as_deref().is_some_and(|s| Tag::parse_mask(s) == 0) {
            self.perf.enabled = false;
            self.filter.get_or_insert_with(String::new).push_str(",-perf");
        }
        Ok(self)
    }

    fn mirrors_perf(&self) -> bool {
        self.dev.enabled
            && self
                .filter
                .as_deref()
                .is_none_or(|s| Channel::parse_mask(s) & Channel::Perf as u32 != 0)
    }

    fn apply(&self, raw: &[String]) {
        if self.perf.enabled {
            perf_log::configure(
                true,
                self.perf.path.as_deref(),
                self.tags.as_deref(),
                self.hitch_ms,
                self.interval_ms,
            );
        }
        devlog::start(raw, &self.dev, self.filter.as_deref(), self.override_dev);
        if !self.perf.enabled && self.mirrors_perf() && (self.hitch_ms.is_some() || self.interval_ms.is_some()) {
            // Retain DevLogs' ownership of this logger on a live toggle.
            perf_log::configure(true, None, None, self.hitch_ms, self.interval_ms);
        }
        if let Some(rule) = eo_render::slow_spots::rule_from_args(raw) {
            frames::set_slow(Some(rule.limit_ms));
        }
    }
}

pub(crate) fn start(raw: &[String]) -> Result<()> {
    Options::from_env().resolve(raw)?.apply(raw);
    Ok(())
}

pub(crate) fn choices(raw: &[String]) -> impl Iterator<Item = (String, bool)> {
    // An unsupported parser may ignore diagnostic arguments. Opening a
    // profile must leave both process loggers alone.
    let opts = Options::default().resolve(raw).unwrap_or_default();
    let perf = opts.perf.enabled || opts.mirrors_perf();
    [
        ("devlogs", opts.dev.enabled),
        ("devlogs-hud", opts.dev.enabled && devlog::editor_entries_requested(raw)),
        (
            "devlogs-filter",
            opts.dev.enabled && raw.iter().any(|s| s == "--devlogs-filter"),
        ),
        ("perf-log", perf),
        ("perf-tags", opts.perf.enabled && opts.tags.is_some()),
        ("perf-interval-ms", perf && opts.interval_ms.is_some()),
        ("perf-hitch-ms", perf && opts.hitch_ms.is_some()),
    ]
    .into_iter()
    .map(|(name, on)| (name.to_owned(), on))
}

#[test]
fn disabling_an_inherited_logger_leaves_the_destination_untouched() {
    crate::switch_census::isolated_test(
        "diagnostics::disabling_an_inherited_logger_leaves_the_destination_untouched",
        || {
            let dir = std::env::temp_dir().join(format!("native-logs-{}", std::process::id()));
            assert!(!dir.exists());
            let opts = Options {
                perf: LogOutput {
                    enabled: true,
                    path: Some(dir.join("private.perf")),
                },
                dev: LogOutput {
                    enabled: true,
                    path: Some(dir.join("private.dev")),
                },
                ..Options::default()
            };
            let args = ["--no-devlogs", "--no-perf-log"].map(String::from);
            opts.resolve(&args).unwrap().apply(&args);
            assert!(!eo_render::devlog::enabled());
            assert!(!perf_log::enabled());
            assert!(!dir.exists());
            let args = ["--devlogs-filter", "gpu,perf", "--no-perf-log"].map(String::from);
            Options::default().resolve(&args).unwrap().apply(&args);
            assert!(eo_render::devlog::channel_on(Channel::Gpu));
            assert!(!eo_render::devlog::channel_on(Channel::Perf));
            assert!(!perf_log::enabled());
            let args = [
                "--perf-tags",
                "hitch",
                "--perf-hitch-ms",
                "7",
                "--perf-interval-ms",
                "125",
            ]
            .map(String::from);
            Options::default().resolve(&args).unwrap().apply(&args);
            assert!(perf_log::tag_on(Tag::Hitch));
            assert!(!perf_log::tag_on(Tag::Gpu));
            assert_eq!(perf_log::hitch_threshold_ms(), 7.0);
            assert_eq!(perf_log::interval_ms(), 125);
        },
    );
}
