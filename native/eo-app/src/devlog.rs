
//! DevLogs startup, CLI compatibility and the native editor's Logs page.
//! The renderer owns the one event buffer, channel mask and output sinks.

use eo_render::devlog::{self, Entry, Level};
use eo_ui::photo::PhotoRow;
use std::sync::atomic::{AtomicBool, Ordering};

/// A launch override or an editor choice wins over the legacy saved preference.
static RUN_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Process-local visibility preference independent of the log sinks and filters.
static SHOW_ENTRIES: AtomicBool = AtomicBool::new(true);

pub(crate) fn editor_entries_requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        "--devlogs-hud" => Some(true),
        "--no-devlogs-hud" => Some(false),
        _ => None,
    }).unwrap_or(true)
}

pub(crate) fn start(raw: &[String], out: &eo_render::perf_log::LogOutput, filter: Option<&str>, explicit: bool) {
    SHOW_ENTRIES.store(editor_entries_requested(raw), Ordering::Relaxed);
    if explicit {
        RUN_OVERRIDE.store(true, Ordering::Relaxed);
    }
    let path = if out.enabled { out.path.as_deref() } else { None };
    devlog::configure(out.enabled, path, filter);
}

/// Shared CLI argument consumer for `main.rs`, `play.rs`, and `ui.rs` parsers.
/// Returns `Some(extra_consumed)` (0 or 1) if `flag` is a devlogs switch.
pub fn consume_cli_flag(flag: &str, next: Option<&str>) -> Option<usize> {
    match flag {
        "--devlogs" => Some(usize::from(next.is_some_and(|s| !s.starts_with('-')))),
        "--no-devlogs" | "--devlogs-hud" | "--no-devlogs-hud" => Some(0),
        "--devlogs-filter" => Some(usize::from(next.is_some())),
        _ => None,
    }
}

/// Apply the persisted `settings.player.devlogs` preference at window startup
/// without writing the runtime value back into ordinary player settings.
pub fn apply_stored_bool(stored_on: bool) {
    if !RUN_OVERRIDE.load(Ordering::Relaxed) && !devlog::enabled() && stored_on {
        devlog::set_enabled(true);
    }
}

/// Local presentation state for one editor. Filtering or pausing never changes
/// the shared source, channel mask, file output or another reader's cursor.
pub(crate) const CONTROLS: &[&str] = &["Logging", "Log view", "Severity", "Clear buffer"];
const LEVELS: [(Level, &str); 4] = [
    (Level::Debug, "All"),
    (Level::Info, "Info and up"),
    (Level::Warn, "Warnings and up"),
    (Level::Error, "Errors"),
];

#[derive(Default)]
pub(crate) struct LogView {
    paused: Option<Vec<Entry>>,
    severity: usize,
    pending_clear: bool,
    generation: u64,
    pub(crate) notice: Option<&'static str>,
}

impl LogView {
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn dismiss(&mut self) {
        if self.pending_clear {
            self.generation += 1;
            self.pending_clear = false;
        }
        self.notice = None;
    }

    /// Require the confirmation prompt to have been presented. Two queued
    /// presses or clicks from the original frame cannot erase the ring.
    pub(crate) fn edit(&mut self, field: &str, direction: i32, displayed: Option<u64>) -> anyhow::Result<()> {
        anyhow::ensure!(displayed == Some(self.generation), "Log controls changed. Choose again.");
        let confirmed = self.pending_clear;
        self.dismiss();
        self.notice = Some(match field {
            "Logging" => {
                RUN_OVERRIDE.store(true, Ordering::Relaxed);
                if devlog::toggle() { "Logging enabled" } else { "Logging disabled" }
            }
            "Log view" => {
                if self.paused.take().is_some() {
                    "Showing live events"
                } else {
                    self.paused = Some(self.events());
                    "View paused. Logging unchanged."
                }
            }
            "Severity" => {
                self.severity = (self.severity as i32 + direction).rem_euclid(LEVELS.len() as i32) as usize;
                "View filter changed. Logging unchanged."
            }
            "Clear buffer" if !confirmed => {
                self.pending_clear = true;
                "Confirm to clear the shared buffer. Files stay intact."
            }
            "Clear buffer" => {
                devlog::clear();
                self.paused = None;
                "Shared buffer cleared. Files unchanged."
            }
            _ => return Ok(()),
        });
        self.generation += 1;
        Ok(())
    }

    fn events(&self) -> Vec<Entry> {
        if SHOW_ENTRIES.load(Ordering::Relaxed) {
            devlog::recent(devlog::RING_CAPACITY).1
        } else {
            Vec::new()
        }
    }

    pub(crate) fn rows(&self) -> Vec<PhotoRow> {
        let fresh;
        let entries = if let Some(snapshot) = &self.paused {
            snapshot
        } else {
            fresh = self.events();
            &fresh
        };
        let mut rows = vec![
            PhotoRow::new(CONTROLS[0], if devlog::enabled() { "On" } else { "Off" }.into(), None)
                .note(&format!("Channels · {}", devlog::filter_summary())),
            PhotoRow::new(CONTROLS[1], if self.paused.is_some() { "Paused" } else { "Live" }.into(), None)
                .note("Pause or resume this view only"),
            PhotoRow::new(CONTROLS[2], LEVELS[self.severity].1.into(), None),
            PhotoRow::new(CONTROLS[3], if self.pending_clear { "Confirm" } else { "Clear…" }.into(), None)
                .note("Shared memory only. Files stay intact."),
        ];
        if !SHOW_ENTRIES.load(Ordering::Relaxed) {
            rows.push(PhotoRow::new("Entries hidden", "--no-devlogs-hud".into(), None));
            return rows;
        }
        let output = devlog::log_path().map_or_else(|| "stderr".into(), |p| format!("stderr + {}", p.display()));
        rows.push(PhotoRow::new("Recorded", devlog::total_entries().to_string(), None).note(&output));
        let before = rows.len();
        let min = LEVELS[self.severity].0 as u8;
        for e in entries.iter().rev().filter(|e| e.level as u8 >= min) {
            rows.push(
                PhotoRow::new(&format!("{:.2}s  {}", e.time_s, e.level.as_str()), e.tag.clone(), None)
                    .note(&e.message.chars().take(240).collect::<String>()),
            );
        }
        if before == rows.len() {
            rows.push(PhotoRow::new("No matching events", String::new(), None));
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(rows: &[PhotoRow], text: &str) -> bool {
        rows.iter().any(|row| row.note.as_deref() == Some(text))
    }

    #[test]
    fn editor_logs_pause_filter_and_confirm_without_losing_file_output() {
        crate::switch_census::isolated_test(
            "devlog::tests::editor_logs_pause_filter_and_confirm_without_losing_file_output",
            || {
                use eo_render::devlog::Channel;
                let path = std::env::temp_dir().join(format!("eo-log-view-{}.log", std::process::id()));
                let output = eo_render::perf_log::LogOutput { enabled: true, path: Some(path.clone()) };
                start(&[], &output, Some("gpu"), true);
                devlog::info(Channel::Gpu, "before pause");
                devlog::warn(Channel::Gpu, "a warning");
                devlog::error(Channel::Ui, "excluded");
                let mut view = LogView::default();
                let act = |view: &mut LogView, name| {
                    view.edit(name, 1, Some(view.generation())).unwrap();
                };
                act(&mut view, "Log view");
                devlog::error(Channel::Gpu, "while paused");
                assert!(event(&view.rows(), "before pause"));
                assert!(!event(&view.rows(), "while paused"));
                assert!(devlog::recent(1).1.iter().any(|e| e.message == "while paused"));
                act(&mut view, "Severity");
                act(&mut view, "Severity");
                assert!(!event(&view.rows(), "before pause"));
                assert!(event(&view.rows(), "a warning"));
                act(&mut view, "Log view");
                assert!(event(&view.rows(), "while paused"));
                assert_eq!(devlog::filter_summary(), "GPU");
                let prior = view.generation();
                act(&mut view, "Clear buffer");
                assert!(view.edit("Clear buffer", 1, Some(prior)).is_err());
                assert!(event(&view.rows(), "while paused"));
                view.dismiss();
                act(&mut view, "Clear buffer");
                assert!(event(&view.rows(), "while paused"));
                assert_eq!(view.rows()[3].value, "Confirm");
                act(&mut view, "Clear buffer");
                assert!(devlog::recent(1).1.is_empty());
                assert!(view.notice.unwrap().contains("cleared"));
                act(&mut view, "Logging");
                apply_stored_bool(true);
                assert!(!devlog::enabled());
                act(&mut view, "Logging");
                devlog::info(Channel::Gpu, "after clear");
                let file = std::fs::read_to_string(&path).unwrap();
                assert!(file.contains("before pause") && file.contains("while paused") && file.contains("after clear"));
                assert!(!file.contains("excluded"));
                std::fs::remove_file(path).unwrap();
            },
        );
    }

    #[test]
    fn editor_logs_capture_shares_native_rows_and_honors_hidden_entries() {
        crate::switch_census::isolated_test(
            "devlog::tests::editor_logs_capture_shares_native_rows_and_honors_hidden_entries",
            || {
                let output = eo_render::perf_log::LogOutput { enabled: true, path: None };
                start(&[], &output, Some("ui"), true);
                devlog::info(devlog::Channel::Ui, "native capture event");
                for name in ["hud", "hud-drive", "hud-prompt", "clipper", "pause", "settings", "photo", "title"] {
                    assert!(crate::play::capture_logs_panel(name).is_none(), "{name}");
                }
                let panel = crate::play::capture_logs_panel("editor-logs").unwrap();
                assert_eq!(crate::play::capture_logs_panel("hud-devlogs").unwrap(), panel);
                assert_eq!(panel.title.as_deref(), Some("Logs"));
                assert_eq!(panel.tabs[panel.tab], "Logs");
                assert!(event(&panel.rows, "native capture event"));
                assert_eq!(panel.rows, LogView::default().rows());
                start(&["--no-devlogs-hud".into()], &output, Some("ui"), true);
                let hidden = crate::play::capture_logs_panel("editor-logs").unwrap();
                assert!(hidden.rows.iter().any(|row| row.label == "Entries hidden"));
                assert!(!event(&hidden.rows, "native capture event"));
                assert!(devlog::recent(1).1.iter().any(|e| e.message == "native capture event"));
            },
        );
    }

    #[test]
    fn cli_flag_consumer_parses_all_devlogs_switches() {
        assert_eq!(consume_cli_flag("--devlogs", None), Some(0));
        assert_eq!(consume_cli_flag("--devlogs", Some("--play")), Some(0));
        assert_eq!(consume_cli_flag("--devlogs", Some("/tmp/eo-dev.log")), Some(1));
        assert_eq!(consume_cli_flag("--no-devlogs", Some("--play")), Some(0));
        assert_eq!(consume_cli_flag("--devlogs-hud", Some("--play")), Some(0));
        assert_eq!(consume_cli_flag("--no-devlogs-hud", Some("--play")), Some(0));
        assert_eq!(consume_cli_flag("--devlogs-filter", Some("gpu,sim,ui")), Some(1));
        assert_eq!(consume_cli_flag("--devlogs-filter", None), Some(0));
        assert_eq!(consume_cli_flag("--quality", Some("hyper")), None);
    }

    #[test]
    fn editor_log_visibility_is_independent_and_last_switch_wins() {
        assert!(editor_entries_requested(&[]));
        assert!(editor_entries_requested(&["--no-devlogs".into()]));
        assert!(!editor_entries_requested(&["--no-devlogs-hud".into(), "--devlogs".into()]));
        assert!(editor_entries_requested(&["--no-devlogs-hud".into(), "--devlogs-hud".into()]));
        assert!(!editor_entries_requested(&["--devlogs-hud".into(), "--no-devlogs-hud".into()]));
    }
}
