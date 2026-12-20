//! App-side DevLogs mode driver (`--devlogs [PATH]`, `--no-devlogs`,
//! `--devlogs-filter CSV`, `--devlogs-hud` / `--no-devlogs-hud`,
//! `EO_DEVLOGS`, `EO_DEVLOGS_FILTER`, `F9` / `Shift+F9`, and UI Settings ->
//! Interface -> DevLogs Mode).
//!
//! Unifies all subsystem debug logs (`PERF:*`, `GPU`, `STREAM`, `ASSETS`,
//! `WORLD`, `SIM`, `UI`, `AUDIO`, `NET`, `APP`) into stderr, optional file
//! output, and the live `eo-ui` HUD drawer — with zero overhead when off.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use eo_render::devlog::{self, Channel, Level};
use winit::keyboard::KeyCode;

/// An explicit CLI flag or an F9 choice before lazy UI creation wins over
/// the persisted preference for the remainder of this session.
static RUN_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Process-local visibility preference independent of the log sinks and filters.
static SHOW_HUD: AtomicBool = AtomicBool::new(true);

fn drawer_requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        "--devlogs-hud" => Some(true),
        "--no-devlogs-hud" => Some(false),
        _ => None,
    }).unwrap_or(true)
}

/// Whether the host should draw the DevLogs drawer this frame.
pub fn hud_visible() -> bool {
    devlog::enabled() && SHOW_HUD.load(Ordering::Relaxed)
}

/// Parse `--devlogs [PATH]`, `--no-devlogs`, `--devlogs-filter CSV` plus
/// `EO_DEVLOGS` / `EO_DEVLOGS_FILTER` env vars once at process start.
pub fn init_from_cli_and_env() {
    devlog::init_from_env();
    let args: Vec<String> = std::env::args().skip(1).collect();
    SHOW_HUD.store(drawer_requested(&args), Ordering::Relaxed);
    let mut enable = devlog::enabled();
    let mut path: Option<PathBuf> = devlog::log_path();
    let mut filter: Option<String> = std::env::var("EO_DEVLOGS_FILTER").ok();
    let mut cli_set = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--devlogs" => {
                enable = true;
                cli_set = true;
                if let Some(next) = args.get(i + 1)
                    && !next.starts_with('-')
                {
                    path = Some(PathBuf::from(next));
                    i += 1;
                }
            }
            "--no-devlogs" => {
                enable = false;
                cli_set = true;
            }
            "--devlogs-filter" => {
                enable = true;
                cli_set = true;
                if let Some(next) = args.get(i + 1) {
                    filter = Some(next.clone());
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if cli_set {
        RUN_OVERRIDE.store(true, Ordering::Relaxed);
        devlog::configure(enable, path.as_deref(), filter.as_deref());
    }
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
/// before `Ui` exists, unless `--devlogs` or `--no-devlogs` was set on the CLI.
pub fn apply_stored_bool(stored_on: bool) {
    if !RUN_OVERRIDE.load(Ordering::Relaxed) && !devlog::enabled() && stored_on {
        devlog::set_enabled(true);
    }
}

/// Apply the persisted `settings.player.devlogs` preference at window startup,
/// unless `--devlogs` or `--no-devlogs` was explicitly passed on the CLI.
pub fn apply_stored_setting(ui: &mut eo_ui::Ui) {
    if RUN_OVERRIDE.load(Ordering::Relaxed) || devlog::enabled() {
        // Mirror runtime CLI/env state into the UI toggle display without writing disk.
        ui.settings.player.devlogs = devlog::enabled();
    } else if ui.settings.player.devlogs {
        devlog::set_enabled(true);
    }
}

/// Sync runtime DevLogs state whenever the player changes Settings in the UI.
pub fn sync_from_ui_setting(ui_devlogs_on: bool) {
    if ui_devlogs_on != devlog::enabled() {
        devlog::set_enabled(ui_devlogs_on);
        if ui_devlogs_on {
            devlog::info(Channel::Ui, "DevLogs Mode enabled via Settings");
        }
    }
}

/// Handle live DevLogs keyboard shortcuts:
/// - `F9`: toggle DevLogs Mode on/off (and sync `ui.settings.player.devlogs` if present)
/// - `Shift+F9`: clear the on-screen DevLogs buffer
///
/// Returns `true` if the key event was handled.
pub fn handle_hotkey(code: KeyCode, shift: bool, ui: Option<&mut eo_ui::Ui>) -> bool {
    if code != KeyCode::F9 {
        return false;
    }
    if shift {
        devlog::clear();
        if devlog::enabled() {
            devlog::info(Channel::Ui, "cleared DevLogs buffer (Shift+F9)");
        }
        return true;
    }
    let now_on = devlog::toggle();
    if let Some(u) = ui {
        u.settings.player.devlogs = now_on;
        u.save_settings();
    } else {
        // With a hidden drawer we may never have allocated the settings UI.
        // Opening pause later must not undo a hotkey press.
        RUN_OVERRIDE.store(true, Ordering::Relaxed);
    }
    if now_on {
        devlog::info(Channel::Ui, "DevLogs Mode toggled ON (F9)");
    }
    true
}

/// Synchronize the live DevLogs ring buffer into `eo_ui::Ui::devlogs`.
///
/// Zero allocations when the drawer is hidden or no new log lines arrived since
/// the last frame.
pub fn sync_ui(ui: &mut eo_ui::Ui, last_seq: &mut u64) {
    if !hud_visible() {
        if ui.devlogs.visible || !ui.devlogs.lines.is_empty() {
            ui.devlogs.visible = false;
            ui.devlogs.lines.clear();
        }
        return;
    }
    let need_show = !ui.devlogs.visible;
    let updated = devlog::snapshot_if_changed(last_seq, 24);
    if !need_show && updated.is_none() {
        return;
    }
    let entries = match updated {
        Some(v) => v,
        None => {
            let (s, v) = devlog::recent(24);
            *last_seq = s;
            v
        }
    };
    ui.devlogs.visible = true;
    ui.devlogs.total = devlog::total_entries();
    ui.devlogs.filter = devlog::filter_summary();
    ui.devlogs.output = devlog::log_path().map(|p| format!("out: {}", p.display())).unwrap_or_default();
    ui.devlogs.lines = entries
        .into_iter()
        .map(|e| eo_ui::DevLogLine {
            time_s: e.time_s,
            level: match e.level {
                Level::Debug => eo_ui::DevLogLevel::Debug,
                Level::Info => eo_ui::DevLogLevel::Info,
                Level::Warn => eo_ui::DevLogLevel::Warn,
                Level::Error => eo_ui::DevLogLevel::Error,
            },
            tag: e.tag,
            message: e.message,
        })
        .collect();
}

/// Helper to seed a clean sample buffer when capturing `--capture-ui hud --devlogs`
/// if no lines have been logged yet.
pub fn seed_capture_preview_if_empty() {
    if !devlog::enabled() || devlog::total_entries() > 0 {
        return;
    }
    devlog::info(Channel::Gpu, "device ready adapter=\"Apple M5 Ultra\" backend=Metal timestamps=true");
    devlog::info(Channel::World, "loaded city data & scene (sf-core)");
    devlog::info(Channel::Stream, "streaming settled: kit=100% streets=100% props=ready");
    devlog::info(Channel::Sim, "player spawned on foot (SoMa)");
    devlog::warn(Channel::Perf, "hitch threshold=10.0ms active — monitoring live frames");
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn drawer_switches_are_independent_and_last_wins() {
        assert!(drawer_requested(&[]));
        assert!(drawer_requested(&["--no-devlogs".into()]));
        assert!(!drawer_requested(&["--no-devlogs-hud".into(), "--devlogs".into()]));
        assert!(drawer_requested(&["--no-devlogs-hud".into(), "--devlogs-hud".into()]));
        assert!(!drawer_requested(&["--devlogs-hud".into(), "--no-devlogs-hud".into()]));
    }
}
