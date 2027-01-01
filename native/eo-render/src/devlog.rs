//! Unified runtime DevLogs mode (`--devlogs` / `EO_DEVLOGS=1` / in-game `F9` / UI toggle).
//!
//! Zero-overhead when disabled (one relaxed atomic load; no string formatting
//! or allocations). When enabled, captures all engine debug messages across
//! subsystems into a live ring buffer (for the in-game DevLogs HUD drawer),
//! mirrors them to `stderr`, and optionally appends/flushes them to a log file.
//!
//! Turning DevLogs mode on also activates [`crate::perf_log`] (all 8 `[PERF:*]`
//! tags, 10 ms hitch threshold by default) and mirrors every `[PERF:*]` line
//! into the same chronological stream and HUD drawer.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::perf_log;

/// Maximum number of recent entries retained in the in-memory ring buffer for
/// the live HUD drawer.
pub const RING_CAPACITY: usize = 256;

/// Severity level for a DevLog entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Level {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
}

impl Level {
    pub const fn as_str(self) -> &'static str {
        match self {
            Level::Debug => "DBG",
            Level::Info => "INF",
            Level::Warn => "WRN",
            Level::Error => "ERR",
        }
    }
}

/// Subsystem channel bitmask (`[DEV:<CHANNEL>]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Channel {
    Perf = 1 << 0,
    Gpu = 1 << 1,
    Stream = 1 << 2,
    Assets = 1 << 3,
    World = 1 << 4,
    Sim = 1 << 5,
    Ui = 1 << 6,
    Audio = 1 << 7,
    Net = 1 << 8,
    App = 1 << 9,
}

impl Channel {
    pub const ALL_BITS: u32 = (1 << 10) - 1;

    pub const ALL: [Channel; 10] = [
        Channel::Perf,
        Channel::Gpu,
        Channel::Stream,
        Channel::Assets,
        Channel::World,
        Channel::Sim,
        Channel::Ui,
        Channel::Audio,
        Channel::Net,
        Channel::App,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Channel::Perf => "PERF",
            Channel::Gpu => "GPU",
            Channel::Stream => "STREAM",
            Channel::Assets => "ASSETS",
            Channel::World => "WORLD",
            Channel::Sim => "SIM",
            Channel::Ui => "UI",
            Channel::Audio => "AUDIO",
            Channel::Net => "NET",
            Channel::App => "APP",
        }
    }

    fn bit_from_token(tok: &str) -> Option<u32> {
        match tok {
            "perf" | "timing" | "timings" => Some(Channel::Perf as u32),
            "gpu" | "render" | "shader" | "shaders" => Some(Channel::Gpu as u32),
            "stream" | "streaming" => Some(Channel::Stream as u32),
            "assets" | "asset" | "io" => Some(Channel::Assets as u32),
            "world" | "scene" | "sky" | "water" => Some(Channel::World as u32),
            "sim" | "player" | "traffic" | "agents" | "props" => Some(Channel::Sim as u32),
            "ui" | "hud" | "settings" => Some(Channel::Ui as u32),
            "audio" | "sound" => Some(Channel::Audio as u32),
            "net" | "network" => Some(Channel::Net as u32),
            "app" | "core" | "sys" => Some(Channel::App as u32),
            _ => None,
        }
    }

    /// Parse a comma/pipe/space-separated channel list.
    ///
    /// Supports `all`/`*`, `none`/`off`, subsystem aliases, and exclusions
    /// prefixed with `-` or `!` (for example `all,-stream`).
    pub fn parse_mask(csv: &str) -> u32 {
        let mut mask = 0u32;
        let mut saw_positive = false;
        let mut excludes = 0u32;
        for raw in csv.split([',', '|', ' ']) {
            let tok = raw.trim().to_ascii_lowercase();
            if tok.is_empty() {
                continue;
            }
            if let Some(rest) = tok.strip_prefix('-').or_else(|| tok.strip_prefix('!')) {
                if let Some(b) = Self::bit_from_token(rest) {
                    excludes |= b;
                }
                continue;
            }
            match tok.as_str() {
                "all" | "*" => {
                    mask = Self::ALL_BITS;
                    saw_positive = true;
                }
                "none" | "off" => {
                    mask = 0;
                    saw_positive = true;
                }
                other => {
                    if let Some(b) = Self::bit_from_token(other) {
                        mask |= b;
                        saw_positive = true;
                    }
                }
            }
        }
        let base = if saw_positive { mask } else { Self::ALL_BITS };
        base & !excludes
    }

    /// Short human-readable summary of a channel mask (e.g. `"ALL"` or `"GPU,SIM,UI"`).
    pub fn format_mask(mask: u32) -> String {
        if mask == 0 {
            return "NONE".to_string();
        }
        if (mask & Self::ALL_BITS) == Self::ALL_BITS {
            return "ALL".to_string();
        }
        Self::ALL
            .iter()
            .filter(|&&c| (mask & (c as u32)) != 0)
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// One captured log line in the in-memory DevLogs ring buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub seq: u64,
    pub time_s: f64,
    pub level: Level,
    pub tag: String,
    pub message: String,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static CHANNEL_MASK: AtomicU32 = AtomicU32::new(Channel::ALL_BITS);
static SEQ: AtomicU64 = AtomicU64::new(0);
static TOTAL_COUNT: AtomicU64 = AtomicU64::new(0);
static AUTO_PERF_LOG: AtomicBool = AtomicBool::new(false);
static START_TIME: OnceLock<Instant> = OnceLock::new();
static STATE: OnceLock<Mutex<DevLogState>> = OnceLock::new();

struct DevLogState {
    ring: VecDeque<Entry>,
    file: Option<File>,
    path: Option<PathBuf>,
    also_stderr: bool,
}

fn state() -> &'static Mutex<DevLogState> {
    STATE.get_or_init(|| {
        Mutex::new(DevLogState {
            ring: VecDeque::with_capacity(RING_CAPACITY),
            file: None,
            path: None,
            also_stderr: true,
        })
    })
}

fn start_time() -> Instant {
    *START_TIME.get_or_init(Instant::now)
}

/// Fast check: true if DevLogs mode is currently active.
#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Fast check: true if DevLogs mode is active and `channel` is enabled in the filter.
#[inline]
pub fn channel_on(channel: Channel) -> bool {
    enabled() && (CHANNEL_MASK.load(Ordering::Relaxed) & (channel as u32)) != 0
}

/// Current monotonic revision counter (increments on every emit or clear).
#[inline]
pub fn seq() -> u64 {
    SEQ.load(Ordering::Acquire)
}

/// Total number of log entries recorded while DevLogs mode has been active.
#[inline]
pub fn total_entries() -> u64 {
    TOTAL_COUNT.load(Ordering::Relaxed)
}

/// Active channel filter bitmask.
pub fn channel_mask() -> u32 {
    CHANNEL_MASK.load(Ordering::Relaxed)
}

/// Human-readable active channel filter summary (e.g. `"ALL"`).
pub fn filter_summary() -> String {
    Channel::format_mask(CHANNEL_MASK.load(Ordering::Relaxed))
}

/// Configured DevLogs output file path, if any.
pub fn log_path() -> Option<PathBuf> {
    state().lock().ok().and_then(|s| s.path.clone())
}

/// Configure DevLogs mode from CLI flags or environment variables.
///
/// When `enable` is `true` and `Channel::Perf` is enabled in the filter,
/// automatically enables [`crate::perf_log`] (unless already enabled explicitly)
/// with all `[PERF:*]` tags and a `10.0 ms` hitch threshold so frame timings,
/// shader compiles, draws, hitches, and sync stalls flow into DevLogs.
pub fn configure(enable: bool, file_path: Option<&Path>, filter_csv: Option<&str>) {
    let _ = start_time();
    let mask = filter_csv.map(Channel::parse_mask).unwrap_or(Channel::ALL_BITS);
    CHANNEL_MASK.store(mask, Ordering::Relaxed);
    if let Some(path) = file_path {
        open_file(path);
    }
    set_enabled(enable);
}

fn open_file(path: &Path) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    match OpenOptions::new().create(true).append(true).open(path) {
        Ok(f) => {
            if let Ok(mut s) = state().lock() {
                s.file = Some(f);
                s.path = Some(path.to_path_buf());
            }
        }
        Err(e) => {
            eprintln!("[DEV:APP][ERR] failed to open devlogs file {}: {e}", path.display());
        }
    }
}

/// Enable or disable DevLogs mode live (used by CLI startup, `F9`, and UI Settings).
pub fn set_enabled(on: bool) {
    let _ = start_time();
    let was = ENABLED.swap(on, Ordering::SeqCst);
    if on {
        let mask = CHANNEL_MASK.load(Ordering::Relaxed);
        if (mask & (Channel::Perf as u32)) != 0 && !perf_log::enabled() {
            // Do not pass the devlog file path to perf_log so record_perf_mirror
            // writes perf lines into devlog's file exactly once without duplicate handles.
            perf_log::configure(true, None, Some("all"), Some(10.0), None);
            AUTO_PERF_LOG.store(true, Ordering::Relaxed);
        }
        if !was {
            let filter = filter_summary();
            let dst = log_path().map(|p| p.display().to_string()).unwrap_or_else(|| "stderr+hud".into());
            emit(Channel::App, Level::Info, &format!("devlogs ON filter={filter} out={dst}"));
        }
    } else {
        if was {
            // Emit one final line before going silent (direct write to stderr/file).
            let elapsed = start_time().elapsed().as_secs_f64();
            let line = format!("+{elapsed:8.3}s [DEV:APP][INF] devlogs OFF\n");
            if let Ok(mut s) = state().lock() {
                if s.also_stderr {
                    let _ = std::io::stderr().write_all(line.as_bytes());
                }
                if let Some(f) = s.file.as_mut() {
                    let _ = f.write_all(line.as_bytes());
                    let _ = f.flush();
                }
            }
        }
        if AUTO_PERF_LOG.swap(false, Ordering::Relaxed) {
            perf_log::configure(false, None, None, None, None);
        }
    }
}

/// Toggle DevLogs mode on/off and return the new state.
pub fn toggle() -> bool {
    let next = !enabled();
    set_enabled(next);
    next
}

/// Clear all entries from the in-memory HUD ring buffer.
pub fn clear() {
    if let Ok(mut s) = state().lock() {
        s.ring.clear();
    }
    SEQ.fetch_add(1, Ordering::Release);
}

/// Initialize DevLogs mode from `EO_DEVLOGS` and `EO_DEVLOGS_FILTER`.
///
/// `EO_DEVLOGS` values:
/// - unset / `0` / `false` / `off` / `no`: disabled
/// - `1` / `true` / `on` / `yes` / `stderr`: enabled (stderr + HUD drawer)
/// - any other non-empty string: enabled and appended to that file path (plus stderr + HUD)
pub fn init_from_env() {
    let output = crate::perf_log::LogOutput::from_env("EO_DEVLOGS");
    if !output.enabled {
        return;
    }
    let filter = std::env::var("EO_DEVLOGS_FILTER").ok();
    configure(true, output.path.as_deref(), filter.as_deref());
}

fn push_ring_locked(s: &mut DevLogState, time_s: f64, level: Level, tag: String, message: String) -> u64 {
    let id = TOTAL_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if s.ring.len() >= RING_CAPACITY {
        s.ring.pop_front();
    }
    s.ring.push_back(Entry { seq: id, time_s, level, tag, message });
    SEQ.fetch_add(1, Ordering::Release);
    id
}

/// Emit a DevLog entry if DevLogs mode and `channel` are active.
pub fn emit(channel: Channel, level: Level, msg: &str) {
    if !channel_on(channel) {
        return;
    }
    let elapsed = start_time().elapsed().as_secs_f64();
    let tag = format!("DEV:{}", channel.as_str());
    let line = format!("+{elapsed:8.3}s [{tag}][{}] {msg}\n", level.as_str());
    if let Ok(mut s) = state().lock() {
        push_ring_locked(&mut s, elapsed, level, tag, msg.to_string());
        if s.also_stderr {
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
        if let Some(f) = s.file.as_mut() {
            let _ = f.write_all(line.as_bytes());
            let _ = f.flush();
        }
    }
}

#[inline]
pub fn debug(channel: Channel, msg: &str) {
    emit(channel, Level::Debug, msg);
}

#[inline]
pub fn info(channel: Channel, msg: &str) {
    emit(channel, Level::Info, msg);
}

#[inline]
pub fn warn(channel: Channel, msg: &str) {
    emit(channel, Level::Warn, msg);
}

#[inline]
pub fn error(channel: Channel, msg: &str) {
    emit(channel, Level::Error, msg);
}

/// Mirror a `[PERF:<TAG>]` line into DevLogs' in-memory ring buffer and
/// DevLogs file sink (when distinct from `perf_log`'s own file sink).
/// Called internally by [`crate::perf_log::emit`]; never double-prints to stderr.
pub(crate) fn record_perf_mirror(time_s: f64, perf_tag: &str, level: Level, msg: &str, perf_file_path: Option<&Path>) {
    if !channel_on(Channel::Perf) {
        return;
    }
    let tag = format!("PERF:{perf_tag}");
    if let Ok(mut s) = state().lock() {
        push_ring_locked(&mut s, time_s, level, tag, msg.to_string());
        let same_file = match (s.path.as_deref(), perf_file_path) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
        if !same_file
            && let Some(f) = s.file.as_mut()
        {
            let line = format!("+{time_s:8.3}s [PERF:{perf_tag}] {msg}\n");
            let _ = f.write_all(line.as_bytes());
            let _ = f.flush();
        }
    }
}

/// Return up to `max` newest entries alongside the current sequence number.
pub fn recent(max: usize) -> (u64, Vec<Entry>) {
    let cur = seq();
    let Ok(s) = state().lock() else {
        return (cur, Vec::new());
    };
    let n = s.ring.len();
    let skip = n.saturating_sub(max);
    (cur, s.ring.iter().skip(skip).cloned().collect())
}

/// Snapshot up to `max` newest entries only if the log changed since `last_seq`.
pub fn snapshot_if_changed(last_seq: &mut u64, max: usize) -> Option<Vec<Entry>> {
    let cur = seq();
    if cur == *last_seq {
        return None;
    }
    let (now, entries) = recent(max);
    *last_seq = now;
    Some(entries)
}

/// Lazily format and emit a DevLog message only when the channel is enabled.
#[macro_export]
macro_rules! devlog_msg {
    ($ch:expr, $lvl:expr, $($arg:tt)*) => {{
        if $crate::devlog::channel_on($ch) {
            $crate::devlog::emit($ch, $lvl, &format!($($arg)*));
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_mask_parsing_and_exclusions() {
        assert_eq!(Channel::parse_mask("all"), Channel::ALL_BITS);
        assert_eq!(Channel::parse_mask("*"), Channel::ALL_BITS);
        assert_eq!(Channel::parse_mask("none"), 0);
        assert_eq!(Channel::parse_mask("off"), 0);
        assert_eq!(Channel::parse_mask("gpu,sim,ui"), (Channel::Gpu as u32) | (Channel::Sim as u32) | (Channel::Ui as u32));
        assert_eq!(Channel::parse_mask("render|player|hud"), (Channel::Gpu as u32) | (Channel::Sim as u32) | (Channel::Ui as u32));
        assert_eq!(Channel::parse_mask("all,-stream,-audio"), Channel::ALL_BITS & !((Channel::Stream as u32) | (Channel::Audio as u32)));
        assert_eq!(Channel::parse_mask("-stream"), Channel::ALL_BITS & !(Channel::Stream as u32));
        assert_eq!(Channel::format_mask(Channel::ALL_BITS), "ALL");
        assert_eq!(Channel::format_mask(0), "NONE");
        assert_eq!(Channel::format_mask((Channel::Gpu as u32) | (Channel::Ui as u32)), "GPU,UI");
    }

    #[test]
    fn ring_buffer_mirror_and_live_toggle() {
        // Silence stderr during unit test to keep test output tidy.
        if let Ok(mut s) = state().lock() {
            s.also_stderr = false;
        }
        clear();
        let mut cursor = seq();
        assert!(snapshot_if_changed(&mut cursor, 16).is_none());

        configure(true, None, Some("all"));
        assert!(enabled());
        assert!(perf_log::enabled(), "enabling devlogs with Perf channel activates perf_log");

        info(Channel::Sim, "spawned player");
        warn(Channel::Stream, "arena near capacity");
        perf_log::emit(perf_log::Tag::Gpu, "gpu_tot=8.12ms");

        let lines = snapshot_if_changed(&mut cursor, 16).expect("entries recorded");
        assert!(lines.iter().any(|e| e.tag == "DEV:SIM" && e.message.contains("spawned player")));
        assert!(lines.iter().any(|e| e.tag == "DEV:STREAM" && e.level == Level::Warn));
        assert!(lines.iter().any(|e| e.tag == "PERF:GPU" && e.message.contains("gpu_tot=8.12ms")));
        assert!(snapshot_if_changed(&mut cursor, 16).is_none());

        clear();
        let after_clear = snapshot_if_changed(&mut cursor, 16).expect("clear bumps seq");
        assert!(after_clear.is_empty());

        set_enabled(false);
        assert!(!enabled());
        assert!(!perf_log::enabled(), "disabling devlogs turns off auto-enabled perf_log");
    }
}
