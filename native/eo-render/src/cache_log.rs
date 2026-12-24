//! How often what the renderer keeps over frames was thrown away, and why.
//! Counted where it happens, read only when a status is asked for (the lab's
//! `cache_resets`). Totals since the process began; `frames` gives the rate.
//! An event costs one short lock, and there are at most a few a frame.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// (cache, cause) to (events, units rebuilt).
type Log = BTreeMap<(&'static str, &'static str), (u64, u64)>;

static EVENTS: Mutex<Log> = Mutex::new(BTreeMap::new());
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// `cache` lost `units` of its own kind (probes, pages, cells, texels) to `cause`.
pub(crate) fn note(cache: &'static str, cause: &'static str, units: u64) {
    add(&mut EVENTS.lock().unwrap_or_else(|e| e.into_inner()), cache, cause, units);
}

/// A screen history with no previous frame: the camera jumped, or something had dropped it
/// (first frame, resize, explicit loss, idle pass).
pub(crate) fn history(cache: &'static str, had_one: bool, texels: u64) {
    note(cache, if had_one { "camera jump" } else { "dropped" }, texels);
}

/// One rendered frame.
pub(crate) fn frame() {
    FRAMES.fetch_add(1, Ordering::Relaxed);
}

fn add(log: &mut Log, cache: &'static str, cause: &'static str, units: u64) {
    let row = log.entry((cache, cause)).or_default();
    row.0 += 1;
    row.1 += units;
}

fn json(log: &Log, frames: u64) -> serde_json::Value {
    let mut caches = serde_json::Map::new();
    for ((cache, cause), (events, units)) in log {
        let of = caches.entry(*cache).or_insert_with(|| serde_json::json!({}));
        of[*cause] = serde_json::json!({ "events": events, "units": units });
    }
    serde_json::json!({ "frames": frames, "caches": caches })
}

pub fn status() -> serde_json::Value {
    json(&EVENTS.lock().unwrap_or_else(|e| e.into_inner()), FRAMES.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_log_counts_events_and_units_by_cause() {
        let mut log = Log::new();
        add(&mut log, "sun_pages", "upload", 8);
        add(&mut log, "sun_pages", "upload", 3);
        add(&mut log, "sun_pages", "camera moved", 1);
        let v = json(&log, 120);
        assert_eq!(v["frames"], 120);
        assert_eq!(v["caches"]["sun_pages"]["upload"], serde_json::json!({ "events": 2, "units": 11 }));
        assert_eq!(v["caches"]["sun_pages"]["camera moved"]["events"], 1);
    }
}
