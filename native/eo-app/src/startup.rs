//! Where a launch's time goes before its first frame: each start-up phase
//! logs a `startup:` line and is kept, in order, for the bench report's
//! `load_ms.phases` (its milliseconds and when it ended after process start).
//! Phases on other threads overlap; the `ended_at_ms` column shows which of
//! them the load waited for.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static PROCESS_START: OnceLock<Instant> = OnceLock::new();
static PHASES: Mutex<Vec<Phase>> = Mutex::new(Vec::new());

struct Phase {
    name: String,
    ms: f64,
    /// After process start (None: a step measured inside another phase).
    ended_at_ms: Option<f64>,
}

/// The process clock's zero (main's first line).
pub fn set_process_start(t: Instant) {
    let _ = PROCESS_START.set(t);
}

/// Milliseconds from process start to `t`.
pub fn at_ms(t: Instant) -> f64 {
    PROCESS_START.get().map_or(0.0, |s| t.saturating_duration_since(*s).as_secs_f64() * 1e3)
}

fn keep(phase: Phase) {
    PHASES.lock().unwrap_or_else(|e| e.into_inner()).push(phase);
}

/// Phase `name` began at `began` and ended now: log and keep it. Returns its milliseconds.
pub fn phase(name: &str, began: Instant) -> f64 {
    let now = Instant::now();
    let ms = (now - began).as_secs_f64() * 1e3;
    let ended = at_ms(now);
    eprintln!("startup: {name} {ms:.0} ms (ended {ended:.0} ms after process start)");
    keep(Phase { name: name.to_string(), ms, ended_at_ms: Some(ended) });
    ms
}

/// Keep the steps of phase `group` measured elsewhere (`group/step`, milliseconds).
pub fn steps<'a>(group: &str, steps: impl IntoIterator<Item = (&'a str, f64)>) {
    for (step, ms) in steps {
        keep(Phase { name: format!("{group}/{step}"), ms, ended_at_ms: None });
    }
}

/// The main thread's laps through the load: each lap is a phase from the previous one's end.
pub struct Laps(Instant);

impl Laps {
    pub fn new() -> Self {
        Self(Instant::now())
    }

    /// The load's thread reached `name`: the phase since the last lap.
    pub fn lap(&mut self, name: &str) {
        phase(name, self.0);
        self.0 = Instant::now();
    }
}

/// The phases kept so far, in the order they ended.
pub fn report() -> serde_json::Value {
    let phases = PHASES.lock().unwrap_or_else(|e| e.into_inner());
    serde_json::Value::Array(phases.iter().map(|p| serde_json::json!({ "phase": p.name, "ms": p.ms, "ended_at_ms": p.ended_at_ms })).collect())
}

/// (`--no-load-tile-hold`) Off: the street world's tile caches take the play
/// budgets when the structures' joins hand it over (eo-structures
/// `set_hand_over_loading`), as before.
static TILE_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// The street world held loading, and since when.
static HELD: Mutex<Option<(std::sync::Arc<eo_street::StreetWorld>, Instant)>> = Mutex::new(None);
static HOLDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A hold is given up this long (s) after it began, settled or not.
const TILE_HOLD_MAX_S: f64 = 600.0;

/// (`--tile-release-steps`, off) the release a few tiles at a time, so neither
/// a cache's lock nor the allocator is held long while frames are drawn.
pub const TILE_RELEASE_SWITCHES: [&str; 2] = ["--tile-release-steps", "--no-tile-release-steps"];

fn release_in_steps() -> bool {
    std::env::args().filter(|a| TILE_RELEASE_SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == TILE_RELEASE_SWITCHES[0])
}

pub fn set_tile_hold(on: bool) {
    TILE_HOLD.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn tile_hold() -> bool {
    TILE_HOLD.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn street_setup(raw: &[String]) -> (bool, bool) {
    (crate::last_switch_in(raw, "driveway-groups").unwrap_or(true),
     crate::last_switch_in(raw, "load-tile-hold").unwrap_or(true))
}

pub(crate) fn apply_street_setup(raw: &[String]) {
    let (groups, hold) = street_setup(raw);
    eo_street::set_grouped_fit(groups);
    set_tile_hold(hold);
}

/// (with `tile_hold`) Keep the street world's tile caches loading (eo-street
/// `set_tile_caches_loading`: larger budgets, no idle rule) until streaming
/// first settles (`release_street_tiles`): the load's city-wide sweeps (the
/// plazas and streetcar rails, the shop lights, the outcrops, the distant
/// trees) share the tiles the joins built instead of building each again for
/// every sweep and every neighbour. A tile is the same whoever builds it and
/// when; only how often it is built changes, and the steady state after the
/// release keeps the play budgets as before.
pub fn hold_street_tiles(sw: &std::sync::Arc<eo_street::StreetWorld>) {
    if !tile_hold() {
        return;
    }
    sw.set_tile_caches_loading(true);
    *HELD.lock().unwrap_or_else(|e| e.into_inner()) = Some((sw.clone(), Instant::now()));
    HOLDING.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// A street world is held (`hold_street_tiles`) and not yet released.
pub fn street_tiles_held() -> bool {
    HOLDING.load(std::sync::atomic::Ordering::Relaxed)
}

/// The held street world back to the play budgets once `settled` (streaming
/// round the camera resident) or `TILE_HOLD_MAX_S` after the hold began.
pub fn release_street_tiles(settled: bool) {
    if !HOLDING.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let Some((_, since)) = held.as_ref() else { return };
    let held_s = since.elapsed().as_secs_f64();
    if !settled && held_s < TILE_HOLD_MAX_S {
        return;
    }
    let Some((sw, _)) = held.take() else { return };
    HOLDING.store(false, std::sync::atomic::Ordering::Relaxed);
    drop(held);
    let why = if settled { "streaming settled" } else { "held too long" };
    // Off the caller's thread (the render thread's pump): the cut forgets
    // thousands of tiles and frees gigabytes, which is no frame's work.
    let release = move |sw: std::sync::Arc<eo_street::StreetWorld>| {
        let before = sw.tile_caches_line();
        let t = Instant::now();
        if release_in_steps() {
            sw.release_tile_caches_in_steps();
        } else {
            sw.set_tile_caches_loading(false);
        }
        eprintln!(
            "startup: street tile caches to the play budgets at {:.0} ms ({why}, held {held_s:.0} s; {:.1} ms on {}): {before}",
            at_ms(t),
            t.elapsed().as_secs_f64() * 1e3,
            std::thread::current().name().unwrap_or("an unnamed thread")
        );
    };
    let on_thread = sw.clone();
    if std::thread::Builder::new().name("street-tile-release".into()).spawn(move || release(on_thread)).is_err() {
        release(sw);
    }
}
