//! `--one-light-cache` (lab toggle `one_light_cache`, a sum of bits; with `--bounce-by-ray`):
//! the readers of the old light caches that the hit cells can do without.
//!
//! 1: the composite does not ask the world probes; it has no traced scene, so the answer it
//! gets is zero (rt_composite.wgsl). 2: a gather ray that missed everything does not ask them
//! either: it has the sky itself (lumen/one_light_cache.wgsl). 4: the reflections' hits read
//! the gather's cell there (rt_reflect.rs `reads_cells`). 8: the floor bounce on close people
//! reads cells along fixed directions (people_hero_bounce_light_cells.wgsl). 32: the lookup
//! tries two more sizes and refuses coarse cells past a metre (lumen/cell_lookup.wgsl). Counted in the lab's
//! `rendering.one_light_cache` (rays of the listed misses, how many the probes would answer,
//! and the light with and without their answer, while bit 2 is off).
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const SWITCHES: [&str; 2] = ["--one-light-cache", "--no-one-light-cache"];
pub(crate) const COMPOSITE: u32 = 1;
pub(crate) const MISS: u32 = 2;
pub(crate) const REFLECTION: u32 = 4;
pub(crate) const HERO: u32 = 8;
pub(crate) const STOP: u32 = 16;
pub(crate) const FEED: u32 = 64;
/// What has to be moved off the probes and cards before they may stop.
const STOP_NEEDS: u32 = STOP | MISS | REFLECTION | HERO | FEED;
/// cell_lookup.wgsl `BR_SIZES`.
pub(crate) const SIZES: u32 = 32;
const ALL: u32 = COMPOSITE | MISS | REFLECTION | HERO | STOP | SIZES | FEED;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// The launch names it, and `--bounce-by-ray` with it.
pub(crate) fn launched() -> bool {
    #[cfg(test)]
    if FORCED.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args())) && crate::bounce_by_ray::launched()
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// (tests) Build with this switch and `--bounce-by-ray` inside `body`.
#[cfg(test)]
pub(crate) fn with_launched<R>(body: impl FnOnce() -> R) -> R {
    FORCED.with(|f| f.set(true));
    let out = crate::bounce_by_ray::with_launched(body);
    FORCED.with(|f| f.set(false));
    out
}

/// The bits in force; none without the switch.
pub(crate) fn bits() -> u32 {
    if !launched() {
        return 0;
    }
    crate::lab::toggle_u32("one_light_cache", ALL) & ALL
}

/// Whether this frame's probes, cards and radiosity are stopped (`set_idle`).
static IDLE: AtomicBool = AtomicBool::new(false);
static IDLE_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Once a frame, before the probes' update: whether nobody reads them or the cards in it.
/// `sea` is true where the water's irradiance may be needed soon (water/irradiance.rs
/// `wants_probes`), its one reader left.
pub(crate) fn set_idle(sea: bool) -> bool {
    let idle = bits() & STOP_NEEDS == STOP_NEEDS && !sea;
    IDLE.store(idle, Ordering::Relaxed);
    if idle {
        IDLE_FRAMES.fetch_add(1, Ordering::Relaxed);
    }
    idle
}

/// The bits the kernels read: `STOP` only in a frame in which the probes and cards do stop,
/// so a kernel reads them whenever they run.
pub(crate) fn card_bits() -> u32 {
    let bits = bits();
    if IDLE.load(Ordering::Relaxed) { bits } else { bits & !STOP }
}

/// Frames the probes and cards were stopped since the game started; `null` without the switch.
pub fn status() -> serde_json::Value {
    if !launched() {
        return serde_json::Value::Null;
    }
    serde_json::json!({ "bits": bits(), "idle": IDLE.load(Ordering::Relaxed), "idle_frames": IDLE_FRAMES.load(Ordering::Relaxed) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_light_cache_is_off_until_named() {
        let [on, off] = SWITCHES;
        assert!(!requested(["--lumen"].iter()));
        assert!(requested([off, on].iter()));
        assert!(!requested([on, off].iter()));
        assert_eq!(bits(), 0);
    }

    /// The composite's read of the world probes is behind `restir.z`, and only where that
    /// read is zero anyway: its visibility test is the `false` that no traced scene filled.
    #[test]
    fn one_light_cache_composite_read_is_zero_and_skipped() {
        let read = "((rc_view.restir.z < 0.5 && !rt_gi_applied";
        let zero = "/* lrc:visibility */ return false;";
        crate::radiance_cache::with_lumen_radiance_cache(true, || {
            let look = crate::look::ShaderFeatures {
                rt_gi: true, light_field: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE
            };
            crate::look::with_shader_features(look, || {
                assert!(!crate::rt_composite::shader_source().contains(read));
                with_launched(|| {
                    let on = crate::rt_composite::shader_source();
                    assert!(on.contains(read) && on.contains(zero));
                    let module = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap();
                });
            });
        });
    }
}
