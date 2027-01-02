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
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

pub const SWITCHES: [&str; 2] = ["--one-light-cache", "--no-one-light-cache"];
pub(crate) const COMPOSITE: u32 = 1;
pub(crate) const MISS: u32 = 2;
pub(crate) const REFLECTION: u32 = 4;
pub(crate) const HERO: u32 = 8;
pub(crate) const STOP: u32 = 16;
pub(crate) const FEED: u32 = 64;
/// The feed reads the sky visibility grids (sky_visibility.rs) instead of not running.
pub(crate) const SKY: u32 = 128;
/// What has to be moved off the probes and cards before they may stop.
const STOP_NEEDS: u32 = STOP | COMPOSITE | MISS | REFLECTION | HERO | FEED;
/// cell_lookup.wgsl `BR_SIZES`.
pub(crate) const SIZES: u32 = 32;
const ALL: u32 = COMPOSITE | MISS | REFLECTION | HERO | STOP | SIZES | FEED | SKY;
/// In force until the lab says otherwise: neither the probes stopped nor the feed off them
/// (64 and 128 lose a room's light indoors until the sky grids carry it).
const DEFAULT: u32 = COMPOSITE | MISS | REFLECTION | HERO | SIZES;
const _: () = assert!(DEFAULT == 47);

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
    crate::lab::toggle_u32("one_light_cache", DEFAULT) & ALL
}

/// Frames the probes need to fill again after a stop: 16128 of them, 1024 a frame.
pub(crate) const WARM_FRAMES: u32 = 16;

/// Whether every reader that can be moved off the probes and cards is: the bits, and the
/// bounce by one ray itself (`bounce_by_ray` 1; its other values ask the probes).
fn moved(bits: u32, bounce_mode: u32) -> bool {
    bits & STOP_NEEDS == STOP_NEEDS && bounce_mode == 1
}

/// The bits the kernels read. `STOP` keeps the gather off the cards and the probes wherever
/// its readers are moved, near the sea as inland, so the land's light does not depend on
/// whether the probes run.
fn card_bits_of(bits: u32, bounce_mode: u32) -> u32 {
    if moved(bits, bounce_mode) { bits } else { bits & !STOP }
}

/// What a frame does with the probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    /// The probes, cards and radiosity are not updated.
    pub idle: bool,
    /// Water and the light field can read probes once they fill after a stop.
    pub probes_ready: bool,
}

/// A sky feed can fall back to the ordinary probes only while those are ready.
/// Grids filled for haze alone never replace the ordinary feed.
pub(crate) fn feed_available(bits: u32, probes_ready: bool, grid_ready: bool) -> bool {
    if bits & FEED == 0 { probes_ready } else { bits & SKY != 0 && (grid_ready || probes_ready) }
}

/// `sea`: the water's irradiance may be needed soon (water/irradiance.rs `wants_probes`),
/// the one reader left. `awake`: frames the probes have run since they last stopped, and
/// what it is after this frame.
fn choose(moved: bool, sea: bool, awake: u32, update: bool) -> (Choice, u32) {
    let idle = moved && !sea;
    let choice = Choice { idle, probes_ready: !idle && update && awake >= WARM_FRAMES };
    (choice, if idle { 0 } else { awake.saturating_add(u32::from(update)) })
}

static AWAKE: AtomicU32 = AtomicU32::new(u32::MAX);
static IDLE: AtomicBool = AtomicBool::new(false);
static IDLE_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Once a frame, before the probes' update.
pub(crate) fn frame_choice(sea: bool, update: bool) -> Choice {
    let (choice, awake) = choose(moved(bits(), crate::bounce_by_ray::mode()), sea, AWAKE.load(Ordering::Relaxed), update);
    AWAKE.store(awake, Ordering::Relaxed);
    IDLE.store(choice.idle, Ordering::Relaxed);
    if choice.idle {
        IDLE_FRAMES.fetch_add(1, Ordering::Relaxed);
    }
    choice
}

pub(crate) fn card_bits() -> u32 {
    card_bits_of(bits(), crate::bounce_by_ray::mode())
}

/// Whether the probes are stopped now and for how many frames they were; `null` without the
/// switch.
pub fn status() -> serde_json::Value {
    if !launched() {
        return serde_json::Value::Null;
    }
    serde_json::json!({ "bits": bits(), "readers_moved": moved(bits(), crate::bounce_by_ray::mode()), "idle": IDLE.load(Ordering::Relaxed), "idle_frames": IDLE_FRAMES.load(Ordering::Relaxed) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_light_cache_stops_only_with_every_reader_moved() {
        assert!(moved(ALL, 1));
        // the composite, the misses, the reflections, the floor, the feed: each one left holds them
        for bit in [STOP, COMPOSITE, MISS, REFLECTION, HERO, FEED] {
            assert!(!moved(ALL & !bit, 1), "bit {bit}");
            assert_eq!(card_bits_of(ALL & !bit, 1) & STOP, 0, "bit {bit}");
        }
        assert!(moved(ALL & !SIZES, 1));
        // the bounce asking the probes holds them too
        assert!(!moved(ALL, 0) && !moved(ALL, 2));
    }

    /// Inland: stopped. The sea near: running, the gather still off the cards and probes, the
    /// water without them until they have filled.
    #[test]
    fn one_light_cache_a_cut_to_the_shore_waits_for_the_probes() {
        let (inland, mut awake) = choose(true, false, u32::MAX, true);
        assert_eq!(inland, Choice { idle: true, probes_ready: false });
        for frame in 0..WARM_FRAMES + 2 {
            let (now, next) = choose(true, true, awake, true);
            assert!(!now.idle, "frame {frame}");
            assert_eq!(now.probes_ready, frame >= WARM_FRAMES, "frame {frame}");
            awake = next;
        }
        // the land's source is the same inland and at the shore
        assert_ne!(card_bits_of(ALL, 1) & STOP, 0);
        // nothing moved: as before from the first frame
        assert_eq!(choose(false, false, u32::MAX, true).0, Choice { idle: false, probes_ready: true });
    }

    #[test]
    fn one_light_cache_grid_fallback_requires_ready_probes() {
        let (stopped, awake) = choose(true, false, u32::MAX, true);
        let warming = choose(true, true, awake, true).0;
        for state in [stopped, warming] {
            assert!(!feed_available(ALL, state.probes_ready, false));
            assert!(feed_available(ALL, state.probes_ready, true));
            assert!(!feed_available(DEFAULT, state.probes_ready, true));
        }
        // Skipped probe updates cannot complete the warm-up.
        let (skipped, next) = choose(true, true, WARM_FRAMES - 1, false);
        assert!(!skipped.probes_ready);
        assert!(!choose(true, true, next, true).0.probes_ready);
        assert!(!choose(true, true, WARM_FRAMES, false).0.probes_ready);
        let ready = choose(true, true, WARM_FRAMES, true).0.probes_ready;
        assert!(feed_available(ALL, ready, false));
        assert!(feed_available(DEFAULT, ready, false));
        assert!(feed_available(0, ready, false));
        assert!(!feed_available(ALL & !SKY, ready, true));
    }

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
