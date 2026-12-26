//! `--light-by-cause` (lab toggle `light_by_cause`): what would have to relight the hit cells.
//!
//! Where light can have changed is told, not guessed: the parts of the engine that change it
//! note a box and the kind of cause (`note`, `everywhere`), and once a frame the boxes are
//! stamped into cubes of 4 m that the hit cache's kernels read (`hit_cache.wgsl` `hit:cause`).
//! Toggle 1 counts, of the full cells lit again, how many lie in a stamped cube, by kind, and
//! changes no light. Toggle 2 relights those at once, their means starting again, and lets the
//! rest rest up to 256 frames. Counted in the lab's `rendering.light_by_cause`.
//!
//! The causes noted: lamp records written (shop, interior and garage lamps), the sun turning,
//! the traced static set changing, moving structures (doors), vehicles that are not parked and
//! people, and those movers' shadows toward the sun. Not noted yet: the headlamps' reach, the
//! street and signal lamps, a lamp's flicker on the card, the weather, and a neighbour cell
//! whose light changed much (only the card knows it). Mode 2 leaves those to the trickle.
use crate::city_counts::Ring;
use glam::Vec3;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 2] = ["--light-by-cause", "--no-light-by-cause"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// The launch names it: the kernels and their buffer hold the count.
pub(crate) fn launched() -> bool {
    #[cfg(test)]
    if FORCED.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// (tests) Build with the switch inside `body`.
#[cfg(test)]
pub(crate) fn with_launched<R>(body: impl FnOnce() -> R) -> R {
    FORCED.with(|f| f.set(true));
    let out = body();
    FORCED.with(|f| f.set(false));
    out
}

/// 0 off, 1 count, 2 relight by cause.
pub(crate) fn mode() -> u32 {
    if !launched() {
        return 0;
    }
    crate::lab::toggle_u32("light_by_cause", 1).min(2)
}

pub(crate) const KINDS: [&str; 6] = ["lamp_write", "sun_or_sky", "static_box", "mover", "mover_sun_shadow", "neighbour_change"];
pub(crate) const LAMP: u32 = 0;
pub(crate) const SUN: u32 = 1;
pub(crate) const STATIC: u32 = 2;
pub(crate) const MOVER: u32 = 3;
const SHADOW: u32 = 4;

const CUBES: usize = 32_768;
const CUBE_M: f32 = 4.0;
/// A box over more cubes than this counts for everywhere.
const MOST_CUBES: i64 = 4096;
/// Boxes a frame; more count for everywhere.
const MOST_BOXES: usize = 4096;
/// The longest a mover's shadow is followed.
const SHADOW_M: f32 = 40.0;
/// Words behind the cells' two words each: mode, everywhere, the counts.
const HEAD: u64 = 16;
/// The counts in the head: from this word, this many.
const COUNTS_AT: u64 = 2;
const COUNTS: usize = 8;

/// Words the hit cache's use buffer takes for `cells` cells.
pub(crate) fn words(cells: u32) -> u64 {
    2 * u64::from(cells) + HEAD + CUBES as u64
}

static BOXES: Mutex<Vec<(u32, Vec3, Vec3)>> = Mutex::new(Vec::new());
static EVERYWHERE: AtomicU32 = AtomicU32::new(0);

/// Light can have changed in the box, by this kind of cause.
pub(crate) fn note(kind: u32, min: Vec3, max: Vec3) {
    if mode() == 0 {
        return;
    }
    let mut boxes = BOXES.lock().unwrap_or_else(|e| e.into_inner());
    if boxes.len() < MOST_BOXES {
        boxes.push((kind, min, max));
    } else {
        everywhere(kind);
    }
}

/// It can have changed anywhere.
pub(crate) fn everywhere(kind: u32) {
    EVERYWHERE.fetch_or(1 << kind, Ordering::Relaxed);
}

/// The cube of a world point (`hit_cache.wgsl` `lb_cube`).
fn cube(c: [i32; 3]) -> usize {
    let [x, y, z] = c.map(|v| v as u32);
    (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ z.wrapping_mul(83_492_791)) as usize % CUBES
}

/// Stamps `min..=max` with `kind`; a box over too many cubes goes into `all`.
fn stamp(stamps: &mut [u32], all: &mut u32, kind: u32, min: Vec3, max: Vec3) {
    if !(min.is_finite() && max.is_finite() && min.cmple(max).all()) {
        *all |= 1 << kind;
        return;
    }
    let (lo, hi) = ((min / CUBE_M).floor().as_ivec3(), (max / CUBE_M).floor().as_ivec3());
    let size = (hi - lo).as_i64vec3() + 1;
    if size.x.saturating_mul(size.y).saturating_mul(size.z) > MOST_CUBES {
        *all |= 1 << kind;
        return;
    }
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                stamps[cube([x, y, z])] |= 1 << kind;
            }
        }
    }
}

/// The frame's stamps and the kinds that touch everything. `sun` points toward the sun.
fn stamps(boxes: &[(u32, Vec3, Vec3)], sun: Vec3) -> (Vec<u32>, u32) {
    let (mut cubes, mut all) = (vec![0u32; CUBES], 0);
    for &(kind, min, max) in boxes {
        stamp(&mut cubes, &mut all, kind, min, max);
        // a mover's shadow lies from it away from the sun, step by step
        if kind == MOVER && sun.y > 0.02 {
            let flat = Vec3::new(sun.x, 0.0, sun.z);
            let long = ((max.y - min.y) * flat.length() / sun.y).min(SHADOW_M);
            let away = -flat.normalize_or_zero();
            let steps = (long / CUBE_M).ceil() as u32;
            for k in 1..=steps {
                let by = away * (long * k as f32 / steps as f32);
                stamp(&mut cubes, &mut all, SHADOW, min + by, max + by);
            }
        }
    }
    (cubes, all)
}

#[derive(Default)]
struct Seen {
    /// Frames recorded, and the newest of them that was counted.
    frames: u64,
    newest: u64,
    counted: u64,
    sums: [u64; COUNTS],
    sun: Option<Vec3>,
    ring: Option<Ring>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

/// Once a frame, before the first kernel that asks the cells: this frame's stamps go to the
/// card, last frame's counts come back and start at zero again. `used`: the hit cache's use
/// buffer, `words(cells)` long.
pub(crate) fn frame(device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, used: &wgpu::Buffer, cells: u32, sun: Vec3) {
    let mode = mode();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Seen::default);
    // (a turn of the sun a frame: the regions' measure, `LR_JUMP`)
    if seen.sun.is_some_and(|was| was.dot(sun) < 0.9998) {
        everywhere(SUN);
    }
    if seen.sun.is_none_or(|was| was.dot(sun) < 0.9998) {
        seen.sun = Some(sun);
    }
    let boxes = std::mem::take(&mut *BOXES.lock().unwrap_or_else(|e| e.into_inner()));
    let (cubes, all) = stamps(&boxes, sun);
    let all = all | EVERYWHERE.swap(0, Ordering::Relaxed);
    let head = 2 * u64::from(cells);
    queue.write_buffer(used, 4 * head, bytemuck::cast_slice(&[mode, all]));
    queue.write_buffer(used, 4 * (head + HEAD), bytemuck::cast_slice(&cubes));
    let ring = seen.ring.get_or_insert_with(|| Ring::new(device, COUNTS));
    if let Some((age, words)) = ring.latest() {
        let serial = seen.frames.saturating_sub(age);
        if serial > seen.newest && words.len() == COUNTS {
            seen.newest = serial;
            seen.counted += 1;
            seen.sums.iter_mut().zip(&words).for_each(|(sum, &w)| *sum += u64::from(w));
        }
    }
    let counts = (4 * (head + COUNTS_AT), 4 * COUNTS as u64);
    ring.record(enc, &[(used, counts.0, counts.1)]);
    enc.clear_buffer(used, counts.0, Some(counts.1));
    seen.frames += 1;
}

fn report(mode: u32, counted: u64, sums: &[u64; COUNTS]) -> serde_json::Value {
    let [refreshes, stamped, by @ ..] = *sums;
    let kinds: serde_json::Map<String, serde_json::Value> = KINDS
        .iter()
        .zip(by)
        .map(|(name, n)| (name.to_string(), serde_json::json!({ "stamped": n, "not": refreshes - n.min(refreshes) })))
        .collect();
    serde_json::json!({
        "mode": mode,
        "frames_counted": counted,
        "refreshes": refreshes,
        "in_a_stamped_cube": stamped,
        "in_none": refreshes - stamped.min(refreshes),
        "by_cause": kinds,
        "not_noted": "headlamps' reach, street and signal lamps, flicker on the card, weather, neighbour_change",
    })
}

/// The counts since the game started; `null` without the switch. Totals, so take the difference
/// of two looks for a rate.
pub fn status() -> serde_json::Value {
    if !launched() {
        return serde_json::Value::Null;
    }
    let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let (counted, sums) = seen.as_ref().map_or((0, [0; COUNTS]), |s| (s.counted, s.sums));
    report(mode(), counted, &sums)
}
