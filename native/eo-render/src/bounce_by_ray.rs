//! `--bounce-by-ray` (lab toggle `bounce_by_ray`): what a lit hit of the Lumen hit cache
//! asks for its bounced light.
//!
//! Without it the hit asks the world's probes, and behind a face their visibility rays start
//! on the face itself, so most of the answer is lost. Toggle 1 (default with the switch)
//! sends one cosine-weighted ray from the hit and reads the light that leaves what it hits
//! from that hit's own cell, which holds all later bounces (bounce_by_ray.wgsl); the sky on
//! a miss; where there is no cell, the sun and the emission of that hit alone. Toggle 2 asks
//! the probes as before, from 2 cm before the face. Toggle 0 is the launch without it.
//! Counted in the lab's `rendering.bounce_by_ray`.
use crate::city_counts::Ring;
use std::sync::{Mutex, OnceLock};

#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 2] = ["--bounce-by-ray", "--no-bounce-by-ray"];

pub const ROOM_SWITCHES: [&str; 2] = ["--room-diffuse", "--no-room-diffuse"];

pub fn room_diffuse() -> bool {
    #[cfg(test)]
    if ROOM_TEST.get() { return true; }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().filter(|s| ROOM_SWITCHES.contains(&s.as_str())).last().as_deref() == Some(ROOM_SWITCHES[0]))
}

#[cfg(test)]
thread_local! { pub(crate) static ROOM_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// The launch names it: the light kernels and the tags' buffer hold it.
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

/// 0 the probes as before, 1 one ray, 2 the probes from before the face.
pub(crate) fn mode() -> u32 {
    crate::lab::toggle_u32("bounce_by_ray", 1).min(2)
}

/// Words behind the tags: the mode, the bits of `--one-light-cache`, and the counts.
const HEAD: u64 = 2;
const COUNTS: usize = 16;
const NAMES: [&str; COUNTS] = ["rays", "from_a_cell", "no_cell", "sky",
    "missed_rays", "probes_answered", "sky_light_64", "probe_light_64",
    "reflections_from_a_cell", "reflections_no_cell",
    "found_at_own_size", "found_at_2x", "found_at_half", "found_at_4x", "found_at_quarter", "found_at_8x"];

/// Words the hit cache's tags take for `cells` cells.
pub(crate) fn words(cells: u32) -> u64 {
    u64::from(cells) + if launched() { HEAD + COUNTS as u64 } else { 0 }
}

#[derive(Default)]
struct Seen {
    frames: u64,
    newest: u64,
    counted: u64,
    sums: [u64; COUNTS],
    ring: Option<Ring>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

/// Once a frame, before the first kernel that lights a hit: the mode goes to the card, the
/// last frame's counts come back and start at zero again. `tags`: `words(cells)` long.
pub(crate) fn frame(device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, tags: &wgpu::Buffer, cells: u32) {
    let head = 4 * u64::from(cells);
    queue.write_buffer(tags, head, bytemuck::cast_slice(&[mode(), crate::one_light_cache::card_bits()]));
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Seen::default);
    let ring = seen.ring.get_or_insert_with(|| Ring::new(device, COUNTS));
    if let Some((age, words)) = ring.latest() {
        let serial = seen.frames.saturating_sub(age);
        if serial > seen.newest && words.len() == COUNTS {
            seen.newest = serial;
            seen.counted += 1;
            seen.sums.iter_mut().zip(&words).for_each(|(sum, &w)| *sum += u64::from(w));
        }
    }
    let (at, size) = (head + 4 * HEAD, 4 * COUNTS as u64);
    ring.record(enc, &[(tags, at, size)]);
    enc.clear_buffer(tags, at, Some(size));
    seen.frames += 1;
}

/// The counts since the game started; `null` without the switch. Totals, so take the
/// difference of two looks for a rate.
pub fn status() -> serde_json::Value {
    if !launched() {
        return serde_json::Value::Null;
    }
    let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let (counted, sums) = seen.as_ref().map_or((0, [0; COUNTS]), |s| (s.counted, s.sums));
    let mut out: serde_json::Map<String, serde_json::Value> =
        NAMES.iter().zip(sums).map(|(name, n)| (name.to_string(), n.into())).collect();
    out.insert("mode".into(), mode().into());
    out.insert("frames_counted".into(), counted.into());
    out.into()
}
