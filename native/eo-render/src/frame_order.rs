//! (`--frame-order`, off; the lab toggle `frame_order`) Some of the frame's passes submitted at
//! another place, where they hold nothing up. The same passes with the same contents: the
//! frame's encoder is cut round each moved pass and before the pass it goes to, and the
//! vendored `wgpu-hal` submits those command buffers in the table's order
//! (`vendor/wgpu-hal/src/metal/frame_order.rs`).
//!
//! The toggle is a sum: 1 the scalp's order pass (sorting its recorded fragments), 2 the sun
//! receiver requests, 4 the strand order, 8 the lit fog. 0: nothing is cut or moved.
//!
//! Metal starts one compute pass when the ones ahead of it that share a resource have ended.
//! The scalp's order pass shares wgpu's scratch buffer for indirect dispatches with the Lumen
//! probe trace, which therefore waits for the whole strand record ahead of it.
//!
//! A move is made only when every pass it would cross is on its list below; the lists are the
//! passes that stood in between in the recorded frames r38 and r43 (here, market), none of which
//! shares a resource with the moved pass that either writes (`tools/framelab/order.py`). A pass
//! that is new, renamed or switched on since keeps today's order and is named in the status.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
#[cfg(target_vendor = "apple")]
use wgpu_hal::metal::frame_order::{counts, joined, set, Move};

use crate::split_finish::FinishPool;

/// A move as the Metal backend takes it. No other backend reorders a submission: `choose`
/// returns no table there, so nothing is cut.
#[cfg(not(target_vendor = "apple"))]
#[allow(dead_code)]
struct Move {
    what: &'static str,
    before: &'static str,
    cross: &'static [&'static str],
}

/// The pair eo-app accepts. The last one given wins.
pub const SWITCHES: [&str; 2] = ["--frame-order", "--no-frame-order"];

static SWITCHED: AtomicBool = AtomicBool::new(false);

/// Takes one of [`SWITCHES`]; false for any other argument.
pub fn accepts(arg: &str) -> bool {
    let Some(i) = SWITCHES.iter().position(|s| *s == arg) else { return false };
    SWITCHED.store(i == 0, Ordering::Relaxed);
    true
}

/// The cuts' names: each is what a pass or an anchor of the table is called.
pub(crate) const SCALP_ORDER: &str = "scalp stacks order";
pub(crate) const SUN_REQUESTS: &str = "sun receiver requests";
pub(crate) const GROOM_ORDER: &str = "groom-order";
pub(crate) const LIT_FOG: &str = "lit fog";
/// Places the frame marks with an empty pass, since the pass that happens to follow there is
/// only encoded with some features or with GPU timing.
pub(crate) const BEFORE_CACHE: &str = "frame-order: before the traced cache";
pub(crate) const BEFORE_CONTACT: &str = "frame-order: before the contact passes";

/// What moves, before what, and across what. Applied in this order.
const SCALP: Move = Move {
    // Writes its own bases, blocks, placed, sorted, pixels and arguments; reads its counters
    // and tags. First read again by the scalp's shade and blend.
    what: SCALP_ORDER,
    before: BEFORE_CONTACT,
    cross: &[
        "Lumen closest depth",
        "Lumen probe filter",
        "Lumen probe integrate",
        "Lumen probe trace",
        "city-rest [small-tiles]",
        "restir-di",
        "rt-composite",
        "rt-gi",
        "rt-glass",
        "rt-reflect",
        "rt-restir-di (off)",
        "rt-shadow",
    ],
};
const REQUESTS: Move = Move {
    // Reads the depth, the sun's cascades and the bounds; writes the page votes, the bounds'
    // feedback and the readback of both.
    what: SUN_REQUESTS,
    before: BEFORE_CACHE,
    cross: &[
        "Lumen orthographic surface capture and lighting",
        "Lumen radiosity SH",
        "Lumen radiosity hardware rays",
        "Lumen radiosity integration",
        "hero-bounce-light",
        "radiance-cache-commit",
        "radiance-cache-trace-blend",
    ],
};
const GROOM: Move = Move {
    // Reads the live strands; writes the section stream, first drawn by the scalp record.
    what: GROOM_ORDER,
    before: SUN_REQUESTS,
    cross: &[
        "Lumen orthographic surface capture and lighting",
        "Lumen radiosity SH",
        "Lumen radiosity hardware rays",
        "Lumen radiosity integration",
        "Nanite camera bricks",
        "Nanite hardware visibility [small-tiles]",
        "Nanite scene ID and depth export",
        "Nanite visible triangle material submission",
        "agents-cull",
        "ambient upload",
        "car-rt-probes",
        "city-bins",
        "city-bins-scatter",
        "city-clusters-early",
        "city-clusters-restore",
        "city-faces",
        "city-faces-late",
        "city-late [small-tiles]",
        "clouds-shadow",
        "far shadow (idle)",
        "gc-rock-cull",
        "hero-bounce-light",
        "hero-strands-dom-accum [small-tiles]",
        "hero-strands-dom-depth [small-tiles]",
        "hzb+cull-late",
        "light shadows (headlights)",
        "light shadows (lamps)",
        "light shadows (select, cull)",
        "liquid-sim",
        "people page cull",
        "portrait key shadow",
        "probe grid (off)",
        "probe idle",
        "prop page cull",
        "props-cull",
        // (these two stand behind the sun requests until that move has been made)
        "radiance-cache-commit",
        "radiance-cache-trace-blend",
        "rt-dynamic-lights-merge",
        "rt-skin",
        "shadow-cull",
        "shadow-depth",
        "sky-lights",
        "sun pages cached",
        "virtual sun pages",
    ],
};
const FOG: Move = Move {
    // Reads the sky's clouds and lights, the shadow maps and last frame's froxels; writes this
    // frame's froxels, first read by the sky resolve.
    what: LIT_FOG,
    before: "hzb+cull-late",
    cross: &[
        "Lumen closest depth",
        "Lumen orthographic surface capture and lighting",
        "Lumen probe filter",
        "Lumen probe integrate",
        "Lumen probe trace",
        "Lumen radiosity SH",
        "Lumen radiosity hardware rays",
        "Lumen radiosity integration",
        "Nanite hardware visibility [small-tiles]",
        "Nanite scene ID and depth export",
        "Nanite visible triangle material submission",
        "agents-contact [small-tiles]",
        "ao gi",
        "ao gi filter",
        "city-bins",
        "city-bins-scatter",
        "city-clusters-restore",
        "city-faces-late",
        "city-late [small-tiles]",
        "city-rest [small-tiles]",
        "frame-order: before the contact passes",
        "frame-order: before the traced cache",
        "groom-order",
        "hero-bounce-light",
        "hzb+cull-late",
        "light-field-feed",
        "people-hero-fur-and-fringe-post [small-tiles]",
        "people-hero-sss-mask [small-tiles]",
        "people-hero-ssss-h",
        "people-hero-ssss-v",
        "radiance-cache-commit",
        "radiance-cache-trace-blend",
        "restir-di",
        "rt-composite",
        "rt-contact",
        "rt-gi",
        "rt-glass",
        "rt-pre-velocity",
        "rt-reflect",
        "rt-restir-di (off)",
        "rt-shadow",
        "rt-sharc (off)",
        "scalp stacks order",
        "scalp stacks record",
        "scalp stacks triangles",
        "sky-fx",
        "sky-velocity",
        "sky-volume",
        "sun receiver requests",
        "water [small-tiles]",
        "water fft + cull",
        "water-ppr",
        "water-ppr (none)",
    ],
};

/// What the switch turns on. The strand order (4) cost time wherever it was measured.
const LAUNCHED: u32 = 1 | 2 | 8;

/// The moves of a sum, in the order they apply.
fn table(mode: u32) -> &'static [Move] {
    static TABLES: OnceLock<[Vec<Move>; 16]> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        std::array::from_fn(|sum| {
            let all = [(1, SCALP), (2, REQUESTS), (4, GROOM), (8, FOG)];
            all.into_iter().filter(|(bit, _)| sum & bit != 0).map(|(_, m)| m).collect()
        })
    });
    &tables[(mode & 15) as usize]
}

/// The labels the encoder is cut before, and whether it is cut behind the pass too.
fn cuts(table: &[Move], label: &str) -> (bool, bool) {
    let moved = table.iter().any(|m| m.what == label);
    (moved || table.iter().any(|m| m.before == label), moved)
}

/// Makes the toggle's value the one in force and returns its table's length.
fn choose() -> &'static [Move] {
    if cfg!(not(target_vendor = "apple")) {
        return table(0);
    }
    let mode = crate::lab::toggle_u32("frame_order", if SWITCHED.load(Ordering::Relaxed) { LAUNCHED } else { 0 });
    let moves = table(mode);
    #[cfg(target_vendor = "apple")]
    set(moves);
    moves
}

struct Armed {
    device: wgpu::Device,
    moves: &'static [Move],
    parts: Vec<wgpu::CommandBuffer>,
    /// With the frame armed for `--split-finish`: the cuts are its parts.
    split: Option<Arc<FinishPool>>,
}

thread_local! {
    // the render thread's frame between `arm` and `take`
    static ARMED: RefCell<Option<Armed>> = const { RefCell::new(None) };
}

/// Before the frame's `encode`, whose encoder goes to `take`, or to `split`'s `take` when
/// the frame is armed for `--split-finish` (then `disarm` follows).
pub(crate) fn arm(device: &wgpu::Device, split: Option<Arc<FinishPool>>) {
    let moves = choose();
    ARMED.with(|a| *a.borrow_mut() = (!moves.is_empty()).then(|| Armed { device: device.clone(), moves, parts: Vec::new(), split }));
}

/// The split frame is taken: no more cuts.
pub(crate) fn disarm() {
    ARMED.with(|a| a.borrow_mut().take());
}

fn cut_now(armed: &mut Armed, enc: &mut wgpu::CommandEncoder) {
    // (split finish) the pool keeps the order, and holds the parts when it must
    if let Some(pool) = &armed.split {
        pool.cut(enc);
        return;
    }
    let part = std::mem::replace(enc, armed.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame-part") }));
    armed.parts.push(part.finish());
}

/// Right before the pass (or the encoder's work) called `label`.
pub(crate) fn before(enc: &mut wgpu::CommandEncoder, label: &str) {
    ARMED.with(|a| {
        if let Some(armed) = a.borrow_mut().as_mut() {
            if cuts(armed.moves, label).0 {
                cut_now(armed, enc);
            }
        }
    });
}

/// A place a pass may go to: cuts, and leaves an empty pass with the place's name.
pub(crate) fn mark(enc: &mut wgpu::CommandEncoder, place: &'static str) {
    ARMED.with(|a| {
        if let Some(armed) = a.borrow_mut().as_mut() {
            if cuts(armed.moves, place).0 {
                cut_now(armed, enc);
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(place), timestamp_writes: crate::pass_stamps::stamp(place).compute() });
            }
        }
    });
}

/// Right behind the work of a pass that may move.
pub(crate) fn after(enc: &mut wgpu::CommandEncoder, label: &str) {
    ARMED.with(|a| {
        if let Some(armed) = a.borrow_mut().as_mut() {
            if cuts(armed.moves, label).1 {
                cut_now(armed, enc);
            }
        }
    });
}

/// The frame's command buffers: the parts cut off, then `enc`.
pub(crate) fn take(enc: wgpu::CommandEncoder) -> Vec<wgpu::CommandBuffer> {
    let mut parts = ARMED.with(|a| a.borrow_mut().take()).map_or_else(Vec::new, |a| a.parts);
    parts.push(enc.finish());
    parts
}

/// What the moves have done, for the status file.
#[cfg(not(target_vendor = "apple"))]
pub fn status() -> serde_json::Value {
    serde_json::json!({ "switch": SWITCHED.load(Ordering::Relaxed), "kept_joined": 0, "moves": [] })
}

/// What the moves have done, for the status file.
#[cfg(target_vendor = "apple")]
pub fn status() -> serde_json::Value {
    let moves: Vec<_> = counts()
        .into_iter()
        .map(|c| {
            serde_json::json!({
                "what": c.what, "moved": c.moved, "in_place": c.in_place, "no_anchor": c.no_anchor,
                "twice": c.twice, "not_alone": c.not_alone, "unknown": c.unknown, "shared": c.shared, "last_unknown": c.last_unknown,
            })
        })
        .collect();
    serde_json::json!({ "switch": SWITCHED.load(Ordering::Relaxed), "kept_joined": joined(), "moves": moves })
}

#[cfg(test)]
mod tests;
