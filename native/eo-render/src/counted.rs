//! Count-driven multi-draws where the adapter has no
//! `MULTI_DRAW_INDIRECT_COUNT` (Metal).
//!
//! The renderer's long draw lists are compacted on the GPU: a cull pass
//! appends one command per visible object at an atomic slot and counts them,
//! and the draw reads that count on the GPU
//! (`multi_draw_indexed_indirect_count`). Metal has no such draw, and wgpu's
//! `multi_draw_indexed_indirect` there is a loop on the CPU of one draw per
//! command slot: a list with a slot for every object costs tens of
//! milliseconds a frame to encode.
//!
//! The emulation keeps the GPU compaction and draws a count the CPU knows when
//! it encodes, the list's bound: the largest count the list reached over the
//! last `WINDOW` frames read back, plus half again and `MARGIN`. Each list's
//! slots up to its bound are zeroed at the start of the frame, before any cull
//! fills them, so every slot past this frame's count is an empty draw. Counts
//! arrive a few frames late (a ring of `RING` copies, mapped in the next
//! frame's `begin_frame`, as the water's read-back does). A list with no count
//! read back yet, or whose read-back count went past the bound it was drawn
//! with, uses a conservative GPU cull during recovery. The cull runs without
//! camera occlusion, so its opaque count bounds both early and late draws.
//! Cuts and overflows recover for `FULL_FRAMES` frames while asynchronous
//! history catches up. A failed read keeps the full-capacity fallback.
//! A cut also starts a fresh window (`CutWindow`, on unless
//! `--no-cut-window`): the first read-back of a frame encoded after the cut's
//! replaces the counts of the view before it, which would otherwise bound the
//! new view until `WINDOW` read-backs had pushed them out. The cut's own frame
//! joins neither window: its early pass drew the old view's visible set, so its
//! late lists hold nearly everything in view, a count that only another cut
//! (recovered again) or a fast turn (which keeps the late lists' floor)
//! reaches again. With the fresh window the occlusion turning on or off is a
//! cut too: off, every object in the frustum draws, a count no read-back of
//! an occluded frame bounds (the old window covered it only while it still
//! held some earlier frame drawn without the occlusion).
//! A list may take its floor from another list's bound (the late
//! opaque list from the opaque list: after a fast turn every visible object
//! can be late). A list can therefore miss objects only in the frames between
//! a jump of its count past its bound and the read-back that sees it; `Stats`
//! counts those overflows, and `take_overflow` tells the list's owner (the
//! probe captures its faces again).
//!
//! Motion-aware bounds (`MotionBounds`, on unless `--no-motion-bounds`). A
//! late list's floor is there for a fast turn; most frames turn little. In a
//! frame where only the camera's rotation can change what is visible (the eye
//! still, the same lens, nothing streamed or written that selects objects, the
//! visibility flags kept, the occlusion on in this frame and the last, a
//! fresh read-back) and the rotation is under `STEADY_TURN_MAX` and no larger
//! than one a read-back in the window saw, a late list is drawn to its own
//! reserve instead (`ViewStep`, `Entry::tighten`). Every other frame keeps
//! the floor. An early list is drawn to the smaller of its reserve and a
//! bound the passes make exact: the early pass draws only objects the last
//! late pass found visible, which it drew early or late, so an early count is
//! at most the newest read-back's early and late counts plus the late bound
//! of every frame encoded since (`MARGIN` added), unless one of those late
//! lists overflowed (counted as such) or an object changed class (no
//! streamed write in those frames).
//!
//! Turn memory (`TurnMemory`, on unless `--no-turn-memory`). A view the
//! camera turned away from leaves the window after `WINDOW` read-backs (about
//! a second); turning back to it within `MEMORY` read-backs (about 8 s) is no
//! cut (under 90 degrees a frame), so its newly visible objects outran the
//! window's bounds (the bench's turn-arounds: a 180-degree turn in 0.25 s,
//! held 2 s, turned back, overflowed the landmarks' and the late lists at
//! 1:1). In a fast turn (over `FAST_TURN` a frame) and the `FULL_FRAMES`
//! frames after it, each list is drawn to at least the reserve of the largest
//! count it read back over the memory, at most `MEMORY_CAP` commands over its
//! window bound (a stale spike cannot bloat a turn's lists).
//!
//! Nanite camera visibility can suppress an ordinary draw based on a
//! different opaque winner. During a fast turn these city lists take a
//! current, unoccluded count through the same recovery as a cut. A direction
//! outside the memory can require more draws than any prior count.
//!
//! Overflow window (`OverflowWindow`, on unless `--no-overflow-window`). An
//! overflow in a frame of the window's view (no cut since) recovers from the
//! window: the overflowing read-back's counts are the frame's true counts, they
//! join the window, and the coming frames are drawn to their reserve (a late
//! list floored by its early list's, which covers the frame's early and late
//! counts together). No conservative cull is waited for: that wait held the
//! render thread for the GPU's whole frame in flight, 4-5 ms, once for each
//! frame encoded before the read-back (two at 1:1 on the park walk and the
//! turn-arounds, each pushing its frame past the 10 ms budget). A list still
//! drawn to a recovery's bounds (a cut's cull, a raise below, its seed) has them
//! raised to the same reserve until the recovery ends. A cold list and a cut
//! still recover with the waited-for cull where the list has one, and an
//! overflow outside the window's view as below (`--no-overflow-window`: every
//! overflow does, as before).
//!
//! Raised bounds (`smooth_overflow_bounds`). An overflow the window does not
//! take recovers for `FULL_FRAMES` frames. A list with the waited-for cull
//! (`EntryOptions::recover_sync`) waits for it when it is cold, when its window
//! still holds the view before a cut, or when it is already recovering.
//! Otherwise, and always for a list without that cull, the list is raised on
//! the CPU at once, nothing waited for: to twice the reserve of its window's
//! peak and the overflowing count (at least twice the bound it was drawn
//! with), a late list floored by its early list's.
//!
//! Peak floor (`EntryOptions::floor_peak`). A list culled where its owner
//! points (a probe face, a far shadow tile), not where the camera looks, has a
//! window and a recovery cull that describe one face or tile, not the next: it
//! is never drawn under the reserve of the largest count it has read back.
//!
//! Each overflow is recorded (`Overflow`: list, count, bound, frame, frames
//! since the last cut) from the same read-back, at no GPU cost.
//!
//! Off (`--no-count-emulation`) the renderer keeps its uncompacted fallback,
//! as before the emulation. With `--bounded-draws` (bounds.rs) the lists that
//! count guards are not registered here; the rest still are.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// Read-back copies per registered count buffer.
pub const RING: usize = 4;
/// Frames of read-back counts a bound looks at.
pub const WINDOW: usize = 64;
/// Commands added to every bound past half again the recent peak.
pub const MARGIN: u32 = 256;
/// Frames of conservative recovery after a cut or an overflow, longer than
/// the read-back ring so that stale observations have time to drain.
pub const FULL_FRAMES: u64 = 8;
/// (motion-aware bounds) The largest rotation a frame may make (radians, 2
/// degrees) and still draw its late lists to their own reserve.
pub const STEADY_TURN_MAX: f32 = 0.035;
/// (motion-aware bounds) The eye's largest step (metres) in a still frame: a
/// moving eye changes levels of detail and occluders, so moving frames only
/// tighten when the window itself observed comparable motion.
pub const STEADY_STEP_M: f32 = 1e-3;
/// (motion-aware bounds) Largest per-frame eye step (metres) that can still
/// tighten late lists when the read-back window observed at least that step
/// (below the 30 m cut threshold so smooth fast orbits/flights tighten too).
pub const STEADY_MOVE_MAX_M: f32 = 25.0;
/// (motion-aware bounds) Rounding allowed over the window's largest eye step.
pub const STEP_SLACK_M: f32 = 0.05;
/// (motion-aware bounds) Rounding allowed over the window's largest rotation.
pub const TURN_SLACK: f32 = 1e-4;
/// (motion-aware bounds) A read-back older than this many encoded frames is
/// stale: the late lists keep their floor.
pub const STALE_FRAMES: u64 = 2 * RING as u64 + 2;
/// Encoded frames remembered for the early lists' exact bound.
const LOG_FRAMES: usize = 2 * RING + 8;
/// (turn memory) Read-backs a list's memory holds (8 s at 60 Hz).
pub const MEMORY: usize = 480;
/// (turn memory) A frame turning more than this (radians, 4 degrees) is a fast
/// turn: the objects it brings into view can outrun the window's bounds.
pub const FAST_TURN: f32 = 0.07;
/// (turn memory) The most commands the memory adds over a list's window bound.
pub const MEMORY_CAP: u32 = 1024;

/// The motion-aware bounds' switch: `--no-motion-bounds` floors every late
/// list by its early one and draws every early list to its reserve, as before.
pub struct MotionBounds;

thread_local! {
    static MOTION_BOUNDS_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl MotionBounds {
    /// The switch (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-motion-bounds";

    /// Whether a registry made now uses them (unless `--no-motion-bounds`, or a
    /// `with` scope on this thread says otherwise).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        MOTION_BOUNDS_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with registries made meanwhile on this thread using them or
    /// not (tests: the two side by side in one process).
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = MOTION_BOUNDS_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                MOTION_BOUNDS_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }
}

/// The fresh window on a cut's switch: `--no-cut-window` keeps the read-backs
/// of the view before a cut in the window until `WINDOW` newer ones push them
/// out, and the occlusion turning on or off is no cut, as before.
pub struct CutWindow;

thread_local! {
    static CUT_WINDOW_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl CutWindow {
    /// The switch (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-cut-window";

    /// Whether a registry made now starts a fresh window on a cut (unless
    /// `--no-cut-window`, or a `with` scope on this thread says otherwise).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        CUT_WINDOW_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with registries made meanwhile on this thread starting one
    /// or not (tests: the two side by side in one process).
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = CUT_WINDOW_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CUT_WINDOW_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }
}

/// The turn memory's switch: `--no-turn-memory` draws a fast turn's lists to
/// the window's bounds alone, as before.
pub struct TurnMemory;

thread_local! {
    static TURN_MEMORY_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl TurnMemory {
    /// The switch (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-turn-memory";

    /// Whether a registry made now remembers (unless `--no-turn-memory`, or a
    /// `with` scope on this thread says otherwise).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        TURN_MEMORY_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with registries made meanwhile on this thread remembering
    /// or not (tests: the two side by side in one process).
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = TURN_MEMORY_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                TURN_MEMORY_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }
}

/// An overflow outside a cut recovers from the read-back window it joins,
/// without a waited-for recovery cull (module docs).
pub struct OverflowWindow;

thread_local! {
    static OVERFLOW_WINDOW_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl OverflowWindow {
    /// The switch (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-overflow-window";

    /// Whether a registry made now recovers an overflow from its window
    /// (unless `--no-overflow-window`, or a `with` scope on this thread says otherwise).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        OVERFLOW_WINDOW_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with registries made meanwhile on this thread recovering an
    /// overflow from the window or not (tests: the two side by side in one process).
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = OVERFLOW_WINDOW_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                OVERFLOW_WINDOW_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }
}

/// What changed since the last frame, for the motion-aware bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewStep {
    /// The camera's rotation since the last frame (radians).
    pub turn: f32,
    /// The eye's step since the last frame (metres).
    pub step: f32,
    /// Nothing but the camera's pose changed what the cull can select: the
    /// same lens, nothing streamed or written to the objects, their groups or
    /// the far layer's residency, the visibility flags kept.
    pub quiet: bool,
    /// When `quiet` is false only due to incremental object/group streaming writes,
    /// an upper bound on newly added objects so steady late lists can add exact
    /// headroom instead of falling back to the full early floor. `None` forces
    /// full fallback when `!quiet`.
    pub stream_added: Option<u32>,
    /// The two-phase occlusion runs in this frame.
    pub occlusion: bool,
}

/// Per-entry registration options (`Counts::register_with`).
#[derive(Clone, Copy, Debug)]
pub struct EntryOptions {
    /// Commands added past the reserve (`MARGIN` by default).
    pub margin: u32,
    /// Clear each list's command buffer up to its bound before culls run
    /// (true by default; false when the cull pass itself zeroes unused tail slots).
    pub zero_cmds: bool,
    /// Run a synchronous conservative recovery cull on cold start / cuts
    /// (true by default; false for small fixed-cap lists like props).
    pub recover_sync: bool,
    /// Minimum read-back frames required in the window before dropping cached
    /// `recovered_bounds` (default 1; set to 4 for staggered shadow cascades
    /// so all 3 cascades are observed before switching from recovery bounds
    /// back to history peaks).
    pub min_window: usize,
    /// Optional non-blocking initial/post-cut draw bound when `recover_sync` is
    /// false (`None`: fall back to `l.max`). Used by `probe` so 128 px cubemap
    /// captures never stall `camera_update` in `device.poll(Wait)` while staying
    /// tightly bounded on Metal instead of issuing full-capacity indirect draws.
    pub recover_seed: Option<u32>,
    /// Never draw a list under the reserve of the largest count it ever read
    /// back (module docs, "Peak floor").
    pub floor_peak: bool,
}

impl Default for EntryOptions {
    fn default() -> Self {
        Self { margin: MARGIN, zero_cmds: true, recover_sync: true, min_window: 1, recover_seed: None, floor_peak: false }
    }
}

/// Overflow records a registry keeps (`Counts::overflows_since`).
pub const OVERFLOW_LOG: usize = 64;

/// One list found cut short by a read-back: `count - bound` of its objects were
/// not drawn in that frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Overflow {
    /// Numbers the registry's records from 1.
    pub serial: u64,
    /// The registered count buffer and the list in it, in registration order.
    pub label: &'static str,
    pub list: u32,
    pub count: u32,
    pub bound: u32,
    /// The drawn frame's number (the registry's encodes so far).
    pub frame: u64,
    /// Frames from the last cut before that frame (0: the cut's own; None: no
    /// cut yet).
    pub since_cut: Option<u64>,
}

impl Overflow {
    pub fn missed(&self) -> u32 {
        self.count.saturating_sub(self.bound)
    }
}

impl std::fmt::Display for Overflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}[{}] missed={} count={} bound={} frame={} since_cut=", self.label, self.list, self.missed(), self.count, self.bound, self.frame)?;
        match self.since_cut {
            Some(n) => write!(f, "{n}"),
            None => f.write_str("none"),
        }
    }
}

/// Append a record per list whose count passed the bound it was drawn with.
fn record_overflows(log: &mut VecDeque<Overflow>, serial: &mut u64, label: &'static str, counts: &[u32], drawn: &[u32], frame: u64, cut: Option<u64>) {
    for (list, (&count, &bound)) in counts.iter().zip(drawn).enumerate() {
        if count <= bound {
            continue;
        }
        *serial += 1;
        if log.len() == OVERFLOW_LOG {
            log.pop_front();
        }
        log.push_back(Overflow { serial: *serial, label, list: list as u32, count, bound, frame, since_cut: cut.map(|c| frame - c) });
    }
}

/// The bound of a seeded list (`EntryOptions::recover_seed`) with no measured
/// bound: the seed stands in for a count not yet known, so never under the
/// reserve of one already read back.
fn seed_bound(seed: u32, peak: u32, capacity: u32, margin: u32) -> u32 {
    if peak == 0 { seed.min(capacity) } else { seed.max(draw_reserve_with(peak, capacity, margin)).min(capacity) }
}

/// (`EntryOptions::floor_peak`) Raise each bound to the reserve of the list's
/// largest count ever read back (0 read back: left as it is).
fn floor_at_peaks(bounds: &mut [u32], peaks: &[u32], capacities: &[(Option<usize>, u32)], margin: u32) {
    for ((bound, &peak), &(_, max)) in bounds.iter_mut().zip(peaks).zip(capacities) {
        if peak > 0 {
            *bound = (*bound).max(draw_reserve_with(peak, max, margin));
        }
    }
}

/// One draw list counted in a registered count buffer.
#[derive(Clone, Debug)]
pub struct List {
    /// The list's count, a u32 word of the count buffer.
    pub word: u32,
    /// The command buffer and the list's first byte in it.
    pub draws: wgpu::Buffer,
    pub offset: u64,
    /// Bytes per command: 20 indexed, 16 non-indexed.
    pub stride: u64,
    /// The list's length in commands (what the exact fallback draws).
    pub max: u32,
    /// Earlier pass for the same opaque geometry. Newly visible objects drawn
    /// by this list can move to the earlier pass on the following frame.
    pub floor: Option<usize>,
}

/// What one registered count buffer's lists drew.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub label: &'static str,
    /// Read-backs harvested.
    pub readbacks: u64,
    /// Read-backs whose count went past the bound the list was drawn with.
    pub overflows: u64,
    /// Encoded frames for which all lists used their full capacity.
    pub full_frames: u64,
    /// Per list: this frame's bound, the peak count read back, the peak bound.
    pub bounds: Vec<u32>,
    pub peak_counts: Vec<u32>,
    pub peak_bounds: Vec<u32>,
    /// Encoded frames, and per list the sum of the bounds they were encoded
    /// with (the commands a frame that draws the list issues; bench reports).
    pub frames: u64,
    pub encoded: Vec<u64>,
    /// (motion-aware bounds) Encoded frames whose late lists took their own
    /// reserve, and frames with an early list under its reserve by the exact
    /// bound.
    pub steady_frames: u64,
    pub chained_frames: u64,
    /// Synchronous recovery culls executed for this entry (`prepare_recovery`).
    pub recovery_syncs: u64,
    /// (`OverflowWindow`) Overflows recovered from the window, no cull waited for.
    pub window_recoveries: u64,
    /// Whether this entry was active on the most recent frame.
    pub active: bool,
}

// Read-back stages (as the water's read-back): free, copied in an encoder,
// mapping, mapped.
const FREE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;

struct Readback {
    buf: wgpu::Buffer,
    stage: Arc<AtomicU8>,
    /// The bounds of the frame whose counts this copy holds.
    bounds: Vec<u32>,
    /// That frame's number (`State::seq`), rotation (`ViewStep::turn`, negative
    /// without one), and eye step (`ViewStep::step`, negative without one).
    seq: u64,
    turn: f32,
    step: f32,
    /// The last cut's frame number when this frame was encoded.
    cut: Option<u64>,
}

/// One encoded frame, for the early lists' exact bound.
struct Frame {
    seq: u64,
    bounds: Vec<u32>,
    occlusion: bool,
    quiet: bool,
}

struct Entry {
    counts: wgpu::Buffer,
    /// Bytes copied from the count buffer (up to the last list's word).
    copy_bytes: u64,
    lists: Vec<List>,
    /// The immutable floor and capacity of each list, used for motion and recovery.
    specs: Vec<(Option<usize>, u32)>,
    margin: u32,
    zero_cmds: bool,
    recover_sync: bool,
    /// The camera's visibility owners require every opaque command to be issued.
    guard_camera_turns: bool,
    min_window: usize,
    recover_seed: Option<u32>,
    floor_peak: bool,
    readbacks: Vec<Readback>,
    /// Per frame read back, the count of every list (newest last).
    history: VecDeque<Vec<u32>>,
    /// Exact maxima of the current window, distinct from the lifetime stats.
    peaks: Vec<u32>,
    /// Per frame read back, its rotation (negative: none known, the
    /// recovery's counts).
    turns: VecDeque<f32>,
    /// Per frame read back, its eye step (negative: none known, the
    /// recovery's counts).
    steps: VecDeque<f32>,
    /// (`TurnMemory`) The counts of the last `MEMORY` frames read back since
    /// the last cut (newest last).
    memory: VecDeque<Vec<u32>>,
    /// The newest frame read back: its number and counts.
    newest: Option<(u64, Vec<u32>)>,
    /// The last encoded frames (oldest first).
    log: VecDeque<Frame>,
    /// This frame's bounds without the motion-aware ones, and whether those
    /// changed any.
    fallback: Vec<u32>,
    tightened: bool,
    steady: bool,
    chained: bool,
    /// Encoded frames still requiring conservative recovery counts.
    full_left: u64,
    /// (`CutWindow`) The first frame (`State::seq`) of the view the window
    /// describes: the one after the last cut's own frame. A read-back of an
    /// earlier frame still counts its overflows and peaks but joins no window.
    view_from: u64,
    /// (`CutWindow`) The window still holds the view before the cut: the first
    /// read-back from `view_from` on replaces it (the window never empties).
    stale: bool,
    /// Highest missed count per list since the owner last took an overflow.
    overflow_pending: Option<Vec<u32>>,
    /// Whether this entry encodes draws on the current frame (`CountedLists::set_active`).
    /// Inactive entries (e.g. idle far-shadow rings) skip `encode_zero`, `encode_copies`,
    /// and `prepare_recovery` so they neither clear buffers nor pollute readback history.
    active: bool,
    /// Cached conservative bounds from a synchronous recovery cull while `full_left > 0`,
    /// preventing repeated `device.poll(Wait)` stalls across settle ticks and recovery frames.
    recovered_bounds: Option<Vec<u32>>,
    /// Total `stream_added` headroom folded into `recovered_bounds` since the last recovery cull.
    recovered_added: u32,
    /// Per-list floor raised on this frame via `CountedLists::raise_bound` (cleared in
    /// `begin_frame`); `prepare_recovery` never lowers a bound below this.
    raised: Vec<u32>,
    stats: Stats,
}

struct State {
    entries: Vec<Entry>,
    /// The motion-aware bounds are on (`MotionBounds`).
    motion: bool,
    /// A cut starts a fresh window (`CutWindow`).
    cut_window: bool,
    /// A fast turn draws to the memory's counts (`TurnMemory`).
    turn_memory: bool,
    /// (`TurnMemory`) Frames still drawn to the memory: `FULL_FRAMES` from a fast turn's.
    turn_left: u64,
    /// An overflow outside a cut recovers from the window (`OverflowWindow`).
    overflow_window: bool,
    /// (`CutWindow`) The last frame's `ViewStep::occlusion`: a change is a cut.
    last_occlusion: Option<bool>,
    /// Frames encoded so far (`encode_copies`): the next one's number.
    seq: u64,
    /// This frame's view step (`begin_frame`), and the encodes since it.
    step: Option<ViewStep>,
    encodes: u32,
    /// The frame number of the last cut's own frame.
    last_cut: Option<u64>,
    /// The newest overflows (`OVERFLOW_LOG`) and how many there have been.
    log: VecDeque<Overflow>,
    logged: u64,
}

impl Entry {
    /// The motion-aware bounds on this frame's `bounds` (`motion_bounds`).
    fn tighten(&mut self, bounds: &mut [u32], step: ViewStep, seq: u64) {
        let seen = Seen { peaks: &self.peaks, turns: &self.turns, steps: &self.steps, newest: self.newest.as_ref(), log: &self.log };
        (self.steady, self.chained) = motion_bounds(&self.specs, &seen, bounds, step, seq, self.margin);
        self.tightened = self.steady || self.chained;
    }
}

/// What a registered count buffer's read-backs and encodes have seen.
struct Seen<'a> {
    peaks: &'a [u32],
    turns: &'a VecDeque<f32>,
    steps: &'a VecDeque<f32>,
    newest: Option<&'a (u64, Vec<u32>)>,
    log: &'a VecDeque<Frame>,
}

/// The motion-aware bounds on `bounds` (this frame's reserves and floors, in a
/// frame not under recovery) of the lists `lists` (each its floor and length):
/// each late list's own reserve in a steady frame, each early list's exact
/// bound where it is smaller. Returns whether a late list and an early list
/// took them.
fn motion_bounds(lists: &[(Option<usize>, u32)], seen: &Seen<'_>, bounds: &mut [u32], step: ViewStep, seq: u64, margin: u32) -> (bool, bool) {
    let (mut steady_any, mut chained_any) = (false, false);
    let Some((k, last)) = seen.newest else { return (false, false) };
    let k = *k;
    // every frame from the newest read-back's on is logged, drawn with the occlusion,
    // and none after it streamed a write (an object's class kept).
    let since = seen.log.iter().filter(|f| f.seq >= k);
    let chain = step.occlusion
        && step.quiet
        && seq > k
        && since.clone().count() as u64 == seq - k
        && since.clone().all(|f| f.occlusion && (f.seq == k || f.quiet));
    let window_turn = seen.turns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let window_step = seen.steps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let moving = step.step > STEADY_STEP_M;
    let step_ok = !moving
        || (step.step <= STEADY_MOVE_MAX_M
            && step.step <= window_step + STEP_SLACK_M
            && seen.steps.iter().all(|s| *s >= 0.0));
    let stream_ok = step.quiet || step.stream_added.is_some();
    let extra_added = if step.quiet { 0 } else { step.stream_added.unwrap_or(0) };
    let steady = step.occlusion
        && stream_ok
        && seen.log.back().is_some_and(|f| f.seq + 1 == seq && f.occlusion)
        && seq > k
        && seq - k <= STALE_FRAMES
        && step_ok
        && step.turn <= STEADY_TURN_MAX
        && step.turn <= window_turn + TURN_SLACK
        && seen.turns.iter().all(|t| *t >= 0.0);
    for (i, &(floor, max)) in lists.iter().enumerate() {
        let Some(f) = floor else { continue };
        if steady {
            // its own reserve, without the early list's bound as a floor.
            // A translating eye keeps 2x peak + margin headroom against newly uncovered occluders,
            // plus exact headroom for any small incremental streaming write this frame.
            let peak = seen.peaks[i];
            let base_own = if moving {
                peak.saturating_mul(2).saturating_add(margin)
            } else {
                draw_reserve_with(peak, max, margin)
            };
            let own = base_own.saturating_add(extra_added).min(max);
            if own < bounds[i] {
                bounds[i] = own;
                steady_any = true;
            }
        }
        if chain {
            let pending = seen.log.iter().filter(|fr| fr.seq > k).fold(0u32, |a, fr| a.saturating_add(fr.bounds[i]));
            let exact = last[f].saturating_add(last[i]).saturating_add(pending).saturating_add(margin).min(lists[f].1);
            if exact < bounds[f] {
                bounds[f] = exact;
                chained_any = true;
            }
        }
    }
    (steady_any, chained_any)
}

/// Every count buffer drawn through the emulation, and their bounds this frame.
pub struct Counts {
    device: wgpu::Device,
    state: Mutex<State>,
}

/// The lists of one registered count buffer.
#[derive(Clone)]
pub struct CountedLists {
    counts: Arc<Counts>,
    id: usize,
}

fn draw_reserve_with(visible: u32, capacity: u32, margin: u32) -> u32 {
    visible.saturating_add(visible / 2).saturating_add(margin).min(capacity)
}

#[cfg(test)]
fn draw_reserve(visible: u32, capacity: u32) -> u32 {
    draw_reserve_with(visible, capacity, MARGIN)
}

fn early_reserve_with(early: u32, late: u32, capacity: u32, margin: u32) -> u32 {
    // The passes partition the same opaque set. Every object the late pass
    // discovered can already be in the early pass by the next read-back.
    draw_reserve_with(early.saturating_add(late), capacity, margin)
}

#[cfg(test)]
fn early_reserve(early: u32, late: u32, capacity: u32) -> u32 {
    early_reserve_with(early, late, capacity, MARGIN)
}

impl Counts {
    pub fn new(device: &wgpu::Device) -> Arc<Self> {
        Arc::new(Self { device: device.clone(), state: Mutex::new(State { entries: vec![], motion: MotionBounds::wanted(), cut_window: CutWindow::wanted(), turn_memory: TurnMemory::wanted(), turn_left: 0, overflow_window: OverflowWindow::wanted(), last_occlusion: None, seq: 0, step: None, encodes: 0, last_cut: None, log: VecDeque::new(), logged: 0 }) })
    }

    /// Register a count buffer (it needs `COPY_SRC`) and the lists it counts.
    pub fn register(self: &Arc<Self>, label: &'static str, counts: &wgpu::Buffer, lists: Vec<List>) -> CountedLists {
        self.register_with(label, counts, lists, EntryOptions::default())
    }

    /// Register a count buffer with custom reserve margin, clear, and recovery policy.
    pub fn register_with(self: &Arc<Self>, label: &'static str, counts: &wgpu::Buffer, lists: Vec<List>, opts: EntryOptions) -> CountedLists {
        let copy_bytes = (lists.iter().map(|l| l.word).max().unwrap_or(0) as u64 + 1) * 4;
        let readbacks = (0..RING)
            .map(|k| Readback {
                buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("{label}-count-readback-{k}")),
                    size: copy_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                stage: Arc::new(AtomicU8::new(FREE)),
                bounds: vec![],
                seq: 0,
                turn: -1.0,
                step: -1.0,
                cut: None,
            })
            .collect();
        let n = lists.len();
        let full: Vec<u32> = lists.iter().map(|l| opts.recover_seed.map_or(l.max, |s| s.min(l.max))).collect();
        let mut st = self.state.lock().unwrap();
        st.entries.push(Entry {
            specs: lists.iter().map(|l| (l.floor, l.max)).collect(),
            peaks: vec![0; n],
            counts: counts.clone(),
            copy_bytes,
            lists,
            margin: opts.margin,
            zero_cmds: opts.zero_cmds,
            recover_sync: opts.recover_sync,
            guard_camera_turns: false,
            min_window: opts.min_window.max(1),
            recover_seed: opts.recover_seed,
            floor_peak: opts.floor_peak,
            readbacks,
            history: VecDeque::new(),
            turns: VecDeque::new(),
            steps: VecDeque::new(),
            memory: VecDeque::new(),
            newest: None,
            log: VecDeque::new(),
            fallback: full.clone(),
            tightened: false,
            steady: false,
            chained: false,
            full_left: 0,
            view_from: 0,
            stale: false,
            overflow_pending: None,
            active: true,
            recovered_bounds: None,
            recovered_added: 0,
            raised: vec![0; n],
            stats: Stats { label, bounds: full, peak_counts: vec![0; n], peak_bounds: vec![0; n], encoded: vec![0; n], active: true, ..Default::default() },
        });
        CountedLists { counts: self.clone(), id: st.entries.len() - 1 }
    }

    /// Per frame, before any list is zeroed or drawn: harvest the read-backs
    /// and fix every list's bound for this frame. `step`: what changed since
    /// the last frame (the motion-aware bounds; None: unknown, no such bounds).
    pub fn begin_frame(&self, step: Option<ViewStep>) {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        st.step = step;
        st.encodes = 0;
        if st.turn_memory {
            st.turn_left = if step.is_some_and(|s| s.turn > FAST_TURN) { FULL_FRAMES } else { st.turn_left.saturating_sub(1) };
        }
        if let Some(occlusion) = step.map(|s| s.occlusion) {
            if st.cut_window && st.last_occlusion.is_some_and(|o| o != occlusion) {
                Self::cut(st); // the occlusion turned on or off: another view's counts
            }
            st.last_occlusion = Some(occlusion);
        }
        let (seq, motion, turning, overflow_window) = (st.seq, st.motion, st.turn_left > 0, st.overflow_window);
        for e in st.entries.iter_mut() {
            e.raised.fill(0);
            for k in 0..e.readbacks.len() {
                match e.readbacks[k].stage.load(Ordering::Acquire) {
                    COPIED => {
                        // Recorded in a frame already submitted (begin_frame runs before this frame's encode).
                        e.readbacks[k].stage.store(MAPPING, Ordering::Release);
                        let flag = e.readbacks[k].stage.clone();
                        e.readbacks[k].buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                            flag.store(if r.is_ok() { MAPPED } else { FREE }, Ordering::Release);
                        });
                    }
                    MAPPED => {
                        let words: Option<Vec<u32>> = e.readbacks[k].buf.slice(..).get_mapped_range().ok().map(|v| bytemuck::pod_collect_to_vec(&v[..]));
                        e.readbacks[k].buf.unmap();
                        e.readbacks[k].stage.store(FREE, Ordering::Release);
                        let Some(words) = words else { continue };
                        let counts: Vec<u32> = e.lists.iter().map(|l| words.get(l.word as usize).copied().unwrap_or(0).min(l.max)).collect();
                        let drawn = &e.readbacks[k].bounds;
                        record_overflows(&mut st.log, &mut st.logged, e.stats.label, &counts, drawn, e.readbacks[k].seq, e.readbacks[k].cut);
                        if counts.iter().zip(drawn).any(|(c, b)| c > b) {
                            e.stats.overflows += 1;
                            let missed = e.overflow_pending.get_or_insert_with(|| vec![0; counts.len()]);
                            for ((peak, &count), &issued) in missed.iter_mut().zip(&counts).zip(drawn) {
                                if count > issued {
                                    *peak = (*peak).max(count);
                                }
                            }
                            // (`OverflowWindow`) a frame of the window's view: its true counts join
                            // the window below and bound the coming frames, nothing waited for.
                            let in_view = !e.history.is_empty() && !e.stale && e.readbacks[k].seq >= e.view_from;
                            if overflow_window && in_view {
                                e.stats.window_recoveries += 1;
                                // A list still recovering draws to the recovery's bounds (a cut's cull, the
                                // raise below, a staggered list's hold, or its seed) until the recovery ends,
                                // not to the window's: they take these counts' reserve as well. A list whose
                                // cull is still to come (`recover_sync`, no bounds cached) waits for it.
                                if e.recovered_bounds.is_some() || (!e.recover_sync && e.full_left > 0) {
                                    let (seed, margin) = (e.recover_seed, e.margin);
                                    if e.recovered_bounds.is_none() {
                                        e.recovered_bounds = Some(e.lists.iter().map(|l| seed.map_or(l.max, |s| s.min(l.max))).collect());
                                    }
                                    if let Some(rb) = &mut e.recovered_bounds {
                                        for ((b, l), &c) in rb.iter_mut().zip(&e.lists).zip(&counts) {
                                            *b = (*b).max(draw_reserve_with(c, l.max, margin));
                                        }
                                    }
                                }
                            } else {
                                let already_recovering = e.full_left > 0;
                                e.full_left = e.full_left.max(FULL_FRAMES);
                                if e.recover_sync && (already_recovering || e.history.is_empty() || e.stale) {
                                    // Already in recovery or no valid history: run a synchronous GPU recovery cull.
                                    e.recovered_bounds = None;
                                } else {
                                    // An overflow the window did not take (`--no-overflow-window`, or a read-back
                                    // of a frame before the window's view), or a non-blocking `recover_sync: false`
                                    // entry such as `probe`: raise bounds immediately on CPU with 2x headroom +
                                    // early floors instead of stalling the render thread in `device.poll(Wait)`.
                                    e.recovered_bounds = Some(smooth_overflow_bounds(&e.specs, &e.history, &counts, drawn, e.margin));
                                }
                                e.recovered_added = 0;
                            }
                            if crate::devlog::channel_on(crate::devlog::Channel::Gpu) {
                                crate::devlog::warn(
                                    crate::devlog::Channel::Gpu,
                                    &format!(
                                        "count_emulation overflow list={} total_overflows={} counts={counts:?} bounds={drawn:?} frame={} cut_frame={:?} recover_frames={FULL_FRAMES}",
                                        e.stats.label, e.stats.overflows, e.readbacks[k].seq, e.readbacks[k].cut
                                    ),
                                );
                            }
                        }
                        for (p, c) in e.stats.peak_counts.iter_mut().zip(&counts) {
                            *p = (*p).max(*c);
                        }
                        e.stats.readbacks += 1;
                        let (at, turn, step) = (e.readbacks[k].seq, e.readbacks[k].turn, e.readbacks[k].step);
                        if e.newest.as_ref().is_none_or(|(s, _)| at > *s) {
                            e.newest = Some((at, counts.clone()));
                        }
                        if at < e.view_from {
                            continue; // a frame of the view before the last cut, or the cut's own
                        }
                        if std::mem::take(&mut e.stale) {
                            // the first read-back since the cut: the window starts with it.
                            e.history.clear();
                            e.turns.clear();
                            e.steps.clear();
                            e.memory.clear();
                        }
                        e.memory.push_back(counts.clone());
                        if e.memory.len() > MEMORY {
                            e.memory.pop_front();
                        }
                        push_counts(&mut e.history, &mut e.peaks, counts);
                        e.turns.push_back(turn);
                        e.steps.push_back(step);
                        if e.turns.len() > WINDOW {
                            e.turns.pop_front();
                            e.steps.pop_front();
                        }
                        // If a large streaming transition (e.g. HLOD cells becoming resident
                        // and replacing 140k+ footprint boxes) drops a list well below an
                        // older window spike for `FULL_FRAMES` consecutive read-backs while
                        // every unfloored (early/standalone) list is either stable/higher
                        // or also dropped sharply, trim the stale pre-transition prefix
                        // instead of holding massive empty Metal draw bounds for `WINDOW`
                        // (64) frames. Floored late lists retain full headroom from their
                        // early list floor (`bounds[i] >= bounds[f]`).
                        if st.cut_window {
                            trim_stale_spike(&mut e.history, &mut e.turns, &mut e.steps, e.specs.iter().map(|s| s.0), &mut e.peaks);
                        }
                    }
                    _ => {}
                }
            }
            // The memory covers a return to a dense view, but has no upper
            // bound for a *new* direction. Request a conservative city count
            // for each fast step, even inside the previous step's recovery.
            // Install capacity first so a failed read cannot truncate a draw.
            if e.guard_camera_turns && e.active && step.is_some_and(|s| s.turn > FAST_TURN) {
                e.full_left = e.full_left.max(FULL_FRAMES);
                e.recovered_bounds = None;
                e.recovered_added = 0;
            }
            let full = use_full_bounds(e.history.len(), e.full_left, e.recovered_bounds.is_some(), e.stale, e.min_window);
            if !full {
                e.recovered_bounds = None;
                e.recovered_added = 0;
            } else if e.recovered_bounds.is_some()
                && let Some(s) = step
                && !s.quiet
            {
                match s.stream_added {
                    Some(add) if e.recovered_added.saturating_add(add) <= e.margin => {
                        if let Some(rb) = &mut e.recovered_bounds {
                            for (b, l) in rb.iter_mut().zip(&e.lists) {
                                *b = b.saturating_add(add).min(l.max);
                            }
                        }
                        e.recovered_added += add;
                    }
                    _ => {
                        // A large streaming burst (e.g. settle) or non-append write:
                        // invalidate cached recovery bounds on sync-recovery entries so
                        // `prepare_recovery` re-measures once instead of accumulating bloat.
                        if e.recover_sync {
                            e.recovered_bounds = None;
                            e.recovered_added = 0;
                        }
                    }
                }
            }
            let margin = e.margin;
            let mut bounds = std::mem::take(&mut e.stats.bounds);
            for (i, l) in e.lists.iter().enumerate() {
                bounds[i] = if full {
                    e.recovered_bounds
                        .as_ref()
                        .map_or_else(|| e.recover_seed.map_or(l.max, |seed| seed_bound(seed, e.stats.peak_counts[i], l.max, margin)), |rb| rb[i])
                } else {
                    let peak = e.peaks[i];
                    let bound = draw_reserve_with(peak, l.max, margin);
                    if turning {
                        // (`TurnMemory`) a fast turn: the views seen over the memory, capped
                        let seen = e.memory.iter().map(|h| h[i]).max().unwrap_or(0);
                        bound.max(draw_reserve_with(seen, l.max, margin).min(bound.saturating_add(MEMORY_CAP)))
                    } else {
                        bound
                    }
                };
            }
            for (i, l) in e.lists.iter().enumerate() {
                if let Some(f) = l.floor {
                    if let Some(last) = e.history.back() {
                        bounds[f] = bounds[f].max(early_reserve_with(last[f], last[i], e.lists[f].max, margin));
                    }
                    bounds[i] = bounds[i].max(bounds[f]).min(l.max);
                }
            }
            if e.floor_peak {
                floor_at_peaks(&mut bounds, &e.stats.peak_counts, &e.specs, margin);
            }
            e.fallback.clone_from(&bounds);
            e.tightened = false;
            e.steady = false;
            e.chained = false;
            if let (true, false, Some(step)) = (motion, full, step) {
                e.tighten(&mut bounds, step, seq);
            }
            e.stats.bounds = bounds;
        }
    }

    /// Before an encode that follows a write the frame's `ViewStep` did not
    /// see: every list back to its bound without the motion-aware ones.
    pub fn relax(&self) {
        let mut st = self.state.lock().unwrap();
        for e in st.entries.iter_mut() {
            if e.tightened {
                e.stats.bounds.clone_from(&e.fallback);
                e.tightened = false;
                e.steady = false;
                e.chained = false;
            }
        }
    }

    /// On a cold list or a visibility discontinuity, measure a conservative
    /// bound from the GPU before encoding full-capacity Metal command lists.
    /// Ordinary frames use asynchronous history. A failed read retains the
    /// full-capacity fallback selected by begin_frame.
    pub(crate) fn prepare_recovery(&self, queue: &wgpu::Queue, cull: impl FnOnce(&mut wgpu::CommandEncoder, bool)) {
        // Polling can run arbitrary completion callbacks. Keep the registry
        // unlocked throughout the submission, mapping and wait.
        let (sources, camera_only) = {
            let state = self.state.lock().unwrap();
            let sources: Vec<_> = state.entries.iter().enumerate()
                .filter(|(_, e)| e.active && e.recover_sync && (e.history.is_empty() || (e.full_left != 0 && e.recovered_bounds.is_none())))
                .map(|(id, e)| (id, e.counts.clone(), e.copy_bytes))
                .collect();
            if sources.is_empty() {
                return;
            }
            let camera_only = sources.len() == 1 && state.entries[sources[0].0].guard_camera_turns;
            (sources, camera_only)
        };
        let size: u64 = sources.iter().map(|(_, _, bytes)| bytes).sum();
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("count recovery"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        cull(&mut enc, camera_only);
        let mut offset = 0;
        for (_, source, bytes) in &sources {
            enc.copy_buffer_to_buffer(source, 0, &buf, offset, *bytes);
            offset += bytes;
        }
        let submitted = crate::pace::submit(queue, [enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |mapped| { let _ = tx.send(mapped); });
        let sync_t0 = crate::perf_log::tag_on(crate::perf_log::Tag::Sync).then(std::time::Instant::now);
        let polled = self.device.poll(wgpu::PollType::Wait { submission_index: Some(submitted), timeout: None });
        if let Some(t0) = sync_t0 {
            crate::perf_log::log_sync("counted::recover", t0.elapsed().as_secs_f64() * 1e3, &format!("sources={} bytes={size}", sources.len()));
        }
        if polled.is_err() || !matches!(rx.recv(), Ok(Ok(()))) {
            return;
        }
        if let Ok(bytes) = buf.slice(..).get_mapped_range() {
            let words: &[u32] = bytemuck::cast_slice(&bytes);
            let mut start = 0;
            let mut state = self.state.lock().unwrap();
            let cut_window = state.cut_window;
            let seq = state.seq;
            for &(id, _, bytes) in &sources {
                let e = &mut state.entries[id];
                if e.history.is_empty() || (e.full_left > 0 && e.recovered_bounds.is_none()) {
                    let counts: Vec<u32> = e.lists.iter().map(|l| words[start + l.word as usize].min(l.max)).collect();
                    let margin = e.margin;
                    let mut recovered = vec![0u32; e.lists.len()];
                    for (i, l) in e.lists.iter().enumerate() {
                        let upper = l.floor.map_or(counts[i], |early| counts[early].max(counts[i]));
                        recovered[i] = draw_reserve_with(upper, l.max, margin).max(e.raised[i]);
                    }
                    if e.floor_peak {
                        floor_at_peaks(&mut recovered, &e.stats.peak_counts, &e.specs, margin);
                    }
                    e.stats.bounds.clone_from(&recovered);
                    e.fallback.clone_from(&recovered);
                    let cold = e.history.is_empty();
                    if e.full_left > 0 || (cold && (cut_window || e.min_window > 1)) {
                        e.recovered_bounds = Some(recovered);
                        e.recovered_added = 0;
                    }
                    e.stats.recovery_syncs += 1;
                    if cold {
                        push_counts(&mut e.history, &mut e.peaks, counts);
                        e.turns.push_back(-1.0); // no frame's rotation: no motion-aware bound while it is in the window
                        e.steps.push_back(-1.0);
                        // Cold start has `visible_last == 0` (identical to a cut frame), so
                        // frame `seq`'s late lists contain every visible object in view.
                        // Exclude that cold-start frame from the window and replace this
                        // synthetic recovery seed once frame `seq + 1` reads back, keeping
                        // `recovered_bounds` active across the initial staggered refresh
                        // window so unrefreshed cascades never drop to `MARGIN`.
                        if cut_window {
                            e.view_from = e.view_from.max(seq + 1);
                            e.stale = true;
                            if e.min_window > 1 {
                                e.full_left = e.full_left.max(FULL_FRAMES);
                            }
                        }
                    }
                }
                start += bytes as usize / 4;
            }
        }
        buf.unmap();
    }

    /// At the start of the frame's commands, before any cull: zero every list
    /// up to its bound, so the slots past this frame's count draw nothing.
    pub fn encode_zero(&self, enc: &mut wgpu::CommandEncoder) {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        st.encodes += 1;
        if st.encodes > 1 {
            // a second encode on the frame's bounds: the exact early bound did not
            // count the first one's late lists.
            for e in st.entries.iter_mut().filter(|e| e.tightened) {
                e.stats.bounds.clone_from(&e.fallback);
                e.tightened = false;
                e.steady = false;
                e.chained = false;
            }
        }
        for e in &st.entries {
            if !e.zero_cmds || !e.active {
                continue;
            }
            for (l, &b) in e.lists.iter().zip(&e.stats.bounds) {
                if b > 0 {
                    enc.clear_buffer(&l.draws, l.offset, Some(b as u64 * l.stride));
                }
            }
        }
    }

    /// At the end of the frame's commands: copy every count buffer into a free
    /// read-back (none free: this frame is not read back).
    pub fn encode_copies(&self, enc: &mut wgpu::CommandEncoder) {
        self.encode_copies_with_limits(enc, None);
    }

    /// Draw statistics and overflow checks use the counts actually issued.
    /// Motion prediction keeps the original reserves, which still have to
    /// cover a different selection of rooms or newly streamed objects.
    pub(crate) fn encode_copies_with_limits(&self, enc: &mut wgpu::CommandEncoder, issued: Option<(&CountedLists, &[u32])>) {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        let (seq, step, cut) = (st.seq, st.step, st.last_cut);
        st.seq += 1;
        for (id, e) in st.entries.iter_mut().enumerate() {
            if !e.active {
                continue;
            }
            let bounds = match issued {
                Some((lists, actual)) if lists.id == id => &actual[..e.lists.len()],
                _ => e.stats.bounds.as_slice(),
            };
            if e.lists.iter().zip(bounds).all(|(l, b)| l.max == *b) {
                e.stats.full_frames += 1;
            }
            for (peak, bound) in e.stats.peak_bounds.iter_mut().zip(bounds) {
                *peak = (*peak).max(*bound);
            }
            e.stats.frames += 1;
            for (sum, bound) in e.stats.encoded.iter_mut().zip(bounds) {
                *sum += *bound as u64;
            }
            e.full_left = e.full_left.saturating_sub(1);
            e.stats.steady_frames += e.steady as u64;
            e.stats.chained_frames += e.chained as u64;
            e.log.push_back(Frame { seq, bounds: e.stats.bounds.clone(), occlusion: step.is_some_and(|s| s.occlusion), quiet: step.is_some_and(|s| s.quiet) });
            if e.log.len() > LOG_FRAMES {
                e.log.pop_front();
            }
            if let Some(rb) = e.readbacks.iter_mut().find(|rb| rb.stage.load(Ordering::Acquire) == FREE) {
                enc.copy_buffer_to_buffer(&e.counts, 0, &rb.buf, 0, e.copy_bytes);
                rb.bounds.clear();
                rb.bounds.extend_from_slice(bounds);
                rb.seq = seq;
                rb.turn = step.map_or(-1.0, |s| s.turn);
                rb.step = step.map_or(-1.0, |s| s.step);
                rb.cut = cut.filter(|&c| c <= seq);
                rb.stage.store(COPIED, Ordering::Release);
            }
        }
    }

    /// After a cut, recover every list until the read-backs see the new view
    /// (and with `CutWindow`, start each list's window afresh with them).
    pub fn force_full(&self) {
        Self::cut(&mut self.state.lock().unwrap());
    }

    /// A cut (`force_full`, or with `CutWindow` the occlusion turning on or off).
    fn cut(st: &mut State) {
        st.last_cut = Some(st.seq);
        for e in st.entries.iter_mut() {
            e.full_left = e.full_left.max(FULL_FRAMES);
            e.recovered_bounds = None;
            e.recovered_added = 0;
            if st.cut_window {
                e.view_from = st.seq + 1; // the next frame encoded is the cut's own
                e.stale = !e.history.is_empty();
            }
        }
    }

    /// The overflows recorded after record `serial` (0: all kept), oldest
    /// first; the newest `OVERFLOW_LOG` are kept.
    pub fn overflows_since(&self, serial: u64) -> Vec<Overflow> {
        self.state.lock().unwrap().log.iter().filter(|o| o.serial > serial).copied().collect()
    }

    /// The newest record's number (0: nothing overflowed).
    pub fn overflow_serial(&self) -> u64 {
        self.state.lock().unwrap().logged
    }

    /// Every registered count buffer's stats.
    pub fn stats(&self) -> Vec<Stats> {
        self.state.lock().unwrap().entries.iter().map(|e| e.stats.clone()).collect()
    }
}

impl CountedLists {
    /// This is the city command list consumed by Nanite camera visibility.
    /// Cold recovery already measures it with depth rejection disabled.
    pub(crate) fn guard_camera_turns(&self) {
        let mut state = self.counts.state.lock().unwrap();
        let e = &mut state.entries[self.id];
        debug_assert!(e.recover_sync && e.recover_seed.is_none());
        e.guard_camera_turns = e.lists.iter().any(|l| l.max > e.margin);
    }

    /// Mark whether this entry is active on the coming frame. Inactive entries
    /// skip `encode_zero`, `encode_copies`, and `prepare_recovery` so idle passes
    /// (such as un-redrawn far-shadow rings) do zero work and preserve history.
    pub fn set_active(&self, active: bool) {
        let mut st = self.counts.state.lock().unwrap();
        let e = &mut st.entries[self.id];
        e.active = active;
        e.stats.active = active;
    }

    /// Invalidate cached synchronous recovery bounds for this entry when its
    /// cull frustum jumps independently of the main camera (e.g. probe-grid
    /// stepping to a new cube face during post-cut recovery).
    pub fn invalidate_recovery(&self) {
        let mut st = self.counts.state.lock().unwrap();
        let e = &mut st.entries[self.id];
        e.recovered_bounds = None;
        e.recovered_added = 0;
    }

    /// Snapshot a complete set of bounds without locking per draw.
    pub(crate) fn bounds<const N: usize>(&self) -> [u32; N] {
        let state = self.counts.state.lock().unwrap();
        let bounds = &state.entries[self.id].stats.bounds;
        let mut out = [0; N];
        out[..bounds.len()].copy_from_slice(bounds);
        out
    }

    /// This frame's bound of list `list` (in registration order).
    pub fn bound(&self, list: usize) -> u32 {
        self.counts.state.lock().unwrap().entries[self.id].stats.bounds[list]
    }

    /// Whether a read-back since the last call found a count past the bound it
    /// was drawn with (some objects were not drawn in that frame).
    pub fn take_overflow(&self) -> bool {
        self.take_overflow_counts().is_some()
    }

    /// Staggered redraws may retry a sparse tile before the one that
    /// overflowed. Carry the actual missed counts across that retry.
    pub(crate) fn take_overflow_counts(&self) -> Option<Vec<u32>> {
        self.counts.state.lock().unwrap().entries[self.id].overflow_pending.take()
    }

    /// Raise this frame's bound of list `list` to at least `n` (its capacity
    /// at most), for an owner that knows the count ahead of the read-backs
    /// (the scene probe's face, from its count pass: `probe::ProbeFaceCounts`).
    /// Call it after `Counts::begin_frame` and before the frame's commands:
    /// `encode_zero` zeroes each list up to its bound and `encode_copies`
    /// records the bound the overflow check compares with. Never lowers one.
    pub fn raise_bound(&self, list: usize, n: u32) {
        let mut st = self.counts.state.lock().unwrap();
        let e = &mut st.entries[self.id];
        let n = n.min(e.lists[list].max);
        e.raised[list] = e.raised[list].max(n);
        e.stats.bounds[list] = e.stats.bounds[list].max(n);
        // (`relax` puts the fallback back: it keeps the raise too)
        if let Some(b) = e.fallback.get_mut(list) {
            *b = (*b).max(n);
        }
    }
}

/// Update each peak from the arriving row. Only a departing maximum
/// without an equal or larger replacement requires a scan of its column.
fn push_counts(history: &mut VecDeque<Vec<u32>>, peaks: &mut [u32], counts: Vec<u32>) {
    if history.is_empty() {
        peaks.copy_from_slice(&counts);
    } else {
        let expired = (history.len() == WINDOW).then(|| history.pop_front().unwrap());
        for (i, peak) in peaks.iter_mut().enumerate() {
            if counts[i] >= *peak {
                *peak = counts[i];
            } else if expired.as_ref().is_some_and(|old| old[i] == *peak) {
                *peak = history.iter().map(|h| h[i]).fold(counts[i], u32::max);
            }
        }
    }
    history.push_back(counts);
}

/// Trim an older pre-transition prefix from the 64-frame history when at least
/// one list has stayed >= 4x and >= 4096 draws below an older spike for
/// `FULL_FRAMES` consecutive read-backs, and every unfloored (early/standalone)
/// list either stayed within 2x / 256 draws of its older max (preserving turning
/// headroom) or also dropped >= 4x and >= 4096. Floored late lists retain their
/// early list's bound as a floor (`bounds[i] >= bounds[f]`).
fn trim_stale_spike(
    history: &mut VecDeque<Vec<u32>>,
    turns: &mut VecDeque<f32>,
    steps: &mut VecDeque<f32>,
    floors: impl Iterator<Item = Option<usize>>,
    peaks: &mut [u32],
) -> bool {
    if history.len() <= FULL_FRAMES as usize || peaks.iter().all(|&p| p < 4096) {
        return false;
    }
    let split = history.len() - FULL_FRAMES as usize;
    let mut huge_drop = false;
    for (li, floor) in floors.enumerate() {
        // Both drop tests require old_max > rec_max. When the window
        // maximum is recent neither can pass. Otherwise it is the old max.
        let old_max = peaks[li];
        let rec_max = history.iter().skip(split).map(|h| h[li]).max().unwrap_or(0);
        let is_huge_drop = old_max >= rec_max.saturating_mul(4) && old_max.saturating_sub(rec_max) >= 4096;
        if is_huge_drop {
            huge_drop = true;
        } else if floor.is_none() && old_max > rec_max.saturating_mul(2) && old_max.saturating_sub(rec_max) > 256 {
            // Another early/standalone list had a moderate non-streaming drop: keep its 64-frame headroom.
            return false;
        }
    }
    if !huge_drop {
        return false;
    }
    for _ in 0..split {
        history.pop_front();
        turns.pop_front();
        steps.pop_front();
    }
    for (i, peak) in peaks.iter_mut().enumerate() {
        *peak = history.iter().map(|h| h[i]).max().unwrap_or(0);
    }
    true
}

/// Whether an entry stays on recovery bounds this frame: cold history, active
/// `full_left` countdown, or a staggered-refresh entry (`min_window > 1`) whose
/// post-cut window has not yet collected a full refresh rotation.
fn use_full_bounds(history_len: usize, full_left: u64, has_recovered: bool, stale: bool, min_window: usize) -> bool {
    history_len == 0 || full_left > 0 || (has_recovered && (stale || history_len < min_window))
}

/// CPU-only 2x headroom bounds raised immediately on a smooth-walk overflow so
/// the render thread avoids a synchronous `device.poll(Wait)` stall when
/// `MotionBounds` slightly under-predicted a disocclusion spike.
fn smooth_overflow_bounds(lists: &[(Option<usize>, u32)], history: &VecDeque<Vec<u32>>, counts: &[u32], drawn: &[u32], margin: u32) -> Vec<u32> {
    let mut raised: Vec<u32> = lists
        .iter()
        .enumerate()
        .map(|(i, &(_, max))| {
            let peak = history.iter().map(|h| h[i]).max().unwrap_or(0).max(counts[i]);
            let base = draw_reserve_with(peak, max, margin).max(drawn[i]);
            base.saturating_mul(2).min(max)
        })
        .collect();
    for (i, &(floor, max)) in lists.iter().enumerate() {
        if let Some(f) = floor {
            let sum = history
                .back()
                .map_or(counts[f].saturating_add(counts[i]), |h| h[f].saturating_add(h[i]).max(counts[f].saturating_add(counts[i])));
            raised[f] = raised[f].max(draw_reserve_with(sum, lists[f].1, margin));
            raised[i] = raised[i].max(raised[f]).min(max);
        }
    }
    raised
}

/// `multi_draw_indexed_indirect_count`, or with the emulation (`lists` set)
/// list `list` drawn to its bound.
#[allow(clippy::too_many_arguments)]
pub fn draw_indexed(pass: &mut wgpu::RenderPass<'_>, lists: Option<&CountedLists>, list: usize, draws: &wgpu::Buffer, offset: u64, counts: &wgpu::Buffer, count_offset: u64, max: u32) {
    match lists {
        None => pass.multi_draw_indexed_indirect_count(draws, offset, counts, count_offset, max),
        Some(c) => {
            let b = c.bound(list).min(max);
            if b > 0 {
                pass.multi_draw_indexed_indirect(draws, offset, b);
            }
        }
    }
}

/// `multi_draw_indirect_count` (non-indexed), or with the emulation list
/// `list` drawn to its bound.
#[allow(clippy::too_many_arguments)]
pub fn draw(pass: &mut wgpu::RenderPass<'_>, lists: Option<&CountedLists>, list: usize, draws: &wgpu::Buffer, offset: u64, counts: &wgpu::Buffer, count_offset: u64, max: u32) {
    match lists {
        None => pass.multi_draw_indirect_count(draws, offset, counts, count_offset, max),
        Some(c) => {
            let b = c.bound(list).min(max);
            if b > 0 {
                pass.multi_draw_indirect(draws, offset, b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_peak_floored_list_covers_the_largest_count_seen() {
        // A far shadow ring after a cut: the recovery cull measured one tile
        // (755), the ring has drawn a tile of 6000 before.
        let lists = [(None, CAP), (None, CAP), (None, 4_000)];
        let mut bounds = vec![draw_reserve(755, CAP), 9_800, 500];
        floor_at_peaks(&mut bounds, &[6_000, 0, 3_900], &lists, MARGIN);
        assert_eq!(bounds, [draw_reserve(6_000, CAP), 9_800, 4_000], "raised to the peak's reserve, never lowered, never past capacity");
        let mut cold = vec![8_192];
        floor_at_peaks(&mut cold, &[0], &lists, MARGIN);
        assert_eq!(cold, [8_192], "nothing read back: the seed stands");
    }

    #[test]
    fn a_seeded_list_is_not_bounded_under_a_count_it_has_read_back() {
        // the probe after a cut: its faces reached 6000, the seed is 4096.
        assert_eq!(seed_bound(4_096, 6_000, 200_000, MARGIN), draw_reserve(6_000, 200_000));
        assert_eq!(seed_bound(4_096, 0, 200_000, MARGIN), 4_096, "nothing read back");
        assert_eq!(seed_bound(4_096, 100, 200_000, MARGIN), 4_096, "the seed is the least");
        assert_eq!(seed_bound(4_096, 6_000, 500, MARGIN), 500);
    }

    #[test]
    fn an_overflow_record_names_the_list_the_frame_and_the_cut() {
        let (mut log, mut serial) = (VecDeque::new(), 0);
        record_overflows(&mut log, &mut serial, "city", &[100, 700, 30], &[356, 500, 30], 90, Some(87));
        assert_eq!(serial, 1, "only the list past its bound");
        assert_eq!(log[0], Overflow { serial: 1, label: "city", list: 1, count: 700, bound: 500, frame: 90, since_cut: Some(3) });
        assert_eq!(log[0].to_string(), "city[1] missed=200 count=700 bound=500 frame=90 since_cut=3");
        for frame in 0..OVERFLOW_LOG as u64 + 5 {
            record_overflows(&mut log, &mut serial, "props", &[40], &[32], frame, None);
        }
        assert_eq!(log.len(), OVERFLOW_LOG, "the oldest records leave");
        assert_eq!(log.back().unwrap().serial, serial);
        assert!(log.back().unwrap().to_string().ends_with("since_cut=none"));
    }

    #[test]
    fn nanite_city_recounts_consecutive_sub_cut_turns_before_issuing_draws_gpu() {
        use crate::{GpuContext, GpuOptions, camera::Camera};
        let opts = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP Nanite city draw counts: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let buffer = |size| ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draws = buffer(u64::from(CAP) * 20 * 3);
        let list = |word, slot: u64, floor| List {
            word, draws: draws.clone(), stride: 20, max: CAP, floor,
            offset: slot * u64::from(CAP) * 20,
        };
        let counts = Counts::new(&ctx.device);
        let city = buffer(11 * 4);
        let camera = counts.register("city", &city, vec![list(0, 0, None), list(1, 1, None), list(10, 2, Some(0))]);
        camera.guard_camera_turns();
        let other = counts.register("shadow", &buffer(4), vec![list(0, 0, None)]);
        let write = |count: u32| ctx.queue.write_buffer(&city, 0, bytemuck::bytes_of(&count));
        counts.begin_frame(None);
        counts.prepare_recovery(&ctx.queue, |_, only| {
            assert!(!only);
            write(1_319);
        });
        let original = other.bound(0);
        // A 2,234-command prediction missed 111 draws on a real turn. A
        // second turn can outrun even the first refreshed count.
        let eye = |yaw| Camera::new(glam::Vec3::ZERO, yaw, 0.0, 16.0 / 9.0);
        for (from, to, current) in [(0.75, 0.42, 2_345), (0.42, 0.10, 4_500)] {
            let turn = crate::view_turn(&eye(from), &eye(to));
            assert!(turn < std::f32::consts::FRAC_PI_2);
            assert!(camera.bound(0) < current);
            counts.begin_frame(Some(ViewStep { turn, quiet: true, ..Default::default() }));
            // Until recovery succeeds even a failed mapping must be safe.
            assert_eq!(camera.bound(0), CAP);
            counts.prepare_recovery(&ctx.queue, |_, only| {
                assert!(only);
                write(current);
            });
            for i in [0, 2] {
                assert!((current..CAP).contains(&camera.bound(i)));
            }
            assert_eq!(other.bound(0), original);
        }
        counts.begin_frame(Some(ViewStep { quiet: true, ..Default::default() }));
        counts.prepare_recovery(&ctx.queue, |_, _| panic!("steady frame remeasured the same view"));
        assert!(camera.bound(0) >= 4_500);
        assert_eq!(counts.stats()[1].recovery_syncs, 1);
    }

    #[test]
    fn late_visibility_can_transfer_to_the_early_pass() {
        // A camera rising from behind an occluder can transfer the entire
        // late set at once, before a newer early count arrives from the GPU.
        let capacity = 8192;
        assert!(draw_reserve(0, capacity) < 1200);
        assert!(early_reserve(0, 1200, capacity) >= 1200);
        assert_eq!(early_reserve(150, 0, capacity), draw_reserve(150, capacity));
        assert_eq!(early_reserve(800, 400, 1000), 1000);
    }

    const CAP: u32 = 10_000;
    const LISTS: [(Option<usize>, u32); 2] = [(None, CAP), (Some(0), CAP)];

    /// An early list (0) and its late one (1): 64 frames read back with
    /// `early` and `late` counts, each turning `turn`; the newest is frame 20,
    /// frames 20 to 22 were encoded with the late list at `late_bound`; this is
    /// frame 23.
    struct Case {
        history: VecDeque<Vec<u32>>,
        turns: VecDeque<f32>,
        steps: VecDeque<f32>,
        newest: (u64, Vec<u32>),
        log: VecDeque<Frame>,
    }

    fn case_with_step(early: u32, late: u32, turn: f32, step: f32, late_bound: u32) -> Case {
        let log = (20..23).map(|seq| Frame { seq, bounds: vec![9_000, late_bound], occlusion: true, quiet: true }).collect();
        Case {
            history: (0..WINDOW).map(|_| vec![early, late]).collect(),
            turns: (0..WINDOW).map(|_| turn).collect(),
            steps: (0..WINDOW).map(|_| step).collect(),
            newest: (20, vec![early, late]),
            log,
        }
    }

    fn case(early: u32, late: u32, turn: f32, late_bound: u32) -> Case {
        case_with_step(early, late, turn, 0.0, late_bound)
    }

    /// The bounds before the motion-aware ones (`begin_frame`): the reserves, the early floor.
    fn today(early: u32, late: u32) -> Vec<u32> {
        let e = draw_reserve(early, CAP).max(early_reserve(early, late, CAP));
        vec![e, draw_reserve(late, CAP).max(e).min(CAP)]
    }

    fn run(c: &Case, step: ViewStep, seq: u64) -> (Vec<u32>, (bool, bool)) {
        let mut b = today(c.newest.1[0], c.newest.1[1]);
        let peaks = c.history.iter().fold([0u32; 2], |[a, b], h| [a.max(h[0]), b.max(h[1])]);
        let seen = Seen { peaks: &peaks, turns: &c.turns, steps: &c.steps, newest: Some(&c.newest), log: &c.log };
        let took = motion_bounds(&LISTS, &seen, &mut b, step, seq, MARGIN);
        (b, took)
    }

    const STILL: ViewStep = ViewStep { turn: 0.008, step: 0.0, quiet: true, stream_added: None, occlusion: true };

    #[test]
    fn a_steady_turn_draws_the_late_list_to_its_own_reserve() {
        let c = case(6_000, 20, 0.008, 286);
        let (b, took) = run(&c, STILL, 23);
        assert_eq!(took, (true, true));
        assert_eq!(b[1], draw_reserve(20, CAP), "the late list's own reserve");
        // the newest early and late counts and the late bounds of frames 21 and 22.
        assert_eq!(b[0], 6_000 + 20 + 2 * 286 + MARGIN);
        assert!(b[0] < today(6_000, 20)[0]);
    }

    #[test]
    fn a_turn_past_the_window_or_the_limit_keeps_the_floor() {
        let c = case(6_000, 20, 0.008, 286);
        let (b, took) = run(&c, ViewStep { turn: 0.02, ..STILL }, 23);
        assert_eq!(b[1], today(6_000, 20)[1], "a faster turn than any read back");
        assert!(took.1, "the early list's exact bound does not depend on the turn");
        let fast = case(6_000, 20, 0.5, 286);
        let (b, _) = run(&fast, ViewStep { turn: STEADY_TURN_MAX * 1.5, ..STILL }, 23);
        assert_eq!(b[1], today(6_000, 20)[1], "a turn past STEADY_TURN_MAX, even one the window saw");
    }

    #[test]
    fn a_step_a_write_or_the_occlusion_off_keeps_todays_bounds() {
        let c = case(6_000, 20, 0.008, 286);
        let (b, _) = run(&c, ViewStep { step: 0.5, ..STILL }, 23);
        assert_eq!(b[1], today(6_000, 20)[1], "the eye moved");
        let (b, took) = run(&c, ViewStep { quiet: false, ..STILL }, 23);
        assert_eq!((b, took), (today(6_000, 20), (false, false)), "a streamed write");
        let (b, took) = run(&c, ViewStep { occlusion: false, ..STILL }, 23);
        assert_eq!((b, took), (today(6_000, 20), (false, false)), "no occlusion this frame");
        let mut off = case(6_000, 20, 0.008, 286);
        off.log.back_mut().unwrap().occlusion = false;
        let (b, took) = run(&off, STILL, 23);
        assert_eq!((b, took), (today(6_000, 20), (false, false)), "no occlusion last frame");
        let mut wrote = case(6_000, 20, 0.008, 286);
        wrote.log[1].quiet = false;
        let (b, took) = run(&wrote, STILL, 23);
        assert_eq!(b[0], today(6_000, 20)[0], "a write since the read-back: no exact early bound");
        assert!(took.0);
    }

    #[test]
    fn a_stale_or_recovered_read_back_keeps_the_floor() {
        let mut c = case(6_000, 20, 0.008, 286);
        c.newest.0 = 23 - STALE_FRAMES - 1;
        let (b, took) = run(&c, STILL, 23);
        assert_eq!((b, took), (today(6_000, 20), (false, false)), "stale, and frames since it not logged");
        let mut r = case(6_000, 20, 0.008, 286);
        r.turns[3] = -1.0;
        let (b, _) = run(&r, STILL, 23);
        assert_eq!(b[1], today(6_000, 20)[1], "the recovery's counts in the window");
    }

    #[test]
    fn the_exact_early_bound_covers_every_early_count() {
        // Objects come into view and leave it (a pseudo-random walk); the early
        // pass draws what the last late pass found visible, the late pass the
        // rest. Read-backs arrive three frames late, the late lists drawn to
        // their counts (no overflow): the early count never passes the bound.
        let n = 4_000usize;
        let mut seed = 0x9e37_79b9_u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut flags = vec![false; n];
        let mut counts: Vec<[u32; 2]> = vec![];
        let mut log: VecDeque<Frame> = VecDeque::new();
        let mut start = 0usize;
        for frame in 0..400u64 {
            if frame % 50 == 0 {
                start = (rand() % n as u64) as usize;
            }
            start = (start + (rand() % 7) as usize) % n;
            let len = 1_500 + (rand() % 400) as usize;
            let visible: Vec<bool> = (0..n).map(|i| (i + n - start) % n < len && rand() % 50 != 0).collect();
            let early = (0..n).filter(|&i| flags[i] && (i + n - start) % n < len).count() as u32;
            let late = (0..n).filter(|&i| visible[i] && !flags[i]).count() as u32;
            if frame >= 4 {
                let k = frame - 3;
                let newest = (k, counts[k as usize].to_vec());
                let turns: VecDeque<f32> = vec![0.0].into();
                let steps: VecDeque<f32> = vec![0.0].into();
                let seen = Seen { peaks: &newest.1, turns: &turns, steps: &steps, newest: Some(&newest), log: &log };
                let mut b = vec![CAP, CAP];
                motion_bounds(&LISTS, &seen, &mut b, ViewStep { turn: 0.0, ..STILL }, frame, MARGIN);
                assert!(early <= b[0], "frame {frame}: early {early} past its exact bound {}", b[0]);
                assert!(b[0] < CAP);
            }
            counts.push([early, late]);
            log.push_back(Frame { seq: frame, bounds: vec![early, late], occlusion: true, quiet: true });
            if log.len() > LOG_FRAMES {
                log.pop_front();
            }
            flags = visible;
        }
    }

    #[test]
    fn a_steady_move_tightens_late_list_and_sudden_step_falls_back() {
        let c = case_with_step(6_000, 20, 0.008, 3.5, 296);
        let (b, took) = run(&c, ViewStep { step: 3.5, ..STILL }, 23);
        assert_eq!(took, (true, true));
        assert_eq!(b[1], 2 * 20 + MARGIN, "moving steady frame keeps 2x peak + margin");
        assert!(b[1] < today(6_000, 20)[1]);
        // Accelerating past window_step + STEP_SLACK_M keeps the early floor.
        let (b_fast, took_fast) = run(&c, ViewStep { step: 4.0, ..STILL }, 23);
        assert_eq!(b_fast[1], today(6_000, 20)[1]);
        assert!(!took_fast.0);
        // Step past STEADY_MOVE_MAX_M keeps the early floor even if seen in window.
        let c_far = case_with_step(6_000, 20, 0.008, STEADY_MOVE_MAX_M + 1.0, 296);
        let (b_far, took_far) = run(&c_far, ViewStep { step: STEADY_MOVE_MAX_M + 1.0, ..STILL }, 23);
        assert_eq!(b_far[1], today(6_000, 20)[1]);
        assert!(!took_far.0);
    }

    #[test]
    fn an_incremental_stream_write_keeps_steady_with_headroom() {
        let c = case_with_step(6_000, 20, 0.008, 18.0, 296);
        // Incremental streaming delta keeps late tightening with exact added headroom,
        // while keeping the early list conservative (not chained).
        let (b, took) = run(&c, ViewStep { step: 18.0, quiet: false, stream_added: Some(48), ..STILL }, 23);
        assert_eq!(took, (true, false));
        assert_eq!(b[1], 2 * 20 + MARGIN + 48);
        assert_eq!(b[0], today(6_000, 20)[0]);
        // Larger tile-sized incremental streaming delta still tightens when own < early floor.
        let (b_mid, took_mid) = run(&c, ViewStep { step: 18.0, quiet: false, stream_added: Some(MARGIN + 100), ..STILL }, 23);
        assert_eq!(took_mid, (true, false));
        assert_eq!(b_mid[1], 2 * 20 + MARGIN + MARGIN + 100);
        assert_eq!(b_mid[0], today(6_000, 20)[0]);
        // Huge streaming delta past the early floor falls back to today's bound.
        let (b_big, took_big) = run(&c, ViewStep { step: 18.0, quiet: false, stream_added: Some(today(6_000, 20)[1]), ..STILL }, 23);
        assert_eq!((b_big, took_big), (today(6_000, 20), (false, false)));
    }

    #[test]
    fn rolling_peaks_match_a_fresh_scan_after_eviction_and_cuts() {
        let mut peaks = [0; 5];
        let mut history = VecDeque::new();
        let mut reference = VecDeque::new();
        for t in 0..(WINDOW * 5) {
            if t == WINDOW * 3 + 2 {
                history.clear();
                reference.clear();
            }
            let t = t as u32;
            let row = vec![t, u32::MAX - t, 0, t % 3, t.wrapping_mul(2_654_435_769) % 1000];
            reference.push_back(row.clone());
            if reference.len() > WINDOW {
                reference.pop_front();
            }
            push_counts(&mut history, &mut peaks, row);
            assert_eq!(history, reference);
            for (i, peak) in peaks.iter().enumerate() {
                assert_eq!(Some(*peak), reference.iter().map(|h| h[i]).max());
            }
        }
    }

    #[test]
    fn post_streaming_spike_is_trimmed_after_full_frames() {
        let mut peaks = [0; 5];
        let mut history: VecDeque<Vec<u32>> = VecDeque::new();
        let mut turns: VecDeque<f32> = VecDeque::new();
        let mut steps: VecDeque<f32> = VecDeque::new();
        // Lists: [early_gen, late_gen(floor 0), early_st, late_st(floor 2), early_lm]
        let floors = [None, Some(0), None, Some(2), None];
        // Pre-HLOD cold-start spike: 146k late_gen, 1422 late_st (visible_last == 0).
        for _ in 0..3 {
            push_counts(&mut history, &mut peaks, vec![5_697, 146_466, 1_645, 1_422, 0]);
            turns.push_back(-1.0);
            steps.push_back(-1.0);
        }
        // First 7 steady frames after HLOD activates: not yet `FULL_FRAMES` (8), must NOT trim.
        for _ in 0..(FULL_FRAMES - 1) {
            push_counts(&mut history, &mut peaks, vec![5_640, 200, 1_620, 200, 45]);
            turns.push_back(0.01);
            steps.push_back(0.0);
            assert!(!trim_stale_spike(&mut history, &mut turns, &mut steps, floors.iter().copied(), &mut peaks));
        }
        // 8th consecutive post-HLOD frame: trims the 3-frame pre-HLOD spike even though
        // floored `late_st` also dropped from 1422 to 200 (it keeps `early_st` as its floor).
        push_counts(&mut history, &mut peaks, vec![5_640, 200, 1_620, 200, 45]);
        turns.push_back(0.01);
        steps.push_back(0.0);
        assert!(trim_stale_spike(&mut history, &mut turns, &mut steps, floors.iter().copied(), &mut peaks));
        assert_eq!(peaks, [5_640, 200, 1_620, 200, 45]);
        assert_eq!(history.len(), FULL_FRAMES as usize);
        assert_eq!(history.iter().map(|h| h[1]).max(), Some(200));
        assert!(turns.iter().all(|&t| t >= 0.0));

        // Moderate drop on an unfloored early list prevents trimming so turning headroom is preserved.
        let mut h2: VecDeque<Vec<u32>> = VecDeque::from(vec![vec![146_481, 2_000]]);
        let mut t2: VecDeque<f32> = VecDeque::from(vec![0.01]);
        let mut s2: VecDeque<f32> = VecDeque::from(vec![0.0]);
        for _ in 0..FULL_FRAMES {
            h2.push_back(vec![5_640, 600]);
            t2.push_back(0.01);
            s2.push_back(0.0);
        }
        assert!(!trim_stale_spike(&mut h2, &mut t2, &mut s2, [None, None].into_iter(), &mut [146_481, 2_000]));
        assert_eq!(h2.len(), FULL_FRAMES as usize + 1);
    }

    #[test]
    fn staggered_min_window_keeps_recovered_bounds_and_smooth_overflow_raises_without_sync() {
        // Staggered shadow cascades (`min_window = 4`): after `full_left` expires,
        // keep `recovered_bounds` active while `stale` or `history.len() < 4` so
        // an unrefreshed cascade's zero readback never collapses its bound to MARGIN.
        assert!(use_full_bounds(1, 0, true, true, 4));
        assert!(use_full_bounds(1, 0, true, false, 4));
        assert!(use_full_bounds(3, 0, true, false, 4));
        assert!(!use_full_bounds(4, 0, true, false, 4));
        // Non-staggered list (`min_window = 1`): drops recovery as soon as `stale` clears.
        assert!(!use_full_bounds(1, 0, true, false, 1));

        // Smooth-walk overflow with existing history raises bounds by 2x + early floor.
        let history = VecDeque::from(vec![vec![600, 120]]);
        let raised = smooth_overflow_bounds(&LISTS, &history, &[610, 420], &[900, 360], MARGIN);
        assert!(raised[0] >= 1_800 && raised[0] <= CAP, "early bound doubled: {raised:?}");
        assert!(raised[1] >= raised[0] && raised[1] >= 420 * 2, "late bound covers early floor and overflow: {raised:?}");

        // Non-blocking seeded overflow (e.g. `probe` with `recover_sync: false`, `recover_seed: Some(8192)`):
        // even with empty history, raises cleanly on CPU above 2x observed count without sync recovery.
        let probe_lists = [(None, 209_973u32)];
        let empty = VecDeque::new();
        let raised_probe = smooth_overflow_bounds(&probe_lists, &empty, &[10_000], &[8_192], 512);
        assert!(raised_probe[0] >= 20_000 && raised_probe[0] < 209_973, "probe CPU overflow raise: {raised_probe:?}");
    }
}
