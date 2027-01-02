//! `--refit-moved-ray-vertices`: a structure whose vertices were rewritten in
//! place (a door, a lift, a leaf that swings) is refitted in the same frame.
//!
//! One rule for every writer: `Renderer::write_vertices` and `write_moved` say
//! "these moved", `write` says "these were uploaded". The scene keeps which
//! structure reads which range of the vertex buffer, from the geometries of
//! every entry. A write that changes a position marks each structure holding
//! it. The next structure update refits the marked ones:
//!
//! - at most `MOST` structures and `MOST_TRIANGLES` triangles a frame (one
//!   larger alone). Those that waited go first, then the nearest. One that
//!   waits stays in the scene with its old shape;
//! - the first time, a structure is built again so that it can be refitted;
//! - the static set keeps its identity, so the radiance field is not restarted:
//!   it sees another build and runs its motion guard;
//! - a structure left alone for `IDLE` frames that was refitted more than
//!   `FULL_AFTER` times, or whose moved part spread the boxes by `GROWN`, is built
//!   once more, one a frame and only when nothing else waits.
//!
//! A frame in which no position changed adds no work.
//!
//! Order of passes: a refit is in place, so it is made only while builds and ray
//! passes are ordered (`--order-ray-structures`, on by default; vendored
//! `structure_order.rs`): the encoder that refits writes a token that every
//! tracing pass reads, so passes of the frames before finish first and later
//! ones wait. Without that order the structure is built in full, as today.
use std::collections::{BTreeMap, HashMap};

use glam::Vec3;

use super::{RtGeom, RtKey};
use crate::scene::Vertex;

pub const SWITCHES: [&str; 2] = ["--refit-moved-ray-vertices", "--no-refit-moved-ray-vertices"];

/// Structures and triangles refitted in one frame.
const MOST: usize = 4;
const MOST_TRIANGLES: u64 = 200_000;
/// As a moving body's slot (refit.rs `FULL_EVERY`).
const FULL_AFTER: u32 = 64;
/// The surface of the box round the moved part as built and as it is now, over that as built.
const GROWN: f32 = 1.5;
const IDLE: u64 = 30;
/// Vertices a page of the range index.
const PAGE: u32 = 4096;
/// A wider geometry may have been assigned the rest of the arena before
/// its indices arrived. Require proof from the draw's actual index stream.
const LONGEST: u32 = 1 << 20;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--refit-moved-ray-vertices" => true,
        "--no-refit-moved-ray-vertices" => false,
        _ => on,
    })
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

pub(super) fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(|f| f.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The lab's `moved_ray_refit` changes it between frames.
pub(crate) fn on() -> bool {
    crate::lab::toggle_bool("moved_ray_refit", asked())
}

/// Whether the range index is kept: also in a lab, which may switch it on later.
pub(super) fn indexed() -> bool {
    asked() || crate::lab::enabled()
}

/// What the next build of a marked structure is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// A full build of a structure that can be refitted afterwards.
    Build,
    Refit,
    /// The later full build, after the motion.
    Again,
}

/// Whether this step needs a structure of its own. The first one, to be
/// refittable. And every one while builds and ray passes are not ordered: the
/// old one may still be under the rays of an earlier frame.
pub(super) fn new_structure(step: Step, updatable: bool, ordered: bool) -> bool {
    !ordered || step == Step::Build && !updatable
}

/// What the scene knows of a resident structure.
#[derive(Clone, Copy)]
pub(super) struct Resident {
    pub distance: f32,
    pub triangles: u64,
    pub updatable: bool,
}

#[derive(Clone, Copy)]
struct Box3(Vec3, Vec3);

impl Box3 {
    const NONE: Box3 = Box3(Vec3::MAX, Vec3::MIN);
    fn add(&mut self, p: Vec3) {
        self.0 = self.0.min(p);
        self.1 = self.1.max(p);
    }
    fn joined(mut self, o: Box3) -> Box3 {
        self.add(o.0);
        self.add(o.1);
        self
    }
    /// Half the surface, thin sides taken as 0.1 m.
    fn surface(self) -> f32 {
        let d = (self.1 - self.0).max(Vec3::splat(0.1));
        d.x * d.y + d.y * d.z + d.z * d.x
    }
}

#[derive(Default)]
struct Held {
    // Keep the union across overlapping writes. Neither the last range nor
    // its box at the last build bounds all previously edited vertices.
    swept: Option<Box3>,
    unknown_bounds: bool,
    pending: bool,
    waited: bool,
    refits: u32,
    last_frame: u64,
    /// For each written range (by its first vertex): its box at the last full
    /// build (near enough: at the first write after it) and now.
    ranges: HashMap<u32, (Box3, Box3)>,
}

impl Held {
    fn worn(&self) -> bool {
        self.refits > FULL_AFTER
            || self.refits > 0 && self.ranges.values().any(|&(built, now)| built.joined(now).surface() > GROWN * built.surface())
    }

    fn built(&mut self) {
        self.refits = 0;
        for (built, now) in self.ranges.values_mut() {
            *built = *now;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Counts {
    builds: u64,
    refits: u64,
    waits: u64,
    again: u64,
}

#[derive(Default)]
pub(super) struct Moves {
    /// Page of the vertex buffer to the entries that read in it.
    pages: HashMap<u32, Vec<RtKey>>,
    /// The position last written of each vertex that a structure holds.
    last: BTreeMap<u32, [f32; 3]>,
    held: BTreeMap<RtKey, Held>,
    // A missing or arena-wide vertex range is not proof of static ownership.
    indexed_sources: std::collections::HashSet<RtKey>,
    // Keep only the occupied intervals of proven wide draws, including
    // completed kit uploads. They retire with the original registration.
    shared: HashMap<RtKey, Vec<(u32, u32)>>,
    frame: Counts,
    total: Counts,
}

fn ranges(geoms: &[RtGeom]) -> impl Iterator<Item = (u32, u32)> + '_ {
    geoms.iter().filter(|g| g.vertex_count <= LONGEST).map(|g| (g.base_vertex, g.base_vertex.saturating_add(g.vertex_count)))
}

/// A complete set of intervals derived from the indices of a single
/// registration. No GPU ownership until the corresponding upload lands.
pub(crate) struct WideRanges(Vec<(u32, u32)>);

impl WideRanges {
    pub(crate) fn kit(geoms: &[RtGeom], source: crate::rt_gi::lumen::scene::source::Source<'_>) -> Option<Self> {
        if !indexed() || !geoms.iter().any(|g| g.vertex_count > LONGEST) {
            return None;
        }
        let end = source.vertex_at.checked_add(source.vertices.len().try_into().ok()?)?;
        source.index_at.checked_add(source.indices.len().try_into().ok()?)?;
        Self::prove(geoms, source.indices, u64::from(end), Some((source.vertex_at, source.index_at)))
    }

    /// Every draw must fit. For an initial arena the declared count may
    /// be open-ended. A landed pack instead has a known vertex extent and
    /// some of its glass or door triangles may be omitted from tracing.
    fn prove(geoms: &[RtGeom], indices: &[u32], end_vertex: u64, upload: Option<(u32, u32)>) -> Option<Self> {
        let (vertex_at, index_at) = upload.unwrap_or_default();
        let mut spans = BTreeMap::new();
        for g in geoms {
            let end = g.base_vertex.checked_add(g.vertex_count)?;
            if g.vertex_count == 0 || g.base_vertex < vertex_at || u64::from(end) > end_vertex
                || g.index_count < 3 || g.index_count % 3 != 0 {
                return None;
            }
            let first = g.first_index.checked_sub(index_at)?;
            let stop = first.checked_add(g.index_count)?;
            let draw = indices.get(first as usize..stop as usize)?;
            if g.vertex_count <= LONGEST {
                if draw.iter().any(|&i| i >= g.vertex_count) { return None; }
                continue;
            }
            let mut highest = 0;
            for &i in draw {
                if i >= g.vertex_count { return None; }
                let v = g.base_vertex + i;
                highest = highest.max(v + 1);
                let span = spans.entry(v / PAGE).or_insert((v, v + 1));
                span.0 = span.0.min(v);
                span.1 = span.1.max(v + 1);
            }
            if upload.is_none() && highest != end { return None; }
        }
        (!spans.is_empty()).then(|| Self(spans.into_values().collect()))
    }
}

impl Moves {
    /// An entry was registered. Its structure is built from the buffer as it is.
    pub fn added(&mut self, key: RtKey, geoms: &[RtGeom]) {
        if !geoms.is_empty() && geoms.iter().all(|g| (1..=LONGEST).contains(&g.vertex_count)
            && g.base_vertex.checked_add(g.vertex_count).is_some())
        {
            self.indexed_sources.insert(key);
        }
        for (first, end) in ranges(geoms) {
            self.track(key, first, end);
        }
    }

    fn track(&mut self, key: RtKey, first: u32, end: u32) {
        for page in first / PAGE..=(end - 1) / PAGE {
            let keys = self.pages.entry(page).or_default();
            if keys.last() != Some(&key) {
                keys.push(key);
            }
        }
        self.forget(first, end);
    }

    /// A large vertex_count may include a shared arena's unused prefix.
    /// Prove every wide draw from the same immutable indices used to make
    /// its BLAS, before any pose edits. Never promote just part of a key.
    pub(super) fn prove_shared(&mut self, key: RtKey, geoms: &[RtGeom], indices: &[u32], capacity: u64) {
        if self.indexed_sources.contains(&key) || self.held.contains_key(&key) {
            return;
        }
        if let Some(proof) = WideRanges::prove(geoms, indices, capacity, None) {
            self.install_ranges(key, proof);
        }
    }

    pub(super) fn install_ranges(&mut self, key: RtKey, WideRanges(ranges): WideRanges) {
        for &(first, end) in &ranges {
            self.track(key, first, end);
        }
        self.shared.insert(key, ranges);
        self.indexed_sources.insert(key);
    }

    /// A card may trust this registration only after all position writes
    /// are represented by the published BLAS. Expose conservative bounds to
    /// the multiview isolation check, including previously off-card blockers.
    pub fn card_bounds(&self, key: RtKey, min: Vec3, max: Vec3) -> Result<(Vec3, Vec3), &'static str> {
        if !self.indexed_sources.contains(&key) {
            return Err("incomplete static vertex ranges");
        }
        if let Some(h) = self.held.get(&key) {
            if h.pending {
                return Err("pending static refit");
            }
            let b = h.swept.filter(|_| !h.unknown_bounds).ok_or("unknown moved bounds")?;
            return Ok((min.min(b.0), max.max(b.1)));
        }
        Ok((min, max))
    }

    pub fn removed(&mut self, key: RtKey, geoms: &[RtGeom]) {
        self.indexed_sources.remove(&key);
        self.held.remove(&key);
        let shared = self.shared.remove(&key);
        for (first, end) in ranges(geoms).chain(shared.into_iter().flatten()) {
            for page in first / PAGE..=(end - 1) / PAGE {
                if let Some(keys) = self.pages.get_mut(&page) {
                    keys.retain(|k| *k != key);
                    if keys.is_empty() {
                        self.pages.remove(&page);
                    }
                }
            }
            // the range goes to another owner: what was written there is history
            self.forget(first, end);
        }
    }

    fn forget(&mut self, first: u32, end: u32) {
        while let Some((&v, _)) = self.last.range(first..end).next() {
            self.last.remove(&v);
        }
    }

    /// The structure was built in full by the ordinary path.
    pub fn built(&mut self, key: RtKey) {
        if let Some(h) = self.held.get_mut(&key) {
            h.pending = false;
            h.waited = false;
            h.built();
        }
    }

    /// Positions were written from vertex `first`. Marks every structure that
    /// holds a changed one and returns it with the box of the change.
    pub fn write<'a>(&mut self, first: u32, vertices: &[Vertex], geoms: impl Fn(RtKey) -> Option<&'a [RtGeom]>) -> Vec<(RtKey, Vec3, Vec3)> {
        let end = first.saturating_add(vertices.len() as u32);
        if end == first {
            return Vec::new();
        }
        let mut near: Vec<RtKey> = (first / PAGE..=(end - 1) / PAGE).filter_map(|p| self.pages.get(&p)).flatten().copied().collect();
        near.sort_unstable();
        near.dedup();
        let shared = &self.shared;
        let reads = |key: RtKey, a: u32, b: u32| geoms(key).is_some_and(|g| {
            ranges(g).chain(shared.get(&key).into_iter().flatten().copied()).any(|(x, y)| x < b && a < y)
        });
        near.retain(|&k| reads(k, first, end));
        if near.is_empty() {
            return Vec::new();
        }
        let (mut low, mut high, mut change, mut whole) = (u32::MAX, 0, Box3::NONE, Box3::NONE);
        let mut unknown = false;
        for (i, v) in (first..end).zip(vertices) {
            let now = Vec3::from_array(v.pos);
            unknown |= !now.is_finite();
            whole.add(now);
            let before = self.last.insert(i, v.pos);
            if before != Some(v.pos) {
                (low, high) = (low.min(i), high.max(i + 1));
                change.add(now);
                if let Some(p) = before {
                    change.add(Vec3::from_array(p));
                }
            }
        }
        if low >= high {
            return Vec::new();
        }
        near.retain(|&k| reads(k, low, high));
        for &key in &near {
            let h = self.held.entry(key).or_default();
            h.pending = true;
            h.unknown_bounds |= unknown;
            h.swept = Some(h.swept.map_or(change, |b| b.joined(change)));
            h.ranges.entry(first).or_insert((whole, whole)).1 = whole;
        }
        near.into_iter().map(|k| (k, change.0, change.1)).collect()
    }

    /// Whether an update has work here: a mark that waits, or, the switch gone
    /// off, a structure to build in full one last time.
    pub fn owes(&self, on: bool) -> bool {
        self.held.values().any(|h| h.pending || !on && h.refits > 0)
    }

    /// The switch went off: everything still marked or refitted, to be built
    /// in full once, all in one update. Nothing is kept afterwards.
    pub fn release(&mut self, resident: impl Fn(RtKey) -> Option<Resident>) -> Vec<(RtKey, Step)> {
        let out = self.held.iter()
            .filter(|&(&k, h)| (h.pending || h.refits > 0) && resident(k).is_some())
            .map(|(&k, _)| (k, Step::Again))
            .collect();
        self.held.clear();
        self.last.clear();
        self.frame = Counts::default();
        out
    }

    /// The structures to build or refit in this update. `resident`: None where
    /// there is none to refit (the ordinary build will read the buffer).
    /// `ordered`: whether ray passes and builds are kept in order.
    pub fn plan(&mut self, frame: u64, ordered: bool, resident: impl Fn(RtKey) -> Option<Resident>) -> Vec<(RtKey, Step)> {
        self.frame = Counts::default();
        let mut marked = Vec::new();
        for (&key, h) in &mut self.held {
            if !h.pending {
                continue;
            }
            match resident(key) {
                Some(r) => marked.push((!h.waited, r.distance, key, r)),
                None => {
                    h.pending = false;
                    h.waited = false;
                    h.built();
                }
            }
        }
        marked.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        let (mut out, mut triangles) = (Vec::new(), 0u64);
        for (_, _, key, r) in marked {
            let h = self.held.get_mut(&key).unwrap();
            h.last_frame = frame;
            if out.len() >= MOST || !out.is_empty() && triangles + r.triangles > MOST_TRIANGLES {
                h.waited = true;
                self.frame.waits += 1;
                continue;
            }
            triangles += r.triangles;
            h.pending = false;
            h.waited = false;
            let step = if r.updatable && ordered {
                h.refits += 1;
                self.frame.refits += 1;
                Step::Refit
            } else {
                h.built();
                self.frame.builds += 1;
                Step::Build
            };
            out.push((key, step));
        }
        if out.is_empty() {
            let due = self.held.iter()
                .filter(|(_, h)| !h.pending && h.worn() && frame.saturating_sub(h.last_frame) >= IDLE)
                .filter_map(|(&k, _)| resident(k).map(|r| (r.distance, k)))
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            if let Some((_, key)) = due {
                self.held.get_mut(&key).unwrap().built();
                self.frame.again += 1;
                out.push((key, Step::Again));
            }
        }
        self.total.builds += self.frame.builds;
        self.total.refits += self.frame.refits;
        self.total.waits += self.frame.waits;
        self.total.again += self.frame.again;
        out
    }

    pub fn status(&self) -> serde_json::Value {
        let of = |c: Counts| serde_json::json!({ "refits": c.refits, "waits": c.waits, "first_builds": c.builds, "later_builds": c.again });
        serde_json::json!({
            "on": on(),
            "marked_now": self.held.values().filter(|h| h.pending).count(),
            "ever_moved": self.held.len(),
            "verified_shared_sources": self.shared.len(),
            "last_update": of(self.frame),
            "since_start": of(self.total),
        })
    }
}

#[test]
fn lumen_surface_cache_wide_draws_track_only_proven_pages_and_revoke_on_replacement() {
    let key = RtKey::Cell(1, 2);
    let wide = RtGeom {
        base_vertex: 20, vertex_count: LONGEST + 3, first_index: 2,
        index_count: 3, material: 0, kind: 0,
    };
    let geoms = [wide, RtGeom { first_index: 5, ..wide }];
    let indices = [u32::MAX, u32::MAX, LONGEST, LONGEST + 1, LONGEST + 2, 1, 2, LONGEST + 2];
    let end = u64::from(wide.base_vertex + wide.vertex_count);
    let mut m = Moves::default();
    let bounds = |m: &Moves| m.card_bounds(key, Vec3::ZERO, Vec3::ONE);
    m.added(key, &geoms);
    for (ix, cap) in [(&indices[..7], end), (&indices[..], end - 1)] {
        m.prove_shared(key, &geoms, ix, cap);
        assert!(bounds(&m).is_err() && m.pages.is_empty());
    }
    for invalid in [0, wide.vertex_count, u32::MAX] {
        let mut ix = indices;
        ix[7] = invalid;
        m.prove_shared(key, &geoms, &ix, end);
        assert!(bounds(&m).is_err() && m.pages.is_empty(), "no partial proof");
    }
    m.prove_shared(key, &geoms, &indices, end);
    assert_eq!(bounds(&m), Ok((Vec3::ZERO, Vec3::ONE)));
    assert_eq!(m.pages.len(), 2);
    let write = |m: &mut Moves, first, x| {
        m.write(first, &[Vertex { pos: [x, 0., 0.], normal: 0, color: 0 }], |_| Some(&geoms))
    };
    assert!(write(&mut m, PAGE * 2, -4.).is_empty());
    assert!(write(&mut m, 23, -4.).is_empty());
    assert_eq!(write(&mut m, 21, -4.).len(), 1);
    assert_eq!(bounds(&m), Err("pending static refit"));
    m.built(key);
    assert_eq!(bounds(&m).unwrap().0.x, -4.);
    assert_eq!(write(&mut m, LONGEST + 22, 5.).len(), 1);
    assert!(bounds(&m).is_err());
    m.built(key);
    assert_eq!(bounds(&m).unwrap().1.x, 5.);
    m.removed(key, &geoms);
    assert!(m.pages.is_empty() && m.shared.is_empty());
    m.added(key, &geoms);
    assert!(bounds(&m).is_err(), "identical addresses are a new registration");
}

#[test]
fn lumen_surface_cache_kit_ranges_follow_landed_draws_edits_and_reuse() {
    use crate::rt_gi::lumen::scene::source::Source;
    let key = RtKey::Kit(7, 0);
    let other = RtKey::Kit(8, 0);
    // The first pack has a small fitting and a large building. Its
    // untraced final vertex can belong to a transparent window.
    let wide = RtGeom {
        base_vertex: 100, vertex_count: LONGEST + 4, first_index: 44,
        index_count: 3, material: 0, kind: 0,
    };
    let fitting = RtGeom { base_vertex: 97, vertex_count: 3, first_index: 47, ..wide };
    let geoms = [wide, fitting];
    let neighbor = [RtGeom { base_vertex: LONGEST + 104, first_index: 50, ..fitting }];
    let vertices = vec![Vertex { pos: [0.; 3], normal: 0, color: 0 }; LONGEST as usize + 7];
    let indices = [u32::MAX, 0, 1, LONGEST + 2, 0, 1, 2];
    let upload = Source { vertices: &vertices, indices: &indices, vertex_at: 97, index_at: 43 };
    let pending = with(true, || {
        for bad in [
            Source { vertex_at: u32::MAX, ..upload },
            Source { index_at: u32::MAX - 1, ..upload },
            Source { vertices: &vertices[..vertices.len() - 1], ..upload },
        ] {
            assert!(WideRanges::kit(&geoms, bad).is_none());
        }
        WideRanges::kit(&geoms, upload).unwrap()
    });
    let mut m = Moves::default();
    let bounds = |m: &Moves| m.card_bounds(key, Vec3::ZERO, Vec3::ONE);
    let write = |m: &mut Moves, at, x| {
        m.write(at, &[Vertex { pos: [x, 0., 0.], ..vertices[0] }], |k| {
            if k == key { Some(&geoms[..]) } else { Some(&neighbor[..]) }
        })
    };
    m.added(key, &geoms);
    assert!(bounds(&m).is_err(), "no proof from arena size alone");
    m.install_ranges(key, pending);
    m.added(other, &neighbor);
    assert_eq!(bounds(&m), Ok((Vec3::ZERO, Vec3::ONE)));
    // A neighboring tile shares the last reverse-index page.
    let changed = write(&mut m, LONGEST + 104, -8.);
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].0, other);
    assert_eq!(bounds(&m), Ok((Vec3::ZERO, Vec3::ONE)));
    assert!(write(&mut m, 2 * PAGE, 9.).is_empty());
    for (vertex, x) in [(LONGEST + 102, -3.), (97, -5.)] {
        let changed = write(&mut m, vertex, x);
        assert_eq!(changed.len(), 1);
        assert_eq!(changed[0].0, key);
        assert_eq!(bounds(&m), Err("pending static refit"));
        m.built(key);
        assert_eq!(bounds(&m).unwrap().0.x, x);
    }
    m.removed(key, &geoms);
    m.added(key, &geoms);
    assert!(bounds(&m).is_err(), "replacement cannot inherit the old registration");
    assert!(write(&mut m, LONGEST + 102, -4.).is_empty());
    m.install_ranges(key, with(true, || WideRanges::kit(&geoms, upload)).unwrap());
    assert_eq!(bounds(&m), Ok((Vec3::ZERO, Vec3::ONE)));
    assert_eq!(write(&mut m, LONGEST + 102, -4.).len(), 1);
}

#[test]
fn lumen_surface_cache_kit_ranges_reject_incomplete_uploads_and_overflow() {
    let wide = RtGeom {
        base_vertex: 10, vertex_count: LONGEST + 1, first_index: 90,
        index_count: 3, material: 0, kind: 0,
    };
    let narrow = RtGeom { base_vertex: 7, vertex_count: 3, first_index: 93, ..wide };
    let end = u64::from(LONGEST + 11);
    let indices = [0, 1, LONGEST, 0, 1, 2];
    let valid = |a, b, ix: &[u32], limit| WideRanges::prove(&[a, b], ix, limit, Some((7, 90))).is_some();
    assert!(valid(wide, narrow, &indices, end));
    assert!(!valid(wide, narrow, &indices, end - 1));
    assert!(!valid(wide, narrow, &indices[..5], end));
    assert!(!valid(wide, narrow, &[0, 1, LONGEST + 1, 0, 1, 2], end));
    assert!(!valid(wide, narrow, &[0, 1, LONGEST, 0, 1, 3], end));
    for bad in [
        RtGeom { base_vertex: 6, ..wide },
        RtGeom { base_vertex: u32::MAX, ..wide },
        RtGeom { first_index: 89, ..wide },
        RtGeom { first_index: u32::MAX, ..wide },
        RtGeom { index_count: 4, ..wide },
    ] {
        assert!(!valid(bad, narrow, &indices, end));
    }
}

#[test]
fn lumen_surface_cache_refit_proof_requires_known_ranges_and_a_complete_build() {
    let mut moves = Moves::default();
    let key = RtKey::StaticModel(1);
    let mut geom = RtGeom {
        base_vertex: 0, vertex_count: LONGEST + 1, first_index: 0,
        index_count: 3, material: 0, kind: 0,
    };
    let bounds = |m: &Moves| m.card_bounds(key, Vec3::ZERO, Vec3::ONE).ok();
    assert_eq!(bounds(&moves), None);
    moves.added(key, &[geom]);
    assert_eq!(bounds(&moves), None, "open-ended arena span");
    moves.removed(key, &[geom]);
    geom.vertex_count = 3;
    let known = [geom];
    moves.added(key, &known);
    assert_eq!(bounds(&moves), Some((Vec3::ZERO, Vec3::ONE)));
    let edit = |m: &mut Moves, x| {
        let v = Vertex { pos: [x, 0., 0.], normal: 0, color: 0 };
        m.write(0, &[v], |_| Some(&known[..]));
    };
    edit(&mut moves, -2.);
    assert_eq!(bounds(&moves), None, "waiting for the build");
    moves.built(key);
    assert_eq!(bounds(&moves), Some((Vec3::NEG_X * 2., Vec3::ONE)));
    edit(&mut moves, 5.);
    assert_eq!(bounds(&moves), None);
    moves.built(key);
    assert_eq!(bounds(&moves), Some((Vec3::NEG_X * 2., Vec3::new(5.,1.,1.))));
    edit(&mut moves, f32::NAN);
    moves.built(key);
    assert_eq!(bounds(&moves), None, "invalid position");
    moves.removed(key, &known);
    assert_eq!(bounds(&moves), None);
    moves.added(key, &known);
    assert_eq!(bounds(&moves), Some((Vec3::ZERO, Vec3::ONE)));
}

#[cfg(test)]
#[path = "moved_tests.rs"]
mod tests;
