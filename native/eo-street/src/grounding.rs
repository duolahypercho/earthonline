//! Where a building's ground floor stands, and what closes the gap under it,
//! as the browser game decides it for a streamed building:
//!
//! * the floor (`createStreetFrontFloor`, src/world/buildings/street-front-grade.js):
//!   the mean of the surface DRAWN in front of the street face, read
//!   `WALK_PROBE_M` outside the wall at `FLOOR_PROBE_STATIONS` stations
//!   (`floorProbeT`), through `drawnSurfaceAt` (paving where the street pass
//!   draws a walk, past a bank to the first walking slope, else the ground
//!   carpet), held within `FRONT_CLAMP_M` of the centre ground on a deep steep
//!   footprint (`clampDeepFootprint`); without a street face, the lowest corner
//!   of the surface grade (`surfaceGradeOf`). The front edge is the archetype
//!   front the facades use (eo-kit `choose_archetype_front_edge`).
//! * the foundation (`planBuildingFoundation`, building-foundations.js): the
//!   floor stays where it is and a skirt wall is carried down from it to
//!   `min(floor - minimumSkirt, support - embed)`, `support` being the lowest
//!   ground under the outline.
//!
//! Not ported: the yard floor rule (yard-floor-rule.js: a row house that owns
//! its front yard has its floor raised to the walk) and the door notches the
//! skirt turns round. The front walk rule (an entry where the walk is higher
//! than the mean has its floor raised to the walk) is `--front-walk-floor`
//! (`front_walk_level`), on by default since 2026-12-03 (`--no-front-walk-floor`:
//! the floor as before).

use crate::StreetWorld;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Kill switch (`--no-hillside-grounding`) restoring the legacy JS deep-lot
/// floor clamp (`clamp_deep`) and `js_base.max(mean)` authored-building rule
/// for matched A/B captures.
pub fn hillside_grounding_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == "--no-hillside-grounding"))
}

static FRONT_WALK_FLOOR: AtomicBool = AtomicBool::new(true);

/// `--front-walk-floor`: the front walk rule for a street-front floor. A floor
/// below the paving drawn beside its front (`front_walk_level`) is raised to it,
/// by at most `front_clamp_m`; it is never lowered. Without it a front whose
/// outline stands proud of the drawn wall (a stepped front: a bay or garage
/// projecting past the archetype front edge) read the unpaved ground inside the
/// outline, and the house stood sunk below the walk. On by default (the owner's
/// 1:1 decision, 2026-12-03); off: the floor as before.
pub fn set_front_walk_floor(on: bool) {
    FRONT_WALK_FLOOR.store(on, Ordering::Relaxed);
}

/// Whether `--front-walk-floor` is on.
pub fn front_walk_floor() -> bool {
    FRONT_WALK_FLOOR.load(Ordering::Relaxed)
}

static FRONT_YARDS: AtomicBool = AtomicBool::new(true);

/// `--front-yards` (on by default; `--no-front-yards`: the frontage as
/// `--front-walk-floor` alone draws it). With `--front-walk-floor` only.
pub fn set_front_yards(on: bool) {
    FRONT_YARDS.store(on, Ordering::Relaxed);
}

/// Whether `--front-yards` is on (with `--front-walk-floor`).
pub fn front_yards() -> bool {
    front_walk_floor() && FRONT_YARDS.load(Ordering::Relaxed)
}

/// A tag for the kit tile cache key (empty when off: the key is unchanged).
pub fn cache_tag() -> String {
    let tag: String = match (front_walk_floor(), front_yards()) {
        (false, _) => String::new(),
        (true, false) => "front-walk-floor-v5".into(),
        // (bump `front-yards-v<n>` whenever the yards or their dressing, eo-render
        // `front_yard`, draw differently: the kit tiles carry the dressing)
        (true, true) => "front-walk-floor-v5+front-yards-v5".into(),
    };
    // (`--ground-level`; bump `ground-level-v<n>` whenever its output changes)
    let tag = if ground_level() { format!("{tag}+ground-level-v1") } else { tag };
    // (`--one-ground`, eo-data `one_ground`) the seats read the drawn ground; off: the key as before
    let tag = format!("{tag}{}", eo_data::one_ground::cache_tag());
    // (`--street-relief`) the drawn ground behind a walk cut into a hill is the measured one
    // (bump `street-relief-v<n>` whenever it draws differently); off: the key as before
    match crate::ground::measured_relief() {
        Some((_, id)) => format!("{tag}+street-relief-v2:{id}"),
        None => tag,
    }
}

static GROUND_LEVEL: AtomicBool = AtomicBool::new(false);

/// `--ground-level` (off by default; `--no-ground-level`: the 1:1 base as it
/// was): houses that meet their street. The street's frontage stops at the
/// building outline (no paving run on into it), and a house's own front yard,
/// between its property line and its wall, is drawn from its planned front
/// (`YardFront`, installed by eo-render `ground_level`): the walk's own
/// concrete before its garage doors, entrances and the parts standing out of
/// its front, and planted ground (a lawn, a bed) elsewhere, all at the walk's
/// level. With `--front-walk-floor` and `--front-yards` only: either off, it
/// does nothing.
pub fn set_ground_level(on: bool) {
    GROUND_LEVEL.store(on, Ordering::Relaxed);
}

/// Whether `--ground-level` is on (with `--front-walk-floor` and `--front-yards`).
pub fn ground_level() -> bool {
    front_yards() && GROUND_LEVEL.load(Ordering::Relaxed)
}

/// (`--ground-level`) A house's planned front, as its yard is drawn: the front
/// edge (world metres, `n` its outward normal), the spans along it (s0, s1 from
/// `start`) kept paved in the walk's concrete (a driveway before each garage
/// door and its wings, a path before each entrance, the parts standing out of
/// the front at the ground), and the planting elsewhere: a lawn's tone (None:
/// no lawn, a strip planter alone) and a bed's tone along the wall (sRGB), and
/// the bed's depth (m).
#[derive(Clone, Debug)]
pub struct YardFront {
    pub start: [f64; 2],
    pub u: [f64; 2],
    pub n: [f64; 2],
    pub length: f64,
    pub hard: Vec<[f64; 2]>,
    pub lawn: Option<[u8; 3]>,
    pub bed: [u8; 3],
    pub bed_depth: f64,
}

/// A building's (kit record index) planned front, or None (not a house, no
/// street front, a shop on its ground storey, or not planned).
pub type YardFrontFn = std::sync::Arc<dyn Fn(u32) -> Option<std::sync::Arc<YardFront>> + Send + Sync>;

static YARD_FRONT: std::sync::OnceLock<YardFrontFn> = std::sync::OnceLock::new();

/// eo-render (`--ground-level`): install the planned fronts (once; later calls
/// are ignored). Without it (eo-street alone: the geometry gate) the yards are
/// paved as the frontage, stopped at the outline.
pub fn set_yard_front(f: YardFrontFn) {
    let _ = YARD_FRONT.set(f);
}

/// The vertex alpha a front yard's planted ground carries in a street tile
/// (`Layer::Ground`, whose other vertices carry 0): the renderer draws it in its
/// own tone (eo-render street.rs `to_gpu`), not the terrain's.
pub const YARD_GROUND_MARK: u32 = 0xa7;

/// (`--ground-level`) A yard is drawn only where the wall stands at least this
/// far behind the property line (m; INFERRED: a wall at the back of the walk
/// keeps the walk's concrete to its foot), a lawn only where it stands at least
/// `YARD_LAWN_MIN_M` behind it (INFERRED from Sunset fronts: shallower yards are
/// a strip planter beside the apron).
const YARD_MIN_M: f64 = 0.3;
const YARD_LAWN_MIN_M: f64 = 2.4;

impl StreetWorld {
    /// (`--ground-level`) One frontage piece of run `ei` between frames `a` and
    /// `b` on `side`, paved `fa` / `fb` out from the walk's outer edge at `ya` /
    /// `yb`: the public part (to the surveyed property line) as the walk's
    /// concrete, the house's own yard past it split along the house's planned
    /// front into paving (`YardFront::hard`) and planted ground (`Layer::Ground`
    /// marked `YARD_GROUND_MARK`), all at the same level. False when it drew
    /// nothing (no planned front for the house met here): the caller paves the
    /// piece as before.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn frontage_ground_level(&self, m: &mut crate::TileMesh, ei: usize, a: &crate::plan::Frame, b: &crate::plan::Frame, side: f64, walk: f64, fa: f64, fb: f64, ya: f64, yb: f64, tint: [u8; 3]) -> bool {
        let Some(hook) = YARD_FRONT.get() else { return false };
        if (b.s - a.s).abs() < 1e-6 {
            return false;
        }
        let e = &self.plan.entries[ei];
        let base = e.half + walk;
        let line = self.city.segments[e.road].right_of_way.filter(|r| *r > 0.0).map_or(0.0, |r| (r / 2.0 - base).max(0.0));
        if fa.max(fb) < line + YARD_MIN_M {
            return false;
        }
        let lerp = |p: f64, q: f64, t: f64| p + (q - p) * t;
        let frame = |t: f64| if t <= 0.0 { *a } else if t >= 1.0 { *b } else { a.split(*b, a.s + (b.s - a.s) * t) };
        // the house the frontage meets: a step past its depth at the piece's middle (or an end)
        let step = self.o.frontage_step.max(0.05);
        let house = [0.5, 0.0, 1.0].into_iter().find_map(|t| {
            let f = frame(t);
            let [x, z] = f.at(side * (base + lerp(fa, fb, t) + step * 0.5));
            self.buildings.at(x, z)
        });
        let Some(front) = house.and_then(|h| hook(h)) else { return false };
        // its front faces this street (a side wall along it, at a corner, keeps the paving)
        let mid = frame(0.5);
        let out = [side * mid.nx, side * mid.nz];
        if front.n[0] * out[0] + front.n[1] * out[1] > -0.7 {
            return false;
        }
        // the yard's middle line across the piece, and where the front's spans cross it
        let pa = a.at(side * (base + (line + fa) * 0.5));
        let pb = b.at(side * (base + (line + fb) * 0.5));
        let ab = [pb[0] - pa[0], pb[1] - pa[1]];
        let ab2 = ab[0] * ab[0] + ab[1] * ab[1];
        if ab2 < 1e-12 {
            return false;
        }
        let t_of = |s: f64| {
            let p = [front.start[0] + front.u[0] * s, front.start[1] + front.u[1] * s];
            ((p[0] - pa[0]) * ab[0] + (p[1] - pa[1]) * ab[1]) / ab2
        };
        let mut ts = vec![0.0, 1.0];
        for s in front.hard.iter().flat_map(|h| [h[0], h[1]]).chain([0.0, front.length]) {
            let t = t_of(s);
            if t > 1e-3 && t < 1.0 - 1e-3 {
                ts.push(t);
            }
        }
        ts.sort_by(f64::total_cmp);
        ts.dedup_by(|p, q| (*p - *q).abs() < 1e-3);
        let paved = |m: &mut crate::TileMesh, f0: &crate::plan::Frame, f1: &crate::plan::Frame, w: [f64; 4], y0: f64, y1: f64, layer: crate::Layer, c: [u8; 3]| {
            if (w[2] - w[0]).max(w[3] - w[1]) < 1e-3 {
                return;
            }
            let first = m.positions.len();
            let p = |f: &crate::plan::Frame, d: f64, y: f64| {
                let q = f.at(side * (base + d));
                [q[0], y, q[1]]
            };
            m.quad(layer, [p(f0, w[0], y0), p(f1, w[1], y1), p(f1, w[3], y1), p(f0, w[2], y0)], [c; 4], None);
            if layer == crate::Layer::Ground {
                for col in &mut m.colors[first..] {
                    *col = (*col & 0x00ff_ffff) | (YARD_GROUND_MARK << 24);
                }
            }
        };
        let clip_depth = |f: &crate::plan::Frame, raw_d: f64, y_ref: f64| -> f64 {
            if !self.o.sidewalk_blend || raw_d <= 0.0 {
                return raw_d;
            }
            let gap = crate::ground::level_gap_m();
            let mut d = step;
            while d <= raw_d + 1e-6 {
                let probe = d.min(raw_d);
                let [x, z] = f.at(side * (base + probe));
                if let Some(other_y) = self.paving_level_beside(x, z, Some(ei)) {
                    if (other_y - y_ref).abs() < gap {
                        return (probe - step).max(0.0);
                    }
                }
                d += step;
            }
            raw_d
        };
        for w in ts.windows(2) {
            let (t0, t1) = (w[0], w[1]);
            let (f0, f1) = (frame(t0), frame(t1));
            let (y0, y1) = (lerp(ya, yb, t0), lerp(ya, yb, t1));
            let (d0, d1) = (clip_depth(&f0, lerp(fa, fb, t0), y0), clip_depth(&f1, lerp(fa, fb, t1), y1));
            if d0.max(d1) < 1e-3 {
                continue;
            }
            let line0 = line.min(d0);
            let line1 = line.min(d1);
            let tm = (t0 + t1) * 0.5;
            let s = {
                let p = [pa[0] + ab[0] * tm, pa[1] + ab[1] * tm];
                (p[0] - front.start[0]) * front.u[0] + (p[1] - front.start[1]) * front.u[1]
            };
            let yard = d0.min(d1) - line0.min(line1);
            let soft = s > 0.0 && s < front.length && !front.hard.iter().any(|h| s > h[0] && s < h[1]) && yard >= YARD_MIN_M;
            if !soft {
                paved(m, &f0, &f1, [0.0, 0.0, d0, d1], y0, y1, crate::Layer::Sidewalk, tint);
                continue;
            }
            // the public walk to the property line, then the house's own planted ground
            paved(m, &f0, &f1, [0.0, 0.0, line0, line1], y0, y1, crate::Layer::Sidewalk, tint);
            match front.lawn.filter(|_| yard >= YARD_LAWN_MIN_M) {
                Some(lawn) => {
                    let bed = front.bed_depth.min(yard * 0.4);
                    paved(m, &f0, &f1, [line0, line1, (d0 - bed).max(line0), (d1 - bed).max(line1)], y0, y1, crate::Layer::Ground, lawn);
                    paved(m, &f0, &f1, [(d0 - bed).max(line0), (d1 - bed).max(line1), d0, d1], y0, y1, crate::Layer::Ground, front.bed);
                }
                None => paved(m, &f0, &f1, [line0, line1, d0, d1], y0, y1, crate::Layer::Ground, front.bed),
            }
        }
        true
    }
}

/// A footprint edge in world metres, `n` its outward normal.
#[derive(Clone, Copy, Debug)]
pub struct FrontEdge {
    pub start: [f64; 2],
    pub u: [f64; 2],
    pub n: [f64; 2],
    pub length: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Floor {
    pub y: f64,
    /// Read off a street front (else the lowest corner).
    pub from_front: bool,
    /// `clampDeepFootprint` moved it.
    pub clamped: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Foundation {
    pub base_y: f64,
    pub bottom_y: f64,
    pub support_min: f64,
}

fn shoelace(p: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for i in 0..p.len() {
        let (x, y) = (p[i], p[(i + 1) % p.len()]);
        a += x[0] * y[1] - y[0] * x[1];
    }
    a / 2.0
}

fn outward(a: [f64; 2], b: [f64; 2], sign: f64) -> Option<[f64; 2]> {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l = (dx * dx + dz * dz).sqrt();
    if l <= 1e-9 {
        return None;
    }
    Some(if sign > 0.0 { [dz / l, -dx / l] } else { [-dz / l, dx / l] })
}

/// A ring without a closing duplicate.
pub fn open_ring(ring: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut r = ring.to_vec();
    if r.len() > 1 {
        let (f, l) = (r[0], r[r.len() - 1]);
        if (f[0] - l[0]).abs() < 1e-9 && (f[1] - l[1]).abs() < 1e-9 {
            r.pop();
        }
    }
    r
}

impl StreetWorld {
    /// `floorProbeT`.
    pub fn floor_probe_t(&self, i: usize) -> f64 {
        0.05 + 0.9 * (i as f64 / (self.o.floor_probe_stations - 1) as f64)
    }

    /// The front probe points and their drawn surface.
    pub fn front_probes(&self, e: &FrontEdge) -> Vec<([f64; 2], f64)> {
        let p = self.o.walk_probe_m;
        (0..self.o.floor_probe_stations)
            .map(|i| {
                let t = self.floor_probe_t(i);
                let x = e.start[0] + e.u[0] * e.length * t + e.n[0] * p;
                let z = e.start[1] + e.u[1] * e.length * t + e.n[1] * p;
                ([x, z], self.surface_at(x, z, Some(e.n)))
            })
            .collect()
    }

    /// `surfaceGradeOf`: the drawn surface just outside each vertex, along its bisector.
    pub fn surface_grade(&self, ring: &[[f64; 2]]) -> Vec<f64> {
        let r = open_ring(ring);
        let sign = if shoelace(&r) > 0.0 { 1.0 } else { -1.0 };
        let n = r.len();
        let p = self.o.walk_probe_m;
        (0..n)
            .map(|i| {
                let (prev, pt, next) = (r[(i + n - 1) % n], r[i], r[(i + 1) % n]);
                let n0 = outward(prev, pt, sign);
                let n1 = outward(pt, next, sign);
                let (mut nx, mut nz) = (n0.map(|v| v[0]).unwrap_or(0.0) + n1.map(|v| v[0]).unwrap_or(0.0), n0.map(|v| v[1]).unwrap_or(0.0) + n1.map(|v| v[1]).unwrap_or(0.0));
                let l = (nx * nx + nz * nz).sqrt();
                if l > 1e-6 {
                    nx /= l;
                    nz /= l;
                } else {
                    let f = n1.or(n0).unwrap_or([0.0, 0.0]);
                    nx = f[0];
                    nz = f[1];
                }
                self.surface_at(pt[0] + nx * p, pt[1] + nz * p, Some([nx, nz]))
            })
            .collect()
    }

    /// `clampDeepFootprint` (terrain space, as the JS reads it).
    fn clamp_deep(&self, ring: &[[f64; 2]], y: f64) -> (f64, bool) {
        let (mut mn, mut mx, mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2], f64::MAX, f64::MIN);
        for q in ring {
            mn = [mn[0].min(q[0]), mn[1].min(q[1])];
            mx = [mx[0].max(q[0]), mx[1].max(q[1])];
            let h = self.ground(q[0], q[1]);
            lo = lo.min(h);
            hi = hi.max(h);
        }
        let centre = self.ground((mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0);
        if hi - lo > self.o.front_grade_max_relief_m {
            let c = y.max(centre - self.o.front_clamp_m).min(centre + self.o.front_clamp_m);
            return (c, (c - y).abs() > 1e-9);
        }
        (y, false)
    }

    /// The street-front floor of a building (`createStreetFrontFloor`).
    ///
    /// With hillside grounding enabled (default; `--no-hillside-grounding`
    /// restores the legacy clamp), a building with a street face seats flush at
    /// the mean drawn sidewalk in front of its entrance instead of letting
    /// `clamp_deep` yank steep-lot buildings up to 16 m below or 12 m above the
    /// street; `foundation()` carries its retaining skirt down to the lowest
    /// perimeter support.
    pub fn street_front_floor(&self, ring: &[[f64; 2]], front: Option<&FrontEdge>) -> Floor {
        let lowest = || {
            let g = self.surface_grade(ring);
            Floor { y: g.iter().copied().fold(f64::INFINITY, f64::min), from_front: false, clamped: false }
        };
        let Some(e) = front else { return lowest() };
        let probes = self.front_probes(e);
        let mean = probes.iter().map(|p| p.1).sum::<f64>() / probes.len() as f64;
        let (mut y, clamped) = if hillside_grounding_enabled() {
            (mean, false)
        } else {
            self.clamp_deep(ring, mean)
        };
        if front_walk_floor() {
            if let Some(w) = self.front_walk_level(e) {
                y = y.max(w.min(y + self.o.front_clamp_m));
            }
        }
        Floor { y, from_front: true, clamped }
    }

    /// The paving drawn beside a street front (`--front-walk-floor`): at each
    /// floor probe station, the drawn surface at the first point past the
    /// building outlines (where the street pass's frontage paving starts),
    /// marched out in frontage steps within the frontage reach; their median
    /// (a station or two that meet a driveway or the gap beside a neighbour do
    /// not pull the front's level down), or None when no station leaves the
    /// outlines within it.
    pub fn front_walk_level(&self, e: &FrontEdge) -> Option<f64> {
        let reach = self.o.frontage_reach + self.o.frontage_past_line;
        let step = self.o.frontage_step.max(0.05);
        let mut ys = vec![];
        for i in 0..self.o.floor_probe_stations {
            let t = self.floor_probe_t(i);
            let (bx, bz) = (e.start[0] + e.u[0] * e.length * t, e.start[1] + e.u[1] * e.length * t);
            let mut d = self.o.walk_probe_m;
            while d <= reach + 1e-9 {
                let (x, z) = (bx + e.n[0] * d, bz + e.n[1] * d);
                if !self.surface_owner().buildings.contains(x, z) {
                    ys.push(self.surface_at(x, z, Some(e.n)));
                    break;
                }
                d += step;
            }
        }
        if ys.is_empty() {
            return None;
        }
        ys.sort_by(f64::total_cmp);
        let k = ys.len() / 2;
        Some(if ys.len() % 2 == 1 { ys[k] } else { (ys[k - 1] + ys[k]) / 2.0 })
    }

    /// Perimeter samples (every metre at most), with their outward normals.
    pub fn perimeter_samples(&self, ring: &[[f64; 2]]) -> Vec<([f64; 2], [f64; 2])> {
        let r = open_ring(ring);
        let sign = if shoelace(&r) > 0.0 { 1.0 } else { -1.0 };
        let mut out = vec![];
        for i in 0..r.len() {
            let (a, b) = (r[i], r[(i + 1) % r.len()]);
            let Some(n) = outward(a, b, sign) else { continue };
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            let steps = (len.ceil() as usize).max(1);
            for s in 0..steps {
                let t = s as f64 / steps as f64;
                out.push(([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], n));
            }
        }
        out
    }

    /// The lowest ground the walls stand over: the drawn surface on the outline
    /// and just outside it, and the terrain mesh's vertices round the footprint.
    pub fn support_min(&self, ring: &[[f64; 2]]) -> f64 {
        let mut lo = f64::INFINITY;
        let p = self.o.walk_probe_m;
        let r = open_ring(ring);
        let sign = if shoelace(&r) > 0.0 { 1.0 } else { -1.0 };
        // The street surface tile the last probe read: the probes walk the
        // outline every 0.25 m, two reads at each of nine distances, so nearly
        // every one is in the tile before it. Each read through the street
        // world's tile cache took its lock, and the far layer's six bake threads
        // spent half their time waiting on it (a tile is the same whoever builds it).
        let mut tile = None;
        for i in 0..r.len() {
            let (a, b) = (r[i], r[(i + 1) % r.len()]);
            let Some(n) = outward(a, b, sign) else { continue };
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            let steps = ((len / 0.25).ceil() as usize).max(1);
            for s in 0..=steps {
                let t = s as f64 / steps as f64;
                let q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                // each probe distance and 3 cm either side of it, so a
                // steep bank face standing at the probe (two levels meeting) is
                // read at its foot whichever side of it a probe lands on.
                for d in [-0.03, 0.0, 0.03, 0.07, 0.1, 0.13, p - 0.03, p, p + 0.03] {
                    let (x, z) = (q[0] + n[0] * d, q[1] + n[1] * d);
                    if let Some(parent) = &self.default_surface_parent {
                        let y = parent
                            .analytic_paved_layer_and_height(x, z)
                            .map_or_else(|| parent.carpet_y(x, z), |(h, _)| h);
                        lo = lo.min(y);
                        if parent.o.streetscape {
                            lo = lo.min(parent.carpet_y(x, z)).min(parent.edge_ground(x, z));
                        }
                        continue;
                    }
                    let key = crate::tile_key(x, z);
                    if tile.as_ref().is_none_or(|(k, _)| *k != key) {
                        tile = Some((key, self.surface_tile(key)));
                    }
                    let Some((_, st)) = &tile else { continue };
                    // `surface_at(x, z, None)`: the paving here, else the ground carpet.
                    lo = lo.min(st.height(x, z).unwrap_or_else(|| self.carpet_y(x, z)));
                    // where a bank's steep face stands over lower
                    // paving, the skirt reaches the lower of the two (`paved_heights`).
                    if let Some(h) = st.heights(x, z).into_iter().reduce(f64::min) {
                        lo = lo.min(h);
                    }
                    if self.o.streetscape {
                        lo = lo.min(self.carpet_y(x, z)).min(self.edge_ground(x, z));
                    }
                }
                lo = lo.min(self.carpet_y(q[0], q[1]));
            }
            // Under `--streetscape`, also probe outward along every footprint corner bisector
            // so acute wedge buildings on sloped sidewalks/empty lots anchor their foundation
            // skirts solidly below adjacent terrain & sidewalk grade (zero corner air gaps!).
            if self.o.streetscape || self.default_surface_parent.as_ref().is_some_and(|par| par.o.streetscape) {
                let prev_v = r[(i + r.len() - 1) % r.len()];
                if let Some(n_prev) = outward(prev_v, a, sign) {
                    let bx = n_prev[0] + n[0];
                    let bz = n_prev[1] + n[1];
                    let bl = bx.hypot(bz);
                    if bl > 1e-4 {
                        let bdir = [bx / bl, bz / bl];
                        for d in [0.0, 0.1, p, p * 2.0] {
                            let (x, z) = (a[0] + bdir[0] * d, a[1] + bdir[1] * d);
                            if let Some(parent) = &self.default_surface_parent {
                                let y = parent
                                    .analytic_paved_layer_and_height(x, z)
                                    .map_or_else(|| parent.carpet_y(x, z), |(h, _)| h);
                                lo = lo.min(y).min(parent.carpet_y(x, z)).min(parent.edge_ground(x, z));
                            } else {
                                let key = crate::tile_key(x, z);
                                if tile.as_ref().is_none_or(|(k, _)| *k != key) {
                                    tile = Some((key, self.surface_tile(key)));
                                }
                                if let Some((_, st)) = &tile {
                                    lo = lo.min(st.height(x, z).unwrap_or_else(|| self.carpet_y(x, z)));
                                    if let Some(h) = st.heights(x, z).into_iter().reduce(f64::min) {
                                        lo = lo.min(h);
                                    }
                                }
                                lo = lo.min(self.carpet_y(x, z)).min(self.edge_ground(x, z));
                            }
                        }
                    }
                }
            }
        }
        lo
    }

    /// `planBuildingFoundation` with the archetype minimum skirt.
    pub fn foundation(&self, ring: &[[f64; 2]], base_y: f64, minimum_skirt: f64) -> Foundation {
        let support = self.support_min(ring);
        let bottom = (base_y - minimum_skirt.max(0.0)).min(support - self.o.foundation_embed_m.max(0.0));
        Foundation { base_y, bottom_y: bottom, support_min: support }
    }
}

/// Edge `i` of a record polygon (as the record lists it, a closing duplicate
/// kept: the authored modules number edges that way), with its outward normal.
pub fn record_edge(record: &[[f64; 2]], i: usize) -> Option<FrontEdge> {
    if record.len() < 3 {
        return None;
    }
    let open = open_ring(record);
    let sign = if shoelace(&open) > 0.0 { 1.0 } else { -1.0 };
    let (a, b) = (record[i % record.len()], record[(i + 1) % record.len()]);
    let n = outward(a, b, sign)?;
    let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
    Some(FrontEdge { start: a, u: [(b[0] - a[0]) / len, (b[1] - a[1]) / len], n, length: len })
}

impl StreetWorld {
    /// A Blender-built building's floor: aligned flush to the drawn sidewalk in
    /// front of its authored street face (with `--no-hillside-grounding`, kept
    /// at `js_base.max(mean)` as before so bare-terrain placements that stood
    /// above the drawn walk stayed raised).
    pub fn authored_floor(&self, record: &[[f64; 2]], edge_index: usize, js_base: f64) -> (f64, Option<FrontEdge>) {
        let Some(e) = record_edge(record, edge_index) else { return (js_base, None) };
        let pr = self.front_probes(&e);
        let mean = pr.iter().map(|p| p.1).sum::<f64>() / pr.len() as f64;
        let y = if hillside_grounding_enabled() { mean } else { js_base.max(mean) };
        (y, Some(e))
    }
}

/// What the measurement reads off one building.
#[derive(Clone, Debug)]
pub struct Grounding {
    pub floor_y: f64,
    pub bottom_y: f64,
    /// floor - mean drawn surface in front of the street face (None: no street face).
    pub front_gap: Option<f64>,
    /// Spread of the drawn surface along the front (max - min).
    pub front_spread: f64,
    /// floor - drawn surface outside each corner.
    pub corner_gaps: Vec<f64>,
    /// bottom of the building (skirt or base) - lowest drawn surface round the perimeter:
    /// > 0 is a visible gap under a wall.
    pub float_gap: f64,
    pub clamped: bool,
}

pub fn measure(w: &StreetWorld, ring: &[[f64; 2]], floor_y: f64, bottom_y: f64, front: Option<&FrontEdge>, clamped: bool) -> Grounding {
    let (front_gap, front_spread) = match front {
        Some(e) => {
            let pr = w.front_probes(e);
            let mean = pr.iter().map(|p| p.1).sum::<f64>() / pr.len() as f64;
            let (lo, hi) = pr.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
            (Some(floor_y - mean), hi - lo)
        }
        None => (None, 0.0),
    };
    let corner_gaps = w.surface_grade(ring).into_iter().map(|s| floor_y - s).collect();
    // Independently of how the skirt was sized: every 0.25 m round the outline,
    // the drawn surface on the wall line and 0.1 m and the probe distance out.
    let r = open_ring(ring);
    let sign = if shoelace(&r) > 0.0 { 1.0 } else { -1.0 };
    let mut lo = f64::INFINITY;
    for i in 0..r.len() {
        let (a, b) = (r[i], r[(i + 1) % r.len()]);
        let Some(n) = outward(a, b, sign) else { continue };
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let steps = ((len / 0.25).ceil() as usize).max(1);
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            for d in [0.0, 0.1, w.o.walk_probe_m] {
                lo = lo.min(w.surface_at(q[0] + n[0] * d, q[1] + n[1] * d, None));
            }
        }
    }
    Grounding { floor_y, bottom_y, front_gap, front_spread, corner_gaps, float_gap: bottom_y - lo, clamped }
}
