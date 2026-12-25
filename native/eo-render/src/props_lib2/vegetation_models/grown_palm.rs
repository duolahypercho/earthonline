//! (`--grown-palms`) One palm grower driven by the kinds' records
//! (eo-props `palm_kinds`), the successor of `date_palm` for every palm when the
//! switch is on: `date_palm` and `fan_palm` stay as the switch-off drawing.
//!
//! By construction: every frond starts inside the trunk's swelling, every
//! leaflet (or fan segment) has its root on its frond's stem, and every level
//! carries the same leaf as seen and about the same covered outline: the same
//! leaflets (their directions, lengths and hang), fewer and wider, each standing on
//! the stretch of stem it takes over, a level with fewer fronds widening theirs; a
//! fan's joined blade the same, its free tips fewer. So the crown neither thins nor
//! vanishes under a pixel with distance. No shade is painted into the colours.
//!
//! In weather wind a living leaflet's root moves with its stem and only its free
//! end flutters: its vertices carry the survey leaves' coding (props_instance.wgsl
//! `pr_world_leaf`: the sway as `-1 - sway`, the free share in the uv).
//!
//! Levels (triangles in the fronds, about): near `FROND_TRIS[0]` in the fronds with
//! folded blades and the trunk's scars; middle `FROND_TRIS[1]`; far mesh
//! `FROND_TRIS[2]`. Past the mesh the library's far picture (`--plant-pictures`).

use super::super::park_botanical_atlas::ParkBotanicalMats;
use super::{Builder, cross3, hash3, lin3_to_srgb, norm3};
use crate::props_lib::{P_LEAF, push_mat};
use crate::props_lib2::Out;
use eo_props::palm_kinds::{Bark, Form, Kind};

type V3 = [f32; 3];

/// Triangles the fronds of one stem take at each level.
const FROND_TRIS: [u32; 3] = [19_000, 3_200, 930];
/// The fewest leaflets a side a frond is drawn with.
const LEAST_PIECES: u32 = 4;
/// The draw edges of a grown palm (m): near to `[0]`, middle to `[1]`, far mesh to `[3]`.
/// The corridor's palms are resident and drawn at any distance, as the landmark meshes
/// they replace were; a tile's palm leaves with its tile long before the last edge.
/// Near ends at 30 m, where a near leaflet's base (about 5 cm) still covers a pixel of a
/// 1080-line, 60 degree view (3.2 cm).
pub const LOD: [f32; 4] = [30.0, 130.0, 0.0, 3000.0];
/// The uv rows of a leaf vertex: free to flutter (the tip), and held (the root, and a
/// fan's joined blade). `pr_world_leaf` reads `max(0, 1 - 2 fract(4 v))`.
const V_FREE: f32 = 0.0;
const V_HELD: f32 = 0.125;
/// The share of a lanceolate leaflet's length x width that is leaf (INFERRED: a blade
/// widest near its base, tapering to a point).
const BLADE_SHARE: f32 = 0.75;
/// The least sine of a leaflet's angle to its base: one lying closer along the stem has its
/// base turned off it.
const MIN_SLANT: f32 = 0.45;
/// Close up a fan's segments are pleated: each a V along its midrib, keeled below, split from
/// its neighbours along the ridges (the records' `ucla-wr`), its sides standing up this far
/// from flat (degrees; INFERRED: no source read gives the angle).
const PLEAT_DEG: f32 = 28.0;
/// The bark maps repeat up the trunk every this many metres.
const BARK_TILE_M: f32 = 1.6;
/// A diamond scar's course up the trunk (m) and its relief, a share of the radius
/// (INFERRED from the photographs' scar rows).
const SCAR_COURSE_M: f32 = 0.28;
const SCAR_RELIEF: f32 = 0.09;

/// The grower's plain materials (vertex colours).
#[derive(Clone, Copy)]
pub(crate) struct PalmMats {
    /// Living leaf: lit through as the other leaves (`P_LEAF`).
    pub leaf: u32,
    pub dead: u32,
    /// Petioles, spines, stalks, sheaths.
    pub stem: u32,
    /// Cut leaf bases.
    pub boot: u32,
    pub fruit: u32,
}

/// One frond as built, for the tests.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Frond {
    /// Its stem, from the trunk out.
    pub path: Vec<V3>,
    pub dead: bool,
    /// Each leaflet's root on the stem and its vertices.
    pub leaflets: Vec<(V3, std::ops::Range<u32>)>,
    /// The stem it belongs to.
    pub stem: usize,
}

/// One trunk as built: its swelling and boss by height.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Stem {
    pub base: V3,
    pub top: V3,
    /// (height, radius) of the boss and trunk top, rising.
    pub profile: Vec<(f32, f32)>,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Grown {
    pub fronds: Vec<Frond>,
    pub stems: Vec<Stem>,
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V3, k: f32) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct Ctx<'a> {
    b: &'a mut Builder,
    k: &'a Kind,
    m: PalmMats,
    lod: u32,
    seed: u32,
}

impl Stem {
    /// The trunk's axis at height `y`: it leaves the vertical as it rises.
    pub fn axis(&self, y: f32) -> V3 {
        let t = ((y - self.base[1]) / (self.top[1] - self.base[1]).max(0.1)).clamp(0.0, 1.0);
        [lerp(self.base[0], self.top[0], t * t), y, lerp(self.base[2], self.top[2], t * t)]
    }
}

impl Ctx<'_> {
    fn draw(&self, i: u32, salt: u32) -> f32 {
        hash3(i as i32, salt as i32, 5, self.seed)
    }

    fn vert(&mut self, p: V3, n: V3, c: V3, m: u32, sway: f32, free: bool) -> u32 {
        // living leaves alone flutter (`P_LEAF`)
        let leaf = m == self.m.leaf;
        let uv = [0.5, if leaf && !free { V_HELD } else { V_FREE }];
        let id = self.b.vert(p, n, uv, lin3_to_srgb(c.map(|v| v.clamp(0.0, 1.0))), m);
        self.b.v[id as usize].pad = if leaf { -1.0 - sway } else { sway }.to_bits();
        id
    }

    fn tri(&mut self, p: [V3; 3], c: V3, m: u32, sway: f32) {
        self.tri_free(p, [false; 3], c, m, sway);
    }

    /// `tri`, `free` naming the corners a leaf's flutter moves.
    fn tri_free(&mut self, p: [V3; 3], free: [bool; 3], c: V3, m: u32, sway: f32) {
        let n = norm3(cross3(sub(p[1], p[0]), sub(p[2], p[0])));
        let ids = [0, 1, 2].map(|i| self.vert(p[i], n, c, m, sway, free[i]));
        self.b.tri(false, ids[0], ids[1], ids[2]);
    }

    /// A flat ribbon along `path`, its half width from `w(t)`.
    fn ribbon(&mut self, path: &[V3], w: &dyn Fn(f32) -> f32, c: V3, m: u32, sway: &dyn Fn(f32) -> f32) {
        let n = path.len() - 1;
        let mut prev: Option<[u32; 2]> = None;
        for (i, &p) in path.iter().enumerate() {
            let t = i as f32 / n as f32;
            let tan = norm3(sub(path[(i + 1).min(n)], path[i.saturating_sub(1)]));
            let side = side_of(tan);
            let up = cross3(side, tan);
            let cur = [-1.0f32, 1.0].map(|s| self.vert(add(p, mul(side, s * w(t))), up, c, m, sway(t), false));
            if let Some(a) = prev {
                self.b.tri(false, a[0], a[1], cur[1]);
                self.b.tri(false, a[0], cur[1], cur[0]);
            }
            prev = Some(cur);
        }
    }

    /// One leaflet that shows the eye `area` ([`seen`]) from `root` to `tip`, its width lying towards
    /// `along`, the stem's direction. `folded`: two halves in a V about the midrib (two
    /// triangles). Else one triangle that stands for several leaflets, its base along the
    /// stem, so neighbours meet on it. Returns its vertices.
    #[allow(clippy::too_many_arguments)]
    fn blade(&mut self, root: V3, tip: V3, along: V3, area: f32, folded: bool, c: V3, m: u32, sway: f32) -> std::ops::Range<u32> {
        let first = self.b.v.len() as u32;
        let axis = sub(tip, root);
        let l = len(axis).max(1e-4);
        let u = mul(axis, 1.0 / l);
        // the width's direction: `along` made square to the axis
        let mut w = sub(along, mul(u, dot(along, u)));
        if len(w) < 1e-3 {
            w = cross3(u, [0.3, 0.9, 0.2]);
        }
        let w = norm3(w);
        let mut n = norm3(cross3(u, w));
        if n[1] < 0.0 {
            n = mul(n, -1.0);
        }
        if folded {
            // a kite: its sides `half` off the midrib, lifted by the fold: l x half of leaf
            let (s, cf) = self.k.fold_deg.to_radians().sin_cos();
            let half = area / (l * seen(self.k.fold_deg));
            let mid = add(root, mul(axis, 0.38));
            let side = |k: f32| add(mid, add(mul(w, k * half * cf), mul(n, half * s)));
            let (a, b) = (side(1.0), side(-1.0));
            self.tri_free([root, a, tip], [false, true, true], c, m, sway);
            self.tri_free([root, tip, b], [false, true, true], c, m, sway);
        } else {
            // a triangle: its base on the stem about the root, its apex the tip
            let slant = (1.0 - dot(along, u).powi(2)).max(0.0).sqrt();
            let base = if slant < MIN_SLANT { add(mul(u, dot(along, u).signum() * (1.0 - MIN_SLANT * MIN_SLANT).sqrt()), mul(w, MIN_SLANT)) } else { along };
            let half = mul(base, area / (l * slant.max(MIN_SLANT)));
            self.tri_free([sub(root, half), add(root, half), tip], [false, false, true], c, m, sway);
        }
        first..self.b.v.len() as u32
    }
}

fn side_of(tan: V3) -> V3 {
    let s = cross3(tan, [0.0, 1.0, 0.0]);
    if len(s) < 1e-3 { [1.0, 0.0, 0.0] } else { norm3(s) }
}

/// A frond before it is drawn.
struct Plan {
    /// The stem at any share `t` of its length, and its direction there.
    path: Vec<V3>,
    length: f32,
    dead: bool,
    /// The thatch hugging the trunk (fan kinds).
    skirt: bool,
    /// The share of the crown's mean frond.
    size: f32,
    index: u32,
}

fn at(path: &[V3], t: f32) -> (V3, V3) {
    let n = path.len() - 1;
    let x = t.clamp(0.0, 1.0) * n as f32;
    let i = (x.floor() as usize).min(n - 1);
    let (a, b) = (path[i], path[i + 1]);
    (add(a, mul(sub(b, a), x - i as f32)), norm3(sub(b, a)))
}

/// Points along a frond from `base`: its angle `elev` at the base bending down by `arch`.
fn arc(base: V3, az: f32, sweep: f32, elev: f32, arch: f32, length: f32) -> Vec<V3> {
    const N: usize = 10;
    let mut p = base;
    let mut out = vec![p];
    for i in 0..N {
        let t = (i as f32 + 0.5) / N as f32;
        let e = (elev - arch * t.powf(1.5)).max(-1.55);
        let a = az + sweep * t * t;
        p = add(p, mul([e.cos() * a.cos(), e.sin(), e.cos() * a.sin()], length / N as f32));
        out.push(p);
    }
    out
}

/// The crown of one stem about its hub at the origin.
fn crown(k: &Kind, seed: u32, r_trunk: f32) -> Vec<Plan> {
    let d = |i: u32, s: u32| hash3(i as i32, s as i32, 9, seed);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let phase = d(0, 1) * std::f32::consts::TAU;
    let n = ((k.fronds as f32) * (0.93 + 0.14 * d(0, 2))).round() as u32;
    let mut out = Vec::new();
    for i in 0..n + k.dead_fronds {
        let dead = i >= n;
        let f = if dead { 1.0 } else { (i as f32 + 0.5) / n as f32 };
        let az = phase + i as f32 * golden + 0.25 * (d(i, 3) - 0.5);
        // young fronds short, the middle of the crown's the longest
        let grown = if f < 0.18 { 0.72 + 1.55 * f } else { 1.0 };
        let length = lerp(k.frond_m[0], k.frond_m[1], d(i, 4)) * grown * if dead { 0.85 } else { 1.0 };
        let (elev, arch) = if dead {
            (-(50.0 + 30.0 * d(i, 5)), 15.0 + 15.0 * d(i, 6))
        } else {
            // more fronds stand in the upper half of the head than under it
            (lerp(k.elevation_deg[0], k.elevation_deg[1], f) + 9.0 * (d(i, 5) - 0.5), lerp(k.arch_deg[0], k.arch_deg[1], f) + 9.0 * (d(i, 6) - 0.5))
        };
        let y = lerp(0.15, -0.62 * k.boss_h_m, f);
        // inside the swelling at the frond's own height, or inside the sheath column
        let r = if k.crownshaft_m > 0.0 { r_trunk * 0.5 } else { boss_radius(k, r_trunk, y) * 0.62 };
        let base = [az.cos() * r, y, az.sin() * r];
        out.push(Plan { path: arc(base, az, 0.22 * (d(i, 7) - 0.5), elev.to_radians(), arch.to_radians(), stem_length(k, length)), length, dead, skirt: false, size: 1.0, index: i });
    }
    // the thatch of dead fan leaves hanging down the trunk
    if k.skirt_m > 0.0 {
        let m = (k.skirt_m * 13.0).round() as u32;
        for i in 0..m {
            let t = (i as f32 + 0.5) / m as f32;
            let az = phase + i as f32 * golden;
            let y = -0.3 * k.boss_h_m - t * (k.skirt_m - 0.3 * k.boss_h_m).max(0.0) * 0.8;
            let r = 0.5 * k.trunk_d_m * 0.9;
            let base = [az.cos() * r, y, az.sin() * r];
            let length = 0.55 * lerp(k.frond_m[0], k.frond_m[1], d(i, 14));
            out.push(Plan { path: arc(base, az, 0.0, -(58.0 + 18.0 * d(i, 15)).to_radians(), 18f32.to_radians(), stem_length(k, length)), length, dead: true, skirt: true, size: 1.0, index: 10_000 + i });
        }
    }
    let mean = out.iter().map(|p| p.length).sum::<f32>() / out.len().max(1) as f32;
    for p in &mut out {
        p.size = p.length / mean;
    }
    out
}

/// The drawn stem of a leaf `length` long: the whole rachis, or a fan's petiole (its blade
/// stands on its end).
fn stem_length(k: &Kind, length: f32) -> f32 {
    match k.form {
        Form::Pinnate => length,
        Form::Fan => k.petiole_share * length,
    }
}

/// A pinnate leaflet's length at `u` of the leafy part, a share of the longest.
fn leaflet_env(u: f32) -> f32 {
    (0.62 + 0.38 * smooth(0.0, 0.22, u)) * (1.0 - 0.58 * smooth(0.66, 1.0, u))
}

/// The share of its leaf a blade folded by `fold` degrees shows, meaned over every side it is
/// seen from: a convex outline's mean width is its perimeter over pi (Cauchy), so the V's
/// triangle against the flat strip. A flat blade that stands for folded ones carries this much.
fn seen(fold: f32) -> f32 {
    0.5 * (1.0 + fold.to_radians().cos())
}

/// A pinnate crown's mean frond's leaf as [`seen`] (m2): every leaflet of the record. A fan's
/// is its blade's own shape.
fn frond_area(k: &Kind) -> f32 {
    let mean = (0..32).map(|i| leaflet_env((i as f32 + 0.5) / 32.0)).sum::<f32>() / 32.0;
    2.0 * k.leaflets as f32 * BLADE_SHARE * k.leaflet_width_m * k.leaflet_m * mean * seen(k.fold_deg)
}

struct Level {
    /// Leaflets a side (pinnate) or segments (fan) a frond.
    pieces: u32,
    folded: bool,
    stem_segs: usize,
    /// Every `step`th frond is drawn.
    step: u32,
}

fn level(k: &Kind, fronds: u32, lod: u32) -> Level {
    let sides = if k.form == Form::Pinnate { 2 } else { 1 };
    let budget = FROND_TRIS[lod as usize] / k.stems;
    // the drawn stem: the leaflets stand on it, so its bend is the frond's at this level
    let (stem_segs, spines): (usize, u32) = match lod {
        0 => (8, if k.spine_m > 0.0 { 8 } else { 0 }),
        1 => (4, 0),
        _ => (3, 0),
    };
    let stem = 2 * stem_segs as u32 + spines;
    // a fan's segment is its joined part and its free tip (two triangles, pleated four)
    let least = if k.form == Form::Fan { 2 } else { 1 };
    // (a fan's blade cannot widen: every one is drawn, in fewer segments)
    let step = if lod == 2 && k.form == Form::Pinnate {
        // as many fronds as hold `LEAST_PIECES` a side: one that stands for two has its leaflets
        // hide each other
        (fronds * (stem + LEAST_PIECES * sides * least)).div_ceil(budget).clamp(1, 4)
    } else {
        1
    };
    let per = (budget / fronds.div_ceil(step)).saturating_sub(stem);
    // close up, folded blades where they can be three in five of the real count
    let folded = lod == 0 && per / (2 * least * sides) >= k.leaflets * 3 / 5;
    let tris = if folded { 2 * least } else { least };
    Level { pieces: (per / (tris * sides)).clamp(LEAST_PIECES, k.leaflets), folded, stem_segs, step }
}

fn pinnate(c: &mut Ctx, p: &Plan, lv: &Level, area: f32, sway0: f32) -> Vec<(V3, std::ops::Range<u32>)> {
    let k = c.k;
    let n = lv.pieces;
    let (mat, col) = if p.dead { (c.m.dead, k.dead_leaf) } else { (c.m.leaf, k.leaf) };
    let age = (p.index as f32 / k.fronds as f32).min(1.0);
    let col = if p.dead { col } else { [0, 1, 2].map(|i| lerp(col[i], k.old_leaf[i], smooth(0.72, 1.0, age))) };
    let start = k.petiole_share;
    let t_of = |s: u32, j: u32| start + (1.0 - start) * ((j as f32 + 0.3 + 0.4 * s as f32) / n as f32).min(1.0);
    let env = |t: f32| leaflet_env((t - start) / (1.0 - start));
    let total: f32 = (0..2).flat_map(|s| (0..n).map(move |j| (s, j))).map(|(s, j)| env(t_of(s, j))).sum();
    let mut out = Vec::with_capacity(2 * n as usize);
    for s in 0..2u32 {
        let sg = if s == 0 { -1.0 } else { 1.0 };
        for j in 0..n {
            let t = t_of(s, j);
            let u = (t - start) / (1.0 - start);
            let (root, tan) = at(&p.path, t);
            let side = side_of(tan);
            let up = cross3(side, tan);
            let salt = 100 + 2 * j + s;
            let id = p.index * 997 + salt;
            // the planes the leaflets stand in, taken in turn along the stem
            let plane = if k.planes > 1 { ((j + s) % k.planes) as f32 / (k.planes - 1) as f32 - 0.5 } else { 0.0 };
            let lift = (k.fold_deg + plane * k.plane_spread_deg + 8.0 * (c.draw(id, 1) - 0.5)).to_radians();
            let rake = (k.rake_deg + 26.0 * u * u + 8.0 * (c.draw(id, 2) - 0.5)).to_radians();
            let out_dir = add(mul(side, sg * lift.cos()), mul(up, lift.sin()));
            let dir = norm3(add(mul(out_dir, rake.cos()), mul(tan, rake.sin())));
            let l = k.leaflet_m * env(t) * (0.9 + 0.2 * c.draw(id, 3));
            let droop = k.leaflet_droop * if p.dead { 2.0 } else { 0.5 + c.draw(id, 4) };
            let tip = add(root, add(mul(dir, l), [0.0, -droop * l, 0.0]));
            let a = area * p.size * env(t) / total;
            let tone = 0.88 + 0.24 * c.draw(id, 5);
            let sway = sway0 + 0.34 * t * t;
            // the same leaflet at every level: fewer of them stand on more of the stem
            let r = c.blade(root, tip, tan, a, lv.folded, mul(col, tone), mat, sway);
            out.push((root, r));
        }
    }
    out
}

fn fan(c: &mut Ctx, p: &Plan, lv: &Level, sway0: f32) -> Vec<(V3, std::ops::Range<u32>)> {
    let k = c.k;
    let n = lv.pieces;
    let (mat, col) = if p.dead { (c.m.dead, k.dead_leaf) } else { (c.m.leaf, k.leaf) };
    let age = (p.index as f32 / k.fronds as f32).min(1.0);
    let col = if p.dead { col } else { [0, 1, 2].map(|i| lerp(col[i], k.old_leaf[i], smooth(0.75, 1.0, age))) };
    let (hub, tan) = at(&p.path, 1.0);
    let side = side_of(tan);
    let up = cross3(side, tan);
    // the blade's own direction: on from the petiole, the lower leaves' turned down
    let fwd = norm3(add(tan, [0.0, -0.15 - 0.25 * age, 0.0]));
    let span = k.plane_spread_deg.to_radians() * if p.dead { 0.45 } else { 1.0 };
    let da = span / n as f32;
    // a direction round the fan, folded up into a V at its sides, and the blade's length there
    let dir = |a: f32| {
        let x = a / span;
        norm3(add(add(mul(fwd, a.cos()), mul(side, a.sin())), mul(up, 0.55 * k.fold_deg.to_radians().sin() * (2.0 * x.abs()).powi(2) - 0.05)))
    };
    let reach = |a: f32| 1.0 - 0.3 * (2.0 * a / span).powi(2);
    let joined = |a: f32| lerp(k.split[0], k.split[1], (2.0 * a / span).powi(2));
    // the joined blade's edge, the same point for both segments that meet there
    let edge = |a: f32| mul(dir(a), joined(a) * reach(a));
    // the free tip bends down from the split, its length kept
    let tip = |a: f32, off: f32, long: f32, droop: f32| {
        let d = dir(a + off);
        mul(add(mul(d, joined(a)), mul(norm3(add(d, [0.0, -droop, 0.0])), 1.0 - joined(a))), long * reach(a))
    };
    let droop = k.leaflet_droop * if p.dead { 2.0 } else { 1.0 };
    // the blade's leaf in `n` segments of a 1 m radius: a coarse one, its chords cutting the
    // round edge, takes the radius that gives it the leaf of the record's own count
    let leaf = |n: u32| -> f32 {
        let da = span / n as f32;
        (0..n).map(|j| {
            let a = -0.5 * span + (j as f32 + 0.5) * da;
            let (e0, e1, t) = (edge(a - 0.5 * da), edge(a + 0.5 * da), tip(a, 0.0, 1.0, droop));
            0.5 * (len(cross3(e0, e1)) + len(cross3(sub(e0, t), sub(e1, t))))
        }).sum()
    };
    let radius = k.leaflet_m * p.size.clamp(0.8, 1.2) * if p.skirt { 0.8 } else { 1.0 } * (leaf(k.leaflets) / leaf(n)).sqrt();
    let pleat = PLEAT_DEG.to_radians().tan();
    let mut out = Vec::with_capacity(n as usize);
    for j in 0..n {
        let id = p.index * 997 + 100 + j;
        let a = -0.5 * span + (j as f32 + 0.5) * da;
        let [e0, e1, tip] = [
            edge(a - 0.5 * da),
            edge(a + 0.5 * da),
            tip(a, 0.3 * da * (c.draw(id, 1) - 0.5), 0.9 + 0.2 * c.draw(id, 2), droop * (0.5 + c.draw(id, 3))),
        ].map(|q| add(hub, mul(q, radius)));
        let col = mul(col, 0.88 + 0.24 * c.draw(id, 4));
        let first = c.b.v.len() as u32;
        let sway = sway0 + 0.3;
        // the joined part out to the split, then the free segment to its tip
        if lv.folded {
            // the midrib runs at the bottom of the pleat
            let mid = sub(mul(add(e0, e1), 0.5), mul(norm3(cross3(sub(e1, e0), sub(e0, hub))), pleat * 0.5 * len(sub(e1, e0))));
            c.tri([hub, e0, mid], col, mat, sway);
            c.tri([hub, mid, e1], col, mat, sway);
            c.tri_free([e0, tip, mid], [false, true, false], col, mat, sway);
            c.tri_free([mid, tip, e1], [false, true, false], col, mat, sway);
        } else {
            c.tri([hub, e0, e1], col, mat, sway);
            c.tri_free([e0, tip, e1], [false, true, false], col, mat, sway);
        }
        out.push((hub, first..c.b.v.len() as u32));
    }
    out
}

/// The frond's stem: the rachis or petiole, with its spines close up.
fn frond_stem(c: &mut Ctx, p: &Plan, lv: &Level, sway0: f32) {
    let k = c.k;
    let w0 = if k.form == Form::Pinnate { 0.012 * p.length } else { 0.016 * p.length };
    let w1 = if k.form == Form::Pinnate { 0.004 } else { 0.4 * w0 };
    let col = if p.dead { mul(k.dead_leaf, 0.8) } else { k.stem };
    let m = if p.dead { c.m.dead_stem() } else { c.m.stem };
    c.ribbon(&p.path, &|t| lerp(w0, w1, t), col, m, &|t| sway0 + 0.34 * t * t);
    debug_assert_eq!(p.path.len(), lv.stem_segs + 1);
    if c.lod == 0 && k.spine_m > 0.0 && !p.dead {
        for j in 0..8u32 {
            let t = k.petiole_share * (0.3 + 0.7 * (j / 2) as f32 / 4.0);
            let (root, tan) = at(&p.path, t);
            let side = mul(side_of(tan), if j % 2 == 0 { 1.0 } else { -1.0 });
            let dir = norm3(add(add(side, mul(tan, 0.9)), mul(cross3(side_of(tan), tan), 0.4)));
            let tip = add(root, mul(dir, k.spine_m * (0.55 + 0.45 * c.draw(p.index * 31 + j, 8))));
            c.tri([sub(root, mul(tan, 0.012)), add(root, mul(tan, 0.012)), tip], mul(k.stem, 1.35), c.m.stem, sway0);
        }
    }
}

impl PalmMats {
    /// A dead frond's stem: the matte stem material (its colour is the dead leaf's).
    fn dead_stem(self) -> u32 {
        self.stem
    }
}

/// The fruit stalks: out of the crown's heart, hanging with their clusters.
fn fruit(c: &mut Ctx, boss_r: f32, sway0: f32) {
    let k = c.k;
    for s in 0..k.fruit_stalks {
        let az = (s as f32 + 0.6 * c.draw(s, 30)) / k.fruit_stalks as f32 * std::f32::consts::TAU;
        let base = [az.cos() * boss_r * 0.75, -0.15, az.sin() * boss_r * 0.75];
        let l = k.fruit_m * (0.8 + 0.4 * c.draw(s, 31)) + boss_r;
        let path = arc(base, az, 0.0, 0.75, 2.0, l);
        let segs: Vec<V3> = (0..=4).map(|i| at(&path, i as f32 / 4.0).0).collect();
        // the ripening stalks are the orange of the fruit
        let col = mul(k.fruit, 0.8);
        c.ribbon(&segs, &|_| 0.018, col, c.m.fruit, &|_| sway0);
        let n = match c.lod {
            0 => 22,
            1 => 7,
            _ => 2,
        };
        // the same fruit area at every level: fewer, larger tufts
        let size = 0.085 * (22.0 / n as f32).sqrt();
        for i in 0..n {
            let t = 0.55 + 0.45 * c.draw(s * 100 + i, 32);
            let p = at(&path, t).0;
            let r = 0.14 * (1.0 - (t - 0.78).abs() * 2.0).max(0.3);
            let o = [(c.draw(s * 100 + i, 33) - 0.5) * r * 2.0, (c.draw(s * 100 + i, 34) - 0.6) * r * 2.0, (c.draw(s * 100 + i, 35) - 0.5) * r * 2.0];
            let q = add(p, o);
            let spin = c.draw(s * 100 + i, 36) * std::f32::consts::TAU;
            let (ss, cs) = spin.sin_cos();
            let tone = 0.8 + 0.4 * c.draw(s * 100 + i, 37);
            c.tri([add(q, [cs * size, 0.0, ss * size]), add(q, [-cs * size, 0.0, -ss * size]), add(q, [0.0, -1.7 * size, 0.0])], mul(k.fruit, tone), c.m.fruit, sway0);
        }
    }
}

/// The boss's radius at `dy` from the hub (negative below), a swelling over the trunk's.
fn boss_radius(k: &Kind, r_trunk: f32, dy: f32) -> f32 {
    let r_boss = 0.5 * k.boss_d_m;
    let h = k.boss_h_m;
    let x = (dy / h).clamp(-1.0, 0.3);
    if x < -0.55 {
        lerp(r_trunk, r_boss, smooth(-1.0, -0.55, x))
    } else if x < -0.05 {
        r_boss
    } else {
        lerp(r_boss, r_boss * 0.55, smooth(-0.05, 0.3, x))
    }
}

/// The trunk from the ground to the hub, its scars as relief and its bark map tiled, then
/// the boss with its cut leaf bases and the green sheath column where the kind has one.
#[allow(clippy::too_many_arguments)]
fn trunk(c: &mut Ctx, pb: &ParkBotanicalMats, base: V3, hub: V3, r: f32, sway_top: f32) -> Stem {
    let k = c.k;
    let height = hub[1] - base[1];
    let shaft_top = hub[1] - k.boss_h_m.max(k.crownshaft_m).min(height * 0.6);
    let y0 = base[1] - 0.35;
    let stem = Stem { base, top: hub, profile: Vec::new() };
    let centre = |y: f32| stem.axis(y);
    let sides = [18u32, 9, 6][c.lod as usize];
    let step = match (c.lod, k.bark) {
        (0, Bark::Diamond) => SCAR_COURSE_M / 2.0,
        (0, _) => 0.2,
        (1, _) => 1.0,
        _ => 3.2,
    };
    let rows = (((shaft_top - y0) / step).ceil() as u32).clamp(2, 110);
    let phase = c.draw(0, 40) * std::f32::consts::TAU;
    let (seed, lod, bark) = (c.seed, c.lod, k.bark);
    let radius = move |a: f32, y: f32| {
        let flare = 1.0 + 0.16 * (1.0 - ((y - base[1]) / 0.7).clamp(0.0, 1.0)).powi(2);
        let taper = 1.0 - 0.07 * ((y - base[1]) / height.max(0.1)).clamp(0.0, 1.0);
        let relief = if lod > 0 {
            0.0
        } else {
            match bark {
                Bark::Diamond => {
                    let u = a / std::f32::consts::TAU * 9.0;
                    let v = (y - y0) / SCAR_COURSE_M;
                    let tri = |x: f32| 1.0 - (2.0 * x.rem_euclid(1.0) - 1.0).abs();
                    SCAR_RELIEF * ((tri(u + v) * tri(u - v)).sqrt() - 0.45)
                }
                Bark::Ringed => 0.035 * ((y / 0.17 * std::f32::consts::TAU).sin().max(-0.3) - 0.2),
                Bark::Fibre => 0.14 * (hash3((a * 12.0) as i32, (y * 7.0) as i32, 41, seed) - 0.5),
            }
        };
        r * flare * taper * (1.0 + relief)
    };
    let m = match k.bark {
        Bark::Diamond => pb.bark_date,
        _ => pb.bark_fan,
    };
    let point = |a: f32, y: f32| {
        let p = centre(y);
        let rr = radius(a, y);
        [p[0] + a.cos() * rr, y, p[2] + a.sin() * rr]
    };
    // each ring twice where the bark map starts again
    let mut prev: Option<(f32, Vec<u32>)> = None;
    for i in 0..=rows {
        let y = lerp(y0, shaft_top, i as f32 / rows as f32);
        let tile = prev.as_ref().map_or(((y - y0) / BARK_TILE_M).floor(), |(t, _)| *t);
        let ring = |c: &mut Ctx, tile: f32| -> Vec<u32> {
            (0..=sides)
                .map(|j| {
                    let a = phase + j as f32 / sides as f32 * std::f32::consts::TAU;
                    let p = point(a, y);
                    let ta = sub(point(a + 0.05, y), point(a - 0.05, y));
                    let ty = sub(point(a, y + 0.04), point(a, y - 0.04));
                    let mut n = norm3(cross3(ty, ta));
                    if n[0] * a.cos() + n[2] * a.sin() < 0.0 {
                        n = mul(n, -1.0);
                    }
                    let v = ((y - y0) / BARK_TILE_M - tile).clamp(0.0, 1.0);
                    let id = c.b.vert(p, n, [j as f32 / sides as f32, v], lin3_to_srgb(k.trunk), m);
                    c.b.v[id as usize].pad = (sway_top * ((y - y0) / (hub[1] - y0).max(0.1)).powi(2)).to_bits();
                    id
                })
                .collect()
        };
        let cur = ring(c, tile);
        if let Some((_, a)) = &prev {
            for j in 0..sides as usize {
                c.b.tri(false, a[j], cur[j], cur[j + 1]);
                c.b.tri(false, a[j], cur[j + 1], a[j + 1]);
            }
        }
        let next = ((y - y0) / BARK_TILE_M).floor();
        prev = Some(if next > tile && i < rows { (next, ring(c, next)) } else { (tile, cur) });
    }
    // the boss (or the sheath column) from the shaft's top to the hub
    let mut profile = Vec::new();
    let column = k.crownshaft_m > 0.0;
    let bsides = [14u32, 8, 5][c.lod as usize];
    let brows = [8u32, 4, 4][c.lod as usize];
    let top = hub[1] + 0.3 * k.boss_h_m.min(1.0);
    let mut last: Option<Vec<u32>> = None;
    for i in 0..=brows {
        let y = lerp(shaft_top, top, i as f32 / brows as f32);
        let rr = if column {
            lerp(r * 0.92, r * 0.6, smooth(shaft_top, top, y))
        } else {
            let under = y - hub[1];
            boss_radius(k, r, under).max(if under < -k.boss_h_m { r } else { 0.0 })
        };
        profile.push((y, rr));
        let p = centre(y);
        let (col, mm) = if column { (k.stem, c.m.stem) } else { (mul(k.boot, 0.75), c.m.boot) };
        let cur: Vec<u32> = (0..=bsides)
            .map(|j| {
                let a = phase + j as f32 / bsides as f32 * std::f32::consts::TAU;
                c.vert([p[0] + a.cos() * rr, y, p[2] + a.sin() * rr], [a.cos(), 0.0, a.sin()], col, mm, sway_top, false)
            })
            .collect();
        if let Some(a) = &last {
            for j in 0..bsides as usize {
                c.b.tri(false, a[j], cur[j], cur[j + 1]);
                c.b.tri(false, a[j], cur[j + 1], a[j + 1]);
            }
        }
        last = Some(cur);
    }
    // the cut leaf bases on a golden spiral round it (the pineapple), and down the shaft of a
    // fan palm not yet cleaned
    if c.lod == 0 {
        let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
        for i in 0..k.boots {
            let t = (i as f32 + 0.5) / k.boots as f32;
            // (from under the upper fronds' roots down: the pineapple shows below the head)
            let y = hub[1] - lerp(0.30, 1.0, t) * k.boss_h_m.min(height * 0.6);
            let a = phase + i as f32 * golden;
            let rr = boss_radius(k, r, y - hub[1]);
            let p = centre(y);
            let out = [a.cos(), 0.0, a.sin()];
            let tang = [-a.sin(), 0.0, a.cos()];
            let w = (rr * 0.30).clamp(0.05, 0.18);
            let at_r = add(p, mul(out, rr * 0.94));
            let root = [add(at_r, mul(tang, w)), sub(at_r, mul(tang, w)), add(at_r, [0.0, -1.6 * w, 0.0]), add(at_r, [0.0, 0.7 * w, 0.0])];
            // (a cut leaf base stands 20-30 cm out on the wide boss; INFERRED from the photographs)
            let end = add(at_r, add(mul(out, 1.7 * w), [0.0, 1.3 * w, 0.0]));
            let face = [add(end, mul(tang, 0.6 * w)), sub(end, mul(tang, 0.6 * w)), add(end, [0.0, -0.6 * w, 0.0]), add(end, [0.0, 0.45 * w, 0.0])];
            let tone = 0.8 + 0.4 * c.draw(i, 42);
            let (boot, m) = (c.k.boot, c.m.boot);
            for (x, y) in [(0, 2), (2, 1), (1, 3), (3, 0)] {
                c.tri([root[x], root[y], face[y]], mul(boot, 0.7 * tone), m, sway_top);
                c.tri([root[x], face[y], face[x]], mul(boot, 0.7 * tone), m, sway_top);
            }
            // the cut face, paler
            c.tri([face[0], face[2], face[1]], mul(boot, 1.3 * tone), m, sway_top);
            c.tri([face[0], face[1], face[3]], mul(boot, 1.3 * tone), m, sway_top);
        }
    }
    Stem { profile, ..stem }
}

/// Every kind's variants at their three levels, in the records' order: the meshes
/// `props_lib` gives the palms' models (the library's last ones).
pub(crate) fn cook(out: &mut Out, pb: &ParkBotanicalMats) -> Vec<[u32; 3]> {
    let white = [255u8; 3];
    let m = PalmMats {
        leaf: push_mat(out.materials, white, 0.55, 0.0, P_LEAF, 0),
        dead: push_mat(out.materials, white, 0.85, 0.0, 0, 0),
        stem: push_mat(out.materials, white, 0.6, 0.0, 0, 0),
        boot: push_mat(out.materials, white, 0.9, 0.0, 0, 0),
        fruit: push_mat(out.materials, white, 0.5, 0.0, 0, 0),
    };
    let table = eo_props::palm_kinds::table();
    let mut meshes = Vec::with_capacity(table.models() as usize);
    for (k, kind) in table.kinds.iter().enumerate() {
        for v in 0..kind.heights_m.len() {
            let ids = [0u32, 1, 2].map(|lod| {
                grow(&mut out.b, pb, m, kind, v, lod, seed_of(k, v));
                out.finish()
            });
            meshes.push(ids);
        }
    }
    out.sources.push(format!("grown palms (--grown-palms): {} kinds, {} variants (eo-props data/sf-palm-kinds-v1.json; props_lib2/vegetation_models/grown_palm.rs)", table.kinds.len(), meshes.len()));
    meshes
}

/// Variant `v` of kind `k`'s seed.
pub(crate) fn seed_of(k: usize, v: usize) -> u32 {
    9_000 + 131 * k as u32 + 17 * v as u32
}

/// Variant `variant` of `kind` at level `lod`: the trunk (or stems) from the ground at the
/// origin, the crown's top at about `kind.heights_m[variant]`.
pub(crate) fn grow(b: &mut Builder, pb: &ParkBotanicalMats, m: PalmMats, kind: &Kind, variant: usize, lod: u32, seed: u32) -> Grown {
    let height = kind.heights_m[variant];
    let mut c = Ctx { b, k: kind, m, lod, seed };
    let mut grown = Grown { fronds: Vec::new(), stems: Vec::new() };
    let female = (variant as f32 + 1.0) * kind.female_share;
    let fruiting = female.floor() > (female - kind.female_share).floor();
    for s in 0..kind.stems {
        let sseed = seed.wrapping_add(s * 7919);
        c.seed = sseed;
        let r = 0.5 * kind.trunk_d_m * (0.9 + 0.2 * c.draw(s, 50));
        let boss_r = boss_radius(kind, r, -0.3 * kind.boss_h_m);
        let plans = crown(kind, sseed, r);
        // the hub as high as puts the highest stem (and a leaflet or blade over it) at the height
        let rise = plans.iter().filter(|p| !p.dead).map(|p| {
            let path = p.path.iter().map(|q| q[1]).fold(f32::MIN, f32::max);
            let (end, tan) = at(&p.path, 1.0);
            match kind.form {
                Form::Pinnate => path + 0.4 * kind.leaflet_m,
                Form::Fan => path.max(end[1] + 0.9 * kind.leaflet_m * (tan[1] - 0.2).max(0.0)),
            }
        }).fold(0.0f32, f32::max);
        let share = [1.0f32, 0.82, 0.68, 0.58][s.min(3) as usize];
        let hub_y = (height * share - rise).max(0.8);
        let bend_a = c.draw(s, 51) * std::f32::consts::TAU;
        // a few degrees off true; the lower stems of a clump lean away from the tallest
        let bend = hub_y * if s == 0 { 0.05 * c.draw(s, 52) } else { 0.3 };
        let base = if s == 0 { [0.0; 3] } else { [bend_a.cos() * r * 1.6, 0.0, bend_a.sin() * r * 1.6] };
        let hub = [base[0] + bend_a.cos() * bend, hub_y, base[2] + bend_a.sin() * bend];
        let sway_top = (hub_y / 26.0).clamp(0.10, 0.44);
        grown.stems.push(trunk(&mut c, pb, base, hub, r, sway_top));
        let fronds = plans.iter().filter(|p| !p.skirt).count() as u32;
        let lv = level(kind, fronds + if kind.skirt_m > 0.0 { plans.len() as u32 - fronds } else { 0 }, lod);
        // the fronds drawn carry the leaf area of all of them, live and dead each their own
        let unit = frond_area(kind);
        let drawn = |p: &Plan, i: usize| i % lv.step as usize == 0 || p.index == 0;
        let widen = |dead: bool| {
            let all: f32 = plans.iter().filter(|p| p.dead == dead).map(|p| p.size).sum();
            let some: f32 = plans.iter().enumerate().filter(|(i, p)| p.dead == dead && drawn(p, *i)).map(|(_, p)| p.size).sum();
            if some > 0.0 { all / some } else { 1.0 }
        };
        let gain = [widen(false), widen(true)];
        for (i, p) in plans.iter().enumerate() {
            if !drawn(p, i) {
                continue;
            }
            // about the trunk's axis at the frond's own height, in as many pieces as this level draws
            let stem = grown.stems.last().expect("the stem");
            let lean = sub(stem.axis(hub_y + p.path[0][1]), [hub[0], hub_y + p.path[0][1], hub[2]]);
            let path: Vec<V3> = (0..=lv.stem_segs).map(|i| add(add(at(&p.path, i as f32 / lv.stem_segs as f32).0, hub), lean)).collect();
            let q = Plan { path, ..*p };
            frond_stem(&mut c, &q, &lv, sway_top);
            let area = unit * gain[p.dead as usize];
            let leaflets = match kind.form {
                Form::Pinnate => pinnate(&mut c, &q, &lv, area, sway_top),
                Form::Fan => fan(&mut c, &q, &lv, sway_top),
            };
            grown.fronds.push(Frond { path: q.path, dead: q.dead, leaflets, stem: s as usize });
        }
        if fruiting && kind.fruit_stalks > 0 {
            let first = c.b.v.len();
            fruit(&mut c, boss_r, sway_top);
            for v in &mut c.b.v[first..] {
                v.pos = add(v.pos, hub);
            }
        }
        // the dead leaves must hang clear of the ground on a short palm
        for v in &mut c.b.v {
            v.pos[1] = v.pos[1].max(-0.4);
        }
    }
    grown
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATS: PalmMats = PalmMats { leaf: 1, dead: 2, stem: 3, boot: 4, fruit: 5 };

    fn bark() -> ParkBotanicalMats {
        ParkBotanicalMats { fan_live: 10, fan_dry: 11, date_frond: 12, eucalypt_curtain: 13, shrub_flower: 14, blossom_flax: 15, bark_fan: 16, bark_date: 17, bark_wood: 18 }
    }

    fn build(k: usize, v: usize, lod: u32) -> (Builder, Grown) {
        let mut b = Builder::default();
        let g = grow(&mut b, &bark(), MATS, &eo_props::palm_kinds::table().kinds[k], v, lod, seed_of(k, v));
        (b, g)
    }

    /// The area of the triangles of material `m`.
    fn area(b: &Builder, m: u32) -> f32 {
        b.opaque.chunks_exact(3).filter(|t| b.v[t[0] as usize].material == m).map(|t| {
            let [a, x, y] = [t[0], t[1], t[2]].map(|i| b.v[i as usize].pos);
            0.5 * len(cross3(sub(x, a), sub(y, a)))
        }).sum()
    }

    fn off_path(path: &[V3], p: V3) -> f32 {
        path.windows(2).map(|w| {
            let d = sub(w[1], w[0]);
            let t = (dot(sub(p, w[0]), d) / dot(d, d).max(1e-9)).clamp(0.0, 1.0);
            len(sub(p, add(w[0], mul(d, t))))
        }).fold(f32::MAX, f32::min)
    }

    fn every(f: impl Fn(&Kind, usize, usize, u32)) {
        for (k, kind) in eo_props::palm_kinds::table().kinds.iter().enumerate() {
            for v in 0..kind.heights_m.len() {
                for lod in 0..3 {
                    f(kind, k, v, lod);
                }
            }
        }
    }

    #[test]
    fn every_leaflet_stands_on_its_fronds_stem_and_every_frond_starts_in_the_trunk() {
        every(|kind, k, v, lod| {
            let (b, g) = build(k, v, lod);
            assert!(!g.fronds.is_empty());
            for f in &g.fronds {
                let stem = &g.stems[f.stem];
                let base = f.path[0];
                let y = base[1];
                // the trunk's radius there: the boss's profile, under it the shaft
                let r = stem.profile.windows(2).find(|w| y >= w[0].0 && y <= w[1].0).map_or(0.5 * kind.trunk_d_m * 0.9, |w| lerp(w[0].1, w[1].1, (y - w[0].0) / (w[1].0 - w[0].0).max(1e-6)));
                let axis = stem.axis(y);
                let out = (base[0] - axis[0]).hypot(base[2] - axis[2]);
                assert!(out <= r + 0.02, "{} variant {v} level {lod}: a frond starts {out:.2} m out of a trunk {r:.2} m round at {y:.1} m (dead {})", kind.id, f.dead);
                assert!(!f.leaflets.is_empty());
                for (root, verts) in &f.leaflets {
                    if root[1] > -0.35 {
                        assert!(off_path(&f.path, *root) < 2e-3, "{} level {lod}: a leaflet's root off its stem", kind.id);
                        let p: Vec<V3> = b.v[verts.start as usize..verts.end as usize].iter().map(|x| x.pos).collect();
                        if p.iter().any(|q| q[1] <= -0.4) {
                            continue; // (a corner of its base held at the ground's limit too)
                        }
                        let at_root = len(sub(p[0], *root)) < 2e-3 || len(sub(mul(add(p[0], p[1]), 0.5), *root)) < 2e-3;
                        assert!(at_root, "{} level {lod}: a leaflet drawn away from its root", kind.id);
                    }
                }
            }
        });
    }

    /// The leaf of material `m` a crown shows: a leaflet folded in a V counts for what is
    /// [`seen`] of it, a fan's pleated segment for the flat one between its edges.
    fn shown(kind: &Kind, b: &Builder, g: &Grown, m: u32, folded: bool) -> f32 {
        match kind.form {
            _ if !folded => area(b, m),
            Form::Pinnate => area(b, m) * seen(kind.fold_deg),
            Form::Fan => g.fronds.iter().flat_map(|f| &f.leaflets).filter(|(_, r)| b.v[r.start as usize].material == m).map(|(_, r)| {
                assert_eq!(r.len(), 12, "a pleated segment is four triangles");
                let p = |i: u32| b.v[(r.start + i) as usize].pos;
                let of = |a: V3, x: V3, y: V3| 0.5 * len(cross3(sub(x, a), sub(y, a)));
                let (hub, e0, e1, tip) = (p(0), p(1), p(5), p(7));
                of(hub, e0, e1) + of(tip, e0, e1)
            }).sum(),
        }
    }

    /// Every level shows the same leaf: the near one's V-folded blades as seen, the flat ones
    /// farther off in full.
    #[test]
    fn the_levels_carry_the_same_leaf_as_seen_within_their_triangle_budgets() {
        let mut lines = Vec::new();
        for (k, kind) in eo_props::palm_kinds::table().kinds.iter().enumerate() {
            for v in 0..kind.heights_m.len() {
                let fronds = build(k, v, 0).1.fronds.len() as u32;
                let folded = level(kind, fronds, 0).folded;
                let grown = [0, 1, 2].map(|lod| build(k, v, lod));
                let built = grown.each_ref().map(|g| &g.0);
                let tris = built.each_ref().map(|b| b.opaque.len() / 3);
                assert!(built.iter().all(|b| b.cut.is_empty()), "opaque blades only");
                for m in [MATS.leaf, MATS.dead] {
                    let a = [0, 1, 2].map(|i| shown(kind, &grown[i].0, &grown[i].1, m, folded && i == 0));
                    for lod in 1..3 {
                        assert!((a[lod] - a[0]).abs() <= 0.05 * a[0], "{} variant {v}: material {m} level {lod} {:.1} m2, near {:.1} m2", kind.id, a[lod], a[0]);
                    }
                }
                assert!(tris[0] <= 26_000 && tris[1] <= 5_200 && tris[2] <= 1_500, "{} variant {v}: {tris:?}", kind.id);
                if v == 1 {
                    lines.push(format!("{}: triangles {tris:?}, live leaf {:.0} m2", kind.id, area(&built[0], MATS.leaf)));
                }
            }
        }
        eprintln!("{}", lines.join("\n"));
    }

    /// Off (the default): no model of the library is a grown palm, none casts or pages as one,
    /// and nothing is appended.
    #[test]
    fn without_the_switch_no_model_is_a_grown_palm() {
        use crate::props_lib2::{SURVEY_BASE, grown_palm_at, plant_cast_flags};
        assert!(!eo_props::palm_kinds::enabled());
        for id in [SURVEY_BASE, SURVEY_BASE + eo_props::palm_kinds::table().models() - 1] {
            assert_eq!(grown_palm_at(id), None);
        }
        assert_eq!(plant_cast_flags(SURVEY_BASE), 0);
    }

    /// The share of `cell` x `cell` squares of a side view that a mesh covers, in m2: each
    /// triangle sampled at the squares' centres.
    fn covered(b: &Builder, azimuth: f32, cell: f32) -> f32 {
        let (s, c) = azimuth.sin_cos();
        let pts: Vec<[f32; 2]> = b.v.iter().map(|v| [(v.pos[0] * c + v.pos[2] * s) / cell, v.pos[1] / cell]).collect();
        let lo = [0, 1].map(|k| pts.iter().map(|p| p[k]).fold(f32::MAX, f32::min).floor());
        let size = [0, 1].map(|k| (pts.iter().map(|p| p[k]).fold(f32::MIN, f32::max).ceil() - lo[k]) as usize + 1);
        let mut hit = vec![false; size[0] * size[1]];
        for t in b.opaque.chunks_exact(3) {
            let p = [t[0], t[1], t[2]].map(|i| [pts[i as usize][0] - lo[0], pts[i as usize][1] - lo[1]]);
            let edge = |a: [f32; 2], b: [f32; 2], x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
            let turn = edge(p[0], p[1], p[2][0], p[2][1]);
            if turn.abs() < 1e-9 {
                continue;
            }
            let from = [0, 1].map(|k| p.iter().map(|q| q[k]).fold(f32::MAX, f32::min).floor().max(0.0) as usize);
            let to = [0, 1].map(|k| (p.iter().map(|q| q[k]).fold(f32::MIN, f32::max).ceil() as usize).min(size[k] - 1));
            for j in from[1]..=to[1] {
                for i in from[0]..=to[0] {
                    let (x, y) = (i as f32 + 0.5, j as f32 + 0.5);
                    if (0..3).all(|k| edge(p[k], p[(k + 1) % 3], x, y) * turn >= 0.0) {
                        hit[j * size[0] + i] = true;
                    }
                }
            }
        }
        hit.iter().filter(|&&h| h).count() as f32 * cell * cell
    }

    /// The middle and far levels cover what the near one covers, seen from the side at three
    /// azimuths: equal leaf area alone does not give that (leaflets hide one another).
    #[test]
    fn the_levels_cover_about_the_same_of_the_view() {
        let (mut worst, mut lines) = ([(1.0f32, String::new()), (1.0, String::new())], Vec::new());
        for (k, kind) in eo_props::palm_kinds::table().kinds.iter().enumerate() {
            for v in 0..kind.heights_m.len() {
                let built = [0, 1, 2].map(|lod| build(k, v, lod).0);
                let seen = built.each_ref().map(|b| [0.0f32, 1.0, 2.1].map(|a| covered(b, a, 0.015)).iter().sum::<f32>());
                for lod in 1..3 {
                    let r = seen[lod] / seen[0];
                    if (r - 1.0).abs() > (worst[lod - 1].0 - 1.0).abs() {
                        worst[lod - 1] = (r, format!("{} variant {v}", kind.id));
                    }
                }
                if v == 1 {
                    lines.push(format!("{}: covered share of near, middle {:.2}, far {:.2}", kind.id, seen[1] / seen[0], seen[2] / seen[0]));
                }
            }
        }
        eprintln!("{}\nworst: middle {:?}, far {:?}", lines.join("\n"), worst[0], worst[1]);
        assert!(worst.iter().all(|w| (w.0 - 1.0).abs() <= 0.10), "middle {:?}, far {:?}", worst[0], worst[1]);
    }

    /// A living leaflet's root is held where its stem is: only its free end flutters.
    #[test]
    fn a_leaflets_root_does_not_flutter_off_its_stem() {
        every(|kind, k, v, lod| {
            let (b, g) = build(k, v, lod);
            let free = |i: u32| {
                let y = f32::from(b.v[i as usize].uv[1]) / f32::from(u16::MAX);
                (1.0 - 2.0 * (4.0 * y).fract()).max(0.0)
            };
            for f in g.fronds.iter().filter(|f| !f.dead) {
                for (root, verts) in &f.leaflets {
                    assert!(verts.clone().all(|i| f32::from_bits(b.v[i as usize].pad) <= -1.0), "{} level {lod}: a living leaf vertex without the flutter's coding", kind.id);
                    // the corner at (or the base about) the root is held
                    assert!(free(verts.start) < 1e-3, "{} level {lod}: a root flutters", kind.id);
                    assert!(verts.clone().any(|i| free(i) > 0.99), "{} level {lod}: nothing flutters", kind.id);
                    let _ = root;
                }
            }
        });
    }

    #[test]
    fn a_variant_stands_as_tall_as_its_record() {
        every(|kind, k, v, lod| {
            let b = build(k, v, lod).0;
            let top = b.v.iter().map(|x| x.pos[1]).fold(f32::MIN, f32::max);
            let want = kind.heights_m[v];
            assert!((top - want).abs() < 0.1 * want, "{} variant {v} level {lod}: {top:.1} m, the record {want} m", kind.id);
            assert!(b.v.iter().all(|x| x.pos.iter().all(|c| c.is_finite()) && x.pos[1] >= -0.41));
        });
    }
}
