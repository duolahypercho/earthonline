//! (`--arbor3`, stage 1: the generator) A pollarded London plane grown down to every leaf, the
//! port of the offline hero prototype (tree-look-1201 `hero/hero_plane.py`, round 11, matched to
//! openly licensed May photographs of pollarded planes). Every part is attached by construction:
//!
//!   * the old wood is a framework of limbs cut back to knuckles for years: each limb forks with
//!     an elbow where a knuckle's shoots were kept to grow on, in orders of shorter, thinner limbs
//!     (`SEG_M`, `SPLIT_P`), each child starting on its parent's axis, inside it, at the parent's
//!     girth, and every limb ends in a knuckle: a club wider than the limb, knobbed with the
//!     stubs of old cuts (`Knuckle`, `Stub`);
//!   * this year's shoots start inside a knuckle and leave through its surface, arching out under
//!     their leaves and swaying with their flushes;
//!   * every leaf grows from a bud on a shoot: its stalk's foot on the shoot's bark at a node, the
//!     nodes a plane's internode apart, the buds turning by the plane's 2/5 phyllotaxis, and at
//!     each shoot's tip its last leaves still unfolding round the growing point.
//!
//! The parts are data, in the game's frame (y up, metres, the trunk's foot at the origin): the
//! welded wood, the leaf instances and the cards of the later stages are all cut or baked from one
//! `Hero`, never placed near it.

use super::grow2::{growth, plan};
use super::hero3::leaf_maps;
use super::skeleton::{Rng, UP, V3, add, cross, dot, hash, len, mul, norm, perpendicular, rotate, sub};
use super::Taxon;

/// The season a tree is grown for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Season {
    /// Late May (the game's captures, day 150): this spring's shoots 0.3-1.1 m, the leaves fresh,
    /// those toward the tips still opening.
    May,
    /// August: the summer's wands 1.2-2.8 m, some with side shoots.
    Aug,
}

/// (`--plane-look`) The plane's look options. Off (the default): the tree `grow_pollard` grows.
/// On: the same skeleton and leaf count, with leaves sized by their cited length, more folded and
/// drooping, each shoot and leaf its own hue, shoots turning up to the light, knuckles grown into
/// burls and old cuts along the limbs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaneLook {
    pub on: bool,
}

/// A full-grown blade's length, base to tip (m): Platanus x hispanica in sf-tree-species-v1.json.
pub const LEAF_LEN_M: (f64, f64) = (0.15, 0.18);
/// The spread of leaf hue (radians of Oklab hue, one deviation): half the 16th-84th percentile of
/// the green pixels' hue in hero/refs D-poertschach (116-131 degrees) and B-aix (120-136), 7.7
/// degrees, split equally between the shoot and the leaf (the split is a choice, not measured).
pub const LEAF_HUE_SD: f64 = 5.4 * std::f64::consts::PI / 180.0;
/// A burl's knob radius over its limb's: the knobs of the knuckle heads in the photo
/// 38662382-61480260 (knobs about 40-90 px across on a limb about 110 px).
const BURL_R: (f64, f64) = (0.35, 0.8);

/// What `PlaneLook` adds to a growing tree: its own random stream (the skeleton's is left as it
/// is) and each leaf map's blade width over its length.
struct Look {
    rng: Rng,
    aspect: [f64; 4],
}

/// A limb of the old wood: its axis and its radius along it (m).
#[derive(Clone, Debug)]
pub struct Limb {
    pub pts: Vec<V3>,
    pub radii: Vec<f64>,
}

/// A knuckle: an ellipsoid about `c`, `rx` across and `rz` along its axis `ax` (m), at the end of
/// a limb `r` thick.
#[derive(Clone, Copy, Debug)]
pub struct Knuckle {
    pub c: V3,
    pub ax: V3,
    pub rx: f64,
    pub rz: f64,
    pub r: f64,
}

/// The stub of an old cut on a knuckle: a knob of radius `r` about `c`.
#[derive(Clone, Copy, Debug)]
pub struct Stub {
    pub c: V3,
    pub r: f64,
}

/// A shoot: its axis, its radius and its length from its foot along it (m), the knuckle it
/// grows from and, for a side shoot, the shoot it leaves.
#[derive(Clone, Debug)]
pub struct Shoot {
    pub pts: Vec<V3>,
    pub radii: Vec<f64>,
    pub arc: Vec<f64>,
    pub knuckle: usize,
    pub parent: Option<usize>,
}

/// A leaf: its stalk's foot on its shoot's bark at node `node`, the stalk's direction from there,
/// the blade's axis (stalk to tip) and face (its upper side), its blade's width (m), the leaf map
/// it takes (0 old, 1 sun, 2 shade, 3 young), its fold along the midrib, its curl at the tip and
/// its twist (shares of its size; radians), and its own colour jitter (hue, saturation, value).
#[derive(Clone, Copy, Debug)]
pub struct Leaf {
    pub foot: V3,
    pub stalk: V3,
    pub axis: V3,
    pub face: V3,
    pub width: f64,
    pub map: u8,
    pub fold: f64,
    pub curl: f64,
    pub twist: f64,
    pub tint: [f64; 3],
    pub shoot: usize,
    pub node: usize,
}

/// A tree grown to the leaf.
#[derive(Clone, Debug)]
pub struct Hero {
    pub wood: Vec<Limb>,
    pub knuckles: Vec<Knuckle>,
    pub stubs: Vec<Stub>,
    pub shoots: Vec<Shoot>,
    pub leaves: Vec<Leaf>,
    /// The trunk's top (where the scaffolds leave it).
    pub fork: V3,
    /// Grown with `PlaneLook` on.
    pub look: bool,
}

/// The plane's 2/5 phyllotaxis: each bud turned 144 degrees from the last.
const DIVERGENCE: f64 = 144.0 * std::f64::consts::PI / 180.0;
/// A framework limb's length by its order (m, range).
const SEG_M: [(f64, f64); 5] = [(1.1, 1.6), (0.65, 1.05), (0.45, 0.8), (0.35, 0.6), (0.25, 0.45)];
/// The chance a framework limb forks on, by its order (the last ends in a knuckle).
const SPLIT_P: [f64; 5] = [1.0, 0.9, 0.7, 0.3, 0.0];
/// The framework's orders by the tree's size class (small, medium, large): years of pollarding
/// build the frame out an order at a time.
const ORDERS: [usize; 3] = [2, 3, 5];
/// The thinnest framework limb (m of radius at its foot; the photographs' thinnest are 3-5 cm).
const LIMB_MIN_R: f64 = 0.03;
/// How far a limb waves between its knuckles (radians over its length, sideways and up).
const WAVE: f64 = 1.4;
/// A shoot's radius at its tip (m).
const TIP_R: f64 = 0.0026;
/// The step along a shoot (m).
const SHOOT_STEP: f64 = 0.03;

fn gauss(rng: &mut Rng) -> f64 {
    let u = rng.f().max(1e-12);
    let v = rng.f();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn jitter(rng: &mut Rng, s: f64) -> V3 {
    [gauss(rng) * s, gauss(rng) * s, gauss(rng) * s]
}

fn level(v: V3) -> V3 {
    [v[0], 0.0, v[2]]
}

fn pick<T: Copy>(rng: &mut Rng, xs: &[T]) -> T {
    xs[rng.int(0, xs.len() as u32 - 1) as usize]
}

/// A point on a knuckle's ellipsoid in the unit direction `w` (of its own frame's sphere).
fn on_knuckle(k: &Knuckle, w: V3) -> V3 {
    let e1 = perpendicular(k.ax);
    let e2 = cross(k.ax, e1);
    add(k.c, add(add(mul(e1, dot(w, e1) * k.rx), mul(e2, dot(w, e2) * k.rx)), mul(k.ax, dot(w, k.ax) * k.rz)))
}

/// How deep `p` is in a knuckle (1 on its surface).
pub fn knuckle_depth(k: &Knuckle, p: V3) -> f64 {
    let e1 = perpendicular(k.ax);
    let e2 = cross(k.ax, e1);
    let w = sub(p, k.c);
    ((dot(w, e1) / k.rx).powi(2) + (dot(w, e2) / k.rx).powi(2) + (dot(w, k.ax) / k.rz).powi(2)).sqrt()
}

/// A unit direction in the cap within `max_deg` of `ax`, area-uniform.
fn in_cap(rng: &mut Rng, ax: V3, max_deg: f64) -> (V3, f64) {
    let a = rng.range(max_deg.to_radians().cos(), 1.0).acos();
    let b = rng.range(0.0, std::f64::consts::TAU);
    let e1 = perpendicular(ax);
    let e2 = cross(ax, e1);
    (add(add(mul(e1, a.sin() * b.cos()), mul(e2, a.sin() * b.sin())), mul(ax, a.cos())), a)
}

struct Grower {
    rng: Rng,
    season: Season,
    wood: Vec<Limb>,
    knuckles: Vec<Knuckle>,
    stubs: Vec<Stub>,
    shoots: Vec<Shoot>,
    leaves: Vec<Leaf>,
    fork: V3,
    scale: f64,
    /// The framework's last order: a young pollard has had fewer years of cuts to fork at
    /// (`ORDERS`).
    orders: usize,
    /// (`--plane-look`) None: today's tree.
    look: Option<Look>,
}

impl Grower {
    /// A limb's course from `p0` along `d0`, `length` long, turning up as it goes (most of it
    /// early) and waving a little either way between its ends.
    fn limb(&mut self, p0: V3, d0: V3, length: f64, r0: f64, r1: f64, lift_deg: f64) -> (Vec<V3>, Vec<f64>, V3) {
        let step = 0.04;
        let n = ((length / step) as usize).max(2);
        let mut d = norm(d0);
        let side = perpendicular(d);
        let total = lift_deg.to_radians();
        let (ph, ph2) = (self.rng.range(0.0, std::f64::consts::TAU), self.rng.range(0.0, std::f64::consts::TAU));
        let waves = (length / self.rng.range(0.5, 0.8)).max(1.0);
        let mut pts = vec![p0];
        for i in 0..n {
            let f = i as f64 / n as f64;
            let c = cross(d, UP);
            let axis = if len(c) > 1e-6 { norm(c) } else { side };
            let wave = (f * waves * std::f64::consts::TAU + ph2).sin();
            d = rotate(d, axis, total * 2.0 * (1.0 - f) / n as f64 + WAVE * 0.6 * wave / n as f64);
            d = rotate(d, UP, (0.25 + WAVE) * (f * waves * std::f64::consts::TAU + ph).sin() / n as f64);
            let last = *pts.last().unwrap();
            pts.push(add(last, mul(d, step)));
        }
        let m = pts.len();
        let radii = (0..m).map(|i| r0 + (r1 - r0) * i as f64 / (m - 1) as f64).collect();
        (pts, radii, d)
    }

    /// A knuckle at a limb's end `end`, the limb along `d` and `re` thick there.
    fn knuckle_at(&mut self, end: V3, d: V3, re: f64) {
        let (rx, rz) = (re * self.rng.range(1.9, 2.5), re * self.rng.range(1.5, 2.0));
        let k = Knuckle { c: add(end, mul(d, rz * 0.45)), ax: d, rx, rz, r: re };
        for _ in 0..self.rng.int(6, 11) {
            let (w, _) = in_cap(&mut self.rng, d, 70.0);
            let p = on_knuckle(&k, w);
            self.stubs.push(Stub { c: add(k.c, mul(sub(p, k.c), 0.9)), r: re * self.rng.range(0.25, 0.5) });
        }
        self.knuckles.push(k);
        // (`--plane-look`) years of callus: knobs of several sizes fused over the head, round its
        // sides too (the weld blends them)
        if let Some(l) = &mut self.look {
            for _ in 0..l.rng.int(8, 14) {
                let (w, _) = in_cap(&mut l.rng, d, 130.0);
                let p = on_knuckle(&k, w);
                self.stubs.push(Stub { c: add(k.c, mul(sub(p, k.c), 0.9)), r: re * l.rng.range(BURL_R.0, BURL_R.1) });
            }
        }
    }

    /// A framework limb of order `order` (1 a scaffold) from `p0` along `d0`, leaving a parent
    /// `r_from` thick at its own `r0`, and what grew from its end.
    fn frame(&mut self, p0: V3, d0: V3, r_from: f64, r0: f64, order: usize) {
        let (lo, hi) = SEG_M[order - 1];
        let length = self.rng.range(lo, hi) * self.scale.sqrt().clamp(0.75, 1.2);
        let r0 = r0.max(LIMB_MIN_R);
        let r1 = (r0 * self.rng.range(0.82, 0.9)).max(LIMB_MIN_R * 0.93);
        let lift = self.rng.range(4.0, 14.0);
        let (pts, mut radii, d) = self.limb(p0, d0, length, r0, r1, lift);
        // it leaves its parent at the parent's girth, narrowing over its first 0.25 m (no shoulder
        // where the parent's end would stand out of it)
        let mut s = 0.0;
        for i in 0..pts.len() {
            if i > 0 {
                s += len(sub(pts[i], pts[i - 1]));
            }
            radii[i] += (r_from - r0).max(0.0) * (1.0 - s / 0.25).clamp(0.0, 1.0).powf(1.5);
        }
        let end = *pts.last().unwrap();
        let r_end = *radii.last().unwrap();
        // (`--plane-look`) the scars of old cuts along the limb, the knuckle stubs' sizes (two to
        // four a limb: a choice)
        if let Some(l) = &mut self.look {
            for _ in 0..l.rng.int(2, 4) {
                let i = l.rng.int(1, pts.len() as u32 - 1) as usize;
                let t = norm(sub(pts[i], pts[i - 1]));
                let out = rotate(perpendicular(t), t, l.rng.range(0.0, std::f64::consts::TAU));
                self.stubs.push(Stub { c: add(pts[i], mul(out, radii[i] * 0.9)), r: radii[i] * l.rng.range(0.25, 0.5) });
            }
        }
        self.wood.push(Limb { pts, radii });
        if order < self.orders && self.rng.f() < SPLIT_P[order - 1] {
            let m = if order == 1 { pick(&mut self.rng, &[2, 2, 3]) } else { pick(&mut self.rng, &[1, 2, 2, 2, 3]) };
            let h = level(sub(end, self.fork));
            let out = if len(h) > 1e-3 { norm(h) } else { perpendicular(d) };
            let ph = self.rng.range(0.0, std::f64::consts::TAU);
            for j in 0..m {
                // each child turns off its parent's line by an elbow, fanned round it, out and up
                let ang = if m > 1 { self.rng.range(25.0, 45.0) } else { self.rng.range(12.0, 25.0) }.to_radians();
                let around = rotate(perpendicular(d), d, ph + std::f64::consts::TAU * j as f64 / m as f64 + self.rng.range(-0.4, 0.4));
                let dc = norm(add(add(add(mul(d, ang.cos()), mul(around, ang.sin())), mul(out, 0.45)), mul(UP, 0.1)));
                let rc = r1 * (1.0 / m as f64).powf(0.45);
                self.frame(sub(end, mul(d, 0.04)), dc, r1, rc, order + 1);
            }
            // an old knuckle at the fork, its shoots still let grow from it
            if self.rng.f() < 0.3 {
                self.knuckle_at(sub(end, mul(d, 0.02)), norm(add(d, mul(UP, 0.3))), r1 * 0.8);
            }
        } else {
            self.knuckle_at(end, d, r_end);
        }
    }

    /// A shoot from `p0` along `d0`, `length` long and `rb` thick at its foot, arching out by
    /// `arch` (radians a metre) and swaying by `sway` (amplitude, wave number, phase).
    fn shoot(&mut self, p0: V3, d0: V3, length: f64, rb: f64, wand: bool, arch: f64, sway: (f64, f64, f64)) -> (Vec<V3>, Vec<f64>, Vec<f64>, Vec<V3>) {
        let n = ((length / SHOOT_STEP) as usize).max(3);
        let mut d = norm(d0);
        let h = level(d);
        let lean = if len(h) > 1e-3 { norm(h) } else { perpendicular(d) };
        let side = norm(cross(UP, lean));
        let (amp, wave, ph) = sway;
        let mut pts = vec![p0];
        let mut dirs = vec![d];
        for i in 0..n {
            let s = i as f64 * SHOOT_STEP;
            let f = s / length;
            // arch out and droop under its leaves, more toward the tip; sway with its flushes
            let bend = add(add(mul(lean, arch * SHOOT_STEP), mul(UP, -arch * 0.35 * f * SHOOT_STEP)), mul(side, amp * SHOOT_STEP * (wave * s + ph).sin()));
            // (`--plane-look`) the growing tip turns up to the light: the plane's up-turn a step of
            // its grown crown (`grow2::growth`), more toward the tip
            let bend = if self.look.is_some() {
                let g = growth(Taxon::LondonPlane);
                add(bend, mul(UP, g.up / g.step * f * SHOOT_STEP))
            } else {
                bend
            };
            d = norm(add(add(d, bend), jitter(&mut self.rng, 0.012)));
            let last = *pts.last().unwrap();
            pts.push(add(last, mul(d, SHOOT_STEP)));
            dirs.push(d);
        }
        let mut arc = vec![0.0];
        for w in pts.windows(2) {
            arc.push(arc.last().unwrap() + len(sub(w[1], w[0])));
        }
        let total = *arc.last().unwrap();
        let radii = arc
            .iter()
            .map(|&s| {
                let r = TIP_R + (rb - TIP_R) * (1.0 - s / total).clamp(0.0, 1.0).powf(0.8);
                // a wand's foot flares where it leaves the knuckle
                if wand { r * (1.0 + 0.55 * (-s / 0.025).exp()) } else { r }
            })
            .collect();
        (pts, radii, arc, dirs)
    }

    /// The leaves on shoot `id`: one a node, the nodes a plane's internode apart (short at the
    /// foot and the tip), each leaf's stalk from a bud on the shoot's bark; at the tip, the last
    /// leaves still cupped round the growing point, so no shoot ends bare.
    fn buds(&mut self, id: usize, dirs: &[V3], side_shoot: bool) {
        let (pts, radii, arc) = {
            let s = &self.shoots[id];
            (s.pts.clone(), s.radii.clone(), s.arc.clone())
        };
        let total = *arc.last().unwrap();
        let mut reference = perpendicular(dirs[0]);
        let phi = self.rng.range(0.0, std::f64::consts::TAU);
        // (`--plane-look`) this shoot's own hue
        let shoot_hue = self.look.as_mut().map_or(0.0, |l| gauss(&mut l.rng) * LEAF_HUE_SD);
        let mut bud = |g: &mut Grower, pos: f64, k: usize, width: f64, map: u8, th: (f64, f64), shape: (f64, f64, f64)| {
            let i = arc.partition_point(|&a| a < pos).clamp(1, pts.len() - 1);
            let t = norm(sub(pts[i], pts[i - 1]));
            reference = norm(sub(reference, mul(t, dot(reference, t))));
            let b = rotate(reference, t, phi + k as f64 * DIVERGENCE);
            // the stalk leaves the bud off the shoot, the blade hangs out and down, its face
            // turned up and out to the light
            let th = g.rng.range(th.0, th.1).to_radians();
            let pdir = norm(add(mul(t, th.cos()), mul(b, th.sin())));
            let h = level(b);
            let outward = if len(h) > 1e-3 { norm(h) } else { b };
            // (`--plane-look`: hanging twice as far, by eye from the May photographs; not measured)
            let droop = g.rng.range(0.1, 0.35) * if g.look.is_some() { 2.0 } else { 1.0 };
            let axis = norm(add(add(add(mul(pdir, 0.7), mul(outward, 0.25)), mul(UP, -droop)), jitter(&mut g.rng, 0.1)));
            let n0 = norm(add(add(mul(UP, 0.85), mul(outward, 0.35)), jitter(&mut g.rng, 0.15)));
            let f0 = sub(n0, mul(axis, dot(n0, axis)));
            let face = if len(f0) > 1e-3 { norm(f0) } else { perpendicular(axis) };
            let face = rotate(face, axis, gauss(&mut g.rng) * 0.25);
            let mut tint = [gauss(&mut g.rng) * 0.018, gauss(&mut g.rng) * 0.09, gauss(&mut g.rng) * 0.12];
            // (`--plane-look`) the first is the leaf's hue turn (radians): its shoot's plus its own
            if let Some(l) = &mut g.look {
                tint[0] = shoot_hue + gauss(&mut l.rng) * LEAF_HUE_SD;
            }
            g.leaves.push(Leaf {
                foot: add(pts[i], mul(b, radii[i] * 0.9)),
                stalk: norm(add(mul(pdir, 0.6), mul(axis, 0.4))),
                axis,
                face,
                width,
                map,
                fold: shape.0,
                curl: shape.1,
                twist: shape.2,
                tint,
                shoot: id,
                node: i,
            });
        };
        let aug = self.season == Season::Aug;
        let mut pos = if side_shoot { 0.06 } else if aug { 0.10 } else { 0.035 };
        let mut k = 0;
        // (`--plane-look`) a draw of the width range `lo..hi` read as a blade length in
        // `LEAF_LEN_M` instead; the width then follows from the leaf map's shape
        let look = self.look.is_some();
        let full = |r: f64, lo: f64, hi: f64| if look { LEAF_LEN_M.0 + (LEAF_LEN_M.1 - LEAF_LEN_M.0) * (r - lo) / (hi - lo) } else { r };
        while pos < total - 0.035 {
            let f = pos / total;
            let (mut width, map) = if aug {
                let w = full(self.rng.range(0.17, 0.28), 0.17, 0.28) * (0.62 + 0.38 * (std::f64::consts::PI * f.min(1.0)).sin().powf(0.6));
                let m = if f > 0.85 {
                    3
                } else if f < 0.35 && !side_shoot {
                    2
                } else {
                    pick(&mut self.rng, &[0u8, 1, 1])
                };
                (w, m)
            } else {
                // the lower leaves full grown, those toward the tip still opening
                let w = full(self.rng.range(0.14, 0.25), 0.14, 0.25) * (1.0 - 0.6 * (f - 0.45).max(0.0) / 0.55);
                (w, if f > 0.5 { 3 } else { pick(&mut self.rng, &[1u8, 3, 3]) })
            };
            if side_shoot {
                width *= 0.8;
            }
            let mut shape = (self.rng.range(0.04, 0.16), self.rng.range(0.12, 0.4), gauss(&mut self.rng) * 0.22);
            if let Some(l) = &self.look {
                width *= l.aspect[map as usize];
                // folded and curled as far as the growing point's cupped leaves begin (below)
                shape.0 = 0.16 + (shape.0 - 0.04) / 0.12 * 0.09;
                shape.1 = 0.2 + (shape.1 - 0.12) / 0.28 * 0.25;
            }
            bud(self, pos, k, width, map, (48.0, 66.0), shape);
            let inode = if aug { 0.035 + 0.05 * (std::f64::consts::PI * f.min(1.0)).sin() } else { 0.03 + 0.03 * (std::f64::consts::PI * f.min(1.0)).sin() };
            pos += inode * self.rng.range(0.8, 1.2);
            k += 1;
        }
        // the growing point: two or three small leaves still cupped round it, close to the tip
        for j in 0..self.rng.int(2, 3) as usize {
            let at = total - 0.004 - j as f64 * self.rng.range(0.008, 0.014);
            let width = self.rng.range(0.035, 0.06) * (1.0 + 0.5 * j as f64);
            let shape = (self.rng.range(0.25, 0.42), self.rng.range(0.2, 0.45), gauss(&mut self.rng) * 0.3);
            bud(self, at.max(0.01), k, width, 3, (18.0, 38.0), shape);
            k += 1;
        }
    }

    /// Each knuckle's shoots: their feet inside it, leaving through its surface over its upper
    /// cap (within 80 degrees of its axis), their leaves from buds along them.
    fn knuckle_shoots(&mut self) {
        let aug = self.season == Season::Aug;
        for ki in 0..self.knuckles.len() {
            let kn = self.knuckles[ki];
            let n = if aug { self.rng.int(12, 22) as usize } else { ((self.rng.int(10, 20) as f64 * (kn.r / 0.05).min(1.4)) as usize).max(6) };
            for _ in 0..n {
                let (w, al) = in_cap(&mut self.rng, kn.ax, 80.0);
                let surf = on_knuckle(&kn, w);
                let d0 = norm(add(add(mul(w, 0.55), mul(UP, 0.6)), jitter(&mut self.rng, 0.1)));
                let length = if aug { self.rng.range(1.2, 2.8) * (0.75 + 0.25 * al.cos()) } else { self.rng.range(0.3, 1.1) * (0.7 + 0.3 * al.cos()) };
                let rb = 0.004 + 0.0045 * length;
                let tilt0 = dot(d0, UP).clamp(-1.0, 1.0).acos();
                let arch = self.rng.range(0.15, 0.38) * (0.35 + tilt0.sin()) * if aug { 1.0 } else { 0.6 };
                let sway = (self.rng.range(0.4, 0.9), std::f64::consts::TAU / self.rng.range(0.8, 1.6), self.rng.range(0.0, std::f64::consts::TAU));
                // it starts inside the knuckle, short of its centre, and leaves through its surface
                let p0 = sub(add(kn.c, mul(sub(surf, kn.c), 0.45)), mul(d0, 0.2 * kn.rx.min(kn.rz)));
                let (pts, radii, arc, dirs) = self.shoot(p0, d0, length, rb, true, arch, sway);
                let id = self.shoots.len();
                self.shoots.push(Shoot { pts, radii, arc, knuckle: ki, parent: None });
                self.buds(id, &dirs, false);
                // sylleptic side shoots on August's vigorous wands
                if aug && length > 1.3 {
                    for _ in 0..self.rng.int(0, 3) {
                        let (p, r, a, ds) = {
                            let s = &self.shoots[id];
                            (s.pts.clone(), s.radii.clone(), s.arc.clone(), dirs.clone())
                        };
                        let at = self.rng.range(0.35, 0.85) * a.last().unwrap();
                        let i = a.partition_point(|&x| x < at).min(p.len() - 1);
                        let t = ds[i.min(ds.len() - 1)];
                        let bdir = rotate(perpendicular(t), t, self.rng.range(0.0, std::f64::consts::TAU));
                        let ang = self.rng.range(35.0, 60.0f64).to_radians();
                        let sd = norm(add(mul(t, ang.cos()), mul(bdir, ang.sin())));
                        let ls = self.rng.range(0.15, 0.5);
                        let arch = self.rng.range(0.2, 0.5);
                        let ph = self.rng.range(0.0, 6.0);
                        let (qp, qr, qa, qd) = self.shoot(sub(p[i], mul(sd, r[i] * 0.5)), sd, ls, 0.0036, false, arch, (0.3, 6.0, ph));
                        let cid = self.shoots.len();
                        self.shoots.push(Shoot { pts: qp, radii: qr, arc: qa, knuckle: ki, parent: Some(id) });
                        self.buds(cid, &qd, true);
                    }
                }
            }
        }
    }
}

/// Grow a pollarded London plane for `variant` of the pool (its trunk from the variant's plan),
/// in `season`.
pub fn grow_pollard(variant: usize, season: Season) -> Hero {
    grow_pollard_with(variant, season, PlaneLook::default())
}

/// `grow_pollard` with the look options (`PlaneLook`).
pub fn grow_pollard_with(variant: usize, season: Season, look: PlaneLook) -> Hero {
    let look = look.on.then(|| Look { rng: Rng::new(hash(&format!("arbor3:plane-look:{variant}"))), aspect: leaf_aspect() });
    let pl = plan(Taxon::LondonPlane, variant);
    let mut rng = Rng::new(hash(&format!("arbor3:london-plane:{variant}")));
    // the trunk's girth from the plan (the prototype's 16.5 in at scale 1)
    let r_dbh = (pl.dbh_in * 0.0254 / 2.0).clamp(0.05, 0.3);
    let scale = r_dbh / 0.21;
    let fork_y = rng.range(2.5, 2.8);
    let orders = match pl.size {
        super::budget::SizeClass::Small => ORDERS[0],
        super::budget::SizeClass::Medium => ORDERS[1],
        super::budget::SizeClass::Large => ORDERS[2],
    };
    let mut g = Grower { rng, season, wood: vec![], knuckles: vec![], stubs: vec![], shoots: vec![], leaves: vec![], fork: [0.0; 3], scale, orders, look };
    // the trunk: a slight lean and sweep, from under the ground up to the fork
    let (lx, lz) = (g.rng.range(-0.05, 0.05), g.rng.range(-0.05, 0.05));
    let sweep = g.rng.range(0.0, std::f64::consts::TAU);
    let mut pts = vec![];
    let mut radii = vec![];
    let mut y = -0.4;
    while y <= fork_y + 1e-6 {
        pts.push([lx * y + 0.04 * (y * 0.9 + sweep).sin(), y, lz * y + 0.04 * (y * 0.7 + sweep).cos()]);
        radii.push(r_dbh * (1.0 - 0.07 * (y - 1.37) / 1.4));
        y += 0.05;
    }
    let top = *pts.last().unwrap();
    g.fork = top;
    g.wood.push(Limb { pts, radii });
    // the scaffolds from the fork, each starting on the trunk's axis, inside it
    // (a young tree on three scaffolds)
    let n_sc = if orders == ORDERS[0] { 3 } else { pick(&mut g.rng, &[4usize, 4, 5]) };
    let az0 = g.rng.range(0.0, std::f64::consts::TAU);
    for k in 0..n_sc {
        let az = az0 + std::f64::consts::TAU * (k as f64 + g.rng.range(-0.18, 0.18)) / n_sc as f64;
        let tilt = g.rng.range(38.0, 55.0f64).to_radians();
        let d0 = [az.cos() * tilt.sin(), tilt.cos(), az.sin() * tilt.sin()];
        let start = sub(top, mul(UP, g.rng.range(0.05, 0.3)));
        g.frame(start, d0, 0.12 * scale, 0.115 * scale, 1);
    }
    g.knuckle_shoots();
    let look = g.look.is_some();
    Hero { wood: g.wood, knuckles: g.knuckles, stubs: g.stubs, shoots: g.shoots, leaves: g.leaves, fork: top, look }
}

/// Each leaf map's blade width over its length (base to tip), from the maps' provenance.
pub fn leaf_aspect() -> [f64; 4] {
    let maps = leaf_maps([0.5; 4]).expect("the compiled-in leaf maps' provenance");
    std::array::from_fn(|k| maps[k].blade_w / maps[k].base[1])
}

/// The distance from `p` to a polyline's axis less its radius there (negative: inside its tube).
pub fn off_tube(pts: &[V3], radii: &[f64], p: V3) -> f64 {
    let mut best = f64::INFINITY;
    for i in 1..pts.len() {
        let (a, b) = (pts[i - 1], pts[i]);
        let ab = sub(b, a);
        let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
        let q = add(a, mul(ab, t));
        let r = radii[i - 1] + (radii[i] - radii[i - 1]) * t;
        best = best.min(len(sub(p, q)) - r);
    }
    best
}
