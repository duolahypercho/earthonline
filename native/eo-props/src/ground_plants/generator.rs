//! The ground plants' generator: one growth rule per form (`species::Form`),
//! every number drawn from the species' ranges by a seeded generator, so each
//! variant of the pool is its own plant (stem and leaf counts, branching,
//! lean, height, spread, leaf sizes and angles, flower counts and colour).
//! Geometry only, no textures: every leaf, petal and stem is its own small
//! mesh (opaque, vertex coloured), so nothing needs an alpha test and no
//! sprig card stands over a sphere.
//!
//! Units are metres, +Y up, the plant's foot at the origin. A vine's patch
//! lies on its wall: local X along the wall, Y up, +Z out of it.
//!
//! Levels: 0 the plant as grown; 1 its far form (the same plant from the same
//! draws, a third of its leaves and flowers kept, each grown to keep the
//! cover, fewer segments, no thin stems); 2 (vines only) a sheet over the
//! patch's outline in its leaves' colours (the wall's mask past the far form).
//!
//! The growth constants in this file (branch angles, curls, internode shares)
//! have no published counterpart: INFERRED, as the ez-tree presets' are,
//! from the approved reference photographs.

use super::rng::{Rng, hash_str};
use super::species::{BED_MULCH_SRGB, Form, Species, lin3};

pub type V = [f32; 3];

/// What a vertex is (the renderer gives each its material).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// A green leaf or blade (takes the instance's tint).
    Leaf,
    /// A succulent's fleshy leaf (tinted, thick).
    Succulent,
    /// A petal, floret or seed head (its own colour).
    Flower,
    /// A stem, petiole, scape or runner (its own colour).
    Stem,
    /// Dry matter: fallen leaves, old scapes, a bed's soil (its own colour).
    Dry,
}

#[derive(Clone, Copy, Debug)]
pub struct PlantVertex {
    pub pos: V,
    pub normal: V,
    /// u across a leaf (0 to 1, the midrib at 0.5), v along it (0 base, 1 tip).
    pub uv: [f32; 2],
    /// Linear RGB.
    pub colour: V,
    pub part: Part,
    /// The wind's weight (0 rooted, rising up the plant).
    pub sway: f32,
}

#[derive(Clone, Debug, Default)]
pub struct PlantMesh {
    pub v: Vec<PlantVertex>,
    pub i: Vec<u32>,
}

impl PlantMesh {
    pub fn triangles(&self) -> usize {
        self.i.len() / 3
    }

    /// (min, max) corners of the mesh.
    pub fn bounds(&self) -> (V, V) {
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        for v in &self.v {
            for k in 0..3 {
                mn[k] = mn[k].min(v.pos[k]);
                mx[k] = mx[k].max(v.pos[k]);
            }
        }
        (mn, mx)
    }
}

/// How many levels a form has (vines: their wall mask as a third).
pub fn levels(form: Form) -> u8 {
    match form {
        Form::Vine => 3,
        Form::Bed => 1,
        _ => 2,
    }
}

/// The seed of variant `variant` of a species (its id's hash; the same on every run).
pub fn variant_seed(sp: &Species, variant: u32) -> u64 {
    ((hash_str(&sp.id) as u64) << 32) ^ (variant as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x51ed_270b
}

/// Grow variant `variant` of `sp` at `level`. A flowering species' first
/// `bloom_pool()` variants are in flower, the rest in leaf only.
pub fn grow(sp: &Species, variant: u32, level: u8) -> PlantMesh {
    let bloom = variant < sp.bloom_pool();
    let mut r = Rng::new(variant_seed(sp, variant));
    let mut g = Gen { m: PlantMesh::default(), level, keep: [1.0, 0.33, 0.12][level.min(2) as usize], flex: 1.0, salt: 0, floor: !matches!(sp.form, Form::Vine | Form::Bed), wall: sp.form == Form::Vine };
    match sp.form {
        Form::Trifoliate => trifoliate(&mut g, sp, &mut r, bloom),
        Form::Rosette => rosette(&mut g, sp, &mut r, bloom, variant),
        Form::Tuft => tuft(&mut g, sp, &mut r, bloom),
        Form::Cushion => cushion(&mut g, sp, &mut r),
        Form::Litter => litter(&mut g, sp, &mut r),
        Form::Mat => mat(&mut g, sp, &mut r, bloom),
        Form::Upright => upright(&mut g, sp, &mut r, bloom),
        Form::Strap => strap(&mut g, sp, &mut r, bloom),
        Form::Spikes => spikes(&mut g, sp, &mut r, bloom, variant),
        Form::Mound => mound(&mut g, sp, &mut r, bloom),
        Form::Succulent => succulent(&mut g, sp, &mut r, variant),
        Form::Vine => vine(&mut g, sp, &mut r),
        Form::Bed => bed(&mut g, sp, &mut r),
    }
    // Give the placement pass a conservative crown radius at both levels.
    // Scale the whole tuft uniformly to preserve the normals and blade angles.
    if sp.native_grass() {
        let radius = g.m.v.iter().map(|v| v.pos[0].hypot(v.pos[2])).fold(0.0, f32::max);
        if radius > sp.spread_m[1] * 0.5 {
            let scale = sp.spread_m[1] * 0.5 / radius;
            for v in &mut g.m.v {
                v.pos = mul(v.pos, scale);
            }
        }
    }
    g.m
}

// ------------------------------------------------------------------ vectors

pub fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: V, s: f32) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn madd(a: V, b: V, s: f32) -> V {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}
pub fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: V) -> V {
    let l = dot(a, a).sqrt().max(1e-9);
    mul(a, 1.0 / l)
}
fn lerp(a: V, b: V, t: f32) -> V {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
/// `v` turned by `ang` about the unit axis `k` (Rodrigues).
fn rot(v: V, k: V, ang: f32) -> V {
    let (s, c) = ang.sin_cos();
    add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1.0 - c)))
}
/// A unit vector perpendicular to `n`.
fn ortho(n: V) -> V {
    let a = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    norm(cross(n, a))
}
/// The direction at azimuth `az` (from +X toward +Z) and elevation `el` (from the horizontal).
fn dir_ae(az: f32, el: f32) -> V {
    let (sa, ca) = az.sin_cos();
    let (se, ce) = el.sin_cos();
    [ca * ce, se, sa * ce]
}
/// The leaf face normal for a leaf along `d`: the up direction square to it (the
/// face looks up), or a sideways one for a leaf standing straight up.
fn face_up(d: V) -> V {
    let up = [0.0, 1.0, 0.0];
    let n = sub(up, mul(d, dot(up, d)));
    if dot(n, n) < 1e-6 { ortho(d) } else { norm(n) }
}
/// A colour's value and hue a little off (linear), by `v` (+-) and `h` (+- warm).
fn vary(c: V, r: &mut Rng, v: f32, h: f32) -> V {
    let k = 1.0 + r.sym(v);
    let w = r.sym(h);
    [c[0] * k * (1.0 + w), c[1] * k, c[2] * k * (1.0 - w)]
}

const GOLDEN: f32 = 2.399_963;
const UP: V = [0.0, 1.0, 0.0];

// ------------------------------------------------------------------ builder

struct Gen {
    m: PlantMesh,
    level: u8,
    /// The share of leaves and flowers kept at this level (1 near).
    keep: f32,
    /// The wind weight's scale (a vine on its wall barely moves).
    flex: f32,
    salt: u32,
    /// Whether nothing goes under the ground (every form but a vine's and a bed's).
    floor: bool,
    /// Whether nothing goes behind the wall (a vine).
    wall: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Linear,
    Strap,
    Lanceolate,
    Ovate,
    Elliptic,
    Spatulate,
    Runcinate,
    Obcordate,
    Obovate,
}

fn half_width(shape: Shape, t: f32) -> f32 {
    use std::f32::consts::PI;
    let t = t.clamp(0.0, 1.0);
    match shape {
        Shape::Linear => (0.45 + t * 8.0).min(1.0) * (1.0 - t.powf(2.5)).max(0.0).powf(0.6),
        Shape::Strap => (0.55 + t * 5.0).min(1.0) * if t < 0.82 { 1.0 } else { ((1.0 - t) / 0.18).max(0.0).powf(0.7) },
        Shape::Lanceolate => (PI * t.powf(0.75)).sin().max(0.0).powf(0.9),
        Shape::Ovate => (PI * t.powf(0.6)).sin().max(0.0),
        Shape::Elliptic => (PI * t).sin().max(0.0).powf(0.8),
        Shape::Spatulate => (PI * t.powf(1.8)).sin().max(0.0).powf(0.7).max(0.18 * (1.0 - t)),
        Shape::Runcinate => {
            // backward-pointing lobes: each lobe widest at its base side, cut back toward the tip.
            let env = (PI * t.powf(0.85)).sin().max(0.0);
            if t > 0.8 {
                env
            } else {
                let saw = (t * 5.0).fract();
                env * (1.0 - 0.55 * saw)
            }
        }
        // heart-shaped, widest by the notched end (the notch: `Blade::notch`).
        Shape::Obcordate => (t.powf(0.55) * 1.12).min(1.0) * if t > 0.92 { 0.85 } else { 1.0 },
        // egg-shaped, widest past the middle, its tip blunt.
        Shape::Obovate => if t > 0.92 { 0.5 } else { (PI * t.powf(1.35)).sin().max(0.0).powf(0.7) },
    }
}

struct Blade {
    base: V,
    dir: V,
    up: V,
    len: f32,
    wid: f32,
    segs: u32,
    shape: Shape,
    /// The halves' rise about the midrib (rad): a V fold or a channel.
    fold: f32,
    /// The midrib's turn over the leaf (rad, about its side; + bends toward its face).
    curl: f32,
    /// The blade's twist over the leaf (rad, about the midrib).
    twist: f32,
    /// The tip row's midrib point pulled back by this share of the length (a notched tip).
    notch: f32,
    c0: V,
    c1: V,
    part: Part,
}

impl Gen {
    fn sway_of(&self, p: V, part: Part) -> f32 {
        let k = match part {
            Part::Leaf => 1.0,
            Part::Flower => 1.25,
            Part::Stem => 0.8,
            Part::Succulent => 0.15,
            Part::Dry => 0.0,
        };
        ((0.7 * p[1].max(0.0)).min(0.8) * k * self.flex).max(0.0)
    }

    fn vert(&mut self, p: V, n: V, uv: [f32; 2], c: V, part: Part) -> u32 {
        // (a leaf that reaches the ground lies on it.)
        let p = if self.floor { [p[0], p[1].max(0.0015), p[2]] } else { p };
        // (and a vine's leaf that reaches its wall lies on it.)
        let p = if self.wall { [p[0], p[1], p[2].max(0.004)] } else { p };
        let sway = self.sway_of(p, part);
        self.m.v.push(PlantVertex { pos: p, normal: n, uv, colour: c, part, sway });
        self.m.v.len() as u32 - 1
    }

    fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.m.i.extend_from_slice(&[a, b, c]);
    }

    /// Whether item `k` of a set is drawn at this level (the same draws at every level).
    fn kept(&self, k: u32) -> bool {
        if self.keep >= 1.0 {
            return true;
        }
        let h = (k.wrapping_add(self.salt.wrapping_mul(7919))).wrapping_mul(0x9e37_79b9) >> 8;
        (h as f32 / (1u32 << 24) as f32) < self.keep
    }

    /// The size a kept item grows to at this level, so the cover holds.
    fn grow_k(&self) -> f32 {
        if self.keep >= 1.0 { 1.0 } else { (1.0 / self.keep).sqrt().min(2.2) }
    }

    fn segs(&self, near: u32) -> u32 {
        if self.level == 0 { near } else { (near / 2).max(1) }
    }

    /// A leaf lofted along its midrib: three vertices a row (the margins and the
    /// midrib), the tip a point unless the shape is notched.
    fn blade(&mut self, b: &Blade) {
        // (a leaf pointed at both ends needs a middle row to have any area.)
        let segs = if half_width(b.shape, 0.0) < 1e-3 && half_width(b.shape, 1.0) < 1e-3 { b.segs.max(2) } else { b.segs.max(1) };
        let mut d = norm(b.dir);
        let mut u = {
            let u = sub(b.up, mul(d, dot(b.up, d)));
            if dot(u, u) < 1e-8 { ortho(d) } else { norm(u) }
        };
        let mut p = b.base;
        let ds = b.len / segs as f32;
        let (cf, sf) = (b.fold.cos(), b.fold.sin());
        let mut prev: Option<(u32, u32, u32)> = None;
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            let s = cross(d, u);
            let h = 0.5 * b.wid * half_width(b.shape, t);
            let c = lerp(b.c0, b.c1, t);
            let last = k == segs;
            if last && h < 1e-5 {
                let tip = self.vert(p, u, [0.5, 1.0], c, b.part);
                if let Some((l0, c0, r0)) = prev {
                    self.tri(l0, c0, tip);
                    self.tri(c0, r0, tip);
                }
            } else {
                let mid = if last && b.notch > 0.0 { madd(p, d, -b.notch * b.len) } else { p };
                let nl = norm(add(mul(u, cf), mul(s, sf)));
                let nr = norm(sub(mul(u, cf), mul(s, sf)));
                let l = self.vert(add(madd(p, s, -h * cf), mul(u, h * sf)), nl, [0.0, t], c, b.part);
                let cc = self.vert(mid, u, [0.5, t], c, b.part);
                let rr = self.vert(add(madd(p, s, h * cf), mul(u, h * sf)), nr, [1.0, t], c, b.part);
                if let Some((l0, c0, r0)) = prev {
                    self.tri(l0, c0, l);
                    self.tri(c0, cc, l);
                    self.tri(c0, r0, cc);
                    self.tri(r0, rr, cc);
                }
                prev = Some((l, cc, rr));
            }
            p = madd(p, d, ds);
            let a = b.curl / segs as f32;
            let s = cross(d, u);
            d = norm(rot(d, s, a));
            u = norm(rot(u, s, a));
            u = norm(rot(u, d, b.twist / segs as f32));
        }
    }

    /// A small diamond leaf or floret (two triangles): `len` along `d`, `wid` across, facing `n`.
    fn diamond(&mut self, p: V, d: V, n: V, len: f32, wid: f32, c: V, part: Part) {
        let d = norm(d);
        let n = norm(sub(n, mul(d, dot(n, d))));
        let n = if dot(n, n) < 0.5 { ortho(d) } else { n };
        let s = cross(d, n);
        let a = self.vert(p, n, [0.5, 0.0], mul(c, 0.85), part);
        let l = self.vert(add(madd(p, d, 0.4 * len), mul(s, -0.5 * wid)), n, [0.0, 0.4], c, part);
        let t = self.vert(madd(p, d, len), n, [0.5, 1.0], c, part);
        let r = self.vert(add(madd(p, d, 0.4 * len), mul(s, 0.5 * wid)), n, [1.0, 0.4], c, part);
        self.tri(a, l, t);
        self.tri(a, t, r);
    }

    /// A tube through `pts` (radius `r0` at the first, `r1` at the last), `sides` round.
    fn tube(&mut self, pts: &[V], r0: f32, r1: f32, sides: u32, c0: V, c1: V, part: Part) {
        if pts.len() < 2 || (self.level > 0 && r0 < 0.004) {
            return;
        }
        let n = pts.len();
        let mut frame_n = ortho(norm(sub(pts[1], pts[0])));
        let mut rings: Vec<u32> = Vec::with_capacity(n);
        for k in 0..n {
            let t = k as f32 / (n - 1) as f32;
            let tan = if k + 1 < n { norm(sub(pts[k + 1], pts[k])) } else { norm(sub(pts[k], pts[k - 1])) };
            frame_n = norm(sub(frame_n, mul(tan, dot(frame_n, tan))));
            let b = cross(tan, frame_n);
            let r = r0 + (r1 - r0) * t;
            let c = lerp(c0, c1, t);
            let first = self.m.v.len() as u32;
            for j in 0..sides {
                let a = j as f32 / sides as f32 * std::f32::consts::TAU;
                let nrm = add(mul(frame_n, a.cos()), mul(b, a.sin()));
                self.vert(madd(pts[k], nrm, r), nrm, [j as f32 / sides as f32, t], c, part);
            }
            rings.push(first);
        }
        for k in 0..n - 1 {
            for j in 0..sides {
                let j1 = (j + 1) % sides;
                let (a, b, c, d) = (rings[k] + j, rings[k] + j1, rings[k + 1] + j, rings[k + 1] + j1);
                self.tri(a, b, c);
                self.tri(b, d, c);
            }
        }
    }

    /// A flat fan: `rim` points round `centre` (in the plane square to `n`, the first
    /// toward `d`), each at radius `r(angle)`, the centre raised by `cup` along `n`.
    #[allow(clippy::too_many_arguments)]
    fn fan(&mut self, centre: V, d: V, n: V, rim: u32, r: &dyn Fn(f32) -> f32, cup: f32, c0: V, c1: V, part: Part) {
        let d = norm(sub(d, mul(n, dot(d, n))));
        let s = cross(n, d);
        let ci = self.vert(madd(centre, n, cup), n, [0.5, 0.0], c0, part);
        let first = self.m.v.len() as u32;
        for k in 0..rim {
            let a = k as f32 / rim as f32 * std::f32::consts::TAU;
            let rr = r(a);
            let p = add(centre, add(mul(d, a.cos() * rr), mul(s, a.sin() * rr)));
            let nn = norm(add(n, add(mul(d, -a.cos() * cup * 4.0), mul(s, -a.sin() * cup * 4.0))));
            self.vert(p, nn, [0.5 + 0.5 * a.cos(), 1.0], c1, part);
        }
        for k in 0..rim {
            self.tri(ci, first + k, first + (k + 1) % rim);
        }
    }

    /// A funnel flower: `petals` petals round `axis` opening at `open` (rad from it).
    fn cup(&mut self, p: V, axis: V, len: f32, petals: u32, open: f32, c: V, r: &mut Rng) {
        let axis = norm(axis);
        let s0 = ortho(axis);
        let a0 = r.f() * std::f32::consts::TAU;
        for k in 0..petals {
            let a = a0 + k as f32 / petals as f32 * std::f32::consts::TAU;
            let side = rot(s0, axis, a);
            let d = norm(add(mul(axis, open.cos()), mul(side, open.sin())));
            let n = norm(sub(axis, mul(d, dot(axis, d))));
            let wid = len * (std::f32::consts::TAU / petals as f32) * 0.62;
            self.diamond(p, d, n, len, wid, vary(c, r, 0.06, 0.02), Part::Flower);
        }
    }

    /// A composite head (dandelion, sow-thistle): two rings of strap rays round a
    /// small disc, facing `axis`.
    fn head(&mut self, p: V, axis: V, dia: f32, c: V, r: &mut Rng) {
        let axis = norm(axis);
        let s0 = ortho(axis);
        let rays = if self.level == 0 { 14 } else { 7 };
        for ring in 0..2 {
            let open: f32 = if ring == 0 { 1.35 } else { 0.85 };
            let len = dia * if ring == 0 { 0.5 } else { 0.34 };
            for k in 0..rays {
                let a = (k as f32 + 0.5 * ring as f32) / rays as f32 * std::f32::consts::TAU + r.sym(0.1);
                let side = rot(s0, axis, a);
                let d = norm(add(mul(axis, open.cos()), mul(side, open.sin())));
                self.diamond(madd(p, axis, 0.002 * ring as f32), d, axis, len, len * 0.32, vary(c, r, 0.07, 0.02), Part::Flower);
            }
            if self.level > 0 {
                break;
            }
        }
    }

    /// A clover's head: `n` florets standing out from its middle all round, the lowest
    /// (the oldest) in `aged` and hanging.
    fn globe(&mut self, p: V, rad: f32, n: u32, fresh: V, aged: V, r: &mut Rng) {
        // (every floret as one leaf-shaped petal; fewer and wider past the near level)
        let (n, wide) = if self.level == 0 { (n, 0.44) } else { (8, 0.9) };
        for k in 0..n {
            let z = 1.0 - 1.85 * (k as f32 + 0.5) / n as f32;
            let a = k as f32 * GOLDEN;
            let rr = (1.0 - z * z).max(0.0).sqrt();
            let sag = if z < -0.3 { 0.5 } else { 0.0 };
            let d = norm([rr * a.cos(), z - sag, rr * a.sin()]);
            let c = if z < -0.3 { aged } else { fresh };
            // (from its outer end inward: broadest out there, so the head closes to a globe)
            self.diamond(madd(p, d, rad), mul(d, -1.0), ortho(d), 0.9 * rad, wide * rad, vary(c, r, 0.06, 0.02), Part::Flower);
        }
    }

    /// A seed head (a dandelion's clock): a low sphere of white pappus.
    fn puff(&mut self, p: V, rad: f32, r: &mut Rng) {
        let c = [0.7, 0.7, 0.68];
        let n = if self.level == 0 { 22 } else { 6 };
        for k in 0..n {
            let z = 1.0 - 2.0 * (k as f32 + 0.5) / n as f32;
            let a = k as f32 * GOLDEN;
            let rr = (1.0 - z * z).sqrt();
            let d = [rr * a.cos(), z, rr * a.sin()];
            self.diamond(madd(p, d, -0.35 * rad), d, ortho(d), rad, rad * 0.45, vary(c, r, 0.05, 0.0), Part::Flower);
        }
    }
}

/// A leaf colour of the species, its value a little off.
fn leaf_colour(sp: &Species, r: &mut Rng) -> V {
    vary(lin3(*r.pick(&sp.leaf_srgb)), r, 0.12, 0.05)
}

/// One leaf's colour: its plant's green, a little off, or with the place's dry share
/// (`Species::dry_share`, the regional look's cure) cured straw. No draw is spent on
/// the dry share when it is 0, so a place with no cure grows exactly the plant before.
fn leaf_c(sp: &Species, r: &mut Rng, base: V, v: f32, h: f32) -> V {
    if sp.dry_share > 0.0 && r.f() < sp.dry_share {
        return vary(lin3(*r.pick(&super::region::STRAW_SRGB)), r, 0.12, 0.04);
    }
    vary(base, r, v, h)
}

fn flower_colour(sp: &Species, r: &mut Rng) -> V {
    let f = sp.flower.as_ref().unwrap();
    lin3(*r.pick(&f.srgb))
}

/// Scale the mesh so its height is `h` and its spread (its larger horizontal
/// extent) about `w`, the spread's change held within a third of the height's.
fn fit(g: &mut Gen, from: usize, h: f32, w: f32) {
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &g.m.v[from..] {
        for k in 0..3 {
            mn[k] = mn[k].min(v.pos[k]);
            mx[k] = mx[k].max(v.pos[k]);
        }
    }
    if mn[0] > mx[0] {
        return;
    }
    let sy = h / (mx[1] - mn[1]).max(1e-3);
    let ext = (mx[0] - mn[0]).max(mx[2] - mn[2]).max(1e-3);
    let sxz = (w / ext).clamp(sy * 0.75, sy * 1.33);
    for v in &mut g.m.v[from..] {
        v.pos = [v.pos[0] * sxz, v.pos[1] * sy, v.pos[2] * sxz];
        let n = norm([v.normal[0] / sxz, v.normal[1] / sy, v.normal[2] / sxz]);
        v.normal = n;
    }
    // the wind weight follows the new heights.
    let flex = g.flex;
    for v in &mut g.m.v[from..] {
        let k = match v.part {
            Part::Leaf => 1.0,
            Part::Flower => 1.25,
            Part::Stem => 0.8,
            Part::Succulent => 0.15,
            Part::Dry => 0.0,
        };
        v.sway = ((0.7 * v.pos[1].max(0.0)).min(0.8) * k * flex).max(0.0);
    }
}

// ------------------------------------------------------------------ forms

/// Oxalis: petioles from the bulb, each with three folded heart-shaped leaflets;
/// in flower, scapes over the leaves with umbels of yellow five-petalled cups.
/// White clover too: rounder, flatter, unflecked leaflets and globe heads.
fn trifoliate(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool) {
    let n = r.int(sp.leaves);
    let spread = r.range(sp.spread_m);
    let height = r.range(sp.height_m);
    let base = leaf_colour(sp, r);
    let stem = lin3(sp.stem_srgb);
    let grow = g.grow_k();
    let lean = [r.sym(0.25), 0.0, r.sym(0.25)];
    let clover = sp.leaf_shape == "obovate";
    let (shape, segs) = if clover { (Shape::Obovate, g.segs(3).max(2)) } else { (Shape::Obcordate, g.segs(2)) };
    for k in 0..n {
        let az = k as f32 * GOLDEN + r.sym(0.5);
        let out = 0.5 * spread * r.f().sqrt();
        let h = height * (0.4 + 0.6 * r.f());
        let tip = [az.cos() * out * 0.75 + lean[0] * h, h, az.sin() * out * 0.75 + lean[2] * h];
        let mid = [tip[0] * 0.35, h * 0.6, tip[2] * 0.35];
        let l = r.range(sp.leaf_len_m);
        let w = r.range(sp.leaf_wid_m);
        let droop = (0.15 + 0.35 * r.f()) * if clover { 0.4 } else { 1.0 };
        let fold = (0.15 + 0.45 * r.f()) * if clover { 0.4 } else { 1.0 };
        let flecked = r.f() < 0.3 && !clover;
        let notch = if clover { 0.04 } else { 0.12 };
        let c = leaf_c(sp, r, base, 0.1, 0.04);
        let rot0 = r.f() * std::f32::consts::TAU;
        if !g.kept(k) {
            continue;
        }
        if clover {
            // from a creeping stem that roots as it goes, so each leaf stands over its own foot.
            let foot = [tip[0] * 0.8, 0.0, tip[2] * 0.8];
            let up = sub(tip, foot);
            g.diamond(foot, up, ortho(norm(up)), dot(up, up).sqrt() + 0.001, 0.0015, stem, Part::Stem);
        } else {
            g.diamond([0.0, 0.0, 0.0], mid, ortho(norm(mid)), dot(mid, mid).sqrt() + 0.002, 0.0025, stem, Part::Stem);
            g.diamond(mid, sub(tip, mid), ortho(norm(sub(tip, mid))), dot(sub(tip, mid), sub(tip, mid)).sqrt() + 0.002, 0.0022, stem, Part::Stem);
        }
        for j in 0..3 {
            let a = rot0 + j as f32 * std::f32::consts::TAU / 3.0;
            let d = dir_ae(a, -droop);
            // (a third of the leaves carry the species' dark flecks near the leaflet's base.)
            let c0 = if flecked { mul(c, 0.55) } else { mul(c, 0.85) };
            g.blade(&Blade { base: tip, dir: d, up: face_up(d), len: l * grow, wid: w * grow, segs, shape, fold, curl: -0.25, twist: r.sym(0.2), notch, c0, c1: c, part: Part::Leaf });
        }
    }
    if bloom && clover {
        let f = sp.flower.as_ref().unwrap();
        for k in 0..r.int(f.count) {
            // the stalk carries its head clear of the leaves.
            let h = r.range(f.scape_m).max(height + r.range(f.size_m));
            let az = r.f() * std::f32::consts::TAU;
            let top = [az.cos() * spread * 0.25, h, az.sin() * spread * 0.25];
            let florets = r.int(f.florets);
            let size = r.range(f.size_m);
            if !g.kept(100 + k) {
                continue;
            }
            g.tube(&[[0.0, 0.0, 0.0], [top[0] * 0.4, h * 0.55, top[2] * 0.4], top], 0.0011, 0.0009, 3, stem, stem, Part::Stem);
            g.globe(top, 0.5 * size * grow, florets, lin3(f.srgb[0]), lin3(f.srgb[1]), r);
        }
    } else if bloom {
        let f = sp.flower.as_ref().unwrap();
        let col = flower_colour(sp, r);
        for k in 0..r.int(f.count) {
            let h = height + r.range(f.scape_m) * 0.8;
            let az = r.f() * std::f32::consts::TAU;
            let top = [az.cos() * spread * 0.2, h, az.sin() * spread * 0.2];
            let mid = [top[0] * 0.3 + r.sym(0.01), h * 0.55, top[2] * 0.3 + r.sym(0.01)];
            let florets = r.int(f.florets);
            let size = r.range(f.size_m);
            if !g.kept(100 + k) {
                continue;
            }
            g.tube(&[[0.0, 0.0, 0.0], mid, top], 0.0016, 0.0012, 3, stem, stem, Part::Stem);
            for j in 0..florets {
                let d = norm(add(dir_ae(j as f32 * GOLDEN + az, 0.2 + 0.7 * r.f()), [0.0, 0.3, 0.0]));
                let p = madd(top, d, 0.012 + 0.02 * r.f());
                g.tube(&[top, p], 0.0008, 0.0006, 3, stem, stem, Part::Stem);
                // (some flowers half closed: cups that open less.)
                let open = if r.f() < 0.25 { 0.35 } else { 0.95 };
                let axis = norm(add(d, [0.0, 0.8, 0.0]));
                g.cup(p, axis, 0.5 * size * grow, f.petals.max(5), open, vary(col, r, 0.05, 0.0), r);
            }
        }
    }
}

/// A rosette: basal leaves radiating near flat from the crown, inner ones shorter
/// and more upright; in flower, scapes with heads, seed clocks or spikes.
fn rosette(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool, variant: u32) {
    let n = r.int(sp.leaves);
    let base = leaf_colour(sp, r);
    let stem = lin3(sp.stem_srgb);
    let grow = g.grow_k();
    let plantain = sp.leaf_shape == "ribbed";
    let narrow = plantain && variant % 2 == 1;
    let shape = match sp.leaf_shape.as_str() {
        "runcinate" => Shape::Runcinate,
        _ if narrow => Shape::Lanceolate,
        _ => Shape::Ovate,
    };
    let lmax = r.range(sp.leaf_len_m);
    let az0 = r.f() * std::f32::consts::TAU;
    for k in 0..n {
        let age = 1.0 - k as f32 / n.max(1) as f32; // outer leaves first, oldest
        let az = az0 + k as f32 * GOLDEN + r.sym(0.2);
        let len = lmax * (0.45 + 0.55 * age) * (0.85 + 0.3 * r.f());
        let wid = r.range(sp.leaf_wid_m) * if narrow { 0.45 } else { 1.0 } * (0.6 + 0.4 * age);
        let el = (0.08 + (1.0 - age) * 0.7 + r.sym(0.1)).max(0.03);
        let d = dir_ae(az, el);
        let c = leaf_c(sp, r, base, 0.1, 0.05);
        // the oldest leaves yellow or redden at their tips.
        let c1 = if age > 0.8 && r.f() < 0.4 { [c[0] * 1.5, c[1] * 1.05, c[2] * 0.6] } else { c };
        let curl = -(0.2 + 0.5 * r.f()) * age;
        let twist = r.sym(0.35);
        if !g.kept(k) {
            continue;
        }
        let segs = if shape == Shape::Runcinate { g.segs(10) } else { g.segs(4) };
        g.blade(&Blade { base: [0.0, 0.004, 0.0], dir: d, up: face_up(d), len: len * grow.min(1.4), wid: wid * grow.min(1.4), segs, shape, fold: if plantain { 0.25 } else { 0.12 }, curl, twist, notch: 0.0, c0: mul(c, 0.8), c1, part: Part::Leaf });
    }
    if !bloom {
        return;
    }
    let f = sp.flower.as_ref().unwrap();
    let col = flower_colour(sp, r);
    for k in 0..r.int(f.count) {
        let h = r.range(f.scape_m);
        let az = r.f() * std::f32::consts::TAU;
        let lean = 0.15 + 0.5 * r.f();
        let pts: Vec<V> = (0..5)
            .map(|i| {
                let t = i as f32 / 4.0;
                let o = lean * h * t * t;
                [az.cos() * o, h * t, az.sin() * o]
            })
            .collect();
        let top = pts[4];
        let axis = norm(sub(pts[4], pts[3]));
        let kind = r.f();
        let size = r.range(f.size_m);
        if !g.kept(100 + k) {
            continue;
        }
        g.tube(&pts, if plantain { 0.0012 } else { 0.0018 }, 0.0014, 3, stem, stem, Part::Stem);
        if plantain {
            // a dense cylindrical spike at the scape's end, its stamens a paler ring.
            let end = madd(top, axis, size);
            g.tube(&[top, madd(top, axis, size * 0.5), end], 0.0032, 0.0022, 4, mul(col, 0.9), [0.42, 0.40, 0.3], Part::Flower);
        } else if kind < 0.22 {
            g.puff(top, size * 0.75, r);
        } else if kind < 0.35 {
            // a closed bud: green bracts round a yellow tip.
            g.cup(top, axis, size * 0.35, 6, 0.25, stem, r);
        } else {
            g.head(top, norm(add(axis, [0.0, 0.6, 0.0])), size * grow.min(1.3), col, r);
        }
    }
}

/// A grass tuft: blades from a small crown, inner shoots upright and outer blades
/// arching outward; in flower, culms over the leaves with small open panicles of spikelets.
fn tuft(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool) {
    let n = r.int(sp.leaves);
    // Bias toward full mature clump stature within the species' cited height/spread range
    // so tufts hold a readable 3D coastal grass silhouette rather than sub-pixel stubble.
    let h = sp.height_m[0] + (sp.height_m[1] - sp.height_m[0]) * (0.45 + 0.55 * r.f());
    let spread = sp.spread_m[0] + (sp.spread_m[1] - sp.spread_m[0]) * (0.45 + 0.55 * r.f());
    let base = leaf_colour(sp, r);
    // Subtle per-variant wind-lean and lobe asymmetry so every variant carries a distinct outline.
    let wind_az = r.f() * std::f32::consts::TAU;
    let wind_bias = 0.12 + 0.20 * r.f();
    let lobe_az = r.f() * std::f32::consts::TAU;
    let lobe_amp = 0.15 + 0.25 * r.f();
    for k in 0..n {
        let a = r.f() * std::f32::consts::TAU;
        let u = r.f().sqrt();
        // Bunchgrass shoots emerge from a tight crown. The arch of each
        // leaf supplies most of the spread, particularly for fine fescue.
        let root = if sp.native_grass() { 0.10 } else { 0.36 };
        let rr = root * spread * u * (1.0 + lobe_amp * (a - lobe_az).cos());
        let p = [a.cos() * rr, 0.0, a.sin() * rr];
        // Inner shoots rise steeply; outer blades fountain gracefully outward.
        let el = (1.28 - 0.68 * u + r.sym(0.24)).clamp(0.32, 1.46);
        let az = a + r.sym(0.45) + wind_bias * (wind_az - a).sin();
        let d = dir_ae(az, el);
        let len_k = 0.70 + 0.48 * r.f();
        let len = (h * len_k * (1.04 - 0.16 * u)).max(0.045);
        let c = leaf_c(sp, r, base, 0.18, 0.07);
        let dead = r.f() < 0.12;
        let c = if dead { [0.22, 0.18, 0.10] } else { c };
        let droop = (0.35 + 0.65 * u + 0.45 * r.f()).min(1.55);
        // Scale physical blade width up into camera-readable ribbon grass blades (~7-10 mm near,
        // ~13-18 mm at LOD 1) so 1080p MSAA=1 rasterizes arching tufts cleanly from 5-24 m.
        let width = r.range(sp.leaf_wid_m);
        let w_near = if sp.native_grass() { width * 1.5 } else { (width * 2.5).max(0.007) };
        let keep_blade = if g.level == 0 {
            true
        } else {
            (k % 2 == 0) || g.kept(k)
        };
        if !keep_blade {
            continue;
        }
        let (wid, segs) = if g.level == 0 { (w_near, 3) } else { (w_near * 1.85, 2) };
        let c0 = mul(c, 0.56);
        let c1 = if dead { mul(c, 1.08) } else { mul(c, 1.22) };
        g.blade(&Blade { base: p, dir: d, up: face_up(d), len, wid, segs, shape: Shape::Linear, fold: 0.34, curl: -droop, twist: r.sym(0.55), notch: 0.0, c0, c1, part: if dead { Part::Dry } else { Part::Leaf } });
    }
    if !bloom {
        return;
    }
    let grow = g.grow_k();
    let f = sp.flower.as_ref().unwrap();
    let col = flower_colour(sp, r);
    let stem = lin3(sp.stem_srgb);
    for k in 0..r.int(f.count) {
        let a = r.f() * std::f32::consts::TAU;
        let ch = h * (0.8 + 0.5 * r.f());
        let top = [a.cos() * ch * 0.35, ch, a.sin() * ch * 0.35];
        let size = r.range(f.size_m) * 0.6;
        if !g.kept(100 + k) {
            continue;
        }
        g.tube(&[[0.0, 0.0, 0.0], [top[0] * 0.4, ch * 0.6, top[2] * 0.4], top], 0.0012, 0.0008, 3, stem, stem, Part::Stem);
        let axis = norm(top);
        for j in 0..r.int(f.florets) {
            let t = j as f32 / f.florets[1];
            let p = madd(top, axis, -size * t);
            let side = rot(ortho(axis), axis, j as f32 * GOLDEN);
            let d = norm(add(mul(axis, 0.4), side));
            g.diamond(madd(p, d, size * 0.25 * (1.0 - t)), axis, side, 0.007 * grow, 0.003 * grow, vary(col, r, 0.08, 0.02), Part::Flower);
        }
    }
}

/// A moss cushion: an irregular low dome, mottled, with shoots standing out of it.
fn cushion(g: &mut Gen, sp: &Species, r: &mut Rng) {
    let rad = 0.5 * r.range(sp.spread_m);
    let h = r.range(sp.height_m);
    let cols: Vec<V> = sp.leaf_srgb.iter().map(|c| lin3(*c)).collect();
    let rim = if g.level == 0 { 14 } else { 8 };
    let wob: Vec<f32> = (0..rim).map(|_| 0.7 + 0.3 * r.f()).collect();
    let cdome = vary(cols[0], r, 0.1, 0.05);
    let crim = vary(*r.pick(&cols), r, 0.1, 0.05);
    let w2 = wob.clone();
    let rf = move |a: f32| {
        let k = ((a / std::f32::consts::TAU) * w2.len() as f32).round() as usize % w2.len();
        rad * w2[k]
    };
    g.fan([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], UP, rim, &rf, h, cdome, crim, Part::Leaf);
    let n = r.int(sp.leaves);
    let grow = g.grow_k();
    for k in 0..n {
        let a = r.f() * std::f32::consts::TAU;
        let rr = r.f().sqrt();
        let kk = ((a / std::f32::consts::TAU) * rim as f32).round() as usize % rim as usize;
        let edge = rad * wob[kk];
        let p = [a.cos() * rr * edge, h * (1.0 - rr * rr) * 0.9, a.sin() * rr * edge];
        let d = norm(add([a.cos() * rr * 0.6, 1.0, a.sin() * rr * 0.6], [r.sym(0.3), 0.0, r.sym(0.3)]));
        let c = vary(*r.pick(&cols), r, 0.15, 0.06);
        let len = r.range(sp.leaf_len_m);
        let wid = r.range(sp.leaf_wid_m);
        if !g.kept(k) {
            continue;
        }
        g.diamond(p, d, ortho(d), len * grow, wid * grow * 1.8, c, Part::Leaf);
    }
}

/// Fallen leaves lying in a disc, each curled at its edges, browns and tans.
fn litter(g: &mut Gen, sp: &Species, r: &mut Rng) {
    let rad = 0.5 * r.range(sp.spread_m);
    let n = r.int(sp.leaves);
    let grow = g.grow_k();
    for k in 0..n {
        let a = r.f() * std::f32::consts::TAU;
        let rr = rad * r.f().sqrt();
        let p = [a.cos() * rr, 0.002 + 0.006 * r.f(), a.sin() * rr];
        let d = norm([r.sym(1.0), 0.02, r.sym(1.0)]);
        let up = norm([r.sym(0.25), 1.0, r.sym(0.25)]);
        let len = r.range(sp.leaf_len_m);
        let wid = r.range(sp.leaf_wid_m).min(len * 0.9);
        let c = vary(lin3(*r.pick(&sp.leaf_srgb)), r, 0.15, 0.05);
        let shape = if r.f() < 0.5 { Shape::Ovate } else { Shape::Elliptic };
        if !g.kept(k) {
            continue;
        }
        g.blade(&Blade { base: p, dir: d, up, len: len * grow.min(1.3), wid: wid * grow.min(1.3), segs: g.segs(3), shape, fold: 0.3 + 0.35 * r.f(), curl: 0.1 + 0.3 * r.f(), twist: r.sym(0.3), notch: 0.0, c0: mul(c, 0.85), c1: c, part: Part::Dry });
    }
}

/// Sweet alyssum: low branched stems spreading out and up into a dome, narrow
/// leaves along them; in flower, a rounded cluster of tiny white flowers at
/// every stem's end.
fn mat(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool) {
    let n = r.int(sp.stems);
    let spread = r.range(sp.spread_m);
    let h = r.range(sp.height_m);
    let base0 = leaf_colour(sp, r);
    let base = [base0[0] * 1.12, base0[1] * 1.12, base0[2] * 0.95];
    let stem = mul(lin3(sp.stem_srgb), 0.80);
    let col = if bloom { flower_colour(sp, r) } else { base };
    let grow = g.grow_k();
    let from = g.m.v.len();
    let mut leaf_k = 0;
    for k in 0..n {
        let az = k as f32 * GOLDEN + r.sym(0.4);
        let reach = 0.5 * spread * (0.55 + 0.45 * r.f());
        let top = h * (0.6 + 0.4 * r.f()) * (1.0 - 0.4 * reach / spread);
        let pts: Vec<V> = (0..5)
            .map(|i| {
                let t = i as f32 / 4.0;
                [az.cos() * reach * t, top * (1.0 - (1.0 - t).powi(2)), az.sin() * reach * t]
            })
            .collect();
        let end = pts[4];
        g.tube(&pts, 0.0014, 0.001, 3, stem, stem, Part::Stem);
        for j in 0..r.int(sp.leaves) {
            let t = 0.2 + 0.7 * j as f32 / sp.leaves[1];
            let i = ((t * 4.0) as usize).min(3);
            let p = lerp(pts[i], pts[i + 1], t * 4.0 - i as f32);
            let along = norm(sub(pts[i + 1], pts[i]));
            let side = rot(ortho(along), along, j as f32 * GOLDEN);
            let d = norm(add(mul(along, 0.6), side));
            let c = leaf_c(sp, r, base, 0.1, 0.03);
            let l = r.range(sp.leaf_len_m);
            let w = r.range(sp.leaf_wid_m);
            leaf_k += 1;
            if g.kept(leaf_k) {
                g.diamond(p, d, face_up(d), l * 1.25 * grow.min(1.3), w * 1.9 * grow.min(1.4), c, Part::Leaf);
            }
        }
        if bloom && g.kept(1000 + k) {
            let f = sp.flower.as_ref().unwrap();
            let rad = 0.012 + 0.012 * r.f();
            let c = if r.f() < 0.85 { col } else { lin3(*r.pick(&f.srgb)) };
            for j in 0..r.int(f.florets) {
                let z = 1.0 - (j as f32 + 0.5) / f.florets[1];
                let a = j as f32 * GOLDEN;
                let rr = (1.0 - z * z).max(0.0).sqrt();
                let d = [rr * a.cos(), z.abs() * 0.8 + 0.2, rr * a.sin()];
                let p = madd(end, norm(d), rad * (0.7 + 0.3 * r.f()));
                let s = r.range(f.size_m) * 1.25 * grow.min(1.6);
                g.diamond(p, ortho(norm(d)), norm(d), s, s, vary(c, r, 0.04, 0.0), Part::Flower);
            }
        }
    }
    fit(g, from, h, spread);
}

/// Upright leafy stems from a crown (red valerian: opposite glaucous leaves,
/// dense rounded cymes; sow-thistle: a basal rosette, stout stems with clasping
/// lobed leaves, a loose cluster of yellow heads at the top).
fn upright(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool) {
    let sow = sp.leaf_shape == "runcinate";
    let n = r.int(sp.stems);
    let n = if sow { n } else { ((n as f32 * 1.25).round() as u32).min(20) };
    let h = r.range(sp.height_m);
    let spread = r.range(sp.spread_m);
    let base0 = leaf_colour(sp, r);
    let base = if sow { base0 } else { [base0[0] * 1.10, base0[1] * 1.12, base0[2] * 0.90] };
    let stem = if sow { lin3(sp.stem_srgb) } else { mul(lin3(sp.stem_srgb), 0.76) };
    let grow = g.grow_k();
    let from = g.m.v.len();
    let col = sp.flower.as_ref().map(|_| flower_colour(sp, r)).unwrap_or(base);
    let mut leaf_k = 0;
    if sow {
        // the basal rosette of an annual in its first weeks (some withered).
        for k in 0..r.int([3.0, 6.0]) {
            let d = dir_ae(k as f32 * GOLDEN, 0.15 + 0.3 * r.f());
            let c = leaf_c(sp, r, base, 0.1, 0.05);
            let l = r.range(sp.leaf_len_m);
            leaf_k += 1;
            if g.kept(leaf_k) {
                g.blade(&Blade { base: [0.0, 0.004, 0.0], dir: d, up: face_up(d), len: l, wid: r.range(sp.leaf_wid_m), segs: g.segs(10), shape: Shape::Runcinate, fold: 0.1, curl: -0.3, twist: r.sym(0.3), notch: 0.0, c0: mul(c, 0.8), c1: c, part: Part::Leaf });
            }
        }
    }
    for k in 0..n {
        let az = r.f() * std::f32::consts::TAU;
        let tilt = (0.05 + 0.35 * r.f()) * if n > 3 { 1.0 } else { 0.4 };
        let hh = h * (0.65 + 0.35 * r.f());
        let foot = [az.cos() * spread * 0.08, 0.0, az.sin() * spread * 0.08];
        let pts: Vec<V> = (0..6)
            .map(|i| {
                let t = i as f32 / 5.0;
                let o = tilt * hh * t.powf(1.3);
                [foot[0] + az.cos() * o + r.sym(0.004), hh * t, foot[2] + az.sin() * o + r.sym(0.004)]
            })
            .collect();
        let rad = if sow { 0.004 } else { 0.0028 };
        g.tube(&pts, rad, rad * 0.55, 3, stem, mul(stem, 1.1), Part::Stem);
        let pairs = r.int(sp.leaves);
        let mut a0 = r.f() * std::f32::consts::TAU;
        for j in 0..pairs {
            let t = if sow { 0.12 + 0.6 * j as f32 / pairs.max(1) as f32 } else { 0.06 + 0.74 * j as f32 / pairs.max(1) as f32 };
            let i = ((t * 5.0) as usize).min(4);
            let p = lerp(pts[i], pts[i + 1], t * 5.0 - i as f32);
            let along = norm(sub(pts[i + 1], pts[i]));
            let size = 1.0 - 0.55 * t;
            let per_node = if sow { 1 } else { 2 };
            for q in 0..per_node {
                let a = a0 + q as f32 * std::f32::consts::PI;
                let side = rot(ortho(along), along, a);
                let d = norm(add(mul(along, 0.55), side));
                let c = leaf_c(sp, r, base, 0.08, 0.03);
                let l = r.range(sp.leaf_len_m) * size * if sow { 1.0 } else { 1.25 };
                let w = r.range(sp.leaf_wid_m) * size * if sow { 1.0 } else { 1.55 };
                leaf_k += 1;
                if g.kept(leaf_k) {
                    let shape = if sow { Shape::Runcinate } else { Shape::Lanceolate };
                    g.blade(&Blade { base: p, dir: d, up: face_up(d), len: l * grow.min(1.4), wid: w * grow.min(1.4), segs: if sow { g.segs(8) } else { g.segs(2) }, shape, fold: 0.18, curl: -0.35, twist: r.sym(0.3), notch: 0.0, c0: mul(c, 0.85), c1: c, part: Part::Leaf });
                }
            }
            // opposite pairs turn a quarter at each node (decussate), alternate leaves by the golden angle.
            a0 += if sow { GOLDEN } else { std::f32::consts::FRAC_PI_2 };
        }
        if !bloom || !g.kept(1000 + k) {
            continue;
        }
        let f = sp.flower.as_ref().unwrap();
        let top = pts[5];
        let axis = norm(sub(pts[5], pts[4]));
        if sow {
            // a loose cyme: pedicels of heads, seed clocks and closed buds.
            for j in 0..r.int(f.count) {
                let d = norm(add(mul(axis, 0.8), rot(ortho(axis), axis, j as f32 * GOLDEN)));
                let p = madd(top, d, r.range(f.scape_m));
                g.tube(&[top, p], 0.0014, 0.001, 3, stem, stem, Part::Stem);
                let u = r.f();
                let size = r.range(f.size_m);
                if u < 0.25 {
                    g.puff(p, size * 0.6, r);
                } else if u < 0.5 {
                    g.cup(p, d, size * 0.45, 6, 0.2, stem, r);
                } else {
                    g.head(p, norm(add(d, [0.0, 0.5, 0.0])), size * grow.min(1.3), col, r);
                }
            }
        } else {
            // a dense rounded cyme of small florets over the stem's top.
            let rad = 0.5 * r.range(f.size_m);
            let c = vary(col, r, 0.06, 0.02);
            for j in 0..r.int(f.florets) {
                let z = 1.0 - (j as f32 + 0.5) / f.florets[1];
                let a = j as f32 * GOLDEN;
                let rr = (1.0 - z * z).max(0.0).sqrt();
                let d = norm([rr * a.cos(), 0.35 + 0.65 * z.abs(), rr * a.sin()]);
                let p = add(top, [d[0] * rad, d[1] * rad * 0.55, d[2] * rad]);
                let s = 0.006 * grow.min(1.8);
                g.diamond(p, ortho(d), d, s, s * 0.8, vary(c, r, 0.05, 0.01), Part::Flower);
            }
        }
    }
    fit(g, from, h, spread);
}

/// Agapanthus: arching strap leaves in fans from the crown, keeled and glossy;
/// in flower, tall scapes with round umbels of trumpet florets; out of it, now
/// and then last year's dry scape with its seed capsules.
fn strap(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool) {
    let fans = ((r.int(sp.stems) as f32 * 1.65).round() as u32).clamp(4, 7);
    let base0 = leaf_colour(sp, r);
    let base = [base0[0] * 1.48, base0[1] * 1.32, base0[2] * 1.12];
    let stem = lin3(sp.stem_srgb);
    let grow = g.grow_k();
    let spread = r.range(sp.spread_m);
    let mut leaf_k = 0;
    for f in 0..fans {
        let faz = f as f32 / fans as f32 * std::f32::consts::TAU + r.sym(0.6);
        let foot = [faz.cos() * spread * 0.16, 0.0, faz.sin() * spread * 0.16];
        let plane = faz + std::f32::consts::FRAC_PI_2 + r.sym(0.4);
        let n = ((r.int(sp.leaves) as f32 * 1.35).round() as u32).min(16);
        for k in 0..n {
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let outer = (k as f32 / n.max(1) as f32).sqrt();
            let az = plane + if side > 0.0 { 0.0 } else { std::f32::consts::PI } + r.sym(0.35);
            let el = 1.38 - outer * (0.62 + 0.28 * r.f());
            let d = dir_ae(az, el);
            let len = r.range(sp.leaf_len_m) * (0.62 + 0.38 * outer);
            let wid = r.range(sp.leaf_wid_m) * 1.25;
            let c = leaf_c(sp, r, base, 0.1, 0.04);
            let curl = -(0.35 + 0.55 * r.f()) * (0.3 + outer);
            leaf_k += 1;
            if !g.kept(leaf_k) {
                continue;
            }
            g.blade(&Blade { base: foot, dir: d, up: face_up(d), len, wid: wid * grow.min(1.5), segs: g.segs(5), shape: Shape::Strap, fold: 0.35, curl, twist: r.sym(0.5), notch: 0.0, c0: [c[0] * 1.20, c[1] * 1.12, c[2] * 0.80], c1: c, part: Part::Leaf });
        }
    }
    let f = sp.flower.as_ref().unwrap();
    let col = flower_colour(sp, r);
    let dry = [0.20, 0.15, 0.09];
    let scapes = if bloom { r.int(f.count) } else if r.f() < 0.45 { 1 } else { 0 };
    for k in 0..scapes {
        let h = r.range(f.scape_m);
        let az = r.f() * std::f32::consts::TAU;
        let lean = r.range([0.02, 0.18]);
        let top = [az.cos() * lean * h, h, az.sin() * lean * h];
        let c_st = if bloom { stem } else { dry };
        if !g.kept(2000 + k) {
            continue;
        }
        g.tube(&[[0.0, 0.0, 0.0], mul(top, 0.5), top], 0.006, 0.004, if g.level == 0 { 4 } else { 3 }, c_st, c_st, if bloom { Part::Stem } else { Part::Dry });
        let n = r.int(f.florets);
        let size = r.range(f.size_m);
        for j in 0..n {
            let z = 1.0 - 1.6 * (j as f32 + 0.5) / n as f32;
            let a = j as f32 * GOLDEN;
            let rr = (1.0 - z * z).max(0.0).sqrt();
            let d = norm([rr * a.cos(), z, rr * a.sin()]);
            let ped = 0.03 + 0.03 * r.f();
            let p = madd(top, d, ped);
            if !g.kept(3000 + j) {
                continue;
            }
            g.diamond(top, d, ortho(d), ped, 0.0018, c_st, Part::Stem);
            if bloom {
                // a trumpet of six tepals, nodding as the umbel ages outward.
                let axis = norm(add(d, [0.0, -0.25 * (1.0 - z), 0.0]));
                g.cup(p, axis, size * 0.55 * grow.min(1.5), 3, 0.45, vary(col, r, 0.07, 0.03), r);
            } else {
                g.diamond(p, d, ortho(d), 0.012, 0.008, mul(dry, 1.2), Part::Dry);
            }
        }
    }
}

/// Stems arching up from a base with flower spikes: Mexican bush sage (long
/// leafy arching stems, opposite grey-green leaves, velvety purple spikes) and
/// lavender (a cushion of short grey leafy stems, long bare stalks with dense
/// spikes, the stoechas' bracts on even variants).
fn spikes(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool, variant: u32) {
    let lavender = sp.id == "lavender";
    let n0 = r.int(sp.stems);
    let n = if lavender { ((n0 as f32 * 1.15).round() as u32).min(48) } else { ((n0 as f32 * 1.35).round() as u32).min(24) };
    let h = r.range(sp.height_m);
    let spread = r.range(sp.spread_m);
    let base0 = leaf_colour(sp, r);
    // Warm dusty olive-sage tones so Mediterranean sage & lavender read brightly and
    // naturally under overcast skies without crushing into a dark pit or pale sticks.
    let base = if lavender {
        [base0[0] * 1.02, base0[1] * 1.08, base0[2] * 0.86]
    } else {
        [base0[0] * 1.08, base0[1] * 1.14, base0[2] * 0.88]
    };
    let stem = mul(lin3(sp.stem_srgb), if lavender { 0.74 } else { 0.72 });
    let grow = g.grow_k();
    let from = g.m.v.len();
    let f = sp.flower.as_ref().unwrap();
    let col = flower_colour(sp, r);
    let mut leaf_k = 0;
    let spikes = if bloom { r.int(f.count) } else { 0 };
    for k in 0..n {
        let az = k as f32 * GOLDEN + r.sym(0.4);
        let tilt = if lavender { 0.15 + 0.55 * r.f() } else { 0.15 + 0.5 * r.f() };
        let len = if lavender { h * (0.5 + 0.25 * r.f()) } else { h * (0.8 + 0.4 * r.f()) };
        let arch = if lavender { 0.2 } else { 0.6 + 0.6 * r.f() };
        let mut d = dir_ae(az, std::f32::consts::FRAC_PI_2 - tilt);
        let side = cross(d, [az.cos(), 0.0, az.sin()]);
        let side = if dot(side, side) < 1e-6 { [0.0, 0.0, 1.0] } else { norm(side) };
        let segs = 6;
        let mut p = [az.cos() * spread * 0.06, 0.0, az.sin() * spread * 0.06];
        let mut pts = vec![p];
        for _ in 0..segs {
            p = madd(p, d, len / segs as f32);
            pts.push(p);
            d = norm(rot(d, side, arch / segs as f32));
        }
        g.tube(&pts, if lavender { 0.0018 } else { 0.0032 }, 0.0014, 3, stem, stem, Part::Stem);
        // leaves: opposite pairs over the lower stem (lavender's crowd along all of it).
        let pairs = r.int(sp.leaves);
        let mut a0 = r.f() * std::f32::consts::TAU;
        let reach = if lavender { 0.96 } else if k < spikes { 0.82 } else { 0.96 };
        for j in 0..pairs {
            let t = 0.04 + reach * j as f32 / pairs.max(1) as f32;
            let i = ((t * segs as f32) as usize).min(segs - 1);
            let q = lerp(pts[i], pts[i + 1], t * segs as f32 - i as f32);
            let along = norm(sub(pts[i + 1], pts[i]));
            for s in 0..2 {
                let a = a0 + s as f32 * std::f32::consts::PI;
                let sd = rot(ortho(along), along, a);
                let ld = norm(add(mul(along, if lavender { 0.9 } else { 0.35 }), sd));
                let c = leaf_c(sp, r, base, 0.08, 0.03);
                let l = r.range(sp.leaf_len_m) * (1.0 - 0.35 * t);
                let w = r.range(sp.leaf_wid_m);
                leaf_k += 1;
                if !g.kept(leaf_k) {
                    continue;
                }
                if lavender {
                    g.diamond(q, ld, face_up(ld), l * 1.50 * grow.min(1.4), w * 4.2 * grow.min(1.8), c, Part::Leaf);
                } else {
                    g.blade(&Blade { base: q, dir: ld, up: face_up(ld), len: l * 1.28 * grow.min(1.4), wid: w * 1.95 * grow.min(1.5), segs: g.segs(2), shape: Shape::Lanceolate, fold: 0.2, curl: -0.5, twist: r.sym(0.3), notch: 0.0, c0: mul(c, 0.85), c1: c, part: Part::Leaf });
                }
            }
            a0 += std::f32::consts::FRAC_PI_2;
        }
        if lavender || k >= spikes || !g.kept(1000 + k) {
            continue;
        }
        // a sage spike: the stem's arching end set with paired velvety calyces.
        let florets = r.int(f.florets);
        let slen = r.range(f.size_m);
        let mut q = *pts.last().unwrap();
        let mut sd = d;
        let c = vary(col, r, 0.06, 0.02);
        for j in 0..florets {
            q = madd(q, sd, slen / florets as f32);
            sd = norm(rot(sd, side, arch * 0.6 / florets as f32));
            for s in 0..2 {
                let a = j as f32 * std::f32::consts::FRAC_PI_2 + s as f32 * std::f32::consts::PI;
                let fd = norm(add(mul(sd, 0.5), rot(ortho(sd), sd, a)));
                g.diamond(q, fd, ortho(fd), 0.015 * grow.min(1.5), 0.007 * grow.min(1.5), vary(c, r, 0.05, 0.0), Part::Flower);
            }
        }
    }
    if lavender {
        // bare flower stalks over the cushion, each with its dense spike (and the bracts).
        let ears = variant % 2 == 0;
        for k in 0..spikes {
            let az = r.f() * std::f32::consts::TAU;
            let tilt = 0.05 + 0.35 * r.f();
            let stalk = h * 0.6 + r.range(f.scape_m);
            let top = [az.cos() * stalk * tilt + az.cos() * spread * 0.1, stalk, az.sin() * stalk * tilt + az.sin() * spread * 0.1];
            if !g.kept(2000 + k) {
                continue;
            }
            g.tube(&[[0.0, 0.0, 0.0], [top[0] * 0.5, stalk * 0.55, top[2] * 0.5], top], 0.0014, 0.001, 3, stem, stem, Part::Stem);
            let axis = norm(sub(top, [top[0] * 0.5, stalk * 0.55, top[2] * 0.5]));
            let slen = r.range(f.size_m);
            let c = vary(col, r, 0.08, 0.03);
            let florets = r.int(f.florets);
            for j in 0..florets {
                let t = j as f32 / florets as f32;
                let p = madd(top, axis, slen * t);
                let sd = rot(ortho(axis), axis, j as f32 * GOLDEN);
                let fd = norm(add(mul(axis, 0.6), sd));
                g.diamond(madd(p, sd, 0.003), fd, ortho(fd), 0.008 * grow.min(1.6), 0.0065 * grow.min(1.6), mul(c, 0.8 + 0.3 * t), Part::Flower);
            }
            if ears {
                let tip = madd(top, axis, slen);
                for e in 0..r.int([2.0, 4.0]) {
                    let sd = rot(ortho(axis), axis, e as f32 * 2.1 + r.sym(0.3));
                    let ed = norm(add(mul(axis, 1.0), mul(sd, 0.45)));
                    g.diamond(tip, ed, sd, r.range([0.012, 0.028]) * grow.min(1.4), 0.009 * grow.min(1.4), [c[0] * 1.5, c[1] * 1.4, c[2] * 1.2], Part::Flower);
                }
            }
        }
    }
    fit(g, from, h + if spikes > 0 && lavender { r.range(f.scape_m) * 0.7 } else { 0.0 }, spread);
}

/// A branched woody shrub (rosemary: needles crowded on every twig, pale blue
/// flowers along the twigs' ends; ceanothus: small glossy dark leaves, blue
/// panicles at the twigs' ends): basal stems spreading out and up, each forking
/// into laterals, the leaves along the outer twigs.
fn mound(g: &mut Gen, sp: &Species, r: &mut Rng, bloom: bool) {
    let rosemary = sp.leaf_shape == "needle";
    let n = r.int(sp.stems);
    let h = r.range(sp.height_m);
    let spread = r.range(sp.spread_m);
    let base0 = leaf_colour(sp, r);
    // Lift & warm dark evergreen table tones toward sunlit/overcast dusty olive-sage.
    let base = if rosemary {
        [base0[0] * 1.55, base0[1] * 1.42, base0[2] * 1.10]
    } else {
        [base0[0] * 1.72, base0[1] * 1.52, base0[2] * 1.15]
    };
    let stem = mul(lin3(sp.stem_srgb), 0.74);
    let grow = g.grow_k();
    let from = g.m.v.len();
    let col = sp.flower.as_ref().map(|_| flower_colour(sp, r)).unwrap_or(base);
    // twigs: (points, depth)
    let mut twigs: Vec<(Vec<V>, u32)> = vec![];
    let lean = [r.sym(0.15), 0.0, r.sym(0.15)];
    for k in 0..n {
        let az = k as f32 * GOLDEN + r.sym(0.5);
        let tilt = 0.35 + 0.75 * r.f();
        let d = norm(add(dir_ae(az, std::f32::consts::FRAC_PI_2 - tilt), lean));
        let foot = [az.cos() * 0.03, 0.0, az.sin() * 0.03];
        let l = h * (0.75 + 0.4 * r.f());
        grow_branch(&mut twigs, r, foot, d, l, 0, rosemary);
    }
    let twig_count = twigs.iter().filter(|t| t.1 > 0).count().max(1);
    // the drawn leaves per twig: the table's count, held to the mesh's budget.
    let budget = if rosemary { 1800.0 } else { 1750.0 };
    let per_twig = (r.range(sp.leaves)).min(budget / twig_count as f32).max(5.0) as u32;
    let mut leaf_k = 0;
    let mut flower_k = 0;
    let f = sp.flower.as_ref();
    let flowers_each = f.map(|f| (r.range(f.count) / twig_count as f32).max(0.3)).unwrap_or(0.0);
    for (ti, (pts, depth)) in twigs.iter().enumerate() {
        let rad = [0.005, 0.0028, 0.0018][(*depth as usize).min(2)];
        let c = mul(stem, 0.9 + 0.2 * r.f());
        // (the laterals' wood in three segments: thin, and mostly inside the leaves.)
        let wood: Vec<V> = if *depth == 0 { pts.clone() } else { [0, 2, 4, pts.len() - 1].iter().map(|&i| pts[i.min(pts.len() - 1)]).collect() };
        if *depth < 2 {
            g.tube(&wood, rad, rad * 0.6, 3, mul(c, 0.8), c, Part::Stem);
        }
        let start = if *depth == 0 { 0.10 } else { 0.04 };
        let mut a0 = r.f() * std::f32::consts::TAU;
        let m = pts.len() - 1;
        for j in 0..per_twig {
            let t = start + (1.0 - start) * j as f32 / per_twig as f32;
            let i = ((t * m as f32) as usize).min(m - 1);
            let p = lerp(pts[i], pts[i + 1], t * m as f32 - i as f32);
            let along = norm(sub(pts[i + 1], pts[i]));
            let sd = rot(ortho(along), along, a0);
            a0 += if rosemary { std::f32::consts::FRAC_PI_2 + r.sym(0.2) } else { GOLDEN };
            let ang = if rosemary { 0.7 + 0.5 * r.f() } else { 0.9 + 0.5 * r.f() };
            let ld = norm(add(mul(along, ang.cos()), mul(sd, ang.sin())));
            let c = leaf_c(sp, r, base, 0.1, 0.03);
            let l = r.range(sp.leaf_len_m) * (1.0 - 0.25 * t);
            let w = r.range(sp.leaf_wid_m);
            leaf_k += 1;
            if !g.kept(leaf_k) {
                continue;
            }
            // Each drawn leaf stands for a full sprig cluster so woody shrubs read as
            // cohesive dense evergreen mounds rather than sparse bare twigs.
            let (lk, wk) = if rosemary { (1.68, 4.3) } else { (1.50, 2.05) };
            g.diamond(p, ld, face_up(ld), l * lk * grow.min(1.3), w * wk * grow.min(1.8), c, Part::Leaf);
        }
        if !bloom || *depth == 0 {
            continue;
        }
        let f = f.unwrap();
        // the twig's share of the plant's flowers (some twigs none).
        let here = (flowers_each + r.f()).floor() as u32;
        for _ in 0..here {
            flower_k += 1;
            if !g.kept(10_000 + flower_k) {
                continue;
            }
            let tip = pts[m];
            let axis = norm(sub(pts[m], pts[m - 1]));
            let c = vary(col, r, 0.06, 0.02);
            if rosemary {
                // two or three small two-lipped flowers in the leaf axils near the tip.
                for q in 0..r.int(f.florets) {
                    let t = 0.75 + 0.2 * r.f();
                    let i = ((t * m as f32) as usize).min(m - 1);
                    let p = lerp(pts[i], pts[i + 1], t * m as f32 - i as f32);
                    let sd = rot(ortho(axis), axis, q as f32 * 2.3 + r.f());
                    let s = r.range(f.size_m) * grow.min(1.5);
                    g.cup(madd(p, sd, 0.004), norm(add(sd, mul(axis, 0.5))), s * 0.6, 3, 0.7, c, r);
                }
            } else {
                // a panicle: a cone of tiny florets on the twig's end.
                let plen = r.range(f.size_m);
                let florets = r.int(f.florets);
                for q in 0..florets {
                    let t = q as f32 / florets as f32;
                    let p = madd(tip, axis, plen * t);
                    let rr = plen * 0.38 * (1.0 - t).sqrt();
                    let sd = rot(ortho(axis), axis, q as f32 * GOLDEN);
                    let fd = norm(add(sd, mul(axis, 0.4)));
                    let s = 0.005 * grow.min(1.8);
                    g.diamond(madd(p, sd, rr), ortho(fd), fd, s, s, vary(c, r, 0.05, 0.01), Part::Flower);
                }
            }
        }
        let _ = ti;
    }
    fit(g, from, h, spread);
}

/// One branch of a shrub: grown in segments that bend up and wander, forking
/// into laterals down to depth 2.
fn grow_branch(out: &mut Vec<(Vec<V>, u32)>, r: &mut Rng, foot: V, dir: V, len: f32, depth: u32, rosemary: bool) {
    let segs = 5;
    let mut p = foot;
    let mut d = dir;
    let mut pts = vec![p];
    let mut forks = vec![];
    for k in 0..segs {
        p = madd(p, d, len / segs as f32);
        pts.push(p);
        let up = if rosemary { 0.18 } else { 0.1 };
        d = norm(add(add(d, mul(UP, up)), [r.sym(0.25), r.sym(0.1), r.sym(0.25)]));
        if depth < 2 && k >= 1 && k + 1 < segs && r.f() < if depth == 0 { 0.75 } else { 0.55 } {
            forks.push((p, d, k));
        }
    }
    out.push((pts, depth));
    for (q, d0, k) in forks {
        let a = 0.5 + 0.5 * r.f();
        let sd = rot(ortho(d0), d0, r.f() * std::f32::consts::TAU);
        let cd = norm(add(mul(d0, a.cos()), mul(sd, a.sin())));
        let rest = len * (1.0 - k as f32 / segs as f32);
        let l = rest * (0.55 + 0.35 * r.f());
        grow_branch(out, r, q, cd, l, depth + 1, rosemary);
    }
}

/// Aeonium: fleshy stems curving up from the base, each ending in a rosette of
/// spatulate leaves set by the golden angle, the outer ones spread flat and
/// the inner ones cupped; small many-stemmed plants (haworthii) on even
/// variants, a few large rosettes (arboreum) on odd ones.
fn succulent(g: &mut Gen, sp: &Species, r: &mut Rng, variant: u32) {
    let small = variant % 2 == 0;
    let stems = if small { r.int([3.0, sp.stems[1]]) } else { r.int([sp.stems[0], 3.0]) };
    let h = r.range(sp.height_m) * if small { 0.6 } else { 1.0 };
    let base = leaf_colour(sp, r);
    let stem = lin3(sp.stem_srgb);
    let grow = g.grow_k();
    let mut leaf_k = 0;
    for k in 0..stems {
        let az = k as f32 * GOLDEN + r.sym(0.4);
        let tilt = if stems == 1 { 0.1 * r.f() } else { 0.25 + 0.5 * r.f() };
        let hh = h * (0.55 + 0.45 * r.f());
        let reach = tilt * hh;
        let pts: Vec<V> = (0..5)
            .map(|i| {
                let t = i as f32 / 4.0;
                [az.cos() * reach * t.sqrt(), hh * t, az.sin() * reach * t.sqrt()]
            })
            .collect();
        let top = pts[4];
        let rad = if small { 0.005 } else { 0.012 + 0.008 * r.f() };
        g.tube(&pts, rad, rad * 0.8, if g.level == 0 { 5 } else { 3 }, mul(stem, 0.85), stem, Part::Stem);
        let n = r.int(sp.leaves);
        let lmax = r.range(sp.leaf_len_m) * if small { 0.7 } else { 1.0 };
        let c = leaf_c(sp, r, base, 0.08, 0.03);
        let a0 = r.f() * std::f32::consts::TAU;
        for j in 0..n {
            let age = 1.0 - j as f32 / n as f32;
            let az = a0 + j as f32 * GOLDEN;
            let el = -0.15 + (1.0 - age) * 1.3;
            let d = dir_ae(az, el);
            let len = lmax * (0.35 + 0.65 * age);
            let wid = r.range(sp.leaf_wid_m) * 1.22 * (0.5 + 0.5 * age) * if small { 0.8 } else { 1.0 };
            leaf_k += 1;
            if !g.kept(leaf_k) {
                continue;
            }
            // (the leaf's tip and margins redder, as the purple forms and the sun-stressed green ones are.)
            let c1 = [c[0] * 1.25, c[1] * 0.9, c[2] * 0.95];
            g.blade(&Blade { base: madd(top, UP, 0.004), dir: d, up: face_up(d), len: len * grow.min(1.3), wid: wid * grow.min(1.3), segs: g.segs(3), shape: Shape::Spatulate, fold: 0.22, curl: 0.25 * age, twist: 0.0, notch: 0.0, c0: mul(c, 0.9), c1, part: Part::Succulent });
        }
    }
}

/// Ivy on a wall: runners climbing from roots at the base, wandering and
/// forking, a leaf on a petiole at every node held out from the wall, the
/// palmate juvenile leaves overlapping like shingles; the patch's outline an
/// irregular blob that is widest low down.
fn vine(g: &mut Gen, sp: &Species, r: &mut Rng) {
    g.flex = 0.06;
    let w = r.range(sp.spread_m);
    let h = r.range(sp.height_m);
    let base = leaf_colour(sp, r);
    let stem = lin3(sp.stem_srgb);
    let wob: Vec<f32> = (0..8).map(|_| r.f()).collect();
    let inside = |x: f32, y: f32| {
        if y < 0.0 {
            return false;
        }
        let a = ((y / h).clamp(0.0, 1.0) * 7.0) as usize;
        let half = 0.5 * w * (1.0 - 0.45 * (y / h).powf(1.5)) * (0.8 + 0.3 * wob[a]);
        x.abs() < half && y < h * (0.85 + 0.15 * wob[(a + 3) % 8])
    };
    if g.level == 2 {
        // the wall's mask: a sheet over the outline, mottled in the leaves' greens.
        let (nx, ny) = (8, 8);
        let mut idx = vec![u32::MAX; (nx + 1) * (ny + 1)];
        for j in 0..=ny {
            for i in 0..=nx {
                let x = (i as f32 / nx as f32 - 0.5) * w;
                let y = j as f32 / ny as f32 * h;
                let c = leaf_c(sp, r, base, 0.25, 0.05);
                idx[j * (nx + 1) + i] = g.vert([x, y, 0.05 + 0.03 * r.f()], [0.0, 0.25, 1.0], [0.5, 0.8], c, Part::Leaf);
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                let (x, y) = (((i as f32 + 0.5) / nx as f32 - 0.5) * w, (j as f32 + 0.5) / ny as f32 * h);
                if !inside(x, y) {
                    continue;
                }
                let a = idx[j * (nx + 1) + i];
                let b = idx[j * (nx + 1) + i + 1];
                let c = idx[(j + 1) * (nx + 1) + i];
                let d = idx[(j + 1) * (nx + 1) + i + 1];
                g.tri(a, b, c);
                g.tri(b, d, c);
            }
        }
        return;
    }
    let mut runners: Vec<Vec<V>> = vec![];
    let mut stack: Vec<(V, V)> = (0..r.int(sp.stems)).map(|_| ([r.sym(0.35 * w), 0.0, 0.01], norm([r.sym(0.4), 1.0, 0.0]))).collect();
    let step = 0.06;
    while let Some((mut p, mut d)) = stack.pop() {
        let mut pts = vec![p];
        for _ in 0..200 {
            d = norm([d[0] * 0.8 + r.sym(0.35), d[1] * 0.8 + 0.22, 0.0]);
            let q = add(p, mul(d, step));
            if !inside(q[0], q[1]) {
                break;
            }
            p = [q[0], q[1], 0.01];
            pts.push(p);
            if r.f() < 0.12 && runners.len() + stack.len() < 40 {
                let side = if r.f() < 0.5 { -1.0 } else { 1.0 };
                stack.push((p, norm([side, 0.6 + 0.4 * r.f(), 0.0])));
            }
        }
        if pts.len() > 1 {
            runners.push(pts);
        }
    }
    let length: f32 = runners.iter().map(|p| (p.len() - 1) as f32 * step).sum();
    let area = 0.6 * w * h;
    let want = (r.range(sp.leaves) * area).clamp(8.0, 460.0);
    let every = (length / want).max(0.02);
    let grow = g.grow_k();
    let mut k = 0u32;
    for pts in &runners {
        if g.level == 0 {
            // (the runner's wood every third node: it is mostly under its leaves.)
            let wood: Vec<V> = pts.iter().step_by(3).chain(pts.last()).copied().collect();
            g.tube(&wood, 0.004, 0.0025, 3, stem, mul(stem, 1.1), Part::Stem);
        }
        let mut s = 0.0;
        for i in 1..pts.len() {
            s += step;
            while s >= every {
                s -= every;
                k += 1;
                let node = pts[i];
                let pet = r.range([0.015, 0.06]);
                let up = r.range([0.15, 0.7]);
                let out = norm([r.sym(0.4), r.sym(0.3), 1.0]);
                let at = madd(node, out, pet);
                let at = [at[0], at[1], at[2].max(0.015)];
                let size = r.range(sp.leaf_len_m);
                // the blade faces out and a little up; its tip points down and aside.
                let n = norm([r.sym(0.35), up, 1.0]);
                let tipd = norm([r.sym(0.8), -1.0, 0.0]);
                let young = (pts.len() - i) < 4;
                let c = leaf_c(sp, r, base, 0.14, 0.05);
                let c = if young { [c[0] * 1.35, c[1] * 1.3, c[2] * 0.9] } else { c };
                if !g.kept(k) {
                    continue;
                }
                if g.level == 0 {
                    g.diamond(node, sub(at, node), n, pet + 0.004, 0.003, stem, Part::Stem);
                }
                let lobes = 3 + (r.f() * 2.99) as u32;
                let rr = 0.5 * size * grow.min(1.7);
                let lobe_w = 0.32 + 0.16 * r.f();
                let rf = move |a: f32| {
                    // lobes round the terminal one (angle 0 toward the tip), a cordate base.
                    let mut m: f32 = 0.0;
                    let half = (lobes / 2) as i32;
                    for l in -half..=half {
                        let c = l as f32 * 0.95;
                        let da = (((a - c + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)) - std::f32::consts::PI) / lobe_w;
                        m = m.max((-da * da).exp() * if l == 0 { 1.0 } else { 0.8 });
                    }
                    rr * (0.34 + 0.66 * m)
                };
                let rim = if g.level == 0 { 13 } else { 6 };
                g.fan(madd(at, tipd, rr * 0.25), tipd, n, rim, &rf, rr * 0.08, mul(c, 0.85), c, Part::Leaf);
            }
        }
    }
}

/// A planting bed: a unit square of coarse redwood bark mulch and organic soil,
/// scaled to span one continuous curbside strip (`[width, 1.0, len]`).
/// Its top rim sits at `RIM_Y` (+12 mm above the bed plane so it cleanly covers
/// `TreeBasin` panels without Z-fighting), its tucked perimeter skirt drops below
/// the sidewalk plane (`SKIRT_Y = -20 mm`) to seal sloped/crowned concrete with
/// zero floating gaps, and stray fallen leaves rest flush on the adjacent concrete.
fn bed(g: &mut Gen, sp: &Species, r: &mut Rng) {
    const NX: usize = 12;
    const NZ: usize = 28;
    const RIM_Y: f32 = 0.012;
    const SKIRT_Y: f32 = -0.020;
    const SKIRT_EDGE: f32 = 0.4999;
    // Aspect compensation for stray perimeter leaves (continuous beds scale ~3.5x along Z).
    const Z_COMP: f32 = 0.28;

    let h = r.range(sp.height_m).max(0.028);
    let base = lin3(BED_MULCH_SRGB[(r.next_u64() % BED_MULCH_SRGB.len() as u64) as usize]);
    let p0 = r.f() * std::f32::consts::TAU;
    let p1 = r.f() * std::f32::consts::TAU;
    let p2 = r.f() * std::f32::consts::TAU;
    let stride = NX + 1;
    let mut ys = vec![RIM_Y; stride * (NZ + 1)];
    for j in 0..=NZ {
        for i in 0..=NX {
            let (x, z) = (i as f32 / NX as f32 - 0.5, j as f32 / NZ as f32 - 0.5);
            let y = if i == 0 || i == NX || j == 0 || j == NZ {
                RIM_Y
            } else {
                let ex = ((0.5 - x.abs()) / 0.085).min(1.0);
                let ez = ((0.5 - z.abs()) / 0.026).min(1.0);
                let mound = ex.min(ez).sqrt();
                let undul = 0.84
                    + 0.16 * (x * 7.2 + z * 11.5 + p0).sin() * (z * 14.4 - x * 4.3 + p1).cos()
                    + 0.10 * (x * 14.5 - z * 22.5 + p2).sin();
                let clod = (r.f() - 0.45) * 0.010 * mound;
                RIM_Y + 0.002 + (h * mound * undul + clod).max(0.0)
            };
            ys[j * stride + i] = y;
        }
    }
    let step_x = 1.0 / NX as f32;
    let step_z = 1.0 / NZ as f32;
    let mut idx = vec![0u32; stride * (NZ + 1)];
    for j in 0..=NZ {
        for i in 0..=NX {
            let (u, v) = (i as f32 / NX as f32, j as f32 / NZ as f32);
            let (x, z) = (u - 0.5, v - 0.5);
            let ex = ((0.5 - x.abs()) / 0.09).min(1.0);
            let ez = ((0.5 - z.abs()) / 0.028).min(1.0);
            let edge_k = ex.min(ez);
            let y = ys[j * stride + i];
            let yl = ys[j * stride + i.saturating_sub(1)];
            let yr = ys[j * stride + (i + 1).min(NX)];
            let yd = ys[j.saturating_sub(1) * stride + i];
            let yu = ys[(j + 1).min(NZ) * stride + i];
            let dx = (yr - yl) / (step_x * if i == 0 || i == NX { 1.0 } else { 2.0 });
            let dz = (yu - yd) / (step_z * if j == 0 || j == NZ { 1.0 } else { 2.0 });
            let nrm = norm([-dx * 0.90 + r.sym(0.14), 1.0, -dz * 0.90 + r.sym(0.14)]);
            let pick = if r.f() < 0.42 { lin3(*r.pick(&BED_MULCH_SRGB)) } else { base };
            let edge_ao = 0.72 + 0.28 * edge_k;
            let mound_var = 0.90 + 0.20 * ((y - RIM_Y) / h.max(0.01)).clamp(0.0, 1.2);
            let c = mul(vary(pick, r, 0.22, 0.06), edge_ao * mound_var);
            idx[j * stride + i] = g.vert([x, y, z], nrm, [u, v], c, Part::Dry);
        }
    }
    let half_x = NX / 2;
    let half_z = NZ / 2;
    for j in 0..NZ {
        for i in 0..NX {
            let a = idx[j * stride + i];
            let b = idx[j * stride + i + 1];
            let c = idx[(j + 1) * stride + i];
            let d = idx[(j + 1) * stride + i + 1];
            if (i < half_x) == (j < half_z) {
                g.tri(a, c, d);
                g.tri(a, d, b);
            } else {
                g.tri(a, c, b);
                g.tri(b, c, d);
            }
        }
    }
    // Tucked outer mulch skirt sealing all 4 sides down into the sidewalk plane
    // (`|x|, |z| <= 0.4999` keeps `a.ed >= 0.0` so `pr_bed_mulch` shades it as dark rim mulch).
    let skirt_col = mul(base, 0.58);
    let mut emit_skirt = |pts: &[(f32, f32, f32, f32)], out_n: [f32; 3]| {
        let mut prev: Option<(u32, u32)> = None;
        for &(x, z, u, v) in pts {
            let t = g.vert([x, RIM_Y, z], out_n, [u, v], mul(skirt_col, 1.08), Part::Dry);
            let b = g.vert([x, SKIRT_Y, z], out_n, [u, v], mul(skirt_col, 0.72), Part::Dry);
            if let Some((pt, pb)) = prev {
                g.tri(pt, t, pb);
                g.tri(t, b, pb);
            }
            prev = Some((t, b));
        }
    };
    let east: Vec<_> = (0..=NZ).map(|j| { let v = j as f32 / NZ as f32; (SKIRT_EDGE, (v - 0.5) * (2.0 * SKIRT_EDGE), 1.0, v) }).collect();
    emit_skirt(&east, norm([0.75, 0.66, 0.0]));
    let west: Vec<_> = (0..=NZ).rev().map(|j| { let v = j as f32 / NZ as f32; (-SKIRT_EDGE, (v - 0.5) * (2.0 * SKIRT_EDGE), 0.0, v) }).collect();
    emit_skirt(&west, norm([-0.75, 0.66, 0.0]));
    let north: Vec<_> = (0..=NX).rev().map(|i| { let u = i as f32 / NX as f32; ((u - 0.5) * (2.0 * SKIRT_EDGE), SKIRT_EDGE, u, 1.0) }).collect();
    emit_skirt(&north, norm([0.0, 0.66, 0.75]));
    let south: Vec<_> = (0..=NX).map(|i| { let u = i as f32 / NX as f32; ((u - 0.5) * (2.0 * SKIRT_EDGE), -SKIRT_EDGE, u, 0.0) }).collect();
    emit_skirt(&south, norm([0.0, 0.66, -0.75]));

    // Stray fallen dry leaves & shredded redwood bark chips scattered 2.0-12.5 cm
    // along the long concrete/curb rims (clearing the 15 cm curb face) and spilling
    // naturally up to ~34 cm past the short ±Z ends around adjacent lamp & sign pole
    // collars, compressed in local Z (`Z_COMP`) so pieces stay unstretched physical
    // 1.2-4.0 cm leaves & bark chips along continuous 2.4-5.5 m beds and tree cutouts.
    const STRAY_LEAF_SRGB: [[u8; 3]; 6] = [
        [176, 138, 92],
        [158, 116, 74],
        [136, 94, 58],
        [192, 156, 106],
        [120, 84, 54],
        [164, 126, 82],
    ];
    let n_stray = 156 + (r.next_u64() % 17) as usize;
    for k in 0..n_stray {
        // ~58% along the two long ±X curb/sidewalk rims, ~42% spilling around the two short ±Z pole-collar ends.
        let side = match k % 12 {
            0 | 2 | 4 | 6 => 0,
            1 | 3 | 5 => 1,
            7 | 9 | 11 => 2,
            _ => 3,
        };
        let along = (r.f() - 0.5) * 0.98;
        let kind_u = r.f();
        let is_leaf = kind_u < 0.55;
        let is_twig = !is_leaf && kind_u > 0.88;
        let len = if is_leaf {
            0.020 + r.f() * 0.020
        } else if is_twig {
            0.022 + r.f() * 0.018
        } else {
            0.011 + r.f() * 0.014
        };
        let wid = len * if is_leaf {
            0.44 + r.f() * 0.26
        } else if is_twig {
            0.16 + r.f() * 0.12
        } else {
            0.50 + r.f() * 0.36
        };
        let rad = len.max(wid);
        let (cx, cz) = match side {
            0 => {
                // Keep ±X within ~11.8% so street-side spill rests safely on top of the 15 cm concrete curb.
                let out_m = 0.020 + r.f() * r.f() * 0.098;
                ((0.5 + out_m).max(0.5 + rad + 0.004), along)
            }
            1 => {
                let out_m = 0.020 + r.f() * r.f() * 0.098;
                ((-0.5 - out_m).min(-0.5 - rad - 0.004), along)
            }
            2 => {
                // Concentrate densely within 2.5-15 cm of bed end, tapering organically out to ~34 cm around pole bases.
                let u = r.f();
                let out_m = 0.024 + u * u * 0.315;
                let spread_x = (r.f() - 0.5) * (0.98 + 0.16 * u);
                (spread_x.clamp(-0.57, 0.57), (0.5 + out_m * Z_COMP).max(0.5 + rad * Z_COMP + 0.002))
            }
            _ => {
                let u = r.f();
                let out_m = 0.024 + u * u * 0.315;
                let spread_x = (r.f() - 0.5) * (0.98 + 0.16 * u);
                (spread_x.clamp(-0.57, 0.57), (-0.5 - out_m * Z_COMP).min(-0.5 - rad * Z_COMP - 0.002))
            }
        };
        let ang = r.f() * std::f32::consts::TAU;
        let (ca, sa) = (ang.cos(), ang.sin());
        let ux = ca * len;
        let uz = sa * len * Z_COMP;
        let vx = -sa * wid;
        let vz = ca * wid * Z_COMP;
        // Sits cleanly at +2.0..4.0 mm above the bed reference plane so dry leaves & bark chips
        // read crisply on adjacent sidewalk concrete without Z-fighting.
        let y0 = 0.0020 + r.f() * 0.0020;
        let arch = if is_leaf {
            0.0026 + r.f() * 0.0020
        } else if is_twig {
            0.0018 + r.f() * 0.0014
        } else {
            0.0016 + r.f() * 0.0014
        };
        let col = if is_leaf {
            lin3(*r.pick(&STRAY_LEAF_SRGB))
        } else {
            lin3(*r.pick(&BED_MULCH_SRGB))
        };
        let col = vary(col, r, 0.18, 0.06);
        let tilt = norm([r.sym(0.32), 1.0, r.sym(0.32)]);
        let v0 = g.vert([cx - ux, y0 + arch * 0.45, cz - uz], tilt, [0.0, 0.5], col, Part::Dry);
        let v1 = g.vert([cx + vx, y0, cz + vz], tilt, [0.5, 0.0], mul(col, 0.86), Part::Dry);
        let v2 = g.vert([cx + ux, y0 + arch, cz + uz], tilt, [1.0, 0.5], mul(col, 1.08), Part::Dry);
        let v3 = g.vert([cx - vx, y0, cz - vz], tilt, [0.5, 1.0], mul(col, 0.86), Part::Dry);
        // Upward (+Y) front-face winding: (v1 - v0) x (v3 - v0) = +Y.
        g.tri(v0, v1, v3);
        g.tri(v1, v2, v3);
    }
}

/// A side-view (x, y) and top-view (x, z) occupancy grid of a mesh, `n` x `n`
/// each over the mesh's own box: the silhouette the variants are told apart by.
pub fn silhouette(m: &PlantMesh, n: usize) -> Vec<bool> {
    let (mn, mx) = m.bounds();
    let mut grid = vec![false; 2 * n * n];
    let ex = |a: usize| (mx[a] - mn[a]).max(1e-4);
    let cell = |v: f32, a: usize| (((v - mn[a]) / ex(a)) * n as f32).floor().clamp(0.0, n as f32 - 1.0) as usize;
    for t in m.i.chunks_exact(3) {
        let p = [m.v[t[0] as usize].pos, m.v[t[1] as usize].pos, m.v[t[2] as usize].pos];
        // a triangle marks the cells its corners and centroid fall in (meshes are fine-grained).
        let c = mul(add(add(p[0], p[1]), p[2]), 1.0 / 3.0);
        for q in [p[0], p[1], p[2], c] {
            grid[cell(q[1], 1) * n + cell(q[0], 0)] = true;
            grid[n * n + cell(q[2], 2) * n + cell(q[0], 0)] = true;
        }
    }
    grid
}

#[cfg(test)]
mod tests {
    use super::super::species::table;
    use super::*;

    #[test]
    fn every_variant_grows_within_its_budget_and_size() {
        for sp in table() {
            for v in 0..sp.variants {
                for l in 0..levels(sp.form) {
                    let m = grow(sp, v, l);
                    assert!(m.triangles() > 0, "{} v{v} l{l}: empty", sp.id);
                    let cap = match sp.form {
                        Form::Vine => [8500, 2400, 300][l as usize],
                        Form::Mound | Form::Spikes | Form::Upright | Form::Strap | Form::Succulent => [6500, 2400, 0][l as usize],
                        _ => [1800, 700, 0][l as usize],
                    };
                    assert!(m.triangles() <= cap, "{} v{v} l{l}: {} triangles over {cap}", sp.id, m.triangles());
                    for p in &m.v {
                        assert!(p.pos.iter().all(|c| c.is_finite()) && p.normal.iter().all(|c| c.is_finite()), "{} v{v}: a vertex not finite", sp.id);
                    }
                    let (mn, mx) = m.bounds();
                    if sp.form != Form::Vine && sp.form != Form::Bed {
                        let tall = sp.height_m[1] + sp.flower.as_ref().map_or(0.0, |f| f.scape_m[1] + f.size_m[1]) + 0.05;
                        assert!(mx[1] <= tall * 1.25 && mn[1] >= -0.05, "{} v{v} l{l}: y {}..{} (tallest {tall})", sp.id, mn[1], mx[1]);
                    }
                    if sp.form == Form::Vine {
                        assert!(mn[2] >= 0.0, "{} v{v}: a leaf behind the wall ({})", sp.id, mn[2]);
                    }
                }
            }
        }
    }

    #[test]
    fn the_same_variant_grows_the_same_mesh() {
        let sp = &table()[0];
        let (a, b) = (grow(sp, 3, 0), grow(sp, 3, 0));
        assert_eq!(a.i, b.i);
        assert!(a.v.iter().zip(b.v.iter()).all(|(p, q)| p.pos == q.pos));
    }

    #[test]
    fn variants_of_a_species_differ_in_silhouette() {
        // every pair of a species' variants differs in at least 6 % of its
        // side- and top-view occupancy cells (24 x 24 each), so no two are copies.
        // (a planting bed is a soil square scaled to its strip: its variants differ in colour only.)
        for sp in table().iter().filter(|s| s.form != Form::Bed) {
            let sils: Vec<Vec<bool>> = (0..sp.variants).map(|v| silhouette(&grow(sp, v, 0), 24)).collect();
            for a in 0..sils.len() {
                for b in a + 1..sils.len() {
                    let diff = sils[a].iter().zip(sils[b].iter()).filter(|(x, y)| x != y).count();
                    let share = diff as f32 / sils[a].len() as f32;
                    assert!(share >= 0.06, "{}: variants {a} and {b} differ in only {:.1} % of their silhouette", sp.id, share * 100.0);
                }
            }
        }
    }

    #[test]
    fn flowering_variants_carry_flowers_and_the_rest_none() {
        for sp in table().iter().filter(|s| s.flowers()) {
            for v in 0..sp.variants {
                let m = grow(sp, v, 0);
                let petals = m.v.iter().filter(|p| p.part == Part::Flower).count();
                if v < sp.bloom_pool() {
                    assert!(petals > 0, "{} v{v}: in the bloom pool without a flower", sp.id);
                } else {
                    assert_eq!(petals, 0, "{} v{v}: out of the bloom pool with flowers", sp.id);
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn print_pool_stats() {
        for sp in table() {
            let t: Vec<String> = (0..levels(sp.form)).map(|l| {
                let n: Vec<usize> = (0..sp.variants).map(|v| grow(sp, v, l).triangles()).collect();
                format!("l{l} {}..{} (mean {})", n.iter().min().unwrap(), n.iter().max().unwrap(), n.iter().sum::<usize>() / n.len())
            }).collect();
            let (mn, mx) = grow(sp, 0, 0).bounds();
            eprintln!("{:<11} {:?} {}  box {:.2}x{:.2}x{:.2}", sp.id, sp.form, t.join(", "), mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
        }
    }

    /// (`EO_GP_PLY=<dir> cargo test -p eo-props --release -- --ignored export_pool_ply`) every
    /// species' first variants as PLY meshes with vertex colours (sRGB), for a contact sheet.
    #[test]
    #[ignore]
    fn export_pool_ply() {
        let Ok(dir) = std::env::var("EO_GP_PLY") else { return };
        let enc = |l: f32| {
            let l = l.clamp(0.0, 1.0);
            ((if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }) * 255.0).round() as u8
        };
        for sp in table() {
            for v in 0..sp.variants.min(12) {
                for l in 0..levels(sp.form) {
                    let m = grow(sp, v, l);
                    let mut out = format!("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n", m.v.len(), m.triangles());
                    for p in &m.v {
                        // (Blender is Z up: our Y up goes to its Z, our Z to its -Y.)
                        out += &format!("{} {} {} {} {} {}\n", p.pos[0], -p.pos[2], p.pos[1], enc(p.colour[0]), enc(p.colour[1]), enc(p.colour[2]));
                    }
                    for t in m.i.chunks_exact(3) {
                        out += &format!("3 {} {} {}\n", t[0], t[1], t[2]);
                    }
                    std::fs::write(format!("{dir}/{}-v{v:02}-l{l}.ply", sp.id), out).unwrap();
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn print_part_areas() {
        for sp in table() {
            let m = grow(sp, 0, 0);
            let mut area = std::collections::BTreeMap::new();
            let mut degen = std::collections::BTreeMap::new();
            for t in m.i.chunks_exact(3) {
                let p = [m.v[t[0] as usize].pos, m.v[t[1] as usize].pos, m.v[t[2] as usize].pos];
                let a = 0.5 * dot(cross(sub(p[1], p[0]), sub(p[2], p[0])), cross(sub(p[1], p[0]), sub(p[2], p[0]))).sqrt();
                let part = format!("{:?}", m.v[t[0] as usize].part);
                *area.entry(part.clone()).or_insert(0.0f32) += a;
                if a < 1e-9 { *degen.entry(part).or_insert(0) += 1; }
            }
            eprintln!("{:<11} area {:?} degenerate {:?}", sp.id, area, degen);
        }
    }
}
