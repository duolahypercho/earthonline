//! The skeleton: a species' crown envelope, its trunk (or stems), its branch
//! hierarchy and the places its leaf-cluster cards stand, grown from a seed.
//!
//! The crown is a solid of revolution with a lobed outline: between its base
//! (`crown_base` of the height) and the top, its horizontal radius follows a
//! superellipse profile (`widest`, `bottom_p`, `top_p`), and round its axis
//! it swells and narrows in a few broad lobes (a variant's own phase), so no
//! two variants have the same outline. Limbs grow from the trunk (by the
//! species' habit) until they reach the crown's inner zone, branches off them
//! to its edge, twigs a little past it; each step turns up by the limb's
//! phototropism and a little at random. Every branch records its parent and
//! the share of the parent's length it leaves at (`Branch::parent`,
//! `Branch::junction`: the joints a branch collar or a wind pivot needs). The
//! cards are placed on the wood by `foliage::place_cards` (the same seed
//! stream, after the wood).

use super::foliage::{Card, place_cards};
use super::hero::{ArborSpecies, Habit};

pub(crate) type V3 = [f64; 3];

pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub(crate) fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub(crate) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub(crate) fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub(crate) fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-12 { mul(a, 1.0 / l) } else { [0.0, 1.0, 0.0] }
}
/// Rodrigues: `v` turned by `angle` about the unit `axis`.
pub(crate) fn rotate(v: V3, axis: V3, angle: f64) -> V3 {
    let (s, c) = angle.sin_cos();
    add(add(mul(v, c), mul(cross(axis, v), s)), mul(axis, dot(axis, v) * (1.0 - c)))
}
/// A unit vector perpendicular to the unit `d`.
pub(crate) fn perpendicular(d: V3) -> V3 {
    let a = if d[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    norm(cross(d, a))
}

pub(crate) const UP: V3 = [0.0, 1.0, 0.0];
/// How far down the crown's lower curve its flat base is cut (1: to a point).
const BASE_CUT: f64 = 0.92;

/// splitmix64: a small deterministic generator (the same tree on every machine).
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub(crate) fn f(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub(crate) fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f()
    }
    pub(crate) fn int(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.f() * (hi - lo + 1) as f64).floor().min((hi - lo) as f64) as u32
    }
}

/// FNV-1a of a string (seeds).
pub(crate) fn hash(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The crown's outline.
#[derive(Clone, Debug)]
pub(crate) struct Envelope {
    pub y0: f64,
    pub y1: f64,
    pub radius: f64,
    pub widest: f64,
    pub bottom_p: f64,
    pub top_p: f64,
    /// Broad lobes round the axis: amplitude, count, phase; and the axis's offset (x, z).
    pub lobe: f64,
    pub lobes: f64,
    pub phase: f64,
    pub offset: [f64; 2],
}

impl Envelope {
    /// The profile (0..1 of the radius) at t (0 the crown's base, 1 its top).
    pub fn profile(&self, t: f64) -> f64 {
        if !(0.0..=1.0).contains(&t) {
            return 0.0;
        }
        // the base is cut flat (a street tree is crown-raised over the walk): its outline there
        // is `BASE_CUT` of the way down its lower curve, not a point
        let (u, p) = if t < self.widest { (BASE_CUT * (self.widest - t) / self.widest.max(1e-6), self.bottom_p) } else { ((t - self.widest) / (1.0 - self.widest).max(1e-6), self.top_p) };
        (1.0 - u.min(1.0).powf(p)).max(0.0).powf(1.0 / p)
    }
    pub fn t_of(&self, y: f64) -> f64 {
        (y - self.y0) / (self.y1 - self.y0).max(1e-6)
    }
    /// The crown's horizontal radius at height y toward azimuth `az`.
    pub fn radius_at(&self, y: f64, az: f64) -> f64 {
        self.radius * self.profile(self.t_of(y)) * (1.0 + self.lobe * (self.lobes * az + self.phase).cos())
    }
    /// The normalised radius of a point: 0 on the axis, 1 on the outline; past the crown's
    /// top or under its base, the distance out of it in crown radii, plus 1.
    pub fn rho(&self, p: V3) -> f64 {
        let dx = p[0] - self.offset[0];
        let dz = p[2] - self.offset[1];
        let d = dx.hypot(dz);
        let t = self.t_of(p[1]);
        if t > 1.0 {
            return 1.0 + (p[1] - self.y1) / self.radius.max(1e-6) + d / self.radius.max(1e-6);
        }
        if t < 0.0 {
            return 1.0 + (self.y0 - p[1]) / self.radius.max(1e-6);
        }
        let r = self.radius_at(p[1], dz.atan2(dx));
        if r <= 1e-6 { 1.0 + d / self.radius.max(1e-6) } else { d / r }
    }
    /// `rho` for a growing branch: under the crown's base, the horizontal distance over the
    /// base's own radius (a limb from a low fork grows up into the crown, not out of it).
    pub fn rho_grow(&self, p: V3) -> f64 {
        if p[1] >= self.y0 {
            return self.rho(p);
        }
        let d = (p[0] - self.offset[0]).hypot(p[2] - self.offset[1]);
        d / (self.radius * self.profile(0.0)).max(0.05)
    }
    /// The crown's outward direction at a point (its ellipsoid's normal: the axis's
    /// horizontal offset over the radius, the height's over half the crown's height).
    pub fn outward(&self, p: V3) -> V3 {
        let hy = 0.5 * (self.y1 - self.y0);
        let yc = self.y0 + hy;
        let r = self.radius.max(1e-6);
        norm([(p[0] - self.offset[0]) / (r * r), (p[1] - yc) / (hy * hy).max(1e-6), (p[2] - self.offset[1]) / (r * r)])
    }
}

/// One branch as a polyline with a radius at each point; `level` 0 a trunk or leader,
/// 1 a scaffold limb (or a pollard's limb), 2 a branch (or a pollard's shoot), 3 a twig.
#[derive(Clone, Debug)]
pub(crate) struct Branch {
    pub pts: Vec<V3>,
    pub radii: Vec<f64>,
    pub level: u8,
    /// A trunk from the ground: its first points take the root flare.
    pub root: bool,
    /// The branch it grows from (None: a trunk), and the share of that branch's length its
    /// base stands at (0..1; 0 for a trunk): the joints a branch collar or a wind pivot reads.
    #[allow(dead_code)] // (read by the trunk's collars, W1-TRUNK, and the wind's pivots, W2)
    pub parent: Option<usize>,
    #[allow(dead_code)]
    pub junction: f64,
}

impl Branch {
    pub fn length(&self) -> f64 {
        self.pts.windows(2).map(|w| len(sub(w[1], w[0]))).sum()
    }
    /// Point, direction and radius at arc length share `f` (0..1).
    pub fn at(&self, f: f64) -> (V3, V3, f64) {
        let total = self.length().max(1e-9);
        let want = f.clamp(0.0, 1.0) * total;
        let mut s = 0.0;
        for i in 0..self.pts.len() - 1 {
            let seg = len(sub(self.pts[i + 1], self.pts[i]));
            if s + seg >= want || i + 2 == self.pts.len() {
                let u = if seg > 1e-12 { ((want - s) / seg).clamp(0.0, 1.0) } else { 0.0 };
                let p = add(self.pts[i], mul(sub(self.pts[i + 1], self.pts[i]), u));
                let r = self.radii[i] + (self.radii[i + 1] - self.radii[i]) * u;
                return (p, norm(sub(self.pts[i + 1], self.pts[i])), r);
            }
            s += seg;
        }
        (self.pts[0], UP, self.radii[0])
    }
}

pub(crate) struct Skeleton {
    pub branches: Vec<Branch>,
    pub cards: Vec<Card>,
    pub env: Envelope,
    /// The variant's own leaf and bark tints (multipliers about 1: no two crowns one green).
    pub leaf_tint: [f64; 3],
    pub bark_tint: f64,
    /// (`--arbor2`) The crown's light from its own leaves (`crown_bake::from_leaves`), not the
    /// ellipsoid's heuristic.
    pub leaf_light: bool,
    /// (`--arbor2`) Each card's shoot: the branch and the point on it the card hangs by (in the
    /// cards' order), so a level can hang it on the wood it draws (`mesh::rehome`); empty for
    /// the base's trees.
    pub card_on: Vec<(u32, u32)>,
}

/// Steps of a growing branch (m) per level.
const STEP: [f64; 4] = [0.5, 0.35, 0.25, 0.15];
/// How far into the crown each level grows (normalised radius at which it stops).
const STOP_RHO: [f64; 4] = [9.0, 0.82, 0.97, 1.04];
/// Breast height (m), where a trunk's diameter is given.
const BREAST_M: f64 = 1.37;
/// How deep a trunk runs under its foot (m): it stands in the sidewalk on any grade.
pub(crate) const ROOT_DEPTH_M: f64 = 0.35;

pub(super) struct Grower<'a> {
    pub(super) sp: &'a ArborSpecies,
    pub(super) rng: Rng,
    pub(super) env: Envelope,
    pub(super) branches: Vec<Branch>,
}

impl Grower<'_> {
    /// Grow a branch from `start` along `dir`: each step turns up by `up_rate` per metre and a
    /// little at random, until the crown's `STOP_RHO` for its level, the top, or `max_len`.
    /// `from`: the branch it leaves and the share of its length there.
    #[allow(clippy::too_many_arguments)]
    fn grow(&mut self, from: (usize, f64), start: V3, dir: V3, r0: f64, r_tip: f64, level: u8, max_len: f64, up_rate: f64) -> usize {
        let step = STEP[level as usize];
        let stop = STOP_RHO[level as usize];
        let mut pts = vec![start];
        let mut d = norm(dir);
        let mut p = start;
        let mut s = 0.0;
        let wobble = 0.18;
        while s < max_len {
            let n = perpendicular(d);
            let jitter = rotate(n, d, self.rng.range(0.0, std::f64::consts::TAU));
            d = norm(add(add(d, mul(UP, up_rate * step)), mul(jitter, wobble * step)));
            let q = add(p, mul(d, step.min(max_len - s).max(0.02)));
            if q[1] > self.env.y1 * 1.01 || (level > 0 && self.env.rho_grow(q) > stop && s > step * 0.99) {
                break;
            }
            p = q;
            s += step;
            pts.push(p);
        }
        if pts.len() < 2 {
            pts.push(add(start, mul(norm(dir), step * 0.5)));
        }
        let n = pts.len();
        let radii = (0..n).map(|i| r0 + (r_tip - r0) * (i as f64 / (n - 1) as f64)).collect();
        self.branches.push(Branch { pts, radii, level, root: false, parent: Some(from.0), junction: from.1 });
        self.branches.len() - 1
    }

    /// Children off branch `b` from share `from` of its length, `per_m` a metre, at `angle`
    /// (degrees) off it, each a phyllotaxis turn round it from the last.
    fn children(&mut self, b: usize, from: f64, per_m: f64, angle: f64, level: u8, max_len: f64, r_ratio: f64, up_rate: f64) {
        if per_m <= 0.0 {
            return;
        }
        let total = self.branches[b].length();
        let count = (total * (1.0 - from) * per_m).round() as usize;
        let mut az = self.rng.range(0.0, std::f64::consts::TAU);
        for k in 0..count {
            let f = from + (1.0 - from) * (k as f64 + 0.5 + self.rng.range(-0.3, 0.3)) / count as f64;
            let (p, d, r) = self.branches[b].at(f);
            if self.env.rho(p) > STOP_RHO[level as usize] {
                continue;
            }
            az += 137.5f64.to_radians();
            let side = rotate(perpendicular(d), d, az);
            let mut cd = rotate(d, norm(cross(d, side)), angle.to_radians() * self.rng.range(0.8, 1.2));
            // a child heads out of the crown and not down into it
            let out = self.env.outward(p);
            cd = norm(add(cd, mul(out, 0.35)));
            if cd[1] < -0.3 {
                cd = norm([cd[0], -0.3, cd[2]]);
            }
            let len_max = max_len.min((1.0 - f) * total * 0.9 + 0.4);
            let rc = (r * r_ratio).max(0.006);
            self.grow((b, f), p, cd, rc, (rc * 0.35).max(0.004), level, len_max, up_rate);
        }
    }

    /// A trunk from the ground to `top`, leaning, gently sinuous, its radius from breast
    /// height (`r_bh`) to `r_top`; the first points close together over the flare.
    fn trunk(&mut self, base: V3, lean: V3, sweep: f64, top: f64, r_bh: f64, r_top: f64) -> usize {
        let mut ys = vec![-ROOT_DEPTH_M, 0.0, 0.06, 0.15, 0.28, 0.45, 0.7, 1.0, BREAST_M];
        let mut y = BREAST_M;
        while y + 0.55 < top {
            y += 0.55;
            ys.push(y);
        }
        ys.push(top);
        let phase = self.rng.range(0.0, std::f64::consts::TAU);
        let wave = self.rng.range(0.03, 0.08);
        let pts: Vec<V3> = ys
            .iter()
            .map(|&y| {
                let h = y.max(0.0);
                let sway = (h * 0.7 + phase).sin() * wave * (h / top.max(1.0)).min(1.0);
                // the lean grows up the trunk (a sweep: the stem bowed toward the light)
                let bow = 1.0 + sweep * h / top.max(1.0);
                [base[0] + lean[0] * h * bow + sway * lean[2].signum(), y, base[2] + lean[2] * h * bow + sway * 0.6]
            })
            .collect();
        let radii = ys
            .iter()
            .map(|&y| {
                if y <= BREAST_M {
                    r_bh * (1.0 + 0.06 * (BREAST_M - y.max(0.0)) / BREAST_M)
                } else {
                    let f = (y - BREAST_M) / (top - BREAST_M).max(1e-6);
                    r_bh + (r_top - r_bh) * f
                }
            })
            .collect();
        self.branches.push(Branch { pts, radii, level: 0, root: true, parent: None, junction: 0.0 });
        self.branches.len() - 1
    }
}

/// Grow a species' variant (its own seed: every variant its own tree). `card_m`: the species'
/// card (w, h) at size 1.
///
/// What a variant draws within the species' habit: its height (+-8 %), spread (+-12 %) and crown
/// base (+-8 %); its outline's widest point (+-0.06), exponents (+-10 %), lobes (two to four, of
/// 6-18 % of the radius, at their own phase) and offset off the trunk (+-6 % of the crown); its
/// trunk's lean (to 4 degrees, 1.5 to 8 for a multi-stem) and sweep; its trunk's slenderness
/// (`hero::slenderness`); its stem count (one of the
/// species' cited forms); its limbs' count and angles (in the species' ranges); one to three
/// gaps in its foliage; its leaves' and bark's tints (+-7 %, +-6 %).
pub(crate) fn grow(sp: &ArborSpecies, variant: usize, card_m: [f64; 2]) -> Skeleton {
    let mut rng = Rng::new(hash(&format!("arbor-v1:{}:{variant}", sp.key)));
    let h = sp.height_m * rng.range(0.92, 1.08);
    // the cards stand out of the wood by about half their height: the wood's envelope is that
    // much inside the crown the leaves draw
    let reach = 0.55 * card_m[1];
    let env = Envelope {
        y0: sp.crown_base * h * rng.range(0.92, 1.08),
        y1: h - 0.6 * reach,
        radius: (0.5 * sp.crown_m * rng.range(0.88, 1.12) - reach).max(0.3 * sp.crown_m),
        widest: (sp.widest + rng.range(-0.06, 0.06)).clamp(0.15, 0.8),
        bottom_p: sp.bottom_p * rng.range(0.9, 1.1),
        top_p: sp.top_p * rng.range(0.9, 1.1),
        lobe: rng.range(0.06, 0.18),
        lobes: rng.int(2, 4) as f64,
        phase: rng.range(0.0, std::f64::consts::TAU),
        offset: [rng.range(-0.06, 0.06) * sp.crown_m, rng.range(-0.06, 0.06) * sp.crown_m],
    };
    let leaf_tint = {
        let v = rng.range(0.93, 1.07);
        [v * rng.range(0.97, 1.03), v, v * rng.range(0.96, 1.04)]
    };
    let bark_tint = rng.range(0.94, 1.06);
    let mut g = Grower { sp, rng, env, branches: vec![] };
    // the trunk at its own slenderness (a street's trees of one species stand on trunks of 7 to
    // 15 in under crowns of one size)
    let r_bh = 0.5 * h * super::trunk_params::slenderness(sp.taxon, variant);
    let stems = sp.stems[g.rng.int(0, 2) as usize].max(1);
    let fork_y = sp.fork * h * g.rng.range(0.9, 1.1);
    let mut trunks = vec![];
    let lean_az = g.rng.range(0.0, std::f64::consts::TAU);
    let sweep = g.rng.range(0.0, 0.8);
    for s in 0..stems {
        let az = lean_az + std::f64::consts::TAU * s as f64 / stems as f64 + g.rng.range(-0.3, 0.3);
        let (tilt, off) = if stems == 1 { (g.rng.range(0.0, 0.07), 0.0) } else { (g.rng.range(0.03, 0.14), r_bh * 0.55) };
        let lean = [az.cos() * tilt, 0.0, az.sin() * tilt];
        let base = [az.cos() * off, 0.0, az.sin() * off];
        let r = r_bh / (stems as f64).sqrt() * if stems > 1 { 1.1 } else { 1.0 };
        let top = match sp.habit {
            Habit::Leader { .. } => h * 0.95,
            _ => fork_y,
        };
        let r_top = match sp.habit {
            Habit::Leader { .. } => 0.035,
            _ => r * 0.72,
        };
        trunks.push(g.trunk(base, lean, sweep, top, r, r_top));
    }
    match sp.habit {
        Habit::Pollard => {
            // limbs from the trunk's top to their knuckles, a fist of shoots on each
            let t = trunks[0];
            let (top, _, r_top) = g.branches[t].at(1.0);
            let n = g.rng.int(sp.limbs.0, sp.limbs.1);
            let az0 = g.rng.range(0.0, std::f64::consts::TAU);
            for k in 0..n {
                let az = az0 + std::f64::consts::TAU * (k as f64 + g.rng.range(-0.2, 0.2)) / n as f64;
                let rise = g.rng.range(sp.limb_rise_deg.0, sp.limb_rise_deg.1).to_radians();
                let dir = [rise.sin() * az.cos(), rise.cos(), rise.sin() * az.sin()];
                let knuckle_y = h * g.rng.range(0.46, 0.56);
                let length = ((knuckle_y - top[1]) / rise.cos().max(0.3)).max(0.6);
                let r_limb = r_top * g.rng.range(0.5, 0.62);
                let li = g.grow((t, 1.0), top, dir, r_limb, r_limb * 0.8, 1, length, sp.limb_up);
                // the knuckle: a swelling where the shoots are cut back to every few years
                let (kp, kd, kr) = g.branches[li].at(1.0);
                g.branches.push(Branch { pts: vec![kp, add(kp, mul(kd, 0.1)), add(kp, mul(kd, 0.22))], radii: vec![kr * 1.25, kr * 1.55, kr * 0.7], level: 1, root: false, parent: Some(li), junction: 1.0 });
                let knuckle = g.branches.len() - 1;
                let shoots = g.rng.int(12, 18);
                let out = norm([dir[0], 0.0, dir[2]]);
                for _ in 0..shoots {
                    // a summer's shoots: the upper ones up, the outer ones arching out and over
                    // under their leaves' weight
                    let a = g.rng.range(4.0, 100.0).to_radians();
                    let saz = g.rng.range(-1.6, 1.6);
                    let o = rotate(out, UP, saz);
                    let sd = norm(add(mul(UP, a.cos()), mul(o, a.sin())));
                    let start = add(kp, mul(kd, 0.16));
                    let droop = if a > 50f64.to_radians() { -0.12 } else { 0.04 };
                    // (the shoots leave the knuckle 0.16 m up its 0.22 m)
                    g.grow((knuckle, 0.16 / 0.22), start, sd, 0.024, 0.008, 2, g.sp.height_m * 0.3, droop);
                }
            }
        }
        Habit::Fork => {
            let per_stem = (g.rng.int(sp.limbs.0, sp.limbs.1) as f64 / stems as f64).ceil().max(2.0) as u32;
            for &t in &trunks {
                let (top, td, r_top) = g.branches[t].at(1.0);
                let az0 = g.rng.range(0.0, std::f64::consts::TAU);
                let stem_out = norm([td[0], 0.0, td[2]]);
                for k in 0..per_stem {
                    let mut az = az0 + std::f64::consts::TAU * (k as f64 + g.rng.range(-0.25, 0.25)) / per_stem as f64;
                    if stems > 1 {
                        // a stem's limbs lean its own way out of the shared crown
                        let s_az = stem_out[2].atan2(stem_out[0]);
                        az = s_az + (az - s_az).sin().atan2((az - s_az).cos()) * 0.85;
                    }
                    let rise = g.rng.range(sp.limb_rise_deg.0, sp.limb_rise_deg.1).to_radians();
                    let dir = [rise.sin() * az.cos(), rise.cos(), rise.sin() * az.sin()];
                    let r_limb = r_top / (per_stem as f64).sqrt() * 1.15;
                    let li = g.grow((t, 1.0), top, dir, r_limb, r_limb * 0.3, 1, h, sp.limb_up);
                    g.children(li, 0.2, sp.branch_per_m, sp.branch_angle_deg, 2, h * 0.45, 0.5, sp.limb_up * 0.6);
                }
            }
        }
        Habit::Leader { whorl } => {
            let t = trunks[0];
            let n = g.rng.int(sp.limbs.0, sp.limbs.1);
            let tiers = (n / whorl.max(1)).max(1);
            let y_lo = fork_y;
            let y_hi = h * 0.86;
            let mut az = g.rng.range(0.0, std::f64::consts::TAU);
            for tier in 0..tiers {
                let f = tier as f64 / tiers as f64;
                let y = y_lo + (y_hi - y_lo) * f;
                let share = (y - g.branches[t].pts[0][1]) / (g.branches[t].pts.last().unwrap()[1] - g.branches[t].pts[0][1]).max(1e-6);
                let (p, _, r) = g.branches[t].at(share);
                for _ in 0..whorl.max(1) {
                    az += if whorl > 1 { std::f64::consts::TAU / whorl as f64 } else { 137.5f64.to_radians() };
                    let a = az + g.rng.range(-0.2, 0.2);
                    // limbs higher on the leader rise steeper and stay shorter (the crown's taper)
                    let rise = (g.rng.range(sp.limb_rise_deg.0, sp.limb_rise_deg.1) * (1.0 - 0.35 * f)).to_radians();
                    let dir = [rise.sin() * a.cos(), rise.cos(), rise.sin() * a.sin()];
                    let r_limb = (r * 0.55).max(0.02);
                    let li = g.grow((t, share), p, dir, r_limb, r_limb * 0.3, 1, h, sp.limb_up);
                    g.children(li, 0.25, sp.branch_per_m, sp.branch_angle_deg, 2, h * 0.35, 0.55, sp.limb_up * 0.6);
                }
                if whorl > 1 {
                    az += 0.6;
                }
            }
            // the leader's own top: a few short branches to close the crown
            g.children(t, 0.88, 3.0, 40.0, 2, h * 0.15, 0.6, 0.05);
        }
    }
    // twigs off the branches (a pollard's shoots carry their own leaves)
    let level2: Vec<usize> = (0..g.branches.len()).filter(|&i| g.branches[i].level == 2).collect();
    if sp.habit != Habit::Pollard {
        for b in level2 {
            g.children(b, 0.2, sp.twig_per_m, 42.0, 3, 0.9, 0.6, 0.08);
        }
    } else {
        for b in level2 {
            g.children(b, 0.3, sp.twig_per_m, 38.0, 3, 0.5, 0.6, 0.1);
        }
    }
    let cards = place_cards(&mut g, card_m);
    Skeleton { branches: g.branches, cards, env: g.env, leaf_tint, bark_tint, leaf_light: false, card_on: vec![] }
}
