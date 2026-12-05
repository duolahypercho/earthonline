//! A lift car's interior finished as a transit lift's is (`features::lift_interior`; `--no-lift-interior`: the plain
//! car before it, `Lift::car_structures`): brushed stainless wall panels on a dark shell with open reveals between
//! them, a stainless kick base, round handrails on standoffs, a car operating panel with its buttons, display,
//! speaker and fire-service cabinet, the operating permit framed on a side wall, a powder-coated ceiling in a
//! stainless perimeter with four LED downlights, a vent and a camera dome, a studded rubber floor and an aluminium
//! sill.
//!
//! Each finish is a structure of its own, `access:<lift>:lift-car:<finish>`; the doors stay one structure a panel
//! (`access:<lift>:lift-door-l`, `-r`; the landings' `access:<lift>:lift-landing-l:<k>`, `-r`). The city shader draws
//! the finishes (eo-render lift_car.rs, lift_car.wgsl) in the car's own frame, from the car's pose each frame, and
//! lights the inside with the car's own lamps, so nothing slides across the car as it rides. A door panel carries
//! its own across coordinate in each vertex's spare normal byte (`door_tag`), its grain sliding with it.

use crate::access::{CAR_DEPTH_M, CAR_DOOR_H_M, CAR_DOOR_M, CAR_HEIGHT_M, CAR_WIDTH_M, Lift};
use crate::data::Material;
use crate::geometry::{Frozen, MeshArrays, Rgb, V3};
use crate::set::{Structure, plain_material};
use std::f64::consts::{PI, TAU};

/// The finishes (eo-render landmarks.rs `surface_code`): brushed stainless (a dark vertex colour: black glass or
/// paint), the studded rubber floor, a lit lens (its vertex colour its luminance, `lamp_luminance`), and a plain
/// matte finish (the permit's paper; dark: glossy black).
pub const STEEL: &str = "lift-steel";
pub const FLOOR: &str = "lift-floor";
pub const LAMP: &str = "lift-lamp";
pub const PLAIN: &str = "lift-plain";

/// The wall panels: their faces this far in from the car's shell, their thickness, and the open reveal between two
/// (INFERRED: a 12 mm laminated panel on 6 mm furring, the trade's 6 to 10 mm shadow joint).
pub const PANEL_PROUD_M: f64 = 0.018;
pub const PANEL_T_M: f64 = 0.012;
pub const REVEAL_M: f64 = 0.008;
/// The front wall's panels stand this far in from the car's front: the doors run between them and the shell
/// (INFERRED: the door's 35 mm leaf with its running clearance).
pub const FRONT_IN_M: f64 = 0.072;
/// The stainless kick base round the walls' foot: its height and how far it stands out of the panels (INFERRED).
pub const BASE_H_M: f64 = 0.1;
pub const BASE_PROUD_M: f64 = 0.004;
/// The handrail: its centre over the floor, its tube's diameter and its clear gap off the panels (EN 81-70: 900 ±
/// 25 mm high, a 30 to 45 mm grip at least 35 mm off the wall; neither ASME A17.1 nor the 2010 ADA Standards ask
/// for one, so INFERRED for San Francisco from the European rule).
pub const HANDRAIL_Y_M: f64 = 0.9;
pub const HANDRAIL_D_M: f64 = 0.038;
pub const HANDRAIL_CLEAR_M: f64 = 0.04;
/// The downlights: each lens's middle in the car's frame (right, out of its doors), its radius and its output
/// (INFERRED: a 9 W LED downlight's 900 lm through a 120 mm lens, four over a 2 by 1.6 m car).
pub const LAMPS: [[f64; 2]; 4] = [[-0.5, -0.38], [0.5, -0.38], [-0.5, 0.3], [0.5, 0.3]];
pub const LAMP_R_M: f64 = 0.06;
pub const LAMP_LM: f64 = 900.0;
/// The lenses' face under the ceiling.
pub const LAMP_DROP_M: f64 = 0.008;
/// A button's diameter (the 2010 ADA Standards 407.4.6.2: 3/4 in, 19 mm, at least; INFERRED 30 mm), the highest
/// button's top (407.4.6.1 to 308: the 48 in, 1220 mm, reach) and the emergency row's centre (407.4.6.4.2: 35 in,
/// 890 mm, at least).
pub const BUTTON_D_M: f64 = 0.03;
pub const BUTTON_TOP_MAX_M: f64 = 1.22;
pub const EMERGENCY_ROW_M: f64 = 0.895;
/// The finishes' reflectances (INFERRED): No. 4 brushed stainless's specular colour (a polished steel's normal
/// reflectance about 0.55 to 0.6), the studded rubber's albedo (a dark grey sheet), the permit's paper.
pub const STEEL_F0: f64 = 0.58;
pub const RUBBER_ALBEDO: f64 = 0.045;
/// The share of a lit car's light a wall sends back (its specular and diffuse together) for the bounce
/// (`inter_reflected_lux`; INFERRED: the brushed steel's, a little under its normal reflectance).
pub const STEEL_REFLECTANCE: f64 = 0.52;
/// The car's light on its threshold, at least (ASME A17.1 2.14.7.1.1: 100 lx at the car threshold, the door closed).
pub const THRESHOLD_LUX_MIN: f64 = 100.0;
/// A door leaf's across coordinate in its vertices' spare normal byte: 1 at its left edge to `1 + DOOR_TAG_SPAN`
/// at its right (snorm bytes; the escalators' 77 lies past it, eo-render escalators.rs).
pub const DOOR_TAG_SPAN: f64 = 75.0;

/// A lamp's intensity straight down, cd (a Lambertian lens: its flux over pi).
pub fn lamp_candela() -> f64 {
    LAMP_LM / PI
}

/// A lens's luminance, cd/m² (its flux over pi times its area).
pub fn lamp_luminance() -> f64 {
    LAMP_LM / (PI * PI * LAMP_R_M * LAMP_R_M)
}

/// The car's inter-reflected light, lux: a closed box as an integrating sphere (its lamps' flux times its mean
/// reflectance, over its area times one less that), INFERRED to stand for the bounce between its walls.
pub fn inter_reflected_lux() -> f64 {
    let (w, d, h) = (CAR_WIDTH_M, CAR_DEPTH_M, CAR_HEIGHT_M);
    let walls = 2.0 * (w + d) * h;
    let plan = w * d;
    let area = walls + 2.0 * plan;
    let rho = (walls * STEEL_REFLECTANCE + plan * RUBBER_ALBEDO + plan * STEEL_REFLECTANCE) / area;
    LAMPS.len() as f64 * LAMP_LM * rho / (area * (1.0 - rho))
}

/// The walls' mean light, lux: the lamps' direct light averaged over the four walls (a 5 cm grid, faces turned
/// into the car) and the bounce (what the steel mirrors of the walls, eo-render lift_car.wgsl `lift_env`).
pub fn wall_mean_lux() -> f64 {
    let (hw, hd, h) = (CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5, CAR_HEIGHT_M);
    let front = hd - FRONT_IN_M;
    let (mut sum, mut n) = (0.0, 0usize);
    let step = 0.05;
    let ys: Vec<f64> = (0..(h / step) as usize).map(|i| (i as f64 + 0.5) * step).collect();
    let mut add = |p: V3, nrm: V3| {
        sum += direct_lux(p, nrm);
        n += 1;
    };
    for &y in &ys {
        for i in 0..(2.0 * hw / step) as usize {
            let x = -hw + (i as f64 + 0.5) * step;
            add([x, y, -hd], [0.0, 0.0, 1.0]);
            add([x, y, front], [0.0, 0.0, -1.0]);
        }
        for i in 0..((front + hd) / step) as usize {
            let z = -hd + (i as f64 + 0.5) * step;
            add([-hw, y, z], [1.0, 0.0, 0.0]);
            add([hw, y, z], [-1.0, 0.0, 0.0]);
        }
    }
    sum / n as f64 + inter_reflected_lux()
}

/// The lamps' direct light at a point of the car (its frame: right, up off the floor, out of its doors) on a face
/// turned `n` (the same frame), lux: each lens a Lambertian disc facing down, its intensity `lamp_candela` times
/// the cosine off straight down. (eo-render lift_car.wgsl `lift_lamps` draws the same.)
pub fn direct_lux(p: V3, n: V3) -> f64 {
    let y = CAR_HEIGHT_M - LAMP_DROP_M;
    LAMPS
        .iter()
        .map(|l| {
            let d = [l[0] - p[0], y - p[1], l[1] - p[2]];
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + LAMP_R_M * LAMP_R_M;
            let len = d2.sqrt();
            let down = (d[1] / len).max(0.0);
            let facing = ((n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) / len).max(0.0);
            lamp_candela() * down * facing / d2
        })
        .sum()
}

/// The car's frame at its modelled stop: its floor's middle, right and out (unit, plan).
#[derive(Clone, Copy)]
struct Frame {
    c: V3,
    r: [f64; 2],
    f: [f64; 2],
}

impl Frame {
    /// A point of the car: `x` to its right, `y` up off its floor, `z` out of its doors.
    fn at(&self, x: f64, y: f64, z: f64) -> V3 {
        [self.c[0] + self.r[0] * x + self.f[0] * z, self.c[1] + y, self.c[2] + self.r[1] * x + self.f[1] * z]
    }
    /// A direction of the car's.
    fn dir(&self, x: f64, y: f64, z: f64) -> V3 {
        [self.r[0] * x + self.f[0] * z, y, self.r[1] * x + self.f[1] * z]
    }
    /// A point's across coordinate (its `x`).
    fn x_of(&self, p: &[f32]) -> f64 {
        (p[0] as f64 - self.c[0]) * self.r[0] + (p[2] as f64 - self.c[2]) * self.r[1]
    }
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-12);
    mul(a, 1.0 / l)
}

/// A rectangle about `centre`, half extents `u` and `v` (world), facing `n`.
fn rect(m: &mut MeshArrays, centre: V3, u: V3, v: V3, n: V3, col: Rgb) {
    let (a, b, c, d) = (sub(sub(centre, u), v), sub(add(centre, u), v), add(add(centre, u), v), add(sub(centre, u), v));
    if dot(cross(u, v), n) >= 0.0 {
        m.quad_n(a, b, c, d, col, n);
    } else {
        m.quad_n(a, d, c, b, col, n);
    }
}

/// A box square to the car, from corner `lo` to `hi` in its frame.
fn cuboid(m: &mut MeshArrays, k: &Frame, lo: V3, hi: V3, col: Rgb) {
    let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let h = [(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, (hi[2] - lo[2]) * 0.5];
    let (ex, ey, ez) = (k.dir(h[0], 0.0, 0.0), k.dir(0.0, h[1], 0.0), k.dir(0.0, 0.0, h[2]));
    for s in [1.0, -1.0] {
        rect(m, k.at(mid[0] + s * h[0], mid[1], mid[2]), ey, ez, k.dir(s, 0.0, 0.0), col);
        rect(m, k.at(mid[0], mid[1] + s * h[1], mid[2]), ex, ez, [0.0, s, 0.0], col);
        rect(m, k.at(mid[0], mid[1], mid[2] + s * h[2]), ex, ey, k.dir(0.0, 0.0, s), col);
    }
}

/// Two unit vectors square to `axis` and to each other (`e1 x e2 = axis`).
fn basis(axis: V3) -> (V3, V3) {
    let a = unit(axis);
    let up = if a[1].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = unit(cross(up, a));
    (e1, cross(a, e1))
}

/// A round tube from `a` to `b` (smooth sides), its ends capped flat.
fn tube(m: &mut MeshArrays, a: V3, b: V3, r: f64, sides: usize, col: Rgb) {
    let (e1, e2) = basis(sub(b, a));
    let ring = |m: &mut MeshArrays, o: V3| -> Vec<u32> {
        (0..=sides)
            .map(|k| {
                let t = TAU * k as f64 / sides as f64;
                let d = add(mul(e1, t.cos()), mul(e2, t.sin()));
                m.vertex(add(o, mul(d, r)), d, col)
            })
            .collect()
    };
    let (ra, rb) = (ring(m, a), ring(m, b));
    for k in 0..sides {
        m.tri_idx(ra[k], ra[k + 1], rb[k + 1]);
        m.tri_idx(ra[k], rb[k + 1], rb[k]);
    }
    disc(m, a, mul(unit(sub(b, a)), -1.0), r, sides, col);
    disc(m, b, unit(sub(b, a)), r, sides, col);
}

#[allow(clippy::too_many_arguments)]
/// A sphere (an elbow's joint, a camera dome), `rings` bands from its pole `up` (`half`: the half towards `up`).
fn ball(m: &mut MeshArrays, c: V3, up: V3, r: f64, sides: usize, rings: usize, half: bool, col: Rgb) {
    let (e1, e2) = basis(up);
    let u = unit(up);
    let top = if half { PI * 0.5 } else { PI };
    let mut rows: Vec<Vec<u32>> = vec![];
    for i in 0..=rings {
        let phi = top * i as f64 / rings as f64;
        rows.push(
            (0..=sides)
                .map(|k| {
                    let t = TAU * k as f64 / sides as f64;
                    let d = add(mul(u, phi.cos()), mul(add(mul(e1, t.cos()), mul(e2, t.sin())), phi.sin()));
                    m.vertex(add(c, mul(d, r)), d, col)
                })
                .collect(),
        );
    }
    for i in 0..rings {
        for k in 0..sides {
            m.tri_idx(rows[i][k], rows[i + 1][k], rows[i + 1][k + 1]);
            m.tri_idx(rows[i][k], rows[i + 1][k + 1], rows[i][k + 1]);
        }
    }
}

/// A flat disc about `c` facing `n`.
fn disc(m: &mut MeshArrays, c: V3, n: V3, r: f64, sides: usize, col: Rgb) {
    ring(m, c, n, 0.0, r, sides, col);
}

/// A flat ring (`r0` to `r1`) about `c` facing `n` (`r0` 0: a disc).
fn ring(m: &mut MeshArrays, c: V3, n: V3, r0: f64, r1: f64, sides: usize, col: Rgb) {
    let (e1, e2) = basis(n);
    let at = |t: f64, r: f64| add(c, add(mul(e1, t.cos() * r), mul(e2, t.sin() * r)));
    for k in 0..sides {
        let (t0, t1) = (TAU * k as f64 / sides as f64, TAU * (k + 1) as f64 / sides as f64);
        let (a, b) = (m.vertex(at(t0, r1), n, col), m.vertex(at(t1, r1), n, col));
        if r0 <= 0.0 {
            let o = m.vertex(c, n, col);
            m.tri_idx(o, a, b);
        } else {
            let (p, q) = (m.vertex(at(t0, r0), n, col), m.vertex(at(t1, r0), n, col));
            m.tri_idx(p, a, b);
            m.tri_idx(p, b, q);
        }
    }
}

/// A short round boss (a button, a lens's bezel) standing `depth` out of a face at `c` turned `n`: its side and its face.
fn boss(m: &mut MeshArrays, c: V3, n: V3, r: f64, depth: f64, sides: usize, col: Rgb) {
    let (e1, e2) = basis(n);
    let top = add(c, mul(unit(n), depth));
    let mut prev: Option<(u32, u32)> = None;
    for k in 0..=sides {
        let t = TAU * k as f64 / sides as f64;
        let d = add(mul(e1, t.cos()), mul(e2, t.sin()));
        let (a, b) = (m.vertex(add(c, mul(d, r)), d, col), m.vertex(add(top, mul(d, r)), d, col));
        if let Some((pa, pb)) = prev {
            m.tri_idx(pa, a, b);
            m.tri_idx(pa, b, pb);
        }
        prev = Some((a, b));
    }
    disc(m, top, n, r, sides, col);
}

/// The finishes' structures of one car: its mesh a finish, each with the finish's surface (eo-render).
struct Car {
    steel: MeshArrays,
    floor: MeshArrays,
    lamp: MeshArrays,
    plain: MeshArrays,
}

/// The material of a finish (`surface` its kind for eo-render; roughness and metalness the shader's own).
pub fn material(finish: &str) -> Material {
    let base = match finish {
        STEEL => plain_material(0.32, 0.9, "facade-metal"),
        FLOOR => plain_material(0.7, 0.0, "facade-masonry"),
        LAMP => plain_material(0.4, 0.0, "facade-masonry"),
        _ => plain_material(0.7, 0.0, "facade-masonry"),
    };
    Material { surface: Some(finish.into()), ..base }
}

/// The tint of a lit part (`LAMP`) whose luminance is `nits` (cd/m²) in `colour` (its brightest channel 1): the
/// shader takes the linear colour times its brightest channel times `lamp_luminance`.
pub fn lamp_tint(colour: Rgb, nits: f64) -> Rgb {
    let k = (nits / lamp_luminance()).sqrt().min(1.0);
    [colour[0] * k, colour[1] * k, colour[2] * k]
}

/// A door leaf: its panel, its recessed vision panel (smoked glass in an extruded EPDM rubber gasket and stepped
/// stainless glazing collar) on both faces; with `curtain`, the car door's full-height safety light curtain /
/// rubber parting astragal up its leading edge from floor to header (`0..dh`) with a crisp 5 mm shadow parting gap
/// between the two leaves. `x` its middle across the car, `z` its face's middle.
fn door_leaf(m: &mut MeshArrays, k: &Frame, x: f64, z: f64, curtain: bool) {
    let (w, t, dh) = (CAR_DOOR_M * 0.5, 0.035, CAR_DOOR_H_M);
    let steel: Rgb = [1.0, 1.0, 1.0];
    let trim: Rgb = [0.90, 0.90, 0.92];
    let glass: Rgb = [0.022, 0.025, 0.028];
    let rubber: Rgb = [0.020, 0.020, 0.022];
    // Leave a 5 mm physical parting gap at the car centre (x = 0) so the sliding leaves never fuse above the curtain.
    let gap = 0.0025;
    let (x0, x1) = if x < 0.0 { (x - w * 0.5, x + w * 0.5 - gap) } else { (x - w * 0.5 + gap, x + w * 0.5) };
    cuboid(m, k, [x0, 0.0, z - t * 0.5], [x1, dh, z + t * 0.5], steel);
    for s in [1.0, -1.0] {
        let zf = z + s * (t * 0.5);
        let z_lo = |a: f64, b: f64| (zf + s * a).min(zf + s * b);
        let z_hi = |a: f64, b: f64| (zf + s * a).max(zf + s * b);
        // Deep recessed smoked laminated vision glass pane (offset +0.3 mm clear of door face)
        cuboid(m, k, [x - 0.054, dh * 0.392, z_lo(0.0003, 0.0025)], [x + 0.054, dh * 0.808, z_hi(0.0003, 0.0025)], glass);
        // Extruded 6 mm dark EPDM rubber glazing gasket standing proud around the smoked glass (strictly non-overlapping corners)
        for (gx0, gx1, gy0, gy1) in [
            (-0.064, -0.054, dh * 0.386, dh * 0.814),
            (0.054, 0.064, dh * 0.386, dh * 0.814),
            (-0.054, 0.054, dh * 0.386, dh * 0.392),
            (-0.054, 0.054, dh * 0.808, dh * 0.814),
        ] {
            cuboid(m, k, [x + gx0, gy0, z_lo(0.0003, 0.0058)], [x + gx1, gy1, z_hi(0.0003, 0.0058)], rubber);
        }
        // Stepped brushed stainless outer glazing trim collar framing the rubber gasket (strictly non-overlapping)
        for (bx0, bx1, by0, by1) in [
            (-0.072, -0.0642, dh * 0.382, dh * 0.818),
            (0.0642, 0.072, dh * 0.382, dh * 0.818),
            (-0.0642, 0.0642, dh * 0.382, dh * 0.3858),
            (-0.0642, 0.0642, dh * 0.8142, dh * 0.818),
        ] {
            cuboid(m, k, [x + bx0, by0, z_lo(0.0003, 0.0036)], [x + bx1, by1, z_hi(0.0003, 0.0036)], trim);
        }
    }
    if curtain {
        // Full-height dark rubber parting astragal and infrared light-curtain housing along the leading edge,
        // running cleanly from floor sill (0.003 m) all the way into the top door transom (dh = 2.13 m).
        let edge = if x < 0.0 { x + w * 0.5 - gap } else { x - w * 0.5 + gap };
        let inward = if x < 0.0 { -1.0 } else { 1.0 };
        let (a, b) = (edge, edge + inward * 0.014);
        cuboid(m, k, [a.min(b), 0.003, z - t * 0.5 - 0.0035], [a.max(b), dh, z + t * 0.5 + 0.002], rubber);
        // Interlocking rear EPDM astragal light-baffle lip on the right leaf closing the 5 mm center groove
        // from behind so the parting shadow seam reads crisp inside the cab with zero exterior light/sky leak.
        if x > 0.0 {
            cuboid(m, k, [edge - gap * 2.4, 0.0, z + 0.004], [edge + 0.002, dh, z + t * 0.5], rubber);
        }
        // Subtle 4 mm brushed stainless retainer channel along the inner edge of the light curtain
        let (ra, rb) = (edge + inward * 0.014, edge + inward * 0.018);
        cuboid(m, k, [ra.min(rb), 0.003, z - t * 0.5 - 0.0018], [ra.max(rb), dh, z - t * 0.5 + 0.001], trim);
    }
}

/// Each vertex's across coordinate on its leaf (`DOOR_TAG_SPAN`): `x0` its left edge.
fn door_tags(k: &Frame, mesh: &Frozen, x0: f64) -> Vec<i8> {
    let w = CAR_DOOR_M * 0.5;
    mesh.positions.chunks_exact(3).map(|p| (1.0 + ((k.x_of(p) - x0) / w).clamp(0.0, 1.0) * DOOR_TAG_SPAN).round() as i8).collect()
}

impl Car {
    fn new(id: &str) -> Self {
        let n = |what: &str| MeshArrays::new(&format!("access:{id}:lift-car:{what}"));
        Self { steel: n("steel"), floor: n("floor"), lamp: n("lamp"), plain: n("plain") }
    }

    /// The shell (dark, behind the reveals): the back, the sides, the front either side of the doors and over them,
    /// the floor slab and the roof.
    fn shell(&mut self, k: &Frame) {
        let (hw, hd, h, dw, dh, wall) = (CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5, CAR_HEIGHT_M, CAR_DOOR_M * 0.5, CAR_DOOR_H_M, 0.05);
        let dark: Rgb = [0.03, 0.03, 0.032];
        let m = &mut self.plain;
        cuboid(m, k, [-hw - wall, -0.06, -hd - wall], [hw + wall, h + 0.06, -hd], dark);
        for (x0, x1) in [(-hw - wall, -hw), (hw, hw + wall)] {
            cuboid(m, k, [x0, -0.06, -hd], [x1, h + 0.06, hd + wall], dark);
        }
        for (x0, x1) in [(-hw, -dw), (dw, hw)] {
            cuboid(m, k, [x0, -0.06, hd], [x1, h + 0.06, hd + wall], dark);
        }
        cuboid(m, k, [-dw, dh, hd], [dw, h + 0.06, hd + wall], dark);
        cuboid(m, k, [-hw, -0.06, -hd], [hw, -0.003, hd + wall], dark);
        cuboid(m, k, [-hw, h, -hd], [hw, h + 0.06, hd], dark);
    }

    /// The wall panels, their reveals open to the shell; the kick base under them; the door's jambs and head.
    fn panels(&mut self, k: &Frame) {
        let (hw, hd, h, dw, dh) = (CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5, CAR_HEIGHT_M, CAR_DOOR_M * 0.5, CAR_DOOR_H_M);
        let (p, t, g) = (PANEL_PROUD_M, PANEL_T_M, REVEAL_M);
        let zf = hd - FRONT_IN_M; // the front wall's panel face
        let steel: Rgb = [1.0, 1.0, 1.0];
        let base: Rgb = [0.86, 0.86, 0.87];
        let m = &mut self.steel;
        let (y0, y1) = (BASE_H_M + g * 0.5, h - 0.002);
        // runs of panels along a wall, from `a` to `b` (its own coordinate), `n` of them
        let split = |a: f64, b: f64, n: usize| -> Vec<(f64, f64)> {
            let w = (b - a) / n as f64;
            (0..n).map(|i| (a + w * i as f64 + g * 0.5, a + w * (i + 1) as f64 - g * 0.5)).collect()
        };
        // the back: three panels between the side panels' faces
        for (a, b) in split(-hw + p, hw - p, 3) {
            cuboid(m, k, [a, y0, -hd + p - t], [b, y1, -hd + p], steel);
        }
        // the sides: two panels each, from the back corner to the front wall's panels
        for s in [-1.0, 1.0] {
            let (xa, xb) = if s < 0.0 { (-hw + p - t, -hw + p) } else { (hw - p, hw - p + t) };
            for (a, b) in split(-hd, zf, 2) {
                cuboid(m, k, [xa, y0, a], [xb, y1, b], steel);
            }
        }
        // the front: a return either side of the doors (the operating panel's on the right) and the header over them;
        // full REVEAL_M shadow joints at the side walls so the vertical reveal next to the COP never sub-pixel-aliases
        let jamb = 0.03;
        for (a, b) in [(-hw + p + g, -dw - jamb - g * 0.5), (dw + jamb + g * 0.5, hw - p - g)] {
            cuboid(m, k, [a, y0, zf], [b, y1, zf + t], steel);
        }
        cuboid(m, k, [-dw - jamb - g * 0.5, dh + jamb + g * 0.5, zf], [dw + jamb + g * 0.5, y1, zf + t], steel);
        // the jambs and the head: the opening's stainless returns, from the panels' face to the doors' running gap
        for s in [-1.0, 1.0] {
            let (a, b) = if s < 0.0 { (-dw - jamb, -dw) } else { (dw, dw + jamb) };
            cuboid(m, k, [a, 0.0, zf - 0.002], [b, dh + jamb, zf + t + 0.006], steel);
        }
        cuboid(m, k, [-dw, dh, zf - 0.002], [dw, dh + jamb, zf + t + 0.006], steel);
        // the kick base round the walls' foot, standing out of the panels
        let bp = BASE_PROUD_M;
        cuboid(m, k, [-hw + p - bp, 0.0, -hd + p - t], [hw - p + bp, BASE_H_M, -hd + p + bp], base);
        for s in [-1.0, 1.0] {
            let (xa, xb) = if s < 0.0 { (-hw + p - t, -hw + p + bp) } else { (hw - p - bp, hw - p + t) };
            cuboid(m, k, [xa, 0.0, -hd + p], [xb, BASE_H_M, zf], base);
        }
        for (a, b) in [(-hw + p, -dw - jamb), (dw + jamb, hw - p)] {
            cuboid(m, k, [a, 0.0, zf - bp], [b, BASE_H_M, zf + t], base);
        }
    }

    /// The handrails: a round tube on the back and on each side, its ends returned to the wall, on standoffs.
    fn handrails(&mut self, k: &Frame) {
        let (hw, hd) = (CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5);
        let r = HANDRAIL_D_M * 0.5;
        let off = PANEL_PROUD_M + HANDRAIL_CLEAR_M + r; // the tube's axis off the shell
        let y = HANDRAIL_Y_M;
        let steel: Rgb = [1.0, 1.0, 1.0];
        let m = &mut self.steel;
        // (rail from, rail to, the wall's way: out of the wall to the rail)
        let rails = [
            (k.at(-hw + 0.22, y, -hd + off), k.at(hw - 0.22, y, -hd + off), k.dir(0.0, 0.0, 1.0)),
            (k.at(-hw + off, y, -hd + 0.22), k.at(-hw + off, y, hd - FRONT_IN_M - 0.32), k.dir(1.0, 0.0, 0.0)),
            (k.at(hw - off, y, -hd + 0.22), k.at(hw - off, y, hd - FRONT_IN_M - 0.32), k.dir(-1.0, 0.0, 0.0)),
        ];
        for (a, b, out) in rails {
            tube(m, a, b, r, 14, steel);
            let back = off - PANEL_PROUD_M; // the tube's axis off the panels' face
            for e in [a, b] {
                // the end returned to the wall: an elbow and a short run into it, a flange on the panel
                ball(m, e, [0.0, 1.0, 0.0], r, 14, 7, false, steel);
                let wall_at = sub(e, mul(out, back));
                tube(m, e, wall_at, r, 14, steel);
                ring(m, add(wall_at, mul(out, 0.003)), out, 0.0, r * 1.7, 18, steel);
                boss(m, wall_at, out, r * 1.7, 0.003, 18, steel);
            }
            // standoffs between the ends, no more than 0.8 m apart
            let len = dot(sub(b, a), sub(b, a)).sqrt();
            let n = (len / 0.8).ceil().max(1.0) as usize;
            for i in 1..n {
                let p = add(a, mul(sub(b, a), i as f64 / n as f64));
                let wall_at = sub(p, mul(out, back));
                tube(m, add(p, mul(out, -r * 0.6)), wall_at, 0.008, 10, steel);
                boss(m, wall_at, out, 0.024, 0.004, 18, steel);
            }
        }
    }

    /// The car operating panel on the right front return: its faceplate; the display; the speaker; the fire service
    /// cabinet; the capacity plate; a key switch; the floor buttons (one a level the shaft serves); door open and
    /// close; the alarm and the help phone, each button with its tactile plate to its left and its lit ring.
    fn operating_panel(&mut self, k: &Frame, levels: usize) {
        let (hw, hd, dw) = (CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5, CAR_DOOR_M * 0.5);
        let zf = hd - FRONT_IN_M; // the return's face (the panel faces -z, into the car)
        let xc = (dw + 0.03 + REVEAL_M * 0.5 + hw - PANEL_PROUD_M - REVEAL_M) * 0.5;
        let face = zf - 0.004;
        let into = k.dir(0.0, 0.0, -1.0);
        let steel: Rgb = [1.0, 1.0, 1.0];
        let dark: Rgb = [0.025, 0.025, 0.028];
        let plaque_dark: Rgb = [0.045, 0.047, 0.052];
        // ADA 703.5.1 non-glare high-contrast tactile lettering (matte off-white polymer on dark anodized plaque)
        let tactile_white: Rgb = [0.78, 0.78, 0.76];
        // the faceplate and a flush-stepped 6 mm dark rubber perimeter gasket (wide enough to never alias into dashes)
        cuboid(&mut self.plain, k, [xc - 0.136, 0.834, face + 0.0006], [xc + 0.136, 1.916, zf], dark);
        cuboid(&mut self.steel, k, [xc - 0.130, 0.840, face], [xc + 0.130, 1.910, zf], steel);
        let on = |x: f64, y: f64, out: f64| k.at(x, y, face - out);
        // four tamper-proof stainless fasteners at the faceplate corners
        for (sx, sy) in [(-0.114, 0.858), (0.114, 0.858), (-0.114, 1.892), (0.114, 1.892)] {
            boss(&mut self.steel, on(xc + sx, sy, 0.0), into, 0.0045, 0.0012, 12, [0.92, 0.92, 0.94]);
            cuboid(&mut self.plain, k, [xc + sx - 0.0025, sy - 0.0008, face - 0.0014], [xc + sx + 0.0025, sy + 0.0008, face - 0.0011], dark);
        }
        // helper: a 7-segment digit (segments a..g, bitmask 0..6) drawn as thin rectangles at `(cx, cy)` facing `-z`
        let seg_digit = |m: &mut MeshArrays, cx: f64, cy: f64, z0: f64, z1: f64, w: f64, h: f64, th: f64, mask: u8, col: Rgb| {
            let (hw_d, hh_d, ht) = (w * 0.5, h * 0.5, th * 0.5);
            let segs: [(f64, f64, f64, f64); 7] = [
                (-hw_d + ht, hw_d - ht, hh_d - th, hh_d),         // 0: top
                (hw_d - th, hw_d, ht, hh_d - ht),                 // 1: upper-right
                (hw_d - th, hw_d, -hh_d + ht, -ht),               // 2: lower-right
                (-hw_d + ht, hw_d - ht, -hh_d, -hh_d + th),       // 3: bottom
                (-hw_d, -hw_d + th, -hh_d + ht, -ht),             // 4: lower-left
                (-hw_d, -hw_d + th, ht, hh_d - ht),               // 5: upper-left
                (-hw_d + ht, hw_d - ht, -ht, ht),                 // 6: middle
            ];
            for (bit, (x0, x1, y0, y1)) in segs.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    cuboid(m, k, [cx + x0, cy + y0, z0], [cx + x1, cy + y1, z1], col);
                }
            }
        };
        let digit_mask = |n: usize| -> u8 {
            match n {
                1 => 0b0000110,
                2 => 0b1011011,
                3 => 0b1001111,
                4 => 0b1100110,
                5 => 0b1101101,
                6 => 0b1111101,
                _ => 0b0111111,
            }
        };
        // the display: deep beveled stainless trim frame, recessed smoked black glass, active amber LED up-arrow,
        // dim down-arrow, and crisp LED floor digit (strictly layered forward along -z so glass & LEDs sit clear of backing)
        cuboid(&mut self.steel, k, [xc - 0.095, 1.747, face - 0.0016], [xc + 0.095, 1.863, face], [0.94, 0.94, 0.96]);
        cuboid(&mut self.plain, k, [xc - 0.087, 1.755, face - 0.0032], [xc + 0.087, 1.855, face - 0.0014], dark);
        // outer perimeter frame lips projecting proud of the smoked glass so the screen sits cleanly recessed (non-overlapping)
        for (fx0, fx1, fy0, fy1) in [
            (-0.095, -0.087, 1.747, 1.863),
            (0.087, 0.095, 1.747, 1.863),
            (-0.087, 0.087, 1.747, 1.755),
            (-0.087, 0.087, 1.855, 1.863),
        ] {
            cuboid(&mut self.steel, k, [xc + fx0, fy0, face - 0.0058], [xc + fx1, fy1, face - 0.0014], steel);
        }
        let amber_lit = lamp_tint([1.0, 0.56, 0.14], 95.0);
        let amber_dim = lamp_tint([0.6, 0.28, 0.06], 3.0);
        for (s, x, col) in [(1.0, xc - 0.052, amber_lit), (-1.0, xc - 0.018, amber_dim)] {
            let (c, h) = (on(x, 1.805, 0.0038), 0.015);
            let (a, b, t) = (add(c, k.dir(-h, -s * h * 0.85, 0.0)), add(c, k.dir(h, -s * h * 0.85, 0.0)), add(c, k.dir(0.0, s * h * 0.85, 0.0)));
            if s > 0.0 { self.lamp.tri(a, b, t, col) } else { self.lamp.tri(b, a, t, col) }
        }
        seg_digit(&mut self.lamp, xc + 0.036, 1.805, face - 0.0040, face - 0.0033, 0.030, 0.052, 0.0055, digit_mask(2), lamp_tint([1.0, 0.58, 0.14], 110.0));
        // the speaker: 3D stepped circular stainless bezel, deep dark acoustic mesh backing, and 7 proud louvered slats
        boss(&mut self.steel, on(xc, 1.64, 0.0), into, 0.044, 0.0018, 32, [0.94, 0.94, 0.96]);
        boss(&mut self.plain, on(xc, 1.64, 0.0016), into, 0.037, 0.0014, 32, dark);
        for si in -3..=3 {
            let sy = 1.64 + si as f64 * 0.0092;
            let hw_s = (0.036_f64 * 0.036 - (si as f64 * 0.0092).powi(2)).max(0.0).sqrt();
            if hw_s > 0.006 {
                cuboid(&mut self.steel, k, [xc - hw_s, sy - 0.0020, face - 0.0046], [xc + hw_s, sy + 0.0020, face - 0.0028], steel);
            }
        }
        cuboid(&mut self.steel, k, [xc - 0.0020, 1.605, face - 0.0046], [xc + 0.0020, 1.675, face - 0.0028], steel);
        // the fire service cabinet: recessed dark perimeter channel, raised 3D stainless cabinet door, vertical hinge barrel,
        // stepped 3D chrome cylinder lock with recessed vertical keyway, and raised enameled red safety header plate
        cuboid(&mut self.plain, k, [xc - 0.095, 1.350, face - 0.0012], [xc + 0.095, 1.545, face], dark);
        cuboid(&mut self.steel, k, [xc - 0.089, 1.356, face - 0.0034], [xc + 0.089, 1.539, face - 0.0008], [0.97, 0.97, 0.98]);
        // left vertical piano-hinge barrel
        tube(&mut self.steel, on(xc - 0.088, 1.364, 0.0034), on(xc - 0.088, 1.531, 0.0034), 0.0032, 12, [0.88, 0.88, 0.90]);
        // stepped 3D chrome cylinder lock barrel on right side of cabinet door
        boss(&mut self.steel, on(xc + 0.058, 1.448, 0.0032), into, 0.014, 0.0022, 22, [0.92, 0.92, 0.95]);
        boss(&mut self.steel, on(xc + 0.058, 1.448, 0.0052), into, 0.0095, 0.0022, 20, [0.84, 0.84, 0.88]);
        cuboid(&mut self.plain, k, [xc + 0.0562, 1.442, face - 0.0080], [xc + 0.0598, 1.454, face - 0.0068], dark);
        // raised red enameled fire-service placard with crisp metallic border and white legend bars
        cuboid(&mut self.steel, k, [xc - 0.076, 1.491, face - 0.0046], [xc + 0.038, 1.523, face - 0.0032], [0.88, 0.88, 0.90]);
        cuboid(&mut self.plain, k, [xc - 0.073, 1.494, face - 0.0054], [xc + 0.035, 1.520, face - 0.0042], [0.46, 0.045, 0.038]);
        cuboid(&mut self.plain, k, [xc - 0.064, 1.509, face - 0.0059], [xc + 0.024, 1.514, face - 0.0052], [0.84, 0.82, 0.78]);
        cuboid(&mut self.plain, k, [xc - 0.056, 1.500, face - 0.0059], [xc + 0.016, 1.504, face - 0.0052], [0.76, 0.74, 0.72]);
        // the capacity plate: raised stainless bezel, dark recessed anodized plate, corner rivets, engraved silver bars
        cuboid(&mut self.steel, k, [xc - 0.086, 1.263, face - 0.0032], [xc + 0.086, 1.315, face], [0.92, 0.92, 0.94]);
        cuboid(&mut self.plain, k, [xc - 0.080, 1.268, face - 0.0038], [xc + 0.080, 1.310, face - 0.0028], plaque_dark);
        for (y, w) in [(1.300, 0.062), (1.289, 0.050), (1.278, 0.036)] {
            cuboid(&mut self.plain, k, [xc - w, y - 0.0022, face - 0.0043], [xc + w, y + 0.0022, face - 0.0036], tactile_white);
        }
        // the buttons: two columns (a: door/emergency left, b: floors & door/emergency right), each with a 3D beveled
        // anodized dark tactile plaque, raised tactile numeral/symbol + Braille dots, deep machined stainless outer collar,
        // recessed LED halo channel, and proud brushed vandal-resistant stainless plunger
        let (col_a, col_b) = (xc - 0.042, xc + 0.062);
        let ring_active = lamp_tint([1.0, 0.86, 0.62], 125.0);
        let ring_idle = lamp_tint([0.75, 0.86, 1.0], 18.0);
        let ring_emerg = lamp_tint([1.0, 0.24, 0.16], 28.0);
        let button = |s: &mut Self, x: f64, y: f64, halo: Rgb, glyph: u8| {
            // 3D dark anodized tactile plaque with subtle metallic edge chamfer
            cuboid(&mut s.steel, k, [x - 0.057, y - 0.016, face - 0.0016], [x - 0.023, y + 0.016, face], [0.85, 0.85, 0.88]);
            cuboid(&mut s.plain, k, [x - 0.0555, y - 0.0145, face - 0.0026], [x - 0.0245, y + 0.0145, face - 0.0012], plaque_dark);
            let px = x - 0.040;
            if glyph > 0 && glyph < 128 {
                seg_digit(&mut s.plain, px, y + 0.003, face - 0.0035, face - 0.0024, 0.009, 0.014, 0.0022, glyph, tactile_white);
            } else if glyph == 200 {
                // door open: < | >
                cuboid(&mut s.plain, k, [px - 0.001, y - 0.003, face - 0.0035], [px + 0.001, y + 0.009, face - 0.0024], tactile_white);
                cuboid(&mut s.plain, k, [px - 0.009, y + 0.0015, face - 0.0035], [px - 0.003, y + 0.0045, face - 0.0024], tactile_white);
                cuboid(&mut s.plain, k, [px + 0.003, y + 0.0015, face - 0.0035], [px + 0.009, y + 0.0045, face - 0.0024], tactile_white);
            } else if glyph == 201 {
                // door close: > | <
                cuboid(&mut s.plain, k, [px - 0.001, y - 0.003, face - 0.0035], [px + 0.001, y + 0.009, face - 0.0024], tactile_white);
                cuboid(&mut s.plain, k, [px - 0.008, y - 0.001, face - 0.0035], [px - 0.003, y + 0.007, face - 0.0024], tactile_white);
                cuboid(&mut s.plain, k, [px + 0.003, y - 0.001, face - 0.0035], [px + 0.008, y + 0.007, face - 0.0024], tactile_white);
            } else {
                // alarm / help bar
                cuboid(&mut s.plain, k, [px - 0.008, y + 0.001, face - 0.0035], [px + 0.008, y + 0.006, face - 0.0024], tactile_white);
            }
            // Raised Braille dots below the tactile glyph
            for dx in [-0.007, 0.0, 0.007] {
                cuboid(&mut s.plain, k, [px + dx - 0.0012, y - 0.011, face - 0.0034], [px + dx + 0.0012, y - 0.0086, face - 0.0024], tactile_white);
            }
            // Stepped 3D machined cylindrical stainless bezel, dark recessed halo channel, glowing LED ring, and proud plunger cap
            boss(&mut s.steel, on(x, y, 0.0), into, BUTTON_D_M * 0.5 + 0.0072, 0.0036, 32, [0.94, 0.94, 0.96]);
            boss(&mut s.plain, on(x, y, 0.0018), into, BUTTON_D_M * 0.5 + 0.0052, 0.0018, 32, dark);
            ring(&mut s.lamp, on(x, y, 0.0038), into, BUTTON_D_M * 0.5 + 0.0004, BUTTON_D_M * 0.5 + 0.0044, 32, halo);
            boss(&mut s.steel, on(x, y, 0.0020), into, BUTTON_D_M * 0.5, 0.0036, 32, steel);
            boss(&mut s.steel, on(x, y, 0.0055), into, BUTTON_D_M * 0.39, 0.0009, 28, [0.92, 0.92, 0.95]);
        };
        let top = BUTTON_TOP_MAX_M - BUTTON_D_M * 0.5 - 0.005;
        let floors = levels.clamp(2, 6);
        for i in 0..floors {
            let floor_num = floors - i;
            let halo = if i == 0 { ring_active } else { ring_idle };
            button(self, col_b, top - 0.075 * i as f64, halo, digit_mask(floor_num));
        }
        button(self, col_a, 0.97, ring_idle, 200);
        button(self, col_b, 0.97, ring_idle, 201);
        button(self, col_a, EMERGENCY_ROW_M, ring_emerg, 202);
        button(self, col_b, EMERGENCY_ROW_M, ring_emerg, 202);
        // the independent service key switch: dark anodized escutcheon plate + stepped 3D stainless collar + chrome
        // lock cylinder + crisp vertical keyhole slot (clearly legible at any view angle)
        cuboid(&mut self.plain, k, [col_a - 0.017, top - 0.022, face - 0.0020], [col_a + 0.017, top + 0.022, face], plaque_dark);
        boss(&mut self.steel, on(col_a, top, 0.0018), into, 0.0135, 0.0032, 24, [0.95, 0.95, 0.97]);
        boss(&mut self.steel, on(col_a, top, 0.0048), into, 0.0092, 0.0024, 22, [0.85, 0.85, 0.88]);
        cuboid(&mut self.plain, k, [col_a - 0.0018, top - 0.0062, face - 0.0078], [col_a + 0.0018, top + 0.0062, face - 0.0068], dark);
        // over the doors, inside: the position indicator (deep stainless bezel, recessed black glass, active arrow + floor digit)
        let zh = zf - 0.003;
        cuboid(&mut self.steel, k, [-0.124, CAR_DOOR_H_M + 0.072, zf - 0.0045], [0.124, CAR_DOOR_H_M + 0.151, zf], [0.92, 0.92, 0.94]);
        cuboid(&mut self.plain, k, [-0.114, CAR_DOOR_H_M + 0.081, zh], [0.114, CAR_DOOR_H_M + 0.142, zf - 0.0015], dark);
        for (s, x, col) in [(1.0, -0.064, amber_lit), (-1.0, -0.026, amber_dim)] {
            let c = k.at(x, CAR_DOOR_H_M + 0.111, zh - 0.0005);
            let h = 0.013;
            let (a, b, t) = (add(c, k.dir(-h, -s * h * 0.85, 0.0)), add(c, k.dir(h, -s * h * 0.85, 0.0)), add(c, k.dir(0.0, s * h * 0.85, 0.0)));
            if s > 0.0 { self.lamp.tri(a, b, t, col) } else { self.lamp.tri(b, a, t, col) }
        }
        seg_digit(&mut self.lamp, 0.040, CAR_DOOR_H_M + 0.111, zh - 0.0008, zh - 0.0002, 0.024, 0.040, 0.0045, digit_mask(2), lamp_tint([1.0, 0.58, 0.14], 110.0));
    }

    /// The operating permit, framed on the left wall at eye height (California posts each lift's in its car): a deep
    /// beveled stainless frame with corner fasteners, dark inner rabbet, crisp ivory state conveyance permit card,
    /// dark header banner, two-column tabular inspection rows, official circular seal emblem, and signature line.
    fn permit(&mut self, k: &Frame) {
        let hw = CAR_WIDTH_M * 0.5;
        let x = -hw + PANEL_PROUD_M; // the left panels' face (it faces +x, into the car)
        let (zc, yc, w, h) = (0.02, 1.5, 0.25, 0.32);
        let right = k.dir(1.0, 0.0, 0.0);
        // Deep brushed stainless outer frame (11 mm proud) with recessed rabbet
        cuboid(&mut self.steel, k, [x, yc - h * 0.5, zc - w * 0.5], [x + 0.011, yc + h * 0.5, zc + w * 0.5], [0.95, 0.95, 0.96]);
        for (sz, sy) in [(-w * 0.5 + 0.009, -h * 0.5 + 0.009), (w * 0.5 - 0.009, -h * 0.5 + 0.009), (-w * 0.5 + 0.009, h * 0.5 - 0.009), (w * 0.5 - 0.009, h * 0.5 - 0.009)] {
            boss(&mut self.steel, k.at(x + 0.011, yc + sy, zc + sz), right, 0.004, 0.0014, 12, [0.85, 0.85, 0.88]);
        }
        // Dark inner mat & crisp ivory permit document
        let dark_mat: Rgb = [0.045, 0.048, 0.055];
        cuboid(&mut self.plain, k, [x + 0.009, yc - h * 0.5 + 0.014, zc - w * 0.5 + 0.014], [x + 0.0114, yc + h * 0.5 - 0.014, zc + w * 0.5 - 0.014], dark_mat);
        let paper: Rgb = [0.86, 0.85, 0.80];
        let (pw, ph) = (w - 0.036, h - 0.036);
        cuboid(&mut self.plain, k, [x + 0.010, yc - ph * 0.5, zc - pw * 0.5], [x + 0.0119, yc + ph * 0.5, zc + pw * 0.5], paper);
        let ink: Rgb = [0.12, 0.13, 0.16];
        let navy: Rgb = [0.10, 0.16, 0.26];
        let rule: Rgb = [0.42, 0.42, 0.44];
        let seal_gold: Rgb = [0.64, 0.50, 0.18];
        let xp0 = x + 0.0119;
        let xp1 = x + 0.0124;
        // Official dark navy header band + crisp white title strips
        cuboid(&mut self.plain, k, [xp0, yc + ph * 0.5 - 0.036, zc - pw * 0.5 + 0.008], [xp1, yc + ph * 0.5 - 0.008, zc + pw * 0.5 - 0.008], navy);
        cuboid(&mut self.plain, k, [xp1, yc + ph * 0.5 - 0.019, zc - 0.068], [xp1 + 0.0003, yc + ph * 0.5 - 0.013, zc + 0.068], [0.88, 0.88, 0.86]);
        cuboid(&mut self.plain, k, [xp1, yc + ph * 0.5 - 0.030, zc - 0.048], [xp1 + 0.0003, yc + ph * 0.5 - 0.025, zc + 0.048], [0.82, 0.82, 0.78]);
        // Thin inner rectangular border frame on the card
        let (bz0, bz1, by0, by1) = (zc - pw * 0.5 + 0.008, zc + pw * 0.5 - 0.008, yc - ph * 0.5 + 0.008, yc + ph * 0.5 - 0.042);
        for (y0, y1, z0, z1) in [(by0, by0 + 0.002, bz0, bz1), (by1 - 0.002, by1, bz0, bz1), (by0, by1, bz0, bz0 + 0.002), (by0, by1, bz1 - 0.002, bz1)] {
            cuboid(&mut self.plain, k, [xp0, y0, z0], [xp1, y1, z1], rule);
        }
        // Structured 2-column specification table (labels on left, values on right, horizontal divider rules)
        let rows: [(f64, f64, f64); 6] = [
            (0.072, 0.052, 0.070),
            (0.048, 0.060, 0.056),
            (0.024, 0.044, 0.074),
            (0.000, 0.056, 0.062),
            (-0.024, 0.048, 0.066),
            (-0.048, 0.062, 0.048),
        ];
        for (dy, lw, rw) in rows {
            cuboid(&mut self.plain, k, [xp0, yc + dy - 0.0025, bz0 + 0.008], [xp1, yc + dy + 0.0025, bz0 + 0.008 + lw], ink);
            cuboid(&mut self.plain, k, [xp0, yc + dy - 0.0025, zc + 0.004], [xp1, yc + dy + 0.0025, zc + 0.004 + rw], ink);
            cuboid(&mut self.plain, k, [xp0, yc + dy - 0.012, bz0 + 0.005], [xp1, yc + dy - 0.0105, bz1 - 0.005], rule);
        }
        // Bottom-left circular state conveyance seal + bottom-right inspector signature & permit number
        ring(&mut self.plain, k.at(xp1 + 0.0002, yc - 0.095, zc - 0.052), right, 0.014, 0.022, 24, seal_gold);
        disc(&mut self.plain, k.at(xp1 + 0.0002, yc - 0.095, zc - 0.052), right, 0.010, 20, navy);
        cuboid(&mut self.plain, k, [xp0, yc - 0.088, zc - 0.008], [xp1, yc - 0.084, bz1 - 0.014], ink);
        cuboid(&mut self.plain, k, [xp0, yc - 0.104, zc - 0.008], [xp1, yc - 0.102, bz1 - 0.014], rule);
        cuboid(&mut self.plain, k, [xp0, yc - 0.114, zc + 0.004], [xp1, yc - 0.110, bz1 - 0.024], ink);
    }

    /// The ceiling: a white powder-coated panel (INFERRED: the transit car's other usual finish beside brushed
    /// steel, which mirrors the dark floor overhead) inside a stainless stepped perimeter; the four downlights (their
    /// lenses lit, a stainless bezel each); the vent's slots; the camera's dome in the back left corner.
    fn ceiling(&mut self, k: &Frame) {
        let (hw, hd, h) = (CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5, CAR_HEIGHT_M);
        let zf = hd - FRONT_IN_M;
        let steel: Rgb = [1.0, 1.0, 1.0];
        let dark: Rgb = [0.02, 0.02, 0.022];
        let down = [0.0, -1.0, 0.0];
        cuboid(&mut self.plain, k, [-hw, h - 0.002, -hd], [hw, h, zf + PANEL_T_M], [0.74, 0.74, 0.72]);
        // subtle modular drop-ceiling panel shadow joints (3 panels across the car width)
        for sx in [-hw * 0.33, hw * 0.33] {
            cuboid(&mut self.plain, k, [sx - 0.0025, h - 0.0032, -hd + PANEL_PROUD_M + 0.06], [sx + 0.0025, h - 0.002, zf - 0.06], [0.06, 0.06, 0.065]);
        }
        // the perimeter step (a 60 mm band, 8 mm down)
        let b = 0.06;
        for (lo, hi) in [
            ([-hw + PANEL_PROUD_M, h - 0.01, -hd + PANEL_PROUD_M], [hw - PANEL_PROUD_M, h - 0.002, -hd + PANEL_PROUD_M + b]),
            ([-hw + PANEL_PROUD_M, h - 0.01, zf - b], [hw - PANEL_PROUD_M, h - 0.002, zf]),
            ([-hw + PANEL_PROUD_M, h - 0.01, -hd + PANEL_PROUD_M + b], [-hw + PANEL_PROUD_M + b, h - 0.002, zf - b]),
            ([hw - PANEL_PROUD_M - b, h - 0.01, -hd + PANEL_PROUD_M + b], [hw - PANEL_PROUD_M, h - 0.002, zf - b]),
        ] {
            cuboid(&mut self.steel, k, lo, hi, steel);
        }
        let lens = lamp_tint([1.0, 0.95, 0.88], lamp_luminance());
        for l in LAMPS {
            let c = k.at(l[0], h - 0.002, l[1]);
            // outer brushed trim flange, dark inner recessed baffle ring, and frosted acrylic diffuser lens
            boss(&mut self.steel, c, down, LAMP_R_M + 0.016, 0.006, 40, steel);
            ring(&mut self.plain, add(c, [0.0, -0.0065, 0.0]), down, LAMP_R_M, LAMP_R_M + 0.007, 40, [0.04, 0.04, 0.045]);
            disc(&mut self.lamp, add(c, [0.0, -LAMP_DROP_M, 0.0]), down, LAMP_R_M, 40, lens);
        }
        // the vent over the back wall: a dark slot field behind slats
        let (vz, vw, vd) = (-hd + 0.2, 0.22, 0.05);
        cuboid(&mut self.plain, k, [-vw, h - 0.0025, vz - vd], [vw, h - 0.002, vz + vd], dark);
        for i in 0..7 {
            let z = vz - vd + 0.0071 + i as f64 * 0.0143;
            cuboid(&mut self.steel, k, [-vw, h - 0.006, z - 0.0025], [vw, h - 0.0025, z + 0.0025], steel);
        }
        // the camera: a smoked dome on a stainless base
        let cam = k.at(-hw + 0.16, h - 0.002, -hd + 0.16);
        boss(&mut self.steel, cam, down, 0.068, 0.006, 32, steel);
        ball(&mut self.plain, add(cam, [0.0, -0.006, 0.0]), down, 0.052, 24, 8, true, [0.035, 0.035, 0.04]);
    }

    /// The floor: studded rubber to the front wall's panels; the aluminium sill under the doors, its grooves.
    fn floor(&mut self, k: &Frame) {
        let (hw, hd, dw) = (CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5, CAR_DOOR_M * 0.5);
        let zf = hd - FRONT_IN_M;
        let rubber: Rgb = [1.0, 1.0, 1.0];
        let up = [0.0, 1.0, 0.0];
        rect(&mut self.floor, k.at(0.0, 0.0, (-hd + zf) * 0.5), k.dir(hw, 0.0, 0.0), k.dir(0.0, 0.0, (zf + hd) * 0.5), up, rubber);
        // the sill: extruded grooved aluminium threshold with 3D traction ribs and recessed door guide track slots
        let alu: Rgb = [0.95, 0.96, 0.98];
        let groove: Rgb = [0.025, 0.026, 0.030];
        cuboid(&mut self.plain, k, [-dw - 0.05, -0.003, zf], [dw + 0.05, 0.0008, hd + 0.05], groove);
        // Raised extruded aluminium sill ribs (with dark door-guide tracks at zf+0.022, zf+0.052, hd+0.020)
        for (z0, z1) in [
            (zf + 0.000, zf + 0.007),
            (zf + 0.010, zf + 0.017),
            (zf + 0.027, zf + 0.034),
            (zf + 0.038, zf + 0.046),
            (zf + 0.057, zf + 0.066),
            (zf + 0.070, hd + 0.014),
            (hd + 0.025, hd + 0.035),
            (hd + 0.039, hd + 0.050),
        ] {
            if z1 > z0 + 0.001 {
                cuboid(&mut self.steel, k, [-dw - 0.05, 0.0005, z0], [dw + 0.05, 0.0030, z1], alu);
            }
        }
        // the floor's edge strips under the returns either side of the sill
        for (a, b) in [(-hw, -dw - 0.05), (dw + 0.05, hw)] {
            cuboid(&mut self.steel, k, [a, -0.003, zf], [b, 0.0015, hd], [0.9, 0.9, 0.91]);
        }
    }
}

impl Lift {
    /// The car and its doors finished as a transit lift's (`lift_car.rs`; `features::lift_interior`), the doors at
    /// its landings as `car_structures` has them. `levels`: the levels the car's shaft serves (its floor buttons).
    pub fn finished_car_structures(&self, doored: &mut Vec<V3>, levels: usize) -> Vec<Structure> {
        let (c, f, r) = self.bottom.car();
        let (top_c, _, _) = self.top.car();
        let k = Frame { c, r, f };
        let h = CAR_HEIGHT_M;
        // a degenerate triangle at the top stop's car and the bottom's, so each part's bounds hold the whole travel
        let speck = |m: &mut MeshArrays| {
            for p in [top_c, c] {
                let q = [p[0], p[1] + h, p[2]];
                m.tri(q, q, q, [1.0, 1.0, 1.0]);
            }
        };
        let mut car = Car::new(&self.id);
        car.shell(&k);
        car.panels(&k);
        car.handrails(&k);
        car.operating_panel(&k, levels);
        car.permit(&k);
        car.ceiling(&k);
        car.floor(&k);
        let mut out = vec![];
        for (m, finish) in [(&mut car.steel, STEEL), (&mut car.floor, FLOOR), (&mut car.lamp, LAMP), (&mut car.plain, PLAIN)] {
            speck(m);
            out.push(Structure { name: m.name.clone(), cast: false, footway: false, kit: None, material: material(finish), mesh: m.freeze() });
        }
        let dw = CAR_DOOR_M * 0.5;
        let leaf = |name: String, x: f64, o: Frame, z: f64, curtain: bool, speck_it: bool| {
            let mut d = MeshArrays::new(&name);
            door_leaf(&mut d, &o, x, z, curtain);
            if speck_it {
                speck(&mut d);
            }
            let mut mesh = d.freeze();
            mesh.tags = Some(door_tags(&o, &mesh, x - dw * 0.5));
            mesh
        };
        for (side, x) in [("l", -dw * 0.5), ("r", dw * 0.5)] {
            let mesh = leaf(format!("access:{}:lift-door-{side}", self.id), x, k, CAR_DEPTH_M * 0.5 - 0.03, true, true);
            out.push(Structure { name: mesh.name.clone(), cast: false, footway: false, kit: None, material: material(STEEL), mesh });
        }
        if self.landing_doors {
            for stop in [&self.bottom, &self.top] {
                let (sc, sf, sr) = stop.car();
                if doored.iter().any(|q| (q[0] - sc[0]).hypot(q[2] - sc[2]) < 0.3 && (q[1] - sc[1]).abs() < 0.3) {
                    continue;
                }
                let n = doored.len();
                doored.push(sc);
                let o = Frame { c: sc, r: sr, f: sf };
                for (side, x) in [("l", -dw * 0.5), ("r", dw * 0.5)] {
                    let mesh = leaf(format!("access:{}:lift-landing-{side}:{n}", self.id), x, o, CAR_DEPTH_M * 0.5 + 0.05 + 0.04, false, false);
                    out.push(Structure { name: mesh.name.clone(), cast: true, footway: false, kit: None, material: material(STEEL), mesh });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_car_is_lit_to_the_code_and_its_lenses_carry_their_lamps_flux() {
        // the threshold (the sill's middle, a face up), the floor's middle
        let threshold = direct_lux([0.0, 0.0, CAR_DEPTH_M * 0.5], [0.0, 1.0, 0.0]) + inter_reflected_lux();
        assert!(threshold >= THRESHOLD_LUX_MIN, "threshold {threshold:.0} lx");
        let floor = direct_lux([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]) + inter_reflected_lux();
        assert!((200.0..600.0).contains(&floor), "floor {floor:.0} lx");
        // a lens's luminance times its area times pi is its flux
        assert!((lamp_luminance() * PI * PI * LAMP_R_M * LAMP_R_M - LAMP_LM).abs() < 1e-6);
        // the lamps shine down: nothing on the ceiling
        assert!(direct_lux([0.0, CAR_HEIGHT_M - 0.001, 0.0], [0.0, -1.0, 0.0]) < 1.0);
        // the walls take about half the lamps' flux (the rest falls on the floor), over their larger area
        let walls = wall_mean_lux() - inter_reflected_lux();
        assert!((40.0..200.0).contains(&walls), "walls' direct {walls:.0} lx");
    }

    #[test]
    fn its_buttons_are_within_reach_and_the_emergency_row_is_high_enough() {
        let top = BUTTON_TOP_MAX_M - BUTTON_D_M * 0.5 - 0.005;
        assert!(top + BUTTON_D_M * 0.5 <= BUTTON_TOP_MAX_M);
        assert!(EMERGENCY_ROW_M >= 0.889);
        assert!(BUTTON_D_M >= 0.019);
        assert!((HANDRAIL_Y_M - 0.9).abs() <= 0.025 && (0.03..=0.045).contains(&HANDRAIL_D_M) && HANDRAIL_CLEAR_M >= 0.035);
    }

    #[test]
    fn the_finished_car_is_a_structure_a_finish_and_its_doors_carry_their_across_coordinate() {
        let stop = |y: f64| crate::access::Stop { feet: [10.0, y, 20.0], heading_deg: 30.0 };
        let mut lift = Lift::new("t", "top", stop(0.0), stop(6.0));
        lift.landing_doors = true;
        let s = lift.finished_car_structures(&mut vec![], 3);
        let names: Vec<&str> = s.iter().map(|s| s.name.as_str()).collect();
        for want in ["access:t:lift-car:steel", "access:t:lift-car:floor", "access:t:lift-car:lamp", "access:t:lift-car:plain", "access:t:lift-door-l", "access:t:lift-door-r", "access:t:lift-landing-l:0", "access:t:lift-landing-r:1"] {
            assert!(names.contains(&want), "{want} in {names:?}");
        }
        for st in &s {
            assert!(st.material.surface.as_deref().is_some_and(|k| k.starts_with("lift-")), "{} has a lift finish", st.name);
            let doors = st.name.contains(":lift-door-") || st.name.contains(":lift-landing-");
            assert_eq!(st.mesh.tags.is_some(), doors, "{}", st.name);
            if let Some(t) = &st.mesh.tags {
                assert!(t.iter().all(|&b| (1..=1 + DOOR_TAG_SPAN as i8).contains(&b)), "{}: tags in range", st.name);
                assert!(t.iter().any(|&b| b == 1) && t.iter().any(|&b| b == 1 + DOOR_TAG_SPAN as i8), "{}: both edges", st.name);
            }
        }
        // the car's parts stay within its shell at its stop (the specks aside)
        let (c, _, _) = lift.bottom.car();
        for st in s.iter().filter(|s| s.name.contains(":lift-car:")) {
            for p in st.mesh.positions.chunks_exact(3) {
                let (dx, dz, dy) = (p[0] as f64 - c[0], p[2] as f64 - c[2], p[1] as f64 - c[1]);
                if dy > CAR_HEIGHT_M + 1.0 {
                    continue;
                }
                assert!(dx.hypot(dz) < 1.4 && (-0.07..=CAR_HEIGHT_M + 0.07).contains(&dy), "{}: {p:?}", st.name);
            }
        }
    }
}
