//! Eight open barrel vaults meet the coffered canopy. The outer and inner
//! domes are independent shells. National Register 04000659 §7 gives 160 ft
//! across the rebuilt rotunda and 162 ft to its apex. The 90 ft clear span,
//! 117 ft 10 in ceiling and 56 ft 9 in inner order use the historical section
//! (Todd, The Story of the Exposition, vol. II ch. LVIII, as tabulated at
//! https://288days.com/places/palace-fine-arts.html). The SF Recreation &
//! Park plan locates the projecting bases outside the nominal drum diameter.

use super::{
    CENTRE, Frame, Palace,
    sculpture::{self, Figure},
};
/// `--palace-tones` on the command line (off).
pub(crate) fn tones() -> bool {
    std::env::args().fold(false, |on, a| match a.as_str() {
        "--palace-tones" => true,
        "--no-palace-tones" => false,
        _ => on,
    })
}

use crate::geometry::{Frozen, MeshArrays, V3, shade, srgb_hex};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

const FT: f64 = 0.3048;
const APEX: f64 = 162. * FT;
const CEILING: f64 = (117. + 10. / 12.) * FT;
const CLEAR: f64 = 45. * FT;
const CORNER: f64 = PI / 8.;
const DRUM: f64 = 80. * FT;
const INSIDE: f64 = 14.35;
const OUTSIDE: f64 = 21.45;
const SPRING: f64 = 19.45;
const RADIUS: f64 = 4.65;
const SOFFIT: f64 = 25.35;
const PLINTH: f64 = 6.1;

fn axis(i: usize) -> f64 {
    (-7.0_f64).atan2(43.7) + i as f64 * FRAC_PI_4 - FRAC_PI_2
}

pub(super) fn build(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64) -> f64 {
    let [x, z] = eo_data::groundscale::plan(CENTRE);
    let centre = [x, ground(x, z) + 0.19, z];
    for i in 0..8 {
        let bay = Frame { base: centre, yaw: axis(i) };
        arch(p, bay);
        attic(p, bay, i);
        let pier = Frame { base: centre, yaw: bay.yaw + CORNER };
        support(p, pier, i);
    }
    pavement(p, centre, ground);
    canopy(&mut p.trim, centre);
    roof(p, centre);
    centre[1]
}

fn support(p: &mut Palace, f: Frame, index: usize) {
    let buff = srgb_hex(0xb79a7b);
    let light = srgb_hex(0xcfb69a);
    let stone = srgb_hex(0xa88b70);
    let inner_height = 56.75 * FT;
    let inner = CLEAR + 1.06;
    p.column(f.at(0., 0., inner), f.yaw, inner_height, 1.06, srgb_hex(0xaf9378));
    // Inner impost, winged figure and the backing of its niche.
    for (y, h, w) in [(inner_height, 0.36, 3.65), (inner_height + 0.36, 1.56, 3.28), (inner_height + 1.92, 0.26, 3.92)] {
        f.slab(&mut p.trim, [0., y, inner], [w, h, 3.25], buff);
    }
    f.slab(&mut p.trim, [0., SPRING, inner - 0.48], [3.65, 0.38, 3.28], light);
    sculpture::figure(&mut p.trim, f.at(0., SPRING + 0.38, inner - 1.36), f.yaw + PI, 15. * FT, Figure::Priestess, light);

    // Rusticated podium with projecting courses. The two shafts rise from a
    // single base, separated by an exposed strip of the pier behind them.
    let outer = DRUM - 1.52;
    p.block(f.at(0., -0.9, outer), f.yaw, 8.26, 5.82, PLINTH + 0.9, stone);
    for (y, h, w, d) in [
        (0., 0.52, 8.74, 6.12),
        (0.52, 0.22, 8.50, 6.01),
        (4.99, 0.25, 8.54, 6.04),
        (5.38, 0.34, 8.84, 6.36),
        (5.92, 0.18, 8.59, 6.12),
    ] {
        f.slab(&mut p.trim, [0., y, outer], [w, h, d], if y == 0. { stone } else { light });
    }
    for sign in [-1., 1.] {
        let rose = shade(srgb_hex(0xaf8378), 1. + 0.039 * (index as f64 * 1.3 + sign).cos());
        p.column(f.at(sign * 2.28, PLINTH, outer), f.yaw, SOFFIT - PLINTH, 1.19, rose);
        let ledge = f.at(sign * 3.55, -0.7, 26.11);
        p.block(ledge, f.yaw, 2.08, 2.76, 5.66, stone);
        f.slab(&mut p.trim, [sign * 3.55, 4.96, 26.11], [2.36, 0.32, 3.07], light);
        p.urn(f.at(sign * 3.55, 5.28, 26.36), 3.55);
    }
    // The western two apses are rounded, the other six piers step out
    // towards the water (Engineering + Use Study, site plan p. 9).
    let (length, width) = if matches!(index, 3 | 4) {
        (2.65, 4.15)
    } else {
        stepped_planter(p, f, index);
        (1.95, 3.75)
    };
    let course = |projection: f64| {
        (0..=20)
            .map(|k| {
                let a = k as f64 * PI / 20.;
                let [x, _, z] = f.at((width + projection) * a.cos(), 0., 25.34 + (length + projection) * a.sin());
                [x, z]
            })
            .collect::<Vec<_>>()
    };
    let y = f.base[1];
    let ring = course(0.);
    let lip = course(0.17);
    p.stone.prism(&lip, y - 0.96, y + 0.44, shade(stone, 0.71), false, false);
    p.trim.loft(&lip, y + 0.44, &ring, y + 0.56, buff, false);
    for i in 0..3 {
        let base = y + 0.56 + 0.67 * i as f64;
        p.stone.prism(&ring, base, base + 0.64, shade(stone, 0.91 + i as f64 * 0.045), false, false);
        p.stone.prism(&ring, base + 0.64, base + 0.67, shade(stone, 0.52), false, false);
    }
    p.trim.loft(&ring, y + 2.57, &lip, y + 2.73, buff, false);
    p.trim.prism(&lip, y + 2.73, y + 2.98, light, true, false);
    p.barrier(&lip, y - 0.96, y + 2.98);

    // Projecting blocks return around the corner of the octagon.
    for (y, h, w, d, col) in [
        (SOFFIT, 0.49, 8.06, 4.37, light),
        (25.84, 2.21, 7.81, 4.2, buff),
        (28.05, 0.29, 8.18, 4.36, light),
        (28.34, 0.82, 8.03, 4.18, stone),
        (29.16, 0.45, 8.58, 4.92, light),
        (29.61, 0.48, 8.32, 4.51, buff),
        (30.09, 0.27, 8.8, 5.08, light),
    ] {
        f.slab(&mut p.trim, [0., y, outer - 0.64], [w, h, d], col);
    }
    // Rosettes on the projecting frieze. The petals stand proud of the
    // panel so that the cast relief takes the same light as the capitals.
    let face = outer + 1.46;
    for y in [25.95, 27.76] {
        f.slab(&mut p.trim, [0., y, face], [7.81, 0.16, 0.33], light);
    }
    for k in -2..=2 {
        let pt = |a: f64, r: f64, depth| f.at(k as f64 * 1.49 + r * a.cos(), 27. + r * a.sin(), face + depth);
        let boss = pt(0., 0., 0.27);
        for j in 0..8 {
            let a = j as f64 * FRAC_PI_4;
            let tip = pt(a, 0.67, 0.025);
            let ridge = pt(a, 0.41, 0.22);
            let l = pt(a - CORNER, 0.36, 0.);
            let r = pt(a + CORNER, 0.36, 0.);
            p.trim.tri(boss, l, ridge, buff);
            p.trim.tri(boss, ridge, r, buff);
            p.trim.tri(l, tip, ridge, light);
            p.trim.tri(ridge, tip, r, light);
        }
    }
    let niche = outer + 0.65;
    f.slab(&mut p.trim, [0., 30.36, niche - 1.28], [5.82, 7.28, 2.13], stone);
    for sign in [-1., 1.] {
        f.slab(&mut p.trim, [sign * 2.06, 30.36, niche], [1.05, 7.32, 1.79], buff);
        for y in [30.36, 31.05, 36.98, 37.39] {
            f.slab(&mut p.trim, [sign * 2.06, y, niche], [1.42, 0.32, 2.12], light);
        }
        p.urn(f.at(sign * 1.94, 38.32, niche), 1.48);
    }
    f.slab(&mut p.trim, [0., 37.68, niche], [5.95, 0.64, 2.33], light);
    f.slab(&mut p.trim, [0., 30.36, niche], [3.45, 0.52, 2.46], light);
    sculpture::figure(&mut p.trim, f.at(0., 30.88, niche + 0.42), f.yaw, 6.08, Figure::Attic, light);
}

// The three reflected pairs have different returns. The east pair curves
// away from the entrance, the other four extend towards the lagoon inlets.
// Sections in the local pier frame from the 2013 site plan, p. 9. The
// heights of the individual planter courses are estimated from the podium.
fn stepped_planter(p: &mut Palace, f: Frame, index: usize) {
    let mirror = if matches!(index, 0 | 2 | 6) { -1. } else { 1. };
    let sections = if matches!(index, 0 | 7) {
        [
            [-5.35, 25.3, 4.1, 25.3],
            [-4.91, 27., 4.4, 26.8],
            [-4.1, 28.42, 4.61, 27.9],
            [-3.12, 29.5, 4.94, 29.3],
            [-2.07, 30.31, 5.42, 30.37],
            [-0.88, 31.1, 5.83, 31.28],
        ]
    } else {
        [
            [-2.23, 25.3, 4.2, 25.3],
            [-1.64, 27.7, 3.88, 26.9],
            [-1.56, 29.77, 3.72, 28.4],
            [-1.14, 32.08, 3.85, 30.05],
            [-0.26, 34.05, 4.26, 31.6],
            [1.03, 36.01, 4.76, 32.72],
        ]
    };
    let stone = srgb_hex(0xac8f70);
    let lip = srgb_hex(0xc6ac88);
    for (k, pair) in sections.windows(2).enumerate() {
        let [a, b, c, d] = pair[0];
        let [e, h, g, j] = pair[1];
        let ring = [[a, b], [c, d], [g, j], [e, h]].map(|[u, v]| {
            let [x, _, z] = f.at(mirror * u, 0., v);
            [x, z]
        });
        let y = f.base[1];
        let top = y + 2.52 - 0.43 * k as f64;
        p.stone.prism(&ring, y - 1.2, top - 0.16, shade(stone, 1. - 0.048 * k as f64), false, false);
        p.trim.prism(&ring, top - 0.16, top, lip, true, false);
        p.barrier(&ring, y - 1.2, top);
    }
}

// Local x along the arch, d through the vault. Adjacent bays share the
// radial seam of each triangular pier, leaving the full passage open.
fn arch(p: &mut Palace, f: Frame) {
    let sand = srgb_hex(0xb69879);
    let cast = srgb_hex(0xc6ac8c);
    let reveal = srgb_hex(0xb48b68);
    let half = |d: f64| d * CORNER.tan();
    let [_, y, _] = f.base;
    for sign in [-1., 1.] {
        let ring = [(RADIUS, INSIDE), (half(INSIDE), INSIDE), (half(OUTSIDE), OUTSIDE), (RADIUS, OUTSIDE)].map(|(u, d)| {
            let [x, _, z] = f.at(sign * u, 0., d);
            [x, z]
        });
        let step = (SOFFIT + 0.86) / 18.;
        for k in 0..18 {
            let base = y - 0.86 + k as f64 * step;
            let tone = 1. + 0.041 * (2.35 * k as f64 + f.yaw).sin();
            p.stone.prism(&ring, base, base + step - 0.027, shade(sand, tone), false, false);
            p.stone.prism(&ring, base + step - 0.027, base + step, shade(sand, 0.57), false, false);
        }
        p.barrier(&ring, y - 0.86, y + SPRING);
        for d in [INSIDE + 0.57, OUTSIDE - 0.57] {
            f.slab(&mut p.trim, [sign * (RADIUS + 0.45), 0., d], [1.27, SPRING, 1.35], sand);
        }
        for (bottom, h, w) in [
            (0., 0.65, 0.34),
            (0.65, 0.22, 0.46),
            (SPRING - 0.96, 0.28, 0.19),
            (SPRING - 0.68, 0.47, 0.28),
            (SPRING - 0.21, 0.21, 0.49),
        ] {
            f.slab(&mut p.trim, [sign * RADIUS, bottom, (INSIDE + OUTSIDE) / 2.], [2. * w, h, OUTSIDE - INSIDE + 0.47], cast);
        }
    }

    let pt = |a: f64, r: f64, d: f64| f.at(r * a.cos(), SPRING + r * a.sin(), d);
    let segments = 32;
    let m = &mut p.trim;
    for i in 0..segments {
        let a = i as f64 * PI / segments as f64;
        let b = (i + 1) as f64 * PI / segments as f64;
        let col = shade(sand, 1. + 0.028 * ((i / 2) as f64 * 2.1).sin());
        // Barrel's inner surface normal points down at the crown.
        m.quad(pt(a, RADIUS, INSIDE), pt(a, RADIUS, OUTSIDE), pt(b, RADIUS, OUTSIDE), pt(b, RADIUS, INSIDE), col);
        for (d, sign) in [(INSIDE, -1.), (OUTSIDE, 1.)] {
            let (a, b) = if sign > 0. { (a, b) } else { (b, a) };
            let top = |t: f64| f.at(RADIUS * t.cos(), SOFFIT, d);
            m.quad(pt(b, RADIUS, d), pt(a, RADIUS, d), top(a), top(b), sand);
            // The archivolt steps out of the spandrel, with real returns
            // along both edges that catch grazing sun under the cornice.
            for pair in
                [(0., 0.), (0., 0.32), (0.18, 0.32), (0.23, 0.18), (0.61, 0.18), (0.69, 0.37), (0.86, 0.37), (0.91, 0.)].windows(2)
            {
                let q = |t, v: (f64, f64)| pt(t, RADIUS + v.0, d + sign * v.1);
                m.quad(q(b, pair[0]), q(a, pair[0]), q(a, pair[1]), q(b, pair[1]), cast);
            }
        }
        for d in [INSIDE + 0.6, (INSIDE + OUTSIDE) * 0.5, OUTSIDE - 0.6] {
            for edge in [(RADIUS, d - 0.19), (RADIUS - 0.22, d - 0.15), (RADIUS - 0.22, d + 0.15), (RADIUS, d + 0.19)].windows(2) {
                let q = |t, v: (f64, f64)| pt(t, v.0, v.1);
                m.quad(q(a, edge[0]), q(a, edge[1]), q(b, edge[1]), q(b, edge[0]), cast);
            }
        }
    }
    for d in [INSIDE, OUTSIDE] {
        f.slab(m, [0., SPRING + RADIUS - 0.23, d], [0.98, 1.34, 0.96], cast);
    }
    // Recessed rectangular fields in the deep soffit.
    for i in 0..12 {
        let a = (i as f64 + 0.5) * PI / 12.;
        m.beam(pt(a, RADIUS - 0.06, INSIDE + 0.61), pt(a, RADIUS - 0.06, OUTSIDE - 0.61), 0.16, 0.16, reveal);
    }
}

// One sector of the octagonal entablature. Sweeping a section closes
// the outside, underside and inner reveal at their common mitres.
fn attic(p: &mut Palace, f: Frame, bay: usize) {
    let sand = srgb_hex(0xb6997c);
    let light = srgb_hex(0xc8ad90);
    let recess = srgb_hex(0xb9906a);
    let m = &mut p.trim;
    let section = [
        (INSIDE, SOFFIT),
        (OUTSIDE, SOFFIT),
        (OUTSIDE + 0.4, 25.6),
        (OUTSIDE + 0.4, 25.93),
        (21.67, 26.04),
        (21.67, 28.3),
        (22., 28.3),
        (22., 28.55),
        (22.48, 28.79),
        (22.48, 29.22),
        (22.99, 29.22),
        (23.17, 29.74),
        (23.17, 30.02),
        (22.84, 30.25),
        (21.62, 30.25),
        (21.62, 36.98),
        (22.06, 37.21),
        (22.06, 37.6),
        (22.43, 37.69),
        (22.43, 38.19),
        (21.05, 38.19),
        (21.05, 38.8),
        (20.73, 39.03),
        (19.42, 39.03),
        (19.42, 37.76),
        (17.95, 37.76),
        (INSIDE, 37.76),
        (INSIDE, SOFFIT),
    ];
    for pair in section.windows(2) {
        let pt = |sign, v: (f64, f64)| f.at(sign * CORNER.tan() * v.0, v.1, v.0);
        let c = if (pair[1].1 - pair[0].1).abs() < 0.54 { light } else { sand };
        m.quad(pt(-1., pair[0]), pt(1., pair[0]), pt(1., pair[1]), pt(-1., pair[1]), c);
    }
    for i in -9..=9 {
        f.slab(m, [i as f64 * 0.81, 28.66, 22.32], [0.39, 0.58, 0.94], light);
    }
    // Cast relief, recessed against the projecting naos frame.
    let w = 10.8;
    let h = 4.3;
    let y = 31.58;
    f.slab(m, [0., y - 0.04, 21.66], [w + 0.12, h + 0.08, 0.14], recess);
    sculpture::relief(m, f.at(0., y, 21.73), f.yaw, w, h, bay, light);
    for (inset, t, depth) in [(0., 0.19, 0.53), (0.19, 0.21, 0.36), (0.40, 0.16, 0.65)] {
        for sign in [-1., 1.] {
            f.slab(m, [sign * (w / 2. + inset + t * 0.5), y - inset, 21.62], [t, h + 2. * inset, depth * 2.], light);
            f.slab(
                m,
                [0., y + h * 0.5 + sign * (h * 0.5 + inset + t * 0.5) - t * 0.5, 21.62],
                [w + 2. * (inset + t), t, depth * 2.],
                light,
            );
        }
    }
    for sign in [-1., 1.] {
        f.slab(m, [sign * 6.5, 30.25, 21.68], [0.91, 7., 1.2], sand);
        for y in [30.25, 30.82, 36.41, 36.95] {
            f.slab(m, [sign * 6.5, y, 21.88], [1.25, 0.35, 1.52], light);
        }
        f.slab(m, [sign * 6.5, 37.52, 21.91], [1.34, 0.8, 1.74], light);
    }
}

fn roof(p: &mut Palace, [x, y, z]: V3) {
    let rim = 19.72;
    let eave = 38.76;
    let height = APEX - eave;
    let sphere = (rim * rim + height * height) / (2. * height);
    let top = y + APEX;
    // (`--palace-tones`) the dome as it was repainted: a dull orange, not rose
    let toned = tones();
    let rose = srgb_hex(if toned { 0x9f6546 } else { 0x9e726b });
    let seam = srgb_hex(if toned { 0xb07a5c } else { 0xb58b7e });
    let point = |a: f64, r: f64, lift: f64| [x + r * a.cos(), top - sphere + (sphere * sphere - r * r).sqrt() + lift, z + r * a.sin()];
    let m = &mut p.dome;
    // Smooth spherical cap in radial sheets. Each sheet has one standing
    // seam, stopping short of the crown so all meridians meet cleanly.
    for i in 0..64 {
        let a = i as f64 * TAU / 64.;
        let c = shade(rose, 1. + 0.047 * (i as f64 * 1.91).sin());
        for k in 0..=14 {
            let r = rim * k as f64 / 14.;
            for j in 0..=2 {
                let b = a + j as f64 * TAU / 128.;
                let v = point(b, r, 0.);
                let n = [v[0] - x, v[1] - top + sphere, v[2] - z];
                let idx = m.vertex(v, n, c);
                if k > 0 && j > 0 {
                    m.tri_idx(idx - 4, idx, idx - 1);
                    if k > 1 {
                        m.tri_idx(idx - 4, idx - 3, idx);
                    }
                }
            }
        }
        // Append only after all indexed rings, so beam vertices can never
        // become the previous ring for one of the sheet's triangles.
        for k in 3..=14 {
            let r = rim * k as f64 / 14.;
            m.beam(point(a, r - rim / 14., 0.02), point(a, r, 0.02), 0.085, 0.064, seam);
        }
    }
}

fn canopy(m: &mut MeshArrays, [x, y, z]: V3) {
    // Concentric rows of sunken, bevelled ceiling panels, laid out on
    // the intrados itself. No black cap or painted shadow in the opening.
    let edge = srgb_hex(0xd0aa77);
    let recess = srgb_hex(0x9f7857);
    let field = srgb_hex(0xc3996f);
    let radius = INSIDE / CORNER.cos();
    let rise = CEILING - SOFFIT;
    let sphere = (radius * radius + rise * rise) / (2. * rise);
    let point =
        |a: f64, r: f64, lift: f64| [x + r * a.cos(), y + CEILING - sphere + (sphere * sphere - r * r).sqrt() + lift, z + r * a.sin()];
    for (ri, ro, count) in [(1.6, 4.8, 8), (4.8, 8.25, 16), (8.25, 11.52, 24), (11.52, 13.96, 32), (13.96, radius, 32)] {
        for i in 0..count {
            let da = TAU / count as f64;
            let a = axis(0) + CORNER + i as f64 * da;
            let corners = |inset: f64, h: f64| {
                let u = inset * da;
                let dr = (ro - ri) * inset;
                [point(a + u, ri + dr, h), point(a + u, ro - dr, h), point(a + da - u, ro - dr, h), point(a + da - u, ri + dr, h)]
            };
            let mut prev = corners(0., 0.);
            for (inset, h, c) in [(0.06, -0.04, edge), (0.09, 0.18, recess), (0.13, 0.18, edge), (0.18, 0.44, recess)] {
                let next = corners(inset, h);
                for j in 0..4 {
                    let k = (j + 1) % 4;
                    m.quad(prev[j], prev[k], next[k], next[j], c);
                }
                prev = next;
            }
            m.quad(prev[0], prev[1], prev[2], prev[3], field);
        }
    }
    // Close the changing counts between adjacent coffer rings with a
    // continuous backing, and seat the canopy against the octagonal drum.
    for i in 0..96 {
        let a = i as f64 * TAU / 96.;
        let b = (i + 1) as f64 * TAU / 96.;
        m.tri(point(a, 0., 0.), point(a, 1.61, 0.), point(b, 1.61, 0.), edge);
        for (ri, ro) in [(1.32, 4.8), (4.8, 8.25), (8.25, 11.52), (11.52, 13.96), (13.96, radius + 0.2)] {
            m.quad(point(a, ri, 0.72), point(a, ro, 0.72), point(b, ro, 0.72), point(b, ri, 0.72), field);
        }
        m.quad(point(a, radius, 0.), point(a, radius + 0.36, 0.8), point(b, radius + 0.36, 0.8), point(b, radius, 0.), edge);
    }
}

fn pavement(p: &mut Palace, centre: V3, ground: &dyn Fn(f64, f64) -> f64) {
    // The rotunda apron extends through the eight portals. The last course
    // meets the drawn ground, keeping the route level under the vault.
    let pale = srgb_hex(0xd0bba0);
    let dark = srgb_hex(0xa78e74);
    for bay in 0..8 {
        let f = Frame { base: centre, yaw: axis(bay) };
        let at = |u: f64, d: f64| f.at(u * CORNER.tan() * d, 0., d);
        for j in 0..8 {
            let a = j as f64 / 4. - 1.;
            let b = a + 0.25;
            let m = &mut p.floor;
            m.tri(centre, at(a, 2.), at(b, 2.), dark);
            for (r, s, c) in [
                (2., 2.4, pale),
                (2.4, 2.55, dark),
                (2.55, 11.8, pale),
                (11.8, 12.15, dark),
                (12.15, 13.45, pale),
                (13.45, 14.35, dark),
            ] {
                m.quad(at(a, r), at(a, s), at(b, s), at(b, r), c);
            }
        }
        let mut prev = [at(-1., INSIDE), at(1., INSIDE)];
        for d in [OUTSIDE, 25., 27.2, 28.5] {
            let next = [-1., 1.].map(|s| {
                let mut v = f.at(s * (if d > OUTSIDE { 3.95 } else { 5.97 }), 0., d);
                if d > OUTSIDE {
                    let t = (d - OUTSIDE) / (28.5 - OUTSIDE);
                    v[1] += t * (ground(v[0], v[2]) + 0.025 - v[1]);
                }
                v
            });
            p.floor.quad(prev[0], next[0], next[1], prev[1], pale);
            prev = next;
        }
    }
}

// Approximate each open arch by an equal-area rectangular aperture. Its
// projected solid angle controls *indirect* light on the inner order and
// coffers. The real arch mesh casts moving sun shadows in the cascades.
pub(super) fn sky_visibility(stone: &mut Frozen, trim: &mut Frozen, level: f64) {
    let [x, z] = eo_data::groundscale::plan(CENTRE);
    let portals = std::array::from_fn::<_, 8, _>(|i| {
        let f = Frame { base: [x, level, z], yaw: axis(i) };
        let h = SPRING + PI * RADIUS * 0.25;
        [f.at(-RADIUS, 0., OUTSIDE), f.at(RADIUS, 0., OUTSIDE), f.at(RADIUS, h, OUTSIDE), f.at(-RADIUS, h, OUTSIDE)]
    });
    for m in [stone, trim] {
        let sky = m
            .positions
            .chunks_exact(3)
            .zip(m.normals.chunks_exact(3))
            .map(|(v, n)| {
                let r = (v[0] as f64 - x).hypot(v[2] as f64 - z);
                if r >= OUTSIDE || v[1] as f64 > level + CEILING + 1. {
                    return 1.;
                }
                let v = [v[0] as f64, v[1] as f64, v[2] as f64];
                let n = [n[0] as f64, n[1] as f64, n[2] as f64];
                let aperture = portals.iter().map(|q| crate::access_sky::form_factor(v, n, q)).sum::<f64>();
                let indirect = (0.23 + aperture).min(1.);
                let exposed = ((r - INSIDE) / (OUTSIDE - INSIDE)).clamp(0., 1.);
                (indirect + (1. - indirect) * exposed) as f32
            })
            .collect();
        m.sky = Some(sky);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{cross, sub};

    #[test]
    fn palace_rotunda_has_eight_clear_passages_and_a_measured_crown() {
        let site = crate::palace::generate(&|_, _| 1.4, None, false);
        let [x, z] = eo_data::groundscale::plan(CENTRE);
        let floor = site.floor.positions[1] as f64;
        assert!((floor - 1.59).abs() < 0.001);
        assert!((site.dome.max_y - floor - 49.3776).abs() < 0.001);
        for i in 0..8 {
            // Intersect the route at shoulder height with every solid support.
            // The axis must pass right through and the pier next to it must stop it.
            let blocked = |angle: f64| {
                let (s, c) = angle.sin_cos();
                site.barrier.iter().any(|tri| {
                    let pts = tri.map(|v| {
                        let (u, d) = (v[0] as f64 - x, v[2] as f64 - z);
                        [u * c + d * s, v[1] as f64 - floor - 1.4, d * c - u * s]
                    });
                    (0..3).all(|k| {
                        let (lo, hi) = if k == 2 { (0., 28.) } else { (0., 0.) };
                        pts.iter().any(|v| v[k] <= hi) && pts.iter().any(|v| v[k] >= lo)
                    })
                })
            };
            assert!(!blocked(axis(i)), "arch {i} obstructed");
            assert!(blocked(axis(i) + CORNER), "pier {i} has no collision");
        }
        for m in [&site.stone, &site.trim, &site.floor, &site.dome] {
            assert_eq!(m.positions.len(), m.normals.len());
            assert_eq!(m.positions.len(), m.colors.len());
            for t in m.indices.chunks_exact(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| {
                    let j = i as usize * 3;
                    [m.positions[j] as f64, m.positions[j + 1] as f64, m.positions[j + 2] as f64]
                });
                let normal = cross(sub(b, a), sub(c, a));
                assert!(normal.iter().any(|v| v.abs() > 1e-10), "{} collapsed {t:?}", m.name);
                if std::ptr::eq(m, &site.floor) {
                    assert!(normal[1] > 0., "floor is wound down");
                }
            }
        }
    }
}
