//! Exhibition building behind the colonnades. Fit concentric arcs to the
//! 1:1 sf-city footprint 288371302. The closed shell keeps the original
//! solid collider and 45 ft ridge from National Register 04000659 §7 p. 3. For
//! the door groups, wood lattice, chimneys and raised roof monitor see
//! SF Recreation & Park's 2013 Engineering + Use Study (PDF pp. 48, 53,
//! 59–60). The grey membrane and roof lights are visible in USGS NAIP.
//! The open hall uses the section on p. 21 and framing on pp. 59–62,
//! together with the operator's dimensions and 2025 floor plans.
//! https://sfrecpark.org/DocumentCenter/View/14769/131121-FINAL-Phase-I-Report
//! https://palaceoffinearts.com/wp-content/uploads/sites/4/2025/04/PFA-Master-Floorplan.pdf
//! https://npu.co/wp-content/uploads/2023/10/Palace-of-Fine-Arts-Venue-Presentation.pdf p. 4

use super::{Frame, Palace};
use crate::geometry::{MeshArrays, Rgb, V3, shade, srgb_hex};
use std::f64::consts::{FRAC_PI_2, PI};

const EAST: f64 = 114.07;
const WEST: f64 = 156.74;
const MID: f64 = (EAST + WEST) / 2.;
const HALF_ARC: f64 = 61. * PI / 180.;
const RIDGE: f64 = 45. * 0.3048;

pub(super) fn build(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64) {
    let [x, z] = eo_data::groundscale::plan(super::CENTRE);
    let site = Frame { base: [x, ground(x, z), z], yaw: (-7.0_f64).atan2(43.7) };
    if super::event_hall() {
        return venue(p, site, ground);
    }
    let point = |t: f64, r: f64, y| site.at(61.6 - r * t.cos(), y, r * t.sin());
    let plaster = srgb_hex(0xcfb99a);
    let trim = srgb_hex(0xe0cfb3);
    let roof = srgb_hex(0x87817c);
    let vent = srgb_hex(0x504d46);
    // Sweep two stucco walls and their cornices under the steel-deck roof.
    // The original truss rhythm is 38 feet on centre along the middle arc.
    let bays = (2. * HALF_ARC * MID / (38. * 0.3048)).round() as usize;
    let sections = bays * 4;
    // The ends step back at the doors. Terminate the sweep inside those
    // end walls, so the raised roof does not project across either entry.
    let roof_arc = HALF_ARC - (2.0 / EAST).asin();
    for i in 0..sections {
        let angle = |j| roof_arc * (2. * j as f64 / sections as f64 - 1.);
        let (a, b) = (angle(i), angle(i + 1));
        let band = |m: &mut MeshArrays, r, h, r1, h1, c| {
            m.quad(point(a, r, h), point(a, r1, h1), point(b, r1, h1), point(b, r, h), c);
        };
        for (r, sign) in [(EAST, -1.), (WEST, 1.)] {
            let profile = [
                (0.12, -1.8),
                (0.12, 0.47),
                (0., 0.55),
                (0., 10.56),
                (0.25, 10.69),
                (0.25, 11.18),
                (0.57, 11.38),
                (0.57, 11.58),
                (0., 11.58),
            ];
            for (j, pair) in profile.windows(2).enumerate() {
                let ((u, y), (v, h)) = if sign < 0. { (pair[0], pair[1]) } else { (pair[1], pair[0]) };
                let color = match j {
                    0 => shade(plaster, 0.77),
                    2 => plaster,
                    _ => trim,
                };
                band(&mut p.trim, r + sign * u, y, r + sign * v, h, color);
            }
        }
        let coating = shade(roof, if i % 4 == 0 { 0.955 } else { 1. });
        let left = MID - 3.2;
        let right = MID + 3.2;
        band(&mut p.dome, EAST, 11.58, left, RIDGE, coating);
        band(&mut p.dome, left, RIDGE, left, RIDGE + 1.14, vent);
        band(&mut p.dome, left, RIDGE + 1.14, MID, RIDGE + 1.42, roof);
        band(&mut p.dome, MID, RIDGE + 1.42, right, RIDGE + 1.14, roof);
        band(&mut p.dome, right, RIDGE + 1.14, right, RIDGE, vent);
        band(&mut p.dome, right, RIDGE, WEST, 11.58, coating);
    }

    for sign in [-1., 1.] {
        let end = HALF_ARC * sign;
        let edge = Frame { base: point(end, MID, 0.), yaw: site.yaw - end + if sign < 0. { PI } else { 0. } };
        let f = Frame { base: edge.at(0., 0., -1.96), ..edge };
        f.slab(&mut p.trim, [0., -1.8, -2.9], [WEST - EAST, 17.2, 5.8], plaster);
        f.slab(&mut p.trim, [0., 14.28, -2.9], [WEST - EAST + 0.95, 0.74, 6.75], trim);
        for dx in [-1., 1.] {
            f.slab(&mut p.trim, [dx * 15.8, -1.8, 0.98], [11., 17.2, 1.96], plaster);
            f.slab(&mut p.trim, [dx * 15.8, 14.28, 1.25], [11.95, 0.74, 2.45], trim);
        }
        for i in -2..=2 {
            let entrance = Frame { base: f.at(i as f64 * 3.38, 0., 0.), ..f };
            portal(&mut p.trim, entrance, 2., 3.5, false);
        }

        let wall = |t, r, dir| Frame { base: point(t, r, 0.), yaw: site.yaw - t - dir * FRAC_PI_2 };
        for angle in [26., 36., 46., 56.] {
            portal(&mut p.trim, wall(sign * angle * PI / 180., EAST, 1.), 3.1, 5.1, true);
        }
        for angle in [10., 31., 47.] {
            let f = wall(sign * angle * PI / 180., WEST, -1.);
            f.slab(&mut p.trim, [0., -1.8, 0.42], [3.25, 5.3, 1.06], plaster);
            f.slab(&mut p.trim, [0., 3.5, 0.34], [2.1, 8.7, 0.91], plaster);
            f.slab(&mut p.trim, [0., 12.2, 0.34], [2.5, 0.34, 1.37], trim);
        }
        let r = if sign > 0. { EAST } else { WEST };
        for i in -1..=1 {
            let middle = i == 0;
            let f = wall(i as f64 * 8.25 / r, r, sign);
            portal(&mut p.trim, f, if middle { 4.45 } else { 3.65 }, if middle { 7.56 } else { 6.35 }, sign > 0.);
        }
        // One pair at the centre and another on either side. Two of the
        // southern theatre's skylights were painted over.
        for i in [-1, 0, 1] {
            let t = i as f64 * 0.65;
            let f = wall(t, MID + 11.5 * sign, -1.);
            let glass = srgb_hex(if i > 0 { 0xae9e91 } else { 0x778588 });
            for j in -3..=3 {
                let x = j as f64 * 1.35;
                f.slab(&mut p.dome, [x, 11.75, 0.], [1.27, 1.69, 6.7], glass);
            }
        }
    }
}

// The three central portals line up with the rotunda. The east doors have
// green-painted wood grilles over dark panels (assessment figs. 18, 20).
fn portal(m: &mut MeshArrays, f: Frame, w: f64, h: f64, grille: bool) {
    let jamb = srgb_hex(0xbca689);
    let frame = srgb_hex(0x396759);
    f.slab(m, [0., -0.6, 0.08], [w, h + 0.6, 0.19], srgb_hex(0x253c38));
    for sign in [-1., 1.] {
        f.slab(m, [sign * (w * 0.5 + 0.19), -0.6, 0.14], [0.38, h + 0.6, 0.43], jamb);
    }
    f.slab(m, [0., h, 0.14], [w + 0.76, 0.41, 0.43], jamb);
    let rows = (h / (w * 0.25)).round() as usize;
    for i in -2..=2 {
        f.slab(m, [w * 0.25 * i as f64, -0.37, 0.19], [0.085, h + 0.37, 0.08], frame);
    }
    for i in 0..rows {
        let y = h * i as f64 / rows as f64;
        f.slab(m, [0., y, 0.19], [w, 0.1, 0.07], frame);
        if grille {
            for j in -2..2 {
                let x = w * 0.25 * j as f64;
                for side in [-1., 1.] {
                    let p = |u, v| f.at(x + w * (1. + 0.92 * v * side) / 8. + u, y + (v + 1.) * 0.5 * h / rows as f64, 0.207);
                    m.quad(p(-0.04, -1.), p(0.04, -1.), p(0.04, 1.), p(-0.04, 1.), frame);
                }
            }
        }
    }
}

const FT: f64 = 0.3048;
const DEG: f64 = PI / 180.;
const END: f64 = HALF_ARC - 30. * FT / MID;
const DIVIDER: f64 = 28.1 * DEG;
const ENTRANCE: f64 = 4.33 * DEG;
const BAY: f64 = 38. * FT / MID;
const EAVE: f64 = 37. * FT;
const RIDGE_PIN: f64 = 47.25 * FT;
const PEAK: f64 = 55. * FT;
const PIN: f64 = 134.5 * FT * 0.5;
const MEZZ: f64 = 15.5 * FT;

// The plan's axis is the rotunda centreline. Positive angles go south,
// local x runs towards the lagoon, z along the hall towards the theatre.
fn station(site: Frame, t: f64, r: f64) -> Frame {
    Frame { base: site.at(61.6 - r * t.cos(), 0., r * t.sin()), yaw: site.yaw - t }
}

fn edge(p: &mut Palace, a: V3, b: V3, height: f64) {
    let up = |[x, y, z]: V3, dy: f64| [x as f32, (y + dy) as f32, z as f32];
    let (a, b, c, d) = (up(a, 0.), up(b, 0.), up(b, height), up(a, height));
    p.barrier.extend([[a, b, c], [a, c, d]]);
}

fn solid(p: &mut Palace, f: Frame, [x, y, z]: V3, [w, h, d]: V3, color: Rgb) {
    p.block(f.at(x, y, z), f.yaw, w, d, h, color);
}

fn venue(p: &mut Palace, mut site: Frame, ground: &dyn Fn(f64, f64) -> f64) {
    // One concrete slab on grade. Keep the finished floor above the DEM
    // over the entire public space, then tie each threshold back to grade.
    let mut high = f64::NEG_INFINITY;
    for i in -30..=14 {
        for j in 0..=8 {
            let [x, _, z] = station(site, i as f64 * 2. * DEG, EAST + (WEST - EAST) * j as f64 / 8.).base;
            high = high.max(ground(x, z));
        }
    }
    site.base[1] = high + 0.14;
    let plaster = srgb_hex(0xd3bca0);
    let coping = srgb_hex(0xe4d1b2);
    let steel = srgb_hex(0x424848);
    let floor = srgb_hex(0x8b8780);

    // Physically cut the doors through both skins and the collision wall.
    let doors = [(EAST, ENTRANCE, 21. * FT, 10.75 * FT), (WEST, 0., 24. * FT, 13. * FT)];
    let mut cuts = vec![-END, DIVIDER, END];
    for (r, t, w, _) in doors {
        let half = (w * 0.5 / r).asin();
        cuts.extend([t - half, t + half]);
    }
    cuts.sort_by(f64::total_cmp);
    for pair in cuts.windows(2) {
        // Each straight threshold shares its entire chord with one floor
        // face. A tangent across several arc samples leaves a crack at the
        // outer loading gate or an overlap at the inner entrance.
        let across_door = doors.iter().any(|&(_, t, _, _)| pair[0] < t && t < pair[1]);
        let n = if across_door { 1 } else { ((pair[1] - pair[0]) / (1.45 * DEG)).ceil() as usize };
        for i in 0..n {
            let angle = |j| pair[0] + (pair[1] - pair[0]) * j as f64 / n as f64;
            let (a, b) = (angle(i), angle(i + 1));
            let point = |t, r, y| station(site, t, r).at(0., y, 0.);
            let band = |m: &mut MeshArrays, r, y, r1, y1, c| {
                m.quad(point(a, r, y), point(a, r1, y1), point(b, r1, y1), point(b, r, y), c);
            };
            if a < DIVIDER - 1e-7 {
                band(&mut p.floor, EAST, 0., WEST, 0., floor);
            }
            for (r, t, w, h) in doors {
                let sign = if r == EAST { -1. } else { 1. };
                let open = ((a + b) * 0.5 - t).abs() < (w * 0.5 / r).asin();
                let y0 = if open { h } else { -1.6 };
                let inside = r - sign * 0.32;
                let wall = |m: &mut MeshArrays, u, y, v, y1, c| {
                    if sign < 0. {
                        band(m, u, y, v, y1, c);
                    } else {
                        band(m, v, y1, u, y, c);
                    }
                };
                wall(&mut p.trim, r, y0, r, EAVE, plaster);
                wall(&mut p.trim, inside, EAVE, inside, y0, srgb_hex(0xe5dfd3));
                wall(&mut p.trim, r, EAVE, r + sign * 0.56, EAVE + 0.22, coping);
                wall(&mut p.trim, r + sign * 0.56, EAVE + 0.22, r + sign * 0.56, EAVE + 0.37, coping);
                wall(&mut p.trim, r + sign * 0.56, EAVE + 0.37, inside, EAVE + 0.37, coping);
                wall(&mut p.trim, inside, EAVE + 0.37, inside, EAVE, coping);
                if !open {
                    for rad in [r, inside] {
                        edge(p, point(a, rad, -1.6), point(b, rad, -1.6), EAVE + 1.6);
                    }
                    wall(&mut p.trim, r + sign * 0.1, -1.6, r + sign * 0.1, 0.47, shade(plaster, 0.75));
                    wall(&mut p.trim, r + sign * 0.1, 0.47, r, 0.56, coping);
                    wall(&mut p.trim, inside - sign * 0.05, 1.14, inside - sign * 0.05, 0., srgb_hex(0x616564));
                }
            }
        }
    }
    for (r, t, w, h) in doors {
        let dir = if r == EAST { 1. } else { -1. };
        let f = station(site, t, (r * r - w * w * 0.25).sqrt());
        let f = Frame { yaw: f.yaw - dir * FRAC_PI_2, ..f };
        entry(p, f, w, h, if r == EAST { 6.45 } else { 7.56 });
        threshold(p, f, w, ground);
    }
    for side in [-1., 1.] {
        pavilion_end(p, site, side, ground);
        for angle in [10., 31., 47.] {
            let f = station(site, side * angle * DEG, WEST);
            let f = Frame { yaw: f.yaw + FRAC_PI_2, ..f };
            solid(p, f, [0., -1.6, 0.42], [3.25, 5.1, 1.06], plaster);
            f.slab(&mut p.trim, [0., 3.5, 0.34], [2.1, 8.7, 0.91], plaster);
            f.slab(&mut p.trim, [0., 12.2, 0.34], [2.5, 0.34, 1.37], coping);
        }
        for angle in [-4.33, 0., 26., 36., 46., 56.] {
            if side < 0. && angle <= 0. {
                continue;
            }
            let f = station(site, side * angle * DEG, EAST);
            let (w, h) = if angle == 0. {
                (4.45, 7.56)
            } else if angle < 0. {
                (3.65, 6.35)
            } else {
                (3.1, 5.1)
            };
            portal(&mut p.trim, Frame { yaw: f.yaw - FRAC_PI_2, ..f }, w, h, true);
        }
    }

    // The 963-seat theatre south of this fire separation is a distinct
    // venue. The walkable exhibition floor ends at the pavilion backdrop.
    let divider = station(site, DIVIDER, MID);
    solid(p, divider, [0., -1.4, 0.19], [WEST - EAST, 12.7, 0.38], srgb_hex(0x665e57));
    gable(p, divider);
    for i in -12..=12 {
        let t = i as f64 * BAY;
        let (a, b) = ((t - 0.5 * BAY).max(-END), (t + 0.5 * BAY).min(END));
        if a >= b {
            continue;
        }
        roof(p, site, a, b, i == 0 || i == -8);
        if a > -END && a < DIVIDER {
            truss(p, station(site, a, MID));
        }
        if t < DIVIDER && i > -12 {
            for x in [-14., -7., 0., 7., 14.] {
                let r = MID - x;
                let y = roof_line(x) - 0.42;
                let point = |u| station(site, u, r).at(0., y, 0.);
                p.dome.beam(point(a), point(b), 0.13, 0.22, steel);
                if x == 0. || x.abs() > 10. {
                    lamp(p, station(site, t, r), y);
                }
            }
        }
    }
    galleries(p, site);
    exhibition(p, site);
}

fn threshold(p: &mut Palace, f: Frame, w: f64, ground: &dyn Fn(f64, f64) -> f64) {
    let edge_at = |s: f64, d: f64| {
        let [x, y, z] = f.at(s * w * 0.5, 0., d);
        [x, if d > 0. { ground(x, z) + 0.035 } else { y }, z]
    };
    let (a, b, c, d) = (edge_at(-1., 0.), edge_at(-1., 2.5), edge_at(1., 2.5), edge_at(1., 0.));
    p.floor.quad(a, b, c, d, srgb_hex(0xb5ab98));
    for (u, v) in [(a, b), (c, d)] {
        let drop = |[x, y, z]: V3| [x, y - 0.82, z];
        p.stone.quad(u, v, drop(v), drop(u), srgb_hex(0x93877a));
    }
}

// Reveal, stone surround, rolled-up curtain and the painted diamond transom.
fn entry(p: &mut Palace, f: Frame, width: f64, h: f64, top: f64) {
    let sand = srgb_hex(0xc7ae8e);
    let pale = srgb_hex(0xefd7af);
    let frame = srgb_hex(0x396759);
    let grille = srgb_hex(0x749388);
    for s in [-1., 1.] {
        solid(p, f, [s * (width * 0.5 + 0.26), -0.8, -0.12], [0.52, top + 0.8, 0.97], sand);
        f.slab(&mut p.trim, [s * (width * 0.5 + 0.26), -0.8, 0.21], [0.7, 1.3, 0.57], pale);
        f.slab(&mut p.trim, [s * (width * 0.5 + 0.26), top - 0.42, 0.21], [0.76, 0.42, 0.61], pale);
        f.slab(&mut p.dome, [s * (width * 0.5 + 0.02), 0., 0.21], [0.09, h, 0.28], frame);
    }
    f.slab(&mut p.trim, [0., top, 0.13], [width + 1.54, 0.36, 0.96], sand);
    f.slab(&mut p.trim, [0., top + 0.36, 0.15], [width + 1.82, 0.13, 1.13], pale);
    f.slab(&mut p.dome, [0., h, -0.08], [width, 0.25, 1.01], frame);
    f.slab(&mut p.dome, [0., h + 0.25, 0.16], [width, top - h - 0.25, 0.08], srgb_hex(0x283e3d));
    let n = (width / 0.79).round() as usize;
    let pitch = width / n as f64;
    let rows = ((top - h - 0.25) / pitch).round().max(1.) as usize;
    for i in 0..n {
        let x = i as f64 * pitch - width * 0.5;
        f.slab(&mut p.dome, [x, h + 0.25, 0.25], [0.08, top - h - 0.25, 0.12], frame);
        for j in 0..rows {
            let rise = (top - h - 0.25) / rows as f64;
            let y = h + 0.25 + j as f64 * rise;
            for k in [0., 1.] {
                p.dome.beam(f.at(x + k * pitch, y, 0.23), f.at(x + (1. - k) * pitch, y + rise, 0.23), 0.045, 0.042, grille);
            }
        }
    }
}

fn pavilion_end(p: &mut Palace, site: Frame, side: f64, ground: &dyn Fn(f64, f64) -> f64) {
    let f = station(site, side * END, MID);
    let f = Frame { yaw: f.yaw + if side < 0. { PI } else { 0. }, ..f };
    let stucco = srgb_hex(0xd0b898);
    let trim = srgb_hex(0xead5b0);
    let half = (WEST - EAST) * 0.5;
    let roof = 16. * FT;
    let door = 8. * FT;
    let length = 30. * FT;
    let recess = length - 1.96;
    for sign in [-1., 1.] {
        let x = sign * (half + 10.3) * 0.5;
        solid(p, f, [x, -1.6, length / 2.], [half - 10.3, PEAK + 1.6, length], stucco);
        f.slab(&mut p.trim, [x, PEAK - 1.05, length / 2.], [half - 9.48, 0.61, length + 0.93], trim);
        f.slab(&mut p.trim, [x, PEAK - 4., length], [half - 11.2, 0.18, 0.6], trim);
        solid(p, f, [sign * 8.75, -1.6, recess - 0.19], [3.1, roof + 1.6, 0.38], stucco);
    }
    f.slab(&mut p.trim, [0., roof - 0.31, recess * 0.5], [20.6, 0.31, recess + 0.9], trim);
    f.slab(&mut p.trim, [0., roof, -0.15], [20.6, EAVE - roof, 0.3], stucco);
    gable(p, f);
    let outer = Frame { base: f.at(0., 0., recess), ..f };
    if side < 0. {
        let pt = |x, z| f.at(x, 0., z);
        p.floor.quad(pt(-10.3, 0.), pt(-10.3, recess), pt(10.3, recess), pt(10.3, 0.), srgb_hex(0x89847e));
        threshold(p, outer, 14.4, ground);
    } else {
        solid(p, f, [0., -1.6, recess - 0.19], [14.4, roof + 1.6, 0.38], stucco);
    }
    for i in -2..=2 {
        let f = Frame { base: outer.at(i as f64 * 2.88, 0., 0.), ..outer };
        if side < 0. {
            for s in [-1., 1.] {
                solid(p, f, [s * (1.44 + door * 0.5) * 0.5, -1.6, -0.17], [1.44 - door * 0.5, door + 1.6, 0.4], stucco);
            }
            f.slab(&mut p.trim, [0., door, -0.16], [2.88, roof - door - 0.31, 0.38], stucco);
            f.slab(&mut p.dome, [0., door, 0.1], [2.88, 0.14, 0.44], srgb_hex(0x47645d));
            for j in -2..=2 {
                f.slab(&mut p.dome, [j as f64 * 0.46, door + 0.27, 0.1], [0.41, 1.27, 0.12], srgb_hex(0x364947));
            }
        } else {
            portal(&mut p.trim, f, 2., 3.5, false);
        }
    }
}

fn roof_line(x: f64) -> f64 {
    48. * FT - (48. * FT - EAVE) * x.abs() / ((WEST - EAST) * 0.5)
}

fn gable(p: &mut Palace, f: Frame) {
    let c = srgb_hex(0xceb99e);
    for sign in [-1., 1.] {
        let a = f.at(0., EAVE, 0.);
        let b = f.at(sign * (WEST - EAST) * 0.5, EAVE, 0.);
        let d = f.at(0., roof_line(0.), 0.);
        p.trim.tri(a, b, d, c);
        p.trim.tri(a, d, b, c);
    }
    f.slab(&mut p.dome, [0., roof_line(3.2), -0.05], [6.4, PEAK - roof_line(3.2) - 0.23, 0.1], srgb_hex(0x666865));
}

fn roof(p: &mut Palace, site: Frame, a: f64, b: f64, skylight: bool) {
    let xyz = |t, x, y| station(site, t, MID - x).at(0., y, 0.);
    let roof = srgb_hex(0x928c84);
    let edge = srgb_hex(0x545859);
    let frame = srgb_hex(0x667070);
    for sign in [-1., 1.] {
        let mut panel = |u, v, x, y, x1, y1| {
            let (a, b) = if sign > 0. { (u, v) } else { (v, u) };
            let make = |offset| {
                [xyz(a, x * sign, y + offset), xyz(b, x * sign, y + offset), xyz(b, x1 * sign, y1 + offset), xyz(a, x1 * sign, y1 + offset)]
            };
            let [a, b, c, d] = make(0.);
            p.dome.quad(a, b, c, d, roof);
            let [a, b, c, d] = make(-0.095);
            p.dome.quad(d, c, b, a, srgb_hex(0x928f87));
        };
        let edge_x = (WEST - EAST) * 0.5;
        panel(a, b, 0., PEAK, 3.2, PEAK - 0.23);
        panel(a, b, 3.2, PEAK - 0.23, 3.2, PEAK - 0.74);
        panel(a, b, 3.2, roof_line(3.2) + 0.3, 3.2, roof_line(3.2));
        // The monitor has a high band of daylight behind narrow steel
        // mullions. Two surviving paired roof lights interrupt the deck.
        if skylight {
            panel(a, b, 3.2, roof_line(3.2), 8.15, roof_line(8.15));
            panel(a, b, 14.85, roof_line(14.85), edge_x, EAVE);
            for (u, v) in [(a, a + 0.009), (b - 0.009, b)] {
                panel(u, v, 8.15, roof_line(8.15), 14.85, roof_line(14.85));
            }
            for i in 0..8 {
                let t = a + 0.009 + (b - a - 0.018) * i as f64 / 7.;
                p.dome.beam(xyz(t, 8.1 * sign, roof_line(8.1)), xyz(t, 14.9 * sign, roof_line(14.9)), 0.095, 0.28, frame);
            }
            for d in [8.15, 11.5, 14.85] {
                let q = |t| xyz(t, d * sign, roof_line(d) + 0.07);
                p.dome.beam(q(a + 0.009), q(b - 0.009), 0.13, 0.17, frame);
            }
        } else {
            panel(a, b, 3.2, roof_line(3.2), edge_x, EAVE);
        }
        for i in 0..5 {
            let t = a + (b - a) * i as f64 / 5.;
            p.dome.beam(xyz(t, 3.2 * sign, roof_line(3.2)), xyz(t, 3.2 * sign, PEAK - 0.29), 0.105, 0.13, edge);
        }
    }
}

// Three-hinged arch. The two trusses taper into one ridge pin and
// flare out at the knees. The web remains open right down to the shoe.
fn truss(p: &mut Palace, f: Frame) {
    let chord = srgb_hex(0x3b4144);
    let web = srgb_hex(0x54595a);
    let plate = srgb_hex(0x777570);
    let shoe = srgb_hex(0x5f6566);
    for s in [-1., 1.] {
        let at = |x, y| f.at(x * s, y, 0.);
        solid(p, f, [PIN * s, 0., 0.], [0.76, 0.34, 0.81], shoe);
        f.slab(&mut p.dome, [PIN * s, 0.34, 0.], [0.59, 0.31, 0.58], chord);
        for x in [-0.24, 0.24] {
            for z in [-0.25, 0.25] {
                f.slab(&mut p.dome, [PIN * s + x, 0.34, z], [0.08, 0.115, 0.08], plate);
            }
        }
        let mut outer = at(PIN, 0.5);
        let mut inner = outer;
        for j in 1..=16 {
            let (o, i) = if j <= 6 {
                let k = j as f64 / 6.;
                (at(PIN, 0.5 + (EAVE - 0.61) * k), at(PIN - 2.24 * k, 0.5 + 7.9 * k))
            } else {
                let k = (16 - j) as f64 / 10.;
                (at(PIN * k, RIDGE_PIN - (RIDGE_PIN - EAVE + 0.11) * k), at((PIN - 2.24) * k, RIDGE_PIN - (RIDGE_PIN - 8.4) * k))
            };
            p.dome.beam(outer, o, 0.26, 0.19, chord);
            p.dome.beam(inner, i, 0.25, 0.17, chord);
            if j < 16 {
                p.dome.beam(o, i, 0.11, 0.1, web);
                if j > 1 {
                    p.dome.beam(inner, o, 0.13, 0.1, web);
                }
                let [x, y, z] = i;
                p.dome.box_(x, z, y - 0.15, y + 0.15, 0.15, 0.145, f.yaw, plate, crate::geometry::ALL);
            }
            outer = o;
            inner = i;
        }
        let start = at(PIN, 0.);
        let end = at(PIN - 0.85, 0.);
        edge(p, start, end, 3.);
    }
}

fn lamp(p: &mut Palace, f: Frame, ceiling: f64) {
    let y = ceiling - 1.82;
    let steel = srgb_hex(0x414a4d);
    f.slab(&mut p.dome, [0., y + 0.24, 0.], [0.044, 1.58, 0.044], steel);
    let [x, h, z] = f.at(0., y, 0.);
    p.dome.lathe(x, z, &[[0.39, h], [0.39, h + 0.065], [0.13, h + 0.26], [0.105, h + 0.43]], 10, steel, None, None);
    f.slab(&mut p.trim, [0., y - 0.005, 0.], [0.54, 0.03, 0.54], srgb_hex(0xffe4af));
}

fn lift([x, y, z]: V3, h: f64) -> V3 {
    [x, y + h, z]
}

fn deck(p: &mut Palace, corners: [V3; 4]) {
    let [a, b, c, d] = corners;
    p.floor.quad(a, b, c, d, srgb_hex(0xb0a593));
    p.dome.hexahedron(corners.map(|v| lift(v, -0.32)), corners, srgb_hex(0x6c6962), crate::geometry::NO_TOP);
}

fn rail(p: &mut Palace, a: V3, b: V3) {
    edge(p, a, b, 1.12);
    let m = &mut p.dome;
    let frame = srgb_hex(0x373f42);
    let n = ((a[0] - b[0]).hypot(a[2] - b[2]) / 1.6).ceil() as usize;
    for j in 0..n {
        let point = std::array::from_fn(|k| a[k] + (b[k] - a[k]) * j as f64 / n as f64);
        m.beam(point, lift(point, 1.09), 0.055, 0.055, frame);
    }
    for y in [0.22, 0.5, 0.78, 1.06] {
        m.beam(lift(a, y), lift(b, y), 0.045, 0.045, frame);
    }
    m.beam(lift(a, 1.12), lift(b, 1.12), 0.095, 0.065, srgb_hex(0xae8458));
}

// Mezzanine contours sampled in the same polar coordinates as the plan.
// Its short bridge only meets the round masonry pod above ground level.
fn galleries(p: &mut Palace, site: Frame) {
    let steel = srgb_hex(0x414a4b);
    let point = |angle, r| station(site, angle * DEG, r).at(0., MEZZ, 0.);
    let sections = [
        (-44.6, 134.4, 145.8),
        (-36.5, 134.4, 145.8),
        (-34.5, 130.6, 145.8),
        (-24.5, 130.6, 145.8),
        (-22.4, 125.2, 147.5),
        (-14.6, 125.2, 147.5),
    ];
    for pair in sections.windows(2) {
        let [(a, r, s), (b, u, v)] = [pair[0], pair[1]];
        let rooms = a >= -36.5 && b <= -24.5;
        let n = ((b - a) as f64 / 3.).ceil() as usize;
        let row = |j| {
            let k = j as f64 / n as f64;
            let t = a + (b - a) * k;
            [point(t, r + (u - r) * k), point(t, s + (v - s) * k)]
        };
        for j in 0..n {
            let [aa, ab] = row(j);
            let [ba, bb] = row(j + 1);
            deck(p, [aa, ab, bb, ba]);
            rail(p, aa, ba);
            if rooms {
                let t = |j| (a + (b - a) * j as f64 / n as f64) * DEG;
                let rear = |j| station(site, t(j), 153.2).at(0., MEZZ, 0.);
                deck(p, [ab, rear(j), rear(j + 1), bb]);
            } else {
                rail(p, bb, ab);
            }
            p.dome.beam(lift(aa, -0.42), lift(ab, -0.42), 0.18, 0.25, steel);
            for top in [aa, ab] {
                let [x, y, z] = lift(top, -MEZZ);
                p.dome.lathe(
                    x,
                    z,
                    &[
                        [0.17, y],
                        [0.17, y + 0.28],
                        [0.105, y + 0.32],
                        [0.105, y + MEZZ - 0.62],
                        [0.22, y + MEZZ - 0.52],
                        [0.22, y + MEZZ - 0.32],
                    ],
                    8,
                    steel,
                    None,
                    None,
                );
                solid(p, Frame { base: [x, y, z], ..site }, [0., 0., 0.], [0.32, 0.17, 0.32], steel);
                edge(p, [x - 0.1, y, z], [x + 0.1, y, z], MEZZ);
            }
        }
    }
    let bridge = [point(-14.6, 134.55), point(-14.6, 137.95)];
    rail(p, point(-14.6, 125.2), bridge[0]);
    rail(p, bridge[1], point(-14.6, 147.5));
    pod(p, station(site, -10.22 * DEG, 136.26), bridge);
    let stair = station(site, -44.6 * DEG, 137.8);
    rail(p, point(-44.6, 134.4), point(-44.6, 136.3));
    rail(p, point(-44.6, 139.3), point(-44.6, 145.8));
    flight(p, stair, 1.5, 8.4);
    // Four meeting rooms west of the public gallery, M5 to M8.
    for t in [-35., -32., -29., -26.] {
        room(p, site, [t - 1.5, t + 1.5], [145.8, 153.2], MEZZ, t, 1.55, 0xe2d5bb);
    }
    // The inner doors of BR 4 and BR 3 line up through their common
    // partition. BR 5 and BR 6 face one another across Broadway.
    for (arc, span, door, width, colour) in [
        ([-21.84, -15.18], [126.2, 136.32], -19.4, 1.75, 0xe7dfcc),
        ([-21.84, -15.18], [136.32, 146.44], -19.4, 1.75, 0xdbcfbb),
        ([-46.4, -40.4], [139.5, 150.], -44., 1.85, 0xcbd4ce),
        ([-48.2, -38.1], [126., 116.7], -43., 2.1, 0xe0c3a0),
        ([-54.5, -46.4], [139.5, 155.2], -51., 2.5, 0xdad2bb),
    ] {
        room(p, site, arc, span, 0., door, width, colour);
    }
    for (a, r, w, d) in [(-27.3, 144., 18., 21.), (-35.8, 144., 17., 20.), (-12., 152.9, 5.6, 22.), (22., 151., 9., 26.)] {
        let f = station(site, a * DEG, r);
        solid(p, f, [0., 0., 0.], [w, MEZZ - 0.34, d], srgb_hex(0xaca698));
        for i in [-1., 0., 1.] {
            let door = Frame { base: f.at(w / 2., 0., i * d * 0.285), yaw: f.yaw - FRAC_PI_2 };
            portal(&mut p.trim, door, 1.67, 2.59, false);
        }
    }
}

// The capsule rides a plane through the nosings. A whole tread below
// the first and the last exposed tread connect it to the flat landings.
fn flight(p: &mut Palace, stair: Frame, half: f64, run: f64) {
    let steel = srgb_hex(0x414a4b);
    const STEPS: usize = 28;
    let tread = run / STEPS as f64;
    let contact = |x, y, z| stair.at(x, y, z).map(|v| v as f32);
    let a = contact(half, 0., -run - tread);
    let b = contact(-half, 0., -run - tread);
    let c = contact(-half, MEZZ, -tread);
    let d = contact(half, MEZZ, -tread);
    p.walk.extend([[a, b, c], [a, c, d]]);
    let end = |x| stair.at(x, MEZZ, 0.);
    let foot = |x| stair.at(x, 0., -run);
    for x in [-half, half] {
        rail(p, foot(x), end(x));
        p.dome.beam(lift(foot(x), -0.09), lift(end(x), -0.09), 0.16, 0.29, steel);
    }
    for j in 0..STEPS {
        let z = -run + j as f64 * tread;
        let y = MEZZ * (j + 1) as f64 / STEPS as f64;
        let pt = |x, d| stair.at(x, y, z + d);
        p.floor.quad(pt(half, 0.), pt(-half, 0.), pt(-half, tread), pt(half, tread), srgb_hex(0xbdb29f));
        stair.slab(&mut p.dome, [0., y - 0.19, z + tread / 2.], [2. * half, 0.18, tread], steel);
        stair.slab(&mut p.dome, [0., y - 0.04, z], [2. * half, 0.04, 0.036], srgb_hex(0xe1bf81));
    }
}

fn pod(p: &mut Palace, f: Frame, bridge: [V3; 2]) {
    let wall = srgb_hex(0xeae1cf);
    let frame = srgb_hex(0x365b58);
    let step = PI / 16.;
    let radius = 8.9;
    let rim = |i: i32| {
        let t = i as f64 * step;
        f.at(radius * t.sin(), MEZZ, -radius * t.cos())
    };
    let center = f.at(0., MEZZ, 0.);
    // The radial stair between BR 1 and BR 2 needs a real opening in
    // both faces of M1. Its first few treads sit under the landing.
    let top = Frame { base: f.at(-7.45, 0., 0.), yaw: f.yaw + FRAC_PI_2 };
    flight(p, top, 1.1, 6.4);
    let [a, b, c, d] = [(-2.8, 1.1), (-7.45, 1.1), (-7.45, -1.1), (-2.8, -1.1)].map(|(x, z)| f.at(x, MEZZ, z));
    for (u, v) in [(a, b), (c, d), (d, a)] {
        rail(p, u, v);
        p.trim.quad(u, v, lift(v, -0.32), lift(u, -0.32), wall);
    }
    let tile = |p: &mut Palace, a, b, c| {
        let [b, c] = if crate::geometry::cross(crate::geometry::sub(b, a), crate::geometry::sub(c, a))[1] > 0. { [b, c] } else { [c, b] };
        p.floor.tri(a, b, c, srgb_hex(0xb5a88e));
        p.trim.tri(lift(a, -0.32), lift(c, -0.32), lift(b, -0.32), wall);
    };
    for [u, v, w] in [[center, rim(22), a], [center, a, d], [center, d, rim(26)], [rim(22), a, b], [rim(26), c, d], [b, rim(24), c]] {
        tile(p, u, v, w);
    }
    for i in 0..32 {
        let (a, b) = (rim(i), rim(i + 1));
        let fan = match i {
            22 | 23 => top.at(1.1, MEZZ, 0.),
            24 | 25 => top.at(-1.1, MEZZ, 0.),
            _ => center,
        };
        tile(p, fan, b, a);
        if i != 0 && i != 31 {
            rail(p, b, a);
        }
        let t = (i as f64 + 0.5) * step;
        let r = radius * (step / 2.).cos();
        let width = 2. * radius * (step / 2.).sin();
        let g = Frame { base: f.at(r * t.sin(), 0., -r * t.cos()), yaw: f.yaw + t };
        let start = if [5, 10].contains(&i) { 2.85 } else { 0. };
        solid(p, g, [0., start, 0.], [width + 0.025, MEZZ - start - 0.35, 0.22], wall);
        g.slab(&mut p.dome, [0., MEZZ - 0.35, 0.], [width + 0.04, 0.35, 0.38], frame);
        g.slab(&mut p.dome, [0., MEZZ - 0.54, 0.], [width + 0.03, 0.085, 0.32], srgb_hex(0xaf855b));
        if start == 0. {
            g.slab(&mut p.dome, [0., 0., 0.], [width + 0.02, 0.27, 0.34], frame);
        }
    }
    // The bridge meets the two actual segments of the round rim.
    let mid = std::array::from_fn(|k| (bridge[0][k] + bridge[1][k]) * 0.5);
    deck(p, [bridge[0], mid, rim(0), rim(1)]);
    deck(p, [mid, bridge[1], rim(-1), rim(0)]);
    rail(p, rim(1), bridge[0]);
    rail(p, bridge[1], rim(-1));
    solid(p, f, [5., 0., 0.], [7.6, MEZZ - 0.32, 0.24], wall);
}

// A wedge between two radial partitions. The hall-facing chord gets
// an opening at the door angle measured on the venue plan.
#[allow(clippy::too_many_arguments)]
fn room(p: &mut Palace, site: Frame, [a, b]: [f64; 2], [front, back]: [f64; 2], y: f64, angle: f64, width: f64, color: u32) {
    let c = srgb_hex(color);
    let metal = srgb_hex(0x375655);
    let h = if y > 0. { 3.12 } else { MEZZ - 0.36 };
    let door = if y > 0. { 2.29 } else { 2.7 };
    let mid = (a + b) * 0.5 * DEG;
    let half = (b - a) * 0.5 * DEG;
    let f = station(site, mid, 0.);
    let side = if back > front { 1. } else { -1. };
    let hi = front.max(back);
    let lo = front.min(back);
    for t in [a, b] {
        let g = station(site, t * DEG, (front + back) / 2.);
        solid(p, g, [0., y, 0.], [hi - lo, h, 0.14], c);
    }
    let corners = |height| [(a, lo), (a, hi), (b, hi), (b, lo)].map(|(t, r)| station(site, t * DEG, r).at(0., height, 0.));
    p.trim.hexahedron(corners(y + h - 0.12), corners(y + h), c, crate::geometry::ALL);
    let chord = |r: f64| Frame { base: f.at(-r * half.cos(), y, 0.), yaw: f.yaw - FRAC_PI_2 };
    // BR 4 opens directly into BR 3 through the latter's front wall.
    if back != 136.32 {
        solid(p, chord(back), [0., 0., side * 0.09], [2. * back * half.sin(), h, 0.18], c);
    }
    let g = chord(front);
    let x = -front * half.cos() * (angle * DEG - mid).tan();
    let w = front * half.sin();
    let z = -side * 0.09;
    for sign in [-1., 1.] {
        let jamb = x + sign * width * 0.5;
        let end = sign * w;
        solid(p, g, [(end + jamb) / 2., 0., z], [(end - jamb).abs(), door, 0.18], c);
        g.slab(&mut p.dome, [jamb + sign * 0.05, 0., z], [0.1, door, 0.32], metal);
        g.slab(&mut p.dome, [(end + jamb) / 2., 0., z], [(end - jamb).abs(), 0.16, 0.24], metal);
    }
    g.slab(&mut p.trim, [0., door, z], [2. * w, h - door, 0.18], c);
    g.slab(&mut p.dome, [0., door, z], [2. * w, 0.1, 0.34], metal);
    g.slab(&mut p.dome, [0., h - 0.22, z], [2. * w, 0.14, 0.32], metal);
    let count = (2. * w / 1.65).round() as usize;
    let pitch = 2. * w / count as f64;
    for i in 0..count {
        g.slab(&mut p.dome, [(i as f64 + 0.5) * pitch - w, door + 0.16, z], [pitch - 0.09, h - door - 0.48, 0.25], srgb_hex(0x557170));
    }
}

fn seats(p: &mut Palace, f: Frame, n: usize, pitch: f64) {
    let blue = srgb_hex(0x214658);
    let frame = srgb_hex(0x2b3238);
    let length = (n - 1) as f64 * pitch;
    let ends = [-1., 1.].map(|s| s * (length * 0.5 + 0.24));
    for z in [-0.25, 0.25] {
        edge(p, f.at(ends[0], 0., z), f.at(ends[1], 0., z), 0.97);
    }
    for i in 0..n {
        let x = i as f64 * pitch - length * 0.5;
        f.slab(&mut p.dome, [x, 0.43, 0.], [0.48, 0.092, 0.5], blue);
        f.slab(&mut p.dome, [x, 0.49, -0.22], [0.47, 0.44, 0.086], blue);
        for u in [-0.21, 0.21] {
            f.slab(&mut p.dome, [x + u, 0., 0.], [0.044, 0.47, 0.41], frame);
        }
    }
}

// Illustrative conference setup. Leave the atrium and a continuous centre
// aisle open. The stage looks down the pavilion from the theatre divider.
fn exhibition(p: &mut Palace, site: Frame) {
    let f = station(site, 24.5 * DEG, MID);
    let charcoal = srgb_hex(0x2b3238);
    let brass = srgb_hex(0xb48451);
    let drape = srgb_hex(0x682d32);
    let indigo = srgb_hex(0x214658);
    solid(p, f, [0., 0., 0.], [25., 0.79, 5.], charcoal);
    f.slab(&mut p.dome, [0., 0.69, -2.54], [25.1, 0.086, 0.09], brass);
    solid(p, f, [0., 0.79, 1.83], [16.1, 7.92, 0.39], charcoal);
    f.slab(&mut p.trim, [0., 1.35, 1.59], [15.26, 6.94, 0.18], srgb_hex(0xe7dcc0));
    for side in [-1., 1.] {
        for j in 0..23 {
            let x = side * (8.03 + 0.245 * j as f64);
            let c = shade(drape, if j % 2 == 0 { 1. } else { 0.59 });
            let at = |dx, y| f.at(x + dx, y, if j % 2 == 0 { 1.69 + dx } else { 1.69 - dx });
            p.trim.quad(at(0.123, 0.), at(-0.123, 0.), at(-0.123, 9.4), at(0.123, 9.4), c);
        }
        f.slab(&mut p.dome, [side * 8.23, 0.78, 1.35], [0.15, 8.65, 0.16], brass);
        for j in 0..5 {
            f.slab(&mut p.dome, [side * 9.57, 4.7 + j as f64 * 0.69, 0.91], [1.03, 0.64, 0.93], charcoal);
        }
        for row in 0..7 {
            let f = station(site, (20.6 - row as f64 * 0.49) * DEG, MID);
            seats(p, Frame { base: f.at(side * 5.76, 0., 0.), ..f }, 12, 0.62);
        }
    }
    // Small screening area at the business end, separate from the
    // southern theatre. The aisle stays clear from the doors to Broadway.
    for row in 0..8 {
        let count = 10 - row / 3;
        let t = (-50.385 - (count - 1) as f64 * 0.23) * DEG;
        let f = station(site, t, 116.6 + row as f64 * 1.15);
        seats(p, Frame { yaw: f.yaw - FRAC_PI_2, ..f }, count, 0.94);
    }
    solid(p, f, [-5.2, 0.79, -1.2], [0.84, 1.2, 0.55], indigo);
    f.slab(&mut p.dome, [-5.2, 1.95, -1.2], [0.97, 0.095, 0.68], brass);
    f.slab(&mut p.dome, [0., 9.35, 1.66], [27.2, 0.28, 0.39], charcoal);

    // Travelling exhibition panels, each an original abstract construction
    // with a coloured ground, a relief sun and folded geometric silhouettes.
    for (j, (t, r)) in [(10., 125.), (9., 146.), (-2., 126.), (-3., 145.), (-16., 121.), (-24., 122.), (-31., 122.)].into_iter().enumerate()
    {
        let f = station(site, t * DEG, r);
        let f = Frame { yaw: f.yaw + if r > MID { -1.08 } else { 1.08 }, ..f };
        let (ground, disc) = [(0x235463, 0xf2b85c), (0xb8583d, 0xffdb93), (0x41585b, 0xb8cebe)][j % 3];
        solid(p, f, [0., 0., 0.], [3.8, 0.17, 0.92], charcoal);
        solid(p, f, [0., 0.17, 0.], [3.71, 3.15, 0.21], srgb_hex(0xe4d6bf));
        for s in [-1., 1.] {
            let at = |x, y, z| f.at(s * x, y, s * z);
            p.trim.quad(at(-1.62, 0.42, 0.12), at(1.62, 0.42, 0.12), at(1.62, 3.1, 0.12), at(-1.62, 3.1, 0.12), srgb_hex(ground));
            let disk = |i| {
                let t = i as f64 * PI / 12.;
                at(-0.49 + 0.7 * t.cos(), 2.1 + 0.7 * t.sin(), 0.14)
            };
            for i in 0..24 {
                p.trim.tri(at(-0.49, 2.1, 0.14), disk(i), disk(i + 1), srgb_hex(disc));
            }
            p.trim.tri(at(-1.62, 0.42, 0.16), at(1.49, 0.42, 0.16), at(-0.82, 1.76, 0.16), srgb_hex(0x97614a));
            p.trim.tri(at(-1.14, 0.42, 0.18), at(1.62, 0.42, 0.18), at(0.7, 2.34, 0.18), indigo);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{cross, sub};

    #[test]
    fn palace_event_hall_entrances_mezzanine_and_roof() {
        let mesh = || MeshArrays::new("hall-test");
        let mut p = Palace {
            shaft_u: None,
            rocks: mesh(),
            bark: mesh(),
            leaves: mesh(),
            stone: mesh(),
            trim: mesh(),
            dome: mesh(),
            floor: mesh(),
            walk: Vec::new(),
            barrier: Vec::new(),
        };
        let site = Frame { base: [-2552.1, 0., -2755.5], yaw: (-7.0_f64).atan2(43.7) };
        venue(&mut p, site, &|_, _| 0.);
        assert_eq!(p.walk.len(), 4);
        for &[a, b, c] in &p.walk {
            let [a, b, c] = [a, b, c].map(|v| v.map(f64::from));
            let n = cross(sub(b, a), sub(c, a));
            assert!(n[1] > n[0].hypot(n[2]), "stair exceeds the controller climb angle");
            assert!((a[1] - 0.14).abs() < 0.001 && (c[1] - a[1] - MEZZ).abs() < 0.001);
        }
        let floor = p.floor.freeze();
        assert!((floor.max_y - 0.14 - MEZZ).abs() < 0.001);
        assert!((p.dome.freeze().max_y - 0.14 - PEAK).abs() < 0.001);
        for (walk, mesh) in [(true, floor), (false, p.stone.freeze()), (false, p.dome.freeze()), (false, p.trim.freeze())] {
            for tri in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|idx| std::array::from_fn(|k| mesh.positions[idx as usize * 3 + k] as f64));
                let n = cross(sub(b, a), sub(c, a));
                assert!(n.iter().any(|v| v.abs() > 1e-9), "collapsed triangle {a:?} {b:?} {c:?}");
                if walk {
                    assert!(n[1] > 0., "downward floor {a:?} {b:?} {c:?}");
                }
            }
        }
        // Shoulder-height ray from outside to inside at the front, back
        // and business doors, and into their immediately adjacent jambs.
        for (t, r, yaw, len, jamb) in [(ENTRANCE, EAST, -FRAC_PI_2, 8., 3.4), (0., WEST, FRAC_PI_2, 8., 3.84), (-END, MID, PI, 11., 1.33)] {
            let f = station(site, t, r);
            let (s, c) = (f.yaw + yaw).sin_cos();
            let hit = |x: f64| {
                p.barrier.iter().any(|tri| {
                    let q = tri.map(|v| {
                        let (u, w) = (v[0] as f64 - f.base[0], v[2] as f64 - f.base[2]);
                        [u * c + w * s - x, v[1] as f64 - 1.45, w * c - u * s]
                    });
                    (0..3).all(|i| {
                        let (lo, hi) = if i == 2 { (-len, len) } else { (0., 0.) };
                        q.iter().any(|v| v[i] <= hi) && q.iter().any(|v| v[i] >= lo)
                    })
                })
            };
            assert!(!hit(0.), "entry blocked at {t}");
            assert!(hit(jamb), "missing solid jamb at {t}");
        }
    }
}
