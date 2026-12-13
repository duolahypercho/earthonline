//! Freestanding north and south peristyles. The three bays, quadrangular
//! termini and empty upper planters follow National Register 04000659 §7.
//! SF Recreation & Park, Palace of Fine Arts Engineering + Use Study (2013),
//! pp. 2, 9, gives the elevation, column groups and open sides of each court.
//! https://sfrecpark.org/DocumentCenter/View/14769/131121-FINAL-Phase-I-Report
//! The sweep fits the paired roof outlines of ways 288371306 and 288371310
//! in sf-city. Ways 288371313 and 288371314 locate the detached end pylons.

use super::{
    Frame, Palace,
    sculpture::{self, Figure},
};
use crate::geometry::{MeshArrays, Rgb, shade, srgb_hex};
use std::f64::consts::FRAC_PI_2;

const FT: f64 = 0.3048;
// Reconstructed heights from the dimensioned elevation on p. 2, above grade.
const SOFFIT: f64 = (45. + 5.5 / 12.) * FT;
const CORNICE: f64 = (55. + 4.25 / 12.) * FT;
const SHELF: f64 = (56. + 4. / 12.) * FT;
const PYLON: f64 = SHELF - (3. + 4. / 12.) * FT;
const BOX: f64 = (12. + 2. / 12.) * FT;
const MOURNER: f64 = BOX / 0.81;
const BAY: f64 = 22.4;
const RADIUS: f64 = 65.3;

impl Frame {
    fn forward(self, length: f64) -> Self {
        Self { base: self.at(length, 0., 0.), ..self }
    }

    fn arc(self, side: f64, distance: f64) -> Self {
        let t = ((30.5 - 17.1) / RADIUS).asin() + distance / RADIUS;
        Self {
            base: self.at(35.3 - RADIUS * t.cos(), 0., 0.25 + side * (17.1 + RADIUS * t.sin())),
            yaw: self.yaw + side * (FRAC_PI_2 - t),
        }
    }
}

fn site_frame(ground: &dyn Fn(f64, f64) -> f64) -> Frame {
    let [x, z] = eo_data::groundscale::plan(super::CENTRE);
    // Footway 515414907 runs through the rotunda on the lagoon axis.
    Frame { base: [x, ground(x, z), z], yaw: (-7.0_f64).atan2(43.7) }
}

// The return of way 461291658, from the court exit to the shared rotunda apron.
fn return_sections() -> Vec<[f64; 4]> {
    let mut sections = vec![
        [20., 81., 23.5, 81.],
        [20., 73.1, 23.5, 69.2],
        [14., 73.1, 14., 69.7],
    ];
    let half = 100. * FT * 10. / 90. / 2.;
    for i in 0..=16 {
        let t = (61. - 37. * i as f64 / 16.).to_radians();
        let (s, c) = t.sin_cos();
        let (a, b) = (60. + half, 60. - half);
        sections.push([35.3 - a * c, 17.1 + a * s, 35.3 - b * c, 17.1 + b * s]);
    }
    sections.extend([[-19.1, 37., -16.1, 38.6], [-13., 32., -11.7, 35.2], [-3.95, 28.5, -3.95, 32.]]);
    sections
}

/// World xz chords of the lawn-facing paving edge, north then south.
/// Each return runs from the court to the rotunda, excluding the shared apron.
pub fn lawn_edge_segments() -> Vec<[[f64; 2]; 2]> {
    let site = site_frame(&|_, _| 0.);
    let rows = return_sections();
    let mut edges = Vec::with_capacity(2 * (rows.len() - 1));
    for side in [-1., 1.] {
        let edge = |[u, v, _, _]: [f64; 4]| {
            let [x, _, z] = site.at(u, 0., side * v);
            [x, z]
        };
        edges.extend(rows.windows(2).map(|pair| [edge(pair[0]), edge(pair[1])]));
    }
    edges
}

#[test]
fn palace_lawn_edge_segments_follow_both_paved_returns() {
    let edges = lawn_edge_segments();
    assert_eq!(edges.len(), 44);
    let floor = super::generate(&|_, _| 0., None, false).floor;
    for run in edges.chunks_exact(22) {
        assert!(run.windows(2).all(|pair| pair[0][1] == pair[1][0]));
        for &[a, b] in run {
            assert_ne!(a, b);
            for [x, z] in [a, b] {
                assert!(floor.positions.chunks_exact(3).any(|p| p[0] == x as f32 && p[2] == z as f32));
            }
        }
    }
    assert!(edges[0][0][1] < edges[22][0][1]);
}

pub(super) fn build(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64) {
    let site = site_frame(ground);
    promenade(p, site, ground);
    for side in [-1., 1.] {
        for i in 0..3 {
            let arc = |d| site.arc(side, i as f64 * BAY + d);
            pylon(p, arc(0.), ground);
            lintel(p, arc, BAY, &[4.74, 9.05, 13.35, 17.66], ground);
        }

        // Just two legs carry lintels. The fourth pylon stands apart, leaving
        // both entrances open from the gallery and the perimeter walk.
        let corner = Frame { base: site.arc(side, 3. * BAY).base, yaw: site.yaw };
        let turn = Frame { base: corner.forward(16.02).base, yaw: site.yaw + side * FRAC_PI_2 };
        let outer = turn.forward(25.55);
        let rear = Frame { base: corner.at(0., 0., side * 25.55), yaw: site.yaw };
        for station in [corner, turn, outer, rear] {
            pylon(p, station, ground);
        }
        lintel(p, |d| corner.forward(d), 16.02, &[4.74, 11.28], ground);
        // The outboard bay straddles footway 461291656 at the south court.
        lintel(p, |d| turn.forward(d), 25.55, &[4.0, 8.0, 12.2, 16.35, 21.7], ground);
    }
}

// The site diagram on p. 9 shows the paved ribbon in front of the hall
// (about 15/90 of its 100 ft bar) and the narrower lagoon walk (10/90).
// The hall-side centrelines of sf-city ways 32774720 and 515414909 fit a
// 108 m arc. Way 1460644686 traces the widened forecourt at the west door.
fn promenade(p: &mut Palace, site: Frame, ground: &dyn Fn(f64, f64) -> f64) {
    let m = &mut p.floor;
    let at = |u, v| {
        let [x, _, z] = site.at(u, 0., v);
        let y = ground(x, z);
        // Keep a little extra clearance where the bank falls away within
        // a single paving face. On a plane opposite slopes cancel exactly.
        let crest = if u > -30. && v.abs() > 36. {
            [(0.6, 0.), (0., 0.6), (0.45, 0.45), (0.45, -0.45)]
                .into_iter()
                .map(|(dx, dz)| y - (ground(x - dx, z - dz) + ground(x + dx, z + dz)) * 0.5)
                .fold(0., f64::max)
        } else {
            0.
        };
        // The surface rises through one corner of the north bend if
        // the crown is fitted to only the centre of a paving face.
        let clear = if super::garden() && v.abs() > 36. { crate::park::PAVEMENT_LIFT_M } else { 0.025 };
        [x, y + clear + crest, z]
    };
    let paving = srgb_hex(0xb3a999);
    // Tie directly to the two outer vertices of the rotunda's west apron.
    let west = |u| [at(u, 3.95), at(u, -3.95)];
    let mut prev = west(-28.5);
    for u in [-31.4, -34.3, -37.2] {
        let next = west(u);
        m.quad(prev[0], prev[1], next[1], next[0], srgb_hex(0xd0bba0));
        prev = next;
    }
    for side in [-1., 1.] {
        // A single strip per side. Pair its inside and outside edges at the
        // bends so neither the court nor its approaches overlap at the turns.
        let mut sections =
            vec![[-37.2, 0., -51.96, 0.], [-37.2, 3.95, -51.8, 3.95], [-40., 7., -51.6, 7.], [-43.35, 9.5, -51.45, 9.5]];
        let half = 100. * FT * 15. / 90. / 2.;
        for i in 0..=36 {
            let t = (6. + 50. * i as f64 / 36.).to_radians();
            let (s, c) = t.sin_cos();
            let (a, b) = (108. - half, 108. + half);
            sections.push([61.6 - a * c, a * s, 61.6 - b * c, b * s]);
        }
        // Turn across the tiled terminal court and return on way 461291658,
        // through the gaps in the colonnade and back to the rotunda. The
        // apron in the court spans about one tenth of the 100 ft bar on
        // each side of the path axis (515414926 in the south).
        sections.extend([
            [11., 87.7, 10., 93.1],
            [18.6, 89.2, 24.9, 95.5],
            [18.6, 85., 24.9, 85.],
        ]);
        sections.extend(return_sections());
        sections.push([3.95, 28.5, 3.95, 32.]);
        // The bank turns sharply here. A long chord between two ground
        // samples can pass below a ridge of the triangulated terrain.
        // Split the walk into narrow strips, keeping its shared apron edge.
        let row = |[u, v, x, z]: [f64; 4]| [0., 0.25, 0.5, 0.75, 1.].map(|k| at(u + k * (x - u), side * (v + k * (z - v))));
        let mut prev = row(sections[0]);
        for pair in sections.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            let distance = |i: usize| (b[i] - a[i]).hypot(b[i + 1] - a[i + 1]);
            let spacing = if a[1] <= 36. { 3. } else if super::garden() { 0.42 } else { 0.75 };
            let n = (distance(0).max(distance(2)) / spacing).ceil() as usize;
            for j in 1..=n {
                let next = row(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * j as f64 / n as f64));
                for i in 0..4 {
                    let (l, r) = if side > 0. { (i, i + 1) } else { (i + 1, i) };
                    m.quad(prev[l], prev[r], next[r], next[l], paving);
                }
                // Close both exposed edges into the bank. The player walks
                // only on the upward faces of the footway.
                let down = |[x, y, z]: [f64; 3]| [x, y - 0.18, z];
                for (i, facing) in [(0, side), (4, -side)] {
                    let (a, b) = if facing > 0. { (prev[i], next[i]) } else { (next[i], prev[i]) };
                    p.stone.quad(a, b, down(b), down(a), paving);
                }
                if super::garden() && (36.0..80.).contains(&a[1]) {
                    // Eucalyptus litter collects along the edges. Seat each
                    // curled leaf against the actual slope of its paving cell.
                    for i in [0, 3] {
                        let [x, _, z] = next[i];
                        let draw = |salt| crate::vegetation::hash((x*100.).round() as i64, (z*100.).round() as i64, salt);
                        if draw(321) > 0.43 { continue; }
                        let u = if i == 0 { draw(322).powi(2) } else { 1. - draw(322).powi(2) };
                        let t = 0.15 + 0.7 * draw(323);
                        let at = |k:usize| std::array::from_fn::<_,3,_>(|d| prev[k][d] + t * (next[k][d] - prev[k][d]));
                        let (from, to) = (at(i), at(i+1));
                        let mut c = std::array::from_fn::<_,3,_>(|d| from[d] + u * (to[d] - from[d]));
                        c[1] += 0.008;
                        let f = Frame { base:c, yaw:std::f64::consts::TAU * draw(324) };
                        let r = 0.044 + 0.06 * draw(325);
                        let tint = srgb_hex([0xc0905e,0x99603c,0xb88046,0x85603d][(draw(326)*4.) as usize % 4]);
                        let tip = f.at(r,0.009,0.011);
                        let stem = f.at(-r,0.006,0.004);
                        p.bark.quad(stem, f.at(0.,0.0,0.012), tip, f.at(0.,0.002,-0.012), tint);
                    }
                }
                prev = next;
            }
        }
    }
}

// A level entablature over uneven fill. Sink a separate footing into the
// surveyed grade and let the shafts take up the small difference in height.
fn support(p: &mut Palace, s: Frame, ground: &dyn Fn(f64, f64) -> f64, top: f64, radius: f64, color: Rgb) {
    let [x, level, z] = s.base;
    let y = ground(x, z);
    let width = 2.8 * radius;
    p.block([x, y - 0.65, z], s.yaw, width, width, 0.65, srgb_hex(0xab8966));
    p.column([x, y, z], s.yaw, level + top - y, radius, color);
}

fn pylon(p: &mut Palace, s: Frame, ground: &dyn Fn(f64, f64) -> f64) {
    let ochre = srgb_hex(0xb69978);
    let edge = srgb_hex(0xc5af93);
    let stone = srgb_hex(0xb99670);
    let [x, y, z] = s.base;
    // Ground-level planter between paired columns, with raised course and lip.
    let bottom = ground(x, z) - 0.65;
    p.block([x, bottom, z], s.yaw, 4.04, 2.1, y + 2.8 - bottom, stone);
    s.slab(&mut p.trim, [0., 0.5, 0.], [4.15, 0.19, 2.25], ochre);
    s.slab(&mut p.trim, [0., 2.65, 0.], [4.24, 0.22, 2.33], edge);

    for dx in [-1.0_f64, 1.] {
        for dz in [-1.0_f64, 1.] {
            let leg = Frame { base: s.at(dx * 1.38, 0., dz * 2.05), ..s };
            support(p, leg, ground, PYLON, 0.90, ochre);
            // The elbows rest on the lip. The local +z of each cast points
            // diagonally into the open coffer, leaving the robe in silhouette.
            let outset = 0.19 + 0.065 * MOURNER / 2.0_f64.sqrt();
            let foot = s.at(dx * (1.54 + outset), SHELF, dz * (2.07 + outset));
            sculpture::figure(&mut p.trim, foot, s.yaw + dx.atan2(-dz), MOURNER, Figure::Mourner, edge);
        }
    }

    // Projecting impost and shelf. The chest has four walls, a recessed
    // interior, framed faces and a wide overhanging crown.
    s.slab(&mut p.stone, [0., PYLON, 0.], [5.05, SHELF - 0.16 - PYLON, 6.48], ochre);
    s.slab(&mut p.trim, [0., SHELF - 0.16, 0.], [5.48, 0.16, 6.78], edge);
    for i in 0..4 {
        let face = Frame { base: s.base, yaw: s.yaw + i as f64 * FRAC_PI_2 };
        let (w, depth) = if i % 2 == 0 { (3.08, 2.07) } else { (4.14, 1.54) };
        let end = i % 2 == 0;
        face.slab(&mut p.stone, [0., SHELF, depth - 0.16], [if end { w } else { w - 0.64 }, BOX - 0.31, 0.32], ochre);
        face.slab(&mut p.trim, [0., SHELF + BOX - 0.31, depth - 0.12], [if end { w + 0.38 } else { w - 0.86 }, 0.31, 0.62], edge);
        for sy in [0.40, BOX - 0.74] {
            face.slab(&mut p.trim, [0., SHELF + sy, depth], [w - 0.54, 0.15, 0.18], edge);
        }
        for sign in [-1., 1.] {
            face.slab(&mut p.trim, [sign * (w / 2. - 0.35), SHELF + 0.55, depth], [0.16, BOX - 1.29, 0.18], edge);
        }
        let (span, offset, keys) = if end { (4.85, 3.24, 6) } else { (6.3, 2.525, 8) };
        for j in 0..keys {
            let pitch = span / keys as f64;
            let centre = (j as f64 + 0.5) * pitch - span / 2.;
            fret(&mut p.trim, face.forward(centre), PYLON + 0.42, offset, pitch, edge);
        }
    }
}

// A repeating Greek fret on the low band of the architrave and the projecting
// blocks under the figures. Cast only its face at this height. The deeper
// mutules and the stepped cornice above cast their full shadows.
fn fret(m: &mut MeshArrays, s: Frame, y: f64, depth: f64, pitch: f64, color: Rgb) {
    let point = |x, h| s.at(x * pitch, y + h, depth + 0.016);
    for [x0, h0, x1, h1] in [
        [-0.5, -0.257, 0.5, -0.157],
        [0.24, -0.157, 0.36, 0.257],
        [-0.36, 0.157, 0.24, 0.257],
        [-0.36, -0.048, -0.24, 0.157],
        [-0.24, -0.048, 0.10, 0.052],
    ] {
        m.quad(point(x0, h0), point(x1, h0), point(x1, h1), point(x0, h1), color);
    }
}

fn lintel(p: &mut Palace, station: impl Fn(f64) -> Frame, length: f64, shafts: &[f64], ground: &dyn Fn(f64, f64) -> f64) {
    let stone = srgb_hex(0xb19478);
    let light = srgb_hex(0xc5af93);
    let recess = srgb_hex(0xaa8766);
    // Outlying shafts on the axis of each pylon and free columns between.
    for &d in shafts {
        let tone = 0.98 + 0.04 * (d * 1.5).cos();
        support(p, station(d), ground, SOFFIT, 0.82, shade(srgb_hex(0xbb9e7e), tone));
    }

    // Sweep one stepped section through each span. Both edges of each bend
    // share their sections, so light cannot leak between pieces of cornice.
    let sections = length.ceil() as usize;
    let profile = [
        (SOFFIT, 0.96, stone),
        (SOFFIT + 0.66, 0.96, stone),
        (SOFFIT + 0.68, 1.06, recess),
        (SOFFIT + 0.82, 1.06, light),
        (SOFFIT + 0.88, 0.89, stone),
        (CORNICE - 0.74, 0.89, stone),
        (CORNICE - 0.74, 1.39, recess),
        (CORNICE - 0.55, 1.39, light),
        (CORNICE - 0.50, 1.31, stone),
        (CORNICE - 0.25, 1.31, stone),
        (CORNICE - 0.16, 1.49, light),
        (CORNICE, 1.49, light),
    ];
    let m = &mut p.trim;
    for (end, sign) in [(station(2.25), 1.), (station(length - 2.25), -1.)] {
        for pair in profile.windows(2) {
            let (h0, w0, _) = pair[0];
            let (h1, w1, color) = pair[1];
            if h0 < h1 {
                m.quad(
                    end.at(0., h0, -sign * w0),
                    end.at(0., h0, sign * w0),
                    end.at(0., h1, sign * w1),
                    end.at(0., h1, -sign * w1),
                    color,
                );
            }
        }
    }
    for i in 0..sections {
        let span = |j| station(2.25 + (length - 4.5) * j as f64 / sections as f64);
        let (a, b) = (span(i), span(i + 1));
        let mut band = |h0, w0, h1, w1, c| m.quad(a.at(0., h0, w0), b.at(0., h0, w0), b.at(0., h1, w1), a.at(0., h1, w1), c);
        band(SOFFIT, -0.96, SOFFIT, 0.96, stone);
        for pair in profile.windows(2) {
            let (h0, w0, _) = pair[0];
            let (h1, w1, color) = pair[1];
            band(h0, w0, h1, w1, color);
            band(h1, -w1, h0, -w0, color);
        }
        band(CORNICE, 1.49, CORNICE, -1.49, stone);
        let at = station(2.25 + (length - 4.5) * (i as f64 + 0.5) / sections as f64);
        for sign in [-1., 1.] {
            at.slab(m, [0., CORNICE - 1.09, sign * 1.08], [0.35, 0.35, 0.42], light);
            let face = Frame { yaw: at.yaw + (1. - sign) * FRAC_PI_2, ..at };
            fret(m, face, SOFFIT + 0.33, 0.96, (length - 4.5) / sections as f64, light);
        }
    }
}
