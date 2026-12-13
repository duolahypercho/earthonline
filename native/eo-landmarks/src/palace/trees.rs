//! The gallery screen follows National Register 04000659 §7 pp. 4–5 (the
//! 1968 redwood planting and the later cherries). The crowns follow USGS
//! NAIP r005_c012 and the banks of r7471537 in sf-lots-parks. Exact roots,
//! heights and branch habits are inferred. The weeping habit on the north
//! point follows the lagoon reference and NC State's Salix babylonica:
//! https://plants.ces.ncsu.edu/plants/salix-babylonica/

use super::Palace;
use crate::geometry::{MeshArrays, Rgb, V3, cross, normalise, shade, srgb_hex, sub};
use crate::vegetation::hash;
use std::f64::consts::{FRAC_PI_2, TAU};

#[path = "east_garden.rs"]
mod east_garden;

#[derive(PartialEq, Clone, Copy)]
enum Habit {
    Point,
    Island,
    Peninsula,
}

pub(super) fn build(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64) {
    east_garden::build(p, ground);
    let root = |x, z| {
        let [x, z] = eo_data::groundscale::plan([x, z]);
        [x, ground(x, z), z]
    };
    // The first tree leans off the point. The others follow the island,
    // north end and two flanks of the rotunda peninsula.
    for (x, z, height, reach, lean, habit) in [
        (-2531.5, -2828.2, 9.5, 5.8, 1.65, Habit::Point),
        (-2485.6, -2833.4, 8., 4.7, 1.8, Habit::Island),
        (-2514.7, -2875.1, 6., 4., 0.2, Habit::Island),
        (-2514., -2775., 11.2, 7.5, 0.23, Habit::Peninsula),
        (-2510., -2747., 8.8, 6.6, -0.51, Habit::Peninsula),
    ] {
        willow(p, root(x, z), height, reach, lean, habit);
    }
    for (x, z, height, radius) in [
        (-2587.6, -2806.5, 20., 4.9),
        (-2590., -2797.9, 23., 5.6),
        (-2592.9, -2787.7, 19., 4.8),
        (-2589., -2766., 24., 6.1),
    ] {
        conifer(p, root(x, z), height, radius, false);
    }
    // Open, wind-shaped specimens at the sides of the rotunda and near the
    // two outer courts. Keep their roots clear of the perimeter walk.
    for (x, z, height, radius) in [
        (-2525., -2728., 16.3, 4.1),
        (-2534., -2787., 21.8, 4.4),
        (-2531., -2690., 19.1, 4.9),
        (-2545., -2826.3, 20.2, 5.1),
    ] {
        conifer(p, root(x, z), height, radius, true);
    }
    cherry(p, root(-2583.7, -2770.3));
}

fn offset(p: V3, angle: f64, span: f64, rise: f64) -> V3 {
    let (s, c) = angle.sin_cos();
    [p[0] + span * c, p[1] + rise, p[2] + span * s]
}

fn along(a: V3, b: V3, t: f64) -> V3 {
    std::array::from_fn(|k| a[k] + t * (b[k] - a[k]))
}

// Swept taper. Share the sides' vertices and overlap the two sections
// inside each elbow so a crooked branch has a continuous silhouette.
fn limb(m: &mut MeshArrays, a: V3, b: V3, r: f64, tip: f64, color: Rgb) {
    let n = if r > 0.2 { 10 } else if r > 0.06 { 6 } else { 4 };
    let axis = normalise(sub(b, a));
    let u = normalise(cross(axis, if axis[1].abs() < 0.85 { [0., 1., 0.] } else { [1., 0., 0.] }));
    let v = cross(axis, u);
    let base = m.vertex_count();
    for i in 0..n {
        let (s, c) = (i as f64 * TAU / n as f64).sin_cos();
        let normal: V3 = std::array::from_fn(|k| c * u[k] + s * v[k]);
        for (centre, size, inset) in [(a, r, -0.3), (b, tip, 0.45)] {
            let pos = std::array::from_fn(|k| centre[k] + size * (normal[k] + inset * axis[k]));
            m.vertex(pos, normal, shade(color, 0.89 + 0.11 * (s * 7.).sin()));
        }
        let (l, h) = (base + 2 * i, base + 2 * ((i + 1) % n));
        m.tri_idx(l, h, h + 1);
        m.tri_idx(l, h + 1, l + 1);
    }
}

// Taper to a point at either end and curl the tip down. The landmark pass
// draws both sides. Modulate the normals across the blade like a folded rib.
fn blade(m: &mut MeshArrays, foot: V3, a: f64, length: f64, rise: f64, width: f64, color: Rgb) {
    let mid = offset(foot, a, length * 0.54, rise * 0.4 + length * 0.14);
    let (s, c) = a.sin_cos();
    let n = [-rise * c, length, -rise * s];
    let i = m.vertex(foot, n, shade(color, 0.68));
    for sign in [-1., 1.] {
        let pos = [mid[0] - sign * s * width, mid[1], mid[2] + sign * c * width];
        let fold = sign * 0.42 * (length + rise.abs());
        m.vertex(pos, [n[0] - s * fold, n[1], n[2] + c * fold], color);
    }
    m.vertex(offset(foot, a, length, rise), n, shade(color, 1.12));
    m.tri_idx(i, i + 2, i + 1);
    m.tri_idx(i + 1, i + 2, i + 3);
}

fn willow(p: &mut Palace, foot: V3, height: f64, reach: f64, lean: f64, habit: Habit) {
    let wood = srgb_hex(0x5f5040);
    let mature = habit == Habit::Point;
    let fringe = habit == Habit::Peninsula;
    let crown = offset(foot, lean, 0.21 * reach, 0.34 * height);
    let bend = offset(foot, lean - 0.42, 0.09 * reach, height * 0.17);
    limb(&mut p.bark, offset(foot, 0., 0., -0.33), bend, reach * 0.09, reach * 0.059, wood);
    limb(&mut p.bark, bend, crown, reach * 0.061, reach * 0.045, wood);
    for i in 0..6 {
        let a = i as f64 * TAU / 6.;
        limb(&mut p.bark, along(foot, bend, 0.32), offset(foot, a, 0.2 * reach, -0.18), 0.24, 0.07, wood);
    }
    let arms = if habit == Habit::Island { 7 } else { 10 };
    for i in 0..arms {
        let key = foot[0].round() as i64 * 100 + i;
        let draw = |j, k| hash(key, j, k);
        let overhang = mature && i == 0;
        let angle = lean + i as f64 * 2.4;
        let height_share = if overhang { 0.56 } else { 0.60 + 0.39 * (i as f64 / arms as f64) };
        let r = reach * (1.43 - height_share) * (0.86 + 0.2 * draw(0, 1));
        let fork = along(bend, crown, if overhang { 0.32 } else { 0.68 + 0.32 * draw(0, 2) });
        let elbow = offset(fork, angle + 0.33, 0.42 * r, 0.42 * (foot[1] + height_share * height - fork[1]));
        let knot = offset(crown, angle, 0.83 * r, (height_share - 0.34) * height);
        limb(&mut p.bark, fork, elbow, reach * 0.027, reach * 0.017, wood);
        limb(&mut p.bark, elbow, knot, reach * 0.018, 0.042, wood);
        // The shorter leafy shoots fill the upper crown. The long flexible
        // streamers below grow from the far side of the same forks.
        let shoots = match habit {
            Habit::Point => 10,
            Habit::Island => 5,
            Habit::Peninsula => 7,
        };
        for j in 0..shoots {
            let az = angle + 2.40 * j as f64 + 0.68 * draw(j, 10);
            let t = (j as f64 + 0.7) / shoots as f64;
            let root = along(elbow, knot, 0.19 + 0.81 * t);
            let end = offset(root, az, reach * (0.19 + 0.23 * draw(j, 11)), 0.19 + 1.17 * draw(j, 12));
            limb(&mut p.bark, root, end, 0.031, 0.009, wood);
            if mature && !overhang {
                let drop = (end[1] - foot[1] - 3.1) * (0.39 + 0.54 * draw(j, 21));
                pendant(&mut p.leaves, end, az, drop, srgb_hex(0x596f31), 5);
            }
            let fans = if mature { 6 } else { 4 };
            for k in 0..fans {
                let id = (j * fans + k) * 20;
                let at = along(root, end, 0.13 + 0.87 * (k as f64 + 0.9) / fans as f64);
                let dir = az + k as f64 * 2.4 + draw(id, 13);
                let hue = if draw(id, 14) > 0.5 { 0x58682f } else { 0x657c3c };
                let tint = shade(srgb_hex(hue), 0.63 + 0.34 * t + 0.31 * draw(id, 15));
                // Each blade here is a small spray of leaves. Turn the
                // top tier skyward and let the lower ones trail down.
                for l in 0..if mature { 13 } else { 9 } {
                    let a = dir + 3.5 * (draw(id + l, 16) - 0.5);
                    let size = (0.78 + 0.46 * draw(id + l, 17)) * if mature { 1. } else { 1.15 };
                    let span = size * (0.29 + 0.57 * draw(id + l, 18));
                    let rise = size * (1.58 * draw(id + l, 19) - 1.24 + 0.39 * t);
                    blade(&mut p.leaves, at, a, span, rise, size * 0.105, shade(tint, 0.73 + 0.53 * draw(id + l, 20)));
                }
            }
        }
        let forks = if overhang { 6 } else if habit == Habit::Island { 3 } else { 4 };
        for j in 0..forks {
            let az = angle + (j as f64 + draw(j, 3)) * 2.5 / forks as f64 - 1.25;
            let a = along(elbow, knot, 0.54 + 0.46 * draw(j, 4));
            let b = offset(knot, az, reach * (0.15 + 0.18 * draw(j, 5)), draw(j, 6) - 0.38);
            limb(&mut p.bark, a, b, 0.043, 0.015, wood);
            let sprays = if overhang { 8 } else if mature { 5 } else if fringe { 4 } else { 3 };
            for k in 0..sprays {
                let id = j * 10 + k;
                let seed = hash(key, id, 7);
                let start = along(a, b, 0.18 + 0.82 * (k as f64 + seed) / sprays as f64);
                let fall = if fringe {
                    // On the peninsula the longest whips almost touch the
                    // water. Keep a higher skirt on the inland walking side.
                    let bank = (start[0] - foot[0]) / reach;
                    let clear = if bank > 0.26 { -0.36 } else if bank > -0.10 { 0.42 } else { 2.58 };
                    let gap = draw(id, 8);
                    (start[1] - foot[1] - clear) * (1. - 0.29 * gap * gap)
                } else if overhang {
                    1.68 + 1.54 * draw(id, 8)
                } else {
                    height * (0.22 + if mature { 0.15 } else { 0.30 } * draw(id, 8))
                };
                let hue = if draw(id, 9) > 0.55 { 0x687538 } else { 0x576735 };
                let tint = shade(srgb_hex(hue), 0.72 + 0.58 * seed);
                let steps = if overhang { 9 } else if mature { 6 } else if fringe { 7 } else { 4 };
                pendant(&mut p.leaves, start, az + seed * 2.2 - 1.1, fall, tint, steps);
            }
        }
    }
}

fn pendant(m: &mut MeshArrays, start: V3, az: f64, length: f64, color: Rgb, steps: i64) {
    let draw = |i, k| hash((az * 10031.) as i64, i, k);
    let drift = if steps == 7 { 0.42 + 0.75 * draw(0, 1) } else { 0.21 + 0.42 * draw(0, 1) };
    let mut last = start;
    for i in 0..steps {
        let t = (i + 1) as f64 / steps as f64;
        // First the twig bends out under the weight, then its tip hangs
        // almost vertically. Neighbours share a slight easterly sweep.
        let mut tip = offset(start, az + (t * 6. + az).sin() * 0.13, drift * (1. - (1. - t).powi(4)), -length * t.powf(1.28));
        tip[0] += t * t * 0.17;
        let edge = |v| offset(v, az + FRAC_PI_2, 0.009, 0.);
        m.quad(last, edge(last), edge(tip), tip, shade(color, 0.62));
        let leaves = if steps == 9 { 8 } else { 6 };
        for j in 0..leaves {
            let k = i * leaves + j;
            let p = along(last, tip, (j as f64 + draw(k, 2)) / leaves as f64);
            let a = az + k as f64 * 2.4 + 0.87 * draw(k, 3);
            let size = (0.75 + 0.49 * draw(k, 4)) * (1.18 - t * 0.31) * match steps { 7 => 2.88, 4 => 2.2, _ => 1. };
            blade(m, p, a, size * (0.07 + 0.12 * draw(k, 5)), -size * (0.15 + 0.11 * draw(k, 6)), 0.023 * size, shade(color, 0.78 + 0.48 * draw(k, 7)));
        }
        last = tip;
    }
}

// The gallery redwoods have a dense upright habit. The exposed trees
// at either end have long uneven branches and more open needle sprays.
fn conifer(p: &mut Palace, foot: V3, height: f64, radius: f64, exposed: bool) {
    let wood = srgb_hex(0x62412f);
    let toe = offset(foot, 0., 0., -0.35);
    // Two broad pines on the narrow terminal banks. The wind stretches the
    // remaining peninsula trees into flatter, more widely spaced layers.
    let court = exposed && radius > 4.5;
    let top = if court { offset(foot, 0.13, radius * 0.22, height) }
        else if exposed { offset(foot, 0.79 + 0.66 * foot[2].cos(), radius * 0.46, height) }
        else { offset(foot, foot[0], radius * 0.12, height) };
    limb(&mut p.bark, toe, top, radius * 0.087, 0.04, wood);
    let (branches, forks, fans) = if court { (37, 5, 2) } else if exposed { (22, 4, 2) } else { (28, 5, 3) };
    for i in 0..branches {
        let draw = |j, k| hash(foot[0].round() as i64 * 100 + i, j, k);
        let t = (i as f64 + draw(0, 1)) / branches as f64;
        let a = 2.40 * i as f64 + 0.46 * draw(0, 2) + foot[2];
        let spread = if court {
            1.05 - 0.58 * t.powi(5)
        } else if exposed {
            (1.11 + 0.22 * (a - 0.6).cos()) * (1. - 0.46 * t.powi(3))
        } else {
            1. - 0.82 * t * t
        };
        let r = radius * spread * (0.79 + 0.24 * draw(0, 3));
        // The two outer crowns straddle the walking route. Keep the lower
        // trunk bare here, including clearance for the drooping side shoots.
        let base = along(toe, top, if court { 0.43 + t * 0.55 } else { 0.19 + t * 0.78 });
        let elbow = offset(base, a + 0.12, r * 0.54, 0.92 * t - 0.47);
        let tip = offset(base, a, r, draw(0, 4) + 1.52 * t - 0.61);
        limb(&mut p.bark, base, elbow, 0.104 - t * 0.05, 0.051, wood);
        limb(&mut p.bark, elbow, tip, 0.053, 0.019, wood);
        for j in 0..forks {
            let az = a + (if j % 2 == 0 { 1. } else { -1. }) * (0.62 + draw(j, 5));
            let start = if j < 2 { along(base, elbow, 0.59 + 0.39 * draw(j, 6)) }
                else { along(elbow, tip, (j - 1) as f64 / (forks - 1) as f64) };
            let end = offset(start, az, r * (0.20 + 0.22 * draw(j, 7)), draw(j, 8) - 0.56);
            limb(&mut p.bark, start, end, 0.037, 0.012, wood);
            for k in 0..fans {
                let origin = along(start, end, (k as f64 + 0.7) / fans as f64);
                let dir = az + 1.5 * (k as f64 - 1.) + 0.3 * draw(j, 9);
                let pigment = if exposed { 0x384b31 } else { 0x50653c };
                let tint = shade(srgb_hex(pigment), 0.68 + 0.38 * t + 0.43 * draw(j * 3 + k, 10));
                for leaf in 0..10 {
                    let id = (j * 3 + k) * 10 + leaf;
                    let heading = dir + 2.67 * (draw(id, 11) - 0.5);
                    let span = (0.81 + 0.86 * draw(id, 12)) * (1. - if exposed { 0.18 } else { 0.44 } * t);
                    let rise = if exposed {
                        (draw(id, 13) - 0.57) * if court { 1.72 } else { 0.93 } + 0.23 * t
                    } else {
                        2.26 * draw(id, 13) - 1.18 + t * 0.89
                    };
                    // Shorter, finer shoots at the underside of the crown.
                    let width = if court { 0.105 + 0.085 * t } else { 0.21 };
                    let span = if court { span * (0.68 + 0.32 * t) } else { span };
                    blade(&mut p.leaves, origin, heading, span, rise, width * span, shade(tint, 0.77 + 0.37 * draw(id, 14)));
                }
            }
        }
    }
}

#[test]
fn palace_court_needles_clear_the_walking_route() {
    // No bank grass in this fixture. Verify clearance under the whole
    // overhanging crown, including pendant tips on the path side.
    let site = super::generate(&|_, _| 0., None, true);
    for root in [[-2531., -2690.], [-2545., -2826.3]] {
        let [x, z] = eo_data::groundscale::plan(root);
        let lowest = site.garden[2].positions.chunks_exact(3)
            .filter(|p| (p[0] as f64 - x).hypot(p[2] as f64 - z) < 6.)
            .map(|p| p[1])
            .reduce(f32::min)
            .expect("missing outer court crown");
        assert!(lowest > 2.5, "low spray at {root:?} reaches {lowest} m");
    }
}

// Spreading deciduous crown in the open space between the rotunda and
// the northern peristyle. Shorter upward twigs form a broken silhouette.
fn cherry(p: &mut Palace, foot: V3) {
    let wood = srgb_hex(0x554539);
    let fork = offset(foot, 2.4, 0.47, 2.35);
    limb(&mut p.bark, offset(foot, 0., 0., -0.32), fork, 0.46, 0.29, wood);
    for i in 0..14 {
        let draw = |j, k| hash(i, j, k);
        let angle = i as f64 * 2.4;
        let r = 4.5 - 0.21 * i as f64;
        let bend = offset(fork, angle + 0.24, r * 0.45, 1.62 + 0.18 * i as f64);
        let knot = offset(fork, angle, r, 4.3 + 0.6 * i as f64);
        limb(&mut p.bark, fork, bend, 0.15, 0.096, wood);
        limb(&mut p.bark, bend, knot, 0.097, 0.055, wood);
        for j in 0..5 {
            let az = angle + 2.3 * (draw(j, 1) - 0.5);
            let b = along(bend, knot, (j as f64 + 0.7) / 5.);
            let end = offset(b, az, 1.35 + draw(j, 2), draw(j, 3) * 2.18);
            limb(&mut p.bark, b, end, 0.051, 0.021, wood);
            for k in 0..6 {
                let id = j * 6 + k;
                let dir = az + 2.4 * k as f64;
                let origin = along(b, end, (k as f64 + 0.8) / 6.);
                let shoot = offset(origin, dir, 0.58 + draw(id, 4) * 0.51, draw(id, 5) * 1.64 - 0.57);
                limb(&mut p.bark, origin, shoot, 0.021, 0.008, wood);
                let color = shade(srgb_hex(0x62783d), 0.48 + 0.31 * draw(id, 6) + 0.36 * (shoot[1] - foot[1]) / 12.);
                for leaf in 0..16 {
                    let l = id * 16 + leaf;
                    let at = along(origin, shoot, 0.19 + 0.81 * leaf as f64 / 16.);
                    let a = dir + leaf as f64 * 2.4;
                    let span = 0.44 + draw(l, 7) * 0.49;
                    blade(&mut p.leaves, at, a, span, draw(l, 8) * 1.36 - 0.49, span * 0.29, shade(color, 0.69 + 0.56 * draw(l, 9)));
                }
            }
        }
    }
}
