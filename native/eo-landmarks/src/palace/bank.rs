//! Lagoon edge. The water and island rings come from sf-lots-parks r7471537.
//! The planted stretches follow USGS NAIP r005_c012 and the gaps at the walks
//! in sf-city (32774728, 461291658). Individual rocks, tussocks and their
//! colours are interpretations of the water's edge in the reference photo.

use super::{Frame, Palace};
use crate::geometry::{MeshArrays, Rgb, V3, cross, normalise, shade, srgb_hex, sub};
use crate::inland_water::WaterBody;
use crate::vegetation::{field, hash, smoothstep};
use std::f64::consts::TAU;

pub(super) fn build(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64, water: Option<&WaterBody>) {
    let Some(lake) = water else { return };
    build_bank(p, ground, lake, super::garden(), super::verge());
}

fn build_bank(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64, lake: &WaterBody, garden: bool, verge: bool) {
    let scale = eo_data::groundscale::scale();
    for (i, ring) in std::iter::once(lake.polygon()).chain(lake.holes().iter().map(Vec::as_slice)).enumerate() {
        // The water is on the same side of successive edges of the outer
        // ring and its oppositely wound islands. Keep +z facing the water.
        let edges = || ring.iter().zip(ring.iter().cycle().skip(1));
        let area = edges().map(|(a, b)| a[0] * b[1] - a[1] * b[0]).sum::<f64>();
        let reverse = (area < 0.) != (i > 0);
        let mut next = 0.2 * scale;
        let mut station = 0i64;
        for (k, (a, b)) in edges().enumerate() {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let length = dx.hypot(dz);
            let yaw = if reverse { (-dz).atan2(-dx) } else { dz.atan2(dx) };
            let on_east = |v: &[f64; 2]| v[0] / scale > -2460. && (-2823.0..-2765.0).contains(&(v[1] / scale));
            let planted = garden && verge && i == 0 && on_east(a) && on_east(b);
            let mut caps = [0.; 2];
            if planted {
                let corner = |j: usize| {
                    let v = ring[j];
                    let side = |u: [f64; 2], w: [f64; 2]| {
                        let n = normalise([u[1] - w[1], 0., w[0] - u[0]]);
                        if reverse { [-n[0], 0., -n[2]] } else { n }
                    };
                    let n = normalise(mix(side(ring[(j + ring.len() - 1) % ring.len()], v), side(v, ring[(j + 1) % ring.len()]), 0.5));
                    // The lagoon retaining wall exposes part of its cap
                    // above the walking surface. The fraction is estimated
                    // from the supplied walking frames and RHAA photographs.
                    let y = (lake.level + 0.32).max(ground(v[0], v[1]) + 0.08) + EXPOSED_CAP;
                    let at = |d| [v[0] + n[0] * d, y, v[1] + n[2] * d];
                    [at(0.), at(0.34)]
                };
                let ends = [corner(k), corner((k + 1) % ring.len())];
                caps = ends.map(|pair| pair[0][1]);
                let [start, finish] = if reverse { [ends[1], ends[0]] } else { ends };
                coping(&mut p.rocks, start, finish, length, k as i64);
            }
            while next < length {
                station += 1;
                let draw = |salt| hash(i as i64, station, salt);
                let (x, z) = (a[0] + dx * next / length, a[1] + dz * next / length);
                next += (0.56 + 0.49 * draw(1)) * scale;
                let edge = Frame { base: [x, lake.level, z], yaw };
                let (x, z) = (x / scale, z / scale);
                if planted {
                    // Leave the widened overlook clear all the way to the
                    // coping. The sedge beds resume beyond its north end.
                    if z >= -2801. {
                        continue;
                    }
                    let u = (x * scale - a[0]).hypot(z * scale - a[1]) / length;
                    let rim = caps[0] * (1. - u) + caps[1] * u;
                    let density = field(x, z, 3.2, 318);
                    if density > 0.21 || draw(95) < 0.38 {
                        let [px, _, pz] = edge.at(0., 0., -0.25 - 0.24 * draw(97));
                        let y = ground(px, pz);
                        if y > lake.level - 0.06 && !lake.contains(px, pz) {
                            let root = Frame { base: [px, y - 0.044, pz], yaw };
                            let extra = (rim - y).clamp(0., 0.42);
                            let cure = field(x, z, 5.1, 802);
                            rushes(&mut p.leaves, root, station, density, cure, extra);
                            if density > 0.54 {
                                let [qx, _, qz] = root.at(0.33, 0., -0.09);
                                let qy = ground(qx, qz);
                                if !lake.contains(qx, qz) && qy > lake.level - 0.06 {
                                    let sister = Frame { base: [qx, qy - 0.044, qz], yaw };
                                    rushes(&mut p.leaves, sister, station + 1103, density * 0.77, cure, (rim - qy).clamp(0., 0.42));
                                }
                            }
                        }
                    }
                    continue;
                }
                let north = (-2850.0..-2784.0).contains(&z) && (-2567.0..-2518.0).contains(&x);
                let west = (-2790.0..-2688.0).contains(&z) && (-2566.0..-2500.0).contains(&x);
                let point = (-2765.0..-2742.0).contains(&z) && x > -2460.;
                // Isolated breaks on the long eastern shore. Leave the
                // grass between the pockets open all the way to the lake.
                let east = garden && x > -2459. && [-2772.6, -2779.5, -2793.1, -2804.2].iter().any(|centre| (z - centre).abs() < 2.4);
                if !(east || north || west || point || i > 0 && z > -2840.) {
                    continue;
                }
                let seed = station * 3 + i as i64;
                let cove = north && (-2840.0..-2808.0).contains(&z);
                let peninsula = north && z > -2799. || (-2799.0..-2780.0).contains(&z) && x < -2510.;
                let inlet = cove || peninsula;
                let rock_cover = if inlet { 0.67 } else { 0.52 };
                let rocky = draw(2) < rock_cover + field(x, z, 2.4, 418) - 0.5;
                let gravel = garden && draw(33) < if inlet { 0.36 } else { 0.14 };
                let toe = if i == 0 && (rocky || gravel) {
                    // The terrain crosses the water plane a little inside the
                    // surveyed ring on sloping banks. Fit the stones to that
                    // crossing, with smaller cobbles nested at their feet.
                    let rise = |d| {
                        let [px, _, pz] = edge.at(0., 0., d);
                        (ground(px, pz) - lake.level).max(-0.5)
                    };
                    let dry = rise(0.).max(0.);
                    (dry / (dry - rise(1.2)).max(0.01)).min(1.) * 1.2
                } else {
                    0.
                };
                if i == 0 && gravel {
                    shoal(&mut p.rocks, ground, edge, toe, seed);
                }
                if i == 0 && rocky {
                    let r = 0.24 + 0.46 * draw(3);
                    let d = 0.82 * toe + 0.46 * draw(10) - 0.17;
                    let centre = edge.at(0., 0., d);
                    stone::<8>(p, ground, Frame { base: centre, yaw }, r, seed);
                    let cobble = if north { 0.7 } else { 0.38 };
                    if draw(4) < cobble {
                        let foot = edge.at((0.48 + 0.53 * draw(12)) * r, 0., d + r * 0.6);
                        stone::<5>(p, ground, Frame { base: foot, yaw }, 0.11 + 0.21 * draw(11), -seed);
                    }
                    if inlet && draw(17) < 0.45 {
                        let foot = edge.at(-0.94 * r, 0., d + 0.18 * draw(18));
                        stone::<5>(p, ground, Frame { base: foot, yaw }, 0.15 + 0.2 * draw(19), seed + 7000);
                    }
                }

                // The paths squeeze against the two inner bends and pass
                // very close behind the planting at the peninsula's tip.
                if x < -2547. && ((-2724.0..-2714.0).contains(&z) || (-2794.0..-2785.0).contains(&z))
                    || (-2523.0..-2511.0).contains(&x) && (-2788.0..-2771.0).contains(&z)
                {
                    continue;
                }
                let root = |setback: f64| {
                    let [px, _, pz] = edge.at(0., 0., -setback * scale);
                    let y = ground(px, pz);
                    (!lake.contains(px, pz) && y > lake.level - 0.12).then_some([px, y - 0.055, pz])
                };
                // Broad drifts at the head and mouth of the inlet, with
                // shorter colonies taking the spaces between the slabs.
                let lush = cove && (-2551.0..-2525.0).contains(&x);
                let density = if lush {
                    0.79
                } else if inlet {
                    0.62
                } else {
                    0.17
                };
                let chance = density + 1.55 * (field(x, z, 2.35, 318) - 0.5) + if rocky { 0. } else { 0.17 };
                let apron = garden && cove && (-2561.0..-2528.0).contains(&x) && z < -2818.;
                if (apron || east || draw(5) < chance)
                    && let Some(at) = root(0.12 + draw(7) * if apron { 0.34 } else { 0.15 })
                {
                    let blades = if lush {
                        86. + draw(6) * 49.
                    } else if inlet {
                        54. + draw(6) * 22.
                    } else {
                        25. + draw(6) * 14.
                    };
                    let grow = if garden { sedge } else { tussock };
                    grow(&mut p.leaves, Frame { base: at, yaw }, blades.round() as i64, seed);
                }
                // Shorter daughter clumps spread inland up the slope. Seat
                // each separately so its sheaths disappear into the soil.
                if apron
                    && draw(88) < 0.62
                    && let Some(at) = root(0.71 + 0.41 * draw(89))
                {
                    sedge(&mut p.leaves, Frame { base: at, yaw }, 36, -seed);
                }
                if i == 0
                    && !(garden && cove || east)
                    && field(x, z, 3.1, 202) > 0.48
                    && draw(8) < 0.11
                    && let Some(at) = root(0.69 + draw(9) * 0.22)
                {
                    shrub(p, at, seed);
                }
            }
            next -= length;
        }
    }
}

const CAP_COURSE: f64 = 0.15;
const EXPOSED_CAP: f64 = CAP_COURSE * 0.67;

// The curved buff coping, darker wet course and alternating copper and green
// beds follow RHAA's Palace rehabilitation photos (SF Recreation & Park,
// https://sfrecpark.org/DocumentCenter/View/16352/TMG-public_publish#page=177).
// Individual stones and plant sizes are estimated from the photos. Keep the
// lower joints staggered and carry the cap across each bend in the water ring.
fn coping(m: &mut MeshArrays, start: [V3; 2], finish: [V3; 2], length: f64, seed: i64) {
    let count = (length / 0.54).round().max(1.) as i64;
    let buff = srgb_hex(0xb5a387);
    let drop = |[x, y, z]: V3, d| [x, y - d, z];
    let mut a = start;
    for j in 0..count {
        let u = if j + 1 == count { 1. } else { (j as f64 + 0.8 + 0.4 * hash(seed, j, 98)) / count as f64 };
        let b: [V3; 2] = std::array::from_fn(|k| mix(start[k], finish[k], u));
        let tint = shade(buff, 0.74 + 0.33 * hash(seed, j, 99));
        let l = mix(a[0], b[0], 0.022);
        let r = mix(a[1], b[1], 0.022);
        m.quad(a[0], a[1], r, l, shade(tint, 0.64));
        m.quad(l, r, b[1], b[0], tint);
        m.quad(a[0], b[0], drop(b[0], 0.58 + EXPOSED_CAP), drop(a[0], 0.58 + EXPOSED_CAP), shade(tint, 0.56));
        m.quad(a[1], drop(a[1], CAP_COURSE), drop(b[1], CAP_COURSE), b[1], shade(tint, 0.86));
        a = b;
    }
    let blocks = count + 1;
    for j in 0..blocks {
        let at = |n| mix(start[1], finish[1], n as f64 / blocks as f64);
        let (a, b) = (at(j), at(j + 1));
        m.quad(
            drop(a, CAP_COURSE),
            drop(a, 0.68 + EXPOSED_CAP),
            drop(b, 0.68 + EXPOSED_CAP),
            drop(b, CAP_COURSE),
            shade(buff, 0.35 + 0.31 * hash(seed, j, 101)),
        );
    }
}

// The low crowns run together in beds. Slim outer leaves curl past the coping
// and the more upright inner blades start in the same shaded sheath.
fn rushes(m: &mut MeshArrays, root: Frame, seed: i64, density: f64, cure: f64, rim_height: f64) {
    let count = (23. + 10. * density) as i64;
    let h = 0.43 + 0.31 * density + 1.31 * rim_height;
    let bronze = smoothstep(0.41, 0.87, cure);
    let base = mix(srgb_hex(0x527329), srgb_hex(0x9d632a), bronze);
    for i in 0..count {
        let draw = |salt| hash(seed, i, salt);
        let yaw = TAU * draw(20);
        let (s, c) = yaw.sin_cos();
        let (sz, sx) = (yaw + root.yaw).sin_cos();
        let age = draw(21).powf(1.35);
        let span = (0.16 + age * 0.48) * (0.79 + draw(22) * 0.42);
        let rise = h * (0.82 + draw(23) * 0.54);
        let width = 0.009 + 0.009 * draw(24);
        let tint = shade(base, 0.64 + 0.72 * draw(25));
        let at = |t: f64| {
            let r = 0.13 * age + span * t * (0.50 + 0.50 * t);
            root.at(r * c, rise * t * (1.34 - (0.35 + 0.94 * age) * t), r * s)
        };
        let side = [-sz, 0., sx];
        // Only older drooping tips need a third segment.
        let segments = if age > 0.67 { 3 } else { 2 };
        for k in 0..=segments {
            let t = k as f64 / segments as f64;
            let along = normalise(sub(at(t + 0.01), at(t - 0.01)));
            let n = normalise(cross(side, along));
            let col = shade(mix(tint, srgb_hex(0xcd9948), t * t * age * 0.75), 0.38 + 0.76 * t);
            let p = at(t);
            if k == segments {
                let v = m.vertex(p, n, col);
                m.tri_idx(v - 2, v - 1, v);
            } else {
                for sign in [-1., 1.] {
                    let w = sign * width * (1. - 0.81 * t * t);
                    let v = m.vertex(std::array::from_fn(|d| p[d] + w * side[d]), n, shade(col, 1. + sign * 0.21));
                    if k > 0 && sign > 0. {
                        m.tri_idx(v - 3, v - 2, v - 1);
                        m.tri_idx(v - 1, v - 2, v);
                    }
                }
            }
        }
    }
}

fn mix(a: V3, b: V3, t: f64) -> V3 {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

// A pocket of stream-rounded cobbles grading into the shallows. Set
// each one on the bed itself, even when the dry bank rises sharply.
fn shoal(m: &mut MeshArrays, ground: &dyn Fn(f64, f64) -> f64, edge: Frame, toe: f64, seed: i64) {
    let level = edge.base[1];
    for j in 0..2 + (4. * hash(seed, -2, 16)) as i64 {
        let draw = |salt| hash(seed, j, salt);
        let r = (0.12 + 0.09 * draw(20)) / (1. + 0.38 * j as f64);
        let t = if j % 2 == 0 { 1. } else { -1. };
        let [x, _, z] = edge.at(t * (0.18 + 0.09 * j as f64 + 0.1 * draw(21)), 0., toe + 0.52 * draw(22) - 0.12);
        let bed = ground(x, z);
        let height = r * (0.42 + 0.41 * draw(23));
        if bed > level + 0.23 || bed + height < level - 0.06 {
            continue;
        }
        let frame = Frame { base: [x, bed, z], yaw: edge.yaw + 1.57 * (draw(24) - 0.5) };
        let grey = mix(srgb_hex(0x484638), srgb_hex(0x847363), draw(25));
        let tone = |y| shade(grey, 0.53 + 0.47 * smoothstep(0.01, 0.12, y - level));
        let cap = m.vertex(frame.at(0.14 * r, height, 0.), [0., 1., 0.], tone(bed + height));
        for k in 0..5 {
            let a = (k as f64 + draw(30 + k) * 0.33) * TAU / 5.;
            let (s, c) = a.sin_cos();
            let (nz, nx) = (a + frame.yaw).sin_cos();
            let y = height * (0.32 + 0.29 * draw(40 + k));
            let rim = r * (0.82 + 0.23 * draw(50 + k));
            m.vertex(frame.at(c * rim, y, 0.73 * s * rim), [nx, 0.45, nz], tone(bed + y));
            m.vertex(frame.at(c * rim, -r, 0.73 * s * rim), [nx, 0., nz], shade(grey, 0.36));
        }
        for k in 0..5 {
            let a = cap + 1 + 2 * k;
            let b = cap + 1 + 2 * ((k + 1) % 5);
            m.tri_idx(a, cap, b);
            m.tri_idx(a + 1, a, b);
            m.tri_idx(a + 1, b, b + 1);
        }
    }
}

// Tilted split slabs, chamfered back to a smaller top face. Keep the
// weathering band at lake height independent of the slab's tilt or size.
fn stone<const N: usize>(p: &mut Palace, ground: &dyn Fn(f64, f64) -> f64, mut frame: Frame, r: f64, seed: i64) {
    let [x, level, z] = frame.base;
    let grade = ground(x, z) - level;
    if !(-0.65..1.).contains(&grade) {
        return;
    }
    let draw = |salt| hash(seed, -1, salt);
    frame.yaw += 1.05 * (draw(20) - 0.5);
    let h = (r * (0.29 + draw(1) * 0.46)).max(grade + r * 0.21);
    let depth = 0.47 + 0.49 * draw(2);
    let slope = (draw(3) - 0.5) * 0.54;
    let shift = (draw(4) - 0.5) * 0.28;
    let grey = mix(srgb_hex(0x383934), srgb_hex(0x645b4b), draw(5));
    let cap = frame.at(shift * r, h, 0.);
    let profile: [[V3; 4]; N] = std::array::from_fn(|j| {
        let side = |salt| hash(seed, j as i64, salt);
        let a = (j as f64 + 0.23 + 0.46 * side(7)) * TAU / N as f64;
        let (s, c) = a.sin_cos();
        // Project the shoulder towards a clipped rectangle. Its upper
        // fracture plane falls away obliquely along the line of the slab.
        let radius = r * (0.77 + 0.36 * side(8)) / c.abs().max(s.abs());
        let point = |size: f64, y, lean| frame.at(radius * c * size + lean * r, y, radius * depth * s * size);
        let top = h * (0.96 + slope * c - 0.13 * s + 0.08 * (side(14) - 0.5));
        [
            point(0.86, grade.min(-0.33) - 0.09, 0.),
            point(0.96 + 0.18 * side(9), top.min(0.31) * (0.09 + 0.12 * side(10)), 0.),
            point(0.84 + 0.22 * side(11), top * (0.54 + 0.33 * side(12)), shift * 0.4),
            point(0.58 + 0.28 * side(13), top, shift),
        ]
    });
    let mut face = |a: V3, b: V3, c: V3| {
        let n = normalise(cross(sub(b, a), sub(c, a)));
        let m = &mut p.rocks;
        let start = m.vertex_count();
        for pos in [a, b, c] {
            let y = pos[1] - level;
            let dry = smoothstep(0.034, 0.18, y);
            let moss = smoothstep(0.39, 0.74, field(pos[0], pos[2], 0.24, 583)) * (1. - smoothstep(0.11, 0.31, y));
            let tint = mix(grey, srgb_hex(0x4d5726), moss);
            let grain = field(pos[0], pos[2], 0.12, 311);
            let col = shade(tint, (0.39 + 0.61 * dry) * (0.68 + 0.62 * grain));
            // Keep the split edges and soften the chipped corners slightly.
            let radial = normalise(sub(pos, frame.base));
            m.vertex(pos, mix(n, radial, 0.22), col);
        }
        m.tri_idx(start, start + 1, start + 2);
    };
    for j in 0..N {
        let (a, b) = (profile[j], profile[(j + 1) % N]);
        for k in 0..2 {
            face(a[k], a[k + 1], b[k]);
            face(b[k], a[k + 1], b[k + 1]);
        }
        if hash(seed, j as i64, 91) < 0.43 {
            // A chip removed from both the lip and the face above it.
            let mut notch = mix(mix(a[3], b[3], 0.52), cap, 0.14 + 0.19 * hash(seed, j as i64, 92));
            notch[1] -= 0.15 * h;
            face(a[2], a[3], notch);
            face(a[2], notch, b[2]);
            face(b[2], notch, b[3]);
            face(a[3], cap, notch);
            face(notch, cap, b[3]);
        } else {
            face(a[2], a[3], b[2]);
            face(b[2], a[3], b[3]);
            face(a[3], cap, b[3]);
            // The stem and tip rest on this cap triangle. Only the
            // folded middle of the trapped leaf lifts off the stone.
            if r > 0.43 && j == (draw(22) * N as f64) as usize && draw(21) < 0.26 {
                let to = mix(a[3], b[3], 0.5);
                let tint = mix(srgb_hex(0x794928), srgb_hex(0xb28644), draw(23));
                leaf(&mut p.leaves, mix(cap, to, 0.22), mix(cap, to, 0.58), 0.02, 0.012, tint);
            }
        }
    }
}

// Each shoot carries three opposed pairs. New leaves stand almost
// upright between older, wider ones bending down towards the water.
fn sedge(m: &mut MeshArrays, root: Frame, blades: i64, seed: i64) {
    // Spend some of the former single ribbons on V-folds in the
    // outermost pair, where the cross section catches the light.
    let lush = blades > 80;
    let fans = if lush { (blades + 4) / 8 } else { (blades + 6) / 12 };
    let size = if lush {
        0.96
    } else if blades > 40 {
        0.88
    } else {
        0.68
    };
    let height = size * (0.78 + 0.30 * hash(seed, -1, 55));
    let base = mix(srgb_hex(0x586c26), srgb_hex(0x8a993e), hash(seed, -1, 56));
    let sheath = srgb_hex(0x41371d);
    let straw = srgb_hex(0xb08945);
    for i in 0..fans {
        let draw = |salt| hash(seed, i, salt);
        let (sz, sx) = (i as f64 * 2.39996 + draw(60)).sin_cos();
        let origin = root.at(sx * 0.14, 0., sz * 0.075 - 0.06);
        let shoot = Frame { base: origin, ..root };
        let yaw = TAU * draw(61);
        let h = height * (0.73 + 0.37 * draw(62));
        let green = shade(base, 0.77 + 0.53 * draw(63));
        if blades > 40 && draw(83) < if lush { 0.26 } else { 0.16 } {
            inflorescence(m, Frame { base: origin, yaw }, h, draw(84));
        }
        for j in 0..6 {
            let rand = |salt| hash(seed, i * 6 + j, salt);
            let age = (j / 2) as f64 * 0.36 + 0.09 + 0.18 * rand(64);
            let a = yaw + (j % 2) as f64 * (TAU / 2.) + 0.72 * (rand(65) - 0.5);
            let (s, c) = a.sin_cos();
            let (nz, nx) = (root.yaw + a).sin_cos();
            let rise = h * (0.9 + 0.19 * rand(66));
            // Younger blades emerge through a sheath. The outer blades
            // spread further over the open water than back onto the walk.
            let span = h * (0.14 + 1.11 * age) * (1. + 0.54 * s.min(0.));
            let drop = 1.79 + 0.33 * s.max(0.);
            let reach = |t: f64| {
                let r = 0.018 * age + span * t * (0.13 + t * (1.90 - 1.03 * t));
                let y = rise * t * (1. + 0.75 * age - drop * age * t * t);
                shoot.at(r * c, y, r * s)
            };
            // Spend the extra sections at the crest of the long outer
            // leaves and keep upright blades close to a straight line.
            let steps = if lush { [4, 5, 7] } else { [3, 4, 4] }[(j / 2) as usize];
            let fold = j == 4;
            let strips = if fold { 2 } else { 1 };
            let width = (0.011 + 0.008 * rand(67)) * if fold { 1.35 } else { 1. };
            let twist = 1.38 * (rand(68) - 0.5);
            let dry = age * rand(69);
            let colour = |t| {
                let fading = dry * (0.08 + 0.92 * smoothstep(0.56, 1., t));
                let blade = mix(green, straw, fading);
                mix(sheath, blade, 0.19 + 0.81 * smoothstep(0., 0.58, t))
            };
            let mut top = [0.; 3];
            for k in 0..steps {
                let t = k as f64 / steps as f64;
                let mid = reach(t);
                let along = normalise(sub(reach(t + 0.01), reach(t - 0.01)));
                let side = [-nz, 0., nx];
                let n = cross(side, along);
                let (sin, cos) = (twist * t).sin_cos();
                let across: V3 = std::array::from_fn(|d| cos * side[d] + sin * n[d]);
                top = cross(across, along);
                let w = width * (0.68 + 0.32 * smoothstep(0., 0.24, t)) * (1. - 0.87 * t * t * t);
                for column in 0..=strips {
                    let u = 2. * column as f64 / strips as f64 - 1.;
                    let crease = if u == 0. { 0.37 } else { 0. };
                    let pos = std::array::from_fn(|d| mid[d] + w * (across[d] * u - top[d] * crease));
                    let normal = std::array::from_fn(|d| top[d] - 0.53 * u * across[d]);
                    let tint = shade(colour(t), 1. + 0.17 * u + 0.46 * crease);
                    let v = m.vertex(pos, normal, tint);
                    if k > 0 && column > 0 {
                        let prev = v - strips - 1;
                        m.tri_idx(prev - 1, prev, v - 1);
                        m.tri_idx(v - 1, prev, v);
                    }
                }
            }
            let tip = m.vertex(reach(1.), top, colour(1.));
            for k in 1..=strips {
                m.tri_idx(tip - k - 1, tip - k, tip);
            }
        }
    }
}

// Spent, ochre spikes on the occasional older stem above the green fan.
fn inflorescence(m: &mut MeshArrays, stem: Frame, h: f64, lean: f64) {
    let straw = srgb_hex(0xaa8041);
    let at = |t: f64| stem.at(h * (0.22 + 0.48 * lean) * t * t, h * t * (1.68 - 0.41 * t), 0.);
    let (s, c) = stem.yaw.sin_cos();
    for k in 0..=2 {
        let t = k as f64 / 2.;
        let [x, y, z] = at(t);
        let tint = mix(srgb_hex(0x67742a), straw, t);
        let w = 0.0038 - 0.0014 * t;
        m.vertex([x + s * w, y, z - c * w], [-c, t, -s], tint);
        let v = m.vertex([x - s * w, y, z + c * w], [-c, t, -s], tint);
        if k > 0 {
            m.tri_idx(v - 3, v - 2, v - 1);
            m.tri_idx(v - 1, v - 2, v);
        }
    }
    for (t, side) in [(0.61, 1.), (0.86, -1.), (1., 0.)] {
        let start = mix(at(0.5), at(1.), t);
        let end = Frame { base: start, ..stem }.at(0.044 + 0.017 * lean, 0.037, 0.032 * side);
        leaf(m, start, end, 0.007, 0.009, shade(straw, 0.83 + 0.32 * t));
    }
}

// Long, arching sedge leaves. A twisted narrowing section follows each
// blade. The older outer growth bends down and out over the lagoon.
fn tussock(m: &mut MeshArrays, root: Frame, blades: i64, seed: i64) {
    let lush = blades > 80;
    let large = blades > 40;
    let h = (0.69 + 0.41 * hash(seed, -1, 55))
        * if lush {
            1.12
        } else if large {
            1.
        } else {
            0.76
        };
    let green = mix(srgb_hex(0x2d4921), srgb_hex(0x53762f), hash(seed, -1, 56));
    let steps = if lush { 6 } else { 4 };
    for j in 0..blades {
        let draw = |salt| hash(seed, j, salt);
        let a = j as f64 * 2.39996 + draw(40) * 0.7;
        let fan = draw(41).sqrt();
        let rise = h * (0.8 + 0.37 * draw(42));
        let span = h * (0.11 + 0.84 * fan);
        let fall = 1.08 + fan * (0.81 + 0.8 * draw(43));
        let width = 0.009 + 0.012 * draw(44);
        let twist = 1.12 * (draw(45) - 0.5);
        let tint = if draw(46) < 0.031 { srgb_hex(0x856f42) } else { shade(green, 0.72 + 0.61 * draw(47)) };
        let blade = |t: f64| {
            let (s, c) = (a + twist * t).sin_cos();
            let r = 0.091 * fan + span * (0.29 * t + 0.71 * t * t);
            root.at(r * c, rise * t * (2.18 - fall * t), r * s + span * 0.29 * t)
        };
        let mut axis = [0.; 3];
        for k in 0..steps {
            let t = k as f64 / steps as f64;
            let mid = blade(t);
            let along = normalise(sub(blade(t + 0.015), blade(t - 0.015)));
            let (s, c) = (root.yaw + a + twist * 2. * t).sin_cos();
            let side = [-s, 0., c];
            axis = normalise(cross(side, along));
            let w = width * (1. - 0.81 * t * t);
            for sign in [-1., 1.] {
                let pos = std::array::from_fn(|i| mid[i] + w * side[i] * sign);
                let normal = std::array::from_fn(|i| axis[i] - side[i] * sign * 0.47);
                let col = shade(tint, (0.61 + 0.68 * t) * (1. + 0.18 * sign));
                let v = m.vertex(pos, normal, col);
                if k > 0 && sign > 0. {
                    m.tri_idx(v - 3, v - 2, v - 1);
                    m.tri_idx(v - 1, v - 2, v);
                }
            }
        }
        let tip = m.vertex(blade(1.), axis, shade(tint, 1.23));
        m.tri_idx(tip - 2, tip - 1, tip);
    }
}

fn leaf(m: &mut MeshArrays, a: V3, b: V3, w: f64, lift: f64, tint: Rgb) {
    let [x, y, z] = mix(a, b, 0.46);
    let [c, _, s] = normalise([b[2] - a[2], 0., a[0] - b[0]]);
    let mid = [x, y + lift, z];
    let left = [x + w * c, y + 0.45 * lift, z + w * s];
    let right = [x - w * c, y + 0.45 * lift, z - w * s];
    m.tri(a, mid, left, tint);
    m.tri(mid, b, left, tint);
    m.tri(a, right, mid, shade(tint, 0.86));
    m.tri(mid, right, b, shade(tint, 0.86));
}

fn shrub(p: &mut Palace, root: V3, seed: i64) {
    let h = 0.48 + 0.46 * hash(seed, -1, 64);
    let tint = mix(srgb_hex(0x456239), srgb_hex(0x899340), hash(seed, -1, 65));
    for j in 0..8 {
        let draw = |salt| hash(seed, j, salt);
        let a = (j as f64 + draw(66)) * TAU / 8.;
        let lean = 0.15 + 0.59 * draw(67);
        let f = Frame { base: root, yaw: a };
        let b = f.at(h * lean, h * (1.08 - 0.52 * lean), 0.);
        p.bark.beam(root, b, 0.014, 0.014, srgb_hex(0x70553b));
        for k in 0..5 {
            let u = 0.31 + 0.1725 * k as f64;
            let node = Frame { base: mix(root, b, u), yaw: a + 0.6 * (draw(70 + k) - 0.5) };
            for sign in [-1., 1.] {
                let tip = node.at(0.11, 0.12 * draw(80 + k) - 0.035, sign * (0.15 - 0.08 * u));
                leaf(&mut p.leaves, node.base, tip, 0.041, 0.03, shade(tint, 0.59 + 0.71 * u));
            }
        }
    }
}

#[test]
fn palace_bank_follows_the_water_plane_and_roots_on_the_dry_side() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let (_, areas) = crate::plaza::load_areas(&paths.repo_root).unwrap();
    let lagoon = areas.into_iter().find(|a| a.id == super::LAGOON_ID).unwrap();
    // Raise the real outline to a synthetic datum to catch absolute heights.
    let water = crate::InlandWater::from_areas(vec![lagoon], None, &|_, _| Some(7.25), false).unwrap();
    let lake = water.by_id(super::LAGOON_ID).unwrap();
    let bank = lake.level + 0.36;
    let ground = |x, z| if lake.contains(x, z) { lake.level - 0.26 } else { bank };
    let empty = || Palace {
        shaft_u: None,
        rocks: MeshArrays::new("rocks"),
        bark: MeshArrays::new("twigs"),
        leaves: MeshArrays::new("leaves"),
        stone: MeshArrays::new("stone"),
        trim: MeshArrays::new("trim"),
        dome: MeshArrays::new("dome"),
        floor: MeshArrays::new("floor"),
        walk: vec![],
        barrier: vec![],
    };
    let mut p = empty();
    build(&mut p, &ground, None);
    assert_eq!(p.rocks.triangles() + p.leaves.triangles() + p.bark.triangles(), 0);
    build(&mut p, &ground, Some(lake));
    check_bank(&p, lake, bank);

    // A shallow bed exposes the cobbles and exercises their triangle
    // cost with the same mapped outline as the unmodified bank.
    let mut garden = empty();
    let shallow = |x, z| if lake.contains(x, z) { lake.level - 0.025 } else { bank };
    build_bank(&mut garden, &shallow, lake, true, false);
    check_bank(&garden, lake, bank);
    let scale = eo_data::groundscale::scale();
    let east = |v: &[f64]| v[0] > -2459. * scale && (-2808.0..-2770.).contains(&(v[2] / scale));
    assert!(garden.leaves.positions.chunks_exact(3).any(east));
    assert!(garden.rocks.positions.chunks_exact(3).any(east));
    let mut planted = empty();
    build_bank(&mut planted, &shallow, lake, true, true);
    check_bank(&planted, lake, bank);
    let caps = planted.rocks.positions.chunks_exact(3).filter(|v| east(v) && v[1] > bank);
    assert!(caps.count() > 100, "east coping buried or absent");
    let crown = (lake.level + 0.32).max(bank + 0.08) + EXPOSED_CAP;
    assert!(planted.rocks.positions.chunks_exact(3).filter(|v| east(v)).any(|v| (v[1] - crown).abs() < 1e-5));
    assert!(planted.leaves.positions.chunks_exact(3).any(east));
    assert!(planted.leaves.positions.chunks_exact(3).filter(|v| east(v)).all(|v| v[2] < -2800. * scale));
}

#[cfg(test)]
fn check_bank(p: &Palace, lake: &WaterBody, bank: f64) {
    assert!(p.rocks.min_y < lake.level && p.rocks.max_y > lake.level);
    assert!(p.bark.min_y < bank && p.bark.max_y > bank);
    for v in p.bark.positions.chunks_exact(3).filter(|v| v[1] < bank) {
        assert!(!lake.contains(v[0], v[2]), "submerged shrub root at {v:?}");
    }
    assert!(p.rocks.triangles() + p.leaves.triangles() + p.bark.triangles() <= 110_000);
    for m in [&p.rocks, &p.leaves, &p.bark] {
        assert!(m.triangles() > 0);
        let mesh = m.freeze();
        for t in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| std::array::from_fn(|k| mesh.positions[3 * i as usize + k] as f64));
            let n = cross(sub(b, a), sub(c, a));
            assert!(n.iter().any(|v| v.abs() > 1e-10), "{} collapsed {t:?}", mesh.name);
        }
    }
}

#[test]
fn palace_bank_sedge_fans_droop_over_the_lagoon_and_cobbles_follow_the_bed() {
    let mut m = MeshArrays::new("blades");
    let root = Frame { base: [-2536.25, 7.25, -2826.08], yaw: 0. };
    sedge(&mut m, root, 134, 2655);
    let local = |p: &[f64]| sub([p[0], p[1], p[2]], root.base);
    let foliage = m.positions.chunks_exact(3).map(local).collect::<Vec<_>>();
    assert!(foliage.iter().any(|p| p[2] > 0.39 && p[1] < 0.28), "no trailing tips");
    assert!(foliage.iter().any(|p| p[1] > 0.63), "no upright shoots");
    assert!(foliage.iter().all(|p| p[2] > -0.78), "fan reaches too far behind the root");
    let mut gravel = MeshArrays::new("cobbles");
    shoal(&mut gravel, &|_, _| 6.0, root, 0.2, 2655);
    assert_eq!(gravel.triangles(), 0);
    shoal(&mut gravel, &|_, _| 7.22, root, 0.2, 2655);
    assert!(gravel.min_y < 7.22 && gravel.max_y > 7.25);
}
