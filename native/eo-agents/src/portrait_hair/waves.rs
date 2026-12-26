// SPDX-License-Identifier: Apache-2.0
//! Layered waves with an offset part and a longer sweep over the right temple.
use super::{Cut, Tessellation, hairline, noise, spline};
use glam::{Vec3, vec3};
use std::f32::consts::PI;

// Compress the side volume outside the temple, leaving room for the ear.
fn contour(mut p: Vec3) -> Vec3 {
    let x = p.x;
    let depth = (p.z.abs() - 0.2).clamp(0., 0.5);
    let side = (x.abs() - 1.01).max(0.);
    let edge = (side / 0.18).min(1.);
    let side = side * edge * (2. - edge);
    let factor = 0.12 + depth * 0.48;
    p.x -= x.signum() * factor * side;
    // Tuck the light side behind the ear before the waves drop.
    let tuck = ((-x - 0.66) * 1.65).clamp(0., 1.);
    let lift = (1. - (p.y + 0.18).abs() * 1.25).clamp(0., 1.);
    let tuck = tuck * lift * lift * (3. - 2. * lift);
    p.z -= 0.31 * tuck;
    p.x -= 0.08 * tuck * (0.5 + 0.5 * p.z.clamp(0., 1.));
    p
}

// Keep the part and crown in the same place as the short cut. Beyond the
// ear the wave crests drift across the head, then the ends turn outwards.
fn fall(side: f32, u: f32, t: f32, seed: f32, inner: bool) -> Vec3 {
    // Overlapping ribbons may extend past the first section. Ease that
    // extension so their tips do not dip down in front of the part.
    let u = u - 0.58 * u.min(0.) * (1. - 3. * t).max(0.);
    let u = u - 0.80 * (u - 1.).max(0.);
    let s = (2. * t - 1.).max(0.);
    let body = seed - 0.5;
    // At the nape, long guide spans can reverse the lining on the
    // first turn. Ease the underlayer towards the outside of the bend.
    let nape = (u - 0.66).max(0.);
    let angle = 0.763 + 2.416 * u - if inner { 0.51 * nape } else { 0. };
    let radial = vec3(side * angle.sin(), 0., angle.cos());
    let along = vec3(side * angle.cos(), 0., -angle.sin());
    let crest = (5. * u + 0.84 * side + 0.45 * body).sin();
    let layer = (13. * u + 0.8 * side + 0.4 * body).sin();
    let phase = 0.63 * side + 1.56 * crest + 0.84 * layer + 1.68 * body;
    let turn = ((2.06 + 0.25 * layer) * PI * s + phase).sin();
    let reach = 1.233 + 0.048 * crest + 0.150 * body + 0.024 * u + 0.028 * layer;
    let lift = (PI * t).sin();
    let front = (1. - 2. * u).max(0.).powi(2);
    // Stagger neighbouring roots. The lining crosses under the part
    // to carry the shadow of the upper layer between emerging locks.
    let overlap = if inner { 0.044 } else { 0.005 };
    let part = (1. - 2.5 * u).clamp(0., 1.);
    let x = -0.234 + 0.216 * u + (0.012 * body - side * overlap) * (1. - 3. * t).max(0.) * part;
    let z = 0.825 - 1.495 * u + 0.43 * (u - 0.72).max(0.);
    let root = vec3(x, (1. - x * x - z * z).max(0.12).sqrt(), z).normalize();
    let h = (t * 2.).min(1.);
    let crown = 0.28 - if inner { 0. } else { 0.84 * nape.min(0.32) };
    let dir = root.lerp(radial, h) + Vec3::Y * (crown * (PI * h).sin() + 0.045 * h);
    let lift_off = (h * 3.).min(1.);
    let radius = if inner { 1.045 - 0.048 * part } else { 1.045 };
    let r = radius + (1.218 - radius) * lift_off;
    let dome = dir.normalize() * r
        + Vec3::Z * (0.106 * (1. - h))
        + vec3(side * 0.064, 0.035 + 0.028 * side, 0.043) * lift;
    let sweep = 0.097 * (2.61 * PI * s + phase).sin() + 0.082 * body;
    let width = 0.083 * turn + 0.055 * body - 0.026 * s;
    let end = dome + radial * (0.099 + width) + along * sweep + vec3(0., 0., 0.115 * front - 0.04 * s);
    let blend = ((s + 0.115) * (1.67 + 0.44 * layer + 0.47 * body)).min(1.);
    let weight = blend * blend * (3. - 2. * blend);
    let mut p = dome.lerp(end, weight * (h * h));
    p.y -= s * reach;
    // A soft turn away from the part rather than a straight peak.
    let temple = (1. - 3.8 * u).clamp(0., 1.);
    let fringe = (1. - 2.32 * t).max(0.);
    let bend = (0.121 + 0.058 * body) * (PI * 2.32 * t).sin() * fringe;
    let arc = if side < 0. {
        let lift = (0.019 + 0.041 * body) * (1. - 3. * t).max(0.);
        vec3(-0.24 * bend, lift - 0.49 * bend, 1.04 * bend)
    } else {
        vec3(0.14 * bend, -0.23 * bend, 0.54 * bend)
    };
    let p = p + arc * temple * temple;
    // Overlap the back of the two banks as they settle over the crown.
    let p = p - Vec3::X * (side * 0.045 * (3. * (u - 0.7)).clamp(0., 1.) * lift * lift);
    let p = p + radial * (0.109 * angle.sin().powi(4) * h * (1. - 0.56 * s));
    let p = if inner { p - radial * (0.041 * lift) } else { p };
    let tip = ((t - 0.62).max(0.) / 0.38).powi(2);
    let sway = (7.7 * u + side + 0.56 * body).sin();
    contour(p + vec3(0.022 * side * sway, 0.096 * body + 0.032 * layer, 0.042 * sway) * tip)
}

// The inner edge travels close to the forehead. The outside edge lifts
// from farther back and curls away sooner, leaving the cheek visible.
fn sweep(u: f32, t: f32, seed: f32) -> Vec3 {
    let body = seed - 0.5;
    let root = hairline(-0.248 + 0.28 * u, 0.5 + 0.22 * body) + vec3(-0.024, 0.213, -0.088) * u;
    // Vary the lift along the edge, where the sweep turns across the
    // forehead. Rejoin the long arc before the locks reach the temple.
    let lift = 0.018 * body;
    let arc = vec3(0.021 * body, lift, -0.008 * body);
    let path = [
        root,
        vec3(0.01, 0.54, 1.13) + vec3(0.113, 0.248, -0.091) * u,
        vec3(0.32, 0.43, 1.20) + vec3(0.14, 0.27, -0.135) * u,
        vec3(0.58, 0.31, 1.15) + vec3(0.205, 0.25, -0.18) * u,
        vec3(0.81, 0.15, 1.073) + vec3(0.26, 0.27, -0.25) * u,
        vec3(0.943, -0.045, 0.956) + vec3(0.28, 0.23, -0.31) * u,
        vec3(1.044, -0.259, 0.817) + vec3(0.275, 0.17, -0.30) * u,
        vec3(1.093, -0.49, 0.755) + vec3(0.235, 0.14, -0.31) * u,
        vec3(0.988, -0.71, 0.836) + vec3(0.205, 0.18, -0.32) * u,
        vec3(0.979, -0.911, 0.831) + vec3(0.235, 0.18, -0.31) * u,
        vec3(1.127, -1.134, 0.718) + vec3(0.21, 0.18, -0.32) * u,
    ];
    let bend = (t * 4.1 * PI + 1.72 * u + 0.68 * body).sin();
    let drift = vec3(0.078 * bend, 0.2 * body, 0.071 * body - 0.053 * bend);
    let fringe = (1. - 4. * t).max(0.);
    let edge = Vec3::Y * (0.052 * body * (PI * (2.9 * t).min(1.)).sin());
    contour(spline(&path, t) + drift * (t * t) + arc * (fringe * fringe * (3. - 2. * fringe)) + edge)
}

pub(super) fn build(cut: &mut Cut, salt: u32, level: usize, dense: bool, lob: bool) {
    let fall = if lob { super::lob::fall } else { fall };
    let grid = Tessellation {
        // Keep the loose fibres close to the guide on the tight bends
        // above the ear and at the back of the part.
        wisp_bend: if lob { 1. } else { 0.40 },
        ..Tessellation::new(level, dense)
    };
    let lining = Tessellation {
        count: (grid.count / 2).max(4),
        along: grid.along.min(12),
        wisps: 0,
        ..grid
    };
    let trim = if dense {
        0.
    } else if lob {
        0.09
    } else {
        0.12
    };
    // The sparse lob needs wider tips where fine flyaways disappear.
    let free = if dense { 0.64 } else { 0.49 };
    let lining_free = if lob { 0.35 } else { 0.43 };
    let lining_length = if lob { 0.82 } else { 0.83 };
    let outer_free = if lob { free } else { 0.79 };
    let fringe_free = if lob { free } else { 0.70 };
    let framing = Tessellation {
        count: (grid.count * 2 / 5).max(3),
        ..grid
    };
    let first_side = cut.vertices.len();
    for side in [-1., 1.] {
        let first = cut.sheets.len();
        let key = salt + if side < 0. { 4096 } else { 0 };
        let span = |u| if side < 0. { 1. - u } else { u };
        cut.layer_profile(&lining, key + 8192, lining_free, true, |u, t, s| {
            fall(side, span(u), t * lining_length, s, true)
        });
        cut.layer_profile(&grid, key, outer_free, true, |u, t, s| {
            fall(side, span(u), t, s, false) + Vec3::Y * (trim * t.powi(4))
        });
        // A two-segment reduction needs a sample on the crown before
        // the locks turn down the back. Share this row between both arcs.
        let last = cut.sheets.len();
        for i in first..last {
            let (base, [across, along]) = cut.sheets[i];
            if cut.vertices[base as usize].p.z > 0.08 {
                continue;
            }
            let split = (along + 1) / 2;
            cut.sheets[i].1[1] = split;
            cut.sheets
                .push((base + (split * (across + 1)) as u32, [across, along - split]));
        }
        cut.sheets[first..].sort_unstable_by_key(|sheet| sheet.0);
    }
    // A long lock covers considerably more scalp per step near the
    // part than a short one. Compress the feathered length at its root
    // while keeping the strand tips, motion weights and bind unchanged.
    let feather = |locks: &mut [super::Sample], gain: f32| {
        for v in locks.iter_mut().filter(|v| !v.wisp && v.root_to_tip < 0.30) {
            let t = v.root_to_tip;
            v.uv.y = t + gain * t * (1. - t / 0.30).powi(3);
        }
    };
    feather(&mut cut.vertices[first_side..], 1.75);
    let first_fringe = cut.vertices.len();
    cut.layer_profile(&framing, salt + 16384, fringe_free, true, |u, t, s| {
        if lob {
            let setback = trim * t * t;
            super::lob::sweep(u, t - setback, s) + Vec3::Y * (trim * 0.25 * t.powi(4))
        } else {
            sweep(u, t, s) + Vec3::Y * (trim * t.powi(4))
        }
    });
    feather(&mut cut.vertices[first_fringe..], 0.40);
    if grid.wisps > 0 {
        edge(cut, salt + 20480, lob);
    }
}

// The comb sweeps away from the part in two directions. Grow the
// shorter fibres on the same scalp, with a few curling back towards
// the brow. They stay close to the head, even when the long ends sway.
fn edge(cut: &mut Cut, salt: u32, lob: bool) {
    let steps = 6;
    cut.edge = Some((cut.vertices.len(), steps));
    cut.fit_edge_rows = true;
    let part = if lob { -0.284 } else { -0.234 };
    let count = if lob { 208 } else { 180 };
    let part_count = 80;
    for i in 0..count + part_count {
        let key = salt + 5 * i;
        let side = if i % 2 == 0 { -1. } else { 1. };
        let (root, tangent, length, lift) = if i < count {
            let a = -0.81 + 1.62 * (i as f32 + noise(key)) / count as f32;
            let side = if a < part { -1. } else { 1. };
            let sweep = a.max(0.);
            let tuck = (part - a).max(0.);
            let crown = if lob { 0.533 - 0.041 * tuck } else { 0.529 + 0.087 * (6.5 * tuck).sin() };
            let height = 0.912 * (crown - 0.26 * sweep - 0.178 * sweep * sweep)
                - 0.81 * (tuck - 0.42).max(0.)
                + 0.013 * (10. * a + 0.6).sin()
                + 0.046 * (noise(key + 1) - 0.5);
            let (x, z) = a.sin_cos();
            let radius = (1. - height * height).sqrt();
            let root = vec3(x * radius, height, z * radius);
            let across = vec3(z, 0., -x);
            let up = root.cross(across);
            let loose = noise(key + 2) < 0.19;
            let angle = if loose { -0.15 - 0.87 * noise(key + 3) } else { 0.32 + 0.64 * noise(key + 3) };
            let tangent = across * (side * angle.cos()) + up * angle.sin();
            let length = if loose { 0.041 + 0.101 * noise(key + 1) } else { 0.194 + 0.19 * noise(key + 2) };
            let lift = if loose { 0.015 } else { 0.074 };
            (root, tangent, length, lift)
        } else {
            // Stagger the roots along the split. The comb line curves
            // towards the crown and the shafts leave it at a shallow angle.
            let h = (i as f32 - count as f32 + noise(key)) / part_count as f32;
            let z = 0.82 - 0.55 * h;
            let x = part + 0.105 * h + 0.019 * (9. * h).sin() + 0.047 * (noise(key + 1) - 0.5);
            let root = vec3(x, (1. - x * x - z * z).sqrt(), z);
            let along = vec3(0., z, -root.y).normalize();
            let tangent = along.cross(root) * side + along * (0.16 + 0.33 * noise(key + 2));
            let length = 0.40 + 0.36 * noise(key + 3);
            let lift = if lob { 0.172 - 0.104 * h } else { 0.251 - 0.041 * h };
            (root, tangent.normalize(), length, lift)
        };
        let lateral = root.cross(tangent);
        let seed = noise(key + 4);
        let width = 0.004 + 0.003 * seed;
        let curl = 0.103 * (noise(key + 1) - 0.5);
        cut.sheet([1, steps], (seed * 255.) as u8, 0.04, true, |u, t| {
            let drift = curl * t * t + (u - 0.5) * width * (1. - 0.54 * t * t);
            let direction = (root + tangent * (t * length) + lateral * drift).normalize();
            let rise = if i < count {
                0.002 + 0.008 * t + lift * (PI * t).sin()
            } else {
                // Lift away from the split early and follow the crown.
                // The trailing end sinks into the next lock.
                let height = (t * 2.6).min(1.);
                0.002 + (lift + 0.06 * (seed - 0.5)) * height * (2. - height)
                    + 0.034 * (PI * t).sin() - 0.071 * t * t
            };
            direction * (1. + rise)
        });
    }
}
