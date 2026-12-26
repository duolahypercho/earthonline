// SPDX-License-Identifier: Apache-2.0
//! Layered waves with an offset part and a longer sweep over the right temple.
use super::{Cut, Tessellation, baby_hairs, hairline, spline};
use glam::{Vec3, vec3};
use std::f32::consts::PI;

// Keep the part and crown in the same place as the short cut. Beyond the
// ear the wave crests drift across the head, then the ends turn outwards.
fn fall(side: f32, u: f32, t: f32, seed: f32, inner: bool) -> Vec3 {
    let s = (2. * t - 1.).max(0.);
    let body = seed - 0.5;
    let angle = 0.763 + 2.416 * u;
    let radial = vec3(side * angle.sin(), 0., angle.cos());
    let along = vec3(side * angle.cos(), 0., -angle.sin());
    let crest = (5. * u + 0.84 * side + 0.45 * body).sin();
    let phase = 2.3 * crest + 0.64 * side + 0.62 * body;
    let turn = (2.4 * PI * s + phase).sin();
    let reach = 1.277 + 0.038 * crest + 0.052 * body + 0.06 * u;
    let lift = (PI * t).sin();
    let front = (1. - 2. * u).max(0.).powi(2);
    let x = -0.234 + 0.216 * u;
    let z = 0.81 - 1.48 * u;
    let root = vec3(x, (1. - x * x - z * z).max(0.12).sqrt(), z).normalize();
    let h = (t * 2.).min(1.);
    let dir = root.lerp(radial, h) + Vec3::Y * (0.28 * (PI * h).sin() + 0.045 * h);
    let r = 1.045 + 0.173 * (h * 3.).min(1.);
    let dome = dir.normalize() * r
        + Vec3::Z * (0.106 * (1. - h))
        + vec3(side * 0.064, 0.035 + 0.028 * side, 0.043) * lift;
    let sweep = 0.128 * (3.5 * PI * s + phase).sin() + 0.065 * body;
    let width = 0.084 * turn + 0.032 * body + 0.063 * s;
    let end = dome + radial * (0.099 + width) + along * sweep + vec3(0., 0., 0.115 * front - 0.04 * s);
    let blend = (s * 2.3).min(1.);
    let mut p = dome.lerp(end, blend * (2. - blend));
    p.y -= s * reach;
    let p = p + radial * (0.117 * angle.sin().powi(4) * (t * 2.).min(1.) * (1. - 0.56 * s));
    if inner { p - radial * (0.041 * lift) } else { p }
}

// The inner edge travels close to the forehead. The outside edge lifts
// from farther back and curls away sooner, leaving the cheek visible.
fn sweep(u: f32, t: f32, seed: f32) -> Vec3 {
    let body = seed - 0.5;
    let root = hairline(-0.248 + 0.28 * u, 0.5 + 0.22 * body) + vec3(0., 0.13, -0.098) * u;
    let path = [
        root,
        vec3(0.01, 0.54, 1.13) + vec3(0.12, 0.18, -0.116) * u,
        vec3(0.32, 0.43, 1.20) + vec3(0.14, 0.24, -0.14) * u,
        vec3(0.58, 0.31, 1.15) + vec3(0.205, 0.25, -0.18) * u,
        vec3(0.81, 0.15, 1.073) + vec3(0.26, 0.27, -0.25) * u,
        vec3(0.943, -0.045, 0.956) + vec3(0.28, 0.23, -0.31) * u,
        vec3(1.044, -0.259, 0.817) + vec3(0.275, 0.17, -0.30) * u,
        vec3(1.093, -0.49, 0.755) + vec3(0.235, 0.14, -0.31) * u,
        vec3(0.946, -0.71, 0.878) + vec3(0.205, 0.18, -0.32) * u,
        vec3(0.982, -0.911, 0.857) + vec3(0.235, 0.18, -0.31) * u,
        vec3(1.127, -1.134, 0.718) + vec3(0.21, 0.18, -0.32) * u,
    ];
    let bend = (t * 4.1 * PI + 1.72 * u + 0.68 * body).sin();
    let drift = vec3(0.078 * bend, 0.2 * body, 0.071 * body - 0.053 * bend);
    spline(&path, t) + drift * (t * t)
}

pub(super) fn build(cut: &mut Cut, salt: u32, level: usize, dense: bool) {
    let grid = Tessellation::new(level, dense);
    let lining = Tessellation {
        count: (grid.count / 2).max(4),
        along: grid.along.min(12),
        wisps: 0,
        ..grid
    };
    let trim = if dense { 0. } else { 0.12 };
    let framing = Tessellation {
        count: (grid.count * 2 / 5).max(3),
        ..grid
    };
    for side in [-1., 1.] {
        let first = cut.sheets.len();
        let key = salt + if side < 0. { 4096 } else { 0 };
        let span = |u| if side < 0. { 1. - u } else { u };
        cut.layer_profile(&lining, key + 8192, 0.43, true, |u, t, s| {
            fall(side, span(u), t * 0.83, s, true)
        });
        cut.layer_profile(&grid, key, 0.79, true, |u, t, s| {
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
    cut.layer_profile(&framing, salt + 16384, 0.70, true, |u, t, s| {
        sweep(u, t, s) + Vec3::Y * (trim * t.powi(4))
    });
    if grid.wisps > 0 {
        baby_hairs(cut, salt + 20480, 100, 4);
    }
}
