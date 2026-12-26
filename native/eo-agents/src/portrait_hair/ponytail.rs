// SPDX-License-Identifier: Apache-2.0
//! A high ponytail with a wrapped root and a loose, layered fall.
use super::{Cut, TIE, Tessellation, tied_edge, gather, lock, noise, spline};
use glam::{Vec3, vec3};
use std::f32::consts::{PI, TAU};

const AXIS: Vec3 = vec3(0., 0.64, -0.768);

fn wrap(cut: &mut Cut, tess: &Tessellation, salt: u32) {
    let axis = AXIS.normalize();
    let back = axis.cross(Vec3::X);
    // The strand winds around the compressed section, with both ends
    // buried. The four arcs survive the two-row reduction of actor locks.
    for i in 0..4 {
        lock(cut, tess, salt + i * 37, 1, 0.03, |t| {
            let s = (i as f32 + t) * 0.25;
            let angle = TAU * (1.10 * s + 0.08);
            let radial = Vec3::X * angle.cos() + back * angle.sin();
            let tuck = (1. - (PI * s).sin()).powi(4);
            let radius = 0.229 - 0.060 * tuck + 0.009 * (3. * angle).sin();
            let height = 0.087 + 0.106 * s;
            let width = 0.058 + 0.006 * (2. * angle).cos();
            (TIE + axis * height + radial * radius, axis * width)
        });
    }
}

// The bundle first follows the tension at the tie. Gravity takes over
// behind the crown. Its last bend frees the ends from the nape.
fn fall(t: f32, side: f32) -> Vec3 {
    let p = spline(
        &[
            TIE + AXIS * 0.07,
            vec3(-0.08, 0.956, -0.928),
            vec3(-0.15, 1.034, -1.162),
            vec3(-0.23, 1.016, -1.398),
            vec3(-0.30, 0.908, -1.590),
            vec3(-0.39, 0.730, -1.744),
            vec3(-0.47, 0.490, -1.860),
            vec3(-0.48, 0.250, -1.970),
            vec3(-0.42, 0.030, -2.040),
            vec3(-0.30, -0.259, -2.095),
            vec3(-0.18, -0.607, -2.120),
            vec3(-0.09, -0.983, -2.147),
            vec3(-0.11, -1.268, -2.170),
        ],
        t,
    );
    vec3(TIE.x + (p.x - TIE.x) * side, p.y, p.z)
}

fn bundle(u: f32, t: f32, seed: f32, side: f32, inner: bool) -> Vec3 {
    let s = t * (0.94 + 0.06 * seed);
    let p = fall(s, side);
    let tangent = fall(s + 0.004, side) - fall(s - 0.004, side);
    let back = tangent.cross(Vec3::X).normalize();
    let right = back.cross(tangent).normalize();
    // Follow a single cross section through the bend. The fine wave
    // develops after the tie and the tips separate at different heights.
    let angle = (0.5 - u) * TAU + 0.62 * s;
    let radial = right * angle.cos() + back * angle.sin();
    let lift = (s * 4.).min(1.);
    let shape = 0.173 + 0.155 * lift * (2. - lift);
    let taper = 1. - 0.88 * s.powi(4);
    let fold = 0.022 * (3. * angle + 7. * s).sin() + 0.014 * (6. * angle - 5. * s).cos();
    let wave = (seed - 0.5) * 0.065 + 0.03 * (s * 2.57 * PI + angle + seed).sin();
    let radius = (shape + (fold + wave) * lift) * taper;
    let depth = if inner { 0.83 } else { 1. };
    p + radial * (depth * radius)
}

// Shorter hairs escape forward of the ears. The tips stop above the jaw
// so they can move with the head even when the chin turns to a shoulder.
fn temples(cut: &mut Cut, tess: &Tessellation, salt: u32) {
    for side in [-1., 1.] {
        let mirror = vec3(side, 1., 1.);
        let base = salt + if side < 0. { 0 } else { 512 };
        for i in 0..3 {
            let k = base + i * 41;
            let f = i as f32;
            let angle = side * (0.76 + 0.096 * f + 0.043 * (noise(k + 2) - 0.5));
            let root = gather(0.5 - angle / TAU, 0., 0.5) * mirror;
            let length = 0.78 - 0.16 * f + 0.19 * noise(k);
            let bend = 0.15 * (noise(k + 1) - 0.5);
            let z = 0.753 - 0.07 * f;
            let strand = [
                root,
                vec3(0.924 + 0.025 * f, 0.17 - 0.05 * f, z + 0.089),
                vec3(0.986 + 0.032 * f, -0.029, z + 0.069),
                vec3(1.017 + 0.038 * f + 0.5 * bend, -0.215, z + 0.035),
                vec3(1.021 + bend, -0.407, z + 0.047 + bend),
                vec3(0.962 + bend, -0.618, z + 0.088),
            ];
            lock(cut, tess, k, 1, 0.64, |t| {
                let width = (0.014 - 0.003 * f) * (1. - 0.86 * t * t);
                (
                    (spline(&strand, length * t)
                        + vec3(0.035, 0., -0.021) * t * (5.4 * t + f + 3. * bend).sin()
                        + vec3(0.064, 0., 0.050) * (PI * t).sin() * (1. - t).powi(2)) * mirror,
                    vec3(1., 0., -0.65 * side) * width,
                )
            });
        }
    }
}

fn close_temples(cut: &mut Cut, tess: &Tessellation, salt: u32) {
    for side in [-1., 1.] {
        let mirror = vec3(side, 1., 1.);
        let base = salt + if side < 0. { 0 } else { 512 };
        for i in 0..3 {
            let k = base + i * 41;
            let f = i as f32;
            let angle = side * (0.73 + 0.103 * f + 0.031 * (noise(k + 2) - 0.5));
            let root = gather(0.5 - angle / TAU, 0., 0.5) * mirror;
            let length = 0.80 - 0.21 * f + 0.15 * noise(k);
            let bend = 0.11 * (noise(k + 1) - 0.5);
            let z = 0.755 - 0.064 * f;
            let temple = vec3(0.867 + 0.027 * f, 0.15 - 0.049 * f, z + 0.014);
            let strand = [
                root,
                root.lerp(temple, 0.5) + vec3(0.046, 0.012, 0.032),
                temple,
                vec3(0.907 + 0.021 * f, -0.015, z + 0.033),
                vec3(0.949 + 0.028 * f + bend, -0.19, z - 0.032),
                vec3(0.931 + 0.022 * f, -0.38, z + 0.039),
                vec3(0.901 + bend, -0.59, z + 0.061),
            ];
            lock(cut, tess, k, 1, 0.64, |t| {
                let width = (0.012 - 0.002 * f) * (1. - 0.88 * t * t);
                let v = t * length;
                let wave = v * (TAU * 1.14 * v + f + 3. * bend).sin();
                let p = spline(&strand, v)
                    + vec3(0.09, 0., 0.071) * (PI * t).sin() * (1. - t).powi(2)
                    + vec3(0.033, 0., -0.055) * wave;
                (p * mirror, vec3(1., 0., -0.76 * side) * width)
            });
        }
    }
}

pub(super) fn build(cut: &mut Cut, salt: u32, level: usize, dense: bool) {
    let tess = Tessellation::new(level, dense);
    super::gathered(cut, &tess, salt, false);
    let side = if noise(salt + 2000) > 0.5 { 1. } else { -1. };
    let outer = Tessellation {
        count: [19, 12, 12, 10][level],
        along: (tess.along + 4).max(13),
        wisps: tess.wisps.min(1),
        ..tess
    };
    let lining = Tessellation {
        count: [8, 6, 0, 0][level],
        along: tess.along.min(15),
        wisps: 0,
        ..tess
    };
    let first = cut.sheets.len();
    if level < 2 {
        cut.layer_profile(&lining, salt + 3200, 0.88, true, |u, t, seed| {
            bundle(u, t, seed, side, true)
        });
    }
    cut.layer_profile(&outer, salt + 4096, 0.95, true, |u, t, seed| {
        bundle(u, t, seed, side, false)
    });
    // The coarsest actor mesh samples just two segments per sheet. Split
    // at the bend so the first segment still reaches the crest. Both
    // ranges reference the same row, preserving the tangents and UVs.
    for i in first..cut.sheets.len() {
        let (base, [across, along]) = cut.sheets[i];
        let split = (along * 5 + 6) / 12;
        cut.sheets[i].1[1] = split;
        cut.sheets.push((
            base + (split * (across + 1)) as u32,
            [across, along - split],
        ));
    }
    cut.sheets[first..].sort_unstable_by_key(|sheet| sheet.0);
    wrap(cut, &lining, salt + 5120);
    if tess.wisps > 0 {
        close_temples(cut, &tess, salt + 6400);
        tied_edge(cut, salt + 8000, 300, 5);
    } else {
        temples(cut, &tess, salt + 6400);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flyaways_follow_the_inside_of_the_ponytail_bend() {
        for index in [28, 110] {
            let cut = super::super::build(super::super::PortraitHair::Ponytail, index, 0, true);
            let mut checked = 0;
            for tri in &cut.triangles {
                let [a, b, c] = tri.map(|i| cut.vertices[i as usize]);
                if !a.wisp || a.p.z > -1. || a.free <= 0. {
                    continue;
                }
                let face = (b.p - a.p).cross(c.p - a.p);
                assert!(face.dot(a.normal + b.normal + c.normal) > 0., "{index} {tri:?}");
                checked += 1;
            }
            assert!(checked > 0);
        }
    }

    #[test]
    fn ponytail_stays_above_the_crown_and_falls_clear_of_the_nape() {
        for index in [0, 1, 4, 7, 13] {
            for (level, dense) in [(0, true), (0, false), (1, false), (2, false), (3, false)] {
                let cut =
                    super::super::build(super::super::PortraitHair::Ponytail, index, level, dense);
                let mut crest = 0_f32;
                let mut length = 0_f32;
                for v in cut.vertices.iter().filter(|v| !v.wisp) {
                    if v.p.z < -1. {
                        crest = crest.max(v.p.y);
                    }
                    if v.p.y < -0.6 && v.free > 0.5 {
                        assert!(v.p.z < -1.7);
                        assert!(v.free > 0.6);
                        length = length.max(-v.p.y);
                    }
                }
                assert!(crest > 1.28 && length > 1.22);
            }
        }
    }
}
