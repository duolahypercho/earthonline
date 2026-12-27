// SPDX-License-Identifier: Apache-2.0
//! A high ponytail with a wrapped root and a loose, layered fall.
use super::{Cut, PortraitHair, TIE, Tessellation, tied_edge, gather, lock, noise, spline};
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
    let s = t * (0.925 + 0.075 * seed);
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
    let taper = 1. - (0.82 + 0.04 * seed) * s.powi(4);
    let fold = 0.022 * (3. * angle + 7. * s).sin() + 0.014 * (6. * angle - 5. * s).cos();
    let wave = (seed - 0.5) * 0.065 + 0.03 * (s * 2.57 * PI + angle + seed).sin();
    let radius = (shape + (fold + wave) * lift) * taper;
    let depth = if inner { 0.83 } else { 1. };
    p + radial * (depth * radius)
}

// Short temple hairs separate from the comb in groups. Follow the
// forehead around the skull before tapering at different lengths.
fn temples(cut: &mut Cut, tess: &Tessellation, salt: u32) {
    for side in [-1., 1.] {
        let base = salt + if side < 0. { 0 } else { 512 };
        for i in 0..3 {
            let k = base + i * 41;
            let f = i as f32;
            let angle = side * (0.74 + 0.107 * f + 0.058 * (noise(k + 2) - 0.5));
            let root = gather(0.5 - angle / TAU, 0., 0.5);
            let length = 0.16 + 0.105 * noise(k) + 0.046 * f;
            let bend = 0.12 * (noise(k + 1) - 0.5);
            let azimuth = root.x.atan2(root.z);
            lock(cut, tess, k, 1, 0.18, |t| {
                let curve = (PI * t).sin();
                let a = azimuth + side * (0.117 * t + bend * curve);
                let (sin, cos) = a.sin_cos();
                let y = root.y - length * t;
                // The temple rounds out below the root, especially where
                // the last lock passes in front of the ear.
                let radius = root.length() + 0.074 * curve + 0.044 * t;
                let radial = (radius * radius - y * y).sqrt();
                let width = (0.006 + 0.001 * f) * (1. - 0.83 * t * t);
                (vec3(sin * radial, y, cos * radial), vec3(cos, 0., -sin) * width)
            });
        }
    }
}

pub(super) fn build(cut: &mut Cut, salt: u32, level: usize, dense: bool) {
    let tess = Tessellation::new(level, dense);
    super::gathered(cut, &tess, salt, level == 0 && !dense);
    let side = if noise(salt + 2000) > 0.5 { 1. } else { -1. };
    let outer = Tessellation {
        count: [19, 12, 12, 10][level],
        along: (tess.along + 4).max(13),
        wisps: tess.wisps.min(1),
        tip_taper: 0.62,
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
    temples(cut, &tess, salt + 6400);
    if tess.wisps > 0 {
        tied_edge(cut, salt + 8000, 300, 5, PortraitHair::Ponytail);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn temple_locks_follow_the_hairline_without_reaching_the_brow() {
        use super::super::{Cut, Tessellation, style_salt};
        for index in [0, 4, 13] {
            let mut cut = Cut::default();
            super::temples(&mut cut, &Tessellation::new(0, true), style_salt(index) + 6400);
            for &(start, [width, length]) in &cut.sheets {
                let rows = &cut.vertices[start as usize..][..(width + 1) * (length + 1)];
                let tip = rows.last().unwrap();
                assert!(tip.p.y > -0.24);
                for row in rows.chunks_exact(width + 1) {
                    assert!(row[0].p.distance(row[width].p) < 0.022);
                    if row[0].root_to_tip >= 0.3 {
                        assert!(row[0].p.length() > 1.);
                    }
                }
            }
        }
    }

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
