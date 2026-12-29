// SPDX-License-Identifier: Apache-2.0
//! An angled, side-swept lob. The longer front section curves inward.
//! The nape is shorter so the ends sit above a turned collar.
use super::{hairline, spline};
use glam::{Vec3, vec3};
use std::f32::consts::PI;

fn ease(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(super) fn fall(side: f32, u: f32, t: f32, seed: f32, inner: bool) -> Vec3 {
    section(side, u, t, seed, inner, false)
}

// The close lining should stay behind the narrower outer sections at
// the part. The coarser cut uses the original overlap across the crown.
pub(super) fn lining(side: f32, u: f32, t: f32, seed: f32) -> Vec3 {
    section(side, u, t, seed, true, true)
}

fn section(side: f32, u: f32, t: f32, seed: f32, inner: bool, recess: bool) -> Vec3 {
    let u = u - 0.80 * ((u - 1.).max(0.) + u.min(0.));
    let body = seed - 0.5;
    let heavy = (side + 1.) * 0.5;
    let front = 1. - ease(3.1 * u);
    let angle = 1.038 - 0.161 * heavy + (2.136 + 0.161 * heavy) * u;
    let radial = vec3(side * angle.sin(), 0., angle.cos());
    let along = vec3(side * angle.cos(), 0., -angle.sin());
    let part = -0.284 + 0.243 * u + 0.042 * front - side * 0.014 + 0.014 * (4.2 * u).sin();
    let depth = 0.815 - 1.457 * u + (0.028 - 0.015 * body) * front;
    let root = vec3(
        part,
        (1. - part * part - depth * depth).max(0.15).sqrt(),
        depth,
    );
    let shoulder = if recess {
        ease((root.y - 0.58) / 0.12) * ease((depth - 0.20) / 0.17)
    } else {
        0.
    };
    let drift = (7.1 * u - 0.54 * side).sin();
    let turn = (11.4 * u + 0.7 * side).cos();
    let arch = |h: f32| {
        let lift = (PI * h).sin();
        let dir =
            root.lerp(radial, h) + vec3(0.074 * side, 0.185 + 0.08 * heavy * front, 0.024) * lift;
        let radius = 1.003 + 0.166 * ease(1.82 * h) + (0.029 * body + 0.018 * drift) * lift;
        let mut p = dir.normalize() * radius;
        p.y *= 0.968;
        p.z += (0.099 + 0.011 * front) * (1. - h);
        p += radial * (0.085 * angle.sin().powi(4) * ease(1.25 * h));
        if inner {
            let offset =
                vec3(-0.075 * side, 0.016, 0.012).lerp(vec3(-0.023 * side, 0.004, 0.002), shoulder);
            p += offset * (1. - h);
        }
        p + Vec3::Z * (0.021 * front * lift * lift + 0.056 * front * h * h)
    };
    let tuck = (1. - heavy) * front;
    // Keep the cut line continuous behind the ear. The shorter inner
    // layer is sampled further up the same guide, under the outer ends.
    let length =
        1.247 + 0.186 * front * heavy + 0.081 * tuck + 0.031 * drift + 0.022 * turn + 0.067 * body
            - 0.165 * ease(2.1 * u - 1.1);
    let end = |s: f32| {
        let bend = s * s;
        let reach = 1.184
            + 0.079 * angle.sin().powi(4)
            + 0.044 * front * heavy * s
            + 0.043 * (PI * s).sin()
            - 0.216 * bend
            + 0.027 * drift * s;
        let slide = 0.118 * tuck + 0.038 * turn * s + 0.014 * body;
        radial * reach + along * (slide * s) + vec3(0., -length * s, 0.157 * front * heavy * bend)
    };
    let knots = [
        arch(0.),
        arch(0.116),
        arch(0.293),
        arch(0.483),
        arch(0.681),
        arch(0.86),
        arch(1.),
        end(0.14),
        end(0.31),
        end(0.49),
        end(0.67),
        end(0.84),
        end(1.),
    ];
    let phase = 1.42 * drift + 0.92 * turn + 0.35 * body;
    let breeze = (t * 2.09 * PI + phase).sin();
    let p = spline(&knots, settle(t))
        + (radial * (0.043 * breeze + 0.024 * body) + along * (0.029 * drift)) * (t * t);
    if inner {
        let crown = shoulder * (1. - ease(3.3 * t));
        let seat =
            p.normalize_or(Vec3::Y) * (0.025 * crown * ease(9. * t) * ease((p.y - 0.62) / 0.15));
        p - seat - radial * (0.043 * (PI * t).sin())
    } else {
        p
    }
}

// The last rows concentrate the feathered tips around the cut line.
fn settle(t: f32) -> f32 {
    let end = ((t - 0.65) / 0.35).max(0.);
    t + 0.196 * end * end * (1. - end)
}

// The leading edge crosses the forehead before it falls in front of the
// cheek. The layers behind it break earlier, and curve back over the ear.
pub(super) fn sweep(u: f32, t: f32, seed: f32) -> Vec3 {
    // A loose fibre may wander beyond the inner edge. Keep that
    // continuation outside the temple without pinching its chart.
    let u = u.max(0.) + 0.16 * u.min(0.);
    let body = seed - 0.5;
    let root = hairline(-0.376 + 0.202 * u, 0.5 + 0.46 * body) + vec3(-0.005, 0.127, -0.099) * u;
    let path = [
        root,
        vec3(-0.096, 0.484, 1.032) + vec3(0.162, 0.189, -0.087) * u,
        vec3(0.255, 0.422, 1.070) + vec3(0.203, 0.210, -0.136) * u,
        vec3(0.535, 0.32, 1.023) + vec3(0.213, 0.231, -0.193) * u,
        vec3(0.738, 0.15, 0.988) + vec3(0.239, 0.26, -0.249) * u,
        vec3(0.917, -0.05, 0.934) + vec3(0.222, 0.22, -0.293) * u,
        vec3(1.030, -0.295, 0.853) + vec3(0.190, 0.169, -0.391) * u,
        vec3(1.092, -0.518, 0.768) + vec3(0.146, 0.132, -0.414) * u,
        vec3(1.088, -0.747, 0.715) + vec3(0.130, 0.103, -0.432) * u,
        vec3(1.043, -0.966, 0.689) + vec3(0.129, 0.091, -0.441) * u,
        vec3(0.980, -1.162, 0.677) + vec3(0.128, 0.079, -0.451) * u,
        vec3(0.914, -1.33, 0.673) + vec3(0.135, 0.073, -0.446) * u,
        vec3(0.859, -1.462, 0.682) + vec3(0.150, 0.068, -0.464) * u,
    ];
    let turn = (t * 2.12 * PI + 2.65 * u + 0.4 * body).sin();
    let group = (7.3 * u + 0.65 + 0.2 * body).sin();
    let drift = vec3(
        0.034 * turn + 0.021 * body + 0.009 * group,
        0.054 * body + 0.014 * group,
        0.039 * body - 0.028 * turn + 0.01 * group,
    );
    let lift = 0.027 * body + 0.009 * (8.1 * u + 0.4).sin();
    let edge = 1. - ease(3.2 * t);
    let arc = 0.019 * ease(5. * t - 0.5) * (1. - ease(3. * t - 1.5));
    spline(&path, settle(t)) + drift * (t * t) + Vec3::Y * (lift * edge) + Vec3::Z * arc
}

// Let the fine tips gather into small, uneven groups. The outer side
// locks retain their two boundary columns for overlap below the ear.
pub(super) fn ends(cut: &mut super::Cut, first: usize, side: bool) {
    for &(start, [across, along]) in &cut.sheets[first..] {
        let stride = across + 1;
        let lock = &mut cut.vertices[start as usize..][..stride * (along + 1)];
        let phase = f32::from(lock[0].seed) * (2. * PI / 255.);
        let outer = side && along > 12;
        let center = 0.5 + 0.29 * phase.sin();
        let taper = if outer {
            0.34
        } else if side {
            0.66
        } else {
            0.57
        };
        let taper = taper * (0.88 + 0.12 * (phase + 1.43).sin());
        let mut first_row = along;
        for (j, row) in lock.chunks_exact_mut(stride).enumerate() {
            let t = row[0].root_to_tip;
            if t <= 0.72 {
                continue;
            }
            let release = ease((t - 0.81) / 0.19);
            if release > 0. {
                first_row = first_row.min(j);
            }
            let spine = row[across / 2].p.lerp(row[across.div_ceil(2)].p, center);
            for v in row {
                let u = v.uv.x;
                let gather = if outer { 4. * u * (1. - u) } else { 1. };
                let lift = 0.037 * (phase + 2.1).sin() + 0.018 * (phase + 2.6 * u).cos();
                v.p = v.p.lerp(spine, release * gather * taper);
                v.p.y += release * gather * lift;
                // Shorten the transparent band in the existing lock material.
                // The tip still reaches V=1 and the motion weight stays fixed.
                let shift = 0.56 * (1. + 0.21 * (phase + 2.5 * u).sin());
                v.uv.y -= (1. - t) * shift * ease((t - 0.72) / 0.23);
            }
        }
        for j in first_row.saturating_sub(1)..=along {
            for col in 0..stride {
                let k = j * stride + col;
                let tangent = lock[(j + 1).min(along) * stride + col].p
                    - lock[j.saturating_sub(1) * stride + col].p;
                let lateral = lock[j * stride + (col + 1).min(across)].p
                    - lock[j * stride + col.saturating_sub(1)].p;
                let sample = &mut lock[k];
                sample.along = tangent.normalize_or(sample.along);
                sample.normal = sample.along.cross(lateral).normalize_or(sample.normal);
            }
        }
    }
}

// Finish only the full portrait. The reduced mesh takes the two outside
// columns of each side lock. Leave them, every root and the shared fringe
// in place. Reuse one of the two flyaways as a finer trailing section.
pub(super) fn finish(cut: &mut super::Cut, first: usize, side: bool) {
    for i in first..cut.sheets.len() {
        let (start, [across, along]) = cut.sheets[i];
        let start = start as usize;
        let end = cut
            .sheets
            .get(i + 1)
            .map_or(cut.vertices.len(), |s| s.0 as usize);
        let stride = across + 1;
        let count = (along + 1) * stride;
        let (lock, wisps) = cut.vertices[start..end].split_at_mut(count);
        let phase = f32::from(lock[0].seed) * (2. * PI / 255.);
        if side {
            for row in lock.chunks_exact_mut(stride) {
                let t = row[0].root_to_tip;
                let turn = (phase + 2.8 * PI * t).sin();
                let swell = ease(4.5 * t) * (1. - 0.42 * ease(3. * t - 2.));
                for (lane, sample) in row[1..across].iter_mut().enumerate() {
                    // Two small groups turn together and then roll past
                    // one another. Let their edges meet close to the cut.
                    let fold = if lane == 0 { turn } else { -turn };
                    sample.p += sample.normal * (swell * (0.002 + 0.008 * fold));
                }
            }
            // Resolve the bend from the actual adjacent edge samples.
            for j in 1..=along {
                for col in 1..across {
                    let k = j * stride + col;
                    let tangent = lock[(j + 1).min(along) * stride + col].p - lock[k - stride].p;
                    let lateral = lock[k + 1].p - lock[k - 1].p;
                    let sample = &mut lock[k];
                    sample.along = tangent.normalize_or(sample.along);
                    sample.normal = sample.along.cross(lateral).normalize_or(sample.normal);
                }
            }
        }
        let trailing = &mut wisps[2 * (along + 1)..];
        let seed = f32::from(trailing[0].seed) / 255.;
        let lane = if seed > 0.5 { 1 } else { 2 };
        let width = 0.005 + 0.002 * seed;
        let root_shift = 0.022 + 0.026 * seed;
        for (j, pair) in trailing.chunks_exact_mut(2).enumerate() {
            let t = pair[0].root_to_tip;
            let turn = (2.4 * PI * t + phase).sin();
            let separate = ease(1.82 * t - 0.82);
            let a = lock[j * stride + lane];
            let b = lock[j * stride + lane + 1];
            let drift = 0.37 + 0.24 * turn;
            let lateral = (b.p - a.p).normalize_or(Vec3::X);
            let fall = (seed - 0.53) * 0.10 * ease(2.5 * t - 1.5);
            let rise = root_shift * (0.75 + 0.25 * turn) * (PI * 0.75 * t).sin();
            let center = a.p.lerp(b.p, drift) + a.normal * rise - Vec3::Y * fall;
            for (col, v) in pair.iter_mut().enumerate() {
                let p = center + lateral * ((col as f32 - 0.5) * width * (1. - 0.36 * t));
                v.p = v.p.lerp(p, separate);
            }
        }
        for j in 1..=along {
            let k = j * 2;
            let tangent = trailing[(j + 1).min(along) * 2].p - trailing[k - 2].p;
            let lateral = trailing[k + 1].p - trailing[k].p;
            for v in &mut trailing[k..k + 2] {
                v.along = tangent.normalize_or(v.along);
                v.normal = v.along.cross(lateral).normalize_or(v.normal);
            }
        }
    }
}

// A few short, interlocking sections grow out of the hairline beneath the
// sweep. They and the finer hairs share the fitted six-step edge layout.
pub(super) fn root_rows(cut: &mut super::Cut, salt: u32, front: usize, part: usize) {
    use super::noise;
    const SPLIT: f32 = -0.265;
    let steps = 6;
    cut.edge = Some((cut.vertices.len(), steps));
    cut.fit_edge_rows = true;

    // One short section per eight edge strips. Keep the others as individual
    // hairs and stagger their departures along the same curved hairline.
    for i in 0..front + part {
        let key = salt + 5 * i as u32;
        let seed = noise(key + 4);
        let lock = i < front && i % 8 == 3;
        let (root, side, angle, length) = if i < front {
            let offset = noise(key) - 0.5;
            let x = -0.65 + 1.30 * (i as f32 + 0.5 + 2.4 * offset) / front as f32;
            let wedge = 1. - ease((x - SPLIT).abs() / 0.23);
            let drop = if lock {
                wedge * (0.006 + 0.013 * seed)
            } else {
                0.
            };
            let y = 0.448 - drop - 0.037 * x * x - 0.105 * x.max(0.)
                + 0.012 * (9.7 * x + 0.6).sin()
                + 0.005 * (21. * x + seed).cos()
                + 0.037 * (noise(key + 1) - 0.5);
            let root = vec3(x, y, (1. - x * x - y * y).sqrt());
            let side = if x < SPLIT { -1. } else { 1. };
            let loose = !lock && noise(key + 2) < 0.12;
            let angle = if loose {
                -0.19 - 0.41 * noise(key + 3)
            } else {
                0.35 + 0.11 * (4.3 * x).cos() + 0.22 * (noise(key + 2) - 0.5) + 0.115 * wedge
            };
            let length = if loose {
                0.05 + 0.056 * seed
            } else {
                0.14 + 0.15 * seed + 0.061 * wedge
            };
            (root, side, angle, length)
        } else {
            let h = ((i - front) as f32 + noise(key)) / part as f32;
            let z = 0.848 - 0.48 * h;
            let side = if i % 2 == 0 { -1. } else { 1. };
            let x = SPLIT
                + 0.089 * h
                + 0.016 * (9. * h).sin()
                + side * (0.004 + 0.018 * noise(key + 1));
            let root = vec3(x, (1. - x * x - z * z).sqrt(), z);
            (root, side, 0.10 + 0.17 * noise(key + 2), 0.19 + 0.17 * seed)
        };
        let across = if i < front {
            vec3(root.z, 0., -root.x).normalize()
        } else {
            vec3(0., root.z, -root.y).cross(root).normalize()
        };
        let up = root.cross(across);
        let forward = across * (side * angle.cos()) + up * angle.sin();
        let lateral = root.cross(forward);
        let width = if lock {
            0.060 + 0.024 * seed
        } else {
            0.005 + 0.003 * seed
        };
        let curl = 0.082 * (noise(key + 3) - 0.5);
        let lift = if angle < 0. {
            0.014
        } else {
            0.029 + 0.036 * noise(key + 1)
        };
        cut.emit_strip([1, steps], (seed * 255.) as u8, 0.04, !lock, |u, t| {
            // Keep the rooted bundle compact on the curved forehead. It
            // opens into the neighbouring locks, then tapers under them.
            let spread = if lock { 0.27 + 0.73 * ease(4. * t) } else { 1. };
            let drift = curl * t * t + (u - 0.5) * width * spread * (1. - 0.74 * t * t);
            let direction = (root + forward * (t * length) + lateral * drift).normalize();
            direction * (1.003 + lift * t * (2. - t) * (1. - 0.35 * t * t))
        });
    }
}
