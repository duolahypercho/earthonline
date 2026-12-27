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
    let u = u - 0.80 * ((u - 1.).max(0.) + u.min(0.));
    let body = seed - 0.5;
    let heavy = (side + 1.) * 0.5;
    let front = 1. - ease(3.1 * u);
    let angle = 1.038 - 0.161 * heavy + (2.136 + 0.161 * heavy) * u;
    let radial = vec3(side * angle.sin(), 0., angle.cos());
    let along = vec3(side * angle.cos(), 0., -angle.sin());
    let part = -0.284 + 0.243 * u - side * 0.014 + 0.014 * (4.2 * u).sin();
    let depth = 0.815 - 1.457 * u;
    let root = vec3(part, (1. - part * part - depth * depth).max(0.15).sqrt(), depth);
    let drift = (7.1 * u - 0.54 * side).sin();
    let turn = (11.4 * u + 0.7 * side).cos();
    let arch = |h: f32| {
        let lift = (PI * h).sin();
        let dir = root.lerp(radial, h) + vec3(0.074 * side, 0.185 + 0.08 * heavy * front, 0.024) * lift;
        let radius = 1.003 + 0.166 * ease(1.82 * h) + (0.029 * body + 0.018 * drift) * lift;
        let mut p = dir.normalize() * radius;
        p.y *= 0.968;
        p.z += (0.099 + 0.011 * front) * (1. - h);
        p += radial * (0.085 * angle.sin().powi(4) * ease(1.25 * h));
        p += vec3(-0.075 * side, 0.016, 0.012) * (1. - h) * if inner { 1. } else { 0. };
        p + Vec3::Z * (0.021 * front * lift * lift + 0.056 * front * h * h)
    };
    let tuck = (1. - heavy) * front;
    // Keep the cut line continuous behind the ear. The shorter inner
    // layer is sampled further up the same guide, under the outer ends.
    let length = 1.218 + 0.23 * front * heavy + 0.083 * tuck
        + 0.031 * drift + 0.022 * turn + 0.067 * body
        - 0.165 * ease(2.1 * u - 1.1);
    let end = |s: f32| {
        let bend = s * s;
        let reach = 1.184 + 0.079 * angle.sin().powi(4) + 0.044 * front * heavy * s
            + 0.043 * (PI * s).sin() - 0.216 * bend + 0.027 * drift * s;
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
    let p = spline(&knots, t)
        + (radial * (0.043 * breeze + 0.024 * body) + along * (0.029 * drift)) * (t * t);
    if inner {
        p - radial * (0.043 * (PI * t).sin())
    } else {
        p
    }
}

// The leading edge crosses the forehead before it falls in front of the
// cheek. The layers behind it break earlier, and curve back over the ear.
pub(super) fn sweep(u: f32, t: f32, seed: f32) -> Vec3 {
    // A loose fibre may wander beyond the inner edge. Keep that
    // continuation outside the temple without pinching its chart.
    let u = u.max(0.) + 0.16 * u.min(0.);
    let body = seed - 0.5;
    let root = hairline(-0.289 + 0.245 * u, 0.5 + 0.18 * body) + vec3(-0.015, 0.172, -0.116) * u;
    let path = [
        root,
        vec3(0.018, 0.54, 1.023) + vec3(0.125, 0.205, -0.091) * u,
        vec3(0.304, 0.46, 1.058) + vec3(0.175, 0.24, -0.135) * u,
        vec3(0.575, 0.311, 1.015) + vec3(0.25, 0.29, -0.205) * u,
        vec3(0.791, 0.14, 0.986) + vec3(0.28, 0.27, -0.22) * u,
        vec3(0.96, -0.069, 0.943) + vec3(0.25, 0.246, -0.24) * u,
        vec3(1.082, -0.298, 0.886) + vec3(0.221, 0.194, -0.26) * u,
        vec3(1.142, -0.531, 0.811) + vec3(0.19, 0.148, -0.271) * u,
        vec3(1.151, -0.763, 0.764) + vec3(0.171, 0.12, -0.27) * u,
        vec3(1.112, -0.976, 0.748) + vec3(0.16, 0.102, -0.275) * u,
        vec3(1.039, -1.174, 0.753) + vec3(0.17, 0.109, -0.29) * u,
        vec3(0.965, -1.343, 0.775) + vec3(0.18, 0.115, -0.29) * u,
        vec3(0.901, -1.478, 0.794) + vec3(0.194, 0.12, -0.289) * u,
    ];
    let turn = (t * 2.12 * PI + 2.65 * u + 0.4 * body).sin();
    let group = (7.3 * u + 0.65 + 0.2 * body).sin();
    let drift = vec3(
        0.034 * turn + 0.021 * body + 0.009 * group,
        0.054 * body + 0.014 * group,
        0.039 * body - 0.028 * turn + 0.01 * group,
    );
    spline(&path, t) + drift * (t * t) + Vec3::Z * (0.019 * ease(5. * t - 0.5) * (1. - ease(3. * t - 1.5)))
}

#[cfg(test)]
mod tests {
    use super::super::{PortraitHair, build};
    use glam::{Vec3, Vec3Swizzles};

    #[test]
    fn lob_ends_overlap_below_the_ear_and_curve_in_at_the_jaw() {
        for index in [0, 4, 13] {
            let cut = build(PortraitHair::Lob, index, 0, true);
            let mut previous: Option<(Vec3, f32)> = None;
            let mut checked = 0;
            for &(start, [width, length]) in &cut.sheets {
                let end = start as usize + length * (width + 1);
                let tip = &cut.vertices[end..=end + width];
                // Only the long outer locks reach the cut line. The
                // underside and the swept fringe have their own lengths.
                if tip[0].free < 0.54 {
                    continue;
                }
                let center = (tip[0].p + tip[width].p) * 0.5;
                let span = tip[0].p.distance(tip[width].p);
                if let Some((last, last_span)) = previous {
                    if center.x * last.x > 0. && center.z.abs() < 0.58 {
                        assert!((center.y - last.y).abs() < 0.12);
                        assert!(center.xz().distance(last.xz()) <= (span + last_span) * 0.5);
                        checked += 1;
                    }
                }
                previous = Some((center, span));
                if center.z.abs() < 0.38 {
                    let cheek = cut.vertices[end - 4 * (width + 1) + width / 2].p;
                    assert!(center.x.abs() < cheek.x.abs());
                    assert!(center.x.abs() > 0.88);
                }
            }
            assert!(checked >= 20);
        }
    }
}
