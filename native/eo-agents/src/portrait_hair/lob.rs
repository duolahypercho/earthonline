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
    let part = -0.284 + 0.243 * u + 0.042 * front - side * 0.014 + 0.014 * (4.2 * u).sin();
    let depth = 0.815 - 1.457 * u + (0.028 - 0.015 * body) * front;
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
    let length = 1.247 + 0.186 * front * heavy + 0.081 * tuck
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
    let p = spline(&knots, settle(t))
        + (radial * (0.043 * breeze + 0.024 * body) + along * (0.029 * drift)) * (t * t);
    if inner {
        p - radial * (0.043 * (PI * t).sin())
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

    #[test]
    fn the_part_opens_into_a_continuous_fringe() {
        for index in [0, 1, 4, 7, 13] {
            let cut = build(PortraitHair::Lob, index, 0, true);
            // The part can show skin at its lower edge. Above it a
            // frontal ray should hit a lock away from either feather.
            for x in [-0.32, -0.26, -0.20, -0.14, -0.08] {
                for y in [0.55, 0.58, 0.61] {
                    let point = glam::Vec2::new(x, y);
                    let hit = cut.triangles.iter().any(|tri| {
                        let [a, b, c] = tri.map(|i| cut.vertices[i as usize]);
                        if a.wisp || a.p.z < 0.76 {
                            return false;
                        }
                        let ab = (b.p - a.p).truncate();
                        let ac = (c.p - a.p).truncate();
                        let d = ab.perp_dot(ac);
                        if d.abs() < 1e-8 {
                            return false;
                        }
                        let p = point - a.p.truncate();
                        let u = p.perp_dot(ac) / d;
                        let v = ab.perp_dot(p) / d;
                        if u < 0. || v < 0. || u + v > 1. {
                            return false;
                        }
                        let uv = a.uv + (b.uv - a.uv) * u + (c.uv - a.uv) * v;
                        (0.115..=0.885).contains(&uv.x) && (0.084..=0.93).contains(&uv.y)
                    });
                    assert!(hit, "index={index} point={point}");
                }
            }
        }
    }

    #[test]
    fn swept_fringe_rejoins_the_side_at_the_cheek_and_jaw() {
        for index in [0, 4, 13] {
            let cut = build(PortraitHair::Lob, index, 0, true);
            // An oblique view separates locks that only overlap head-on.
            // Match the front sweep to the side locks at the same height.
            for y in [-0.50, -0.80, -1.00, -1.18] {
                let mut side = f32::NEG_INFINITY;
                let mut fringe = f32::INFINITY;
                for &(start, [width, length]) in &cut.sheets {
                    let stride = width + 1;
                    let rows = &cut.vertices[start as usize..][..stride * (length + 1)];
                    let tip = rows.last().unwrap();
                    if tip.root_to_tip != 1. || tip.free < 0.51 || tip.p.x <= 0. {
                        continue;
                    }
                    for j in 1..=length {
                        for col in 1..width {
                            let a = rows[(j - 1) * stride + col].p;
                            let b = rows[j * stride + col].p;
                            if a.y < y || b.y > y {
                                continue;
                            }
                            let p = a.lerp(b, (a.y - y) / (a.y - b.y));
                            let x = p.x + 0.27 * p.z;
                            if tip.free > 0.54 {
                                side = side.max(x);
                            } else {
                                fringe = fringe.min(x);
                            }
                        }
                    }
                }
                assert!(fringe < side, "index={index} y={y} fringe={fringe} side={side}");
            }
        }
    }
}
