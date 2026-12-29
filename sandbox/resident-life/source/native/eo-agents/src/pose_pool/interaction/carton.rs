//! The market pack has a square section and a folded top. The hand
//! spans its near edge, with the thumb and index opposing one another.
//! A carton top is the same point on the shelf, in transit and on the flap.
use super::{BipPose, Body, HandAction, HandTarget, J_R_FINGER0, J_R_HAND, carry, solve_two_bone_ik};
use glam::{Quat, Vec3};

const HALF: f32 = 0.05;
const HEIGHT: f32 = 0.28;

pub(super) fn applies(target: &HandTarget) -> bool {
    target.object_id >> 56 == 0x6b && !target.left
}

pub(super) fn orient(target: &HandTarget, body: Body) -> (Vec3, Vec3) {
    let forward = (-Vec3::from(target.normal))
        .with_y(0.)
        .normalize_or(body.rotation * Vec3::Z);
    (forward, forward.cross(Vec3::Y))
}

/// Keep the marked top in the hand frame. The wrist sits above and
/// behind the near wall, with the metacarpals across the upper edge.
pub(super) fn centre(pose: &BipPose, body: Body, right: bool, _target: &HandTarget) -> Vec3 {
    let socket = pose.hand_socket_world(body.origin, body.rotation, body.scale, right);
    socket.wrist
        + socket.fingers * (0.061 * body.scale)
        + socket.palm_normal * (HALF + 0.015 * body.scale)
        - socket.lateral * (0.032 * body.scale)
}

/// Place the distal pads outside the measured 10 cm faces. Solve each
/// digit from its own two joint lengths, then turn the last phalanx
/// toward its contact patch. Reserve the two side faces for the pinch.
pub(super) fn pinch(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    body: Body,
    right: bool,
    target: &HandTarget,
    closure: f32,
) {
    if !right || (closure <= 0.001 && target.action != HandAction::Release) {
        return;
    }
    let top = centre(pose, body, right, target);
    let (forward, fingers) = orient(target, body);
    let wide = -fingers;
    // The generic curl aims into the near wall. While the wrist is still
    // near the supported top, start opening from the actual pinch instead.
    // Let ordinary finger animation take over as the hand withdraws.
    let releasing = target.action == HandAction::Release;
    let near = if releasing {
        1. - super::super::smoothstep(0.015, 0.085, top.distance(Vec3::from(target.point)))
    } else {
        0.
    };
    let mix = closure.clamp(0., 1.).max(near);
    if mix <= 0.001 {
        return;
    }
    let mut closed = pose.clone();
    for digit in 0..5 {
        let first = J_R_FINGER0 + digit * 3;
        let pad = carry::digit_pad(digit) * body.scale;
        let point = match digit {
            0 => Vec3::new(HALF + pad, -0.006, -0.041),
            // The index starts above the far side of the hand. Its
            // shorter span reaches the rear corner before the lower
            // side wall. Keep the pad on the side, below the rim.
            1 => Vec3::new(-HALF - pad, -0.003, -0.047),
            2 => Vec3::new(-0.039, -0.012, -HALF - pad),
            // The wrist-to-middle-finger axis slopes across the palm.
            // The last two bases are already low on the near wall. Leave
            // room for the folded bones and the distal extension there.
            3 => Vec3::new(-0.021, -0.030, -HALF - pad),
            _ => Vec3::new(-0.004, -0.040, -HALF - pad),
        };
        let world = |p: Vec3| wide * p.x + Vec3::Y * p.y + forward * p.z;
        let tip = body.local(top + world(point));
        let distal = first + 2;
        let extension = carry::digit_tip(&closed, bind, digit, distal) - closed.pos[distal];
        let last = match digit {
            0 => Vec3::new(0., -0.82, 0.57),
            1 => Vec3::new(0., -0.93, 0.36),
            _ => Vec3::new(0.24, -0.96, 0.),
        };
        let direction = body.rotation.inverse() * world(last.normalize());
        let target = tip - direction * extension.length();
        let pole = if digit == 0 {
            Vec3::new(0.84, 0.18, -0.58)
        } else if digit == 1 {
            Vec3::new(-0.95, 0.05, -0.38)
        } else {
            Vec3::new(-0.2, 0.05, -1.)
        };
        solve_two_bone_ik(
            &mut closed,
            first,
            first + 1,
            distal,
            target,
            body.rotation.inverse() * world(pole),
        );
        let end = carry::digit_tip(&closed, bind, digit, distal) - closed.pos[distal];
        if let Some(end) = end.try_normalize() {
            closed.rotate_subtree(distal, Quat::from_rotation_arc(end, direction));
        }
        if near > 0. {
            // Spread the side pair apart. Open the other three away from
            // the near wall instead of curling through the carton.
            let away = match digit {
                0 => wide,
                1 => -wide,
                _ => -forward,
            };
            let ray = carry::digit_tip(&closed, bind, digit, distal) - closed.pos[first];
            if let Some(ray) = ray.try_normalize() {
                let turn = Quat::from_rotation_arc(ray, body.rotation.inverse() * away);
                let openness = 1. - closure.clamp(0., 1.);
                closed.rotate_subtree(first, Quat::IDENTITY.slerp(turn, 0.24 * openness));
            }
        }
        // Relative joint blending preserves the hinge lengths and allows
        // the pinch to open before the hand retreats from a supported box.
        for j in first..=distal {
            let parent = if j == first { super::J_R_HAND } else { j - 1 };
            let start = pose.dq[parent].inverse() * pose.dq[j];
            let end = closed.dq[parent].inverse() * closed.dq[j];
            let q = pose.dq[parent] * start.slerp(end, mix);
            pose.rotate_subtree(j, q * pose.dq[j].inverse());
        }
    }
}

/// Conservative capsule clearance. Clip each entire link against the
/// top, bottom and side slabs expanded by the pad radius. Only the clipped
/// interval can approach the near wall, including between sample points.
fn withdrawal(a: Vec3, b: Vec3, radius: f32) -> f32 {
    let d = b - a;
    let mut start = 0_f32;
    let mut end = 1_f32;
    for (origin, delta, lo, hi) in [
        (a.x, d.x, -HALF - radius, HALF + radius),
        (a.y, d.y, -HEIGHT - radius, radius),
    ] {
        if delta.abs() < 1e-8 {
            if origin < lo || origin > hi {
                return 0.;
            }
            continue;
        }
        let u = (lo - origin) / delta;
        let v = (hi - origin) / delta;
        start = start.max(u.min(v));
        end = end.min(u.max(v));
        if start > end {
            return 0.;
        }
    }
    let z0 = a.z + start * d.z;
    let z1 = a.z + end * d.z;
    if z0.min(z1) > HALF + radius {
        return 0.;
    }
    (z0.max(z1) + HALF + radius).max(0.)
}

/// Check the published hand, after the arm blend and angular limits.
/// The box is already supported. Correct only the arm, keeping its frame,
/// the opening finger rotations and the simulation's top point intact.
pub(super) fn clear_release(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    body: Body,
    target: &HandTarget,
    closure: f32,
) {
    if target.action != HandAction::Release || !applies(target) {
        return;
    }
    let top = Vec3::from(target.point);
    let (forward, fingers) = orient(target, body);
    let outward = body.rotation.inverse() * -forward / body.scale;
    for _ in 0..2 {
        let mut back = 0_f32;
        for digit in 0..5 {
            let points = pad_points(pose, bind, body, top, forward, fingers, digit);
            let radius = carry::digit_pad(digit) * body.scale + 0.0005;
            for link in points.windows(2) {
                back = back.max(withdrawal(link[0], link[1], radius));
            }
        }
        if back <= 1e-6 {
            break;
        }
        // Avoid a snap when a newly visible hand starts inside the box.
        // A normal release opens the fingers before this bound is reached.
        let step = (back + 0.0001).min(0.008 + 0.004 * (1. - closure.clamp(0., 1.)));
        let wrist = pose.pos[J_R_HAND] + outward * step;
        super::move_wrist(pose, true, wrist);
        if step < back {
            break;
        }
    }
}

/// Pad depth against the actual box, rather than the cylinder used
/// for a cup. The midpoint also catches a segment crossing a corner.
pub(super) fn penetration(
    pose: &BipPose,
    bind: &[[f32; 3]],
    body: Body,
    right: bool,
    centre: Vec3,
    target: &HandTarget,
) -> f32 {
    if !right {
        return 0.;
    }
    let (forward, fingers) = orient(target, body);
    let mut depth = 0_f32;
    for digit in 0..5 {
        let points = pad_points(pose, bind, body, centre, forward, fingers, digit);
        let radius = carry::digit_pad(digit) * body.scale;
        depth = depth.max(pad_depth(points, radius));
    }
    depth
}

fn pad_points(
    pose: &BipPose,
    bind: &[[f32; 3]],
    body: Body,
    centre: Vec3,
    forward: Vec3,
    fingers: Vec3,
    digit: usize,
) -> [Vec3; 4] {
    let j = J_R_FINGER0 + digit * 3;
    [
        pose.pos[j],
        pose.pos[j + 1],
        pose.pos[j + 2],
        carry::digit_tip(pose, bind, digit, j + 2),
    ]
    .map(|p| {
        let p = body.world(p) - centre;
        Vec3::new(p.dot(-fingers), p.y, p.dot(forward))
    })
}

fn pad_depth(points: [Vec3; 4], radius: f32) -> f32 {
    let lo = Vec3::new(-HALF, -HEIGHT, -HALF);
    let hi = Vec3::new(HALF, 0., HALF);
    let mut depth = 0_f32;
    for link in points.windows(2) {
        for p in [link[0], link[0].lerp(link[1], 0.5), link[1]] {
            let nearest = p.clamp(lo, hi);
            let signed = if p == nearest {
                -(p - lo).min(hi - p).min_element()
            } else {
                p.distance(nearest)
            };
            depth = depth.max(radius - signed);
        }
    }
    depth
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        humans::{BodyStyle, refit::generated_bind},
        pose_pool::{apply_grip_fingers, orient_hand_frame},
    };

    fn pads(
        pose: &BipPose,
        bind: &[[f32; 3]],
        body: Body,
        top: Vec3,
        target: &HandTarget,
    ) -> [(f32, f32, [Vec3; 4]); 5] {
        let (forward, fingers) = orient(target, body);
        std::array::from_fn(|digit| {
            let radius = carry::digit_pad(digit) * body.scale;
            let points = pad_points(pose, bind, body, top, forward, fingers, digit);
            (radius, pad_depth(points, radius), points)
        })
    }

    #[test]
    fn carton_release_clears_the_whole_link_even_between_probe_points() {
        let radius = 0.009;
        let a = Vec3::new(0.049, 0.016, -0.060);
        let b = Vec3::new(0.078, -0.019, -0.047);
        // The endpoints and midpoint all miss the expanded box. The
        // link still crosses the corner between the first two probes.
        let back = withdrawal(a, b, radius);
        assert!(back > 0.003 && back < 0.004);
        let shift = Vec3::Z * (back + 0.0001);
        assert_eq!(withdrawal(a - shift, b - shift, radius), 0.);
        assert!((withdrawal(b, a, radius) - back).abs() < 1e-6);
        assert_eq!(withdrawal(a + Vec3::Y, b + Vec3::Y, radius), 0.);
        assert_eq!(withdrawal(a + Vec3::X, b + Vec3::X, radius), 0.);
        let inside = Vec3::new(0., -0.020, -0.045);
        assert!((withdrawal(inside, inside, radius) - 0.014).abs() < 1e-6);
    }

    #[test]
    fn carton_release_repairs_displaced_pads_without_reclosing_the_fingers() {
        let bind = generated_bind(BodyStyle::Fitted)
            .pos
            .into_iter()
            .map(|v| v.to_array())
            .collect::<Vec<_>>();
        let body = Body { origin: Vec3::ZERO, rotation: Quat::IDENTITY, scale: 0.94626194 };
        let mut pose = BipPose::bind(&bind);
        let mut target = HandTarget {
            object_id: 0x6b00_0000_0000_0000,
            normal: Vec3::NEG_Z.to_array(),
            action: HandAction::Release,
            weight: 1.,
            radius_m: HALF,
            ..Default::default()
        };
        let (forward, fingers) = orient(&target, body);
        orient_hand_frame(&mut pose, true, fingers, forward);
        let top = centre(&pose, body, true, &target);
        target.point = top.to_array();
        pinch(&mut pose, &bind, body, true, &target, 0.65);
        let probe = top - forward * 0.05;
        let mut depth = 0_f32;
        for digit in 0..5 {
            let points = pad_points(&pose, &bind, body, probe, forward, fingers, digit);
            let radius = carry::digit_pad(digit) * body.scale + 0.0005;
            for link in points.windows(2) {
                depth = depth.max(withdrawal(link[0], link[1], radius));
            }
        }
        // Simulate a 4 mm overlap introduced by the final arm blend.
        assert!(depth > 0.);
        let top = probe + forward * (depth - 0.004);
        target.point = top.to_array();
        let before = pose.clone();
        clear_release(&mut pose, &bind, body, &target, 0.65);
        for j in J_R_HAND..J_R_FINGER0 + 15 {
            assert!(pose.dq[j].dot(before.dq[j]).abs() > 0.99999);
        }
        assert!(pose.pos[J_R_HAND].distance(before.pos[J_R_HAND]) > 0.003);
        assert!(penetration(&pose, &bind, body, true, top, &target) < 0.0005);
        assert_eq!(target.point, top.to_array());
    }

    #[test]
    fn carton_release_opens_outward_before_withdrawal_and_frees_the_hand() {
        let bind = generated_bind(BodyStyle::Fitted)
            .pos
            .into_iter()
            .map(|v| v.to_array())
            .collect::<Vec<_>>();
        for yaw in [0., 1.57, -1.57] {
            let rotation = Quat::from_rotation_y(yaw);
            let body = Body { origin: Vec3::new(1., 0., -1.), rotation, scale: 0.94626194 };
            let mut target = HandTarget {
                object_id: 0x6b00_0000_0000_0000,
                normal: (rotation * Vec3::NEG_Z).to_array(),
                action: HandAction::Carry,
                weight: 1.,
                radius_m: HALF,
                ..Default::default()
            };
            let (forward, fingers) = orient(&target, body);
            let mut base = BipPose::bind(&bind);
            orient_hand_frame(&mut base, true, rotation.inverse() * fingers, rotation.inverse() * forward);
            let top = centre(&base, body, true, &target);
            target.point = top.to_array();
            let mut held = base.clone();
            apply_grip_fingers(&mut held, Some(&bind), true, 1., true);
            pinch(&mut held, &bind, body, true, &target, 1.);
            let held_tip = pad_points(&held, &bind, body, top, forward, fingers, 4)[3];
            clear_release(&mut held, &bind, body, &target, 1.);
            assert_eq!(held.pos[J_R_HAND], base.pos[J_R_HAND]);
            target.action = HandAction::Release;
            let mut previous = held_tip;
            for tick in 1..=12 {
                let closure = 1. - tick as f32 / 12.;
                let mut opening = base.clone();
                apply_grip_fingers(&mut opening, Some(&bind), true, closure, true);
                pinch(&mut opening, &bind, body, true, &target, closure);
                let tip = pad_points(&opening, &bind, body, top, forward, fingers, 4)[3];
                assert!(tip.z < previous.z && tip.distance(previous) < 0.006);
                previous = tip;
                assert_eq!(opening.pos[J_R_HAND], base.pos[J_R_HAND]);
                for digit in 0..5 {
                    let first = J_R_FINGER0 + digit * 3;
                    for j in first..first + 2 {
                        let length = Vec3::from(bind[j]).distance(Vec3::from(bind[j + 1]));
                        assert!((opening.pos[j].distance(opening.pos[j + 1]) - length).abs() < 1e-6);
                    }
                }
            }
            // A separated hand retains its natural curl and is never
            // pulled back to the static support by a fading target.
            let away = Body { origin: body.origin - forward * 0.25, ..body };
            let mut free = base.clone();
            apply_grip_fingers(&mut free, Some(&bind), true, 0.2, true);
            let unmodified = free.clone();
            pinch(&mut free, &bind, away, true, &target, 0.);
            clear_release(&mut free, &bind, away, &target, 0.);
            assert_eq!(free.pos, unmodified.pos);
            assert_eq!(free.dq, unmodified.dq);
            assert_eq!(target.point, top.to_array());
        }
    }

    #[test]
    fn carton_opposing_pads_reach_the_side_faces_without_moving_the_socket() {
        let bind = generated_bind(BodyStyle::Fitted)
            .pos
            .into_iter()
            .map(|v| v.to_array())
            .collect::<Vec<_>>();
        for scale in [0.90, 0.94626194, 1.05] {
            let yaw = 0.63;
            let rotation = Quat::from_rotation_y(yaw);
            let body = Body {
                origin: Vec3::ZERO,
                rotation,
                scale,
            };
            let target = HandTarget {
                object_id: 0x6b00_0000_0000_0000,
                normal: (rotation * Vec3::NEG_Z).to_array(),
                radius_m: HALF,
                ..Default::default()
            };
            let mut pose = BipPose::bind(&bind);
            let (forward, fingers) = orient(&target, body);
            orient_hand_frame(
                &mut pose,
                true,
                rotation.inverse() * fingers,
                rotation.inverse() * forward,
            );
            let top = centre(&pose, body, true, &target);
            let wrist = pose.pos[J_R_HAND];
            pinch(&mut pose, &bind, body, true, &target, 1.);
            assert_eq!(pose.pos[J_R_HAND], wrist);
            assert!(centre(&pose, body, true, &target).distance(top) < 1e-6);
            for digit in 0..2 {
                let tip = body.world(carry::digit_tip(
                    &pose,
                    &bind,
                    digit,
                    J_R_FINGER0 + digit * 3 + 2,
                )) - top;
                let sign = if digit == 0 { 1. } else { -1. };
                let gap = sign * tip.dot(-fingers) - HALF - carry::digit_pad(digit) * scale;
                assert!(
                    gap.abs() < 0.0005,
                    "scale {scale:?} yaw {yaw:?} digit {digit} gap {gap:?} tip {tip:?}"
                );
                assert!(
                    tip.y < 0. && tip.dot(forward).abs() < HALF,
                    "scale {scale:?} yaw {yaw:?} digit {digit} tip {tip:?}"
                );
            }
            let depth = penetration(&pose, &bind, body, true, top, &target);
            assert!(
                depth < 0.0005,
                "scale {scale:?} yaw {yaw:?} depth_m {depth:?} pads (radius_m, depth_m, local joints and tip) {:?}",
                pads(&pose, &bind, body, top, &target)
            );
        }
    }

    #[test]
    fn carton_grip_tracks_the_same_top_through_a_turn() {
        let bind = generated_bind(BodyStyle::Fitted)
            .pos
            .into_iter()
            .map(|v| v.to_array())
            .collect::<Vec<_>>();
        for yaw in [0., 0.6, 1.57] {
            let rotation = Quat::from_rotation_y(yaw);
            let body = Body {
                origin: Vec3::new(1., 0., -1.),
                rotation,
                scale: 0.946,
            };
            let target = HandTarget {
                object_id: 0x6b00_0000_0000_0000,
                normal: (rotation * Vec3::NEG_Z).to_array(),
                radius_m: HALF,
                ..Default::default()
            };
            assert!(applies(&target));
            let mut pose = BipPose::bind(&bind);
            let (palm, fingers) = orient(&target, body);
            orient_hand_frame(
                &mut pose,
                true,
                rotation.inverse() * fingers,
                rotation.inverse() * palm,
            );
            let top = centre(&pose, body, true, &target);
            let wrist = pose.pos[J_R_HAND];
            pinch(&mut pose, &bind, body, true, &target, 1.);
            assert!(pose.pos[J_R_HAND].distance(wrist) < 1e-6);
            assert!(centre(&pose, body, true, &target).distance(top) < 1e-6);
            for digit in 0..5 {
                let first = J_R_FINGER0 + 3 * digit;
                for j in first..first + 2 {
                    let length = Vec3::from(bind[j]).distance(Vec3::from(bind[j + 1]));
                    assert!((pose.pos[j].distance(pose.pos[j + 1]) - length).abs() < 1e-6);
                }
            }
            let depth = penetration(&pose, &bind, body, true, top, &target);
            assert!(
                depth.is_finite() && depth < 0.025,
                "scale {:?} yaw {yaw:?} depth_m {depth:?} pads (radius_m, depth_m, local joints and tip) {:?}",
                body.scale,
                pads(&pose, &bind, body, top, &target)
            );
        }
    }
}
