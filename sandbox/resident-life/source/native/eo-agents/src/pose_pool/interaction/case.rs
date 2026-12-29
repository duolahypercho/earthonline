//! A registered work case has a rigid, longitudinal handle. The simulation
//! supplies a continuous trajectory including the pickup and release easing.
//! Resolve the arm against that handle, without another target spring.
use super::{
    BipPose, Blend, Body, HandAction, HandState, HandTarget, HeldPropKind,
    J_L_FARM, J_L_FINGER0, J_L_HAND, J_L_UARM, J_SPINE, J_SPINE1, J_SPINE2,
    LIVE_POSE_JOINTS, LiveHeroRequest, apply_grip_fingers, carry, grip_centre,
    limit_arm_sweep, limit_contact_rotation, mask_left_arm, orient_hand_frame, reach_from_waist,
    solve_two_bone_ik,
};
use eo_sim::interaction::BagTarget;
use eo_sim::life::work_case::is_registered_work_case;
use glam::{Quat, Vec3};

pub(super) fn belongs(req: &LiveHeroRequest<'_>, hand: HandTarget) -> bool {
    hand.left && req.rich.is_some_and(|r| is_registered_work_case(r.citizen_id, hand.object_id))
}

pub(super) fn active(req: &LiveHeroRequest<'_>) -> Option<BagTarget> {
    let rich = req.rich?;
    let cue = rich.interaction?;
    let bag = cue.bag?;
    let hand = bag.hand;
    if bag.kind != HeldPropKind::Briefcase || !belongs(req, hand)
        || !Vec3::from(hand.point).is_finite() || !(0. ..=1.).contains(&hand.weight)
        || hand.radius_m != 0.015 || cue.hand.is_some_and(|h| h.left)
        || cue.carry.is_some() || cue.bed.is_some() || cue.cart.is_some() || cue.seat.is_some()
    {
        return None;
    }
    let valid = match hand.action {
        HandAction::Carry => rich.held_prop == HeldPropKind::Briefcase
            && bag.support.is_none() && bag.measured_rest_yaw.is_none(),
        HandAction::Reach | HandAction::Grip | HandAction::Release => {
            rich.held_prop == HeldPropKind::None
                && bag.support == Some((hand.point, 1.))
                && bag.measured_rest_yaw.is_some_and(f32::is_finite)
        }
        _ => false,
    };
    valid.then_some(bag)
}

pub(super) fn drive(hand: &mut HandState, dt: f32) {
    hand.blend = Blend { value: hand.target.weight, velocity: 0. };
    hand.point = hand.desired_world;
    hand.velocity = Vec3::ZERO;
    hand.closure = Blend {
        value: match hand.target.action {
            HandAction::Grip => (hand.closure.value + dt / 0.22).min(1.),
            HandAction::Carry => 1.,
            HandAction::Release => (hand.closure.value - dt / 0.22).max(0.),
            _ => 0.,
        },
        velocity: 0.,
    };
    hand.bag_hook = Blend::default();
    hand.press = Blend::default();
    hand.sip = Blend::default();
    hand.meal = None;
}

pub(super) fn axis(body: Body, bag: BagTarget) -> Vec3 {
    let forward = body.rotation * Vec3::Z;
    let yaw = bag.measured_rest_yaw.unwrap_or_else(|| forward.x.atan2(forward.z));
    Quat::from_rotation_y(yaw) * Vec3::Z
}

/// The last two Reach samples can already exceed 99% blend. They are
/// still an approach to a fixed handle, so the arm must finish the arc
/// before Grip takes ownership. A slightly faster reach than the free
/// swing leaves enough travel for a late catch-up without moving the case.
pub(super) fn ease_transfer(pose: &mut BipPose, target: HandTarget, previous: Vec3, dt: f32) {
    let step = match target.action {
        HandAction::Reach => 1.15 * dt,
        HandAction::Release if target.weight < 0.99 => dt,
        _ => return,
    };
    limit_arm_sweep(pose, false, previous, step, None);
}

// A joint inside a cylindrical grip cannot be moved by rotating its own
// segment. Correct the incoming link first, then the middle and distal
// segments. Keep their axial coordinates and length so adjacent digits
// remain in their own lanes along the handle.
fn wrap(
    pose: &mut BipPose, bind: &[[f32; 3]], centre: Vec3, axis: Vec3, scale: f32, radius: f32,
) {
    for digit in 0..5 {
        let base = J_L_FINGER0 + 3 * digit;
        let pad = radius / scale + carry::digit_pad(digit);
        for j in base..=base + 2 {
            let tip = if j == base + 2 {
                carry::digit_tip(pose, bind, digit, j)
            } else {
                pose.pos[j + 1]
            };
            let offset = pose.pos[j] - centre;
            let radial = offset - axis * offset.dot(axis);
            let bone = tip - pose.pos[j];
            let planar = bone - axis * bone.dot(axis);
            let distance = radial.length();
            let length = planar.length();
            if distance < 1e-6 || length < 1e-6 || radial.dot(planar) >= 0. {
                continue;
            }
            let t = (-radial.dot(planar) / (length * length)).clamp(0., 1.);
            if (radial + planar * t).length() >= pad {
                continue;
            }
            let normal = radial / distance;
            let tangent = axis.cross(normal);
            let side = if planar.dot(tangent) < 0. { -1. } else { 1. };
            let tangent_length = (distance * distance - pad * pad).max(0.).sqrt();
            let inward = if length < tangent_length {
                (distance * distance + length * length - pad * pad) / (2. * distance * length)
            } else {
                tangent_length / distance
            }.clamp(0., 1.);
            let aim = (-normal * inward + tangent * (side * (1. - inward * inward).sqrt()))
                * length + axis * bone.dot(axis);
            pose.rotate_subtree(j, Quat::from_rotation_arc(bone.normalize(), aim.normalize()));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
    pose: &mut BipPose, bind: &[[f32; 3]], body: Body, hand: &HandState, bag: BagTarget,
    previous: Option<&[Quat; LIVE_POSE_JOINTS]>, dt: f32, torso_free: bool,
) {
    let mut mask = mask_left_arm();
    mask[J_SPINE2] = 0.;
    let mut solved = pose.clone();
    if let Some(previous) = previous {
        // Start from the published arm rather than the current idle clip.
        // The latter can replace the entire elbow plane at a door threshold.
        let old = BipPose { pos: pose.pos, dq: *previous };
        solved.blend_masked(&old, bind, &mask, 0.);
    }
    let handle_axis = body.rotation.inverse() * axis(body, bag);
    let down = body.rotation.inverse() * Vec3::NEG_Y;
    let inward = handle_axis.cross(down).normalize_or(Vec3::X);
    orient_hand_frame(&mut solved, false, down, -inward);
    apply_grip_fingers(&mut solved, Some(bind), false, 0.82 * hand.closure.value, false);

    let socket = solved.hand_socket_world(body.origin, body.rotation, body.scale, false);
    let centre = body.local(grip_centre(socket, body.scale, bag.hand.radius_m));
    let offset = centre - solved.pos[J_L_HAND];
    let wrist = body.local(hand.desired_world) - offset;
    let rotation = solved.dq[J_L_HAND];
    let length = solved.pos[J_L_UARM].distance(solved.pos[J_L_FARM])
        + solved.pos[J_L_FARM].distance(solved.pos[J_L_HAND]);
    if torso_free && solved.pos[J_L_UARM].distance(wrist) > length * 0.97 {
        // A long supported reach borrows from the waist without moving
        // the feet. A simultaneous latch still owns the other arm.
        reach_from_waist(&mut solved, J_L_UARM, wrist, length * 0.97);
        mask[J_SPINE] = 1.;
        mask[J_SPINE1] = 1.;
        mask[J_SPINE2] = 1.;
    }
    let pole = Vec3::new(0.52, -0.65, -0.80);
    solve_two_bone_ik(&mut solved, J_L_UARM, J_L_FARM, J_L_HAND, wrist, pole);
    solved.rotate_subtree(J_L_HAND, rotation * solved.dq[J_L_HAND].inverse());
    if hand.closure.value > 0. {
        let centre = solved.pos[J_L_HAND] + offset;
        wrap(&mut solved, bind, centre, handle_axis, body.scale, bag.hand.radius_m);
    }
    let weight = hand.blend.value;
    pose.blend_masked(&solved, bind, &mask.map(|w| w * weight), 0.);
    if let Some(previous) = previous {
        limit_contact_rotation(pose, bind, previous, &mask, dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{InteractionState, WristHistory, J_R_HAND, J_R_UARM};
    use crate::GpuAgent;
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
    use eo_sim::interaction::InteractionPose;
    use eo_sim::output::NpcRichState;

    fn request<'a>(agent: &'a GpuAgent, rich: &'a NpcRichState) -> LiveHeroRequest<'a> {
        LiveHeroRequest {
            citizen_key: 8, agent_index: 0, agent, rich: Some(rich), region_origin: [0.; 2],
            dist_to_cam: 2., seated_wheel_local: None, seated_steer_rad: 0., ev100: 12.,
            cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO, dna: None,
            emit_strands: false, pose_override: None,
        }
    }

    fn fixture(action: HandAction, weight: f32, x: f32) -> NpcRichState {
        let held = action == HandAction::Carry;
        let point = [x + 0.33, 0.87, 0.02];
        let bag = BagTarget {
            kind: HeldPropKind::Briefcase,
            hand: HandTarget {
                // The registered case observed in the replay for resident 8.
                object_id: 0x6c00_0000_0000_0008, left: true, action, weight, point,
                normal: [0., 1., 0.], up: [0., 1., 0.], radius_m: 0.015,
            },
            support: (!held).then_some((point, 1.)),
            measured_rest_yaw: (!held).then_some(0.),
        };
        NpcRichState {
            citizen_id: 8, interior_y: 0.,
            held_prop: if held { HeldPropKind::Briefcase } else { HeldPropKind::None },
            interaction: Some(InteractionPose { bag: Some(bag), ..Default::default() }),
            ..Default::default()
        }
    }

    #[test]
    fn work_case_rejects_foreign_and_legacy_bags() {
        let actor = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut rich = fixture(HandAction::Carry, 1., 0.);
        assert!(active(&request(&actor, &rich)).is_some());
        rich.citizen_id += 1;
        assert!(active(&request(&actor, &rich)).is_none());
        rich.citizen_id -= 1;
        rich.interaction.as_mut().unwrap().bag.as_mut().unwrap().hand.object_id = 17;
        assert!(active(&request(&actor, &rich)).is_none());
        let mut rich = fixture(HandAction::Grip, 1., 0.);
        rich.interaction.as_mut().unwrap().bag.as_mut().unwrap().measured_rest_yaw = None;
        assert!(active(&request(&actor, &rich)).is_none());
    }

    #[test]
    fn work_case_walk_tracks_handle_from_first_visible_frame() {
        let bind = canonical_bip_bind();
        let mut state = InteractionState::default();
        let mut actor = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        for tick in 0..20 {
            let x = tick as f32 * 0.02;
            actor.pos[0] = x;
            let rich = fixture(HandAction::Carry, 1., x);
            let req = request(&actor, &rich);
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, 1. / 60.);
            state.pose_hands(&req, &mut pose, &bind, 1. / 60.);
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 0.);
            assert!(report.carry.unwrap().hand_error_m < 0.002, "tick {tick}");
            assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
        }
    }

    #[test]
    fn work_case_transfer_preserves_free_wrist_continuity() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut history = WristHistory::default();
        let mut pose = BipPose::bind(&bind);
        let mut rich = fixture(HandAction::Reach, 0.01, 0.);
        rich.interaction = None;
        history.publish(&request(&actor, &rich), None, &mut pose, 1. / 60.);
        for action in [HandAction::Reach, HandAction::Grip, HandAction::Carry, HandAction::Release] {
            let prior = pose.pos[J_R_HAND];
            pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-0.9));
            let rich = fixture(action, 1., 0.);
            history.publish(&request(&actor, &rich), None, &mut pose, 1. / 60.);
            assert!(pose.pos[J_R_HAND].distance(prior) < 0.04);
        }
    }

    #[test]
    fn work_case_reach_keeps_the_last_two_samples_continuous_until_grip() {
        let bind = canonical_bip_bind();
        let mut goal = BipPose::bind(&bind);
        goal.rotate_subtree(J_L_UARM, Quat::from_rotation_x(-0.15));
        let mut previous = BipPose::bind(&bind).pos[J_L_HAND];
        let initial = goal.pos[J_L_HAND].distance(previous);
        assert!(initial > 0.060);
        for (action, weight) in [
            (HandAction::Reach, 0.9910837),
            (HandAction::Reach, 0.99772805),
            (HandAction::Grip, 1.),
        ] {
            let mut pose = goal.clone();
            let rich = fixture(action, weight, 0.);
            let target = rich.interaction.unwrap().bag.unwrap().hand;
            ease_transfer(&mut pose, target, previous, 1. / 60.);
            let step = previous.distance(pose.pos[J_L_HAND]);
            assert!(step < 0.045, "{action:?} {step} m");
            assert!(pose.dq[J_L_HAND].dot(goal.dq[J_L_HAND]).abs() > 0.99999);
            assert_eq!(pose.pos[J_R_HAND], goal.pos[J_R_HAND]);
            assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
            previous = pose.pos[J_L_HAND];
        }
        assert_eq!(previous, goal.pos[J_L_HAND]);
        let mut carry = goal.clone();
        let target = fixture(HandAction::Carry, 1., 0.).interaction.unwrap().bag.unwrap().hand;
        ease_transfer(&mut carry, target, Vec3::ZERO, 1. / 60.);
        assert_eq!(carry.pos, goal.pos);
    }

    #[test]
    fn work_case_approach_recovers_across_a_quiet_sample_on_an_indoor_restart() {
        let bind = canonical_bip_bind();
        let mut history = WristHistory::default();
        let mut rich = fixture(HandAction::Reach, 0., 0.);
        // The case is still on the shelf during this part of the walk.
        rich.interaction = None;
        let mut actor = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut pose = BipPose::bind(&bind);
        history.publish(&request(&actor, &rich), None, &mut pose, 0.);
        let dt = 1. / 60.;
        for (tick, speed) in [0.23, 0.29, 0.35, 0.41, 0.47, 0.53, 0.58, 0.64, 0.70, 0.76]
            .into_iter().enumerate()
        {
            actor.speed = speed;
            let previous = pose.pos[J_R_HAND];
            if tick <= 3 || tick == 9 {
                pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-0.30));
            }
            let ordinary = pose.pos[J_L_HAND];
            history.publish(&request(&actor, &rich), None, &mut pose, dt);
            let step = pose.pos[J_R_HAND].distance(previous);
            assert!(step < 0.040, "restart sample {tick} step {step} m");
            if tick == 4 {
                assert_eq!(step, 0.);
            }
            assert_eq!(pose.pos[J_L_HAND], ordinary);
            assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
        }
    }
}
