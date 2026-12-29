//! Clearance for an already loaded, upright cup leaving the brew station.
//! The simulation supplies a support only while the same cup is above it.
//! Its height is the resting origin of the loaded mesh, in world metres.
use super::{
    BipPose, Body, HandAction, HandState, HeldPropKind, J_L_FARM, J_L_HAND, J_R_FARM, J_R_HAND,
    LIVE_POSE_JOINTS, Quat, Vec3, hand_contact, limit_contact_rotation, move_wrist,
    turn_from_support,
};

fn lift_distance(
    support: Option<(u64, f32)>,
    object: u64,
    target: Vec3,
    centre: Vec3,
    up: Vec3,
) -> Option<f32> {
    let (id, floor) = support?;
    // A yaw-only quaternion can leave the Y component a few ULPs from
    // one. The resting height is valid only for an untilted cup.
    if id != object
        || up.x != 0.
        || up.z != 0.
        || !up.y.is_finite()
        || (up.y - 1.).abs() > 4. * f32::EPSILON
        || !floor.is_finite()
        || !target.is_finite()
        || !centre.is_finite()
        || target.y < floor
        || centre.y >= floor
    {
        return None;
    }
    Some(floor - centre.y)
}

/// Run after the ordinary arm limits, before computing the cup origin and
/// wrapping the fingers. The caller still publishes the solved palm contact.
/// A constrained arm may have insufficient travel. Keep the residual visible.
#[allow(clippy::too_many_arguments)]
pub(super) fn clear_lift(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    body: Body,
    right: bool,
    hand: &HandState,
    support: Option<(u64, f32)>,
    previous: Option<&[Quat; LIVE_POSE_JOINTS]>,
    dt: f32,
) {
    if support.is_none()
        || hand.attached != HeldPropKind::CoffeeCup
        || hand.target.action != HandAction::Carry
        || !(0.999..=1.).contains(&hand.target.weight)
        || !(0.999..=1.).contains(&hand.blend.value)
        || !dt.is_finite()
        || dt <= 0.
        || !body.scale.is_finite()
        || body.scale <= 0.
        || !hand.mass_kg.is_finite()
        || hand.mass_kg <= 0.
    {
        return;
    }
    let centre = hand_contact(pose, bind, body, right, hand);
    let Some(lift) = lift_distance(
        support,
        hand.target.object_id,
        hand.desired_world,
        centre,
        hand.cup_up,
    ) else {
        return;
    };
    let (elbow, wrist) = if right {
        (J_R_FARM, J_R_HAND)
    } else {
        (J_L_FARM, J_L_HAND)
    };
    let up = body.rotation.inverse() * Vec3::Y;
    let mut mask = [0.; LIVE_POSE_JOINTS];
    mask[wrist - 2..=wrist].fill(1.);
    let mut best = None;
    let mut error = lift;
    // A straight lift preserves the path in plan. Near full extension,
    // spend the remaining forearm arc without moving the torso or other arm.
    for pivot in [None, Some(elbow), Some(wrist - 2)] {
        let mut trial = pose.clone();
        let distance = (lift + 0.00001) / body.scale;
        if let Some(joint) = pivot {
            turn_from_support(&mut trial, joint, wrist, up, distance);
        } else {
            move_wrist(&mut trial, right, pose.pos[wrist] + up * distance);
        }
        if let Some(prev) = previous {
            limit_contact_rotation(&mut trial, bind, prev, &mask, dt);
        }
        if trial.dq[wrist].dot(pose.dq[wrist]).abs() < 0.99999 {
            continue;
        }
        let point = hand_contact(&trial, bind, body, right, hand);
        let remaining = lift - (point.y - centre.y);
        if !point.is_finite() || remaining >= error {
            continue;
        }
        error = remaining;
        best = Some(trial);
        if remaining <= 0. {
            break;
        }
    }
    if let Some(trial) = best {
        *pose = trial;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{InteractionState, LiveHeroRequest, Use, belonging};
    use super::*;
    use crate::{
        GpuAgent,
        npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm},
    };
    use eo_sim::{
        interaction::{HandTarget, InteractionPose},
        output::NpcRichState,
    };

    #[test]
    fn brew_lift_requires_the_same_upright_cup_and_measured_surface() {
        let id = belonging(184, Use::Carry);
        let centre = Vec3::new(22.099209, 0.9835191, -6.162516);
        let target = Vec3::new(22.093, 1.0014325, -6.156);
        let floor = 0.92 + 0.072;
        let lift = |support, point, up| lift_distance(support, id, target, point, up);
        let actual = lift(Some((id, floor)), centre, Vec3::Y).unwrap();
        assert!((actual - 0.008481).abs() < 0.000001);
        let rounded = Vec3::Y * (1. - f32::EPSILON);
        assert_eq!(lift(Some((id, floor)), centre, rounded), Some(actual));
        assert!(lift(Some((id, floor)), centre, Vec3::new(0.001, 1., 0.)).is_none());
        assert!(lift(Some((id, floor)), centre, Vec3::splat(f32::NAN)).is_none());
        assert!(lift(None, centre, Vec3::Y).is_none());
        assert!(lift(Some((id + 1, floor)), centre, Vec3::Y).is_none());
        assert!(lift(Some((id, f32::NAN)), centre, Vec3::Y).is_none());
        assert!(lift(Some((id, floor)), centre, Vec3::Z).is_none());
        assert!(lift(Some((id, floor)), centre.with_y(1.002682), Vec3::Y).is_none());
        assert!(lift(Some((id, 1.1)), centre, Vec3::Y).is_none());
        // A procedural cup with a deeper base needs a different correction.
        let fallback = lift(Some((id, 0.92 + 0.075)), centre, Vec3::Y).unwrap();
        assert!((fallback - actual - 0.003).abs() < 0.000001);
    }

    #[test]
    fn cold_brew_lift_raises_the_hand_without_moving_the_other_arm() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent {
            rot: Quat::from_rotation_y(std::f32::consts::PI).to_array(),
            scale: 0.93,
            ..Default::default()
        };
        let body = Body {
            origin: Vec3::ZERO,
            rotation: Quat::from_array(actor.rot),
            scale: actor.scale,
        };
        let mut pose = BipPose::bind(&bind);
        pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-1.35));
        let id = belonging(184, Use::Carry);
        let target = HandTarget {
            object_id: id,
            left: false,
            action: HandAction::Carry,
            weight: 1.,
            radius_m: 0.041,
            normal: Vec3::Y.to_array(),
            up: Vec3::Y.to_array(),
            point: body.world(pose.pos[J_R_HAND]).to_array(),
        };
        let rich = NpcRichState {
            citizen_id: 385,
            held_prop: HeldPropKind::CoffeeCup,
            interaction: Some(InteractionPose {
                hand: Some(target),
                hand_mass_kg: [0., 0.045],
                ..Default::default()
            }),
            ..Default::default()
        };
        let req = LiveHeroRequest {
            citizen_key: 385,
            agent_index: 0,
            agent: &actor,
            rich: Some(&rich),
            region_origin: [0.; 2],
            dist_to_cam: 2.,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 12.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            dna: None,
            emit_strands: false,
            pose_override: None,
        };
        let mut state = InteractionState::default();
        let dt = 1. / 60.;
        state.update(&req, rich.interaction, &pose, dt);
        let hand = state.hands[1].as_mut().unwrap();
        assert!(hand.pickup.is_none());
        let centre = hand_contact(&pose, &bind, body, true, hand);
        let floor = centre.y + 0.008481;
        hand.desired_world = centre.with_y(floor + 0.0094);
        let prior = pose.clone();
        // A replay without the native sideband must not invent a floor
        // from the hand goal, or inherit an unrelated cup's support.
        for support in [None, Some((id + 1, floor))] {
            clear_lift(
                &mut pose,
                &bind,
                body,
                true,
                hand,
                support,
                Some(&prior.dq),
                dt,
            );
            assert_eq!(pose.pos, prior.pos);
            assert_eq!(pose.dq, prior.dq);
        }
        // The approach has not yet acquired the load.
        hand.target.action = HandAction::Grip;
        clear_lift(
            &mut pose,
            &bind,
            body,
            true,
            hand,
            Some((id, floor)),
            Some(&prior.dq),
            dt,
        );
        assert_eq!(pose.pos, prior.pos);
        hand.target.action = HandAction::Carry;
        clear_lift(
            &mut pose,
            &bind,
            body,
            true,
            hand,
            Some((id, floor)),
            Some(&prior.dq),
            dt,
        );
        let raised = hand_contact(&pose, &bind, body, true, hand);
        assert!(
            raised.y >= floor && raised.y < floor + 0.0001,
            "{raised:?} vs {floor}"
        );
        assert_eq!(pose.pos[J_L_HAND], prior.pos[J_L_HAND]);
        assert!(pose.dq[J_R_HAND].dot(prior.dq[J_R_HAND]).abs() > 0.99999);
        assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
        let mut limited = prior.clone();
        clear_lift(
            &mut limited,
            &bind,
            body,
            true,
            hand,
            Some((id, floor)),
            Some(&prior.dq),
            0.0001,
        );
        assert!(hand_contact(&limited, &bind, body, true, hand).y < floor);
    }
}
