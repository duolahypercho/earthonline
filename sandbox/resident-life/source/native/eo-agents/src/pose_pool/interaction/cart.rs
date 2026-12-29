//! A rolling cart is a supported world object, not a wrist socket.
//! Both arms approach its one fixed bar in the same pose evaluation.
use super::*;
use crate::props::{CART_BAR_RADIUS_M, CART_GRIP_HALF_M, cart_handle_world};
use eo_sim::interaction::CartTarget;

/// An explicit target still owns the arm even when its weight is fading.
/// Only an empty interaction frame may transfer both arms to the pushbar.
pub(super) fn free_arms(input: InteractionPose) -> bool {
    input.hand.is_none() && input.carry.is_none() && input.bag.is_none()
        && input.seat.is_none() && input.bed.is_none()
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct CartDiagnostics {
    pub handle_world: [f32; 3],
    pub grip: f32,
    pub reversing: bool,
    /// Left, right. The measured palm centres are sampled after the final IK.
    pub target_world: [[f32; 3]; 2],
    pub palm_world: [[f32; 3]; 2],
    pub error_m: [f32; 2],
    /// Depth of the finger centre lines through the cylindrical bar.
    pub penetration_m: [f32; 2],
}

fn handles(centre: Vec3, rotation: Quat) -> [Vec3; 2] {
    let lateral = rotation * Vec3::X * CART_GRIP_HALF_M;
    [centre + lateral, centre - lateral]
}

fn palm(pose: &BipPose, body: Body, right: bool) -> Vec3 {
    let socket = pose.hand_socket_world(body.origin, body.rotation, body.scale, right);
    grip_centre(socket, body.scale, CART_BAR_RADIUS_M)
}

pub(super) fn solve(
    pose: &mut BipPose, bind: &[[f32; 3]], body: Body, req: &LiveHeroRequest<'_>, cart: CartTarget,
) {
    let Some(centre) = cart_handle_world(cart, req.region_origin) else { return };
    if cart.grip <= 0. {
        return;
    }
    // The controller already eases this transfer. A second smoothstep
    // compresses the wrist travel into the middle of the release.
    let weight = cart.grip;
    let base_pose = (weight < 1.).then(|| pose.clone());
    let rotation = Quat::from_rotation_y(cart.yaw);
    let local = body.rotation.inverse() * rotation;
    let forward = local * Vec3::Z;
    let up = body.rotation.inverse() * Vec3::Y;
    let across = local * Vec3::X;
    let targets = handles(centre, rotation);

    // Lean into the bar before solving either arm. Reverse travel does
    // not turn the cart or swap the hands.
    let lean = if cart.reversing { 0.025 } else { 0.065 };
    pose.rotate_subtree(J_SPINE, Quat::from_axis_angle(across, lean));
    for (i, target) in targets.into_iter().enumerate() {
        let right = i == 1;
        let side = if right { -1. } else { 1. };
        let (shoulder, elbow, wrist) = if right {
            (J_R_UARM, J_R_FARM, J_R_HAND)
        } else {
            (J_L_UARM, J_L_FARM, J_L_HAND)
        };
        let f = (forward - 0.16 * up).normalize();
        let p = (-up - 0.16 * forward).normalize();
        orient_hand_frame(pose, right, f, p);
        apply_grip_fingers(pose, Some(bind), right, 1., true);
        let offset = body.local(palm(pose, body, right)) - pose.pos[wrist];
        let goal = body.local(target) - offset;
        let pole = across * (0.55 * side) - up - forward * 0.4;
        solve_two_bone_ik(pose, shoulder, elbow, wrist, goal, pole);
        orient_hand_frame(pose, right, f, p);
        // Reproject the final palm rather than treating the wrist as
        // the point of contact. Keep the original bone lengths if a
        // distant target is outside reach; measure the error below.
        let correction = body.rotation.inverse() * (target - palm(pose, body, right)) / body.scale;
        let goal = pose.pos[wrist] + correction;
        let frame = pose.dq[wrist];
        solve_two_bone_ik(pose, shoulder, elbow, wrist, goal, pole);
        pose.rotate_subtree(wrist, frame * pose.dq[wrist].inverse());
        let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
        wrap_bar(pose, base, body.local(centre), across, CART_BAR_RADIUS_M / body.scale);
    }
    if let Some(mut base) = base_pose {
        let mut mask = super::super::mask_upper_body();
        mask[J_SPINE] = 1.;
        base.blend_masked(pose, bind, &mask.map(|w| w * weight), 0.);
        *pose = base;
    }
}

/// Rotate a closing link onto the bar tangent. Only the transverse
/// component changes, preserving the length and lateral spread.
fn wrap_bar(pose: &mut BipPose, base: usize, centre: Vec3, axis: Vec3, radius: f32) {
    for digit in 0..5 {
        let start = base + digit * 3;
        for j in start..start + 3 {
            let offset = pose.pos[j] - centre;
            let radial = offset - axis * offset.dot(axis);
            let d = radial.length();
            if d < 1e-6 { continue; }
            let segment = if j == start + 2 {
                (pose.pos[j] - pose.pos[j - 1]) * 0.78
            } else {
                pose.pos[j + 1] - pose.pos[j]
            };
            let planar = segment - axis * segment.dot(axis);
            let length = planar.length();
            if length < 1e-6 { continue; }
            let outward = radial / d;
            let sine = (radius / d).min(1.);
            let cosine = (1. - sine * sine).sqrt();
            if planar.dot(outward) >= -length * cosine { continue; }
            let tangent = (planar - outward * planar.dot(outward)).normalize_or(axis.cross(outward));
            let corrected = (tangent * sine - outward * cosine) * length + axis * segment.dot(axis);
            pose.rotate_subtree(j, Quat::from_rotation_arc(segment.normalize(), corrected.normalize()));
        }
    }
}

pub(super) fn measure(
    pose: &BipPose, body: Body, req: &LiveHeroRequest<'_>, cart: CartTarget,
) -> Option<CartDiagnostics> {
    let centre = cart_handle_world(cart, req.region_origin)?;
    let rotation = Quat::from_rotation_y(cart.yaw);
    let targets = handles(centre, rotation);
    let palms = [palm(pose, body, false), palm(pose, body, true)];
    let axis = rotation * Vec3::X;
    let penetration_m = [J_L_FINGER0, J_R_FINGER0].map(|base| {
        let mut depth = 0.0_f32;
        for digit in 0..5 {
            let j = base + 3 * digit;
            let tip = pose.pos[j + 2] + (pose.pos[j + 2] - pose.pos[j + 1]) * 0.78;
            let points = [pose.pos[j], pose.pos[j + 1], pose.pos[j + 2], tip].map(|p| {
                let offset = body.world(p) - centre;
                offset - axis * offset.dot(axis)
            });
            for segment in points.windows(2) {
                let delta = segment[1] - segment[0];
                let t = (-segment[0].dot(delta) / delta.length_squared().max(1e-8)).clamp(0., 1.);
                depth = depth.max(CART_BAR_RADIUS_M - (segment[0] + delta * t).length());
            }
        }
        depth
    });
    Some(CartDiagnostics {
        handle_world: centre.to_array(),
        grip: cart.grip,
        reversing: cart.reversing,
        target_world: targets.map(|v| v.to_array()),
        palm_world: palms.map(|v| v.to_array()),
        error_m: std::array::from_fn(|i| palms[i].distance(targets[i])),
        penetration_m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuAgent;
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
    use crate::props::{CART_HANDLE_HEIGHT_M, emit_cart, prop_slot, HANDHELD_PROP_COUNT};
    use eo_sim::output::NpcRichState;

    fn target(grip: f32) -> CartTarget {
        CartTarget { point: [0.44, 2.96, 0.], yaw: std::f32::consts::FRAC_PI_2, grip, reversing: true }
    }

    #[test]
    fn cart_parked_is_region_fixed_and_independent_of_owner_heading() {
        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; HANDHELD_PROP_COUNT];
        let slot = prop_slot(HeldPropKind::ShoppingCart).unwrap();
        lib.meta.handheld_prop_models[slot] = 7;
        let actor = GpuAgent { color: 0x9900_0000, scale: 1.1, speed: 0.9, ..Default::default() };
        let origin = [40., -20.];
        let rolling = emit_cart(&lib, &actor, target(1.), origin).unwrap();
        assert_eq!(rolling.model, 7);
        assert_eq!(rolling.speed, 0.9);
        assert_eq!(rolling.color >> 24, 0x99);
        assert_eq!(rolling.scale, 1.);
        assert!((rolling.pos[1] + CART_HANDLE_HEIGHT_M - 2.96).abs() < 1e-6);
        assert!((Quat::from_array(rolling.rot) * Vec3::Z - Vec3::X).length() < 1e-6);
        let turned = GpuAgent { pos: [41., 2., -20.], rot: Quat::IDENTITY.to_array(), ..actor };
        let parked = emit_cart(&lib, &turned, target(0.), origin).unwrap();
        assert_eq!(parked.speed, 0.);
        assert_eq!(parked.pos, rolling.pos);
        assert_eq!(parked.rot, rolling.rot);
        assert!(emit_cart(&lib, &actor, target(f32::NAN), origin).is_none());
    }

    #[test]
    fn cart_release_returns_both_wrists_to_rest_without_a_snap() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent {
            pos: [40., 2., -20.], scale: 0.94,
            rot: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
            ..Default::default()
        };
        let mut state = InteractionState::default();
        let mut prior = None;
        for frame in 0..48 {
            let grip = 1. - super::super::super::smoothstep(0., 17., frame as f32);
            let rich = NpcRichState {
                interaction: Some(InteractionPose { cart: Some(target(grip)), ..Default::default() }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 8, agent_index: 0, agent: &actor, rich: Some(&rich),
                region_origin: [40., -20.], dist_to_cam: 1., seated_wheel_local: None,
                seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
                wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            state.update(&req, rich.interaction, &pose, 1. / 60.);
            state.pose_cart(&req, &mut pose, &bind);
            let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 2.);
            let wrists = [pose.pos[J_L_HAND], pose.pos[J_R_HAND]];
            if let Some(previous) = prior {
                for (now, last) in wrists.into_iter().zip(previous) {
                    assert!(now.distance(last) < 0.04, "frame {frame} {last:?} to {now:?}");
                }
            } else {
                assert!(report.cart.unwrap().error_m.into_iter().all(|e| e < 0.003));
            }
            prior = Some(wrists);
            if frame == 47 {
                assert!(wrists[0].distance(Vec3::from(bind[J_L_HAND])) < 0.001);
                assert!(wrists[1].distance(Vec3::from(bind[J_R_HAND])) < 0.001);
            }
        }
    }

    #[test]
    fn cart_reengages_during_the_previous_reach_tail_without_a_wrist_snap() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent {
            pos: [40., 2., -20.], scale: 0.94,
            rot: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
            ..Default::default()
        };
        for action in [HandAction::Release, HandAction::Reach] {
            let mut state = InteractionState::default();
            let mut prior = None;
            let dt = 1. / 60.;
            for frame in 0..100 {
                // The supported checkout and shelf holds both end on a
                // fading target. Begin closing the cart on the next tick.
                let grip = super::super::super::smoothstep(0., 19.2, frame as f32 - 79.);
                let hand = (frame < 79).then_some(HandTarget {
                    action, object_id: 7, point: [0.59, 2.945, 0.10],
                    normal: [-1., 0., 0.], up: [0., 1., 0.], radius_m: 0.032,
                    weight: 1. - super::super::super::smoothstep(49., 79., frame as f32),
                    ..Default::default()
                });
                let rich = NpcRichState {
                    held_prop: if grip > 0. { HeldPropKind::ShoppingCart } else { HeldPropKind::None },
                    interaction: Some(InteractionPose {
                        cart: Some(target(grip)), hand, ..Default::default()
                    }),
                    ..Default::default()
                };
                let req = LiveHeroRequest {
                    citizen_key: 8, agent_index: 0, agent: &actor, rich: Some(&rich),
                    region_origin: [40., -20.], dist_to_cam: 1., seated_wheel_local: None,
                    seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
                    wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
                };
                let mut pose = BipPose::bind(&bind);
                state.update(&req, rich.interaction, &pose, dt);
                if state.controls_hand() {
                    state.pose_hands(&req, &mut pose, &bind, dt);
                }
                state.pose_cart(&req, &mut pose, &bind);
                let report = state.measure(&req, &pose, &bind, None, None, &|_, _| 2.);
                let wrists = [pose.pos[J_L_HAND], pose.pos[J_R_HAND]];
                if frame == 79 {
                    assert!(report.hand_weight > 0.001, "missing release tail");
                }
                if grip > 0. {
                    assert!(!state.controls_hand());
                    assert_eq!(report.object_id, None);
                    for (now, last) in wrists.into_iter().zip(prior.unwrap()) {
                        assert!(now.distance(last) < 0.055, "{action:?} frame {frame}: {last:?} to {now:?}");
                    }
                    if grip == 1. {
                        let cart = report.cart.unwrap();
                        assert!(cart.error_m.into_iter().all(|e| e < 0.003), "{cart:?}");
                    }
                }
                prior = Some(wrists);
            }
        }
    }

    #[test]
    fn cart_two_palms_follow_the_rolling_bar_and_release_for_a_scanner() {
        let bind = canonical_bip_bind();
        let actor = GpuAgent {
            pos: [40., 2., -20.], scale: 0.94,
            rot: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
            ..Default::default()
        };
        let rich = NpcRichState {
            interaction: Some(InteractionPose { cart: Some(target(1.)), ..Default::default() }),
            ..Default::default()
        };
        let state = InteractionState::default();
        let mut pose = BipPose::bind(&bind);
        let req = LiveHeroRequest {
            citizen_key: 8, agent_index: 0, agent: &actor, rich: Some(&rich),
            region_origin: [40., -20.], dist_to_cam: 1., seated_wheel_local: None,
            seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
            wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
        };
        state.pose_cart(&req, &mut pose, &bind);
        let body = Body { origin: Vec3::from(actor.pos), rotation: Quat::from_array(actor.rot), scale: actor.scale };
        let report = measure(&pose, body, &req, target(1.)).unwrap();
        assert!(report.error_m.into_iter().all(|error| error < 0.003), "{report:?}");
        assert!((report.target_world[0][2] + 20.2).abs() < 1e-5);
        assert!((report.target_world[1][2] + 19.8).abs() < 1e-5);
        assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
        let turned = GpuAgent { rot: Quat::IDENTITY.to_array(), ..actor };
        let checkout = NpcRichState {
            interaction: Some(InteractionPose {
                cart: Some(target(0.)),
                hand: Some(HandTarget { action: HandAction::Press, weight: 1., ..Default::default() }),
                ..Default::default()
            }),
            ..rich
        };
        let req = LiveHeroRequest { agent: &turned, rich: Some(&checkout), ..req };
        let before = pose.clone();
        state.pose_cart(&req, &mut pose, &bind);
        assert_eq!(before.pos, pose.pos);
        assert_eq!(before.dq, pose.dq);
    }
}
