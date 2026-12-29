//! Final standing desk contact. The generic Press solver handles a single
//! panel button. A keyboard needs two independently supported arms and a
//! material point on the index finger, including through the reading pause.
use super::{
    BipPose, J_L_FINGER1, J_L_HAND, J_R_FINGER1, J_R_HAND, LIVE_POSE_JOINTS, Library,
    LiveHeroRequest, apply_grip_fingers, orient_hand_frame, solve_two_bone_ik, world_point,
};
use crate::{AgentVertex, GpuMesh};
use eo_sim::interaction::{HandAction, HandTarget, InteractionPose};
use eo_sim::output::{HeldPropKind, NpcReactionKind, SocialState};
use glam::{Quat, Vec3};
use std::collections::HashMap;

const WRISTS: [usize; 2] = [J_L_HAND, J_R_HAND];
const INDEX: [usize; 2] = [J_L_FINGER1, J_R_FINGER1];
const HOVER: f32 = 0.037;
const TOP: f32 = 1.0145;
const WRIST_SPEED: f32 = 1.35;

#[derive(Default)]
pub(super) struct Support {
    source: usize,
    pads: HashMap<u32, Option<[AgentVertex; 2]>>,
}

#[derive(Clone, Debug)]
pub(super) struct State {
    identity: (u32, u32, u64),
    origin: Vec3,
    hover: [Vec3; 2],
    wrist: [Vec3; 2],
}

// Select the same indexed distal skin as the independent film probe.
// The index joint extrapolation differs from this point across models.
fn measure(lib: &Library, mesh: &GpuMesh, bind: &[[f32; 3]]) -> Option<[AgentVertex; 2]> {
    let start = mesh.first_index as usize;
    let indices = lib.indices.get(start..start.checked_add(mesh.index_count as usize)?)?;
    let base = usize::try_from(mesh.base_vertex).ok()?;
    let tip = |j: usize| {
        let axis = (Vec3::from(bind[j + 2]) - Vec3::from(bind[j + 1])).try_normalize()?;
        indices.iter().filter_map(|&i| {
            let v = lib.vertices.get(base.checked_add(i as usize)?)?;
            (v.joints.iter().zip(v.weights).any(|(&joint, w)| joint as usize == j + 2 && w > 127)
                && Vec3::from(v.pos).is_finite()
                && v.joints.iter().zip(v.weights).all(|(&joint, w)| w == 0 || (joint as usize) < LIVE_POSE_JOINTS)
                && v.weights.iter().map(|&w| u16::from(w)).sum::<u16>() == 255).then_some(*v)
        }).max_by(|a, b| Vec3::from(a.pos).dot(axis).total_cmp(&Vec3::from(b.pos).dot(axis)))
    };
    Some([tip(INDEX[0])?, tip(INDEX[1])?])
}

fn skin(pose: &BipPose, bind: &[[f32; 3]], pad: AgentVertex) -> Vec3 {
    let mut point = Vec3::ZERO;
    for (joint, weight) in pad.joints.into_iter().zip(pad.weights) {
        if weight == 0 { continue; }
        let j = joint as usize;
        let local = Vec3::from(pad.pos) - Vec3::from(bind[j]);
        point += (pose.pos[j] + pose.dq[j] * local) * (f32::from(weight) / 255.);
    }
    point
}

// Require the upward office key, the correct side of the keyboard and
// a glance at the same equipment. A tilted pay terminal is a different
// action even when it uses a similarly sized Press target.
fn key(req: &LiveHeroRequest<'_>, hand: HandTarget, gaze: Vec3) -> Option<Vec3> {
    let p = world_point(req.region_origin, hand.point);
    let d = p - Vec3::from(req.agent.pos);
    let side = if hand.left { -1. } else { 1. };
    let floor = req.rich?.interior_y;
    let height = p.y - floor;
    (hand.action == HandAction::Press
        && hand.normal == Vec3::Y.to_array() && hand.up == Vec3::Y.to_array()
        && hand.radius_m == 0.012 && (0. ..=1.).contains(&hand.weight) && hand.weight > 0.
        && (-0.03..=0.23).contains(&(side * d.x))
        && (-0.57..=-0.30).contains(&d.z)
        && (TOP - 0.001..=TOP + HOVER + 0.001).contains(&height)
        && (gaze - p).length() < 0.5).then_some(p)
}

// The preceding free-arm stage and the final keyboard solve must agree
// about ownership. A panel, a carried object or a different activity must
// never borrow the last idle wrists from the keyboard handoff.
fn equipment(req: &LiveHeroRequest<'_>) -> Option<(InteractionPose, Vec3)> {
    let rich = req.rich.filter(|r| {
        r.held_prop == HeldPropKind::None && r.social_state == SocialState::None
            && !r.behavior.is_speaking && r.behavior.reaction == NpcReactionKind::None
            && r.interior_y.is_finite() && req.agent.speed.abs() <= 0.08
    })?;
    let input = rich.interaction.filter(|p| {
        p.seat.is_none() && p.bag.is_none() && p.cart.is_none() && p.carry.is_none()
            && p.bed.is_none() && p.table.is_none() && p.sweep_footprint.is_none()
    })?;
    let gaze = world_point(req.region_origin, input.look_at?);
    let rotation = Quat::from_array(req.agent.rot).normalize();
    (gaze.is_finite() && Vec3::from(req.agent.pos).is_finite()
        && req.agent.scale.max(0.5).is_finite()
        && (rotation * Vec3::Z).dot(Vec3::NEG_Z) > 0.98).then_some((input, gaze))
}

pub(super) fn takes_key(req: &LiveHeroRequest<'_>) -> bool {
    req.rich.and_then(|r| r.interaction).and_then(|p| p.hand)
        .is_some_and(|h| h.action == HandAction::Press
            && equipment(req).is_some_and(|(_, gaze)| key(req, h, gaze).is_some()))
}

fn solve(
    pose: &mut BipPose, bind: &[[f32; 3]], pad: AgentVertex, side: usize,
    target: Vec3, previous: Vec3, budget: f32, rotation: Quat,
) {
    let wrist = WRISTS[side];
    let index = INDEX[side];
    let right = side == 1;
    let out = if right { -1. } else { 1. };
    let palm = rotation.inverse() * Vec3::NEG_Y;
    let forward = rotation.inverse() * Vec3::NEG_Z;
    // Keep the palm nearly level. The index reaches down while the
    // remaining curled fingers stay above the nearby caps.
    apply_grip_fingers(pose, Some(bind), right, 0.09, false);
    orient_hand_frame(pose, right, forward, palm);
    for j in index..index + 2 {
        let axis = (pose.pos[j + 1] - pose.pos[j]).normalize_or(forward);
        let direction = (forward + palm * if j == index { 0.68 } else { 1.4 }).normalize();
        pose.rotate_subtree(j, Quat::from_rotation_arc(axis, direction));
    }
    let hand = pose.dq[wrist];
    let offset = skin(pose, bind, pad) - pose.pos[wrist];
    let desired = target - offset;
    let goal = previous + (desired - previous).clamp_length_max(budget);
    let pole = Vec3::new(out * 0.72, -1., -0.25);
    solve_two_bone_ik(pose, wrist - 2, wrist - 1, wrist, goal, pole);
    pose.rotate_subtree(wrist, hand * pose.dq[wrist].inverse());
}

impl Support {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(
        &mut self, state: &mut Option<Box<State>>, req: &LiveHeroRequest<'_>, lib: &Library,
        mesh: &GpuMesh, bind: &[[f32; 3]], pose: &mut BipPose, elapsed: f64, eligible: bool,
    ) {
        let Some(rich) = req.rich.filter(|_| eligible && bind.len() >= LIVE_POSE_JOINTS) else {
            *state = None;
            return;
        };
        let Some((input, gaze)) = equipment(req) else {
            *state = None;
            return;
        };
        let origin = Vec3::from(req.agent.pos);
        let rotation = Quat::from_array(req.agent.rot).normalize();
        let scale = req.agent.scale.max(0.5);
        let active = input.hand.and_then(|h| key(req, h, gaze).map(|point| (h, point)));
        if input.hand.is_some() && active.is_none() {
            *state = None;
            return;
        }
        if state.as_ref().is_some_and(|s| {
            !(elapsed > 0. && elapsed <= 0.1) || s.origin.distance(origin) > 0.1
                || s.identity.0 != rich.citizen_id || s.identity.1 != req.agent.model
                || active.is_some_and(|(h, _)| s.identity.2 != h.object_id)
        }) {
            *state = None;
        }
        if active.is_none() {
            // Reading carries no hand command. Continue only at the same
            // screen, with no competing gesture or object in either hand.
            let delta = gaze - origin;
            if state.is_none() || delta.x.abs() > 0.16
                || !(-0.85..=-0.29).contains(&delta.z)
                || !(1. ..=1.4).contains(&(gaze.y - rich.interior_y))
            {
                *state = None;
                return;
            }
        }
        let source = lib.vertices.as_ptr() as usize;
        if source != self.source {
            self.pads.clear();
            self.source = source;
        }
        let Some(pads) = *self.pads.entry(req.agent.model).or_insert_with(|| measure(lib, mesh, bind))
        else {
            *state = None;
            return;
        };
        let world = |v: Vec3| origin + rotation * (v * scale);
        let local = |v: Vec3| rotation.inverse() * (v - origin) / scale;
        let targets = if let Some((h, p)) = active {
            let state = state.get_or_insert_with(|| Box::new(State {
                identity: (rich.citizen_id, req.agent.model, h.object_id),
                origin,
                hover: [-0.091, 0.089].map(|x| {
                    Vec3::new(origin.x + x, rich.interior_y + TOP + HOVER, origin.z - 0.424)
                }),
                wrist: WRISTS.map(|j| world(pose.pos[j])),
            }));
            let side = usize::from(!h.left);
            state.hover[side] = p.with_y(rich.interior_y + TOP + HOVER);
            let mut targets = state.hover;
            targets[side] = p;
            targets
        } else {
            state.as_ref().unwrap().hover
        };
        let state = state.as_mut().unwrap();
        let budget = if elapsed > 0. && elapsed <= 0.1 {
            WRIST_SPEED * elapsed as f32 / scale
        } else {
            // The first visible sample can be halfway through a stroke.
            2.
        };
        for side in 0..2 {
            solve(pose, bind, pads[side], side, local(targets[side]),
                local(state.wrist[side]), budget, rotation);
            state.wrist[side] = world(pose.pos[WRISTS[side]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::interaction::WristHistory;
    use crate::GpuAgent;
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
    use eo_sim::output::NpcRichState;

    fn keyboard(bind: &[[f32; 3]]) -> (Library, GpuMesh, [AgentVertex; 2]) {
        let mut lib = Library::default();
        let pads = INDEX.map(|index| AgentVertex {
            pos: (Vec3::from(bind[index + 2]) + Vec3::NEG_Y * 0.018).to_array(),
            joints: [(index + 2) as u8, (index + 1) as u8, 0, 0],
            weights: [223, 32, 0, 0],
            ..Default::default()
        });
        lib.vertices = pads.to_vec();
        lib.indices = vec![0, 1, 0];
        let mesh = GpuMesh { index_count: 3, ..Default::default() };
        assert_eq!(measure(&lib, &mesh, bind), Some(pads));
        (lib, mesh, pads)
    }

    #[test]
    fn work_case_idle_to_desk_uses_the_last_published_wrists() {
        let bind = canonical_bip_bind();
        let (lib, mesh, pads) = keyboard(&bind);
        let rotation = Quat::from_rotation_y(std::f32::consts::PI);
        let agent = GpuAgent { rot: rotation.to_array(), scale: 0.946, ..Default::default() };
        let mut support = Support::default();
        let mut state = None;
        let mut history = WristHistory::default();
        let mut prior: Option<[Vec3; 2]> = None;
        for tick in -29..44 {
            let mut point = Vec3::new(-0.091, TOP, -0.395);
            point.y += HOVER * (1. - super::super::smoothstep(16., 25., tick as f32));
            let rich = NpcRichState {
                citizen_id: 8, interior_y: 0.,
                interaction: (tick >= 0).then_some(InteractionPose {
                    hand: Some(HandTarget {
                        action: HandAction::Press, left: true, point: point.to_array(),
                        normal: Vec3::Y.to_array(), up: Vec3::Y.to_array(),
                        radius_m: 0.012, weight: if tick == 0 { 0.01 } else { 1. },
                        object_id: 4 << 32,
                    }),
                    look_at: Some(point.to_array()), ..Default::default()
                }),
                ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 8, agent_index: 0, agent: &agent, rich: Some(&rich),
                region_origin: [0.; 2], dist_to_cam: 2., seated_wheel_local: None,
                seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
                wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            if tick >= 0 {
                // The first controlled clip lifts the hand before the keyboard
                // has any state. Both arms must start at the previous idle pose.
                for wrist in WRISTS {
                    pose.rotate_subtree(wrist - 2, Quat::from_rotation_x(-0.85));
                }
            }
            let dt = 1. / 60.;
            history.publish(&req, None, &mut pose, dt);
            support.step(&mut state, &req, &lib, &mesh, &bind, &mut pose, dt, true);
            let wrists = WRISTS.map(|j| rotation * (pose.pos[j] * agent.scale));
            if let Some(old) = prior {
                for (wrist, last) in wrists.into_iter().zip(old) {
                    assert!(wrist.distance(last) <= WRIST_SPEED / 60. + 0.001, "tick {tick}");
                }
            }
            prior = Some(wrists);
            assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
            if tick >= 25 {
                let tip = rotation * (skin(&pose, &bind, pads[0]) * agent.scale);
                assert!(tip.distance(point) < 0.002, "tick {tick}: {tip:?} vs {point:?}");
            }
        }
    }

    #[test]
    fn measured_index_pads_and_both_wrists_follow_a_keyboard_handoff() {
        let bind = canonical_bip_bind();
        let (lib, mesh, pads) = keyboard(&bind);
        let rotation = Quat::from_rotation_y(std::f32::consts::PI);
        let agent = GpuAgent { rot: rotation.to_array(), scale: 0.946, ..Default::default() };
        let mut support = Support::default();
        let mut state = None;
        let mut prior: Option<[Vec3; 2]> = None;
        for tick in 0..180 {
            let left = tick < 60;
            let phase = tick % 60;
            let mut point = Vec3::new(if left { -0.091 } else { 0.089 }, TOP, -0.424);
            point.y += HOVER * (1. - super::super::smoothstep(12., 24., phase as f32))
                + HOVER * super::super::smoothstep(42., 54., phase as f32);
            let mut target = HandTarget {
                point: point.to_array(),
                normal: Vec3::Y.to_array(),
                up: Vec3::Y.to_array(),
                left,
                radius_m: 0.012,
                weight: 1.,
                object_id: 4 << 32,
                action: HandAction::Press,
            };
            if tick == 179 {
                target.normal = Vec3::NEG_Z.to_array();
            }
            let input = InteractionPose {
                hand: (!(120..179).contains(&tick)).then_some(target),
                look_at: Some(if tick < 120 { point.to_array() } else { [0., 1.365, -0.737] }),
                ..Default::default()
            };
            let rich = NpcRichState {
                citizen_id: 8, interior_y: 0., interaction: Some(input), ..Default::default()
            };
            let req = LiveHeroRequest {
                citizen_key: 8, agent_index: 0, agent: &agent, rich: Some(&rich),
                region_origin: [0.; 2], dist_to_cam: 2., seated_wheel_local: None,
                seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
                wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
            };
            let mut pose = BipPose::bind(&bind);
            // A competing ambient free-arm gesture must not change the
            // other hand's support when the previous key is released.
            pose.rotate_subtree(J_R_HAND - 2, Quat::from_rotation_x(-0.7));
            support.step(&mut state, &req, &lib, &mesh, &bind, &mut pose,
                if tick == 0 { 0. } else { 1. / 60. }, true);
            if tick == 179 {
                assert!(state.is_none());
                break;
            }
            assert!(state.is_some());
            assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
            let wrists = WRISTS.map(|j| rotation * (pose.pos[j] * agent.scale));
            if let Some(last) = prior {
                for i in 0..2 {
                    assert!(wrists[i].distance(last[i]) <= WRIST_SPEED / 60. + 0.001);
                }
            }
            prior = Some(wrists);
            for i in 0..2 {
                let tip = rotation * (skin(&pose, &bind, pads[i]) * agent.scale);
                if tick < 120 && i == usize::from(!left) {
                    assert!(tip.distance(point) < 0.002, "tick {tick}: {tip:?} vs {point:?}");
                } else {
                    assert!((tip.y - TOP - HOVER).abs() < 0.002);
                }
            }
        }
    }
}
