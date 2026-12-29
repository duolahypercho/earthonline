//! A brief reply to a player wave while a generated resident owns a chair.
//! The standing wave is a loop with an extended arm. Replace just the
//! greeting arm in this case, retaining the seat, gaze and speech solves.
use super::{
    BipPose, J_R_CALF, J_R_CLAV, J_R_FARM, J_R_HAND, J_R_THIGH, J_R_UARM, J_L_THIGH,
    JOINT_PARENT, orient_hand_frame, reset_fingers_to_bind, smoothstep, solve_two_bone_ik,
};
use eo_sim::output::{HeldPropKind, ID_NONE, NpcActionCue, NpcActivityHint, NpcReactionKind,
    NpcRichState, SocialState};
use glam::{Quat, Vec3};

const ARM_JOINTS: usize = J_L_THIGH - J_R_CLAV;
const LOWERED: f32 = 1.58;
const RETURN_S: f32 = 0.24;

/// Parent-relative rotations, including fingers. Saving only one arm
/// lets it follow the moving chest without re-solving the chair or feet.
#[derive(Clone, Debug)]
struct Arm([Quat; ARM_JOINTS]);

impl Arm {
    fn read(pose: &BipPose) -> Self {
        Self(std::array::from_fn(|i| {
            let k = J_R_CLAV + i;
            let parent = JOINT_PARENT[k].unwrap();
            (pose.dq[parent].inverse() * pose.dq[k]).normalize()
        }))
    }

    fn write(&self, pose: &mut BipPose, bind: &[[f32; 3]], to: &Self, weight: f32) {
        for (i, &from) in self.0.iter().enumerate() {
            let k = J_R_CLAV + i;
            let parent = JOINT_PARENT[k].unwrap();
            let offset = Vec3::from(bind[k]) - Vec3::from(bind[parent]);
            pose.pos[k] = pose.pos[parent] + pose.dq[parent] * offset;
            pose.dq[k] = (pose.dq[parent] * from.slerp(to.0[i], weight)).normalize();
        }
    }
}

#[derive(Clone, Debug)]
struct Wave {
    from: Arm,
    start: f64,
    bearing: f32,
    release: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct SeatedGreeting {
    rest: Option<Arm>,
    wave: Option<Wave>,
}

fn eligible(rich: &NpcRichState) -> bool {
    rich.held_prop == HeldPropKind::None
        && rich.behavior.action_cue == NpcActionCue::None
        && matches!(rich.activity_hint, NpcActivityHint::SitCafe | NpcActivityHint::SitOffice)
        && rich.interaction.is_some_and(|i| {
            i.seat.is_some_and(|s| s.weight >= 0.98)
                && i.hand.is_none() && i.carry.is_none() && i.bag.is_none()
                && i.cart.is_none() && i.bed.is_none() && !i.paired_cups
                && i.hand_mass_kg == [0.; 2] && i.meal_bite == 0.
        })
}

fn bearing(rich: &NpcRichState, origin: Vec3, rotation: Quat, region: [f64; 2]) -> Option<f32> {
    let b = &rich.behavior;
    if rich.social_state != SocialState::Greeting || b.reaction != NpcReactionKind::WarmGreet
        || !matches!(rich.social_partner, ID_NONE | eo_sim::behavior::PLAYER_ACTOR_ID)
        || !(b.alert_weight > 0.) {
        return None;
    }
    let target = super::world_point(region, b.alert_target);
    let ray = rotation.inverse() * (target - origin);
    if !ray.is_finite() || ray.x.hypot(ray.z) < 0.15 {
        return None;
    }
    Some(ray.x.atan2(ray.z).clamp(-1.12, 1.12))
}

/// A newly visible resident may have no previous seated sample. Begin
/// near their thigh rather than sampling the standing wave's raised wrist.
fn cold_rest(pose: &BipPose, bind: &[[f32; 3]]) -> Arm {
    let mut rest = pose.clone();
    let thigh = rest.pos[J_R_THIGH];
    let leg = rest.pos[J_R_CALF] - thigh;
    let target = thigh + leg * 0.48 + Vec3::new(-0.035, 0.095, 0.);
    solve_two_bone_ik(&mut rest, J_R_UARM, J_R_FARM, J_R_HAND, target,
        Vec3::new(-0.55, -0.6, -0.55));
    reset_fingers_to_bind(&mut rest, Some(bind), true);
    orient_hand_frame(&mut rest, true, Vec3::Z, Vec3::NEG_Y);
    Arm::read(&rest)
}

fn raised(pose: &mut BipPose, bind: &[[f32; 3]], bearing: f32, age: f32) {
    let swing = (std::f32::consts::TAU * 2.0 * (age - 0.44)).sin()
        * smoothstep(0.32, 0.48, age) * (1. - smoothstep(0.95, 1.13, age));
    let toward = Quat::from_rotation_y(bearing) * Vec3::Z;
    let shoulder = pose.pos[J_R_UARM];
    let wrist = shoulder + Vec3::new(-0.095 + 0.026 * swing, 0.075, 0.17)
        + toward * 0.065;
    solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, wrist,
        Vec3::new(-0.38, -1., -0.12));
    reset_fingers_to_bind(pose, Some(bind), true);
    let fingers = Quat::from_axis_angle(toward, 0.18 * swing) * Vec3::Y;
    orient_hand_frame(pose, true, fingers, toward);
}

impl SeatedGreeting {
    /// Start a greeting at the arm pose the player actually saw on the previous frame.
    pub(super) fn remember_rest(&mut self, pose: &BipPose) {
        if self.wave.is_none() && self.rest.is_some() {
            self.rest = Some(Arm::read(pose));
        }
    }

    pub(super) fn apply(
        &mut self, pose: &mut BipPose, bind: &[[f32; 3]], rich: &NpcRichState,
        origin: Vec3, rotation: Quat, region: [f64; 2], time: f64,
    ) {
        if !eligible(rich) || !time.is_finite() {
            *self = Self::default();
            return;
        }
        let cue = bearing(rich, origin, rotation, region);
        if self.wave.is_none() {
            let Some(bearing) = cue else {
                self.rest = Some(Arm::read(pose));
                return;
            };
            self.wave = Some(Wave {
                from: self.rest.take().unwrap_or_else(|| cold_rest(pose, bind)),
                start: time, bearing, release: None,
            });
        }
        let wave = self.wave.as_mut().unwrap();
        let age = (time - wave.start).max(0.) as f32;
        if age >= LOWERED {
            // While the signal is held, keep the arm down. Do not restart
            // the wave or let the standing loop peek through between beats.
            if cue.is_none() {
                let release = *wave.release.get_or_insert(time);
                let blend = smoothstep(0., RETURN_S, (time - release) as f32);
                if blend >= 1. {
                    self.wave = None;
                    self.rest = Some(Arm::read(pose));
                    return;
                }
                let ordinary = Arm::read(pose);
                wave.from.write(pose, bind, &ordinary, blend);
            } else {
                wave.release = None;
                wave.from.write(pose, bind, &wave.from, 0.);
            }
            return;
        }
        let weight = smoothstep(0., 0.44, age) * (1. - smoothstep(1.05, LOWERED, age));
        // Start from the previously published arm, even if this frame's
        // base clip already has a fully extended elbow.
        wave.from.write(pose, bind, &wave.from, 0.);
        raised(pose, bind, wave.bearing, age);
        let goal = Arm::read(pose);
        wave.from.write(pose, bind, &goal, weight);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{J_R_FINGER2, hand_local_basis};
    use crate::npc_live_motion::canonical_bip_bind;
    use eo_sim::interaction::{HandTarget, InteractionPose, SeatTarget};

    const ORIGIN: Vec3 = Vec3::new(105.08, 0., -3.8);

    fn rotation() -> Quat {
        Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2)
    }

    fn guest() -> NpcRichState {
        let mut rich = NpcRichState {
            citizen_id: 547, walker_id: 1_073_742_371,
            activity_hint: NpcActivityHint::SitCafe,
            social_state: SocialState::Greeting, social_partner: ID_NONE,
            interaction: Some(InteractionPose {
                seat: Some(SeatTarget {
                    point: [105.08, 0.45, -3.8], yaw: -std::f32::consts::FRAC_PI_2,
                    weight: 1., ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        rich.behavior.reaction = NpcReactionKind::WarmGreet;
        rich.behavior.alert_target = [104., 1.62, -2.65];
        rich.behavior.alert_weight = 0.857;
        rich.behavior.is_speaking = true;
        rich
    }

    fn step(state: &mut SeatedGreeting, pose: &mut BipPose, bind: &[[f32; 3]],
            rich: &NpcRichState, time: f64) {
        state.apply(pose, bind, rich, ORIGIN, rotation(), [0., 0.], time);
    }

    #[test]
    fn generated_seated_greeting_rejoin8_has_one_bent_open_wave_and_returns() {
        // At yaw -π/2 the resident faces world -X, and local +X
        // points along world +Z. The recorded delta (-1.08, +1.15)
        // therefore becomes (+1.15, +1.08) in the horizontal rig plane.
        check_wave(-2.65, Vec3::new(1.15, 0., 1.08));
        check_wave(-4.95, Vec3::new(-1.15, 0., 1.08));
    }

    fn check_wave(player_z: f32, expected_local: Vec3) {
        let mut player = guest();
        player.behavior.alert_target[2] = player_z;
        let world_ray = (Vec3::from(player.behavior.alert_target) - ORIGIN).with_y(0.);
        let local_ray = rotation().inverse() * world_ray;
        assert!(local_ray.distance(expected_local) < 1e-5,
            "world ray {world_ray:?} turned into {local_ray:?}, expected {expected_local:?}");
        let bind = canonical_bip_bind();
        let mut base = BipPose::bind(&bind);
        for p in &mut base.pos { p.y -= 0.39; }
        let mut extended = base.clone();
        solve_two_bone_ik(&mut extended, J_R_UARM, J_R_FARM, J_R_HAND,
            base.pos[J_R_UARM] + Vec3::new(-0.025, 0.12, 0.53), Vec3::NEG_Y);
        for hz in [30, 60, 120] {
            let mut state = SeatedGreeting::default();
            let mut rich = player;
            let mut before = rich;
            before.social_state = SocialState::None;
            before.behavior.reaction = NpcReactionKind::None;
            step(&mut state, &mut base.clone(), &bind, &before, -1. / f64::from(hz));
            let mut last = base.pos[J_R_HAND];
            let mut low = f32::INFINITY;
            let mut high = f32::NEG_INFINITY;
            for tick in 0..=3*hz {
                let t = f64::from(tick) / f64::from(hz);
                if t >= 1.8 {
                    rich.social_state = SocialState::None;
                    rich.behavior.reaction = NpcReactionKind::None;
                }
                let mut pose = if t < 1.8 { extended.clone() } else { base.clone() };
                let original = pose.clone();
                step(&mut state, &mut pose, &bind, &rich, t);
                for k in 0..pose.pos.len() {
                    if !(J_R_CLAV..J_L_THIGH).contains(&k) {
                        assert_eq!(pose.pos[k], original.pos[k], "{hz} Hz tick {tick}: moved joint {k}");
                        assert_eq!(pose.dq[k], original.dq[k], "{hz} Hz tick {tick}: rotated joint {k}");
                    } else {
                        let parent = JOINT_PARENT[k].unwrap();
                        let length = Vec3::from(bind[k]).distance(Vec3::from(bind[parent]));
                        let actual = pose.pos[k].distance(pose.pos[parent]);
                        assert!((actual - length).abs() < 1e-5,
                            "{hz} Hz tick {tick}: bone {parent}→{k} length {actual}, expected {length}");
                    }
                }
                let wrist = pose.pos[J_R_HAND];
                let shoulder = pose.pos[J_R_UARM];
                let elbow = pose.pos[J_R_FARM];
                let speed = wrist.distance(last) * (hz as f32);
                assert!(speed < 3.5, "{hz} Hz tick {tick}: wrist speed {speed} m/s");
                last = wrist;
                if (0.48..=1.).contains(&t) {
                    let height = wrist.y - shoulder.y;
                    let reach = wrist.distance(shoulder);
                    let bend = (shoulder - elbow).angle_between(wrist - elbow);
                    assert!((height - 0.075).abs() < 0.001, "{hz} Hz tick {tick}: wrist height {height}");
                    assert!(reach < 0.32, "{hz} Hz tick {tick}: shoulder-to-wrist reach {reach}");
                    assert!(bend < 1.3, "{hz} Hz tick {tick}: elbow angle {bend} rad");
                    let (fingers, _, palm) = hand_local_basis(&pose, true);
                    let local_alignment = palm.dot(expected_local.normalize());
                    let world_alignment = (rotation() * palm).dot(world_ray.normalize());
                    assert!(fingers.y > 0.93 && local_alignment > 0.96 && world_alignment > 0.96,
                        "{hz} Hz tick {tick}, player z={player_z}: fingers {fingers:?}, palm {palm:?}, local dot {local_alignment}, world dot {world_alignment}");
                    let tip = pose.pos[J_R_FINGER2 + 2].y;
                    assert!(tip > wrist.y + 0.06, "{hz} Hz tick {tick}: fingertip {tip}, wrist {}", wrist.y);
                    low = low.min(wrist.x);
                    high = high.max(wrist.x);
                }
                if t >= 1.6 {
                    assert!(wrist.distance(base.pos[J_R_HAND]) < 0.0001,
                        "{hz} Hz tick {tick}: wrist {wrist:?} did not return to {:?}", base.pos[J_R_HAND]);
                }
            }
            assert!((0.04..0.06).contains(&(high-low)), "{hz} Hz: wrist sweep {} m", high - low);
            assert!(state.wave.is_none(), "{hz} Hz: wave still active at 3 s");
        }
    }

    #[test]
    fn generated_seated_greeting_yields_to_either_hand_and_to_authored_actions() {
        let bind = canonical_bip_bind();
        let mut state = SeatedGreeting::default();
        let mut rich = guest();
        let original = BipPose::bind(&bind);
        step(&mut state, &mut original.clone(), &bind, &rich, 0.);
        assert!(state.wave.is_some());
        for left in [true, false] {
            rich.interaction.as_mut().unwrap().hand = Some(HandTarget { left, weight: 1., ..Default::default() });
            let mut pose = original.clone();
            step(&mut state, &mut pose, &bind, &rich, 0.5);
            assert_eq!(pose.pos, original.pos);
            assert_eq!(pose.dq, original.dq);
            assert!(state.wave.is_none());
        }
        rich.interaction.as_mut().unwrap().hand = None;
        rich.behavior.action_cue = NpcActionCue::AudienceClap;
        step(&mut state, &mut original.clone(), &bind, &rich, 1.);
        assert!(state.wave.is_none());
        rich.behavior.action_cue = NpcActionCue::None;
        rich.social_partner = 8;
        step(&mut state, &mut original.clone(), &bind, &rich, 1.2);
        assert!(state.wave.is_none());
        rich.social_partner = ID_NONE;
        rich.activity_hint = NpcActivityHint::Idle;
        step(&mut state, &mut original.clone(), &bind, &rich, 1.4);
        assert!(state.wave.is_none());
    }
}
