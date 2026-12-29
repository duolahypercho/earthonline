//! A shopper pulling a cart faces its handle while moving backwards. Keep
//! the forward clip as the upper-body source and give the contact solver
//! a separate, distance-driven step cycle for the two legs.
use super::{BipPose, J_L_FOOT, J_R_FOOT, LEGS, LiveHeroRequest, Quat, Vec3, cart, solve_two_bone_ik};

const SUPPORT: f32 = 0.62;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ReverseWalk {
    last: Option<[f64; 2]>,
    phase: f32,
    pub(super) active: bool,
}

impl ReverseWalk {
    pub(super) fn step(
        &mut self,
        req: &LiveHeroRequest<'_>,
        pose: &mut BipPose,
        bind: &[[f32; 3]],
        dt: f32,
    ) -> Option<[bool; 2]> {
        let was_active = self.active;
        self.active = false;
        let Some(cart) = req.rich.and_then(|r| r.interaction)
            .filter(|p| cart::free_arms(*p))
            .and_then(|p| p.cart)
            .filter(|c| c.grip == 1. && c.yaw.is_finite() && c.point.into_iter().all(f32::is_finite))
        else {
            self.last = None;
            return None;
        };
        let a = req.agent;
        let root = [
            req.region_origin[0] + f64::from(a.pos[0]),
            req.region_origin[1] + f64::from(a.pos[2]),
        ];
        let last = self.last.replace(root)?;
        if !cart.reversing || !(0.04..=1.2).contains(&a.speed)
            || !(0.5..=2.).contains(&a.scale) || !(0.0..=0.1).contains(&dt)
            || dt == 0. || bind.len() < super::LIVE_POSE_JOINTS
        {
            return None;
        }
        let (x, z) = ((root[0] - last[0]) as f32, (root[1] - last[1]) as f32);
        let (s, c) = cart.yaw.sin_cos();
        let backwards = -(x * s + z * c);
        if !(0.0001..=0.12).contains(&backwards) || (x * c - z * s).abs() > backwards * 0.5 {
            return None;
        }
        // Follow the measured displacement, never a guessed signed speed.
        // Keep the original monotonic animation clock and clip selection.
        let height = (bind[super::super::J_HEAD][1] + 0.16).clamp(1.30, 2.10);
        let stride = crate::gait::stride(f64::from(a.speed), f64::from(height * a.scale)) as f32;
        if !stride.is_finite() || stride <= 0. {
            return None;
        }
        if !was_active {
            // Begin in double support with the nearer trailing foot back.
            self.phase = if pose.pos[J_L_FOOT].z < pose.pos[J_R_FOOT].z { 0.05 } else { 0.55 };
        }
        self.phase = (self.phase + backwards / stride).rem_euclid(1.);
        self.active = true;
        let span = (stride / a.scale * SUPPORT).min(0.48);
        let blend = super::super::smoothstep(0.04, 0.24, a.speed);
        let mut stance = [false; 2];
        for (i, (hip, knee, foot, side)) in LEGS.into_iter().enumerate() {
            let p = (self.phase + 0.5 * i as f32).rem_euclid(1.);
            let (z, lift, pitch) = cycle(p, span);
            stance[i] = p < SUPPORT;
            let target = Vec3::from(bind[foot]) + Vec3::new(0., lift, z);
            let target = pose.pos[foot].lerp(target, blend);
            solve_two_bone_ik(pose, hip, knee, foot, target, Vec3::new(0.12 * side, 0., 1.));
            let shoe = pose.dq[foot].slerp(Quat::from_rotation_x(pitch), blend);
            pose.rotate_subtree(foot, shoe * pose.dq[foot].inverse());
        }
        // At very low speed the existing standing solver owns both feet.
        (a.speed >= 0.14).then_some(stance)
    }
}

fn cycle(p: f32, span: f32) -> (f32, f32, f32) {
    if p < SUPPORT {
        let t = p / SUPPORT;
        // A backward step lands toes first. As the root retreats the
        // planted ankle moves forward relative to the hips.
        let pitch = 0.10 * (1. - super::super::smoothstep(0., 0.18, t));
        (span * (t - 0.5), 0., pitch)
    } else {
        let t = (p - SUPPORT) / (1. - SUPPORT);
        let reach = super::super::smoothstep(0., 1., t);
        let lift = 0.060 * (std::f32::consts::PI * t).sin();
        let pitch = 0.10 * super::super::smoothstep(0.65, 1., t);
        (span * (0.5 - reach), lift, pitch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuAgent;
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
    use eo_sim::interaction::{CartTarget, InteractionPose};
    use eo_sim::output::NpcRichState;

    fn step(
        state: &mut ReverseWalk,
        pose: &mut BipPose,
        bind: &[[f32; 3]],
        yaw: f32,
        distance: f32,
        grip: f32,
        reversing: bool,
    ) -> Option<[bool; 2]> {
        let rot = Quat::from_rotation_y(yaw);
        let pos = rot * Vec3::Z * distance;
        let actor = GpuAgent {
            pos: pos.to_array(), rot: rot.to_array(), speed: 0.44, scale: 1.,
            ..Default::default()
        };
        let rich = NpcRichState {
            interaction: Some(InteractionPose {
                cart: Some(CartTarget {
                    point: (pos + rot * Vec3::Z * 0.44 + Vec3::Y * 0.96).to_array(),
                    grip, reversing, yaw,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let req = LiveHeroRequest {
            citizen_key: 8, agent_index: 0, agent: &actor, rich: Some(&rich),
            region_origin: [0.; 2], dist_to_cam: 1., seated_wheel_local: None,
            seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
            wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
        };
        state.step(&req, pose, bind, 1. / 60.)
    }

    #[test]
    fn reverse_walk_requires_locked_backwards_motion() {
        let bind = canonical_bip_bind();
        let mut pose = BipPose::bind(&bind);
        let mut state = ReverseWalk::default();
        let yaw = -0.166;
        for (distance, grip, reversing) in [
            (0., 1., true), (0., 1., true), (0.01, 1., true),
            (0., 1., false), (-0.01, 0.9, true), (-0.02, 1., true),
        ] {
            assert_eq!(step(&mut state, &mut pose, &bind, yaw, distance, grip, reversing), None);
            assert_eq!(pose.pos, BipPose::bind(&bind).pos);
        }
        assert!(step(&mut state, &mut pose, &bind, yaw, -0.03, 1., true).is_some());
        assert_eq!(step(&mut state, &mut pose, &bind, yaw, -0.04, 0., true), None);
        assert!(!state.active);
    }

    #[test]
    fn reverse_walk_alternates_support_without_changing_the_hands() {
        let bind = canonical_bip_bind();
        for yaw in [-0.166, -std::f32::consts::PI] {
            let mut state = ReverseWalk::default();
            let mut swings = [false; 2];
            let mut last = [false; 2];
            let mut ankles = [0.; 2];
            for tick in 0..176 {
                let mut pose = BipPose::bind(&bind);
                let source = pose.clone();
                let distance = -0.44 * tick as f32 / 60.;
                let contact = step(&mut state, &mut pose, &bind, yaw, distance, 1., true);
                if tick == 0 { continue; }
                let contact = contact.unwrap();
                assert!(contact[0] || contact[1]);
                assert!(max_bone_length_drift_mm(&pose, &bind) < 0.05);
                assert_eq!(pose.pos[..LEGS[0].0], source.pos[..LEGS[0].0]);
                for (i, (_, _, foot, _)) in LEGS.into_iter().enumerate() {
                    if contact[i] && last[i] {
                        assert!(pose.pos[foot].z > ankles[i]);
                    }
                    if !contact[i] && pose.pos[foot].y > bind[foot][1] + 0.025 {
                        swings[i] = true;
                    }
                    ankles[i] = pose.pos[foot].z;
                }
                last = contact;
            }
            assert_eq!(swings, [true; 2]);
        }
    }
}
