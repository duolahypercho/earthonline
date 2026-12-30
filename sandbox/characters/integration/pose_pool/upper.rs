// SPDX-License-Identifier: Apache-2.0
//! A second registered motion clock for a fitted character's upper body.
use super::{BipPose, J_L_THIGH, J_SPINE, LivePosePool, mask_upper_body};
use crate::motion::MotionMeta;

/// A sample in the actor's own packed animation library. Resolve again
/// when the clock advances. No separate character or bind pose is needed.
#[derive(Clone, Copy, Debug)]
pub struct UpperMotion {
    pub(super) slot: usize,
    pub(super) phase: f32,
    weight: f32,
    release_s: Option<f32>,
    greeting: Option<Greeting>,
}

#[derive(Clone, Copy, Debug)]
struct Greeting {
    enabled: bool,
    cycle: f32,
    walk: Option<(f32, f32, Option<f32>)>,
    aim: Option<PartnerAim>,
}

#[derive(Clone, Copy, Debug)]
struct PartnerAim {
    yaw: f32,
    strength: f32,
}

impl UpperMotion {
    /// Cycle offset is in turns. One-shot transitions clamp instead of looping.
    pub fn sample(
        motion: &MotionMeta,
        [slot, index]: [usize; 2],
        seconds: f64,
        offset: f64,
        weight: f32,
    ) -> Option<Self> {
        if !motion.styled()
            || !seconds.is_finite()
            || !offset.is_finite()
            || !(0. ..=1.).contains(&weight)
        {
            return None;
        }
        let progress = |duration: f32| {
            let u = seconds / f64::from(duration) + offset;
            (duration > 0. && u.is_finite()).then_some(u)
        };
        let mut greeting = None;
        let phase = if slot == 0 {
            motion.walk_anim(index, progress(motion.styles.get(index)?.seconds)?)
        } else {
            let clip = motion.loops.get(slot)?.get(index)?;
            let u = progress(clip.seconds)?;
            if clip.family == crate::motion::Family::Wave {
                greeting = Some(Greeting {
                    enabled: false,
                    cycle: u.rem_euclid(1.) as f32,
                    walk: None,
                    aim: None,
                });
            }
            if clip.family.is_transition() {
                motion.clip_phase_clamped(slot, index, u)
            } else {
                motion.clip_phase(slot, index, u)
            }
        };
        Some(Self {
            slot,
            phase,
            weight,
            release_s: None,
            greeting,
        })
    }

    /// When a fade must finish at a known time, leave enough angular
    /// range to rejoin the moving base by its last sample.
    pub fn release_in(mut self, seconds: f32) -> Self {
        self.release_s = seconds.is_finite().then_some(seconds.max(0.));
        self
    }

    pub fn phase(self) -> f32 {
        self.phase
    }

    pub(super) fn follows_stairs(self) -> bool {
        self.slot == 0 || self.greeting.is_some_and(|g| g.enabled)
    }

    pub(super) fn separate_wave(self, gait: bool) -> bool {
        self.weight > 0. && self.greeting.is_some_and(|g| g.enabled && (gait || g.walk.is_some()))
    }

    /// A fitted wave takes the right arm. A generic upper take, including
    /// any independent walk underneath a greeting, uses both arms.
    pub(super) fn free_arm_mask(self) -> [f32; 2] {
        let remaining = |w| 1. - super::smoothstep(0., 1., w);
        if self.separate_wave(true) {
            let base = self.walk_under_wave().map_or(1., |m| remaining(m.weight));
            [base, base * remaining(self.weight)]
        } else {
            [remaining(self.weight); 2]
        }
    }

    /// A standalone greeting replaces the right arm after the gait
    /// solve. A directed greeting, or one over a second walk, also
    /// has a torso or attention target of its own.
    pub(super) fn arm_only(self, gait: bool, partner: bool) -> bool {
        !partner && self.separate_wave(gait) && self.walk_under_wave().is_none()
    }

    pub(super) fn walk_under_wave(self) -> Option<Self> {
        let (phase, weight, release_s) = self.greeting?.walk?;
        Some(Self { slot: 0, phase, weight, release_s, greeting: None })
    }

    pub(super) fn apply_over_walk(
        self,
        pose: &mut BipPose,
        upper: &BipPose,
        bind: &[[f32; 3]],
        previous: Option<&BipPose>,
        dt: f32,
    ) {
        use super::{J_R_CLAV, JOINT_PARENT};

        let mut raised = pose.clone();
        self.apply(&mut raised, upper, bind, previous, dt);
        // The angular limiter can reconstruct the entire torso during a
        // turn. Attach only its right arm to the current walking chest.
        let parent = JOINT_PARENT[J_R_CLAV].unwrap();
        let align = (pose.dq[parent] * raised.dq[parent].inverse()).normalize();
        let anchor = pose.pos[J_R_CLAV];
        for j in J_R_CLAV..J_L_THIGH {
            pose.pos[j] = anchor + align * (raised.pos[j] - raised.pos[J_R_CLAV]);
            pose.dq[j] = (align * raised.dq[j]).normalize();
        }
    }

    /// Give a stopped greeting a small trunk response. The raising arm
    /// leads the turn and the opposite shoulder is free to swing back.
    /// Preserve the current gaze and the entire lower-body solve.
    pub(super) fn attend(self,p:&mut BipPose,speed:f32) {
        use super::{J_L_UARM,J_L_FARM,J_NECK,J_R_HAND,J_R_UARM,J_SPINE2,smoothstep};
        use glam::Quat;
        let Some(g)=self.greeting.filter(|g|g.enabled) else {return};
        let Some(PartnerAim { yaw: turn, strength }) = g.aim else { return };
        let idle=1.-smoothstep(0.08,0.64,speed);
        if idle<=0. || self.weight<=0. {return}
        let amount = idle * self.weight * strength;
        let early=amount*(2.-amount);
        // As the raised forearm sweeps inward, release some of the
        // lateral counterbalance. The head follows its own target.
        let hand=p.pos[J_R_HAND]-p.pos[J_R_UARM];
        let open=smoothstep(0.055,0.335,-hand.x);
        let phase=std::f32::consts::TAU*g.cycle;
        let beat=4.*phase+0.32*phase.sin()-0.11*(2.*phase).sin();
        let reach=(phase*2.-0.44).sin();
        let twist=early*(0.061+0.129*turn+0.036*(1.-open)+0.018*reach);
        let pitch=early*(0.027+0.012*reach)+0.021*(early-amount);
        let roll=-amount*(0.009+0.016*open);
        let spine=Quat::from_rotation_x(pitch)*Quat::from_rotation_z(roll);
        let chest=Quat::from_rotation_y(twist);
        p.rotate_subtree(J_SPINE,spine);
        p.rotate_subtree(J_SPINE2,chest);
        // Keep the original palm axis in the listener's frame. When
        // the upper body inclines the arm must not reach out farther
        // with it. The wrist finishes turning after the elbow.
        let counter=(chest*spine).inverse();
        p.rotate_subtree(J_NECK,counter);
        p.rotate_subtree(J_R_UARM,Quat::from_rotation_x(0.037*amount)*counter);
        p.rotate_subtree(super::J_R_FARM,Quat::from_rotation_x(
            amount*(-0.123+0.063*(beat-0.31).sin())));
        p.rotate_subtree(J_R_HAND,Quat::from_rotation_x(
            amount*(-0.024+0.103*(beat-0.94).sin())));
        // A relaxed arm yields to the weight shift and follows the
        // chest, instead of tracking each stroke of the raised wrist.
        let trail=(2.*phase-0.94).sin();
        p.rotate_subtree(J_L_UARM,Quat::from_rotation_z(0.038*early)
            *Quat::from_rotation_x(amount*(0.041+0.055*trail)));
        p.rotate_subtree(J_L_FARM,Quat::from_rotation_x(amount*(-0.065-0.035*reach)));
    }

    pub(super) fn aim_at(
        &mut self,
        yaw: &mut f32,
        partner: Option<(glam::Vec3, f32)>,
        dt: f32,
    ) {
        let Some(active) = self.greeting.as_mut().filter(|g| g.enabled)
            .and_then(|g| g.aim.as_mut()) else {
            *yaw = 0.;
            return;
        };
        let target = partner.filter(|(v, focus)| v.is_finite() && focus.is_finite())
            .map_or(0., |(v, focus)| {
                // A partner can leave the field of view, pass directly
                // behind the actor or briefly share the same mark.
                let r = v.x.hypot(v.z);
                let interest = super::smoothstep(0., 0.24, focus)
                    * super::smoothstep(0.10, 0.45, r)
                    * super::smoothstep(-0.55, 0., v.z / r.max(0.001));
                interest * (v.x.atan2(v.z) - 0.055).clamp(-0.82, 0.91)
            });
        if (0.0001..=0.1).contains(&dt) {
            let turn = (target - *yaw) * (1. - (-16. * dt).exp());
            *yaw += turn.clamp(-3.1 * dt, 3.1 * dt);
        } else {
            *yaw = 0.;
        }
        active.yaw = *yaw;
    }

    // sample_baked_slot uses the fractional frame in the whole slot.
    // Each loop has one extra closing sample, so the span is frames,
    // matching i / (n - 1) in the registered edit.
    pub(super) fn base_wave_cycle(m: &MotionMeta, slot: usize, phase: f32) -> Option<f32> {
        if slot == 0 || !(0. ..1.).contains(&phase) {
            return None;
        }
        let total = *m.slot_frames.get(slot)?;
        let frame = super::fract_f32(phase) * total as f32;
        let clip = m.loops[slot].iter().find(|c| {
            c.family == crate::motion::Family::Wave && c.role == "wave"
                && c.frames > 0 && c.first.saturating_add(c.frames) < total
                && (0. ..=c.frames as f32).contains(&(frame - c.first as f32))
        })?;
        Some((frame - clip.first as f32) / clip.frames as f32)
    }

    pub(super) fn fit_base_wave(arm: &mut BipPose, bind: &[[f32; 3]], cycle: f32) {
        use glam::Quat;

        // The baked elbow already plays four even strokes. Add a small
        // delayed motion in the fitted palm frame around the wrist only.
        let beat = std::f32::consts::TAU * 4. * cycle;
        let (_, across, normal) = super::hand_local_basis(arm, true);
        let lag = Quat::from_axis_angle(normal, 0.09 * (beat - 0.46).sin());
        let give = Quat::from_axis_angle(across, 0.05 + 0.045 * (beat - 0.86).sin());
        arm.rotate_subtree(super::J_R_HAND, lag * give);
        Self::wave_fingers(arm, bind, beat, true);
    }

    // A wave over a moving chest needs its own elbow bend. Keep the
    // registered clavicle and shoulder frame, the fitted arm lengths,
    // and the four beats of the registered Wave cycle.
    fn raise_hand(arm: &mut BipPose, bind: &[[f32; 3]], cycle: f32, yaw: Option<f32>) {
        use super::{J_R_FARM, J_R_HAND, J_R_UARM, orient_hand_frame};
        use glam::{Quat, Vec3};

        // Ease the four strokes by slightly different amounts. Both
        // the reach and its velocity meet at the clip boundary.
        let turn = cycle * std::f32::consts::TAU;
        let beat = turn * 4. + 0.32 * turn.sin() - 0.11 * (2. * turn).sin();
        let swing = (0.37 + 0.045 * (turn - 0.83).cos()) * beat.sin();
        let shoulder = arm.pos[J_R_UARM];
        let upper = shoulder.distance(arm.pos[J_R_FARM]);
        let lower = arm.pos[J_R_FARM].distance(arm.pos[J_R_HAND]);
        // When addressing a partner, carry the elbow in front of the
        // shoulder. A forward lean of the forearm leaves room between
        // the face and the returning hand. Keep the unaimed clip intact.
        let pole = if yaw.is_some() {
            Vec3::new(-0.482-0.045*(beat+0.35).sin(),
                0.012+0.061*(beat+0.30).cos(),0.88).normalize()
        } else {
            Vec3::new(-0.63, 0.025 + 0.045 * beat.cos(), 0.78).normalize()
        };
        let forearm = if let Some(turn) = yaw {
            Quat::from_rotation_y(0.78 * turn) * Quat::from_rotation_z(swing - 0.012)
                * Vec3::new(0., 0.966, 0.261+0.025*(beat-0.24).cos()).normalize()
        } else {
            let reach=0.047+0.046*(beat-0.24).cos();
            Quat::from_rotation_z(swing - 0.05) * Vec3::new(0., 1., reach).normalize()
        };
        let target = shoulder + upper * pole + lower * forearm;
        crate::npc_live_motion::solve_arm_ik_aligned(
            arm, J_R_UARM, J_R_FARM, J_R_HAND, target, pole,
        );
        // The wrist follows the forearm with a small delay. Open the
        // fingers around the fitted hand, keeping the thumb separate.
        let angle = swing + 0.18 * (beat - 0.46).sin();
        let mut fingers = Quat::from_rotation_z(angle) *
            Vec3::new(0., 1., if yaw.is_some() {
                -0.050+0.079*(beat-0.86).sin()
            } else {
                // Keep the palm presented when the moving torso pitches
                // forward. Finish the stroke after the elbow changes direction.
                -0.106+0.091*(beat-0.90).sin()
            });
        let mut normal = Vec3::new(0.11, 0., 1.);
        if let Some(turn) = yaw {
            // Carry the arc with the shoulder. The remaining twist is
            // shared across the forearm and wrist by orient_hand_frame.
            fingers = Quat::from_rotation_y(0.78 * turn) * fingers;
            normal = Quat::from_rotation_y(0.84 * turn) * normal;
        }
        orient_hand_frame(arm, true, fingers, normal);
        if let Some(turn) = yaw {
            arm.rotate_subtree(J_R_UARM, Quat::from_rotation_y(0.16 * turn));
        }
        Self::wave_fingers(arm, bind, beat, yaw.is_some());
    }

    fn wave_fingers(arm: &mut BipPose, bind: &[[f32; 3]], beat: f32, articulate: bool) {
        use super::apply_grip_fingers;
        use glam::{Quat, Vec3};

        let curl = if articulate {
            0.065 + 0.038 * (beat - 0.83).cos()
        } else {
            0.044 + 0.030 * (beat - 0.91).cos()
        };
        apply_grip_fingers(arm, Some(bind), true, curl, false);
        if articulate {
            // A relaxed open hand has a little more give on the outer
            // fingers. Let the shared bend arrive just after the wrist.
            let (forward,across,normal)=super::hand_local_basis(arm,true);
            let axis=forward.cross(normal).normalize_or(across);
            for (i,bend) in [-0.012_f32,0.003,0.055,0.077].into_iter().enumerate() {
                let root=super::J_R_FINGER0+3*(i+1);
                let pulse=0.86+0.38*(beat-0.89-0.12*i as f32).cos();
                for (joint,weight) in [(root,0.70),(root+1,1.),(root+2,0.45)] {
                    arm.rotate_subtree(joint,Quat::from_axis_angle(axis,bend*weight*pulse));
                }
            }
        }
        // Relax the spread of the rest hand toward its middle finger.
        let middle = super::J_R_FINGER0 + 6;
        let center = (arm.pos[middle + 1] - arm.pos[middle]).normalize_or(Vec3::Y);
        for j in [middle - 3, middle + 3, middle + 6] {
            let ray = (arm.pos[j + 1] - arm.pos[j]).normalize_or(center);
            let together = Quat::from_rotation_arc(ray, center);
            arm.rotate_subtree(j, Quat::IDENTITY.slerp(together, 0.32));
        }
    }

    pub(super) fn apply(
        self,
        pose: &mut BipPose,
        upper: &BipPose,
        bind: &[[f32; 3]],
        previous: Option<&BipPose>,
        dt: f32,
    ) {
        self.mix(pose, upper, bind, |mixed, base| {
            crate::npc_live_motion::limit_upper_layer(
                mixed,
                previous,
                bind,
                dt,
                base,
                self.release_s,
            )
        });
    }

    fn mix(
        self,
        pose: &mut BipPose,
        upper: &BipPose,
        bind: &[[f32; 3]],
        limit: impl FnOnce(&mut BipPose, &BipPose),
    ) {
        if self.weight == 0. {
            return;
        }
        let mut mixed = pose.clone();
        if let Some(greeting) = self.greeting.filter(|g| g.enabled) {
            // Start with the registered arm in the actual walking frame.
            // A fade must return to the same gait, including its spine lean.
            let mut mask = super::mask_right_arm();
            mask[super::J_SPINE2] = 0.;
            let mut raised = pose.clone();
            raised.blend_masked(upper, bind, &mask, 0.);
            // Aimed and free waves also differ at zero yaw. Interpolate
            // the complete right-arm pose before the existing rate limiter.
            if let Some(aim) = greeting.aim.filter(|a| a.strength < 1.) {
                let mut directed = raised.clone();
                Self::raise_hand(&mut raised, bind, greeting.cycle, None);
                Self::raise_hand(&mut directed, bind, greeting.cycle, Some(aim.yaw));
                raised.blend_masked(&directed, bind, &mask.map(|w| w * aim.strength), 0.);
            } else {
                Self::raise_hand(&mut raised, bind, greeting.cycle, greeting.aim.map(|a| a.yaw));
            }
            mixed.blend_masked(&raised, bind, &mask.map(|w| w * self.weight), 0.);
        } else {
            let weights = mask_upper_body().map(|w| self.weight * w);
            mixed.blend_masked(upper, bind, &weights, 0.);
        }
        limit(&mut mixed, pose);
        // FK reconstructs every chain. Keep the controller's measured
        // pelvis, ankle levers, leg rotations and root travel bit-exact.
        let range = J_SPINE..J_L_THIGH;
        pose.pos[range.clone()].copy_from_slice(&mixed.pos[range.clone()]);
        pose.dq[range.clone()].copy_from_slice(&mixed.dq[range]);
    }
}

impl LivePosePool {
    /// Fit the registered Wave over this tick's walking arm swing.
    /// A zero-weight greeting leaves that swing unchanged.
    pub fn set_upper_wave(&mut self, key: u64, mut layer: UpperMotion) -> bool {
        let Some(greeting) = &mut layer.greeting else { return false };
        if layer.weight <= 0. {
            return false;
        }
        greeting.enabled = true;
        greeting.walk = self.upper_motion.get(&key)
            .filter(|m| m.slot == 0)
            .map(|m| (m.phase, m.weight, m.release_s));
        self.upper_motion.insert(key, layer);
        true
    }

    /// Direct this tick's fitted wave toward the active listening partner.
    /// A gaze target alone never redirects the arm.
    pub fn greet_partner(&mut self, key: u64) {
        self.greet_partner_weighted(key, 1.);
    }

    /// Steer only a queued fitted wave. A zero look leaves the ordinary
    /// wave intact, including its hand shape and independent layer weight.
    pub fn greet_partner_weighted(&mut self, key: u64, strength: f32) {
        if let Some(greeting) = self.upper_motion.get_mut(&key)
            .and_then(|layer| layer.greeting.as_mut()).filter(|g| g.enabled)
        {
            greeting.aim = (strength > 0. && strength <= 1.)
                .then_some(PartnerAim { yaw: 0., strength });
        }
    }

    /// Queue a citizen's sample for one evaluation. Resubmit each tick, even
    /// when paused. A skipped citizen never inherits a stale library phase.
    pub fn set_upper_motion(&mut self, citizen_key: u64, sample: Option<UpperMotion>) {
        if let Some(layer) = sample.filter(|s| s.weight > 0.) {
            self.upper_motion.insert(citizen_key, layer);
        } else {
            self.upper_motion.remove(&citizen_key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose_pool::{J_L_FARM, J_L_FOOT, J_R_FOOT};
    use glam::{Quat, Vec3};

    #[test]
    fn base_wave_uses_only_the_registered_span_in_a_packed_slot() {
        use crate::motion::{Family, LoopMeta};
        let mut m = MotionMeta::default();
        m.slot_frames[3] = 256;
        m.loops[3].push(LoopMeta {
            role: "idle".into(), frames: 63, ..Default::default()
        });
        m.loops[3].push(LoopMeta {
            family: Family::Wave, role: "wave".into(), first: 64, frames: 60,
            ..Default::default()
        });
        let sample = |p| UpperMotion::base_wave_cycle(&m, 3, p);
        assert_eq!(sample(m.clip_phase(3, 0, 0.5)), None);
        assert_eq!(sample(m.clip_phase(3, 1, 0.5)), Some(0.5));
        assert_eq!(sample(64. / 256.), Some(0.));
        assert_eq!(sample(124. / 256.), Some(1.));
        assert_eq!(sample(125. / 256.), None);
        assert_eq!(sample(f32::NAN), None);
        m.loops[3][1].family = Family::Idle;
        assert_eq!(UpperMotion::base_wave_cycle(&m, 3, 0.375), None);
    }

    #[test]
    fn base_wave_moves_the_wrist_and_fingers_without_reposing_the_arm() {
        use crate::pose_pool::{J_R_HAND, J_R_FINGER1};
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let sample = |cycle| {
            let mut p = base.clone();
            UpperMotion::fit_base_wave(&mut p, &bind, cycle);
            assert_eq!(p.pos[..=J_R_HAND], base.pos[..=J_R_HAND]);
            assert_eq!(p.dq[..J_R_HAND], base.dq[..J_R_HAND]);
            assert_eq!(p.pos[J_L_THIGH..], base.pos[J_L_THIGH..]);
            assert_eq!(p.dq[J_L_THIGH..], base.dq[J_L_THIGH..]);
            p
        };
        let local = |p: &BipPose| p.dq[J_R_FINGER1].inverse() * p.dq[J_R_FINGER1 + 1];
        let a = sample(0.);
        let b = sample(0.125);
        assert!(a.dq[J_R_HAND].angle_between(b.dq[J_R_HAND]) > 0.05);
        assert!(local(&a).angle_between(local(&b)) > 0.02);
        let end = sample(1.);
        for j in J_R_HAND..J_L_THIGH {
            assert!(a.pos[j].distance(end.pos[j]) < 1e-5);
            assert!(a.dq[j].dot(end.dq[j]).abs() > 0.99999);
        }
    }

    #[test]
    fn attending_a_stopped_wave_preserves_gaze_and_support() {
        use super::super::{J_HEAD,J_SPINE2};
        let bind=crate::npc_live_motion::canonical_bip_bind();
        let base=BipPose::bind(&bind);
        let mut layer=UpperMotion {
            slot:3,phase:0.3,weight:0.82,release_s:None,
            greeting:Some(Greeting {enabled:true,cycle:0.23,walk:None,aim:Some(PartnerAim { yaw: 0.25, strength: 1. })})
        };
        let mut p=base.clone();
        layer.attend(&mut p,1.3);
        assert_eq!(base.pos,p.pos);
        layer.attend(&mut p,0.);
        assert_eq!(p.pos[0],base.pos[0]);
        assert_eq!(p.pos[J_L_THIGH..],base.pos[J_L_THIGH..]);
        assert_eq!(p.dq[J_L_THIGH..],base.dq[J_L_THIGH..]);
        assert!(p.dq[J_HEAD].dot(base.dq[J_HEAD]).abs()>0.999999);
        assert!(p.dq[J_SPINE2].angle_between(base.dq[J_SPINE2])>0.04);
        let mut release=base.clone();
        layer.weight=0.;
        layer.attend(&mut release,0.);
        assert_eq!(release.pos,base.pos);
        assert_eq!(release.dq,base.dq);
    }

    #[test]
    fn recorded_aim_scales_a_stopped_response_without_claiming_a_hand() {
        use crate::pose_pool::{J_HEAD, J_SPINE2};
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let mut pool = LivePosePool::new(1);
        let wave = UpperMotion {
            slot: 3, phase: 0., weight: 0.82, release_s: None,
            greeting: Some(Greeting { enabled: false, cycle: 0.23, walk: None, aim: None }),
        };
        pool.set_upper_motion(9, Some(wave));
        pool.greet_partner_weighted(9, 1.);
        assert!(pool.upper_motion[&9].greeting.unwrap().aim.is_none());
        assert!(pool.set_upper_wave(9, wave));
        let free = pool.upper_motion[&9].free_arm_mask();
        let mut measure = |strength| {
            pool.greet_partner_weighted(9, strength);
            let layer = pool.upper_motion[&9];
            assert_eq!(layer.free_arm_mask(), free);
            let mut pose = base.clone();
            layer.attend(&mut pose, 0.);
            assert_eq!(pose.pos[J_L_THIGH..], base.pos[J_L_THIGH..]);
            assert!(pose.dq[J_HEAD].dot(base.dq[J_HEAD]).abs() > 0.99999);
            pose.dq[J_SPINE2].angle_between(base.dq[J_SPINE2])
        };
        let full = measure(1.);
        let soft = measure(0.25);
        assert!(full > soft && soft > 0.);
        assert_eq!(measure(0.), 0.);
    }

    #[test]
    fn only_an_independent_greeting_yields_the_whole_walk_history() {
        let mut sample = UpperMotion {
            slot: 3, phase: 0.2, weight: 0.75, release_s: None,
            greeting: Some(Greeting { enabled: true, cycle: 0.2, walk: None, aim: None }),
        };
        assert!(sample.arm_only(true, false));
        assert!(!sample.arm_only(true, true));
        assert!(!sample.arm_only(false, false));
        let [left, right] = sample.free_arm_mask();
        assert_eq!(left, 1.);
        assert!(right > 0. && right < 1.);
        sample.greeting.as_mut().unwrap().walk = Some((0.4, 0.7, None));
        assert!(!sample.arm_only(true, false));
        sample.greeting = None;
        assert!(!sample.arm_only(true, false));
    }

    #[test]
    fn fitted_wave_wraps_without_moving_the_support_or_free_hand() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut base = BipPose::bind(&bind);
        base.pos[J_L_FOOT].y += 0.017;
        let sample = |cycle| {
            let mut pose = base.clone();
            UpperMotion {
                slot: 3,
                phase: 0.,
                weight: 1.,
                release_s: None,
                greeting: Some(Greeting { enabled: true, cycle, walk: None, aim: None }),
            }.mix(&mut pose, &base, &bind, |_, _| {});
            assert_eq!(pose.pos[J_L_THIGH..], base.pos[J_L_THIGH..]);
            assert_eq!(pose.dq[J_L_THIGH..], base.dq[J_L_THIGH..]);
            assert!(pose.pos[super::super::J_L_HAND].distance(base.pos[super::super::J_L_HAND]) < 1e-5);
            pose.pos[super::super::J_R_HAND]
        };
        let start = sample(0.);
        assert!(start.distance(sample(1.)) < 1e-5);
        assert!(start.distance(sample(0.0625)) > 0.04);
    }

    #[test]
    fn fitted_wave_keeps_both_clocks_and_leaves_the_base_at_zero_weight() {
        let mut pool = LivePosePool::new(1);
        let walk = UpperMotion {
            slot: 0, phase: 0.37, weight: 0.86, release_s: Some(0.24), greeting: None,
        };
        let wave = UpperMotion {
            slot: 3, phase: 0.15, weight: 0.92, release_s: Some(0.12),
            greeting: Some(Greeting { enabled: false, cycle: 0.44, walk: None, aim: None }),
        };
        assert!(!wave.separate_wave(true));
        pool.set_upper_motion(9, Some(walk));
        assert!(pool.set_upper_wave(9, wave));
        let layered = pool.upper_motion[&9];
        assert!(layered.separate_wave(false));
        assert_eq!((layered.phase, layered.release_s), (wave.phase, wave.release_s));
        let base = layered.walk_under_wave().unwrap();
        assert_eq!((base.phase, base.weight, base.release_s), (walk.phase, walk.weight, walk.release_s));
        pool.set_upper_motion(9, Some(walk));
        assert!(!pool.set_upper_wave(9, UpperMotion { weight: 0., ..wave }));
        assert_eq!(pool.upper_motion[&9].slot, 0);
        assert!(pool.set_upper_wave(10, wave));
        assert!(pool.upper_motion[&10].separate_wave(true));
        assert!(!pool.upper_motion[&10].separate_wave(false));
        assert!(pool.upper_motion[&10].walk_under_wave().is_none());
        let fitted = pool.upper_motion[&10];
        assert_eq!(UpperMotion { weight: 1., ..fitted }.free_arm_mask(), [1., 0.]);
        assert_eq!(UpperMotion { weight: 0., ..fitted }.free_arm_mask(), [1., 1.]);
        assert_eq!(UpperMotion { weight: 0.5, ..wave }.free_arm_mask(), [0.5; 2]);
        let [left, right] = layered.free_arm_mask();
        assert!(left < 1. && left > right && right > 0.);
    }

    #[test]
    fn a_delayed_gesture_attaches_to_the_current_walking_chest() {
        use crate::pose_pool::{J_R_CLAV, J_R_HAND, J_SPINE2};
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let prior = BipPose::bind(&bind);
        let mut base = prior.clone();
        base.rotate_subtree(J_SPINE2, Quat::from_rotation_y(0.35));
        base.pos[J_R_FOOT].y += 0.013;
        let mut out = base.clone();
        let wave = UpperMotion {
            slot: 3, phase: 0., weight: 0.92, release_s: Some(0.25),
            greeting: Some(Greeting { enabled: true, cycle: 0.31, walk: None, aim: None }),
        };
        wave.apply_over_walk(&mut out, &prior, &bind, Some(&prior), 1. / 60.);
        assert_eq!(out.pos[..=J_R_CLAV], base.pos[..=J_R_CLAV]);
        assert_eq!(out.dq[..J_R_CLAV], base.dq[..J_R_CLAV]);
        assert_eq!(out.pos[J_L_THIGH..], base.pos[J_L_THIGH..]);
        assert_eq!(out.dq[J_L_THIGH..], base.dq[J_L_THIGH..]);
        let mut rebuilt = out.clone();
        rebuilt.solve_fk(&bind);
        assert!(rebuilt.pos[J_R_HAND].distance(out.pos[J_R_HAND]) < 1e-5);
    }

    #[test]
    fn a_raised_arm_can_rejoin_the_base_at_the_end_of_a_short_fade() {
        use crate::pose_pool::J_R_UARM;
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let mut raised = base.clone();
        raised.rotate_subtree(J_R_UARM, Quat::from_rotation_z(1.9));
        let sample = UpperMotion {
            slot: 1,
            phase: 0.,
            weight: 1.,
            release_s: None,
            greeting: None,
        };
        let dt = 1. / 60.;
        let mut last = base.clone();
        for t in (1..=36).rev() {
            let mut pose = base.clone();
            sample
                .release_in(t as f32 * dt)
                .apply(&mut pose, &raised, &bind, Some(&last), dt);
            let angle = pose.dq[J_R_UARM]
                .angle_between(last.dq[J_R_UARM])
                .to_degrees();
            assert!(angle <= 520. * dt + 0.001);
            assert_eq!(pose.pos[J_L_THIGH..], base.pos[J_L_THIGH..]);
            last = pose;
        }
        assert!(
            last.dq[J_R_UARM]
                .angle_between(base.dq[J_R_UARM])
                .to_degrees()
                <= 520. * dt
        );
    }

    #[test]
    fn mask_keeps_the_measured_lower_pose_and_blends_in_local_space() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut base = BipPose::bind(&bind);
        base.dq[0] = Quat::from_rotation_y(0.4);
        base.solve_fk(&bind);
        base.pos[J_L_FOOT].y += 0.023;
        let mut layer = BipPose::bind(&bind);
        layer.dq[0] = Quat::from_rotation_y(-0.4);
        layer.dq[J_L_FARM] = Quat::from_rotation_x(0.8);
        layer.pos[0] += 0.8 * Vec3::Y;
        for weight in [0., 0.5, 1.] {
            let mut out = base.clone();
            let sample = UpperMotion {
                slot: 1,
                phase: 0.,
                weight,
                release_s: None,
                greeting: None,
            };
            // Inspect the unbounded mask separately from the runtime elbow limiter.
            sample.mix(&mut out, &layer, &bind, |_, _| {});
            for j in [0, J_L_THIGH, J_L_FOOT, J_R_FOOT] {
                assert_eq!(out.pos[j], base.pos[j]);
                assert_eq!(out.dq[j], base.dq[j]);
            }
            let local = out.dq[J_L_FARM - 1].inverse() * out.dq[J_L_FARM];
            assert!(local.dot(Quat::from_rotation_x(0.8 * weight)).abs() > 0.99999);
            let mut limited = base.clone();
            sample.apply(&mut limited, &layer, &bind, Some(&base), 1. / 60.);
            assert_eq!(limited.pos[J_L_THIGH..], base.pos[J_L_THIGH..]);
            assert_eq!(limited.dq[J_L_THIGH..], base.dq[J_L_THIGH..]);
            let relative = limited.dq[J_L_FARM - 1].inverse() * limited.dq[J_L_FARM];
            assert!(relative.angle_between(Quat::IDENTITY) <= 0.153);
        }
    }
}
