// SPDX-License-Identifier: Apache-2.0
//! Motion-studio settings for an unoccupied fitted walker. See BIOMECHANICS.md
//! for evidence, conventions and the difference between references and rig limits.
use super::{
    BipPose, J_HEAD, J_L_UARM, J_NECK, J_PELVIS, J_R_UARM, J_SPINE, J_SPINE2, JOINT_PARENT,
};
use glam::{Quat, Vec3};

/// The gait still owns the hips, cadence and transfer. This continuous
/// upper-body preference belongs to the person, independent of an activity.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub enum Bearing {
    #[default]
    Natural,
    Upright,
    Firm,
    Forward,
    Relaxed,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct WalkPosture {
    pub bearing: Bearing,
    pub mix: f32,
    pub spine_deg: f32,
    pub neck_deg: f32,
}

impl Default for WalkPosture {
    fn default() -> Self {
        Self { bearing: Bearing::Natural, mix: 1., spine_deg: 0., neck_deg: 0. }
    }
}

impl WalkPosture {
    pub fn valid(&self) -> bool {
        (0.0..=1.).contains(&self.mix)
            && (-4.0..=8.).contains(&self.spine_deg) && (-4.0..=8.).contains(&self.neck_deg)
    }

    // Retain the actual swing and its timing. A firmer carriage keeps
    // a little more bend, a loose carriage lets the arm open. Split
    // about the hinge so the resulting wrist arc stays under the shoulder.
    pub(super) fn free_elbows(self, p: &mut BipPose, free: [f32; 2]) {
        use super::smoothstep;
        let offset: f32 = match self.bearing {
            Bearing::Firm => 6.5,
            Bearing::Relaxed => -5.,
            _ => return,
        };
        if !self.valid() || self.mix == 0. { return; }
        for (u, gain) in [J_L_UARM, J_R_UARM].into_iter().zip(free) {
            if !(0.0..=1.).contains(&gain) || gain == 0. { continue; }
            let a = (p.pos[u+1] - p.pos[u]).normalize_or_zero();
            let b = (p.pos[u+2] - p.pos[u+1]).normalize_or_zero();
            let axis = a.cross(b);
            let bend = axis.dot(p.dq[u] * Vec3::NEG_X);
            let w = smoothstep(0.10, 0.32, bend) * smoothstep(0.05, 0.50, a.dot(b));
            if w == 0. { continue; }
            let d = (offset * gain * self.mix * w).to_radians();
            let hinge = axis.normalize();
            p.rotate_subtree(u, Quat::from_axis_angle(hinge, -0.38 * d));
            p.rotate_subtree(u+1, Quat::from_axis_angle(hinge, d));
        }
    }

    // Drive the three links from the current fitted lever. Limit how
    // much of the original acceleration and breathing a style can take
    // away. Preserve the shoulder counter-swing and the original gaze
    // whenever a higher priority action owns the head.
    pub(super) fn apply(self, p: &mut BipPose, read: f32, direct: bool) {
        use super::{J_L_CLAV, J_R_CLAV, J_SPINE1};
        if !self.valid() || !(0.0..=1.).contains(&read) { return; }
        let hip = p.pos[J_PELVIS];
        let neck = p.pos[J_NECK];
        let trunk = neck - hip;
        if !trunk.is_finite() || !(0.26..0.88).contains(&trunk.y) { return; }
        // Calibrate offsets on the registered neutral walk (roughly
        // 0.5 degrees of forward lean). Keep the within-step response
        // to weight transfer instead of steering to a fixed angle.
        let (bias, pull, low, lift, face): (f32, f32, f32, f32, f32) = match self.bearing {
            Bearing::Natural => (0., 0., 0.53, 0., 0.),
            Bearing::Upright => (-0.35, 0.18, 0.62, 0.10, -2.65),
            Bearing::Firm => (-1.25, 0.24, 0.65, 0.80, -4.85),
            Bearing::Forward => (5.90, 0.16, 0.71, 0., 1.50),
            Bearing::Relaxed => (3.15, 0.12, 0.30, -2.35, 3.10),
        };
        let departure = trunk.z.atan2(trunk.y).to_degrees() - 0.5;
        let desired = self.mix * (bias - departure * pull + self.spine_deg) + 1.7 * read;
        let w = [low, (1. - low) * 0.57, (1. - low) * 0.43];
        let spine = [J_SPINE, J_SPINE1, J_SPINE2];
        let arm = (0..3).map(|i| (neck.y - p.pos[spine[i]].y) * w[i]).sum::<f32>();
        if !(0.12..0.78).contains(&arm) { return; }
        // Bending at the waist moves the shoulders more than the same
        // rotation at the upper spine. Compensate for this lever.
        let pitch = (desired * trunk.y / arm).clamp(-10., 13.).to_radians();
        let shoulder = (self.mix * lift).to_radians();
        let head = if direct { 0. } else { (self.mix * (face + self.neck_deg)).to_radians() };
        if pitch == 0. && shoulder == 0. && head == 0. { return; }
        for (j, weight) in spine.into_iter().zip(w) {
            p.rotate_subtree(j, Quat::from_rotation_x(weight * pitch));
        }
        for (clav, side) in [(J_L_CLAV, 1.), (J_R_CLAV, -1.)] {
            let q = Quat::from_rotation_z(side * shoulder);
            p.rotate_subtree(clav, q);
            // Let the arms hang with their original swing, keeping their
            // attachment and reach. The garment pass still follows this.
            p.rotate_subtree(clav + 1,
                Quat::from_rotation_x(-pitch) * q.inverse());
        }
        p.rotate_subtree(J_NECK, Quat::from_rotation_x(-pitch + 0.62 * head));
        p.rotate_subtree(J_HEAD, Quat::from_rotation_x(0.38 * head));
    }
}

/// Start from the registered fitted Text performance. Transfer its right
/// arm and finger articulations relative to the walking shoulder. Never
/// sample or rebuild the walking root, opposite arm or leg chains.
pub(super) fn reading_arm(p: &mut BipPose, source: &BipPose, bind: &[[f32; 3]], read: f32) -> bool {
    use super::{J_L_THIGH, J_R_FARM, J_R_HAND, solve_two_bone_ik, orient_hand_frame};
    if !(0.0..=1.).contains(&read) || bind.len() < J_L_THIGH { return false; }
    let length = (p.pos[J_R_HAND] - p.pos[J_R_FARM]).length()
        + (p.pos[J_R_FARM] - p.pos[J_R_UARM]).length();
    if !(0.31..0.88).contains(&length) { return false; }
    for j in J_R_UARM..J_L_THIGH {
        let parent = JOINT_PARENT[j].unwrap();
        let local = (source.dq[parent].inverse() * source.dq[j]).normalize();
        p.dq[j] = (p.dq[parent] * local).normalize();
        let link = Vec3::from(bind[j]) - Vec3::from(bind[parent]);
        p.pos[j] = p.pos[parent] + p.dq[parent] * link;
    }
    let shoulder = p.pos[J_R_UARM];
    let chest = p.pos[J_SPINE2];
    // Relative to the moving chest, leaving the elbow below the wrist.
    // The arm is already carrying the phone when attention comes down.
    let held = Vec3::new(
        chest.x + 0.43 * (shoulder.x - chest.x),
        0.60 * chest.y + 0.40 * shoulder.y - (0.37 - 0.18 * read) * length,
        0.75 * chest.z + 0.25 * shoulder.z + (0.52 + 0.085 * read) * length,
    );
    solve_two_bone_ik(p, J_R_UARM, J_R_FARM, J_R_HAND, held, Vec3::new(-0.47,-1.,-0.33));

    // Keep the screen facing the reader, not their ear. The long edge
    // follows the fingers. Use the tilted support of a one-handed grip.
    let to_eye = p.pos[J_NECK] + Vec3::new(0., 0.14, 0.138) - held;
    let normal = to_eye.normalize_or(Vec3::Y);
    let long = Vec3::X.cross(normal).normalize_or(Vec3::Z);
    orient_hand_frame(p, true, long, normal);
    limit_wrist(p, J_R_HAND);
    true
}

/// Read a specific object in model space. Share the downward turn with
/// the neck and keep enough ocular movement for a real near fixation.
/// Eye centres are recomputed after the two head joints have moved.
pub(super) fn direct_to_screen(p: &mut BipPose, screen: Vec3, read: f32) -> Option<Vec3> {
    use super::{J_LEYE,J_REYE};
    if !(0.0..=1.).contains(&read) || read <= 0. || !screen.is_finite() { return None; }
    let mid = (p.pos[J_LEYE] + p.pos[J_REYE]) * 0.5;
    let d = screen - mid;
    if d.z <= 0.08 || !(0.16..0.95).contains(&d.length()) { return None; }
    let angle = (-d.y).atan2(d.x.hypot(d.z));
    let pitch = (0.64 * angle).max(angle - 19_f32.to_radians()).clamp(0., 40_f32.to_radians());
    let yaw = (0.68 * d.x.atan2(d.z)).clamp(-0.50, 0.50);
    let target = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Vec3::Z;
    let turn = Quat::from_rotation_arc(p.dq[J_HEAD] * Vec3::Z, target);
    for (j,w) in [(J_NECK, 0.38), (J_HEAD, 0.62)] {
        p.rotate_subtree(j, Quat::IDENTITY.slerp(turn, w * read));
    }
    let inv = p.dq[J_HEAD].inverse();
    let mut rays = Vec3::ZERO;
    // Eyes lead the neck, but remain within the native look envelope.
    for j in [J_LEYE, J_REYE] {
        let ray = inv * (screen - p.pos[j]);
        let yaw = ray.x.atan2(ray.z).clamp(-34_f32.to_radians(), 34_f32.to_radians());
        let pitch = (-ray.y).atan2(ray.x.hypot(ray.z)).clamp(-24_f32.to_radians(), 24_f32.to_radians());
        let to = p.dq[J_HEAD] * Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Vec3::Z;
        let q = Quat::from_rotation_arc(p.dq[j] * Vec3::Z, to);
        let lead = (read * (1. + 0.7 * (1. - read))).min(1.);
        p.rotate_subtree(j, Quat::IDENTITY.slerp(q, lead));
        rays += p.dq[j] * Vec3::Z;
    }
    Some(inv * rays.normalize_or(Vec3::Z) * d.length())
}

/// Controller stride means two steps, not the span between opposite shoes.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Gait {
    pub movement: &'static str,
    pub cadence_spm: f32,
    pub stride_m: f32,
    pub lean_deg: f32,
    pub counter_weight: f32,
    pub lag_s: [f32; 3],
    pub level_walk: bool,
    /// Only a measured, exactly level request may move the fitted pelvis.
    /// A descriptive gait name alone cannot establish this.
    pub flat_transfer: bool,
}

impl Gait {
    /// Travel is horizontal. For a flight use the pitch and step spacing
    /// of the dedicated stair solver rather than the flat clip length.
    pub fn for_motion(
        controller: &crate::locomotion::LocomotionState,
        speed: f64,
        grade: f64,
        flight: Option<(f64, f64)>,
        run: bool,
    ) -> Self {
        let v = speed.max(0.) as f32;
        let a = controller.accel_fwd as f32;
        let moving = (v / 0.55).clamp(0., 1.);
        let rate = controller.yaw_rate.abs() as f32;
        let turning = controller.stepping_turn;
        let (movement, stride, lean) = if let Some((rise, tread)) = flight {
            let up = rise > 0.;
            (
                if up { "ascend" } else { "descend" },
                2. * tread as f32,
                if up {
                    0.215_f32.to_degrees()
                } else {
                    0.073_f32.to_degrees()
                },
            )
        } else if turning {
            ("pivot", 0., 0.)
        } else if v < 1e-4 {
            ("idle", 0., 0.)
        } else {
            let name = if run {
                "run"
            } else if grade > 0.001 {
                "uphill"
            } else if grade < -0.001 {
                "downhill"
            } else if rate > 0.18 {
                "curve"
            } else if a > 0.3 {
                "start"
            } else if a < -0.3 {
                "brake"
            } else if v < 1.0 {
                "slow_walk"
            } else {
                "walk"
            };
            let upright = if run { 7. } else { 1.8 };
            // Acceleration and banking are already in the instance transform.
            (
                name,
                controller.active_stride_m,
                (upright + 0.55 * (grade as f32).atan().to_degrees()) * moving,
            )
        };
        let stride_m = if v > 1e-4 { stride } else { 0. };
        let cadence_spm = if stride_m > 0. {
            120. * v / stride_m
        } else if turning {
            120. * (rate * crate::locomotion::TURN_FOOTWORK_M_PER_RAD as f32).min(0.55)
                / controller.active_stride_m.max(0.35)
        } else {
            0.
        };
        let counter_weight =
            super::smoothstep(0.35, 1.4, v) * super::smoothstep(0.45, 1.3, stride_m);
        let time_scale = (116. / cadence_spm.max(1.)).clamp(0.7, 1.10);
        Self {
            movement,
            cadence_spm,
            stride_m,
            lean_deg: lean,
            counter_weight,
            lag_s: [0., 0.026 * time_scale, 0.048 * time_scale],
            flat_transfer: !run && !turning && grade == 0. && flight.is_none(),
            level_walk: !run
                && !turning
                && grade == 0.
                && flight.is_none()
                && rate < 0.05
                && a.abs() <= 0.30
                && v > 0.55,
        }
    }
}

/// Only the inputs to the two additive corrections survive a stop.
/// No pose, tread, clock or world-space transform is replayed.
#[derive(Debug, Clone, Copy)]
pub(super) struct FreeSwing {
    pub transfer: super::coordination::Transfer,
    pub lean: f32,
    pub mask: [f32; 2],
}

#[derive(Debug, Clone, Default)]
pub(super) struct History {
    swing: Option<FreeSwing>,
    head: Option<Quat>,
    horizon: Option<f32>,
    focus: Option<WalkFocus>,
    carriage: Option<f32>,
    brake_pitch: f32,
    glide: SpinePitch,
    sway: SpineSway,
    free_arms: [FreeArm; 2],
    arm_progress: Option<f32>,
    bank: Option<f32>,
    hips: Option<f32>,
    twist: Option<f32>,
    release: [[f32; 2]; 2],
    relaxed: Option<[f32; 2]>,
    braking: super::stance::Coast,
    arms: [[Option<Quat>; 3]; 2],
}

// Parent-local follow-through preserves the captured joint articulation,
// but a moving parent still carries the entire child chain with it.
// Retain a short history of the two free levers in the facing plane.
#[derive(Debug, Clone, Copy, Default)]
struct FreeArm {
    pitch: Option<[f32; 2]>,
    bend: f32,
}

impl FreeArm {
    fn carry(&mut self, p: &mut BipPose, arm: usize, dt: f32, weight: f32, pace: f32) {
        use super::smoothstep;
        let a = p.pos[arm + 1] - p.pos[arm];
        let b = p.pos[arm + 2] - p.pos[arm + 1];
        let n = a.cross(b);
        if !(1e-5..=0.1).contains(&dt) || !(0.001..=1.).contains(&weight)
            || n.length_squared() < 1e-9 || a.y > -0.08 || b.y.hypot(b.z) < 0.08
        {
            *self = Self::default();
            return;
        }
        let axis = n.normalize();
        let at = [a, b].map(|v| v.z.atan2(-v.y));
        let prior = self.pitch.unwrap_or(at);
        let bend = a.angle_between(b);
        if self.pitch.is_none() {
            self.bend = bend;
        }
        self.bend += (bend - self.bend) * (-(-dt / 0.21).exp_m1());
        let response = [0.044, 0.034].map(|s| s * pace.clamp(0.7, 1.1));
        let lag: [f32; 2] = std::array::from_fn(|i|
            delta(prior[i] - at[i]) * response[i] / (response[i] + dt));
        self.pitch = Some([at[0] + lag[0], at[1] + lag[1]]);

        // A low, bent arm can keep a running guard after the source
        // changes. Ease the persistent fold while preserving the peaks,
        // the bend plane, and the different amplitudes of the two arms.
        let low = smoothstep(0.26, 0.66, -a.normalize().y)
            * (1. - smoothstep(0.83, 1.10, at[1]));
        let fold = smoothstep(23., 44., self.bend.to_degrees());
        let loose = weight * low * smoothstep(9., 23., bend.to_degrees());
        let relax = loose * fold * 7_f32.to_radians();
        let sweep = loose * fold * smoothstep(0.42, 0.84, -axis.x);
        let trail = sweep * 0.063 * (0.60 * lag[0] / 0.063).tanh();
        if relax > 1e-7 || trail.abs() > 1e-7 {
            p.rotate_subtree(arm, Quat::from_axis_angle(axis, 0.25 * relax));
            p.rotate_subtree(arm + 1, Quat::from_axis_angle(axis, trail - relax));
        }
        // The hand follows the forearm with less torque. The fitted
        // wrist and garment checks still run after this adjustment.
        let tip = weight * low * 0.050 * (0.62 * lag[1] / 0.050).tanh();
        if tip.abs() > 1e-7 {
            p.rotate_subtree(arm + 2, Quat::from_rotation_x(-tip));
        }
    }
}

// Read sideways motion in the actor frame after the forward correction.
// Follow gradual weight shifts, taking up some of the faster displacement
// below the chest. The head keeps its original roll, pitch and heading.
#[derive(Debug, Clone, Copy, Default)]
struct SpineSway {
    lateral: Option<[f32; 2]>,
    gain: f32,
    offset: f32,
}

impl SpineSway {
    fn apply(&mut self, p: &mut BipPose, dt: f32, steady: bool) {
        use super::J_SPINE1;
        let pivot = p.pos[J_SPINE].lerp(p.pos[J_SPINE1], 0.30);
        let height = p.pos[J_SPINE2].y - pivot.y;
        let x = p.pos[J_HEAD].x;
        if !(1e-5..=0.1).contains(&dt) || !(0.12..0.65).contains(&height)
            || !pivot.is_finite() || !p.pos[J_SPINE2].is_finite() || !x.is_finite()
        {
            *self = Self::default();
            return;
        }
        if steady {
            // Two equal first-order lags, integrated for a held sample.
            let [a, b] = self.lateral.unwrap_or([x; 2]);
            let r = dt / 0.026;
            let decay = (-r).exp();
            let approach = x + (a - x) * decay;
            let held = x + (b - x + r * (a - x)) * decay;
            // Positive Z rotation carries an upright lever toward -X.
            let want = 0.55 * (x - held) / height;
            if !approach.is_finite() || !want.is_finite() {
                *self = Self::default();
                return;
            }
            self.lateral = Some([approach, held]);
            let cap = 1.5_f32.to_radians();
            let trim = want / (1. + (want / cap).powi(4)).sqrt().sqrt();
            self.gain += (1. - self.gain) * (-(-dt / 0.056).exp_m1());
            self.offset += self.gain * (trim - self.offset);
        } else {
            // A brake or a look may interrupt the step. Stop sampling
            // immediately and let only the existing counterbend settle.
            self.lateral = None;
            self.gain = 0.;
            self.offset *= (-dt / 0.069).exp();
        }
        let roll = self.offset;
        if roll.abs() < 1e-6 {
            self.offset = 0.;
            return;
        }
        p.rotate_subtree(J_SPINE, Quat::from_rotation_z(0.70 * roll));
        p.rotate_subtree(J_SPINE1, Quat::from_rotation_z(0.30 * roll));
        p.rotate_subtree(J_SPINE2, Quat::from_rotation_z(-roll));
    }
}

// Only the two filter states and a fading pitch offset carry across
// samples. Work in metres relative to the moving actor, never the camera.
#[derive(Debug, Clone, Copy, Default)]
struct SpinePitch {
    forward: Option<[f32; 2]>,
    gain: f32,
    offset: f32,
}

impl SpinePitch {
    fn update(&mut self, pose: &BipPose, dt: f32, steady: bool) -> f32 {
        let chest = pose.pos[J_SPINE2] - pose.pos[J_PELVIS];
        let support = pose.pos[J_SPINE].lerp(pose.pos[super::J_SPINE1], 0.30);
        let height = pose.pos[J_NECK].y - support.y;
        let z = pose.pos[J_HEAD].z;
        if !(1e-5..=0.1).contains(&dt) || !chest.is_finite()
            || !z.is_finite() || !(0.15..0.96).contains(&height) || chest.y < 0.15
        {
            *self = Self::default();
            return 0.;
        }
        if !steady {
            self.forward = None;
            self.gain = 0.;
            self.offset *= (-dt / 0.069).exp();
            if self.offset.abs() < 1e-6 {
                self.offset = 0.;
            }
            return self.offset;
        }
        // A matched source can include running preparation. Ease some of
        // its extra forward inclination. A smooth knee in this transfer
        // function avoids a kick on the trip back across the threshold.
        let excess = chest.z.atan2(chest.y) - 4.5_f32.to_radians();
        let lift = 0.265 * (excess + excess.hypot(0.9_f32.to_radians()));
        let target = z - height * lift;
        let [a,b] = self.forward.unwrap_or([target;2]);
        // Exact integration of two equal lags for a constant input.
        let r = dt / 0.055;
        let decay = (-r).exp();
        let approach = target + (a - target) * decay;
        let held = target + (b - target + r*(a - target)) * decay;
        self.forward = Some([approach,held]);
        let want = 0.66 * (held - target) / height - lift;
        let cap = 7_f32.to_radians();
        let trim = want / (1. + (want/cap).powi(4)).sqrt().sqrt();
        self.gain += (1. - self.gain) * (-(-dt / 0.056).exp_m1());
        self.offset += self.gain * (trim - self.offset);
        self.offset
    }
}

fn delayed(prev: &mut Option<Quat>, next: Quat, dt: f32, lag: f32) -> Quat {
    // For a ramp this filter's steady delay is lag seconds. Evaluate in
    // parent-local space so turning the character never drags the hand.
    let q = if let Some(prior) = *prev
        && lag > 0.
        && (1e-5..=0.1).contains(&dt)
    {
        prior.slerp(next, dt / (lag + dt)).normalize()
    } else {
        next
    };
    *prev = Some(q);
    q
}

fn yaw(q: Quat) -> f32 {
    let f = q * Vec3::Z;
    f.x.atan2(f.z)
}

fn delta(a: f32) -> f32 {
    a.sin().atan2(a.cos())
}

fn bound_swing(p: &mut BipPose, joint: usize, target: Vec3, lo: f32, hi: f32) {
    let lever = (p.pos[joint + 1] - p.pos[joint]).normalize_or(Vec3::NEG_Y);
    let angle = target.angle_between(lever);
    let error = angle.clamp(lo.to_radians(), hi.to_radians()) - angle;
    if error.abs() > 1e-6 {
        let hinge = p.dq[JOINT_PARENT[joint].unwrap()] * Vec3::NEG_X;
        let fallback =
            (hinge - target * hinge.dot(target)).normalize_or(target.any_orthonormal_vector());
        let axis = target.cross(lever).normalize_or(fallback);
        p.rotate_subtree(joint, Quat::from_axis_angle(axis, error));
    }
}

// Construct the palm's axes from the measured knuckles, not the actor's
// facing direction. The index-to-little-finger span distinguishes bending
// from radial deviation even when the forearm is pronated.
fn wrist(p: &BipPose, hand: usize) -> Option<(Vec3, Vec3, Vec3, Vec3, f32, f32)> {
    let arm = (p.pos[hand] - p.pos[hand - 1]).try_normalize()?;
    let palm = (p.pos[hand + 7] - p.pos[hand]).try_normalize()?;
    let across = p.pos[hand + 4] - p.pos[hand + 13];
    let side = (across - palm * across.dot(palm)).try_normalize()?;
    let radial = Quat::from_rotation_arc(palm, arm) * side;
    let normal = arm.cross(radial).try_normalize()?;
    // At pure lateral deviation the projection onto the bending plane
    // vanishes. atan2 on roundoff there could inject a false half-turn.
    let across_plane = palm.dot(normal);
    let forward = palm.dot(arm);
    let bend = if across_plane.hypot(forward) < 1e-5 {
        0.
    } else {
        across_plane.atan2(forward)
    };
    let dev = palm.dot(radial).clamp(-1., 1.).asin();
    Some((arm, palm, radial, normal, bend, dev))
}

fn limit_wrist(p: &mut BipPose, hand: usize) {
    if let Some((arm, palm, radial, normal, bend, dev)) = wrist(p, hand) {
        // A conservative coupled envelope, symmetric in flexion.
        let side = if dev > 0. { 20_f32 } else { 30_f32 }.to_radians();
        let amount = (dev / side).hypot(bend / 60_f32.to_radians());
        if amount > 1. {
            let (s, c) = (dev / amount).sin_cos();
            let (u, v) = (bend / amount).sin_cos();
            let to = (arm * v + normal * u) * c + radial * s;
            // Undo the measured swing, then reapply the capped one.
            // The direct arc from palm to target would twist the
            // deviation axis for a simultaneous bend and deviation.
            let aim = Quat::from_rotation_arc(arm, to.normalize())
                * Quat::from_rotation_arc(palm, arm);
            p.rotate_subtree(hand, aim);
        }
    }
}

/// Project only the wrists of an unoccupied action, after garment clearance.
/// The caller owns the prop and socket exclusions.
pub(super) fn wrist_limits(p: &mut BipPose) {
    for upper in [J_L_UARM, J_R_UARM] {
        limit_wrist(p, upper + 2);
    }
}

pub(super) fn limits(p: &mut BipPose) {
    let down = p.dq[J_SPINE2] * Vec3::NEG_Y;
    for upper in [J_L_UARM, J_R_UARM] {
        bound_swing(p, upper, down, 0., 165.);
        let humerus = (p.pos[upper + 1] - p.pos[upper]).normalize_or(down);
        // Reverse flexion can have the same included angle as a normal
        // elbow. Resolve its sign on the fitted upper-arm hinge.
        let forearm = (p.pos[upper + 2] - p.pos[upper + 1]).normalize_or(humerus);
        let cross = humerus.cross(forearm);
        if cross.dot(p.dq[upper] * Vec3::NEG_X) < 0. {
            let angle = humerus.angle_between(forearm);
            p.rotate_subtree(
                upper + 1,
                Quat::from_axis_angle(-cross.normalize_or(Vec3::X), angle + 4.3_f32.to_radians()),
            );
        }
        bound_swing(p, upper + 1, humerus, 4.3, 142.);
        limit_wrist(p, upper + 2);
    }
}

/// The player controller supplies an existing finger cascade. Let a
/// relaxed hand open slightly as the arm travels behind the torso. The
/// driving direction belongs to this arm, so hands need no shared clock.
/// Never rotate a wrist, thumb or occupied chain here.
pub(super) fn release_digits(p: &mut BipPose, mask: [f32; 2]) {
    use super::{J_L_HAND, J_R_HAND, hand_local_basis};
    for (side, wrist) in [J_L_HAND, J_R_HAND].into_iter().enumerate() {
        if mask[side] <= 0. { continue; }
        let Some(reach)=(p.pos[wrist]-p.pos[wrist-2]).try_normalize() else {continue};
        // A relaxed leading hand keeps some of the opening. Keep
        // the swing excursion independent of this resting amount.
        let open = mask[side].min(1.) * (1.25 - super::smoothstep(-0.24,0.46,reach.z));
        if open <= 0. { continue; }
        let (along,_,palm) = hand_local_basis(p,side==1);
        let Some(axis) = along.cross(palm).try_normalize() else { continue };
        for finger in 0..4 {
            let amount = (0.70+0.10*finger as f32)*open;
            for (j,deg) in [7_f32,10.,4.5].into_iter().enumerate() {
                p.rotate_subtree(wrist+4+finger*3+j,
                    Quat::from_axis_angle(axis,-deg.to_radians()*amount));
            }
        }
    }
}

// Heading-frame displacements at walking pace. Side motion is mainly
// stride-frequency and vertical motion mainly step-frequency. Measure
// both directly. The clip still owns its slow changes and its asymmetry.
#[derive(Debug,Clone)]
struct WalkFocus {
    player: bool,
    origin: [f32;2],
    shift: [f32;2],
    angle: [f32;2],
    previous: [f32;2],
    gain: f32,
}

impl WalkFocus {
    fn follow(&mut self, head: [f32;2], axis: [f32;2], dt:f32, steady:bool, speed:f32)->[f32;2] {
        let target=if steady {1.} else {0.};
        let step=dt/0.105;
        self.gain+=(target-self.gain).clamp(-step,step);
        if steady {
            // These are soft rig gains and virtual focus depths in model
            // metres, independent of camera placement and display rate.
            let (share,depth,cap):([f32;2],[f32;2],[f32;2])=if self.player {
                ([0.28,0.54],[1.68,1.54],[1.75,2.45])
            } else {
                ([0.22,0.30],[2.05,1.87],[1.55,1.35])
            };
            for i in 0..2 {
                let slow = -(-dt / [0.40,0.28][i]).exp_m1();
                let quick = -(-dt / [0.055,0.031][i]).exp_m1();
                self.origin[i] += slow*(head[i]-self.origin[i]);
                self.shift[i] += quick*(head[i]-self.origin[i]-self.shift[i]);
                let residual=delta(axis[i]-self.angle[i])*(1.-slow);
                self.angle[i]=axis[i]-residual;
                let reach=if i==0 {super::smoothstep(0.55,1.10,speed)}
                    else {super::smoothstep(0.98,1.30,speed)};
                let response= -reach*self.shift[i].atan2(depth[i])-share[i]*residual;
                let limit=cap[i].to_radians();
                self.previous[i]=limit*(response/limit).tanh();
            }
        }
        let weight=super::smoothstep(0.,1.,self.gain);
        self.previous.map(|a|a*weight)
    }
}

impl History {
    /// A turn or assigned gaze owns the head outright. A change of
    /// pace on an otherwise free gait gets a short release instead.
    pub(super) fn free_view(&mut self, p:&mut BipPose, dt:f32, role:Option<bool>, steady:bool, speed:f32) {
        let f=p.dq[J_HEAD]*Vec3::Z;
        let at=p.pos[J_HEAD];
        let Some(player)=role.filter(|_|(1e-5..=0.1).contains(&dt) && speed.is_finite()
            && f.is_finite() && at.is_finite() && f.z>0.72) else {
            self.focus=None;
            return;
        };
        if self.focus.as_ref().is_some_and(|view|view.player!=player) {self.focus=None;}
        if !steady && self.focus.is_none(){return;}
        let head=[at.x,at.y];
        let facing=[f.x.atan2(f.z),f.y.atan2(f.x.hypot(f.z))];
        let focus=self.focus.get_or_insert(WalkFocus {
            player,origin:head,shift:[0.;2],angle:facing,previous:[0.;2],gain:0.
        });
        let [turn,pitch]=focus.follow(head,facing,dt,steady,speed);
        if !steady && focus.gain<=0. {self.focus=None;}
        if turn.abs()+pitch.abs() < 1e-7 {return;}
        let across=Vec3::Y.cross(f).normalize();
        let change=Quat::from_rotation_y(turn)*Quat::from_axis_angle(across,-pitch);
        let neck=Quat::IDENTITY.slerp(change,0.36);
        p.rotate_subtree(J_NECK,neck);
        p.rotate_subtree(J_HEAD,(change*neck.inverse()).normalize());
    }


    /// Keep the hand and the trailing elbow on one continuous envelope.
    /// A discontinuity or an occupied arm may not inherit past leverage.
    pub(super) fn player_free_weight(&mut self, dt: f32, free: bool, steady: bool) -> f32 {
        if !free || !(1e-5..=0.1).contains(&dt) {
            self.free_arms = [FreeArm::default(); 2];
            self.arm_progress = Some(0.);
            return 0.;
        }
        let goal = if steady { 1. } else { 0. };
        let v = self.arm_progress.get_or_insert(goal);
        *v += (goal - *v).clamp(-dt / 0.140, dt / 0.140);
        super::smoothstep(0., 1., *v)
    }

    pub(super) fn player_arm_carry(
        &mut self, p: &mut BipPose, dt: f32, free: [f32; 2], inter_joint: f32,
    ) {
        let pace = inter_joint / 0.026;
        for (i, arm) in [J_L_UARM, J_R_UARM].into_iter().enumerate() {
            self.free_arms[i].carry(p, arm, dt, free[i], pace);
        }
    }

    /// The chest can be pitched back relative to the hips even when
    /// the top two spine links are leaning forward. Read the line from
    /// the pelvis in the world frame, including the controller's bank.
    /// The actor may still turn the head and swing the arms independently.
    pub(super) fn track_chest(
        &mut self, p:&mut BipPose, world:Quat, walking:Option<(bool,f32)>, lean:f32, dt:f32, brake_speed:f32,
    ) {
        let last_brake = std::mem::take(&mut self.brake_pitch);
        let Some((active, free)) = walking else {
            self.carriage = None;
            return;
        };
        if !(1e-5..=0.1).contains(&dt) || !lean.is_finite() {
            self.carriage = None;
        }
        let front = world * Vec3::Z;
        let forward = Vec3::new(front.x, 0., front.z).normalize_or(Vec3::Z);
        let chest = world * (p.pos[J_SPINE2] - p.pos[J_PELVIS]);
        let above = world * (p.pos[J_SPINE2] - p.pos[J_SPINE]);
        if chest.y < 0.18 || above.y < 0.12 {
            self.carriage = None;
            return;
        }
        let target = if active {
            let current = chest.dot(forward).atan2(chest.y);
            let gap = (lean.clamp(0.,1.8).to_radians() - current).max(0.);
            let want = 0.79 * gap * gap / (gap + 0.016) * chest.y / above.y;
            let max = 4.7_f32.to_radians();
            max*(want/max).tanh()
        } else {
            0.
        };
        let angle = self.carriage.map_or(target, |last|
            last + (target-last)*(-(-dt/0.043).exp_m1()));
        self.carriage=Some(angle);
        // Deceleration already pitches the instance. Only soften a
        // backward hip-to-chest line. Never stack with walk carry-over.
        let angle = if !active && brake_speed > 0.32 && free > 0.
            && (1e-5..=0.1).contains(&dt) && lean.is_finite()
        {
            let back = (-chest.dot(forward)).atan2(chest.y).max(0.);
            let cap = 1.5_f32.to_radians();
            let want = 0.79 * back * back / (back + 0.016) * chest.y / above.y;
            let goal = cap * (want / cap).tanh();
            // Do not keep adding pitch when the chest has recovered.
            self.brake_pitch = (last_brake + (goal - last_brake) * (-(-dt / 0.043).exp_m1())).min(goal);
            // Fade before the measured transfer ends. No history is applied
            // to a subsequent turn, start, action or idle.
            angle.max(self.brake_pitch * super::smoothstep(0.32, 0.52, brake_speed))
        } else {
            angle
        };
        let change = angle * free.clamp(0.,1.);
        if change < 1e-6 {return;}
        let axis = world.inverse() * Vec3::Y.cross(forward);
        p.rotate_subtree(J_SPINE, Quat::from_axis_angle(axis, 0.79*change));
        p.rotate_subtree(super::J_SPINE1, Quat::from_axis_angle(axis, 0.21*change));
        p.rotate_subtree(J_NECK, Quat::from_axis_angle(axis, -change));
        for joint in [J_L_UARM, J_R_UARM] {
            p.rotate_subtree(joint, Quat::from_axis_angle(axis, -0.77*change));
        }
    }

    /// A change in acceleration or attention is not a cut. Let the
    /// residual pitch and finger action finish over the next few poses.
    /// Hard ownership of a limb is checked separately on every tick.
    pub(super) fn free_walk(&mut self, dt:f32, level:bool, gaze_free:bool) -> [f32;2] {
        let target = [level && gaze_free,level].map(|active|if active {1.} else {0.});
        let progress = self.relaxed.get_or_insert(target);
        if !(1e-5..=0.1).contains(&dt) {
            *progress=target;
        } else {
            let step=dt/0.140;
            for (value,want) in progress.iter_mut().zip(target) {
                *value+=(want-*value).clamp(-step,step);
            }
        }
        progress.map(|x|super::smoothstep(0.,1.,x))
    }

    /// An instant stop has no new transfer. Finish the 140 ms release
    /// on the current skeleton, never acquiring a newly freed hand mid-tail.
    pub(super) fn release_swing(
        &mut self, dt: f32, sample: Option<FreeSwing>, gaze_free: bool, mask: [f32; 2],
    ) -> (Option<FreeSwing>, [f32; 2]) {
        let weights = self.free_walk(dt, sample.is_some(), gaze_free);
        if sample.is_some() || weights[1] == 0. {
            self.swing = sample;
        }
        if let Some(swing) = &mut self.swing {
            for (weight, available) in swing.mask.iter_mut().zip(mask) {
                *weight = (*weight).min(available);
            }
        }
        (self.swing, weights)
    }

    pub(super) fn cancel_swing(&mut self) {
        self.swing = None;
        self.relaxed = Some([0.; 2]);
    }

    // Distribute the correction about the two lumbar joints. The
    // clavicles follow the torso. Keep both arm swings and the gaze in
    // the original heading frame. Never move a foot to settle a cut.
    pub(super) fn player_spine(&mut self, p: &mut BipPose, dt: f32, steady: bool) {
        self.player_pitch(p, dt, steady);
        self.sway.apply(p, dt, steady);
    }

    pub(super) fn cancel_player_sway(&mut self) {
        self.sway = SpineSway::default();
    }

    fn player_pitch(&mut self, p: &mut BipPose, dt: f32, steady: bool) {
        let pitch = self.glide.update(p, dt, steady);
        if pitch.abs() < 1e-6 {
            return;
        }
        p.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.70 * pitch));
        p.rotate_subtree(super::J_SPINE1, Quat::from_rotation_x(0.30 * pitch));
        let restore = Quat::from_rotation_x(-pitch);
        for joint in [J_NECK, J_L_UARM, J_R_UARM] {
            p.rotate_subtree(joint, restore);
        }
    }

    // Let the neck counter part of the lateral lean. Rotate about the
    // actual look vector, so the character stays aimed at the same point.
    // Retain a persistent tilt and the original walk's gradual weight shift.
    fn steady_bank(&mut self, p: &mut BipPose, dt: f32) {
        let aim = p.dq[J_HEAD] * Vec3::Z;
        let Some(horizontal) = Vec3::Y.cross(aim).try_normalize() else {
            self.bank = None;
            return;
        };
        let right = p.dq[J_HEAD] * Vec3::X;
        let roll = right.dot(aim.cross(horizontal)).atan2(right.dot(horizontal));
        let prior = self.bank.unwrap_or(roll);
        let offset = delta(roll - prior) * (-dt / 0.34).exp();
        self.bank = Some(roll - offset);
        let cap = 1.7_f32.to_radians();
        let trim = -cap * (0.48 * offset / cap).tanh();
        if trim.abs() > 1e-7 {
            p.rotate_subtree(J_NECK, Quat::from_axis_angle(aim, 0.42 * trim));
            p.rotate_subtree(J_HEAD, Quat::from_axis_angle(aim, 0.58 * trim));
        }
    }

    /// Attenuate fast pitch changes at matched-clip boundaries without
    /// fixing the head in space. The reference follows the actual skull
    /// and resets on a cut or a task that owns gaze.
    pub(super) fn steady_view(&mut self, p:&mut BipPose, dt:f32, enabled:bool) {
        if !enabled || !(1e-5..=0.1).contains(&dt) {
            self.bank=None;
            self.horizon=None;
            return;
        }
        let f=p.dq[J_HEAD]*Vec3::Z;
        let Some(axis)=Vec3::Y.cross(f).try_normalize() else {
            self.bank=None;
            self.horizon=None;
            return;
        };
        let pitch=f.y.atan2(f.x.hypot(f.z));
        let prior=self.horizon.unwrap_or(pitch);
        let reference=prior+(pitch-prior)*(-(-dt/0.180).exp_m1());
        self.horizon=Some(reference);
        let cap=0.90_f32.to_radians();
        let adjustment=cap*(0.22*(pitch-reference)/cap).tanh();
        if adjustment.abs()>1e-7 {
            p.rotate_subtree(J_HEAD,Quat::from_axis_angle(axis,adjustment));
        }
        self.steady_bank(p, dt);
    }

    // A wall or another person can remove all forward speed in one tick.
    // Let each posture cue fade through two short lags. Preserve the
    // sampled leg timing and acquire a new stride without a startup lag.
    pub(super) fn settle(&mut self, mut gait: Gait, dt: f32, planned: bool) -> Gait {
        if !planned || !(1e-5..=0.1).contains(&dt) {
            self.release = [[0.; 2]; 2];
            return gait;
        }
        let decay = (-dt / 0.066).exp();
        for (value, stages) in [&mut gait.counter_weight, &mut gait.lean_deg]
            .into_iter()
            .zip(&mut self.release)
        {
            for stage in stages {
                *stage = *value + (*stage - *value).max(0.) * decay;
                *value = *stage;
            }
        }
        gait
    }

    pub(super) fn follow(
        &mut self, p: &mut BipPose, spec: Gait, dt: f32, brake: Option<(Vec3, f32, f32)>,
    ) {
        let head = p.dq[J_HEAD];
        // Keep recorded axial motion. Guide the chest part-way toward
        // opposite rotation as the stride lengthens. Never force antiphase.
        let hips = yaw(p.dq[J_PELVIS]);
        // A short low-pass estimate supplies the direction of pelvic
        // travel. Lag the trunk through reversal, preserving chest range.
        let prior = self.hips.unwrap_or(hips);
        let lag = delta(prior - hips);
        self.hips = Some(hips + lag * (0.045 / (0.045 + dt)));
        let pulse = (2.0 * lag - 0.5 * hips).clamp(-0.095, 0.095) * 0.86 * spec.counter_weight;
        // A single noisy pelvic key would otherwise be differentiated into
        // a chest twitch. Limit the response bandwidth on an ordinary walk.
        // The previous value is a correction, never an absolute world yaw.
        let correction = if matches!(spec.movement, "walk" | "slow_walk" | "start" | "brake" | "curve" | "idle")
            && (1e-5..=0.1).contains(&dt)
        {
            let prev=self.twist.unwrap_or(pulse);
            let filtered=prev+(pulse-prev)*dt/(0.032+dt);
            self.twist=Some(filtered);
            filtered
        }else{
            self.twist=None;
            pulse
        };
        p.rotate_subtree(J_SPINE, Quat::from_rotation_y(correction));
        if !matches!(spec.movement, "ascend" | "descend") {
            let axis = p.pos[J_SPINE2] - p.pos[J_SPINE];
            let adjust = delta(spec.lean_deg.to_radians() - axis.z.atan2(axis.y));
            p.rotate_subtree(
                J_SPINE,
                Quat::from_rotation_x(adjust.clamp(-0.105, 0.105) * 0.42 * spec.counter_weight),
            );
        }
        if let Some((axis, travel, speed)) = brake {
            self.braking.apply(p, axis, travel, speed, dt);
        } else {
            self.braking = Default::default();
        }
        // Preserve deliberate gaze in the actor frame and remove excess
        // high-frequency trunk motion without changing head position by hand.
        let goal = delayed(&mut self.head, head, dt, 0.055);
        let residual = (goal * p.dq[J_HEAD].inverse()).normalize();
        p.rotate_subtree(J_NECK, Quat::IDENTITY.slerp(residual, 0.68));
        let residual = (goal * p.dq[J_HEAD].inverse()).normalize();
        p.rotate_subtree(J_HEAD, Quat::IDENTITY.slerp(residual, 0.76));
        for (side, k) in [J_L_UARM, J_R_UARM].into_iter().enumerate() {
            for j in k..=k + 2 {
                let parent = p.dq[JOINT_PARENT[j].unwrap()];
                let raw = (parent.inverse() * p.dq[j]).normalize();
                let q = delayed(&mut self.arms[side][j - k], raw, dt, spec.lag_s[j - k]);
                if j != k {
                    p.rotate_subtree(j, (parent * q * p.dq[j].inverse()).normalize());
                }
            }
        }
        limits(p);
    }
}

/// Blend parent-relative swing rotations forward from the hip. Leave
/// support and touchdown exclusively with the measured tread solver.
pub(super) fn recover(
    result: &mut BipPose,
    source: &BipPose,
    hip: usize,
    offset: &[Vec3],
    lift: f32,
    swing_time: f32,
    dt: f32,
    previous_bend: Option<f32>,
    world_rot: Quat,
    backward_room: Option<f32>,
) -> f32 {
    let knee = hip + 1;
    let ankle = hip + 2;
    // Finish rolling off the toe before releasing the hip. Starting
    // both corrections together can reverse ankle travel in a single tick.
    let weight =
        super::smoothstep(0.012, 0.035, lift) * super::smoothstep(0.065, 0.130, swing_time);
    if weight == 0. {
        return 0.;
    }
    let pelvis = result.dq[J_PELVIS];
    let q = pelvis.inverse() * result.dq[hip];
    let r = result.dq[hip].inverse() * result.dq[knee];
    let drive = source.dq[J_PELVIS].inverse() * source.dq[hip];
    let flex = source.dq[hip].inverse() * source.dq[knee];
    let mut t = weight;
    // Retain the IK reach and velocity budgets, including at 30/120 Hz.
    for _ in 0..8 {
        let thigh = (pelvis * q.slerp(drive, t)).normalize();
        let shin = (thigh * r.slerp(flex, t)).normalize();
        let a = thigh * offset[knee];
        let b = shin * offset[ankle];
        let bend = a.angle_between(b);
        let mid = result.pos[hip] + a;
        let end = mid + b;
        let step = end - result.pos[ankle];
        let dy = (world_rot * step).y;
        let signed = a.cross(b).dot(thigh * Vec3::X).atan2(a.dot(b));
        if (0.055..=2.45).contains(&signed)
            && step.length() <= 0.012
            && backward_room.is_none_or(|room|step.z >= -room)
            && mid.distance(result.pos[knee]) <= 0.013
            && dy >= -0.35 * lift
            && (0.055..=2.45).contains(&bend)
            && previous_bend.is_none_or(|prev| (bend - prev).abs() <= 650_f32.to_radians() * dt)
        {
            result.dq[hip] = thigh;
            result.dq[knee] = shin;
            result.pos[knee] = mid;
            result.pos[ankle] = end;
            result.pos[ankle + 1] += step;
            return t;
        }
        // Contract smoothly near a reach limit instead of choosing
        // between full and half weights on neighboring ticks.
        let ratio = (0.012 / step.length())
            .min(0.013 / mid.distance(result.pos[knee]))
            .min(0.35 * lift / (-dy).max(1e-6))
            .min(match backward_room {
                Some(room) if step.z < 0. => room/(-step.z),
                _ => f32::INFINITY,
            });
        if ratio<=0. {return 0.;}
        t *= if ratio < 1. { 0.98 * ratio } else { 0.5 };
    }
    0.
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bearing_mix_changes_the_trunk_without_moving_the_base_or_rotating_a_held_aim() {
        use super::super::J_L_THIGH;
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let lean = |p: &BipPose| {
            let trunk = p.pos[J_NECK] - p.pos[J_PELVIS];
            trunk.z.atan2(trunk.y).to_degrees()
        };
        let mut a = base.clone();
        WalkPosture::default().apply(&mut a, 0., false);
        assert_eq!(a.pos, base.pos);
        let mut forward = 0.;
        for bearing in [Bearing::Upright, Bearing::Firm, Bearing::Forward, Bearing::Relaxed] {
            for mix in [0., 0.5, 1.] {
                let mut p = base.clone();
                let choice = WalkPosture { bearing, mix, ..Default::default() };
                assert!(choice.valid());
                choice.apply(&mut p, 0., true);
                if mix == 0. { assert_eq!(base.pos, p.pos); assert_eq!(base.dq, p.dq); }
                for j in [J_HEAD, J_L_UARM, J_R_UARM] {
                    assert!(p.dq[j].dot(base.dq[j]).abs() > 0.999999);
                }
                for j in std::iter::once(0).chain(J_L_THIGH..p.pos.len()) {
                    assert_eq!(p.pos[j], base.pos[j]); assert_eq!(p.dq[j], base.dq[j]);
                }
                let mut fk = p.clone();
                fk.solve_fk(&bind);
                assert!(p.pos.iter().zip(fk.pos).all(|(a,b)| a.distance(b) < 1e-5));
                if mix == 1. && bearing == Bearing::Forward { forward = lean(&p); }
                if mix == 1. && bearing == Bearing::Firm { a = p; }
            }
        }
        assert!(forward - lean(&a) > 2.5);
        for v in [-4.1, 8.2, f32::NAN] {
            assert!(!WalkPosture { spine_deg: v, ..Default::default() }.valid());
            assert!(!WalkPosture { neck_deg: v, ..Default::default() }.valid());
        }
    }

    #[test]
    fn carriage_preserves_pitch_response_and_only_bends_the_free_arm() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let trunk = |p: &BipPose| {
            let s = p.pos[J_NECK] - p.pos[J_PELVIS];
            s.z.atan2(s.y)
        };
        for bearing in [Bearing::Upright, Bearing::Firm, Bearing::Relaxed, Bearing::Forward] {
            let style = WalkPosture { bearing, ..Default::default() };
            let mut a = base.clone();
            let mut b = base.clone();
            b.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.028));
            let before = trunk(&b) - trunk(&a);
            style.apply(&mut a, 0., false);
            style.apply(&mut b, 0., false);
            assert!(trunk(&b) - trunk(&a) > before * 0.62);
            assert_eq!(&a.pos[super::super::J_L_THIGH..], &base.pos[super::super::J_L_THIGH..]);
        }
        let mut arm = base.clone();
        let u = J_L_UARM;
        arm.rotate_subtree(u + 1, Quat::from_rotation_x(-0.47));
        let elbow = |p: &BipPose| (p.pos[u+1]-p.pos[u]).angle_between(p.pos[u+2]-p.pos[u+1]);
        for (bearing, delta) in [(Bearing::Firm,6.5_f32),(Bearing::Relaxed,-5.)] {
            let style = WalkPosture { bearing, ..Default::default() };
            let mut a = arm.clone();
            style.free_elbows(&mut a, [0., 0.]);
            assert_eq!(a.pos, arm.pos);
            style.free_elbows(&mut a, [1., 0.]);
            assert!((elbow(&a)-elbow(&arm)-delta.to_radians()).abs()<1e-4);
            assert_eq!(&a.pos[J_R_UARM..], &arm.pos[J_R_UARM..]);
        }
    }

    #[test]
    fn reading_keeps_the_grip_and_converges_both_eyes_on_the_screen() {
        use super::super::{J_L_THIGH, J_LEYE, J_REYE, J_R_HAND};
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let mut p = base.clone();
        assert!(reading_arm(&mut p, &base, &bind, 1.));
        let arm = p.clone();
        let mid = (p.pos[J_LEYE] + p.pos[J_REYE]) * 0.5;
        let aim = mid + Vec3::new(-0.07, -0.315, 0.32);
        assert!(direct_to_screen(&mut p, aim, 0.).is_none());
        assert!(direct_to_screen(&mut p, mid - Vec3::Z, 1.).is_none());
        assert_eq!(p.pos, arm.pos);
        assert!(direct_to_screen(&mut p, aim, 1.).unwrap().is_finite());
        for eye in [J_LEYE, J_REYE] {
            let ray = p.dq[eye] * Vec3::Z;
            assert!(ray.dot((aim - p.pos[eye]).normalize()) > 0.996);
        }
        assert_eq!(p.pos[J_R_HAND], arm.pos[J_R_HAND]);
        for j in std::iter::once(0).chain(J_L_THIGH..p.pos.len()) {
            assert_eq!(p.pos[j], base.pos[j]);
            assert_eq!(p.dq[j], base.dq[j]);
        }
        let mut fk = p.clone();
        fk.solve_fk(&bind);
        assert!(p.pos.iter().zip(fk.pos).all(|(a,b)| a.distance(b) < 1e-5));
    }

    #[test]
    fn chest_and_hands_release_independently_through_a_gaze_or_speed_change() {
        let mut h=History::default();
        let dt=1./60.;
        assert_eq!(h.free_walk(dt,true,true),[1.;2]);
        for (level,gaze) in [(true,false),(false,false),(true,true)] {
            let mut prior=h.relaxed.unwrap();
            for _ in 0..10 {
                let q=h.free_walk(dt,level,gaze);
                for j in 0..2 {
                    assert!((q[j]-prior[j]).abs()<=0.18);
                }
                if level && !gaze {assert_eq!(q[1],1.);}
                prior=q;
            }
            assert_eq!(prior,[level && gaze,level].map(|b|if b{1.}else{0.}));
        }
        assert_eq!(h.free_walk(0.25,false,true),[0.;2]);
    }

    #[test]
    fn instant_stop_releases_only_the_unoccupied_side_and_expires() {
        use super::super::coordination::{Transfer, Walk};
        let sample = FreeSwing {
            transfer: Transfer::new(Walk::Resident, 1.30).unwrap(),
            lean: 1.8, mask: [1.; 2],
        };
        let dt = 1. / 60.;
        let mut h = History::default();
        assert_eq!(h.release_swing(dt, Some(sample), true, [1.; 2]).1, [1.; 2]);
        for tick in 1..=9 {
            let mask = if tick == 1 { [1., 0.] } else { [1.; 2] };
            let (swing, weights) = h.release_swing(dt, None, true, mask);
            if tick <= 8 {
                assert_eq!(swing.unwrap().mask, [1., 0.]);
                assert!(weights[1] > 0. && weights[1] < 1.);
                if tick == 1 { assert!(weights[0] > 0.95); }
            } else {
                assert!(swing.is_none());
                assert_eq!(weights, [0.; 2]);
            }
        }
        h.release_swing(dt, Some(sample), true, [1.; 2]);
        h.cancel_swing();
        assert!(h.release_swing(dt, None, true, [1.; 2]).0.is_none());
    }

    #[test]
    fn lateral_response_keeps_stride_sway_and_reduces_fast_shake() {
        let base = BipPose::bind(&crate::npc_live_motion::canonical_bip_bind());
        for hz in [30, 60, 120] {
            let dt = 1. / hz as f32;
            for (frequency, amplitude, range) in [(1., 0.035, 0.95..1.01), (8., 0.003, 0.43..0.64)] {
                let mut h = History::default();
                let mut energy = 0.;
                for tick in 0..3 * hz {
                    let mut p = base.clone();
                    let phase = std::f32::consts::TAU * frequency * tick as f32 * dt;
                    for v in &mut p.pos {
                        v.x += amplitude * phase.sin();
                    }
                    h.player_spine(&mut p, dt, true);
                    if tick >= 2 * hz {
                        energy += (p.pos[J_HEAD].x / amplitude).powi(2);
                    }
                }
                let ratio = (2. * energy / hz as f32).sqrt();
                assert!(range.contains(&ratio), "{hz} Hz, {frequency} cycles/s, gain {ratio}");
            }
        }
    }

    #[test]
    fn counterbend_keeps_arm_vectors_gaze_and_support_and_releases_on_exit() {
        use super::super::{J_L_THIGH, J_SPINE1};
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut base = BipPose::bind(&bind);
        base.rotate_subtree(J_NECK, Quat::from_rotation_y(0.16));
        base.rotate_subtree(J_HEAD, Quat::from_rotation_z(0.06));
        base.rotate_subtree(J_R_UARM, Quat::from_rotation_x(-0.22));
        base.rotate_subtree(J_L_UARM + 1, Quat::from_rotation_x(-0.47));
        for sign in [-1., 1.] {
            let dt = 1. / 60.;
            let mut h = History::default();
            for _ in 0..60 {
                h.sway.apply(&mut base.clone(), dt, true);
            }
            let mut before = base.clone();
            for v in &mut before.pos {
                v.x += sign * 0.032;
            }
            let mut p = before.clone();
            h.sway.apply(&mut p, dt, true);
            let roll = h.sway.offset;
            assert!((1.4..=1.501).contains(&(sign * roll.to_degrees())));
            assert!((p.dq[J_SPINE].to_scaled_axis().z - 0.70 * roll).abs() < 1e-5);
            assert!((p.dq[J_SPINE1].to_scaled_axis().z - roll).abs() < 1e-5);
            let shift = p.pos[J_HEAD] - before.pos[J_HEAD];
            assert!((0.006..0.008).contains(&(-sign * shift.x)));
            for j in J_SPINE2..J_L_THIGH {
                assert!(p.dq[j].dot(before.dq[j]).abs() > 0.999999);
                assert!((p.pos[j] - before.pos[j]).distance(shift) < 1e-5);
            }
            for j in std::iter::once(J_PELVIS).chain(J_L_THIGH..p.pos.len()) {
                assert_eq!(p.pos[j], before.pos[j]);
                assert_eq!(p.dq[j], before.dq[j]);
            }
            let mut fk = p.clone();
            fk.solve_fk(&bind);
            assert!(p.pos.iter().zip(fk.pos).all(|(a,b)| a.distance(b) < 1e-5));
            h.sway.apply(&mut base.clone(), dt, false);
            assert!(h.sway.lateral.is_none() && (0.7..0.9).contains(&(h.sway.offset / roll)));
            for cut in [0., 0.11, f32::NAN] {
                let mut state = h.sway;
                let mut raw = before.clone();
                state.apply(&mut raw, cut, true);
                state.apply(&mut raw, dt, true);
                assert_eq!(raw.pos, before.pos);
                assert_eq!(raw.dq, before.dq);
            }
            let mut invalid = before.clone();
            invalid.pos[J_SPINE2] = before.pos[J_SPINE];
            let mut state = h.sway;
            state.apply(&mut invalid, dt, true);
            assert!(state.lateral.is_none() && state.offset == 0.);
            h.cancel_player_sway();
            assert!(h.sway.lateral.is_none() && h.sway.offset == 0.);
        }
    }

    #[test]
    fn a_player_clip_change_leaves_the_support_and_the_original_look_intact() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut p = BipPose::bind(&bind);
        p.pos[J_PELVIS] = Vec3::Y;
        for (k, height) in [(J_SPINE,1.06), (super::super::J_SPINE1,1.18),
                (J_SPINE2,1.36), (J_NECK,1.51), (J_HEAD,1.61)] {
            p.pos[k] = Vec3::new(0.,height,0.03*(height-1.));
        }
        p.dq[J_HEAD] = Quat::from_rotation_y(0.21);
        for hz in [30,60,120] {
            let dt=1./hz as f32;
            let mut h=History::default();
            for _ in 0..hz {
                h.player_spine(&mut p.clone(), dt,true);
            }
            let mut cut = p.clone();
            cut.rotate_subtree(J_SPINE,Quat::from_rotation_x(0.097));
            let original = cut.clone();
            h.player_spine(&mut cut,dt,true);
            let before=original.pos[J_HEAD].z-p.pos[J_HEAD].z;
            let now=cut.pos[J_HEAD].z-p.pos[J_HEAD].z;
            assert!((0.12..0.70).contains(&(now/before)));
            for j in [J_HEAD,J_L_UARM,J_R_UARM] {
                assert!(cut.dq[j].dot(original.dq[j]).abs()>0.999999);
            }
            assert_eq!(cut.pos[J_PELVIS],original.pos[J_PELVIS]);
            assert_eq!(cut.pos[47..],original.pos[47..]);
            assert_eq!(cut.dq[47..],original.dq[47..]);
            let last=h.glide.offset;
            h.player_spine(&mut original.clone(),dt,false);
            assert!(h.glide.forward.is_none());
            assert!(h.glide.offset.abs()<last.abs() && h.glide.offset * last > 0.);
            for _ in 0..hz {
                h.player_spine(&mut original.clone(),dt,false);
            }
            assert_eq!(h.glide.offset,0.);
            let mut after=original.clone();
            h.player_spine(&mut after,0.11,true);
            assert_eq!(after.pos,original.pos);
        }
    }

    #[test]
    fn shoulders_can_roll_under_the_gaze_while_the_legs_and_heading_stay_put() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        for hz in [30, 60, 120] {
            for dir in [-1., 1.] {
                let mut h = History::default();
                let mut p = BipPose::bind(&bind);
                let aim = Quat::from_rotation_y(0.19) * Quat::from_rotation_x(0.08);
                p.dq[J_HEAD] = aim;
                let dt = 1. / hz as f32;
                h.steady_view(&mut p, dt, true);
                let mut moving = p.clone();
                moving.dq[J_HEAD] = aim * Quat::from_rotation_z(0.078 * dir);
                let before = moving.clone();
                h.steady_view(&mut moving, dt, true);
                let visible = (aim.inverse() * moving.dq[J_HEAD]).to_scaled_axis().z * dir;
                assert!((0.047..0.069).contains(&visible));
                assert!((moving.dq[J_HEAD] * Vec3::Z).distance(aim * Vec3::Z) < 1e-5);
                assert!(moving.pos[J_HEAD].distance(before.pos[J_HEAD]) < 0.003);
                for j in [0, 1, 3, 10, 29, 47, 48, 49, 50, 51, 52, 53, 54] {
                    assert_eq!(moving.pos[j], before.pos[j]);
                    assert_eq!(moving.dq[j], before.dq[j]);
                }
                for _ in 0..hz*3 {
                    moving = before.clone();
                    h.steady_view(&mut moving, dt, true);
                }
                assert!(moving.dq[J_HEAD].dot(before.dq[J_HEAD]).abs() > 0.999999);
                h.steady_view(&mut moving, dt, false);
                assert!(h.bank.is_none());
            }
        }
    }

    #[test]
    fn brake_softens_back_pitch_without_moving_support_or_steering_the_head() {
        let mut h = History::default();
        let mut base = BipPose::bind(&crate::npc_live_motion::canonical_bip_bind());
        base.pos[J_PELVIS] = Vec3::Y;
        base.pos[J_SPINE] = Vec3::Y * 1.12;
        base.pos[super::super::J_SPINE1] = Vec3::Y * 1.23;
        base.pos[J_SPINE2] = Vec3::Y * 1.38;
        base.dq[J_HEAD] = Quat::from_rotation_y(0.54);
        let rot = Quat::from_rotation_y(1.8) * Quat::from_rotation_x(-0.06);
        let mut prev = 0.;
        for _ in 0..12 {
            let mut p = base.clone();
            h.track_chest(&mut p, rot, Some((false, 1.)), 1., 1./60., 0.65);
            let dz = p.pos[J_SPINE2].z;
            assert!(dz > prev && dz < 0.26 * 1.5_f32.to_radians());
            prev = dz;
            assert_eq!(p.pos[J_PELVIS], base.pos[J_PELVIS]);
            assert_eq!(p.pos[47..], base.pos[47..]);
            assert!(p.dq[J_HEAD].dot(base.dq[J_HEAD]).abs() > 0.999999);
        }
        assert!(prev > 0.004);
    }

    #[test]
    fn brake_pitch_does_not_leak_into_other_motion_or_push_an_upright_chest() {
        let mut base = BipPose::bind(&crate::npc_live_motion::canonical_bip_bind());
        base.pos[J_PELVIS] = Vec3::Y;
        base.pos[J_SPINE] = Vec3::Y * 1.12;
        base.pos[J_SPINE2] = Vec3::Y * 1.38;
        for (walk, speed, pitch) in [
            (None, 0.7, -0.06), (Some((false, 0.)), 0.7, -0.06),
            (Some((false, 1.)), 0., -0.06), (Some((false, 1.)), 0.32, -0.06),
            (Some((false, 1.)), 0.7, 0.03),
        ] {
            let mut h = History::default();
            h.brake_pitch = 0.02;
            let mut p = base.clone();
            h.track_chest(&mut p, Quat::from_rotation_x(pitch), walk, 1., 1./60., speed);
            assert_eq!(p.pos, base.pos);
            assert_eq!(p.dq, base.dq);
            assert_eq!(h.brake_pitch, 0.);
        }
    }

    #[test]
    fn a_turn_can_keep_the_chest_over_a_step_without_taking_away_the_look() {
        let bind=crate::npc_live_motion::canonical_bip_bind();
        for yaw in [0., 1.8, -2.6] {
            let mut h=History::default();
            let mut p=BipPose::bind(&bind);
            p.pos[J_PELVIS]=Vec3::Y;
            p.pos[J_SPINE]=Vec3::Y*1.12;
            p.pos[super::super::J_SPINE1]=Vec3::Y*1.23;
            p.pos[J_SPINE2]=Vec3::new(0.,1.38,-0.017);
            p.dq[J_HEAD]=Quat::from_rotation_y(0.54);
            let before=p.clone();
            let rot=Quat::from_rotation_y(yaw);
            h.track_chest(&mut p,rot,Some((true,1.)),1.8,1./60.,0.);
            assert!(p.pos[J_SPINE2].z > -0.010 && p.pos[J_SPINE2].z < 0.003);
            assert!(p.dq[J_HEAD].dot(before.dq[J_HEAD]).abs()>0.999999);
            assert_eq!(p.pos[J_PELVIS],before.pos[J_PELVIS]);
            assert_eq!(p.pos[47..],before.pos[47..]);
            for mask in [Some((true,0.)),None] {
                p=before.clone();
                h.track_chest(&mut p,rot,mask,1.8,1./60.,0.);
                assert_eq!(p.pos,before.pos);
            }
        }
    }

    #[test]
    fn free_gaze_uses_measured_load_and_releases_to_attention_without_moving_the_body() {
        for hz in [30.,60.,120.] {
            for player in [false,true] {
                let dt=1./hz;
                let mut history=History::default();
                let mut pose=BipPose::default();
                pose.dq.fill(Quat::IDENTITY);
                pose.pos[J_HEAD]=Vec3::Y*1.64;
                pose.pos[J_NECK]=Vec3::Y*1.52;
                let mut base=pose.clone();
                history.free_view(&mut base,dt,Some(player),true,1.3);
                assert_eq!(base.dq,pose.dq);
                for _ in 0..(hz*0.5) as usize {
                    let mut p=pose.clone();
                    history.free_view(&mut p,dt,Some(player),true,1.3);
                    assert_eq!(p.dq,pose.dq);
                }
                let mut input=pose.clone();
                for p in &mut input.pos {p.x+=0.032;p.y+=0.019;}
                let mut current=input.clone();
                for _ in 0..(hz*0.1)as usize {
                    current=input.clone();
                    history.free_view(&mut current,dt,Some(player),true,1.3);
                }
                let forward=current.dq[J_HEAD]*Vec3::Z;
                assert!(forward.x< -0.005 && forward.y< -0.003);
                assert!(forward.x> -0.031 && forward.y> -0.044);
                for j in [J_PELVIS,J_SPINE2,J_L_UARM,J_R_UARM,47,48,49,50,51,52,53,54] {
                    assert_eq!(input.pos[j],current.pos[j]);
                    assert_eq!(input.dq[j],current.dq[j]);
                }
                let mut ending=history.clone();
                for _ in 0..(hz*0.15)as usize {
                    let mut p=input.clone();
                    ending.free_view(&mut p,dt,Some(player),false,0.5);
                }
                assert!(ending.focus.is_none());
                let mut direct=input.clone();
                direct.dq[J_HEAD]=Quat::from_rotation_y(0.2);
                let mut goal=direct.clone();
                history.free_view(&mut goal,dt,None,true,1.3);
                assert_eq!(direct.dq,goal.dq);
                assert!(history.focus.is_none());
                history.free_view(&mut goal,dt,Some(player),true,1.3);
                assert_eq!(direct.dq,goal.dq);
                history.free_view(&mut goal,0.2,Some(player),true,1.3);
                assert!(history.focus.is_none());
            }
        }
    }

    #[test]
    fn steady_view_softens_a_cut_and_leaves_a_requested_look_alone() {
        for hz in [30.,60.,120.] {
            let mut h=History::default();
            let mut p=BipPose::default();
            p.dq[J_HEAD]=Quat::IDENTITY;
            h.steady_view(&mut p,1./hz,true);
            p.dq[J_HEAD]=Quat::from_rotation_y(0.17)*Quat::from_rotation_x(-0.061);
            let before=p.clone();
            h.steady_view(&mut p,1./hz,true);
            let f=p.dq[J_HEAD]*Vec3::Z;
            let correction=0.061-f.y.asin();
            assert!(correction>0. && correction<=0.9_f32.to_radians());
            assert!((f.x.atan2(f.z)-0.17).abs()<1e-6);
            assert_eq!(p.pos[J_HEAD],before.pos[J_HEAD]);
            assert_eq!(p.dq[J_NECK],before.dq[J_NECK]);
            let mut gaze=before.clone();
            h.steady_view(&mut gaze,1./hz,false);
            assert_eq!(gaze.dq,before.dq);
            assert!(h.horizon.is_none());
            h.steady_view(&mut gaze,1./hz,true);
            assert_eq!(gaze.dq,before.dq);
        }
    }

    #[test]
    fn free_hand_entry_and_exit_are_continuous_across_gait_changes() {
        for hz in [30.,60.,120.] {
            let dt = 1./hz;
            let mut h = History::default();
            assert_eq!(h.player_free_weight(dt,true,false),0.);
            let mut previous = 0.;
            for _ in 0..(hz as usize/4) {
                let v = h.player_free_weight(dt,true,true);
                assert!(v>=previous && v-previous<=1.51*dt/0.14);
                previous = v;
            }
            assert_eq!(previous,1.);
            let v = h.player_free_weight(dt,true,false);
            assert!(v>0.6 && v<1.);
            assert_eq!(h.player_free_weight(dt,false,true),0.);
            assert!(h.player_free_weight(dt,true,true)<0.20);
        }
    }

    #[test]
    fn forearm_carry_is_local_to_one_free_chain_and_resets_on_a_cut() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let a = J_L_UARM;
        let mut rest = BipPose::bind(&bind);
        rest.pos[a+1] = rest.pos[a] + Vec3::NEG_Y * 0.30;
        rest.pos[a+2] = rest.pos[a+1] + Quat::from_rotation_x(-0.76) * (Vec3::NEG_Y * 0.26);
        for hz in [30.,60.,120.] {
            let mut h = History::default();
            let mut first = rest.clone();
            h.player_arm_carry(&mut first,1./hz,[1.,0.],0.026);
            assert_eq!(&first.pos[J_R_UARM-1..],&rest.pos[J_R_UARM-1..]);
            assert_eq!(&first.pos[..=a],&rest.pos[..=a]);
            let bend = |p: &BipPose| (p.pos[a+1]-p.pos[a]).angle_between(p.pos[a+2]-p.pos[a+1]);
            assert!(bend(&first) < 0.67 && bend(&first) > 0.62);
            let mut next = rest.clone();
            next.rotate_subtree(a,Quat::from_rotation_x(-1.5/hz));
            let mut fresh = next.clone();
            h.player_arm_carry(&mut next,1./hz,[1.,0.],0.026);
            assert!(bend(&next)<bend(&first) && bend(&next)>0.55);
            assert!((next.pos[a+2].distance(next.pos[a+1])-0.26).abs()<1e-6);
            let no_carry = fresh.clone();
            h.player_arm_carry(&mut fresh,1./hz,[0.;2],0.026);
            assert_eq!(no_carry.pos,fresh.pos);
            assert_eq!(no_carry.dq,fresh.dq);
            // Compare identical inputs, and require the reset to be
            // independent of the two sampled hanging arm angles.
            let mut reference = no_carry.clone();
            History::default().player_arm_carry(&mut reference,1./hz,[1.,0.],0.026);
            h.player_arm_carry(&mut fresh,1./hz,[1.,0.],0.026);
            assert!((bend(&first)-bend(&fresh)).abs()<1e-5);
            assert_eq!(fresh.pos,reference.pos);
            assert_eq!(fresh.dq,reference.dq);
            h.player_arm_carry(&mut fresh,1./hz,[0.;2],0.026);
            let mut fresh = rest.clone();
            h.player_arm_carry(&mut fresh,1./hz,[1.,0.],0.026);
            assert!((bend(&first)-bend(&fresh)).abs()<1e-5);
            assert_eq!(fresh.pos,first.pos);
            assert_eq!(fresh.dq,first.dq);
            h.player_arm_carry(&mut fresh,0.2,[1.,0.],0.026);
            assert!(h.free_arms[0].pitch.is_none());
        }
    }

    #[test]
    fn free_fingers_preserve_the_thumb_opposite_arm_and_knuckles() {
        use super::super::{J_L_HAND,J_R_HAND};
        let bind=crate::npc_live_motion::canonical_bip_bind();
        let mut p=BipPose::bind(&bind);
        let before=p.clone();
        release_digits(&mut p,[1.,0.]);
        assert_eq!(&p.dq[..J_L_HAND+4],&before.dq[..J_L_HAND+4]);
        assert_eq!(&p.dq[J_R_HAND-3..],&before.dq[J_R_HAND-3..]);
        for finger in 0..4 {
            let first=J_L_HAND+4+3*finger;
            assert_eq!(p.pos[first],before.pos[first]);
            assert!(p.dq[first].dot(before.dq[first]).abs()<0.99999);
        }
        let mut fk=p.clone();
        fk.solve_fk(&bind);
        assert!(p.pos.iter().zip(fk.pos).all(|(a,b)|a.distance(b)<1e-5));
    }

    #[test]
    fn abrupt_stop_releases_the_trunk_but_never_delays_the_root() {
        for hz in [30., 60., 120.] {
            let dt = 1. / hz;
            let mut bio = History::default();
            let mut controller = crate::locomotion::LocomotionState::default();
            controller.active_stride_m = 1.30;
            let walk = Gait::for_motion(&controller, 1.3, 0., None, false);
            let still = Gait::for_motion(&controller, 0., 0., None, false);
            assert_eq!(bio.settle(walk, dt, true).counter_weight, walk.counter_weight);
            let stop = bio.settle(still, dt, true);
            assert!(stop.counter_weight > 0.75 && stop.lean_deg > 1.);
            assert_eq!(stop.stride_m, 0.);
            assert_eq!(stop.cadence_spm, 0.);
            assert_eq!(stop.movement, "idle");
            for _ in 1..(hz as u32 / 2) {
                bio.settle(still, dt, true);
            }
            assert!(bio.settle(still, dt, true).counter_weight < 0.006);
            bio.settle(walk, dt, true);
            assert_eq!(bio.settle(still, dt, false).counter_weight, 0.);
            assert_eq!(bio.settle(still, dt, true).lean_deg, 0.);
            bio.settle(walk, dt, true);
            assert_eq!(bio.settle(still, 1., true).lean_deg, 0.);
        }
    }

    #[test]
    fn cadence_counts_both_steps() {
        let mut c = crate::locomotion::LocomotionState::default();
        c.active_stride_m = 1.34;
        let g = Gait::for_motion(&c, 1.25, 0., None, false);
        assert!((g.cadence_spm - 111.94).abs() < 0.02 && g.level_walk);
        assert!(g.lag_s[0] < g.lag_s[1] && g.lag_s[1] < g.lag_s[2]);
        let stairs = Gait::for_motion(&c, 0.5, 0., Some((0.15, 0.30)), false);
        assert!(!stairs.level_walk && (stairs.cadence_spm - 100.).abs() < 0.01);
        assert_eq!(Gait::for_motion(&c, 0., 0., None, false).cadence_spm, 0.);
    }
    #[test]
    fn release_precedes_recovery() {
        let mut p = BipPose::default();
        let k = super::super::J_L_THIGH;
        let mut offset = [Vec3::ZERO; 55];
        offset[k + 1] = Vec3::NEG_Y * 0.40;
        offset[k + 2] = Vec3::NEG_Y * 0.39;
        p.dq[k + 1] = Quat::from_rotation_x(0.5);
        p.pos[k + 1] = offset[k + 1];
        p.pos[k + 2] = p.pos[k + 1] + p.dq[k + 1] * offset[k + 2];
        let mut source = p.clone();
        source.rotate_subtree(k, Quat::from_rotation_x(-0.01));
        let ankle = p.pos[k + 2];
        let mut back=p.clone();
        back.rotate_subtree(k, Quat::from_rotation_x(0.01));
        assert!(back.pos[k+2].z < ankle.z);
        assert_eq!(recover(&mut p,&back,k,&offset,0.04,0.15,1./60.,Some(0.5),Quat::IDENTITY,Some(0.)),0.);
        assert_eq!(p.pos[k+2],ankle);
        for (lift, time) in [(0., 0.2), (0.04, 0.065)] {
            assert_eq!(
                recover(
                    &mut p,
                    &source,
                    k,
                    &offset,
                    lift,
                    time,
                    1. / 60.,
                    Some(0.5),
                    Quat::IDENTITY, None
                ),
                0.
            );
            assert_eq!(ankle, p.pos[k + 2]);
        }
        assert!(
            recover(
                &mut p,
                &source,
                k,
                &offset,
                0.04,
                0.15,
                1. / 60.,
                Some(0.5),
                Quat::IDENTITY, None
            ) > 0.99
        );
        assert!(p.pos[k + 2].distance(source.pos[k + 2]) < 1e-5);
    }
    #[test]
    fn reverse_elbow_is_not_valid_flexion() {
        let mut p = BipPose::default();
        let k = J_R_UARM;
        p.pos[k + 1] = Vec3::NEG_Y;
        p.pos[k + 2] = p.pos[k + 1] + Quat::from_rotation_x(0.2) * Vec3::NEG_Y;
        limits(&mut p);
        let v = p.pos[k + 2] - p.pos[k + 1];
        assert!(Vec3::NEG_Y.cross(v).dot(Vec3::NEG_X) > 0.);
        assert!((v.angle_between(Vec3::NEG_Y).to_degrees() - 4.3).abs() < 0.01);
    }
    #[test]
    fn wrist_only_keeps_elbows_and_finger_shape() {
        for (upper, dev, cap) in [(J_R_UARM, 21.88_f32, 20.), (J_L_UARM, -29.9, 30.)] {
            let mut p = BipPose::default();
            let hand = upper + 2;
            let arm = Vec3::NEG_Y;
            // Straight elbows deliberately distinguish this from the full solver.
            p.pos[upper + 1] = arm * 0.28;
            p.pos[hand] = arm * 0.54;
            let (s, c) = dev.to_radians().sin_cos();
            let (u, v) = 11.3_f32.to_radians().sin_cos();
            let palm = (arm * v + Vec3::Z * u) * c + Vec3::X * s;
            let side = Quat::from_rotation_arc(arm, palm) * Vec3::X;
            p.pos[hand + 7] = p.pos[hand] + palm * 0.08;
            p.pos[hand + 4] = p.pos[hand + 7] + side * 0.03;
            p.pos[hand + 13] = p.pos[hand + 7] - side * 0.03;
            let before = p.clone();
            wrist_limits(&mut p);
            let (_, _, _, _, bend, d) = wrist(&p, hand).unwrap();
            assert!(((d.to_degrees() / cap).hypot(bend.to_degrees() / 60.) - 1.).abs() < 1e-4);
            assert_eq!(p.pos[hand], before.pos[hand]);
            for j in 0..p.pos.len() {
                if (hand..=hand + 15).contains(&j) {
                    let local = p.dq[hand].inverse() * (p.pos[j] - p.pos[hand]);
                    assert!(local.distance(before.pos[j] - before.pos[hand]) < 1e-6);
                } else {
                    assert_eq!(p.pos[j], before.pos[j]);
                    assert_eq!(p.dq[j], before.dq[j]);
                }
            }
        }
    }

    #[test]
    fn coupled_limit_preserves_forearm_axes() {
        for dev in [20_f32, -30.] {
            let mut p = BipPose::default();
            let k = J_R_UARM;
            let h = k + 2;
            let arm = Vec3::NEG_Y;
            let radial = Vec3::X;
            let normal = arm.cross(radial);
            let (s, c) = dev.to_radians().sin_cos();
            let (a, b) = 40_f32.to_radians().sin_cos();
            let palm = (arm * b + normal * a) * c + radial * s;
            let side = Quat::from_rotation_arc(arm, palm) * radial;
            p.pos[k + 1] = arm;
            p.pos[h] = arm * 2.;
            p.pos[h + 7] = p.pos[h] + palm;
            p.pos[h + 4] = p.pos[h + 7] + side;
            p.pos[h + 13] = p.pos[h + 7] - side;
            limits(&mut p);
            let (_, _, _, _, bend, d) = wrist(&p, h).unwrap();
            assert!(((d.to_degrees() / dev).hypot(bend.to_degrees() / 60.) - 1.).abs() < 1e-4);
            let target = p.pos[h + 7];
            limits(&mut p);
            assert!(p.pos[h + 7].distance(target) < 1e-5);
        }
    }
    #[test]
    fn saturates_elbow_and_wrist_with_rigid_links() {
        let mut p = BipPose::default();
        let k = J_L_UARM;
        let h = k + 2;
        p.pos[k + 1] = Vec3::NEG_Y;
        p.pos[h] = -Vec3::Y * 2.;
        p.pos[h + 7] = p.pos[h] + Vec3::X;
        p.pos[h + 4] = p.pos[h] + Vec3::X + Vec3::Y;
        p.pos[h + 13] = p.pos[h] + Vec3::X - Vec3::Y;
        limits(&mut p);
        let arm = p.pos[h] - p.pos[k + 1];
        assert!((arm.length() - 1.).abs() < 1e-5);
        assert!((arm.angle_between(Vec3::NEG_Y).to_degrees() - 4.3).abs() < 0.02);
        let (_, _, _, _, bend, dev) = wrist(&p, h).unwrap();
        assert!(bend.abs() < 0.01 && dev.to_degrees().abs() <= 30.01);
    }
}
