// SPDX-License-Identifier: Apache-2.0
//! Coupling for unoccupied fitted walks. Reconstruct the current transfer
//! from the actual pose and the tread targets. No extra oscillator or hidden
//! playback time. The contact pass retains both ankle targets and the toes.

use super::{
    BipPose, J_HEAD, J_L_CLAV, J_L_FARM, J_L_THIGH, J_L_UARM, J_LEYE, J_NECK, J_PELVIS, J_R_CLAV,
    J_R_FARM, J_R_THIGH, J_R_UARM, J_REYE, J_SPINE, J_SPINE1, J_SPINE2, smoothstep,
};
use glam::{Quat, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Walk {
    Resident,
    Player,
    Everyday,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Transfer {
    walk: Walk,
    gain: f32,
    speed: f32,
    neutral_y: f32,
    arm_delta: [f32; 2],
    pub(super) player_arm_free: f32,
}

impl Transfer {
    pub(super) fn new(walk: Walk, speed: f32) -> Option<Self> {
        let gain = smoothstep(0.32, 1.02, speed) * (1. - smoothstep(1.65, 2.4, speed));
        (gain > 0.).then_some(Self {
            walk,
            gain,
            speed,
            neutral_y: 0.,
            arm_delta: [0.; 2],
            player_arm_free: 0.,
        })
    }

    /// Restore part of the height lost when a captured player step
    /// transfers to the fitted leg lengths. Reserve flexion for impact
    /// and preserve both ankle goals. The neutral height scales with the
    /// individual actor. This term vanishes near upright stance.
    fn loading(self, height: f32, space: [f32; 2], behind: [f32; 2]) -> f32 {
        if self.walk != Walk::Player || self.neutral_y <= 0. {
            return 0.;
        }
        let h = self.neutral_y;
        let short = (0.958 * h - height).max(0.);
        let want = 0.64 * self.gain * short * short / (short + 0.014 * h);
        // Smooth minimum of fitted reach on the two sides, with a
        // reserve near extension. The result never exceeds either side.
        let [a, b] = space;
        let shoulder = 0.026 * h;
        let blend = (shoulder - (a - b).abs()).max(0.);
        // With the trailing knee still flexed the leading leg can accept
        // the torso before it drops to meet the next short step. Share
        // a little extension only if the other side has room. A short
        // transfer or a forward-reaching leg keeps its impact reserve.
        let rear = usize::from(behind[1] > behind[0]);
        let motion = smoothstep(0.35, 0.53, behind[rear] / h)
            * smoothstep(0.012, 0.041, (space[1 - rear] - space[rear]) / h)
            * smoothstep(0.024, 0.061, short / h);
        let reserve = (0.020 - 0.006 * motion * self.gain) * h;
        let room = (a.min(b) - blend * blend / (4. * shoulder) - reserve).max(0.);
        let scale = (room * room).hypot(want * want).sqrt();
        if scale > 1e-6 {
            room * want / scale
        } else {
            0.
        }
    }

    pub(super) fn fitted(mut self, y: f32) -> Self {
        if y.is_finite() {
            self.neutral_y = y;
        }
        self
    }

    /// Move the hip joint centres before the rigid two-link leg solve.
    /// Keep the shoulder line independent of pelvic yaw and the ankle
    /// goals inside the fitted reach.
    pub(super) fn apply(
        self,
        p: &mut BipPose,
        targets: [Vec3; 2],
        drop: f32,
        limit: impl Fn(usize, Vec3) -> Option<f32>,
    ) -> Option<f32> {
        let pelvis = p.pos[J_PELVIS];
        let across = p.pos[J_L_THIGH] - p.pos[J_R_THIGH];
        let width = across.length().clamp(0.12, 0.24);
        let feet = targets[1] - targets[0];
        let weight = self.gain;
        let side = |a: f32| a.tanh();
        let (lateral, roll, yaw, chest) = if self.walk == Walk::Resident {
            // This controller already travels laterally. Pelvic drop
            // leads peak lateral travel on the newly unsupported side.
            let axial = (-across.z).atan2(across.x);
            let support = side(0.82 * pelvis.x / (0.196 * width) - 0.60 * axial / 0.068);
            let tilt = across.y.atan2(across.x.hypot(across.z));
            let roll = (0.070 * support - tilt).clamp(-0.086, 0.086) * 0.84;
            (0., roll, 0., -0.024 * support)
        } else {
            // On the player and recorded Everyday gait the authored pelvis
            // rolls over the shoe but recentres too early. Read the forward
            // thigh after toe release as well as the ankle height difference.
            let left = (p.pos[J_L_THIGH + 1] - p.pos[J_L_THIGH]).normalize_or(Vec3::NEG_Y);
            let right = (p.pos[J_R_THIGH + 1] - p.pos[J_R_THIGH]).normalize_or(Vec3::NEG_Y);
            let support = side(feet.y / (0.745 * width) + 0.70 * (right.z - left.z));
            let yaw = 0.025 * side(feet.z / (2.2 * width));
            (0.085 * width * support, 0., yaw, 0.)
        };
        let rot = Quat::from_rotation_y(weight * yaw) * Quat::from_rotation_z(weight * roll);
        let shift = Vec3::X * (lateral * weight);
        let mut y = drop;
        let mut bounds = [0.; 2];
        for (i, hip) in [J_L_THIGH, J_R_THIGH].into_iter().enumerate() {
            let centre = pelvis + shift + rot * (p.pos[hip] - pelvis);
            let room = limit(hip, centre - targets[i])?;
            if !room.is_finite() {
                return None;
            }
            bounds[i] = room;
            y = y.min(room);
        }
        y += self.loading(
            pelvis.y + y,
            bounds.map(|room| room - y),
            targets.map(|ankle| pelvis.z - ankle.z),
        );
        p.rotate_subtree(J_PELVIS, rot);
        // Keep the natural change of angle between the shoulder line
        // and the hips. Share chest lean up the spine so the torso
        // does not hinge only at its base. Preserve neck and eye aim.
        let lean = weight * chest;
        if lean != 0. {
            p.rotate_subtree(J_SPINE, Quat::from_rotation_z(0.40 * lean) * rot.inverse());
            for joint in [J_SPINE1, J_SPINE2] {
                p.rotate_subtree(joint, Quat::from_rotation_z(0.30 * lean));
            }
        } else {
            p.rotate_subtree(J_SPINE, rot.inverse());
        }
        p.rotate_subtree(J_NECK, Quat::from_rotation_z(-0.74 * weight * chest));
        for joint in &mut p.pos {
            *joint += shift;
        }
        self.upper(p);
        Some(y)
    }

    pub(super) fn label(self) -> &'static str {
        match self.walk {
            Walk::Resident => "resident",
            Walk::Player => "player",
            Walk::Everyday => "everyday",
        }
    }

    pub(super) fn player(self) -> bool {
        self.walk == Walk::Player
    }

    /// On a long trailing step a new match can lift the sole but
    /// briefly leave the ankle behind the advancing hip. Share a small
    /// fraction of travel with the first released sample. The following
    /// two-link reach and bend checks still own the final target.
    pub(super) fn lead_release(
        self,
        dt: f32,
        reach: f32,
        trailing: f32,
        travel: f32,
        lift: f32,
    ) -> f32 {
        if !self.player() || !(1e-4..=0.1).contains(&dt) || reach < 0.1 {
            return 0.;
        }
        let step = self.speed * dt;
        self.gain
            * smoothstep(0.50, 0.58, trailing / reach)
            * smoothstep(0.008, 0.012, lift)
            * (2. * step / 3. - travel).clamp(0., 0.25 * step)
    }

    /// The sole has left the floor. A change of source can turn the
    /// toe lever almost twice as quickly as it was rolling, briefly
    /// cancelling the ankle's advance. Share that turn over early
    /// swing. Only act on increasing pitch toward the back of the leg.
    pub(super) fn release_pitch(
        self,
        previous: Vec3,
        now: Vec3,
        rear: f32,
        lift: f32,
        elapsed: f32,
        dt: f32,
    ) -> f32 {
        if !self.player()
            || !(1e-4..=0.1).contains(&dt)
            || previous.y >= 0.
            || now.y >= 0.
            || lift <= 0.012
            || elapsed <= 0.
            || elapsed >= 0.10
        {
            return 0.;
        }
        let angle = |v: Vec3| (-v.z).atan2(-v.y);
        let step = angle(now) - angle(previous);
        let extra = (step - 420_f32.to_radians() * dt).clamp(0., 4_f32.to_radians());
        let near_vertical = smoothstep(0.55, 0.85, -now.normalize_or_zero().y);
        let free = smoothstep(0.012, 0.028, lift)
            * smoothstep(0.26, 0.43, rear)
            * (1. - smoothstep(0.058, 0.1, elapsed));
        -0.76 * self.gain * free * near_vertical * extra
    }

    /// A forward heel can stall just above the floor when the source
    /// moves from one sampled lift to the next. Carry part of the
    /// descent through that last airborne sample. No new contact,
    /// lateral travel or rotation is prescribed here.
    pub(super) fn heel_descent(
        self,
        dt: f32,
        ahead: f32,
        lift: f32,
        dy: f32,
        reach: f32,
        length: f32,
    ) -> f32 {
        if self.walk != Walk::Resident || !(1e-4..=0.1).contains(&dt) || reach < 0.1 {
            return 0.;
        }
        let lead = smoothstep(0.29, 0.36, ahead / reach);
        let hover = smoothstep(0.002, 0.008, lift) * (1. - smoothstep(0.012, 0.015, lift));
        let reserve = 0.5 * (reach - length - 0.003);
        self.gain
            * lead
            * hover
            * (dy + 0.20 * self.speed * dt)
                .min(0.32 * lift)
                .min(reserve)
                .max(0.)
    }

    /// A matched leading step can lower the body in two samples just
    /// before contact. Share fast descent with the remaining extension
    /// of the rear leg. No absolute height target or change to the head
    /// or either ankle. Both knees keep some room for weight acceptance.
    pub(super) fn share_descent(
        self,
        behind: f32,
        length: f32,
        room: f32,
        down: f32,
        dt: f32,
    ) -> f32 {
        if !self.player()
            || !(1e-4..=0.1).contains(&dt)
            || length <= 0.1
            || behind <= 0.36 * length
            || room <= 0.014 * length
            || down <= 0.
        {
            return 0.;
        }
        let available = room - 0.014 * length;
        let limit = 0.48 * length * dt;
        let extra = down - limit;
        let soft = 0.24 * limit;
        let blend = (soft - extra.abs()).max(0.);
        let want = extra.max(0.) + blend * blend / (4. * soft);
        let scale = (available * available).hypot(want * want).sqrt();
        if scale <= 1e-6 {
            return 0.;
        }
        self.gain * smoothstep(0.36, 0.48, behind / length) * available * want / scale
    }

    /// At midstance a controller lock can request the full extension
    /// reserve in a single sample. Follow the planted knee's previous
    /// span over the *current* horizontal separation. Only the span has
    /// inertia. The support arc, forward travel and ankle goals stay live.
    pub(super) fn support_crest(
        self,
        leg: Vec3,
        links: [f32; 2],
        prior_bend: f32,
        free_lift: f32,
        room: [f32; 2],
        dt: f32,
    ) -> f32 {
        let [a, b] = links;
        let length = a + b;
        if !self.player() || length <= 0.1 || leg.y <= 0. || !dt.is_finite() || dt <= 0. {
            return 0.;
        }
        // The controller starts reserving reach at 97.4% extension.
        // Fade out over twice that reserve, before the trailing arc.
        let z = leg.z / length;
        let amount = self.gain
            * smoothstep(0.002, 0.016, free_lift)
            * smoothstep(-0.31, -0.07, z)
            * (1. - smoothstep(0.13, 0.36, z))
            * smoothstep(0.948, 0.974, leg.length() / length);
        if amount <= 0. {
            return 0.;
        }
        let prior_sq = a * a + b * b + 2. * a * b * prior_bend.cos();
        let height = (prior_sq - leg.x * leg.x - leg.z * leg.z).max(0.).sqrt();
        // A previously folded leg can have no span over this footprint.
        let amount = amount * smoothstep(0., 0.5 * length, height);
        if amount <= 0. {
            return 0.;
        }
        let delta = height - leg.y;
        let available = room[usize::from(delta > 0.)];
        if available <= 0. {
            return 0.;
        }
        // Smoothly saturate at both the displacement and reach bounds.
        // The retained fraction decays in seconds at any sampling rate.
        let scale = 1. + (delta / (0.010 * length)).powi(4) + (delta / available).powi(4);
        (-dt / (0.035 * amount)).exp() * delta / scale.sqrt().sqrt()
    }

    /// Let the hip travel around a nearly extended trailing leg. A
    /// vertical correction alone would straighten the knee just before
    /// toe-off. Travel in the sagittal plane keeps the rear length fixed.
    pub(super) fn trailing_arc(self, rear: Vec3, length: f32, room: [f32; 2], cap: f32) -> Vec3 {
        if !self.player() || length <= 0.1 || rear.y <= 0. || rear.z <= 0. || cap <= 0. {
            return Vec3::ZERO;
        }
        let load = smoothstep(0.46, 0.59, rear.z / length)
            * smoothstep(0.012, 0.053, (room[1] - room[0]) / length)
            * (1. - smoothstep(0.026, 0.049, room[0] / length));
        let back = 0.009 * length * load * self.gain;
        if back <= 1e-6 {
            return Vec3::ZERO;
        }
        let up = (rear.y * rear.y + back * (2. * rear.z - back)).sqrt() - rear.y;
        // Stop on the same arc when we reach the existing rise limit.
        if up > cap {
            let z = (rear.z * rear.z - cap * (2. * rear.y + cap)).max(0.).sqrt();
            Vec3::new(0., cap, z - rear.z)
        } else {
            Vec3::new(0., up, -back)
        }
    }

    /// As the recovered shin advances, bring the bend plane toward the
    /// landing direction. Rotate about the hip-to-ankle line so hip-driven
    /// forward travel, current flexion, ankle, tread and toe stay intact.
    pub(super) fn guide_bend(
        self,
        pose: &mut BipPose,
        hip: usize,
        pole: Vec3,
        length: f32,
        initial: Vec3,
    ) {
        if self.walk != Walk::Resident || length < 0.1 {
            return;
        }
        let base = pose.pos[hip];
        let leg = pose.pos[hip + 2] - base;
        let weight = 0.75 * self.gain * smoothstep(0.08, 0.25, leg.z / length);
        if weight <= 0. {
            return;
        }
        let Some(axis) = leg.try_normalize() else {
            return;
        };
        let thigh = pose.pos[hip + 1] - base;
        let project = |v: Vec3| v - axis * axis.dot(v);
        let from = project(thigh);
        let toward = project(pole);
        if from.length() < 0.004 || toward.length_squared() < 1e-6 || from.dot(toward) <= 0. {
            return;
        }
        let angle = axis.dot(from.cross(toward)).atan2(from.dot(toward));
        let turn = Quat::from_axis_angle(axis, weight * angle.clamp(-0.20, 0.20));
        let knee = base + turn * thigh;
        // Respect the recovery budget relative to the IK solution.
        if knee.distance(initial) <= 0.013 {
            pose.pos[hip + 1] = knee;
            for joint in hip..=hip + 1 {
                pose.dq[joint] = (turn * pose.dq[joint]).normalize();
            }
        }
    }

    pub(super) fn controller(self) -> bool {
        self.walk != Walk::Everyday
    }

    /// A moving shoe flexes around the ball. Round only the high end
    /// of the pitch relative to the instep. Leave yaw and bank intact.
    pub(super) fn sole_flex(self, local: Quat) -> Option<Quat> {
        let v = local.to_scaled_axis();
        let extension = (-v.x).max(0.);
        if !self.player() || extension < 1e-4 {
            return None;
        }
        let x = extension / 35_f32.to_radians();
        let turn = extension * (1. - (1. + x.powi(4)).sqrt().sqrt().recip()) * self.gain;
        (turn > 1e-6).then(|| Quat::from_scaled_axis(v + Vec3::X * turn))
    }

    /// Additional roll depends on the trailing reach divided by the
    /// fitted leg length. Blend away as the source heel rises over
    /// the forefoot. No extra time signal or change to the step length.
    pub(super) fn trailing_roll(self, behind: f32, reach: f32, lever: Vec3, gap: f32) -> f32 {
        if !self.player() || reach <= 1e-4 || lever.z <= 0. {
            return 0.;
        }
        let pitch = (-lever.y).atan2(lever.x.hypot(lever.z));
        let roll = smoothstep(35_f32.to_radians(), 50_f32.to_radians(), pitch)
            * (1. - smoothstep(58_f32.to_radians(), 88_f32.to_radians(), pitch));
        4_f32.to_radians()
            * self.gain
            * smoothstep(0.51, 0.61, behind / reach)
            * roll
            * (1. - smoothstep(0.001, 0.009, gap))
    }

    /// The clearance floor is for the pass, not the landing. Use
    /// time since actual support loss. A motion search can change
    /// instantaneous ankle speed while the heel is already approaching.
    /// Never create a landing or lift the shoe on this signal alone.
    pub(super) fn approach(self, z: f32, free_s: f32, terrain: bool) -> f32 {
        if !self.player() && !(terrain && self.walk == Walk::Resident) {
            return 1.;
        }
        let ahead = smoothstep(0.100, 0.210, z);
        let time = free_s * (self.speed / 1.35).clamp(0.81, 1.16);
        1. - 0.67 * self.gain * ahead * smoothstep(0.262, 0.405, time)
    }

    /// Free arms only. The player and Everyday sources sometimes fold
    /// the hand back toward a nearly stationary upper arm. Let the shoulder
    /// participate in that reach. Keep the original plane of flexion and
    /// its left/right differences, including any existing elbow delay.
    fn carry_arm(self, p: &mut BipPose, shoulder: usize) {
        if self.walk == Walk::Resident {
            return;
        }
        let upper = p.pos[shoulder + 1] - p.pos[shoulder];
        let lower = p.pos[shoulder + 2] - p.pos[shoulder + 1];
        let Some(axis) = upper.cross(lower).try_normalize() else {
            return;
        };
        let angle = upper.angle_between(lower);
        let excess = (angle - 31_f32.to_radians()).max(0.);
        if excess == 0. {
            return;
        }
        let open = (self.gain * 0.61 * excess * excess / (excess + 8_f32.to_radians()))
            .min(27_f32.to_radians());
        let (a, b) = (upper.length(), lower.length());
        let aim = |bend: f32| (b * bend.sin()).atan2(a + b * bend.cos());
        let advance = 0.72 * (aim(angle) - aim(angle - open));
        p.rotate_subtree(shoulder, Quat::from_axis_angle(axis, advance));
        p.rotate_subtree(shoulder + 1, Quat::from_axis_angle(axis, -open));
    }

    /// Free arms only. Soften a flared elbow around the line from
    /// shoulder to wrist. The hand keeps its swing path, the elbow its
    /// flexion and the wrist its local rotation. Both limbs use their
    /// measured width. A straight arm has no preferred bend plane.
    fn ease_elbow(self, p: &mut BipPose, arm: usize, side: f32) {
        if self.walk == Walk::Resident {
            return;
        }
        let u = p.pos[arm + 1] - p.pos[arm];
        let Some(axis) = (p.pos[arm + 2] - p.pos[arm]).try_normalize() else {
            return;
        };
        let outward = side * (u - axis * axis.dot(u)).x;
        let depth = axis.cross(u).x;
        if outward <= 0.005 || depth <= 0.005 {
            return;
        }
        let flare = side * u.x / u.x.hypot(u.y).max(1e-6);
        let amount = self.gain
            * smoothstep(0.005, 0.032, outward)
            * smoothstep(0.11, 0.45, flare)
            * smoothstep(0.005, 0.043, depth);
        let turn = (0.70 * (outward - 0.003).atan2(depth.max(0.01))).min(0.40);
        if amount > 0. {
            p.rotate_subtree(arm, Quat::from_axis_angle(axis, -side * amount * turn));
        }
    }

    /// Counter the near-backward bias of the level Resident at the waist.
    /// A long reach and a returning leg carry different trunk attitudes.
    /// Use solved geometry, so unequal steps and changes of pace survive.
    /// Leave the pelvis, feet and the arm swing intact. Distribute the
    /// compensation across the neck rather than pinning the head in space.
    pub(super) fn carry_chest(self, p: &mut BipPose, lean_deg: f32, free: f32) {
        if self.walk != Walk::Resident || free <= 0. || !lean_deg.is_finite() {
            return;
        }
        let reach =
            |k: usize| p.pos[k].distance(p.pos[k + 1]) + p.pos[k + 1].distance(p.pos[k + 2]);
        let length = (reach(J_L_THIGH) + reach(J_R_THIGH)) * 0.5;
        if length < 0.2 {
            return;
        }
        let depth = (p.pos[J_L_THIGH + 2].z - p.pos[J_R_THIGH + 2].z).abs();
        let long = smoothstep(0.21, 0.73, depth / length);
        let weight = self.gain * free.min(1.);
        let pitch = weight * (0.64 + 0.65 * long) * lean_deg.clamp(0., 2.).to_radians();
        if pitch < 1e-6 {
            return;
        }
        for (j, w) in [
            (J_SPINE, 0.76),
            (J_SPINE1, 0.24),
            (J_NECK, -0.62),
            (J_HEAD, -0.29),
        ] {
            p.rotate_subtree(j, Quat::from_rotation_x(w * pitch));
        }
        // Let the arms hang from the moving shoulder girdle. The change
        // in height follows lateral support, independent of arm direction.
        let width = p.pos[J_L_THIGH]
            .distance(p.pos[J_R_THIGH])
            .clamp(0.12, 0.24);
        let sway = (p.pos[J_PELVIS].x / (0.18 * width)).tanh();
        let line = p.pos[J_L_UARM] - p.pos[J_R_UARM];
        let bank = line.y.atan2(line.x.hypot(line.z));
        let hips = p.pos[J_L_THIGH] - p.pos[J_R_THIGH];
        let load = (hips.y / (0.040 * width)).tanh();
        // The pelvis tips early as the opposite leg unloads. Allow the
        // shoulders to answer that tilt. A shoulder already low on that
        // side has less travel available. Leave the asymmetry intact.
        // A narrower falloff can undo a change in the measured
        // shoulder line. At full load the greatest derivative of
        // the correction w.r.t. bank is 0.050 * 1.5 / 0.090 < 1.
        let room = 1. - smoothstep(0., 0.090, -bank * load);
        let roll = -weight * (0.012 * sway + 0.050 * load * room);
        // The arm reaches its limit at a different point of the stride.
        // Move the shoulder forward with it, independently of foot pitch.
        let arm = |k: usize| (p.pos[k + 1] - p.pos[k]).normalize_or_zero().z;
        let reach = ((arm(J_L_UARM) - arm(J_R_UARM)) / 0.45).tanh();
        let yaw = -0.048 * weight * reach;
        let guide = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(roll);
        // Share the turn between the upper back and the clavicles.
        // Take it out at the neck and upper arms. This leaves the
        // recorded head direction and the elbow and wrist delays alone.
        let spine = Quat::from_rotation_y(0.24 * yaw) * Quat::from_rotation_z(0.13 * roll);
        p.rotate_subtree(J_SPINE1, spine);
        p.rotate_subtree(J_SPINE2, spine);
        let counter = (spine * spine).inverse();
        p.rotate_subtree(J_NECK, counter);
        for (clav, arm) in [(J_L_CLAV, J_L_UARM), (J_R_CLAV, J_R_UARM)] {
            p.rotate_subtree(clav, guide * counter);
            p.rotate_subtree(arm, Quat::from_rotation_x(-0.75 * pitch) * guide.inverse());
        }
    }

    /// A relaxed unoccupied hand gathers on the forward reach. Derive the
    /// frame from the fitted knuckles and leave thumbs and wrists alone.
    pub(super) fn gather(self, p: &mut BipPose, free: [f32; 2]) {
        use super::{J_L_HAND, J_R_HAND, hand_local_basis};
        if self.walk != Walk::Resident {
            return;
        }
        for (side, hand) in [J_L_HAND, J_R_HAND].into_iter().enumerate() {
            let strength = self.gain * free[side].clamp(0., 1.);
            if strength <= 0. {
                continue;
            }
            let Some(reach) = (p.pos[hand] - p.pos[hand - 2]).try_normalize() else {
                continue;
            };
            // Do not pull an arm that's rising into a signal into a
            // second hand shape. The gesture mask owns that arm.
            let strength = strength * smoothstep(0.25, 0.67, -reach.y);
            if strength <= 0. {
                continue;
            }
            let forward = smoothstep(-0.10, 0.52, reach.z);
            let (along, _, palm) = hand_local_basis(p, side == 1);
            let Some(axis) = along.cross(palm).try_normalize() else {
                continue;
            };
            let sign = if side == 0 { -1. } else { 1. };
            for (digit, turn) in [4_f32, 1., -1., -3.].into_iter().enumerate() {
                let mcp = hand + 4 + 3 * digit;
                let Some(a) = (p.pos[mcp + 1] - p.pos[mcp]).try_normalize() else {
                    continue;
                };
                let Some(b) = (p.pos[mcp + 2] - p.pos[mcp + 1]).try_normalize() else {
                    continue;
                };
                // Use the fitted links. A fist or a hooked finger
                // should keep its existing flexion.
                let strength = strength
                    * smoothstep(0.48, 0.80, a.dot(b))
                    * smoothstep(0.42, 0.74, a.dot(along));
                if strength <= 0. {
                    continue;
                }
                let close = turn.to_radians() * sign * strength * (0.6 + 0.4 * forward);
                p.rotate_subtree(mcp, Quat::from_axis_angle(palm, close));
                // Keep a little flexion in the empty hand as the elbow
                // swings back. Reaching forward still uses the same curl.
                let curl = strength * (0.25 + 0.75 * forward) * (0.7 + 0.1 * digit as f32);
                for (j, degrees) in [5_f32, 7., 3.].into_iter().enumerate() {
                    p.rotate_subtree(
                        mcp + j,
                        Quat::from_axis_angle(axis, degrees.to_radians() * curl),
                    );
                }
            }
        }
    }

    pub(super) fn set_free_arm_swing(&mut self, degrees: f32, mask: [f32; 2]) {
        if self.walk == Walk::Resident {
            self.arm_delta = mask.map(|w| degrees.to_radians() * w);
        }
    }

    // A folded advancing elbow already recruits the shoulder in
    // carry_arm. Share the extra right-arm swing with the relaxed
    // trailing arm only while both are free. Keep total swing gain.
    fn player_arm_gain(self, p: &BipPose, swing: f32) -> [f32; 2] {
        let base = [0.014, 0.044];
        if self.player_arm_free <= 0. || swing >= 0. {
            return base;
        }
        let bend = |arm: usize| {
            let a = (p.pos[arm + 1] - p.pos[arm]).try_normalize()?;
            let b = (p.pos[arm + 2] - p.pos[arm + 1]).try_normalize()?;
            Some(a.angle_between(b).to_degrees())
        };
        let (Some(left), Some(right)) = (bend(J_L_UARM), bend(J_R_UARM)) else {
            return base;
        };
        let share = self.player_arm_free
            * smoothstep(0., 0.84, -swing)
            * smoothstep(31., 62., right)
            * (1. - smoothstep(17., 37., left));
        let amount = (base[1] - base[0]) * share;
        [base[0] + amount, base[1] - amount]
    }

    /// The matching library also includes transitions into running.
    /// When walking with two free arms, release only the bend shared
    /// by both elbows. Each arm keeps its own plane and timing.
    fn release_guard(self, p: &mut BipPose) {
        let free = self.gain * self.player_arm_free;
        if !self.player() || free <= 0. {
            return;
        }
        let arms = [J_L_UARM, J_R_UARM].map(|j| {
            let a = p.pos[j + 1] - p.pos[j];
            let b = p.pos[j + 2] - p.pos[j + 1];
            (j, a, b, a.cross(b))
        });
        if arms
            .iter()
            .any(|(_, a, b, n)| n.length_squared() < 1e-9 || a.length() < 0.08 || b.length() < 0.08)
        {
            return;
        }
        let [left, right] = arms.map(|(_, a, b, _)| a.angle_between(b));
        let shared = 0.5 * (left + right - (left - right).hypot(3_f32.to_radians()));
        let excess = shared - 31_f32.to_radians();
        if excess <= 0. {
            return;
        }
        let cap = 8_f32.to_radians();
        let opening = free * cap * (0.5 * excess * excess / (excess + cap) / cap).tanh();
        for (j, a, b, cross) in arms {
            let axis = cross.normalize();
            let bend = a.angle_between(b);
            let aim = |v: f32| (b.length() * v.sin()).atan2(a.length() + b.length() * v.cos());
            let follow = 0.72 * (aim(bend) - aim(bend - opening));
            p.rotate_subtree(j, Quat::from_axis_angle(axis, follow));
            p.rotate_subtree(j + 1, Quat::from_axis_angle(axis, -opening));
        }

        // Ease the extra forward pitch of the same running preparation.
        // Do not rotate the hips, alter a knee or steer the eyes.
        let chest = p.pos[J_SPINE2] - p.pos[J_SPINE];
        if chest.y < 0.10 {
            return;
        }
        let max = 4_f32.to_radians();
        let forward = (chest.z.atan2(chest.y) - max).max(0.);
        let braced = smoothstep(31_f32.to_radians(), 47_f32.to_radians(), shared);
        let lift = max * free * braced * (0.8 * forward * forward / (forward + max) / max).tanh();
        if lift > 1e-6 {
            p.rotate_subtree(J_SPINE, Quat::from_rotation_x(-0.66 * lift));
            p.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.34 * lift));
            p.rotate_subtree(J_NECK, Quat::from_rotation_x(lift));
            for arm in [J_L_UARM, J_R_UARM] {
                p.rotate_subtree(arm, Quat::from_rotation_x(0.90 * lift));
            }
        }
    }

    fn upper(self, p: &mut BipPose) {
        let upper = |a: usize, b: usize| (p.pos[b] - p.pos[a]).normalize_or(Vec3::NEG_Y).z;
        let delta = upper(J_L_UARM, J_L_FARM) - upper(J_R_UARM, J_R_FARM);
        let swing = (delta / 0.42_f32).tanh();
        let mut free = match self.walk {
            // A slower step should carry less momentum in both arms.
            Walk::Resident => {
                [-0.065; 2].map(|bias| bias * (1. - smoothstep(0.65, 1.22, self.speed)))
            }
            Walk::Player => self.player_arm_gain(p, swing),
            Walk::Everyday => [0.025, 0.104],
        };
        for (side, (clavicle, arm)) in [(J_L_CLAV, J_L_UARM), (J_R_CLAV, J_R_UARM)]
            .into_iter()
            .enumerate()
        {
            let direction = if side == 0 { 1. } else { -1. };
            // Allow the clavicle to accompany the upper arm without
            // carrying its entire rotation through the wrist.
            let reach = self.gain * swing;
            // Keep the sign of the captured counter-swing, including at
            // low speed. The correction vanishes as the arms pass neutral.
            if self.arm_delta[side] != 0. {
                free[side] += self.arm_delta[side];
            }
            let guide =
                Quat::from_rotation_y(-0.024 * reach) * Quat::from_rotation_z(0.021 * reach);
            p.rotate_subtree(clavicle, guide);
            p.rotate_subtree(
                arm,
                Quat::from_rotation_x(-direction * free[side] * reach) * guide.inverse(),
            );
            self.carry_arm(p, arm);
            self.ease_elbow(p, arm, direction);
        }
        self.release_guard(p);
        if self.walk != Walk::Resident {
            // Preserve intentional yaw and pitch while damping inherited
            // roll on the two closely related captured source walks.
            let eyes = p.pos[J_LEYE] - p.pos[J_REYE];
            let bank = eyes.y.atan2(eyes.x.hypot(eyes.z));
            let relax = -0.24 * self.gain * bank.clamp(-0.20, 0.20);
            p.rotate_subtree(J_NECK, Quat::from_rotation_z(0.45 * relax));
            p.rotate_subtree(J_HEAD, Quat::from_rotation_z(0.55 * relax));
        }
    }
}

/// Sample an earlier local elbow and wrist on the same fitted, closed
/// walk cycle. The delayed samples wrap within their style. No hidden
/// filter state is introduced at the seam. This is only used when playing
/// the unoccupied registered Everyday walk, before an optional upper layer.
pub(super) fn follow_through(
    p: &mut BipPose,
    lib: &crate::library::Library,
    base: usize,
    joints: usize,
    bind: &[[f32; 3]],
    anim: f32,
    style: usize,
) {
    let m = &lib.meta.motion;
    let n = f64::from(m.walk_frames);
    if n < 2. || joints <= super::J_R_HAND || !anim.is_finite() {
        return;
    }
    let phase =
        (f64::from(anim) * f64::from(lib.meta.clip_frames[0]) - style as f64 * (n + 1.) - 0.001)
            / (n - 0.002);
    if !(-0.001..=1.001).contains(&phase) {
        return;
    }
    let prior = super::sample_baked_slot(
        lib,
        base,
        joints,
        0,
        m.walk_anim(style, phase - 0.072),
        bind,
    );
    // Delay the local rotations, preserving any change to the shoulder and
    // its parent. The left elbow already follows the advancing right leg.
    for (joint, share) in [
        (J_L_FARM, 0.23),
        (J_L_FARM + 1, 0.44),
        (J_R_FARM, 0.79),
        (J_R_FARM + 1, 0.87),
    ] {
        let parent = p.dq[joint - 1];
        let current = parent.inverse() * p.dq[joint];
        let earlier = prior.dq[joint - 1].inverse() * prior.dq[joint];
        let adjusted = current.slerp(earlier, share).normalize();
        p.rotate_subtree(
            joint,
            (parent * adjusted * p.dq[joint].inverse()).normalize(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose_pool::{J_L_HAND, J_R_HAND, JOINT_PARENT};

    fn stride(direction: f32) -> BipPose {
        let mut p = BipPose::default();
        p.pos[J_PELVIS] = Vec3::new(0.032 * direction, 0.95, 0.);
        p.pos[J_SPINE] = Vec3::Y * 1.06;
        p.pos[J_HEAD] = Vec3::Y * 1.62;
        p.pos[J_NECK] = Vec3::Y * 1.52;
        for (sign, hip, eye, clav, arm, wrist) in [
            (1., J_L_THIGH, J_LEYE, J_L_CLAV, J_L_UARM, J_L_HAND),
            (-1., J_R_THIGH, J_REYE, J_R_CLAV, J_R_UARM, J_R_HAND),
        ] {
            p.pos[hip] = p.pos[J_PELVIS] + Vec3::new(0.098 * sign, -0.065, 0.);
            p.pos[hip + 1] = p.pos[hip] + Vec3::new(0., -0.42, -sign * direction * 0.05);
            p.pos[eye] = p.pos[J_HEAD] + Vec3::new(0.035 * sign, 0., 0.1);
            p.pos[clav] = Vec3::new(0.045 * sign, 1.46, 0.);
            p.pos[arm] = Vec3::new(0.19 * sign, 1.45, 0.);
            p.pos[arm + 1] = p.pos[arm] + Vec3::new(0.04 * sign, -0.29, 0.075 * sign * direction);
            p.pos[wrist] = p.pos[arm + 1] + Vec3::new(0., -0.25, 0.055);
        }
        p
    }
    #[test]
    fn resident_weight_follows_stride_without_reposing_support() {
        for walk in [Walk::Player, Walk::Everyday, Walk::Resident] {
            let tr = Transfer::new(walk, 1.3).unwrap();
            let mut p = stride(1.);
            p.pos[J_SPINE1] = Vec3::Y * 1.18;
            p.pos[J_SPINE2] = Vec3::Y * 1.36;
            for (k, sign) in [(J_L_THIGH, 1.), (J_R_THIGH, -1.)] {
                p.pos[k + 2] = p.pos[k] + Vec3::new(0., -0.76, 0.31 * sign);
            }
            let start = p.clone();
            tr.carry_chest(&mut p, 1.8, 0.);
            assert_eq!(start.pos, p.pos);
            tr.carry_chest(&mut p, 1.8, 1.);
            if walk != Walk::Resident {
                assert_eq!(start.pos, p.pos);
                continue;
            }
            assert_eq!(&p.pos[J_L_THIGH..], &start.pos[J_L_THIGH..]);
            assert_eq!(p.pos[J_PELVIS], start.pos[J_PELVIS]);
            assert!(p.pos[J_HEAD].z > 0.01 && p.pos[J_HEAD].z < 0.035);
            assert!(p.dq[J_HEAD].angle_between(start.dq[J_HEAD]) < 0.3_f32.to_radians());
        }
    }

    #[test]
    fn moving_clavicles_follow_both_steps_without_rotating_a_free_wrist() {
        let tr = Transfer::new(Walk::Resident, 1.3).unwrap();
        for d in [-1_f32, 1.] {
            let mut pose = stride(d);
            pose.pos[J_SPINE1] = Vec3::Y * 1.18;
            pose.pos[J_SPINE2] = Vec3::Y * 1.36;
            pose.pos[J_L_THIGH].y += d * 0.004;
            pose.pos[J_R_THIGH].y -= d * 0.004;
            let before = pose.clone();
            tr.carry_chest(&mut pose, 1.8, 1.);
            assert_eq!(&pose.pos[J_L_THIGH..], &before.pos[J_L_THIGH..]);
            let axis = pose.pos[J_L_UARM] - pose.pos[J_R_UARM];
            assert!(axis.z * d > 0.007 && axis.y * d < -0.006);
            for arm in [J_L_UARM, J_R_UARM] {
                let hand = arm + 2;
                let bend = |p: &BipPose| {
                    (p.pos[arm + 1] - p.pos[arm]).angle_between(p.pos[hand] - p.pos[arm + 1])
                };
                assert!((bend(&pose) - bend(&before)).abs() < 1e-5);
                let wrist = |p: &BipPose| p.dq[hand - 1].inverse() * p.dq[hand];
                assert!(wrist(&pose).dot(wrist(&before)).abs() > 0.999999);
            }
        }
    }

    #[test]
    fn carrying_a_loaded_shoulder_must_not_reverse_its_incoming_tilt() {
        let tr = Transfer::new(Walk::Resident, 1.3).unwrap();
        for drop in [-0.011_f32, -0.007, 0., 0.007, 0.011] {
            for d in [-1_f32, 1.] {
                let mut prev = -f32::INFINITY;
                for i in -110..=110 {
                    let mut p = stride(d);
                    p.pos[J_SPINE1] = Vec3::Y * 1.18;
                    p.pos[J_SPINE2] = Vec3::Y * 1.36;
                    p.pos[J_L_THIGH].y += drop;
                    p.pos[J_R_THIGH].y -= drop;
                    let rot = Quat::from_rotation_z(i as f32 * 0.001);
                    for clav in [J_L_CLAV, J_R_CLAV] {
                        p.rotate_subtree(clav, rot);
                    }
                    tr.carry_chest(&mut p, 1.8, 1.);
                    let line = p.pos[J_L_UARM] - p.pos[J_R_UARM];
                    let out = line.y.atan2(line.x.hypot(line.z));
                    assert!(out > prev, "{i} {drop}: {prev} -> {out}");
                    prev = out;
                }
            }
        }
    }

    #[test]
    fn gather_respects_protected_digits_and_hand_frame() {
        for walk in [Walk::Player, Walk::Everyday, Walk::Resident] {
            let tr = Transfer::new(walk, 1.3).unwrap();
            for hand in [J_L_HAND, J_R_HAND] {
                let mut p = stride(1.);
                p.pos[hand] = p.pos[hand - 2] + Vec3::new(0., -0.40, 0.35);
                let sign = if hand == J_L_HAND { 1. } else { -1. };
                for k in 0..4 {
                    let base = hand + 4 + k * 3;
                    for j in 0..3 {
                        p.pos[base + j] = p.pos[hand]
                            + Vec3::new(0., -0.08 - j as f32 * 0.03, 0.02 * (1. - k as f32));
                    }
                }
                let old = p.clone();
                let mut behind = p.clone();
                behind.pos[hand - 2].z = p.pos[hand].z + 0.20;
                let start = behind.clone();
                tr.gather(&mut behind, [1.; 2]);
                let follow = behind.pos[hand + 6].distance(start.pos[hand + 6]);
                assert_eq!(behind.dq[hand], start.dq[hand]);
                assert_eq!(behind.dq[hand + 1], start.dq[hand + 1]);
                if walk == Walk::Resident {
                    assert!(follow > 0.0004 && follow < 0.006);
                } else {
                    assert_eq!(follow, 0.);
                }
                let mut lifted = p.clone();
                lifted.pos[hand] = lifted.pos[hand - 2] + Vec3::Y * 0.5;
                let before = lifted.clone();
                tr.gather(&mut lifted, [1.; 2]);
                assert_eq!(lifted.pos, before.pos);
                let mut curled = p.clone();
                curled.pos[hand + 6] = curled.pos[hand + 5] + Vec3::X * 0.025;
                let before = curled.clone();
                tr.gather(&mut curled, [1.; 2]);
                for j in hand + 4..hand + 7 {
                    assert_eq!(curled.dq[j], before.dq[j]);
                    assert_eq!(curled.pos[j], before.pos[j]);
                }
                tr.gather(&mut p, if sign > 0. { [1., 0.] } else { [0., 1.] });
                for i in 0..p.pos.len() {
                    if walk != Walk::Resident || !(hand + 4..=hand + 15).contains(&i) {
                        assert_eq!(p.pos[i], old.pos[i]);
                        assert_eq!(p.dq[i], old.dq[i]);
                    }
                }
                if walk == Walk::Resident {
                    let span = |v: &BipPose| v.pos[hand + 6].distance(v.pos[hand + 15]);
                    assert!(span(&p) < span(&old) - 0.003);
                    assert!((p.pos[hand + 6] - old.pos[hand + 6]).x * sign < -0.001);
                }
            }
        }
    }

    #[test]
    fn flared_elbow_can_relax_while_the_wrist_keeps_its_path() {
        for walk in [Walk::Player, Walk::Everyday, Walk::Resident] {
            let motion = Transfer::new(walk, 1.30).unwrap();
            for (arm, side) in [(J_L_UARM, 1.), (J_R_UARM, -1.)] {
                let mut p = stride(1.);
                let root = p.pos[arm];
                p.pos[arm + 1] = root + Vec3::new(0.115 * side, -0.24, -0.04);
                p.pos[arm + 2] = root + Vec3::new(0.08 * side, -0.46, 0.07);
                let original = p.clone();
                let bend = |q: &BipPose| {
                    (q.pos[arm + 1] - q.pos[arm]).angle_between(q.pos[arm + 2] - q.pos[arm + 1])
                };
                let local = |q: &BipPose| q.dq[arm + 1].inverse() * q.dq[arm + 2];
                motion.ease_elbow(&mut p, arm, side);
                assert_eq!(root, p.pos[arm]);
                assert!(original.pos[arm + 2].distance(p.pos[arm + 2]) < 1e-6);
                assert!((bend(&original) - bend(&p)).abs() < 1e-5);
                assert!(local(&p).dot(local(&original)).abs() > 0.99999);
                if walk == Walk::Resident {
                    assert_eq!(original.pos, p.pos);
                } else {
                    assert!((original.pos[arm + 1] - p.pos[arm + 1]).x * side > 0.01);
                }
                p.pos[arm + 1] = root - Vec3::Y * 0.24;
                p.pos[arm + 2] = root - Vec3::Y * 0.46;
                let base = p.clone();
                motion.ease_elbow(&mut p, arm, side);
                assert_eq!(base.pos, p.pos);
            }
        }
    }

    #[test]
    fn resident_swing_follows_reach_and_respects_occupied_arm() {
        for walk in [Walk::Resident, Walk::Player, Walk::Everyday] {
            for direction in [-1., 1.] {
                let mut base = stride(direction);
                let mut changed = base.clone();
                let mut transfer = Transfer::new(walk, 1.30).unwrap();
                transfer.upper(&mut base);
                transfer.set_free_arm_swing(2., [1., 0.]);
                transfer.upper(&mut changed);
                for j in 0..base.pos.len() {
                    if walk != Walk::Resident || !(J_L_UARM..J_R_CLAV).contains(&j) {
                        assert_eq!(base.pos[j], changed.pos[j]);
                        assert_eq!(base.dq[j], changed.dq[j]);
                    }
                }
                if walk == Walk::Resident {
                    let a = base.pos[J_L_FARM] - base.pos[J_L_UARM];
                    let b = changed.pos[J_L_FARM] - changed.pos[J_L_UARM];
                    assert!((b.z - a.z) * direction > 0.);
                    assert!(a.angle_between(b) <= 2_f32.to_radians() + 1e-5);
                }
            }
        }
    }

    #[test]
    fn player_swing_shares_only_the_free_shoulder_allowance() {
        let mut p = stride(-1.);
        let mut motion = Transfer::new(Walk::Player, 1.35).unwrap();
        let base = [0.014, 0.044];
        for (arm, angle) in [(J_L_UARM, 15_f32), (J_R_UARM, 68_f32)] {
            let u = p.pos[arm + 1] - p.pos[arm];
            p.pos[arm + 2] = p.pos[arm + 1] + Quat::from_rotation_x(-angle.to_radians()) * u;
        }
        assert_eq!(motion.player_arm_gain(&p, -1.), base);
        motion.player_arm_free = 1.;
        assert_eq!(motion.player_arm_gain(&p, 1.), base);
        let [a, b] = motion.player_arm_gain(&p, -1.);
        assert!(a > b && (a + b - 0.058).abs() < 1e-6);
        motion.player_arm_free = 0.5;
        let [a, b] = motion.player_arm_gain(&p, -1.);
        assert!((a - b).abs() < 1e-6);
    }

    #[test]
    fn share_free_elbow_flexion_in_the_existing_swing_plane() {
        for shoulder in [J_L_UARM, J_R_UARM] {
            for bend in [16_f32, 31., 54., 77.] {
                let mut p = stride(1.);
                let root = p.pos[shoulder];
                let axis = Vec3::new(-0.91, 0., 0.34).normalize();
                p.pos[shoulder + 1] = root - 0.31 * Vec3::Y;
                p.pos[shoulder + 2] = p.pos[shoulder + 1]
                    + Quat::from_axis_angle(axis, bend.to_radians()) * (-0.26 * Vec3::Y);
                let hand = p.pos[shoulder + 2];
                Transfer::new(Walk::Resident, 1.30)
                    .unwrap()
                    .carry_arm(&mut p, shoulder);
                assert_eq!(p.pos[shoulder + 2], hand);
                Transfer::new(Walk::Player, 1.35)
                    .unwrap()
                    .carry_arm(&mut p, shoulder);
                let a = p.pos[shoulder + 1] - p.pos[shoulder];
                let b = p.pos[shoulder + 2] - p.pos[shoulder + 1];
                assert!((a.length() - 0.31).abs() < 1e-6 && (b.length() - 0.26).abs() < 1e-6);
                assert!(a.cross(b).normalize().dot(axis) > 0.9999);
                assert_eq!(root, p.pos[shoulder]);
                let result = a.angle_between(b).to_degrees();
                if bend <= 31. {
                    assert!((result - bend).abs() < 0.001);
                } else {
                    assert!(result > 31. && result < bend - 8. && result < 55.);
                    assert!(a.angle_between(Vec3::NEG_Y) > 0.03);
                }
            }
        }
    }

    #[test]
    fn relaxed_player_keeps_the_leg_pose_head_aim_and_asymmetric_elbow_swing() {
        let mut tr = Transfer::new(Walk::Player, 1.3).unwrap();
        let mut p = stride(1.);
        p.pos[J_SPINE1] = Vec3::new(0., 1.21, 0.027);
        p.pos[J_SPINE2] = Vec3::new(0., 1.34, 0.058);
        for (j, bend) in [(J_L_UARM, 51_f32), (J_R_UARM, 57_f32)] {
            p.pos[j + 1] = p.pos[j] - 0.30 * Vec3::Y;
            p.pos[j + 2] =
                p.pos[j + 1] + Quat::from_rotation_x(-bend.to_radians()) * (0.28 * Vec3::NEG_Y);
        }
        let original = p.clone();
        tr.release_guard(&mut p);
        assert_eq!(p.pos, original.pos);
        tr.player_arm_free = 1.;
        tr.release_guard(&mut p);
        assert_eq!(p.pos[J_L_THIGH..], original.pos[J_L_THIGH..]);
        assert_eq!(p.pos[J_PELVIS], original.pos[J_PELVIS]);
        assert!(p.dq[J_HEAD].dot(original.dq[J_HEAD]).abs() > 0.999999);
        assert!(p.pos[J_SPINE2].z < original.pos[J_SPINE2].z - 0.006);
        let flex = |j: usize| {
            (p.pos[j + 1] - p.pos[j])
                .angle_between(p.pos[j + 2] - p.pos[j + 1])
                .to_degrees()
        };
        assert!((44. ..47.).contains(&flex(J_L_UARM)));
        assert!((flex(J_R_UARM) - flex(J_L_UARM) - 6.).abs() < 0.001);
        for j in [J_L_UARM, J_R_UARM] {
            assert!((p.pos[j + 1].distance(p.pos[j]) - 0.30).abs() < 1e-6);
            assert!((p.pos[j + 2].distance(p.pos[j + 1]) - 0.28).abs() < 1e-6);
        }
    }

    #[test]
    fn a_free_ankle_shares_a_long_step_only_on_slow_release() {
        for kind in [Walk::Player, Walk::Resident, Walk::Everyday] {
            let w = Transfer::new(kind, 1.35).unwrap();
            for hz in [30., 60., 120.] {
                let step = 1.35 / hz;
                assert_eq!(w.lead_release(1. / hz, 0.84, 0.52, step, 0.020), 0.);
                assert_eq!(w.lead_release(1. / hz, 0.84, 0.52, 0., 0.004), 0.);
                assert_eq!(w.lead_release(1. / hz, 0.84, 0.26, 0., 0.020), 0.);
                let add = w.lead_release(1. / hz, 0.84, 0.52, 0.35 * step, 0.020);
                let expect = if kind == Walk::Player {
                    0.25 * step
                } else {
                    0.
                };
                assert!((add - expect).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn ease_only_stalled_leading_heels_in_reach() {
        let w = Transfer::new(Walk::Resident, 1.3).unwrap();
        let drop = |z, h, dy, d| w.heel_descent(1. / 60., z, h, dy, 0.85, d);
        assert_eq!(drop(0.34, 0., 0., 0.81), 0.);
        assert_eq!(drop(-0.34, 0.012, 0., 0.81), 0.);
        assert_eq!(drop(0.34, 0.018, 0., 0.81), 0.);
        assert_eq!(drop(0.34, 0.012, -0.01, 0.81), 0.);
        assert_eq!(drop(0.34, 0.012, 0., 0.849), 0.);
        for kind in [Walk::Player, Walk::Everyday] {
            let other = Transfer::new(kind, 1.3).unwrap();
            assert_eq!(
                other.heel_descent(1. / 60., 0.34, 0.012, 0., 0.85, 0.81),
                0.
            );
        }
        for hz in [30., 60., 120.] {
            let y = w.heel_descent(1. / hz, 0.34, 0.012, 0., 0.85, 0.81);
            assert!(y > 0. && y <= 0.32 * 0.012 && y <= 0.20 * 1.3 / hz + 1e-7);
        }
    }

    #[test]
    fn bounded_transfer_preserves_trailing_length() {
        let w = Transfer::new(Walk::Player, 1.35).unwrap();
        let leg = Vec3::new(-0.013, 0.63, 0.49);
        for cap in [0., 0.001, 0.004, 0.5] {
            let shift = w.trailing_arc(leg, 0.82, [0.018, 0.061], cap);
            assert!(((shift + leg).length() - leg.length()).abs() < 1e-6);
            assert!(shift.y >= 0. && shift.y <= cap && (-0.0074..=0.).contains(&shift.z));
            if cap > 0. {
                assert!(shift.y > 0.);
            }
        }
        assert_eq!(w.trailing_arc(leg, 0.82, [0.058, 0.10], 0.1), Vec3::ZERO);
        assert_eq!(w.trailing_arc(leg, 0.82, [0.018, 0.020], 0.1), Vec3::ZERO);
        assert_eq!(w.trailing_arc(-leg, 0.82, [0.018, 0.10], 0.1), Vec3::ZERO);
        for kind in [Walk::Everyday, Walk::Resident] {
            let other = Transfer::new(kind, 1.35).unwrap();
            assert_eq!(
                other.trailing_arc(leg, 0.82, [0.018, 0.061], 0.1),
                Vec3::ZERO
            );
        }
    }

    #[test]
    fn player_support_crest_keeps_reach_and_releases_with_the_step() {
        let walk = Transfer::new(Walk::Player, 1.35).unwrap();
        let links = [0.435545_f32, 0.408640];
        let [a, b] = links;
        let dt = 1. / 60.;
        // Fitted support sample. Pelvis height and hip minus ankle,
        // in metres. The ankle remains at its original world anchor.
        let samples: [(f32, Vec3); 5] = [
            (0.906020, Vec3::new(-0.038555, 0.828120, -0.030888)),
            (0.909166, Vec3::new(-0.038330, 0.830659, -0.008881)),
            (0.911589, Vec3::new(-0.037894, 0.832330, 0.012976)),
            (0.907715, Vec3::new(-0.037164, 0.827572, 0.034715)),
            (0.905854, Vec3::new(-0.036356, 0.824739, 0.056115)),
        ];
        let bend = |v: Vec3| ((v.length_squared() - a * a - b * b) / (2. * a * b)).acos();
        let mut last = bend(samples[0].1);
        let mut y = samples.map(|v| v.0);
        for (i, (_, v)) in samples.into_iter().enumerate().skip(1) {
            let rise = (a + b - 0.0005).powi(2) - v.x * v.x - v.z * v.z;
            let h = walk.support_crest(v, links, last, 0.021, [0.20, rise.sqrt() - v.y], dt);
            let leg = v + Vec3::Y * h;
            assert!(leg.length() < a + b - 0.00049);
            last = bend(leg);
            y[i] += h;
        }
        assert!(y[0] < y[1] && y[1] < y[2] && y[2] > y[3] && y[3] > y[4]);
        assert!((y[1] - 2. * y[2] + y[3]).abs() < 0.003);
        let v = samples[3].1;
        let prior = bend(samples[2].1);
        let lift =
            |w: Transfer, leg, gap, room, dt| w.support_crest(leg, links, prior, gap, room, dt);
        let mut previous = 0.;
        for hz in [24., 30., 48., 60., 90., 120., 240.] {
            let h = lift(walk, v, 0.021, [0.2, 0.0007], 1. / hz);
            assert!(h > previous && h < 0.0007);
            previous = h;
            let down =
                walk.support_crest(samples[2].1, links, bend(v), 0.021, [0.0006, 0.2], 1. / hz);
            assert!(down < 0. && down > -0.0006);
        }
        for kind in [Walk::Resident, Walk::Everyday] {
            assert_eq!(
                lift(Transfer::new(kind, 1.35).unwrap(), v, 0.02, [0.2; 2], dt),
                0.
            );
        }
        assert_eq!(lift(walk, v, 0., [0.2; 2], dt), 0.);
        assert_eq!(lift(walk, v, 0.02, [0.2, 0.], dt), 0.);
        assert_eq!(lift(walk, v, 0.02, [0.2; 2], 0.), 0.);
        assert_eq!(lift(walk, Vec3::Y * 0.70, 0.02, [0.2; 2], dt), 0.);
        assert_eq!(
            lift(walk, Vec3::new(0., 0.75, 0.35), 0.02, [0.2; 2], dt),
            0.
        );
    }

    #[test]
    fn swing_plane_keeps_both_endpoints_and_knee_flexion() {
        for k in [J_L_THIGH, J_R_THIGH] {
            let mut original = stride(1.);
            let a = original.pos[k];
            original.pos[k + 1] = a + Vec3::new(0.012, -0.345, 0.225);
            original.pos[k + 2] = a + Vec3::new(0., -0.75, 0.295);
            for kind in [Walk::Resident, Walk::Player, Walk::Everyday] {
                let mut p = original.clone();
                Transfer::new(kind, 1.3).unwrap().guide_bend(
                    &mut p,
                    k,
                    Vec3::Z,
                    0.84,
                    original.pos[k + 1],
                );
                if kind != Walk::Resident {
                    assert_eq!(p.pos, original.pos);
                    assert_eq!(p.dq, original.dq);
                } else {
                    assert!((p.pos[k + 1].x - a.x).abs() < 0.004);
                    assert!(p.pos[k + 1].distance(original.pos[k + 1]) < 0.013);
                    assert_eq!(p.pos[k], original.pos[k]);
                    assert_eq!(p.pos[k + 2..], original.pos[k + 2..]);
                    assert_eq!(p.dq[k + 2..], original.dq[k + 2..]);
                    for i in k..=k + 1 {
                        let old = original.pos[i + 1] - original.pos[i];
                        let new = p.pos[i + 1] - p.pos[i];
                        assert!((new.length() - old.length()).abs() < 1e-6);
                        assert!((p.dq[i] * original.dq[i].inverse() * old).distance(new) < 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn an_airborne_lever_can_finish_its_pitch_over_two_steps() {
        let a = Vec3::new(0.026, -0.156, 0.002);
        let b = Vec3::new(0.026, -0.154, -0.023);
        let dt = 1. / 60.;
        let w = Transfer::new(Walk::Player, 1.35).unwrap();
        let turn = w.release_pitch(a, b, 0.47, 0.029, dt, dt);
        assert!((-0.035..-0.02).contains(&turn));
        let lever = Quat::from_rotation_x(turn) * b;
        assert!(lever.z > b.z && (lever.length() - b.length()).abs() < 1e-6);
        assert_eq!(w.release_pitch(b, a, 0.47, 0.029, dt, dt), 0.);
        assert_eq!(w.release_pitch(a, b, 0.47, 0.008, dt, dt), 0.);
        assert_eq!(w.release_pitch(a, b, 0.47, 0.029, 0., dt), 0.);
        assert_eq!(w.release_pitch(a, b, 0.47, 0.029, 0.11, dt), 0.);
        assert_eq!(w.release_pitch(a, b, -0.47, 0.029, dt, dt), 0.);
        assert_eq!(w.release_pitch(a, b, 0.47, 0.029, dt, 0.), 0.);
        for style in [Walk::Resident, Walk::Everyday] {
            let c = Transfer::new(style, 1.3).unwrap();
            assert_eq!(c.release_pitch(a, b, 0.47, 0.029, dt, dt), 0.);
        }
    }

    #[test]
    fn no_added_cadence_at_rest_or_run() {
        for kind in [Walk::Player, Walk::Everyday, Walk::Resident] {
            for v in [-1., 0., 0.31, 2.4, 3.6] {
                assert!(Transfer::new(kind, v).is_none());
            }
        }
    }
    #[test]
    fn follows_either_stance_before_ik_without_stretch() {
        for kind in [Walk::Player, Walk::Everyday, Walk::Resident] {
            for side in [-1., 1.] {
                let mut p = stride(side);
                let old = p.clone();
                let y = Transfer::new(kind, 1.3)
                    .unwrap()
                    .apply(
                        &mut p,
                        [
                            Vec3::new(0.095, 0.15 - side * 0.07, 0.),
                            Vec3::new(-0.095, 0.15 + side * 0.07, 0.),
                        ],
                        0.,
                        |hip, _| Some(if hip == J_L_THIGH { -0.018 } else { 0.03 }),
                    )
                    .unwrap();
                assert_eq!(y, -0.018);
                if kind == Walk::Resident {
                    assert!((p.pos[J_L_THIGH].y - p.pos[J_R_THIGH].y) * side > 0.005);
                    assert_eq!(p.pos[J_PELVIS], old.pos[J_PELVIS]);
                } else {
                    assert!((p.pos[J_PELVIS].x - old.pos[J_PELVIS].x) * side > 0.008);
                }
                for (j, a) in JOINT_PARENT.iter().enumerate() {
                    let Some(a) = *a else { continue };
                    let l = |q: &BipPose| q.pos[a].distance(q.pos[j]);
                    assert!((l(&p) - l(&old)).abs() < 1e-6);
                    assert!(p.dq[j].is_normalized());
                }
            }
        }
    }

    #[test]
    fn a_deep_transfer_can_push_up_only_through_the_shorter_trailing_reach() {
        let t = Transfer::new(Walk::Player, 1.35).unwrap().fitted(0.91);
        let gap = [0.030, 0.084];
        let neutral = t.loading(0.80, gap, [0., 0.]);
        let loaded = t.loading(0.80, gap, [0.50, -0.25]);
        assert!(loaded > neutral && loaded - neutral <= 0.006 * 0.91 + 1e-6);
        assert_eq!(t.loading(0.80, gap, [0.2, -0.4]), neutral);
        assert_eq!(t.loading(0.80, gap, [-0.25, 0.5]), neutral);
        assert_eq!(t.loading(0.80, [gap[1], gap[0]], [-0.25, 0.5]), loaded);
        assert_eq!(t.loading(0.80, [0.01, 0.08], [0.5, -0.2]), 0.);
        assert_eq!(t.loading(0.88, gap, [0.50, -0.25]), 0.);
        for k in 0..=80 {
            let room = k as f32 / 1000.;
            let lift = t.loading(0.8, [room, 0.09], [0.5, -0.1]);
            assert!(lift >= 0. && lift <= (room - 0.014 * 0.91).max(0.) + 1e-6);
        }
    }

    #[test]
    fn player_response_conserves_ankle_room_and_both_step_minima() {
        let t = Transfer::new(Walk::Player, 1.35).unwrap().fitted(0.91);
        assert_eq!(t.loading(0.90, [0.06; 2], [0.; 2]), 0.);
        assert_eq!(t.loading(0.81, [0.06, 0.004], [0.; 2]), 0.);
        let a = t.loading(0.81, [0.078, 0.085], [0.; 2]);
        let b = t.loading(0.83, [0.044, 0.062], [0.; 2]);
        assert!(a > b && b > 0.012 && a < 0.035);
        for k in 0..101 {
            let room = k as f32 / 1000.;
            assert!(t.loading(0.8, [room, 0.09], [0.; 2]) <= room);
            assert_eq!(
                t.loading(0.8, [room, 0.09], [0.; 2]),
                t.loading(0.8, [0.09, room], [0.; 2])
            );
        }
        for kind in [Walk::Resident, Walk::Everyday] {
            assert_eq!(
                Transfer::new(kind, 1.3)
                    .unwrap()
                    .fitted(0.91)
                    .loading(0.80, [0.08; 2], [0.; 2]),
                0.
            );
        }
    }

    #[test]
    fn rejected_reach_leaves_the_actor_unmodified() {
        let mut p = stride(1.);
        let old = p.clone();
        for missing in [None, Some(f32::NAN)] {
            let limit = |hip, _| {
                if hip == J_L_THIGH {
                    Some(0.001)
                } else {
                    missing
                }
            };
            let transfer = Transfer::new(Walk::Player, 1.35).unwrap();
            assert!(
                transfer
                    .apply(&mut p, [Vec3::ZERO, Vec3::Y * 0.2], 0., limit)
                    .is_none()
            );
            assert_eq!(p.pos, old.pos);
            assert_eq!(p.dq, old.dq);
        }
    }
}

#[cfg(test)]
#[test]
fn terminal_flex_preserves_free_motion_and_continuity() {
    let player = Transfer::new(Walk::Player, 1.35).unwrap();
    assert_eq!(player.approach(-0.12, 0.2, false), 1.);
    assert_eq!(player.approach(0.31, 0.18, false), 1.);
    assert!(player.approach(0.31, 0.5, false) < 0.65);
    let resident = Transfer::new(Walk::Resident, 1.30).unwrap();
    assert_eq!(resident.approach(0.32, 0.40, false), 1.);
    assert_eq!(resident.approach(0.11, 0.10, true), 1.);
    assert!(resident.approach(0.32, 0.40, true) < 0.50);
    let angled = Vec3::new(-0.78, 0.023, -0.016);
    for kind in [Walk::Resident, Walk::Everyday] {
        let t = Transfer::new(kind, 1.3).unwrap();
        assert_eq!(t.approach(0.33, 0., false), 1.);
        assert_eq!(t.sole_flex(Quat::from_scaled_axis(angled)), None);
    }
    let mut last = 0.;
    for i in 0..=100 {
        let raw = Quat::from_scaled_axis(Vec3::new(-0.01 * i as f32, angled.y, angled.z));
        let v = player.sole_flex(raw).unwrap_or(raw).to_scaled_axis();
        assert!((last..0.616).contains(&-v.x));
        assert!((v.y - angled.y).abs() < 1e-6 && (v.z - angled.z).abs() < 1e-6);
        last = -v.x;
    }
}

#[cfg(test)]
#[test]
fn only_a_loaded_trailing_heel_can_borrow_reach() {
    let t = Transfer::new(Walk::Player, 1.35).unwrap();
    let lever = Vec3::new(0., -0.12, 0.08);
    let full = t.trailing_roll(0.54, 0.86, lever, 0.);
    assert!(full > 0.06 && full <= 4_f32.to_radians());
    assert_eq!(t.trailing_roll(0.38, 0.86, lever, 0.), 0.);
    assert_eq!(t.trailing_roll(0.55, 0.86, lever, 0.013), 0.);
    assert_eq!(t.trailing_roll(0.55, 0.86, Vec3::NEG_Y, 0.), 0.);
    assert_eq!(t.trailing_roll(0.55, 0.86, Vec3::Z, 0.), 0.);
    assert_eq!(t.trailing_roll(0.55, 0., lever, 0.), 0.);
    let mut last = 0.;
    for i in 0..=100 {
        let r = i as f32 * 0.007;
        let angle = t.trailing_roll(r * 0.86, 0.86, lever, 0.);
        assert!(angle >= last && (angle - last) < 0.008);
        assert!((angle - t.trailing_roll(r, 1., lever, 0.)).abs() < 0.00001);
        last = angle;
    }
    for kind in [Walk::Resident, Walk::Everyday] {
        assert_eq!(
            Transfer::new(kind, 1.35)
                .unwrap()
                .trailing_roll(0.6, 0.86, lever, 0.),
            0.
        );
    }
}

#[cfg(test)]
#[test]
fn descent_uses_spare_reach_only_on_a_trailing_player_step() {
    let x = Transfer::new(Walk::Player, 1.35).unwrap();
    for dt in [1. / 30., 1. / 60., 1. / 120.] {
        let h = x.share_descent(0.46, 0.84, 0.023, 0.66 * dt, dt);
        assert!(h > 0.14 * dt && h < 0.26 * dt);
        assert_eq!(x.share_descent(0.46, 0.84, 0.023, 0.27 * dt, dt), 0.);
        assert_eq!(x.share_descent(0.46, 0.84, 0.023, -0.72 * dt, dt), 0.);
        assert_eq!(x.share_descent(0.21, 0.84, 0.023, 0.93 * dt, dt), 0.);
        assert_eq!(x.share_descent(0.46, 0.84, 0.011, 0.93 * dt, dt), 0.);
    }
    for k in 0..100 {
        let room = k as f32 / 1000.;
        let h = x.share_descent(0.39, 0.84, room, 0.015, 1. / 60.);
        assert!(h >= 0. && h <= 0.015 && h <= (room - 0.014 * 0.84).max(0.) + 1e-7);
    }
    for kind in [Walk::Resident, Walk::Everyday] {
        assert_eq!(
            Transfer::new(kind, 1.3)
                .unwrap()
                .share_descent(0.4, 0.8, 0.023, 0.018, 1. / 60.),
            0.
        );
    }
}
