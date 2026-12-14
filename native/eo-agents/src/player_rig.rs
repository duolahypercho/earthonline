//! Live 55-joint procedural & analytical-IK player pose controller.
//!
//! Runs directly on top of the player's own baked Rocketbox walk/idle clip
//! (with zero external motion-pack requirement) and writes exact skinning rows
//! to the renderer's existing `hero_palette_offset` slot.
//!
//! Drives:
//! 1. **Stair climbing & stair descending IK** — raycasted per-foot tread height
//!    planting, high arched swing-knee clearance over stair risers going up,
//!    controlled deepening stance-knee flex & toe-first landing going down,
//!    authentic forward climb lean / braced descent posture, downward gaze on
//!    descent, and subtle handrail-side hand poise.
//! 2. **Interactive reach-and-press / reach-and-turn arm IK** — right-arm 2-bone
//!    IK targeting exact 3D world positions for front/interior door handles,
//!    the garage door wall button, light switches, lamps, and fireplace ignition,
//!    with coordinated torso twist and head tracking.
//! 3. **Smooth sit-down / seated relax / stand-up animation** — lowers hips cleanly
//!    onto sofa, accent-chair, or dining-chair cushion height with 90° hip/knee
//!    flexion, feet planted flat on the floor, and relaxed hands on lap.

use glam::{Quat, Vec3};

use crate::hero_locomotion::write_skin_rows_exact;
use crate::library::Library;
use crate::pose_pool::{
    BipPose, J_HEAD, J_L_CALF, J_L_FARM, J_L_FOOT, J_L_HAND, J_L_THIGH, J_L_TOE, J_L_UARM, J_NECK, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM, J_R_FOOT, J_R_HAND, J_R_THIGH, J_R_TOE, J_R_UARM, J_SPINE, J_SPINE1, J_SPINE2, LIVE_POSE_JOINTS, sample_baked_slot, solve_two_bone_ik,
};

/// Dedicated 55-joint live palette clone of the player model (no external mocap DB required).
#[derive(Clone, Debug)]
pub struct PlayerLiveRig {
    pub model: u32,
    pub palette: u32,
    pub joints: u32,
    pub bind: Vec<[f32; 3]>,
}

/// Kind of physical 3D interaction the player's right arm is reaching toward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReachKind {
    DoorHandle,
    WallButton,
    LightSwitch,
    Fireplace,
}

/// Active interactive upper/full-body overlay requested by the gameplay/house controller.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum PlayerActionPose {
    #[default]
    None,
    /// Right-arm reach & trigger animation (`progress: 0.0 -> 1.0`).
    Reach {
        world_target: Vec3,
        progress: f32,
        kind: ReachKind,
    },
    /// Smoothly sitting on a sofa, accent chair, or dining chair (`blend: 0.0..=1.0`).
    Sit {
        seat_height_m: f32,
        blend: f32,
    },
}

/// Per-frame world & stair inputs fed into [`PlayerRigState::evaluate`].
#[derive(Clone, Copy, Debug)]
pub struct PlayerRigInput {
    pub feet: Vec3,
    pub yaw: f32,
    pub scale: f32,
    pub ground_speed: f32,
    pub walk_phase: f64,
    pub clip: u32,
    pub clip_phase: f32,
    pub dt: f32,
    pub time: f32,
    /// Signed stair slope ahead minus behind (`> 0.18` climbing UP, `< -0.18` walking DOWN).
    pub stair_grade: f32,
    /// Exact raycasted world floor/tread Y directly under the left foot XZ, if available.
    pub left_foot_y: Option<f32>,
    /// Exact raycasted world floor/tread Y directly under the right foot XZ, if available.
    pub right_foot_y: Option<f32>,
    /// `-1` handrail on player's left (+X), `+1` handrail on player's right (-X), `0` none.
    pub handrail_side: i8,
    /// Active door/button/switch/seat overlay.
    pub action: PlayerActionPose,
}

/// Persistent damped state for smooth stair/interaction transitions.
#[derive(Clone, Debug, Default)]
pub struct PlayerRigState {
    smooth_grade: f32,
    smooth_stair_w: f32,
    smooth_pelvis_y: f32,
    smooth_foot_dy: [f32; 2],
    /// Accumulated stair cadence phase (0..1) driven directly by distance moved on stairs.
    stair_phase: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn damp(cur: f32, target: f32, rate: f32, dt: f32) -> f32 {
    let a = 1.0 - (-rate * dt.clamp(0.0, 0.1)).exp();
    cur + (target - cur) * a
}

impl PlayerRigState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Whether the live rig should take over rendering for the player this frame.
    pub fn wants_live_rig(&self, inp: &PlayerRigInput) -> bool {
        self.smooth_stair_w > 0.015
            || inp.stair_grade.abs() > 0.15
            || !matches!(inp.action, PlayerActionPose::None)
    }

    /// Evaluate the 55-joint live pose and write exact skinning rows into `out_rows`.
    /// Returns the live model index when rows were written.
    pub fn evaluate(
        &mut self,
        lib: &Library,
        inp: &PlayerRigInput,
        out_rows: &mut Vec<[f32; 4]>,
    ) -> Option<u32> {
        let (live_model, joints, bind): (u32, usize, &[[f32; 3]]) = if let Some(hl) = &lib.hero_locomotion {
            (hl.model, hl.joints as usize, &hl.bind)
        } else if let Some(rig) = &lib.player_live_rig {
            (rig.model, rig.joints as usize, &rig.bind)
        } else {
            return None;
        };
        if bind.len() < LIVE_POSE_JOINTS {
            return None;
        }

        let dt = inp.dt.clamp(0.001, 0.05);
        let raw_stair_w = smoothstep(0.16, 0.40, inp.stair_grade.abs());
        self.smooth_grade = damp(self.smooth_grade, inp.stair_grade.clamp(-1.2, 1.2), 10.0, dt);
        self.smooth_stair_w = damp(self.smooth_stair_w, raw_stair_w, 12.0, dt);

        if !self.wants_live_rig(inp) {
            return None;
        }

        // Advance stair cadence smoothly from actual travel speed (~0.56 m per full 2-tread stride).
        if self.smooth_stair_w > 0.02 && inp.ground_speed > 0.04 {
            let stride_m = 0.58f32;
            self.stair_phase = (self.stair_phase + (inp.ground_speed * dt) / stride_m).rem_euclid(1.0);
        } else if inp.ground_speed <= 0.04 {
            self.stair_phase = (inp.walk_phase as f32).rem_euclid(1.0);
        }

        // Sample the player's own Rocketbox baked pose as the natural anatomical base.
        let base_model = lib.models.get(lib.meta.player_model as usize)?;
        let base_mesh = lib.meshes.get(base_model.meshes[0] as usize)?;
        let base_offset = base_mesh.pad[0] as usize;
        let base_joints = base_mesh.pad[1] as usize;

        let idle_phase = lib.meta.motion.clip_phase(crate::CLIP_IDLE as usize, 0, inp.time as f64);
        let mut pose = sample_baked_slot(lib, base_offset, base_joints, crate::CLIP_IDLE as usize, idle_phase, bind);

        let walk_blend = smoothstep(0.06, 0.45, inp.ground_speed);
        if walk_blend > 0.005 && !matches!(inp.action, PlayerActionPose::Sit { blend, .. } if blend > 0.5) {
            let walk_pose = sample_baked_slot(lib, base_offset, base_joints, inp.clip as usize, inp.clip_phase, bind);
            pose.blend_uniform(&walk_pose, bind, walk_blend);
        }

        let s = inp.scale.max(0.5);
        let world_rot = Quat::from_rotation_y(inp.yaw);

        // 1. Sit-down / Seated / Stand-up overlay (overrides stair gait while seated).
        match inp.action {
            PlayerActionPose::Sit { seat_height_m, blend } if blend > 0.005 => {
                apply_seated_pose(&mut pose, bind, seat_height_m / s, blend.clamp(0.0, 1.0), inp.time);
            }
            _ => {
                // 2. Real stair-climbing & stair-descending procedural + 2-bone analytical leg IK.
                if self.smooth_stair_w > 0.01 {
                    let l_dy = inp.left_foot_y.map(|gy| ((gy - inp.feet.y) / s).clamp(-0.30, 0.30)).unwrap_or(0.0);
                    let r_dy = inp.right_foot_y.map(|gy| ((gy - inp.feet.y) / s).clamp(-0.30, 0.30)).unwrap_or(0.0);
                    self.smooth_foot_dy[0] = damp(self.smooth_foot_dy[0], l_dy, 16.0, dt);
                    self.smooth_foot_dy[1] = damp(self.smooth_foot_dy[1], r_dy, 16.0, dt);
                    apply_stair_ik(
                        &mut pose,
                        bind,
                        self.smooth_stair_w,
                        self.smooth_grade,
                        self.stair_phase,
                        inp.ground_speed,
                        self.smooth_foot_dy,
                        inp.handrail_side,
                        &mut self.smooth_pelvis_y,
                        dt,
                    );
                } else {
                    self.smooth_pelvis_y = damp(self.smooth_pelvis_y, 0.0, 12.0, dt);
                    self.smooth_foot_dy = [0.0; 2];
                }

                // 3. Interactive reach-and-press / door-handle / light-switch / fireplace arm IK.
                if let PlayerActionPose::Reach { world_target, progress, kind } = inp.action {
                    let local_target = (world_rot.inverse() * (world_target - inp.feet)) / s;
                    apply_reach_ik(&mut pose, bind, local_target, progress.clamp(0.0, 1.0), kind);
                }
            }
        }

        out_rows.clear();
        write_skin_rows_exact(&pose, bind, joints, out_rows);
        Some(live_model)
    }
}

/// Apply realistic stair-climbing & stair-descending biomechanics on top of the base Rocketbox pose.
#[allow(clippy::too_many_arguments)]
pub fn apply_stair_ik(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    stair_w: f32,
    grade: f32,
    phase: f32,
    ground_speed: f32,
    foot_dy: [f32; 2],
    handrail_side: i8,
    smooth_pelvis_y: &mut f32,
    dt: f32,
) {
    let w = stair_w.clamp(0.0, 1.0);
    if w <= 1e-4 {
        return;
    }
    let up = grade >= 0.0;
    let move_w = smoothstep(0.04, 0.35, ground_speed);
    let tau = std::f32::consts::TAU;
    let theta = phase * tau;

    // Alternating left / right swing envelopes in 0..1 (left swings during 0..0.5, right during 0.5..1.0).
    let l_swing = theta.sin().max(0.0);
    let r_swing = (-theta.sin()).max(0.0);
    // Stride fore/aft sweep in body-local +Z (m in authored height space).
    let step_len = if up { 0.20 } else { 0.19 } * move_w;
    let l_z_off = -theta.cos() * step_len;
    let r_z_off = theta.cos() * step_len;

    // Pelvis vertical dip so the lower leg reaches the tread cleanly without locking the knee straight.
    let lowest_foot_dy = foot_dy[0].min(foot_dy[1]).min(0.0);
    let base_drop = if up { -0.052 } else { -0.068 };
    let bob = (2.0 * theta).cos() * if up { 0.024 } else { 0.018 } * move_w;
    let target_pelvis_y = (base_drop + lowest_foot_dy * 0.45 + bob) * w;
    *smooth_pelvis_y = damp(*smooth_pelvis_y, target_pelvis_y, 16.0, dt);

    // Subtle lateral weight shift over the stance foot.
    let hip_sway_x = (r_swing - l_swing) * 0.024 * move_w * w;
    for p in &mut pose.pos {
        p.y += *smooth_pelvis_y;
        p.x += hip_sway_x;
    }

    // Torso pitch & head gaze compensation:
    // - Climbing UP: lean ~12 deg forward (+X rotation in +Z forward / +Y up / +X left frame),
    //   head counter-tilts slightly back so eyes look smoothly up the steps.
    // - Walking DOWN: upright / gently braced -4 deg torso pitch, head looks ~13 deg downward
    //   watching the treads ahead.
    let spine_pitch = if up { 0.21 } else { -0.07 } * w;
    let head_pitch = if up { -0.10 } else { 0.23 } * w;
    let spine_twist = (l_swing - r_swing) * 0.075 * move_w * w;
    pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(spine_pitch * 0.42) * Quat::from_rotation_y(spine_twist * 0.5));
    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(spine_pitch * 0.34));
    pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x(spine_pitch * 0.24) * Quat::from_rotation_y(spine_twist * 0.5));
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(head_pitch * 0.45));
    pose.rotate_subtree(J_HEAD, Quat::from_rotation_x(head_pitch * 0.55));

    // Per-foot analytical 2-bone leg IK onto the stair treads.
    let legs = [
        (0usize, J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE, l_swing, l_z_off, 1.0f32),
        (1usize, J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE, r_swing, r_z_off, -1.0f32),
    ];
    for (idx, thigh, calf, foot, toe, swing, z_off, x_sign) in legs {
        let bind_foot = Vec3::from(bind[foot]);
        let base_ankle_y = bind_foot.y;
        let tread_dy = foot_dy[idx];

        // Swing lift clears the 18.5 cm stair riser cleanly going up, and clears the nosing cleanly going down.
        let swing_arch = if up {
            // High forward knee lift peaking at mid-swing + forward reach onto the next tread up!
            let lift = 0.22 * swing.powf(0.82) * move_w;
            let step_climb_y = if z_off > 0.0 { 0.14 * (z_off / step_len.max(0.05)).clamp(0.0, 1.0) } else { -0.06 * (-z_off / step_len.max(0.05)).clamp(0.0, 1.0) };
            lift + step_climb_y * move_w
        } else {
            // Controlled toe-first drop onto the lower tread ahead, trailing foot stays up on upper tread!
            let nosing_clear = 0.085 * swing * move_w;
            let step_drop_y = if z_off > 0.0 { -0.15 * (z_off / step_len.max(0.05)).clamp(0.0, 1.0) } else { 0.10 * (-z_off / step_len.max(0.05)).clamp(0.0, 1.0) };
            nosing_clear + step_drop_y * move_w
        };

        let target_x = bind_foot.x + x_sign * 0.015 * w;
        let target_y = (base_ankle_y + (tread_dy * (1.0 - swing * 0.65) + swing_arch)).max(base_ankle_y - 0.26);
        let target_z = bind_foot.z + z_off;
        let stair_target = Vec3::new(target_x, target_y, target_z);
        let blended_target = pose.pos[foot].lerp(stair_target, w);

        // Knee always tracks cleanly forward (+Z) with tiny natural outward track so knees never cross.
        let knee_pole = Vec3::new(x_sign * 0.12, 0.15, 0.98).normalize();
        solve_two_bone_ik(pose, thigh, calf, foot, blended_target, knee_pole);

        // Foot / ankle pitch: dorsiflex gently while lifting up, plantarflex toe-first while descending.
        let ankle_pitch = if up {
            -0.18 * swing * move_w * w
        } else {
            0.22 * swing * move_w * w
        };
        if ankle_pitch.abs() > 1e-3 {
            pose.rotate_subtree(foot, Quat::from_rotation_x(ankle_pitch));
            let _ = toe;
        }
    }

    // Arm biomechanics on stairs: natural bent-elbow climb pump + subtle handrail glide when beside a wall rail.
    let arms = [
        (J_L_UARM, J_L_FARM, J_L_HAND, 1.0f32, r_swing - l_swing, handrail_side < 0),
        (J_R_UARM, J_R_FARM, J_R_HAND, -1.0f32, l_swing - r_swing, handrail_side > 0),
    ];
    for (uarm, farm, hand, x_sign, opp_swing, on_rail) in arms {
        let shoulder = pose.pos[uarm];
        let want_hand = if on_rail {
            // Light relaxed hand glide near waist-height wall handrail (0.90 m above tread).
            Vec3::new(
                shoulder.x + x_sign * 0.14,
                (0.92 + *smooth_pelvis_y + if up { 0.06 } else { -0.05 }).clamp(0.74, 1.15),
                shoulder.z + 0.24 + opp_swing * 0.04 * move_w,
            )
        } else {
            // Natural bent-elbow climb/descent counterbalance swing.
            let swing_z = opp_swing * if up { 0.18 } else { 0.11 } * move_w;
            let elbow_lift = if up { 0.12 } else { 0.06 } * move_w;
            Vec3::new(
                shoulder.x + x_sign * if up { 0.06 } else { 0.10 },
                shoulder.y - 0.42 + elbow_lift + swing_z.max(0.0) * 0.35,
                shoulder.z + 0.14 + swing_z,
            )
        };
        let target = pose.pos[hand].lerp(want_hand, w * (0.45 + 0.55 * move_w));
        let elbow_pole = Vec3::new(x_sign * 0.45, -0.45, -0.78).normalize();
        solve_two_bone_ik(pose, uarm, farm, hand, target, elbow_pole);
    }

    let _ = pose.pos[J_PELVIS];
}

/// Right-arm 2-bone analytical IK reaching smoothly to a door handle, garage wall button,
/// light switch, or fireplace hearth (with coordinated spine turn and head gaze).
pub fn apply_reach_ik(pose: &mut BipPose, _bind: &[[f32; 3]], local_target: Vec3, progress: f32, kind: ReachKind) {
    // Smooth bell envelope: reach out 0..0.38, hold/press/turn 0.38..0.66, return cleanly 0.66..1.0.
    let w = if progress < 0.38 {
        smoothstep(0.0, 0.38, progress)
    } else if progress < 0.66 {
        1.0
    } else {
        1.0 - smoothstep(0.66, 1.0, progress)
    };
    if w <= 1e-4 {
        return;
    }

    // Clamp target inside comfortable anatomical forward right-arm reach envelope so the arm
    // never twists backward behind the torso or dislocates the shoulder.
    let shoulder = pose.pos[J_R_UARM];
    let safe_target = Vec3::new(local_target.x, local_target.y, local_target.z.max(shoulder.z + 0.16));
    let to_t = safe_target - shoulder;
    let max_reach = 0.68f32;
    let clamped = if to_t.length() > max_reach {
        shoulder + to_t.normalize() * max_reach
    } else if to_t.length() < 0.16 {
        shoulder + Vec3::new(-0.08, -0.05, 0.36)
    } else {
        safe_target
    };

    // Subtle press push-in right at the contact peak for wall buttons & light switches.
    let press_push = if matches!(kind, ReachKind::WallButton | ReachKind::LightSwitch) {
        let press_t = ((progress - 0.42) / 0.16).clamp(0.0, 1.0);
        (press_t * std::f32::consts::PI).sin() * 0.032
    } else {
        0.0
    };
    let forward_dir = (clamped - shoulder).normalize_or(Vec3::Z);
    let reach_pos = clamped + forward_dir * press_push;

    // Gentle torso lean/turn toward target so the gesture reads natural from both 3rd-person & camera angles.
    let yaw_to = (-local_target.x).atan2(local_target.z.max(0.15)).clamp(-0.42, 0.42);
    let pitch_to = if kind == ReachKind::Fireplace {
        0.24
    } else if local_target.y < 1.05 {
        0.08
    } else {
        -0.02
    };
    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(yaw_to * 0.25 * w) * Quat::from_rotation_x(pitch_to * 0.5 * w));
    pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(yaw_to * 0.30 * w) * Quat::from_rotation_x(pitch_to * 0.5 * w));
    pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_y(yaw_to * 0.18 * w));
    pose.rotate_subtree(J_HEAD, Quat::from_rotation_y(yaw_to * 0.45 * w));

    let cur_hand = pose.pos[J_R_HAND];
    let target = cur_hand.lerp(reach_pos, w);
    let elbow_pole = Vec3::new(-0.55, -0.58, -0.60).normalize();
    solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, elbow_pole);

    // Subtle wrist twist for turning a door lever handle.
    if kind == ReachKind::DoorHandle {
        let twist = ((progress - 0.36) / 0.26).clamp(0.0, 1.0);
        let twist_rad = (twist * std::f32::consts::PI).sin() * 0.42 * w;
        pose.rotate_subtree(J_R_HAND, Quat::from_rotation_z(twist_rad));
    }
}

/// Smooth sit-down / relaxed seated / stand-up animation on sofa, armchair, or dining chair.
pub fn apply_seated_pose(pose: &mut BipPose, bind: &[[f32; 3]], seat_h_authored: f32, blend: f32, time: f32) {
    let w = smoothstep(0.0, 1.0, blend);
    if w <= 1e-4 {
        return;
    }

    // Target pelvis rests cleanly on cushion (seat surface + ~10 cm hip-joint radius).
    let bind_pelvis_y = bind[J_PELVIS][1];
    let target_pelvis_y = (seat_h_authored + 0.11).clamp(0.42, 0.72);
    let drop_y = (target_pelvis_y - bind_pelvis_y) * w;
    let shift_z = -0.06 * w;
    for p in &mut pose.pos {
        p.y += drop_y;
        p.z += shift_z;
    }

    // Relaxed seated spine recline + subtle calm breathing.
    let breath = (time * 1.45).sin() * 0.015 * w;
    pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(-0.07 * w));
    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x((-0.05 + breath) * w));
    pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x((-0.03 + breath) * w));
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(0.06 * w));

    // Legs: thighs forward ~90 deg, shins vertical, shoes planted flat on the floor/rug!
    for (thigh, calf, foot, x_sign) in [
        (J_L_THIGH, J_L_CALF, J_L_FOOT, 1.0f32),
        (J_R_THIGH, J_R_CALF, J_R_FOOT, -1.0f32),
    ] {
        let bind_foot = Vec3::from(bind[foot]);
        let hip = pose.pos[thigh];
        let l1 = (pose.pos[calf] - hip).length();
        let seated_ankle = Vec3::new(
            bind_foot.x + x_sign * 0.025,
            bind_foot.y,
            hip.z + l1 * 0.88,
        );
        let target = pose.pos[foot].lerp(seated_ankle, w);
        let knee_pole = Vec3::new(x_sign * 0.14, 0.88, 0.45).normalize();
        solve_two_bone_ik(pose, thigh, calf, foot, target, knee_pole);
    }

    // Arms: relaxed hands resting naturally over thighs / lap.
    for (uarm, farm, hand, thigh, x_sign) in [
        (J_L_UARM, J_L_FARM, J_L_HAND, J_L_THIGH, 1.0f32),
        (J_R_UARM, J_R_FARM, J_R_HAND, J_R_THIGH, -1.0f32),
    ] {
        let hip = pose.pos[thigh];
        let lap_hand = Vec3::new(hip.x + x_sign * 0.06, hip.y + 0.08, hip.z + 0.28);
        let target = pose.pos[hand].lerp(lap_hand, w);
        let elbow_pole = Vec3::new(x_sign * 0.55, -0.55, -0.62).normalize();
        solve_two_bone_ik(pose, uarm, farm, hand, target, elbow_pole);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_bind() -> Vec<[f32; 3]> {
        let mut b = vec![[0.0, 0.95, 0.0]; LIVE_POSE_JOINTS];
        b[J_PELVIS] = [0.0, 0.95, 0.0];
        b[J_SPINE] = [0.0, 1.06, 0.0];
        b[J_SPINE1] = [0.0, 1.20, 0.0];
        b[J_SPINE2] = [0.0, 1.36, 0.0];
        b[J_NECK] = [0.0, 1.48, 0.0];
        b[J_HEAD] = [0.0, 1.60, 0.0];
        b[J_L_UARM] = [0.18, 1.42, 0.0];
        b[J_L_FARM] = [0.22, 1.14, 0.02];
        b[J_L_HAND] = [0.24, 0.88, 0.05];
        b[J_R_CLAV] = [-0.08, 1.44, 0.0];
        b[J_R_UARM] = [-0.18, 1.42, 0.0];
        b[J_R_FARM] = [-0.22, 1.14, 0.02];
        b[J_R_HAND] = [-0.24, 0.88, 0.05];
        b[J_L_THIGH] = [0.095, 0.92, 0.0];
        b[J_L_CALF] = [0.095, 0.50, 0.02];
        b[J_L_FOOT] = [0.095, 0.08, 0.0];
        b[J_L_TOE] = [0.095, 0.03, 0.14];
        b[J_R_THIGH] = [-0.095, 0.92, 0.0];
        b[J_R_CALF] = [-0.095, 0.50, 0.02];
        b[J_R_FOOT] = [-0.095, 0.08, 0.0];
        b[J_R_TOE] = [-0.095, 0.03, 0.14];
        b
    }

    #[test]
    fn stair_climb_lifts_swing_foot_cleanly_over_riser_and_preserves_bone_lengths() {
        let bind = test_bind();
        let mut pose = BipPose::bind(&bind);
        let l1_orig = (pose.pos[J_L_CALF] - pose.pos[J_L_THIGH]).length();
        let l2_orig = (pose.pos[J_L_FOOT] - pose.pos[J_L_CALF]).length();
        let mut py = 0.0;
        // phase = 0.25 -> left leg at peak swing lift!
        apply_stair_ik(&mut pose, &bind, 1.0, 0.65, 0.25, 1.2, [0.12, 0.0], -1, &mut py, 0.016);
        assert!(pose.pos[J_L_FOOT].y > bind[J_L_FOOT][1] + 0.16, "left swing foot should clear riser, got y={:.3}", pose.pos[J_L_FOOT].y);
        assert!(pose.pos[J_L_CALF].z > pose.pos[J_L_THIGH].z + 0.10, "left knee should drive forward on climb");
        let l1_now = (pose.pos[J_L_CALF] - pose.pos[J_L_THIGH]).length();
        let l2_now = (pose.pos[J_L_FOOT] - pose.pos[J_L_CALF]).length();
        assert!((l1_now - l1_orig).abs() < 1e-3 && (l2_now - l2_orig).abs() < 1e-3, "bone lengths drifted");
    }

    #[test]
    fn wall_button_reach_ik_brings_right_hand_to_target() {
        let bind = test_bind();
        let mut pose = BipPose::bind(&bind);
        let target = Vec3::new(-0.14, 1.32, 0.44);
        apply_reach_ik(&mut pose, &bind, target, 0.50, ReachKind::WallButton);
        let err = (pose.pos[J_R_HAND] - target).length();
        assert!(err < 0.06, "right hand should reach wall button, err={err:.3}m");
    }

    #[test]
    fn seated_pose_lowers_pelvis_and_plants_feet_with_flexed_knees() {
        let bind = test_bind();
        let mut pose = BipPose::bind(&bind);
        apply_seated_pose(&mut pose, &bind, 0.46, 1.0, 0.0);
        assert!(pose.pos[J_PELVIS].y < 0.65, "pelvis should lower onto seat, y={:.3}", pose.pos[J_PELVIS].y);
        assert!(pose.pos[J_L_CALF].z > pose.pos[J_L_THIGH].z + 0.25, "knees should extend forward when seated");
        assert!((pose.pos[J_L_FOOT].y - bind[J_L_FOOT][1]).abs() < 0.05, "left foot should stay planted on floor");
    }
}
