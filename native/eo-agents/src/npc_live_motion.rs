//! Opt-in near-field live NPC animation, critically-damped inertialization,
//! hierarchical eyes -> head -> shoulders anticipation, unified respiration,
//! composable posture/gesture layers, trajectory warping, world-space foot
//! locking, and per-frame biomechanical auditing (`--npc-live-motion`).
//!
//! Strictly CPU-only and independent of optional `external/` motion packs:
//! works identically over baked avatar clips (`LivePosePool`) AND over the
//! canonical 55-joint `Bip01` bind skeleton + synthesized locomotion base pose.

use crate::gait;
use crate::pose_pool::{
    BipPose, J_HEAD, J_JAW, J_L_CALF, J_L_CLAV, J_L_FARM, J_L_FINGER0, J_L_FOOT, J_L_HAND,
    J_L_THIGH, J_L_TOE, J_L_UARM, J_LEYE, J_NECK, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM,
    J_R_FINGER0, J_R_FOOT, J_R_HAND, J_R_THIGH, J_R_TOE, J_R_UARM, J_REYE, J_SPINE, J_SPINE1,
    J_SPINE2, JOINT_PARENT, LIVE_POSE_JOINTS, apply_grip_fingers, mask_left_arm, mask_right_arm,
    mask_upper_body, normalize_relaxed_hand, orient_hand_frame, reset_fingers_to_bind,
    solve_two_bone_ik,
};
use eo_sim::output::{HeldPropKind, NpcBehaviorCue, NpcReactionKind, NpcRichState, SocialState};
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

// ------------------------------------------------------------------ Global Kill Switch

static NPC_LIVE_MOTION_ON: AtomicBool = AtomicBool::new(false);

/// (`--npc-live-motion`) Enable or disable the near-field live NPC animation stack.
/// Defaults to `false`; when `false`, `LivePosePool` and `FacialController` keep
/// exact baseline behavior.
pub fn set_enabled(on: bool) {
    NPC_LIVE_MOTION_ON.store(on, Ordering::Relaxed);
}

/// Returns whether `--npc-live-motion` is currently enabled.
#[inline]
pub fn enabled() -> bool {
    NPC_LIVE_MOTION_ON.load(Ordering::Relaxed)
}

// ------------------------------------------------------------------ Hard Biomechanical Gates

/// Maximum allowed cumulative planted-foot world-space slide (cm).
pub const MAX_FOOT_SLIDE_CM_GATE: f32 = 1.5;
/// Maximum allowed vertical sole-to-ground/slope/curb lock error on planted feet (cm).
pub const MAX_GROUND_ERR_CM_GATE: f32 = 1.5;
/// Maximum allowed bone-length deviation relative to bind skeleton (mm).
pub const MAX_BONE_DRIFT_MM_GATE: f32 = 1.0;
/// Maximum allowed per-frame parent-relative joint angular velocity (deg/s).
pub const MAX_JOINT_VEL_DEG_S_GATE: f32 = 900.0;

// Anticipation chain time constants (seconds): crisp 3-tier eyes -> head -> shoulders lead-in.
const TAU_EYE_S: f32 = 0.055;
const TAU_HEAD_S: f32 = 0.18;
const TAU_SHOULDER_S: f32 = 0.36;
/// Human saccade peak angular speed saturation (rad/s, ~620 deg/s).
const MAX_EYE_RATE_RAD_S: f32 = 10.8;

// Strict parent-relative anatomical gaze bounds (radians).
const MAX_SHOULDER_YAW_RAD: f32 = 20.0_f32.to_radians();
const MAX_HEAD_REL_YAW_RAD: f32 = 68.0_f32.to_radians();
const MAX_EYE_REL_YAW_RAD: f32 = 34.0_f32.to_radians();
const MAX_EYE_REL_PITCH_RAD: f32 = 24.0_f32.to_radians();

// Automatic pose-jump inertialization threshold (18 deg in parent-relative space).
const AUTO_INERT_JUMP_RAD: f32 = 18.0_f32.to_radians();

// Per-joint smooth angular slew ceilings (deg/s), safely inside the 380–620 deg/s natural human band.
const MAX_UPPER_SLEW_DEG_S: f32 = 520.0;
const MAX_LEG_SLEW_DEG_S: f32 = 575.0;
const MAX_PLANTED_LEG_SLEW_DEG_S: f32 = 605.0;

// ------------------------------------------------------------------ Math & NaN-Safe Helpers

#[inline]
fn finite_or(x: f32, fallback: f32) -> f32 {
    if x.is_finite() { x } else { fallback }
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let denom = b - a;
    if denom.abs() < 1e-8 {
        return if x >= b { 1.0 } else { 0.0 };
    }
    let t = ((x - a) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[inline]
fn exp_alpha(dt: f32, tau: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 0.0;
    }
    if !tau.is_finite() || tau <= 1e-5 {
        1.0
    } else {
        (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0)
    }
}

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

#[inline]
fn hash01(seed: u64, salt: u64) -> f32 {
    let h = hash_u64(seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    ((h >> 40) as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn safe_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn safe_slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let a = safe_quat(a);
    let mut b = safe_quat(b);
    if a.dot(b) < 0.0 {
        b = -b;
    }
    let t = finite_or(t, 0.0).clamp(0.0, 1.0);
    safe_quat(a.slerp(b, t))
}

#[inline]
fn safe_rotation_arc(from: Vec3, to: Vec3) -> Quat {
    if !from.is_finite() || !to.is_finite() {
        return Quat::IDENTITY;
    }
    let fl = from.length_squared();
    let tl = to.length_squared();
    if fl < 1e-10 || tl < 1e-10 {
        return Quat::IDENTITY;
    }
    let a = from / fl.sqrt();
    let b = to / tl.sqrt();
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if dot > 0.999999 {
        return Quat::IDENTITY;
    }
    if dot < -0.999999 {
        let ortho = if a.x.abs() < 0.85 { Vec3::X } else { Vec3::Y };
        let axis = a.cross(ortho).normalize_or(Vec3::Z);
        return Quat::from_axis_angle(axis, std::f32::consts::PI);
    }
    safe_quat(Quat::from_rotation_arc(a, b))
}

#[inline]
fn decay_spring_damper_f32(x: &mut f32, v: &mut f32, halflife: f32, dt: f32) {
    if !x.is_finite() {
        *x = 0.0;
    }
    if !v.is_finite() {
        *v = 0.0;
    }
    let y = (4.0 * std::f32::consts::LN_2) / halflife.max(1e-4);
    let j1 = *v + *x * y;
    let eydt = (-y * dt).exp();
    *x = eydt * (*x + j1 * dt);
    *v = eydt * (*v - j1 * y * dt);
    if !x.is_finite() || !v.is_finite() {
        *x = 0.0;
        *v = 0.0;
    }
}

#[inline]
fn decay_spring_damper_vec3(x: &mut Vec3, v: &mut Vec3, halflife: f32, dt: f32) {
    if !x.is_finite() {
        *x = Vec3::ZERO;
    }
    if !v.is_finite() {
        *v = Vec3::ZERO;
    }
    let y = (4.0 * std::f32::consts::LN_2) / halflife.max(1e-4);
    let j1 = *v + *x * y;
    let eydt = (-y * dt).exp();
    *x = (*x + j1 * dt) * eydt;
    *v = (*v - j1 * y * dt) * eydt;
    if !x.is_finite() || !v.is_finite() {
        *x = Vec3::ZERO;
        *v = Vec3::ZERO;
    }
}

#[inline]
pub(crate) fn track_spring_f32(x: &mut f32, v: &mut f32, goal: f32, halflife: f32, dt: f32) {
    let goal = finite_or(goal, 0.0);
    let mut dx = finite_or(*x, goal) - goal;
    decay_spring_damper_f32(&mut dx, v, halflife, dt);
    *x = goal + dx;
}

#[inline]
pub(crate) fn track_spring_vec3(x: &mut Vec3, v: &mut Vec3, goal: Vec3, halflife: f32, dt: f32) {
    let goal = if goal.is_finite() { goal } else { Vec3::ZERO };
    let mut dx = if x.is_finite() { *x - goal } else { Vec3::ZERO };
    decay_spring_damper_vec3(&mut dx, v, halflife, dt);
    *x = goal + dx;
}

#[inline]
fn quat_to_scaled_axis_short(mut q: Quat) -> Vec3 {
    if !q.is_finite() || q.length_squared() < 1e-8 {
        return Vec3::ZERO;
    }
    q = q.normalize();
    if q.w < 0.0 {
        q = -q;
    }
    let (axis, angle) = q.to_axis_angle();
    if angle.is_finite() && axis.is_finite() {
        axis * angle
    } else {
        Vec3::ZERO
    }
}

#[inline]
fn quat_from_scaled_axis(v: Vec3) -> Quat {
    if !v.is_finite() {
        return Quat::IDENTITY;
    }
    let len = v.length();
    if len < 1e-6 || !len.is_finite() {
        Quat::IDENTITY
    } else {
        safe_quat(Quat::from_axis_angle(v / len, len))
    }
}

fn pose_to_local_quats(pose: &BipPose) -> [Quat; LIVE_POSE_JOINTS] {
    let mut loc = [Quat::IDENTITY; LIVE_POSE_JOINTS];
    loc[0] = safe_quat(pose.dq[0]);
    for k in 1..LIVE_POSE_JOINTS {
        let par = JOINT_PARENT[k].unwrap_or(0);
        let qp = safe_quat(pose.dq[par]);
        let qk = if pose.dq[k].is_finite() && pose.dq[k].length_squared() > 1e-6 {
            pose.dq[k].normalize()
        } else {
            qp
        };
        let mut rel = safe_quat(qp.inverse() * qk);
        if rel.w < 0.0 {
            rel = -rel;
        }
        loc[k] = rel;
    }
    loc
}

fn pose_from_local_quats(pelvis_pos: Vec3, loc: &[Quat; LIVE_POSE_JOINTS], bind: &[[f32; 3]]) -> BipPose {
    let mut out = BipPose::bind(bind);
    out.pos[0] = if pelvis_pos.is_finite() {
        pelvis_pos
    } else {
        Vec3::from(bind[J_PELVIS])
    };
    out.dq[0] = safe_quat(loc[0]);
    for k in 1..LIVE_POSE_JOINTS {
        let par = JOINT_PARENT[k].unwrap_or(0);
        out.dq[k] = safe_quat(out.dq[par] * safe_quat(loc[k]));
    }
    out.solve_fk(bind);
    out
}

/// Hard post-step finite-pose safeguard: guarantees every joint position is finite
/// and every joint quaternion is finite & unit-length across all 55 joints.
fn sanitize_pose_finite(pose: &mut BipPose, bind: &[[f32; 3]]) {
    if !pose.pos[J_PELVIS].is_finite() {
        pose.pos[J_PELVIS] = Vec3::from(bind[J_PELVIS]);
    }
    pose.dq[0] = safe_quat(pose.dq[0]);
    for k in 1..LIVE_POSE_JOINTS {
        let par = JOINT_PARENT[k].unwrap_or(0);
        if !pose.dq[k].is_finite() || pose.dq[k].length_squared() < 1e-6 {
            pose.dq[k] = pose.dq[par];
        } else {
            pose.dq[k] = pose.dq[k].normalize();
        }
    }
    pose.solve_fk(bind);
    for k in 0..LIVE_POSE_JOINTS {
        if !pose.pos[k].is_finite() {
            pose.pos[k] = Vec3::from(bind[k]);
        }
    }
}

/// Returns true iff every joint `pos[k]` is finite and every `dq[k]` is finite and unit-length.
pub fn is_pose_finite(pose: &BipPose) -> bool {
    for k in 0..LIVE_POSE_JOINTS {
        if !pose.pos[k].is_finite() || !pose.dq[k].is_finite() {
            return false;
        }
        if (pose.dq[k].length_squared() - 1.0).abs() > 1e-3 {
            return false;
        }
    }
    true
}

// ------------------------------------------------------------------ Canonical 55-Joint Bip01 Bind

/// Canonical symmetric 55-joint `Bip01` standing bind skeleton in cooked avatar
/// space (`+X` left, `+Y` up, `+Z` forward, standing sole datum at `y = 0.0`,
/// adult stature ~1.72 m). Used by CPU sandboxes and tests when `external/` packs
/// are absent.
pub fn canonical_bip_bind() -> [[f32; 3]; LIVE_POSE_JOINTS] {
    let mut b = [[0.0f32; 3]; LIVE_POSE_JOINTS];
    // Pelvis, spine, neck, head, jaw, eyes
    b[J_PELVIS] = [0.0, 0.95, 0.0];
    b[J_SPINE] = [0.0, 1.07, 0.0];
    b[J_SPINE1] = [0.0, 1.22, 0.0];
    b[J_SPINE2] = [0.0, 1.38, 0.0];
    b[J_NECK] = [0.0, 1.48, 0.0];
    b[J_HEAD] = [0.0, 1.56, 0.0];
    b[J_JAW] = [0.0, 1.535, 0.045];
    b[J_LEYE] = [0.032, 1.63, 0.085];
    b[J_REYE] = [-0.032, 1.63, 0.085];

    // Left arm (+X)
    b[J_L_CLAV] = [0.055, 1.44, 0.0];
    b[J_L_UARM] = [0.185, 1.42, 0.0];
    b[J_L_FARM] = [0.215, 1.13, -0.01];
    b[J_L_HAND] = [0.230, 0.87, 0.015];
    let thumb_l = [[0.224, 0.842, 0.045], [0.220, 0.818, 0.062], [0.218, 0.796, 0.072]];
    for s in 0..3 {
        b[J_L_FINGER0 + s] = thumb_l[s];
    }
    let f_z = [0.038f32, 0.018, -0.002, -0.022];
    let f_len = [0.028f32, 0.030, 0.028, 0.023];
    for f in 0..4 {
        let base = J_L_FINGER0 + (f + 1) * 3;
        let z = f_z[f];
        let seg = f_len[f];
        b[base] = [0.230, 0.835, z];
        b[base + 1] = [0.230, 0.835 - seg, z];
        b[base + 2] = [0.230, 0.835 - seg * 1.82, z];
    }

    // Right arm (-X exact mirror)
    b[J_R_CLAV] = [-0.055, 1.44, 0.0];
    b[J_R_UARM] = [-0.185, 1.42, 0.0];
    b[J_R_FARM] = [-0.215, 1.13, -0.01];
    b[J_R_HAND] = [-0.230, 0.87, 0.015];
    for s in 0..3 {
        b[J_R_FINGER0 + s] = [-thumb_l[s][0], thumb_l[s][1], thumb_l[s][2]];
    }
    for f in 0..4 {
        let base = J_R_FINGER0 + (f + 1) * 3;
        let z = f_z[f];
        let seg = f_len[f];
        b[base] = [-0.230, 0.835, z];
        b[base + 1] = [-0.230, 0.835 - seg, z];
        b[base + 2] = [-0.230, 0.835 - seg * 1.82, z];
    }

    // Left leg (+X) & Right leg (-X): thigh 0.42 m, calf 0.42 m, ankle at y = 0.08 m, toe at y = 0.02 m
    b[J_L_THIGH] = [0.095, 0.92, 0.0];
    b[J_L_CALF] = [0.095, 0.50, 0.0];
    b[J_L_FOOT] = [0.095, 0.08, 0.0];
    b[J_L_TOE] = [0.095, 0.02, 0.14];

    b[J_R_THIGH] = [-0.095, 0.92, 0.0];
    b[J_R_CALF] = [-0.095, 0.50, 0.0];
    b[J_R_FOOT] = [-0.095, 0.08, 0.0];
    b[J_R_TOE] = [-0.095, 0.02, 0.14];
    b
}

// ------------------------------------------------------------------ Soft-Knee Leg IK & Joint Clamps

/// 2-bone analytical leg IK with smooth asymptotic soft-knee extension guard and
/// medial valgus protection (`side_sign = +1.0` left, `-1.0` right).
fn solve_soft_leg_ik(
    pose: &mut BipPose,
    thigh: usize,
    calf: usize,
    foot: usize,
    target: Vec3,
    side_sign: f32,
) {
    if !target.is_finite() {
        return;
    }
    let p_r = pose.pos[thigh];
    let p_m = pose.pos[calf];
    let p_e = pose.pos[foot];
    if !p_r.is_finite() || !p_m.is_finite() || !p_e.is_finite() {
        return;
    }
    let l1 = (p_m - p_r).length();
    let l2 = (p_e - p_m).length();
    if l1 < 1e-4 || l2 < 1e-4 {
        return;
    }
    let d_vec = target - p_r;
    let raw_dist = d_vec.length();
    let max_reach = l1 + l2;
    let min_reach = (l1 - l2).abs() + 0.02;
    let soft_start = max_reach * 0.968;
    let soft_cap = max_reach * 0.991;
    let dist = if raw_dist <= min_reach {
        min_reach
    } else if raw_dist > soft_start {
        let margin = (soft_cap - soft_start).max(1e-4);
        soft_start + margin * ((raw_dist - soft_start) / margin).tanh()
    } else {
        raw_dist
    };
    let dn = d_vec.normalize_or(Vec3::NEG_Y);

    let pelvis_fwd = (pose.dq[J_PELVIS] * Vec3::Z).normalize_or(Vec3::Z);
    let pelvis_lat = (pose.dq[J_PELVIS] * Vec3::X).normalize_or(Vec3::X);
    let want_pole_raw = (pelvis_fwd + pelvis_lat * (0.06 * side_sign)).normalize_or(Vec3::Z);
    let mut pole = (want_pole_raw - dn * want_pole_raw.dot(dn)).normalize_or(Vec3::Z);
    let medial_tilt = -pole.dot(pelvis_lat) * side_sign;
    if medial_tilt > 0.04 {
        pole += pelvis_lat * (side_sign * (medial_tilt - 0.04));
        pole = (pole - dn * pole.dot(dn)).normalize_or(Vec3::Z);
    }

    let ca = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sa = (1.0 - ca * ca).max(0.0).sqrt();
    let mid_want = p_r + dn * (l1 * ca) + pole * (l1 * sa);
    let end_want = p_r + dn * dist;

    let cur_u = (pose.pos[calf] - p_r).normalize_or(dn);
    let want_u = (mid_want - p_r).normalize_or(dn);
    pose.rotate_subtree(thigh, safe_rotation_arc(cur_u, want_u));

    let cur_l = (pose.pos[foot] - pose.pos[calf]).normalize_or(dn);
    let want_l = (end_want - pose.pos[calf]).normalize_or(dn);
    pose.rotate_subtree(calf, safe_rotation_arc(cur_l, want_l));
}

/// A shortest-arc solve locates the knee but leaves arbitrary axial twist
/// from the sampled clip. Build the hinge frame from the solved bend plane
/// so the local slew cap only limits changes in the leg itself.
fn align_leg_hinge(pose: &mut BipPose, bind: &[[f32; 3]], foot: usize) {
    let upper = (pose.pos[foot - 1] - pose.pos[foot - 2]).normalize_or(Vec3::NEG_Y);
    let lower = (pose.pos[foot] - pose.pos[foot - 1]).normalize_or(Vec3::NEG_Y);
    let Some(axis) = upper.cross(lower).try_normalize() else { return };
    for (joint, down) in [(foot - 2, upper), (foot - 1, lower)] {
        let frame = Mat3::from_cols(axis, -down, axis.cross(-down));
        let rest = Vec3::from(bind[joint + 1]) - Vec3::from(bind[joint]);
        pose.dq[joint] = safe_quat(Quat::from_mat3(&frame) * safe_rotation_arc(rest.normalize_or(Vec3::NEG_Y), Vec3::NEG_Y));
    }
}

/// 2-bone arm IK with safe physiological reach bounds (`[36%, 97.5%]` of arm span so elbows
/// stay strictly within `[25 deg, 138 deg]` flexion) plus pure axial humeral alignment so
/// `dq[uarm] * -X` matches the realized bend plane `u × l` (zero hyperextensions, exact wrists).
fn solve_arm_ik_aligned(
    pose: &mut BipPose,
    uarm: usize,
    farm: usize,
    hand: usize,
    target: Vec3,
    pole_hint: Vec3,
) {
    if !target.is_finite() || !pole_hint.is_finite() {
        return;
    }
    let p_r = pose.pos[uarm];
    let p_m = pose.pos[farm];
    let p_e = pose.pos[hand];
    if !p_r.is_finite() || !p_m.is_finite() || !p_e.is_finite() {
        return;
    }
    let l1 = (p_m - p_r).length();
    let l2 = (p_e - p_m).length();
    if l1 < 1e-4 || l2 < 1e-4 {
        return;
    }
    let span = l1 + l2;
    let min_r = ((l1 - l2).abs() + 0.03).max(span * 0.36);
    let max_r = span * 0.975;
    let d_vec = target - p_r;
    let raw_d = d_vec.length();
    let clamped_target = if raw_d < 1e-5 {
        p_r + Vec3::new(0.0, -min_r, 0.05)
    } else if raw_d < min_r {
        p_r + (d_vec / raw_d) * min_r
    } else if raw_d > max_r {
        p_r + (d_vec / raw_d) * max_r
    } else {
        target
    };
    solve_two_bone_ik(pose, uarm, farm, hand, clamped_target, pole_hint);

    let u = (pose.pos[farm] - pose.pos[uarm]).normalize_or(Vec3::NEG_Y);
    let l = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
    let bend_normal = u.cross(l);
    if bend_normal.length_squared() > 1e-4 {
        let want_axis = bend_normal.normalize();
        let cur_axis = (pose.dq[uarm] * Vec3::NEG_X).normalize_or(Vec3::NEG_X);
        let c_perp = (cur_axis - u * cur_axis.dot(u)).normalize_or(want_axis);
        let w_perp = (want_axis - u * want_axis.dot(u)).normalize_or(want_axis);
        let sin_r = c_perp.cross(w_perp).dot(u);
        let cos_r = c_perp.dot(w_perp).clamp(-1.0, 1.0);
        let roll = finite_or(sin_r.atan2(cos_r), 0.0);
        if roll.abs() > 1e-4 {
            // Pure axial humeral rotation around `u`: leaves `farm` and `hand` world positions
            // and orientations invariant while aligning the elbow hinge axis with the bend plane.
            let q_roll = safe_quat(Quat::from_axis_angle(u, roll));
            pose.dq[uarm] = safe_quat(q_roll * pose.dq[uarm]);
        }
    }
}

/// Set open, naturally relaxed spread fingers for surrender / shove / bracing palms.
fn set_open_palm_fingers(pose: &mut BipPose, bind: &[[f32; 3]], right: bool) {
    reset_fingers_to_bind(pose, Some(bind), right);
    apply_grip_fingers(pose, Some(bind), right, 0.10, false);
}

/// Set curled closed fist for street-fight guard / windup / strike.
fn set_fist_fingers(pose: &mut BipPose, bind: &[[f32; 3]], right: bool) {
    apply_grip_fingers(pose, Some(bind), right, 1.0, true);
}

/// Per-citizen deterministic conversational hand-gesture amplitude & cadence multipliers,
/// each strictly in `[0.72, 1.25]`, derived from `citizen_key`, optional personality
/// `sociability` (`0..1`), and current emotional `arousal` (`0..1`).
pub fn conversational_gesture_profile(
    citizen_key: u64,
    sociability: Option<f32>,
    arousal: f32,
) -> (f32, f32) {
    let id_amp = hash01(citizen_key, 0x6E51);
    let id_cad = hash01(citizen_key, 0x6E52);
    let soc = sociability
        .map(|s| finite_or(s, 0.5).clamp(0.0, 1.0))
        .unwrap_or_else(|| hash01(citizen_key, 0x6E54));
    let ar = finite_or(arousal, 0.0).clamp(0.0, 1.0);
    let amp = (0.72 + 0.34 * id_amp + 0.13 * soc + 0.06 * ar).clamp(0.72, 1.25);
    let cad = (0.72 + 0.34 * id_cad + 0.11 * soc + 0.08 * ar).clamp(0.72, 1.25);
    (amp, cad)
}

/// Signed anatomical hinge flexion angle (radians, `> 0` normal flexion, `< 0` hyper-extension)
/// about `hinge_axis` for a 3-joint limb chain `(root, mid, end)`.
#[inline]
fn signed_hinge_flexion(p_root: Vec3, p_mid: Vec3, p_end: Vec3, hinge_axis: Vec3) -> f32 {
    let u = (p_mid - p_root).normalize_or(Vec3::NEG_Y);
    let l = (p_end - p_mid).normalize_or(Vec3::NEG_Y);
    let cos_a = u.dot(l).clamp(-1.0, 1.0);
    let sin_a = u.cross(l).dot(hinge_axis.normalize_or(Vec3::X));
    finite_or(sin_a.atan2(cos_a), 0.1)
}

/// Enforce hard anatomical knee and elbow flexion bounds (`>= 3 deg`, `<= 142 deg`) so
/// neither limb can ever hyper-extend backwards or snap past physiological limits.
fn enforce_anatomical_joint_limits(pose: &mut BipPose) {
    // Knees: normal flexion bends calf toward -Z (hinge_axis = dq[thigh] * +X).
    for &(thigh, calf, foot) in &[(J_L_THIGH, J_L_CALF, J_L_FOOT), (J_R_THIGH, J_R_CALF, J_R_FOOT)] {
        let axis = (pose.dq[thigh] * Vec3::X).normalize_or(Vec3::X);
        let flex = signed_hinge_flexion(pose.pos[thigh], pose.pos[calf], pose.pos[foot], axis);
        let min_flex = 0.055f32;
        let max_flex = 2.45f32;
        if flex < min_flex || flex > max_flex {
            let clamped = flex.clamp(min_flex, max_flex);
            pose.rotate_subtree(calf, Quat::from_axis_angle(axis, clamped - flex));
        }
    }

    // Elbows: normal flexion bends forearm forward/inward (hinge_axis = dq[uarm] * -X).
    for &(uarm, farm, hand) in &[(J_L_UARM, J_L_FARM, J_L_HAND), (J_R_UARM, J_R_FARM, J_R_HAND)] {
        let axis = (pose.dq[uarm] * Vec3::NEG_X).normalize_or(Vec3::NEG_X);
        let flex = signed_hinge_flexion(pose.pos[uarm], pose.pos[farm], pose.pos[hand], axis);
        let min_flex = 0.075f32;
        let max_flex = 2.48f32;
        if flex < min_flex || flex > max_flex {
            let clamped = flex.clamp(min_flex, max_flex);
            pose.rotate_subtree(farm, Quat::from_axis_angle(axis, clamped - flex));
        }
    }
}

/// Count knee or elbow hyper-extension violations (`flex < -1.1 deg`) on a pose.
pub fn count_hyper_extensions(pose: &BipPose) -> u32 {
    let mut count = 0u32;
    let thresh = -0.02f32;
    for &(thigh, calf, foot) in &[(J_L_THIGH, J_L_CALF, J_L_FOOT), (J_R_THIGH, J_R_CALF, J_R_FOOT)] {
        let axis = (pose.dq[thigh] * Vec3::X).normalize_or(Vec3::X);
        if signed_hinge_flexion(pose.pos[thigh], pose.pos[calf], pose.pos[foot], axis) < thresh {
            count += 1;
        }
    }
    for &(uarm, farm, hand) in &[(J_L_UARM, J_L_FARM, J_L_HAND), (J_R_UARM, J_R_FARM, J_R_HAND)] {
        let axis = (pose.dq[uarm] * Vec3::NEG_X).normalize_or(Vec3::NEG_X);
        if signed_hinge_flexion(pose.pos[uarm], pose.pos[farm], pose.pos[hand], axis) < thresh {
            count += 1;
        }
    }
    count
}

/// Maximum bone-length error (millimetres) across all 54 child bones relative to `bind`.
pub fn max_bone_length_drift_mm(pose: &BipPose, bind: &[[f32; 3]]) -> f32 {
    let n = LIVE_POSE_JOINTS.min(bind.len());
    let mut max_m = 0.0f32;
    for k in 1..n {
        if let Some(par) = JOINT_PARENT[k] {
            let l0 = (Vec3::from(bind[k]) - Vec3::from(bind[par])).length();
            let l1 = (pose.pos[k] - pose.pos[par]).length();
            max_m = max_m.max((l1 - l0).abs());
        }
    }
    max_m * 1000.0
}

// ------------------------------------------------------------------ Synthesized Locomotion Base Pose

/// Synthesize an anatomically grounded 55-joint `BipPose` for standing, walking,
/// jogging, or sprinting on the given `bind` skeleton (with accurate heel-strike,
/// flat mid-stance, toe-off push, pelvis bob/sway/counter-twist, slope adaptation,
/// and contralateral arm swing).
///
/// `gait_phase` is in `0..1` (`0.0` = left heel strike, `0.5` = right heel strike).
pub fn synthesize_locomotion_base_pose(
    bind: &[[f32; 3]],
    speed: f32,
    gait_phase: f32,
    slope_pitch: f32,
    reaction: NpcReactionKind,
    rich: &NpcRichState,
    time: f32,
) -> BipPose {
    let mut pose = BipPose::bind(bind);
    let spd = finite_or(speed, 0.0).max(0.0);
    let phase = finite_or(gait_phase, 0.0).rem_euclid(1.0);
    let slope_pitch = finite_or(slope_pitch, 0.0);
    let time = finite_or(time, 0.0);
    let walk_w = smoothstep(0.06, 0.42, spd);
    let run_w = smoothstep(2.10, 3.80, spd);

    let body_h = (bind[J_HEAD][1] + 0.16).clamp(1.30, 2.10) as f64;
    let cycle_stride = gait::stride(spd.max(0.35) as f64, body_h) as f32;
    let stance_frac = 0.60 - 0.16 * run_w;
    let max_stance_span = 0.56 + 0.08 * run_w;
    let stance_span = (cycle_stride * stance_frac).min(max_stance_span) * walk_w;
    let front_reach = stance_span * 0.52;
    let back_reach = stance_span * 0.48;

    // 1. Pelvis vertical bob, subtle standing knee-softness drop, lateral stance shift, and counter-twist.
    let double_freq = (phase * 2.0 * std::f32::consts::TAU).cos();
    let base_knee_soft_drop = 0.012 + 0.020 * walk_w + 0.026 * run_w;
    let bob_amp = (0.016 + 0.020 * run_w) * walk_w;
    let pelvis_dy = -base_knee_soft_drop - bob_amp * double_freq;

    let idle_sway = (1.0 - walk_w) * (time * 0.16 * std::f32::consts::TAU).sin() * 0.007;
    let walk_sway = walk_w * (phase * std::f32::consts::TAU).sin() * (0.018 - 0.005 * run_w);
    let pelvis_dx = idle_sway + walk_sway;

    pose.pos[J_PELVIS] += Vec3::new(pelvis_dx, pelvis_dy, 0.0);
    pose.solve_fk(bind);

    let pelvis_yaw = -(0.075 + 0.055 * run_w) * walk_w * (phase * std::f32::consts::TAU).cos();
    let pelvis_roll = (0.028 * walk_w) * (phase * std::f32::consts::TAU).sin();
    pose.rotate_subtree(
        J_PELVIS,
        safe_quat(Quat::from_rotation_y(pelvis_yaw) * Quat::from_rotation_z(pelvis_roll)),
    );

    let counter_yaw = -pelvis_yaw * 1.15;
    let is_fleeing = rich.social_state == SocialState::PanicFlee
        || (reaction == NpcReactionKind::ConfrontOrFlee && spd > 1.8);
    let urgency_lean = if is_fleeing {
        0.10
    } else if reaction == NpcReactionKind::RainShelter && spd > 0.6 {
        0.04
    } else {
        0.0
    };
    let forward_lean = (0.035 * walk_w
        + 0.115 * run_w
        + slope_pitch.clamp(-0.35, 0.35) * 0.36 * walk_w
        + urgency_lean)
        .clamp(-0.14, 0.30);

    for &(joint, w) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.35), (J_SPINE2, 0.35)] {
        let q = safe_quat(
            Quat::from_rotation_y(counter_yaw * w)
                * Quat::from_rotation_x(forward_lean * w)
                * Quat::from_rotation_z(-pelvis_roll * 0.65 * w),
        );
        pose.rotate_subtree(joint, q);
    }
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-forward_lean * 0.72));

    // 2. Foot trajectories & soft-knee 2-bone leg IK with C0/C1 heel-strike & toe-off articulation.
    let legs = [
        (J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE, 0.0f32, 1.0f32),
        (J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE, 0.5f32, -1.0f32),
    ];
    for &(thigh, calf, foot, _toe, ph_off, side_sign) in &legs {
        let lp = (phase + ph_off).rem_euclid(1.0);
        let bind_foot = Vec3::from(bind[foot]);
        let stand_x = bind_foot.x * 1.04;
        let stand_z = side_sign * 0.012;

        let (foot_z, foot_lift, ankle_pitch) = if lp < stance_frac {
            let u = (lp / stance_frac).clamp(0.0, 1.0);
            let z = front_reach + (-back_reach - front_reach) * u;
            let toe_lift = (0.036 + 0.028 * run_w) * walk_w;
            let lift = smoothstep(0.60, 1.0, u) * toe_lift;
            let toe_pitch = (0.24 + 0.12 * run_w) * walk_w;
            let pitch = (-0.16 * walk_w) * (1.0 - smoothstep(0.0, 0.18, u))
                + toe_pitch * smoothstep(0.60, 1.0, u);
            (z, lift, pitch)
        } else {
            let v = ((lp - stance_frac) / (1.0 - stance_frac)).clamp(0.0, 1.0);
            let v_ease = v * v * (3.0 - 2.0 * v);
            let z = -back_reach + (front_reach + back_reach) * v_ease;
            let toe_lift = (0.036 + 0.028 * run_w) * walk_w;
            let arc = (v * std::f32::consts::PI).sin().powf(1.15);
            let lift_peak = (0.072 + 0.068 * run_w) * walk_w;
            let lift = toe_lift * (1.0 - smoothstep(0.0, 0.28, v)) + arc * lift_peak;
            let toe_pitch = (0.24 + 0.12 * run_w) * walk_w;
            let pitch = toe_pitch * (1.0 - smoothstep(0.0, 0.35, v))
                - (0.16 * walk_w) * smoothstep(0.65, 1.0, v);
            (z, lift, pitch)
        };

        let target_x = stand_x + (bind_foot.x - stand_x) * walk_w;
        let target_z = stand_z + (foot_z - stand_z) * walk_w;
        let target_y = bind_foot.y + foot_lift;
        let target = Vec3::new(target_x, target_y, target_z);

        solve_soft_leg_ik(&mut pose, thigh, calf, foot, target, side_sign);

        let cur_fwd = (pose.dq[foot] * Vec3::Z).normalize_or(Vec3::Z);
        let cur_pitch = (-cur_fwd.y).atan2(cur_fwd.x.hypot(cur_fwd.z).max(0.05));
        let delta_pitch = (ankle_pitch - cur_pitch).clamp(-0.65, 0.65);
        pose.rotate_subtree(foot, Quat::from_rotation_x(delta_pitch));
    }

    // 3. Contralateral arm swing & natural elbow flexion (elevated pump when fleeing).
    let swing_cos = (phase * std::f32::consts::TAU).cos();
    let flee_boost = if is_fleeing { 0.22 } else { 0.0 };
    let arm_amp = (0.24 + 0.34 * run_w + flee_boost) * walk_w;
    let l_sh_pitch = arm_amp * swing_cos;
    let r_sh_pitch = -arm_amp * swing_cos;
    let l_fwd01 = ((-swing_cos) * 0.5 + 0.5) * walk_w;
    let r_fwd01 = (swing_cos * 0.5 + 0.5) * walk_w;
    let flee_elbow = if is_fleeing { 0.38 } else { 0.0 };
    let l_elbow = -(0.22 + (0.14 + 0.20 * l_fwd01) * walk_w + (0.68 + 0.34 * l_fwd01) * run_w + flee_elbow);
    let r_elbow = -(0.22 + (0.14 + 0.20 * r_fwd01) * walk_w + (0.68 + 0.34 * r_fwd01) * run_w + flee_elbow);

    pose.rotate_subtree(
        J_L_UARM,
        safe_quat(Quat::from_rotation_x(l_sh_pitch) * Quat::from_rotation_z(-0.07)),
    );
    pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(l_elbow));

    pose.rotate_subtree(
        J_R_UARM,
        safe_quat(Quat::from_rotation_x(r_sh_pitch) * Quat::from_rotation_z(0.07)),
    );
    pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(r_elbow));

    if rich.held_prop == HeldPropKind::None {
        normalize_relaxed_hand(&mut pose, bind, false);
        normalize_relaxed_hand(&mut pose, bind, true);
    }

    enforce_anatomical_joint_limits(&mut pose);
    sanitize_pose_finite(&mut pose, bind);
    pose
}

// ------------------------------------------------------------------ Persistent State & I/O Types

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum NpcFootPhase {
    #[default]
    Swing,
    Stance,
}

#[derive(Clone, Copy, Debug, Default)]
struct NpcFootLock {
    phase: NpcFootPhase,
    // IK targets the ankle. A planted shoe rolls about its first support point.
    anchor_xz: [f32; 2],
    touchdown_xz: [f32; 2],
    toe_anchor: bool,
    lock_weight: f32,
    slope_weight: f32,
    swing_floor_y: f32,
    stance_time: f32,
    // A planted tread has a world heading independent of the body turn.
    tread_yaw: Option<f32>,
    last_ankle: Option<Vec3>,
    last_tread: Option<[Vec3; 2]>,
    // A clip can request stance before the final skinned foot reaches the floor.
    awaiting_floor: bool,
    /// Latched when stance releases early (reach/drift/pivot guard) so the foot
    /// must lift cleanly into swing before it can re-anchor on the next touchdown.
    released_until_swing: bool,
}

/// Parent-relative 55-joint critically-damped spring-damper inertializer.
#[derive(Clone, Debug)]
struct FullPoseInertializer {
    pos_off: Vec3,
    pos_vel: Vec3,
    rot_off: [Vec3; LIVE_POSE_JOINTS],
    rot_vel: [Vec3; LIVE_POSE_JOINTS],
    halflife: f32,
}

impl Default for FullPoseInertializer {
    fn default() -> Self {
        Self {
            pos_off: Vec3::ZERO,
            pos_vel: Vec3::ZERO,
            rot_off: [Vec3::ZERO; LIVE_POSE_JOINTS],
            rot_vel: [Vec3::ZERO; LIVE_POSE_JOINTS],
            halflife: 0.145,
        }
    }
}

impl FullPoseInertializer {
    fn transition(
        &mut self,
        cur_pelvis: Vec3,
        prev_pelvis: Vec3,
        cur_loc: &[Quat; LIVE_POSE_JOINTS],
        prev_loc: &[Quat; LIVE_POSE_JOINTS],
        new_pelvis: Vec3,
        new_loc: &[Quat; LIVE_POSE_JOINTS],
        prev_dt: f32,
        base_halflife: f32,
    ) {
        let pdt = prev_dt.max(1e-3);
        let cur_v = ((cur_pelvis - prev_pelvis) / pdt).clamp(Vec3::splat(-3.0), Vec3::splat(3.0));
        self.pos_off = (cur_pelvis - new_pelvis).clamp(Vec3::splat(-0.35), Vec3::splat(0.35));
        self.pos_vel = if cur_v.is_finite() { cur_v } else { Vec3::ZERO };

        let mut max_off_rad = 0.0f32;
        for k in 0..LIVE_POSE_JOINTS {
            let dq_off = safe_quat(cur_loc[k] * new_loc[k].inverse());
            let off_v = quat_to_scaled_axis_short(dq_off);
            let cur_w = (quat_to_scaled_axis_short(safe_quat(cur_loc[k] * prev_loc[k].inverse())) / pdt)
                .clamp(Vec3::splat(-5.5), Vec3::splat(5.5));
            max_off_rad = max_off_rad.max(off_v.length());
            self.rot_off[k] = off_v;
            self.rot_vel[k] = cur_w;
        }
        // Adapt spring halflife to discontinuity magnitude so peak return angular velocity
        // stays smoothly inside the ~380-580 deg/s band even on sudden 180-deg or prop switches.
        self.halflife = base_halflife.max(max_off_rad / 4.8).clamp(0.14, 0.30);
    }

    fn apply(
        &mut self,
        target_pelvis: Vec3,
        target_loc: &[Quat; LIVE_POSE_JOINTS],
        dt: f32,
        bind: &[[f32; 3]],
    ) -> BipPose {
        if dt > 0.0 {
            decay_spring_damper_vec3(&mut self.pos_off, &mut self.pos_vel, self.halflife, dt);
            for k in 0..LIVE_POSE_JOINTS {
                if self.rot_off[k].length_squared() > 1e-10 || self.rot_vel[k].length_squared() > 1e-10 {
                    decay_spring_damper_vec3(&mut self.rot_off[k], &mut self.rot_vel[k], self.halflife, dt);
                }
            }
        }
        let mut out_loc = *target_loc;
        for k in 0..LIVE_POSE_JOINTS {
            if self.rot_off[k].length_squared() > 1e-8 {
                out_loc[k] = safe_quat(quat_from_scaled_axis(self.rot_off[k]) * out_loc[k]);
            }
        }
        pose_from_local_quats(target_pelvis + self.pos_off, &out_loc, bind)
    }
}

/// Facial micro-expression drives implied by an active [`ActionChoreography`].
/// Consumed by `LivePosePool` (and CPU sandboxes) when `npc_live_motion::enabled()` is true.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionFacialDrives {
    pub fear_terror: f32,
    pub shove_pain: f32,
    pub anger: f32,
    pub surprise: f32,
}

impl ActionFacialDrives {
    #[inline]
    pub fn any_active(&self) -> bool {
        self.fear_terror > 0.01 || self.shove_pain > 0.01 || self.anger > 0.01 || self.surprise > 0.01
    }
}

/// Opt-in living-city physical action choreography layer on [`LiveMotionInput`].
/// Defaults to [`ActionChoreography::None`] (exact baseline behavior when `None` or
/// when `npc_live_motion::enabled()` is `false`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum ActionChoreography {
    #[default]
    None,
    /// Physically weighted upper-torso knockback + staggered recovery catch-step + arms
    /// whipping out for balance (`intensity` in `0..=1`, `dir_local_xz` impact push direction
    /// in body-local XZ where `-Z` is pushed backward, `phase` in `0..=1`).
    ShoveRecoil {
        intensity: f32,
        dir_local_xz: [f32; 2],
        phase: f32,
    },
    /// Forward lean + dual-palm chest shove thrust (`phase` in `0..=1`).
    PushBack { phase: f32 },
    /// Street-fight boxing guard: elbows tucked, fists near chin/cheek, subtle weight bob.
    BrawlGuard { phase: f32 },
    /// Telegraphed shoulder-twist rear-hand windup (`phase` in `0..=1`).
    BrawlWindup { phase: f32 },
    /// Crisp punch extension -> smooth spring recovery (`phase` in `0..=1`).
    BrawlStrike { phase: f32 },
    /// Both arms raised shoulder-to-head height, open palms facing threat, subtle 10–14 Hz
    /// adrenaline hand/elbow tremor, hunched fearful shoulders (`tremble` in `0..=1`).
    HandsUpSurrender { tremble: f32 },
    /// Deep defensive knee bend, torso tucked low, forearms shielding head/face, rapid fearful
    /// darting eye glances.
    CrouchTakeCover { phase: f32 },
    /// Two-handed grip/pull wrenching torso torque during an occupied carjacking door struggle.
    CarDoorStruggle { phase: f32 },
    /// Stumble-out curb tumble recovery after being pulled out of a vehicle (`phase` in `0..=1`).
    CurbTumble { phase: f32 },
    /// Right hand holding phone cleanly to right ear (zero head/ear clipping), left shoulder
    /// angled protectively, watchful covert eye glances toward incident.
    Dial911Covert { phase: f32 },
    /// Natural back/shoulder wall-lean with relaxed ankle/weight shift and casual arms.
    WallLeanRelaxed { phase: f32 },
    /// Smooth multi-phase smoking cycle (`phase` wraps `0..1`):
    /// relaxed hold (`0..0.2`) -> hand to mouth (`0.2..0.4`) -> chest-lift inhale (`0.4..0.55`) ->
    /// lower arm & slight upward head tilt exhale (`0.55..0.85`) -> relaxed rest (`0.85..1.0`).
    SmokePuffIdle { phase: f32 },
    /// Rhythmic torso sway + strumming/playing hands for a street busker.
    BuskerPlay { phase: f32 },
    /// Rhythmic appreciative clapping hands + engaged torso bounce for street audience.
    AudienceClap { phase: f32 },
    /// Grounded seated rest with calm breathing for unhoused / plaza resting citizens.
    UnhousedSitRest { phase: f32 },
}

impl ActionChoreography {
    #[inline]
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub fn variant_tag(&self) -> u8 {
        match self {
            Self::None => 0,
            Self::ShoveRecoil { .. } => 1,
            Self::PushBack { .. } => 2,
            Self::BrawlGuard { .. } => 3,
            Self::BrawlWindup { .. } => 4,
            Self::BrawlStrike { .. } => 5,
            Self::HandsUpSurrender { .. } => 6,
            Self::CrouchTakeCover { .. } => 7,
            Self::CarDoorStruggle { .. } => 8,
            Self::CurbTumble { .. } => 9,
            Self::Dial911Covert { .. } => 10,
            Self::WallLeanRelaxed { .. } => 11,
            Self::SmokePuffIdle { .. } => 12,
            Self::BuskerPlay { .. } => 13,
            Self::AudienceClap { .. } => 14,
            Self::UnhousedSitRest { .. } => 15,
        }
    }

    /// Derive synchronized facial expression drives (`fear_terror`, `shove_pain`, `anger`, `surprise`)
    /// corresponding to this choreography variant and phase.
    pub fn facial_drives(&self) -> ActionFacialDrives {
        match *self {
            Self::None
            | Self::WallLeanRelaxed { .. }
            | Self::SmokePuffIdle { .. }
            | Self::BuskerPlay { .. }
            | Self::AudienceClap { .. }
            | Self::UnhousedSitRest { .. } => ActionFacialDrives::default(),
            Self::ShoveRecoil { intensity, phase, .. } => {
                let inten = finite_or(intensity, 0.85).clamp(0.0, 1.0);
                let ph = finite_or(phase, 0.25).clamp(0.0, 1.0);
                let impact = smoothstep(0.0, 0.12, ph) * (1.0 - smoothstep(0.32, 0.88, ph));
                let shock = (1.0 - smoothstep(0.25, 0.90, ph)).max(impact * 0.85);
                ActionFacialDrives {
                    fear_terror: 0.0,
                    shove_pain: (inten * 0.90 * impact).clamp(0.0, 1.0),
                    anger: (inten * 0.35 * smoothstep(0.35, 0.80, ph)).clamp(0.0, 1.0),
                    surprise: (inten * 0.92 * shock).clamp(0.0, 1.0),
                }
            }
            Self::PushBack { phase } => {
                let ph = finite_or(phase, 0.4).clamp(0.0, 1.0);
                let env = smoothstep(0.0, 0.20, ph) * (1.0 - smoothstep(0.70, 1.0, ph));
                ActionFacialDrives {
                    fear_terror: 0.0,
                    shove_pain: 0.0,
                    anger: (0.88 * env.max(0.45)).clamp(0.0, 1.0),
                    surprise: 0.0,
                }
            }
            Self::BrawlGuard { .. } => ActionFacialDrives {
                fear_terror: 0.0,
                shove_pain: 0.0,
                anger: 0.62,
                surprise: 0.0,
            },
            Self::BrawlWindup { phase } => {
                let ph = finite_or(phase, 0.5).clamp(0.0, 1.0);
                ActionFacialDrives {
                    fear_terror: 0.0,
                    shove_pain: 0.0,
                    anger: (0.74 + 0.18 * ph).clamp(0.0, 1.0),
                    surprise: 0.0,
                }
            }
            Self::BrawlStrike { phase } => {
                let ph = finite_or(phase, 0.35).clamp(0.0, 1.0);
                let peak = smoothstep(0.08, 0.35, ph) * (1.0 - smoothstep(0.48, 0.90, ph));
                ActionFacialDrives {
                    fear_terror: 0.0,
                    shove_pain: (0.20 * peak).clamp(0.0, 1.0),
                    anger: (0.92 * peak.max(0.65)).clamp(0.0, 1.0),
                    surprise: 0.0,
                }
            }
            Self::HandsUpSurrender { tremble } => {
                let tr = finite_or(tremble, 0.6).clamp(0.0, 1.0);
                ActionFacialDrives {
                    fear_terror: (0.74 + 0.26 * tr).clamp(0.0, 1.0),
                    shove_pain: 0.0,
                    anger: 0.0,
                    surprise: 0.48,
                }
            }
            Self::CrouchTakeCover { .. } => ActionFacialDrives {
                fear_terror: 0.88,
                shove_pain: 0.0,
                anger: 0.0,
                surprise: 0.38,
            },
            Self::CarDoorStruggle { .. } => ActionFacialDrives {
                fear_terror: 0.48,
                shove_pain: 0.28,
                anger: 0.65,
                surprise: 0.35,
            },
            Self::CurbTumble { phase } => {
                let ph = finite_or(phase, 0.3).clamp(0.0, 1.0);
                let impact = smoothstep(0.0, 0.15, ph) * (1.0 - smoothstep(0.40, 0.92, ph));
                ActionFacialDrives {
                    fear_terror: 0.58,
                    shove_pain: (0.84 * impact).clamp(0.0, 1.0),
                    anger: 0.25,
                    surprise: (0.72 * (1.0 - smoothstep(0.30, 0.85, ph))).clamp(0.0, 1.0),
                }
            }
            Self::Dial911Covert { .. } => ActionFacialDrives {
                fear_terror: 0.38,
                shove_pain: 0.0,
                anger: 0.0,
                surprise: 0.15,
            },
        }
    }
}

/// Per-frame inputs to [`step_npc_pose`].
#[derive(Clone, Copy, Debug)]
pub struct LiveMotionInput<'a> {
    pub citizen_key: u64,
    /// Feet world position (metres).
    pub world_pos: Vec3,
    /// World orientation quaternion (forward = `world_rot * Vec3::Z`).
    pub world_rot: Quat,
    /// Uniform character scale (default `1.0`).
    pub scale: f32,
    /// Horizontal ground speed (m/s).
    pub speed: f32,
    /// Walk cycle phase `0..1` (`0.0` = left heel strike, `0.5` = right heel strike).
    pub gait_phase: f32,
    /// Elapsed world/simulation time (seconds).
    pub time: f64,
    /// Frame delta time (seconds).
    pub dt: f32,
    /// Region origin added to `rich.look_at` and `rich.behavior.alert_target`.
    pub region_origin: [f64; 2],
    /// Discrete clip/activity/reaction key; changing it triggers inertialization.
    pub state_key: u64,
    /// Optional rich per-NPC simulation state (including `behavior: NpcBehaviorCue`).
    pub rich: Option<&'a NpcRichState>,
    /// True when seated inside a vehicle (disables locomotion warping & foot-locking).
    pub is_seated: bool,
    /// True during car enter/exit transfer (disables locomotion warping & foot-locking).
    pub in_car_transfer: bool,
    /// True inside a flat walkable interior (grounds at `world_pos.y`).
    pub flat_interior: bool,
    /// (`--npc-live-motion`) Active conversational vocal stress beat `[0, 1]` (from audio viseme
    /// or dialogue emphasis), synchronizing additive upper-body conversational hand gestures.
    pub speaking_emphasis: f32,
    /// (`--npc-live-motion`) Active conversational speech vocal energy `[0, 1]`.
    pub speaking_energy: f32,
    /// (`--npc-live-motion`) Active listener engagement `[0, 1]` driving rhythmic nods,
    /// micro-torso lean, and relaxed weight-shift sway.
    pub listening_engagement: f32,
    /// (`--npc-live-motion`) Explicit active-listener nod pulse `[0, 1]`.
    pub listening_nod: f32,
    /// (`--npc-live-motion`) Optional world-space conversation partner eye/chest position.
    pub conversation_partner_world: Option<Vec3>,
    /// (`--npc-live-motion`) Optional personality sociability trait `[0, 1]` modulating
    /// conversational gesture amplitude & cadence (`0.72x..1.25x`). `None` derives
    /// deterministically from `citizen_key`.
    pub personality_sociability: Option<f32>,
    /// (`--npc-live-motion`) Opt-in living-city physical action choreography layer
    /// (`Default = ActionChoreography::None`, zero effect when `None`).
    pub action: ActionChoreography,
}

impl Default for LiveMotionInput<'_> {
    fn default() -> Self {
        Self {
            citizen_key: 0,
            world_pos: Vec3::ZERO,
            world_rot: Quat::IDENTITY,
            scale: 1.0,
            speed: 0.0,
            gait_phase: 0.0,
            time: 0.0,
            dt: 1.0 / 60.0,
            region_origin: [0.0, 0.0],
            state_key: 0,
            rich: None,
            is_seated: false,
            in_car_transfer: false,
            flat_interior: false,
            speaking_emphasis: 0.0,
            speaking_energy: 0.0,
            listening_engagement: 0.0,
            listening_nod: 0.0,
            conversation_partner_world: None,
            personality_sociability: None,
            action: ActionChoreography::None,
        }
    }
}

/// Per-frame biomechanical and physiological telemetry returned by [`step_npc_pose`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NpcPoseTelemetry {
    pub time_s: f64,
    pub dt_s: f32,
    /// World-space left foot sole contact position `[x, y, z]` (m).
    pub l_foot_world: [f32; 3],
    /// World-space right foot sole contact position `[x, y, z]` (m).
    pub r_foot_world: [f32; 3],
    /// True while left foot is planted in stance contact.
    pub l_contact: bool,
    /// True while right foot is planted in stance contact.
    pub r_contact: bool,
    /// Cumulative planted-foot slide since stance touchdown (max of L/R, cm).
    pub planted_foot_slide_cm: f32,
    /// Vertical sole-to-ground/slope/curb lock error on planted feet (max of L/R, cm).
    pub ground_err_cm: f32,
    /// Maximum bone-length drift across all 54 child bones relative to bind (mm).
    pub max_bone_drift_mm: f32,
    /// Maximum per-frame parent-relative joint angular velocity across all 55 joints (deg/s).
    pub max_joint_vel_deg_s: f32,
    /// Number of knee/elbow hyper-extension violations on this frame (0..=4).
    pub hyper_ext_count: u32,
    /// Body-relative eye gaze yaw (deg, +left / -right; strictly within `±34°` of `head_yaw_deg`).
    pub eye_yaw_deg: f32,
    /// Body-relative head yaw (deg, +left / -right; strictly within `±68°` of `shoulder_yaw_deg`).
    pub head_yaw_deg: f32,
    /// Body-relative upper-spine / shoulder yaw (deg, +left / -right; strictly within `±28°`).
    pub shoulder_yaw_deg: f32,
    /// Breathing anterior ribcage / chest lift on this frame (mm).
    pub breath_chest_lift_mm: f32,
    /// Current continuous respiration frequency (Hz, `0.25..0.68`).
    pub breath_hz: f32,
    /// Respiration inhale envelope `[0, 1]` for facial nostril/jaw coupling.
    pub breath_inhale: f32,
    /// Smoothed physical exertion `[0, 1]`.
    pub exertion: f32,
    /// Smoothed guarded muscle tension `[0, 1]`.
    pub tension: f32,
    /// Active spring-damped startle recoil `[0, 1]`.
    pub startle_recoil: f32,
    /// True when the inertializer initiated a transition on this frame.
    pub inertialized: bool,
}

/// Summary of hard biomechanical audit checks over a rollout of [`NpcPoseTelemetry`] frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BiomechAudit {
    pub frame_count: usize,
    pub max_foot_slide_cm: f32,
    pub p95_foot_slide_cm: f32,
    pub max_ground_err_cm: f32,
    pub max_bone_drift_mm: f32,
    pub max_joint_vel_deg_s: f32,
    pub hyper_ext_count: u32,
    pub breath_lift_min_mm: f32,
    pub breath_lift_max_mm: f32,
    pub breath_lift_span_mm: f32,
    pub inertialization_count: u32,
    pub passed: bool,
}

impl BiomechAudit {
    /// Human-readable failure reason if any hard biomechanical gate failed.
    pub fn failure_summary(&self) -> Option<String> {
        if self.passed {
            return None;
        }
        let mut issues = Vec::new();
        if self.frame_count == 0 {
            issues.push("no frames audited".to_string());
        }
        if !(self.max_foot_slide_cm <= MAX_FOOT_SLIDE_CM_GATE) {
            issues.push(format!(
                "max_foot_slide_cm={:.3} > {:.1}",
                self.max_foot_slide_cm, MAX_FOOT_SLIDE_CM_GATE
            ));
        }
        if !(self.max_ground_err_cm <= MAX_GROUND_ERR_CM_GATE) {
            issues.push(format!(
                "max_ground_err_cm={:.3} > {:.1}",
                self.max_ground_err_cm, MAX_GROUND_ERR_CM_GATE
            ));
        }
        if !(self.max_bone_drift_mm <= MAX_BONE_DRIFT_MM_GATE) {
            issues.push(format!(
                "max_bone_drift_mm={:.4} > {:.1}",
                self.max_bone_drift_mm, MAX_BONE_DRIFT_MM_GATE
            ));
        }
        if self.hyper_ext_count != 0 {
            issues.push(format!("hyper_ext_count={} != 0", self.hyper_ext_count));
        }
        if !(self.max_joint_vel_deg_s <= MAX_JOINT_VEL_DEG_S_GATE) {
            issues.push(format!(
                "max_joint_vel_deg_s={:.1} > {:.1}",
                self.max_joint_vel_deg_s, MAX_JOINT_VEL_DEG_S_GATE
            ));
        }
        Some(issues.join("; "))
    }
}

/// Audit a rollout of per-frame [`NpcPoseTelemetry`] samples against all hard biomechanical gates:
/// - `max_foot_slide_cm <= 1.5`
/// - `max_ground_err_cm <= 1.5`
/// - `max_bone_drift_mm <= 1.0`
/// - `hyper_ext_count == 0`
/// - `max_joint_vel_deg_s <= 900.0`
pub fn audit_pose_frames(frames: &[NpcPoseTelemetry]) -> BiomechAudit {
    if frames.is_empty() {
        return BiomechAudit::default();
    }
    let mut max_slide = 0.0f32;
    let mut max_ground = 0.0f32;
    let mut max_bone = 0.0f32;
    let mut max_vel = 0.0f32;
    let mut hyper_ext = 0u32;
    let mut breath_min = f32::MAX;
    let mut breath_max = f32::MIN;
    let mut inert_count = 0u32;
    let mut slide_samples = Vec::with_capacity(frames.len());

    let mut l_start: Option<[f32; 2]> = None;
    let mut r_start: Option<[f32; 2]> = None;

    for f in frames {
        let mut frame_slide = f.planted_foot_slide_cm;
        if f.l_contact {
            let cur = [f.l_foot_world[0], f.l_foot_world[2]];
            let s0 = *l_start.get_or_insert(cur);
            let d_cm = (cur[0] - s0[0]).hypot(cur[1] - s0[1]) * 100.0;
            frame_slide = frame_slide.max(d_cm);
        } else {
            l_start = None;
        }
        if f.r_contact {
            let cur = [f.r_foot_world[0], f.r_foot_world[2]];
            let s0 = *r_start.get_or_insert(cur);
            let d_cm = (cur[0] - s0[0]).hypot(cur[1] - s0[1]) * 100.0;
            frame_slide = frame_slide.max(d_cm);
        } else {
            r_start = None;
        }

        if f.l_contact || f.r_contact {
            slide_samples.push(frame_slide);
        }
        max_slide = max_slide.max(frame_slide);
        max_ground = max_ground.max(f.ground_err_cm);
        max_bone = max_bone.max(f.max_bone_drift_mm);
        max_vel = max_vel.max(f.max_joint_vel_deg_s);
        hyper_ext = hyper_ext.saturating_add(f.hyper_ext_count);
        breath_min = breath_min.min(f.breath_chest_lift_mm);
        breath_max = breath_max.max(f.breath_chest_lift_mm);
        if f.inertialized {
            inert_count += 1;
        }
    }

    let p95_slide = if slide_samples.is_empty() {
        0.0
    } else {
        slide_samples.sort_by(f32::total_cmp);
        let idx = ((slide_samples.len() as f32 * 0.95).floor() as usize).min(slide_samples.len() - 1);
        slide_samples[idx]
    };

    let passed = max_slide.is_finite()
        && max_ground.is_finite()
        && max_bone.is_finite()
        && max_vel.is_finite()
        && max_slide <= MAX_FOOT_SLIDE_CM_GATE
        && max_ground <= MAX_GROUND_ERR_CM_GATE
        && max_bone <= MAX_BONE_DRIFT_MM_GATE
        && hyper_ext == 0
        && max_vel <= MAX_JOINT_VEL_DEG_S_GATE;

    BiomechAudit {
        frame_count: frames.len(),
        max_foot_slide_cm: max_slide,
        p95_foot_slide_cm: p95_slide,
        max_ground_err_cm: max_ground,
        max_bone_drift_mm: max_bone,
        max_joint_vel_deg_s: max_vel,
        hyper_ext_count: hyper_ext,
        breath_lift_min_mm: breath_min,
        breath_lift_max_mm: breath_max,
        breath_lift_span_mm: (breath_max - breath_min).max(0.0),
        inertialization_count: inert_count,
        passed,
    }
}

/// Persistent per-NPC CPU live-motion state (used by `LivePosePool` and CPU sandboxes).
#[derive(Clone, Debug)]
pub struct LiveMotionState {
    initialized: bool,
    citizen_key: u64,
    last_state_key: u64,
    last_reaction: NpcReactionKind,
    last_held_prop: HeldPropKind,
    last_dt: f32,
    last_world_pos: Vec3,
    last_yaw: f32,
    smooth_ground_y: f32,
    vel_xz: [f32; 2],
    prev_vel_xz: [f32; 2],
    yaw_rate: f32,

    // Layer 1: Inertializer
    inertializer: FullPoseInertializer,
    prev_inert_pelvis: Vec3,
    last_inert_pelvis: Vec3,
    prev_inert_loc: [Quat; LIVE_POSE_JOINTS],
    last_inert_loc: [Quat; LIVE_POSE_JOINTS],
    prev_base_loc: [Quat; LIVE_POSE_JOINTS],

    // Layer 2: Eyes -> Head -> Shoulders anticipation chain
    eye_body_yaw: f32,
    eye_body_pitch: f32,
    head_body_yaw: f32,
    head_body_pitch: f32,
    shoulder_yaw: f32,
    glance_timer: f32,
    glance_active: bool,
    sky_glance_timer: f32,

    // Layer 3: Unified respiration & exertion
    breath_phase: f32,
    exertion: f32,

    // Layer 4: Composable posture, reaction & prop-deploy springs/blends
    hunch: f32,
    tension: f32,
    sidestep: f32,
    recoil: f32,
    recoil_vel: f32,
    prev_startle: f32,
    rain_shield_w: f32,
    film_w: f32,
    greet_w: f32,
    snap_w: f32,
    confront_w: f32,
    flee_w: f32,
    umbrella_progress: f32,
    bag_carry_w: f32,
    prop_swing: Vec3,
    prop_swing_vel: Vec3,
    nod_timer: f32,

    // Layer 4b: Conversational speech gestures, active listening & standing hold weight-shift
    conv_speak_w: f32,
    conv_stress: f32,
    conv_stress_vel: f32,
    conv_listen_w: f32,
    stand_hold_w: f32,
    weight_shift_x: f32,

    // Layer 4c: Opt-in living-city ActionChoreography smoothing state
    last_action_tag: u8,
    action_blend: f32,
    active_action: ActionChoreography,
    action_pelvis_off: Vec3,
    last_action_facial: ActionFacialDrives,

    // Layer 5: Trajectory banking, orientation warp, stop-matching & foot-locking
    move_angle: f32,
    bank_rad: f32,
    bank_vel: f32,
    brake_pitch: f32,
    brake_vel: f32,
    feet: [NpcFootLock; 2],
    /// Recorded heel contact for this sample, left then right. A missing
    /// sample uses the existing height-based detector for baked clips.
    pub(crate) matched_stance: Option<[bool; 2]>,
    /// Heel and forefoot material points, supplied for ordinary resident walkers.
    pub(crate) resident_soles: Option<[[(Vec3, f32); 2]; 2]>,
    pelvis_drop: f32,
    pivot_step_toggle: usize,

    // Layer 6: Previous final output for exact joint-velocity telemetry & slew capping
    prev_final_loc: [Quat; LIVE_POSE_JOINTS],
    last_telemetry: NpcPoseTelemetry,
    /// Same world-space fixation used by the head and the final eyes.
    pub(crate) gaze_world: Option<Vec3>,
}

impl Default for LiveMotionState {
    fn default() -> Self {
        Self::new(0)
    }
}

impl LiveMotionState {
    pub fn new(citizen_key: u64) -> Self {
        Self {
            initialized: false,
            citizen_key,
            last_state_key: 0,
            last_reaction: NpcReactionKind::None,
            last_held_prop: HeldPropKind::None,
            last_dt: 1.0 / 60.0,
            last_world_pos: Vec3::ZERO,
            last_yaw: 0.0,
            smooth_ground_y: 0.0,
            vel_xz: [0.0; 2],
            prev_vel_xz: [0.0; 2],
            yaw_rate: 0.0,
            inertializer: FullPoseInertializer::default(),
            prev_inert_pelvis: Vec3::ZERO,
            last_inert_pelvis: Vec3::ZERO,
            prev_inert_loc: [Quat::IDENTITY; LIVE_POSE_JOINTS],
            last_inert_loc: [Quat::IDENTITY; LIVE_POSE_JOINTS],
            prev_base_loc: [Quat::IDENTITY; LIVE_POSE_JOINTS],
            eye_body_yaw: 0.0,
            eye_body_pitch: 0.0,
            head_body_yaw: 0.0,
            head_body_pitch: 0.0,
            shoulder_yaw: 0.0,
            glance_timer: 0.0,
            glance_active: false,
            sky_glance_timer: -1.0,
            breath_phase: hash01(citizen_key, 0xB8E1) * std::f32::consts::TAU,
            exertion: 0.0,
            hunch: 0.0,
            tension: 0.0,
            sidestep: 0.0,
            recoil: 0.0,
            recoil_vel: 0.0,
            prev_startle: 0.0,
            rain_shield_w: 0.0,
            film_w: 0.0,
            greet_w: 0.0,
            snap_w: 0.0,
            confront_w: 0.0,
            flee_w: 0.0,
            umbrella_progress: 0.0,
            bag_carry_w: 0.0,
            prop_swing: Vec3::ZERO,
            prop_swing_vel: Vec3::ZERO,
            nod_timer: -1.0,
            conv_speak_w: 0.0,
            conv_stress: 0.0,
            conv_stress_vel: 0.0,
            conv_listen_w: 0.0,
            stand_hold_w: 0.0,
            weight_shift_x: 0.0,
            last_action_tag: 0,
            action_blend: 0.0,
            active_action: ActionChoreography::None,
            action_pelvis_off: Vec3::ZERO,
            last_action_facial: ActionFacialDrives::default(),
            move_angle: 0.0,
            bank_rad: 0.0,
            bank_vel: 0.0,
            brake_pitch: 0.0,
            brake_vel: 0.0,
            feet: [NpcFootLock::default(); 2],
            matched_stance: None,
            resident_soles: None,
            pelvis_drop: 0.0,
            pivot_step_toggle: 0,
            prev_final_loc: [Quat::IDENTITY; LIVE_POSE_JOINTS],
            last_telemetry: NpcPoseTelemetry::default(),
            gaze_world: None,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.citizen_key);
    }

    /// Last per-frame telemetry produced by [`step_npc_pose`].
    pub fn last_telemetry(&self) -> NpcPoseTelemetry {
        self.last_telemetry
    }

    /// Staged umbrella deploy blend `[0, 1]` (ramps smoothly over `0.35 s` on equip).
    pub fn umbrella_deploy_blend(&self) -> f32 {
        smoothstep(0.0, 1.0, self.umbrella_progress)
    }

    /// Current active choreography facial micro-expression drives (zero when no action is active).
    pub fn last_action_facial_drives(&self) -> ActionFacialDrives {
        self.last_action_facial
    }

    /// Current smoothed action choreography blend weight `[0, 1]`.
    pub fn action_blend(&self) -> f32 {
        self.action_blend
    }

    /// Guard all persistent scalar/vector fields against non-finite values.
    fn sanitize_scalars(&mut self, fallback_pos: Vec3, fallback_yaw: f32) {
        if !self.last_world_pos.is_finite() {
            self.last_world_pos = fallback_pos;
        }
        self.last_yaw = finite_or(self.last_yaw, fallback_yaw);
        self.smooth_ground_y = finite_or(self.smooth_ground_y, fallback_pos.y);
        self.vel_xz = [finite_or(self.vel_xz[0], 0.0), finite_or(self.vel_xz[1], 0.0)];
        self.prev_vel_xz = [finite_or(self.prev_vel_xz[0], 0.0), finite_or(self.prev_vel_xz[1], 0.0)];
        self.yaw_rate = finite_or(self.yaw_rate, 0.0);
        self.eye_body_yaw = finite_or(self.eye_body_yaw, 0.0);
        self.eye_body_pitch = finite_or(self.eye_body_pitch, 0.0);
        self.head_body_yaw = finite_or(self.head_body_yaw, 0.0);
        self.head_body_pitch = finite_or(self.head_body_pitch, 0.0);
        self.shoulder_yaw = finite_or(self.shoulder_yaw, 0.0);
        self.pelvis_drop = finite_or(self.pelvis_drop, 0.0);
        self.bank_rad = finite_or(self.bank_rad, 0.0);
        self.bank_vel = finite_or(self.bank_vel, 0.0);
        self.brake_pitch = finite_or(self.brake_pitch, 0.0);
        self.brake_vel = finite_or(self.brake_vel, 0.0);
        self.recoil = finite_or(self.recoil, 0.0);
        self.recoil_vel = finite_or(self.recoil_vel, 0.0);
        self.conv_speak_w = finite_or(self.conv_speak_w, 0.0);
        self.conv_stress = finite_or(self.conv_stress, 0.0);
        self.conv_stress_vel = finite_or(self.conv_stress_vel, 0.0);
        self.conv_listen_w = finite_or(self.conv_listen_w, 0.0);
        self.stand_hold_w = finite_or(self.stand_hold_w, 0.0);
        self.weight_shift_x = finite_or(self.weight_shift_x, 0.0);
        self.action_blend = finite_or(self.action_blend, 0.0).clamp(0.0, 1.0);
        if !self.action_pelvis_off.is_finite() {
            self.action_pelvis_off = Vec3::ZERO;
        }
        if !self.prop_swing.is_finite() {
            self.prop_swing = Vec3::ZERO;
        }
        if !self.prop_swing_vel.is_finite() {
            self.prop_swing_vel = Vec3::ZERO;
        }
    }
}

/// Side effects emitted by [`apply_action_choreography`] for downstream respiration,
/// gaze, and foot-locking layers.
#[derive(Clone, Copy, Debug)]
struct ActionPoseEffects {
    want_pelvis_off: Vec3,
    step_foot_idx: Option<usize>,
    step_foot_offset: Vec3,
    seated_rest: bool,
    breath_inhale_boost: f32,
    head_pitch_add_rad: f32,
    covert_eye_yaw_add: f32,
    covert_eye_pitch_add: f32,
    head_turn_damp: f32,
}

impl Default for ActionPoseEffects {
    fn default() -> Self {
        Self {
            want_pelvis_off: Vec3::ZERO,
            step_foot_idx: None,
            step_foot_offset: Vec3::ZERO,
            seated_rest: false,
            breath_inhale_boost: 0.0,
            head_pitch_add_rad: 0.0,
            covert_eye_yaw_add: 0.0,
            covert_eye_pitch_add: 0.0,
            head_turn_damp: 1.0,
        }
    }
}

/// Apply the opt-in living-city [`ActionChoreography`] upper-body, torso, and pelvis intent
/// onto `pose` scaled smoothly by `blend` (`0..=1`), using `solve_arm_ik_aligned` so every
/// choreography preserves `0.00 mm` bone drift and `0` hyperextensions.
fn apply_action_choreography(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    action: ActionChoreography,
    blend: f32,
    pelvis_off_applied: Vec3,
    citizen_key: u64,
    time_s: f64,
    alert_local_yaw: Option<f32>,
) -> ActionPoseEffects {
    let mut fx = ActionPoseEffects::default();
    if !action.is_active() || blend <= 1e-4 {
        return fx;
    }
    let w = blend.clamp(0.0, 1.0);
    let t = time_s as f32;
    let seed = hash01(citizen_key, 0xAC71) * std::f32::consts::TAU;

    // Apply smoothly filtered pelvis translation before upper-body arm IK so hand targets stay
    // locked to the moving torso & head frames.
    if pelvis_off_applied.length_squared() > 1e-9 {
        for p in &mut pose.pos {
            *p += pelvis_off_applied;
        }
    }

    let mut act = pose.clone();
    let mut mask = [0.0f32; LIVE_POSE_JOINTS];
    let set_both_arms = |m: &mut [f32; LIVE_POSE_JOINTS], lw: f32, rw: f32| {
        for k in J_L_CLAV..=J_L_FINGER0 + 14 {
            m[k] = lw;
        }
        for k in J_R_CLAV..=J_R_FINGER0 + 14 {
            m[k] = rw;
        }
    };
    let set_spine_mask = |m: &mut [f32; LIVE_POSE_JOINTS], s0: f32, s1: f32, s2: f32| {
        m[J_SPINE] = m[J_SPINE].max(s0);
        m[J_SPINE1] = m[J_SPINE1].max(s1);
        m[J_SPINE2] = m[J_SPINE2].max(s2);
    };

    match action {
        ActionChoreography::None => return fx,

        ActionChoreography::ShoveRecoil {
            intensity,
            dir_local_xz,
            phase,
        } => {
            let inten = finite_or(intensity, 0.85).clamp(0.0, 1.0);
            let ph = finite_or(phase, 0.25).clamp(0.0, 1.0);
            let raw_dx = finite_or(dir_local_xz[0], 0.0);
            let raw_dz = finite_or(dir_local_xz[1], -1.0);
            let dlen = raw_dx.hypot(raw_dz);
            let (dx, dz) = if dlen > 1e-4 {
                (raw_dx / dlen, raw_dz / dlen)
            } else {
                (0.0, -1.0)
            };

            let recoil_env = smoothstep(0.0, 0.14, ph) * (1.0 - smoothstep(0.32, 0.94, ph));
            let arm_env = smoothstep(0.0, 0.16, ph) * (1.0 - smoothstep(0.45, 0.96, ph));

            // Physically weighted upper-torso knockback + lateral roll & shoulder twist.
            let pitch_x = dz * 0.34 * inten * recoil_env;
            let roll_z = dx * 0.22 * inten * recoil_env;
            let twist_y = dx * 0.20 * inten * recoil_env;
            for &(j, sw) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                let q = safe_quat(
                    Quat::from_rotation_x(pitch_x * sw)
                        * Quat::from_rotation_z(roll_z * sw)
                        * Quat::from_rotation_y(twist_y * sw),
                );
                act.rotate_subtree(j, q);
            }
            // Brief impact head whiplash counter-pitch.
            fx.head_pitch_add_rad = (-dz * 0.14 * inten * recoil_env) * w;

            // Weighted pelvis stagger & center-of-gravity drop.
            fx.want_pelvis_off = Vec3::new(
                dx * 0.085 * inten * recoil_env,
                -0.068 * inten * recoil_env,
                dz * 0.095 * inten * recoil_env,
            );

            // Staggered recovery catch-step on one foot during 0.16..0.60 while planted foot stays locked.
            if (0.16..0.60).contains(&ph) && inten > 0.25 {
                let u = ((ph - 0.16) / 0.44).clamp(0.0, 1.0);
                let step_idx = if dx.abs() > 0.25 {
                    if dx > 0.0 { 0 } else { 1 }
                } else if (citizen_key & 1) == 0 {
                    1
                } else {
                    0
                };
                let arc_y = (u * std::f32::consts::PI).sin() * 0.055 * inten;
                let reach = smoothstep(0.0, 0.75, u) * inten;
                fx.step_foot_idx = Some(step_idx);
                fx.step_foot_offset = Vec3::new(dx * 0.12 * reach, arc_y, dz * 0.14 * reach);
            }

            // Arms whipping out laterally-forward for rotational balance.
            let chest = act.pos[J_SPINE2];
            let whip = 0.25 + 0.75 * arm_env;
            let tl = Vec3::new(
                0.24 + 0.16 * inten * whip,
                chest.y - 0.12 + 0.09 * inten * whip,
                chest.z + 0.18 + 0.11 * inten * whip,
            );
            let tr = Vec3::new(
                -0.24 - 0.16 * inten * whip,
                chest.y - 0.10 + 0.09 * inten * whip,
                chest.z + 0.17 + 0.11 * inten * whip,
            );
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.45, -0.78, -0.42));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.45, -0.78, -0.42));
            orient_hand_frame(&mut act, false, Vec3::new(0.35, 0.30, 0.89), Vec3::new(-0.20, -0.82, 0.54));
            orient_hand_frame(&mut act, true, Vec3::new(-0.35, 0.30, 0.89), Vec3::new(0.20, -0.82, 0.54));
            set_open_palm_fingers(&mut act, bind, false);
            set_open_palm_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.85, 0.95, 1.0);
            set_both_arms(&mut mask, 0.92 * arm_env.max(0.25), 0.92 * arm_env.max(0.25));
        }

        ActionChoreography::PushBack { phase } => {
            let ph = finite_or(phase, 0.4).clamp(0.0, 1.0);
            let coil = smoothstep(0.0, 0.20, ph) * (1.0 - smoothstep(0.20, 0.38, ph));
            let thrust = smoothstep(0.18, 0.44, ph) * (1.0 - smoothstep(0.64, 1.0, ph));

            let fwd_lean = 0.24 * thrust - 0.07 * coil;
            for &(j, sw) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.35), (J_SPINE2, 0.35)] {
                act.rotate_subtree(j, Quat::from_rotation_x(fwd_lean * sw));
            }
            fx.want_pelvis_off = Vec3::new(
                0.0,
                -0.052 * (coil + thrust).clamp(0.0, 1.0),
                0.068 * thrust - 0.025 * coil,
            );

            // Dual-palm chest shove: draw tightly near chest on coil -> drive palms forward on thrust.
            let chest = act.pos[J_SPINE2];
            let z_reach = 0.19 + 0.29 * thrust - 0.03 * coil;
            let y_h = chest.y - 0.05 + 0.06 * thrust;
            let tl = Vec3::new(0.18 - 0.02 * thrust, y_h, chest.z + z_reach);
            let tr = Vec3::new(-0.18 + 0.02 * thrust, y_h, chest.z + z_reach);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.45, -0.78, -0.44));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.45, -0.78, -0.44));
            orient_hand_frame(&mut act, false, Vec3::new(0.04, 0.96, 0.26), Vec3::new(-0.08, -0.26, 0.96));
            orient_hand_frame(&mut act, true, Vec3::new(-0.04, 0.96, 0.26), Vec3::new(0.08, -0.26, 0.96));
            set_open_palm_fingers(&mut act, bind, false);
            set_open_palm_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.85, 0.95, 1.0);
            set_both_arms(&mut mask, 0.96, 0.96);
        }

        ActionChoreography::BrawlGuard { phase } => {
            let ph = finite_or(phase, 0.0);
            let bob = (ph * std::f32::consts::TAU + seed).sin();
            let weave = (ph * std::f32::consts::TAU * 0.5 + seed).cos();

            // Orthodox street-fight guard: left lead shoulder forward, right power shoulder back, chin tucked.
            let stance_yaw = -0.36 + 0.04 * weave;
            let crunch = 0.11 + 0.02 * bob;
            for &(j, sw) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                let q = safe_quat(
                    Quat::from_rotation_y(stance_yaw * sw)
                        * Quat::from_rotation_x(crunch * sw)
                        * Quat::from_rotation_z(0.03 * weave * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(0.018 * weave, -0.072 - 0.014 * bob.abs(), -0.02);
            fx.head_pitch_add_rad = -0.09 * w;

            let head = act.pos[J_HEAD];
            let tl = Vec3::new(0.13 + 0.015 * weave, head.y - 0.13 + 0.016 * bob, head.z + 0.33);
            let tr = Vec3::new(-0.14 + 0.012 * weave, head.y - 0.15 - 0.014 * bob, head.z + 0.24);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.24, -0.92, -0.32));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.24, -0.92, -0.32));
            orient_hand_frame(&mut act, false, Vec3::new(-0.22, 0.85, 0.48), Vec3::new(-0.78, -0.32, 0.54));
            orient_hand_frame(&mut act, true, Vec3::new(0.24, 0.86, 0.44), Vec3::new(0.82, -0.28, 0.50));
            set_fist_fingers(&mut act, bind, false);
            set_fist_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.85, 0.95, 1.0);
            set_both_arms(&mut mask, 0.96, 0.96);
        }

        ActionChoreography::BrawlWindup { phase } => {
            let ph = finite_or(phase, 0.5).clamp(0.0, 1.0);
            let wu = smoothstep(0.0, 0.88, ph);

            // Telegraphed shoulder-twist rear windup seamlessly continuing from BrawlGuard (`wu = 0`).
            let stance_yaw = -0.36 - 0.36 * wu;
            let crunch = 0.11 - 0.05 * wu;
            for &(j, sw) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                let q = safe_quat(
                    Quat::from_rotation_y(stance_yaw * sw) * Quat::from_rotation_x(crunch * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(-0.028 * wu, -0.076 - 0.018 * wu, -0.02 - 0.042 * wu);
            fx.head_pitch_add_rad = -0.09 * w;

            let head = act.pos[J_HEAD];
            let chest = act.pos[J_SPINE2];
            // Lead hand measures range; rear right fist cocks back beside right shoulder/jaw.
            let tl = Vec3::new(0.13 - 0.01 * wu, head.y - 0.13, head.z + 0.33 + 0.05 * wu);
            let tr = Vec3::new(
                -0.14 - 0.14 * wu,
                (head.y - 0.15) * (1.0 - wu) + (chest.y + 0.01) * wu,
                (head.z + 0.24) * (1.0 - wu) + (chest.z + 0.09) * wu,
            );
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.24, -0.92, -0.32));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.46, -0.78, -0.42));
            orient_hand_frame(&mut act, false, Vec3::new(-0.18, 0.84, 0.51), Vec3::new(-0.78, -0.32, 0.54));
            orient_hand_frame(&mut act, true, Vec3::new(0.18, 0.72, 0.67), Vec3::new(0.86, -0.25, 0.44));
            set_fist_fingers(&mut act, bind, false);
            set_fist_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.85, 0.95, 1.0);
            set_both_arms(&mut mask, 0.96, 0.96);
        }

        ActionChoreography::BrawlStrike { phase } => {
            let ph = finite_or(phase, 0.35).clamp(0.0, 1.0);
            let pre_wind = 1.0 - smoothstep(0.0, 0.20, ph);
            let ext = smoothstep(0.04, 0.36, ph) * (1.0 - smoothstep(0.46, 0.96, ph));

            // Crisp hip/shoulder rotation into the right cross, then smooth spring return to guard.
            let stance_yaw = -0.36 - 0.36 * pre_wind + 0.68 * ext;
            let crunch = 0.11 + 0.14 * ext;
            for &(j, sw) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                let q = safe_quat(
                    Quat::from_rotation_y(stance_yaw * sw) * Quat::from_rotation_x(crunch * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(0.025 * ext, -0.075 - 0.015 * ext, -0.02 + 0.055 * ext);
            fx.head_pitch_add_rad = -0.09 * w;

            let head = act.pos[J_HEAD];
            let chest = act.pos[J_SPINE2];
            // Lead left fist snaps defensively to chin while right power fist drives forward.
            let tl = Vec3::new(0.14 + 0.03 * ext, head.y - 0.14, head.z + 0.33 - 0.11 * ext);
            let guard_r = Vec3::new(-0.14, head.y - 0.15, head.z + 0.24);
            let cock_r = Vec3::new(-0.28, chest.y + 0.01, chest.z + 0.09);
            let punch_r = Vec3::new(-0.06, chest.y + 0.11, chest.z + 0.56);
            let base_r = guard_r.lerp(cock_r, pre_wind);
            let tr = base_r.lerp(punch_r, ext);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.24, -0.92, -0.32));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.52, -0.78, -0.34));
            orient_hand_frame(&mut act, false, Vec3::new(-0.22, 0.85, 0.48), Vec3::new(-0.78, -0.32, 0.54));
            let r_palm = Vec3::new(0.82 * (1.0 - ext), -0.28 - 0.64 * ext, 0.50 * (1.0 - ext) - 0.32 * ext).normalize_or(Vec3::NEG_Y);
            orient_hand_frame(&mut act, true, Vec3::new(0.08 * (1.0 - ext), 0.70 * (1.0 - ext), 0.70 + 0.30 * ext), r_palm);
            set_fist_fingers(&mut act, bind, false);
            set_fist_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.85, 0.95, 1.0);
            set_both_arms(&mut mask, 0.96, 0.96);
        }

        ActionChoreography::HandsUpSurrender { tremble } => {
            let tr = finite_or(tremble, 0.6).clamp(0.0, 1.0);
            // Physiological 10.5..13.8 Hz adrenaline tremor (subtle 3.5..6.5 mm micro-jitter on hands).
            let f_hz = 10.5 + hash01(citizen_key, 0x78E1) * 3.3;
            let amp_m = (0.0025 + 0.0040 * tr) * tr;
            let jl = Vec3::new(
                (t * f_hz * std::f32::consts::TAU + seed).sin() * amp_m,
                (t * (f_hz * 1.13) * std::f32::consts::TAU + seed * 1.4).cos() * amp_m * 0.85,
                (t * (f_hz * 0.89) * std::f32::consts::TAU + seed * 0.7).sin() * amp_m * 0.65,
            );
            let jr = Vec3::new(
                (t * (f_hz * 1.06) * std::f32::consts::TAU + seed + 1.9).sin() * amp_m,
                (t * (f_hz * 0.94) * std::f32::consts::TAU + seed * 1.7).cos() * amp_m * 0.85,
                (t * (f_hz * 1.11) * std::f32::consts::TAU + seed + 0.8).sin() * amp_m * 0.65,
            );

            // Hunched fearful shoulders + subtle defensive backward shrink.
            act.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.04));
            act.rotate_subtree(J_SPINE2, Quat::from_rotation_x(0.06));
            let shrug = 0.072;
            act.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(shrug));
            act.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-shrug * 0.85));
            act.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-shrug));
            act.rotate_subtree(J_R_UARM, Quat::from_rotation_z(shrug * 0.85));
            fx.want_pelvis_off = Vec3::new(0.0, -0.042, -0.025);

            // Both arms raised shoulder-to-head height, open palms facing straight forward toward threat.
            let head = act.pos[J_HEAD];
            let tl = Vec3::new(0.32, head.y + 0.03, head.z + 0.25) + jl;
            let tr_p = Vec3::new(-0.32, head.y + 0.03, head.z + 0.25) + jr;
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.50, -0.82, -0.28));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr_p, Vec3::new(-0.50, -0.82, -0.28));
            orient_hand_frame(&mut act, false, Vec3::new(0.06, 0.98, 0.18), Vec3::new(-0.08, -0.18, 0.98));
            orient_hand_frame(&mut act, true, Vec3::new(-0.06, 0.98, 0.18), Vec3::new(0.08, -0.18, 0.98));
            set_open_palm_fingers(&mut act, bind, false);
            set_open_palm_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.55, 0.85, 1.0);
            set_both_arms(&mut mask, 0.98, 0.98);
        }

        ActionChoreography::CrouchTakeCover { phase } => {
            let ph = finite_or(phase, 0.5).clamp(0.0, 1.0);
            let depth = smoothstep(0.0, 0.22, ph).max(0.85);
            // Subtle terrified shiver (~11.5 Hz, 3 mm) so cover pose stays alive.
            let shiv = (t * 11.5 * std::f32::consts::TAU + seed).sin() * 0.003;

            // Deep defensive knee bend (pelvis drops ~28 cm; Stage 7 leg IK locks both soles flat).
            fx.want_pelvis_off = Vec3::new(shiv, -0.28 * depth, -0.055 * depth);
            let curl = 0.44 * depth;
            for &(j, sw) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.36), (J_SPINE2, 0.34)] {
                act.rotate_subtree(j, Quat::from_rotation_x(curl * sw));
            }
            let shrug = 0.068;
            act.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(shrug));
            act.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-shrug * 0.85));
            act.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-shrug));
            act.rotate_subtree(J_R_UARM, Quat::from_rotation_z(shrug * 0.85));

            // Forearms shielding head/face cleanly clear of skull (`+0.20 m` in front of head).
            let head = act.pos[J_HEAD];
            let hq = safe_quat(act.dq[J_HEAD]);
            let tl = head + hq * Vec3::new(0.11 + shiv, 0.03, 0.21);
            let tr = head + hq * Vec3::new(-0.11 - shiv, -0.01, 0.22);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.45, -0.68, 0.56));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.45, -0.68, 0.56));
            orient_hand_frame(&mut act, false, Vec3::new(-0.55, 0.65, 0.52), Vec3::new(-0.35, -0.68, -0.64));
            orient_hand_frame(&mut act, true, Vec3::new(0.55, 0.65, 0.52), Vec3::new(0.35, -0.68, -0.64));
            set_open_palm_fingers(&mut act, bind, false);
            set_open_palm_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.90, 0.95, 1.0);
            set_both_arms(&mut mask, 0.96, 0.96);

            // Rapid fearful alternating left/right darting eye glances (~2.4 Hz) while head stays tucked!
            let dart_idx = ((t * 2.4) + hash01(citizen_key, 0xC07E) * 7.0).floor() as u64;
            let dart_sign = if (dart_idx & 1) == 0 { 1.0f32 } else { -1.0 };
            let dart_mag = (16.0 + hash01(citizen_key, 0xD000 + dart_idx) * 14.0).to_radians();
            let dart_y = dart_sign * dart_mag;
            let dart_p = (0.08 + hash01(citizen_key, 0xD100 + dart_idx) * 0.14) * w;
            fx.head_pitch_add_rad = -0.16 * depth * w;
            fx.covert_eye_yaw_add = dart_y * w;
            fx.covert_eye_pitch_add = dart_p;
            fx.head_turn_damp = 1.0 - 0.78 * w;
        }

        ActionChoreography::CarDoorStruggle { phase } => {
            let ph = finite_or(phase, 0.0);
            let wrench = (ph * std::f32::consts::TAU * 1.5 + seed).sin();
            let pull = 0.5 + 0.5 * (ph * std::f32::consts::TAU + seed).sin();

            // Braced low stance + forceful torso torque wrenching at the car door/grip.
            let yaw_t = 0.30 * wrench;
            let lean_x = 0.18 + 0.05 * pull;
            let roll_z = 0.09 * wrench;
            for &(j, sw) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.35), (J_SPINE2, 0.35)] {
                let q = safe_quat(
                    Quat::from_rotation_y(yaw_t * sw)
                        * Quat::from_rotation_x(lean_x * sw)
                        * Quat::from_rotation_z(roll_z * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(0.032 * wrench, -0.085 - 0.015 * pull, -0.045 * pull);

            let chest = act.pos[J_SPINE2];
            let tl = Vec3::new(0.11 + 0.06 * wrench, chest.y - 0.10, chest.z + 0.42 - 0.06 * pull);
            let tr = Vec3::new(-0.09 + 0.06 * wrench, chest.y - 0.14, chest.z + 0.44 - 0.06 * pull);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.46, -0.78, -0.42));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.46, -0.78, -0.42));
            orient_hand_frame(&mut act, false, Vec3::new(-0.12, -0.10, 0.99), Vec3::new(-0.92, -0.35, -0.15));
            orient_hand_frame(&mut act, true, Vec3::new(0.12, -0.10, 0.99), Vec3::new(0.92, -0.35, -0.15));
            apply_grip_fingers(&mut act, Some(bind), false, 0.95, true);
            apply_grip_fingers(&mut act, Some(bind), true, 0.95, true);
            set_spine_mask(&mut mask, 0.88, 0.95, 1.0);
            set_both_arms(&mut mask, 0.96, 0.96);
        }

        ActionChoreography::CurbTumble { phase } => {
            let ph = finite_or(phase, 0.3).clamp(0.0, 1.0);
            let low_env = smoothstep(0.0, 0.16, ph) * (1.0 - smoothstep(0.42, 0.96, ph));
            let rec_env = smoothstep(0.45, 0.95, ph);

            // Low lurching stumble-out -> hands shooting forward to catch balance -> crouched recovery.
            let pitch = 0.36 * low_env + 0.12 * rec_env;
            let roll = -0.22 * low_env;
            let twist = 0.18 * low_env;
            for &(j, sw) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.35), (J_SPINE2, 0.35)] {
                let q = safe_quat(
                    Quat::from_rotation_x(pitch * sw)
                        * Quat::from_rotation_z(roll * sw)
                        * Quat::from_rotation_y(twist * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(
                -0.085 * low_env,
                -0.23 * low_env - 0.055 * rec_env,
                0.075 * low_env,
            );

            // Stagger catch-step during early tumble recovery (0.14..0.56).
            if (0.14..0.56).contains(&ph) {
                let u = ((ph - 0.14) / 0.42).clamp(0.0, 1.0);
                fx.step_foot_idx = Some(1);
                fx.step_foot_offset = Vec3::new(
                    -0.11 * smoothstep(0.0, 0.80, u),
                    (u * std::f32::consts::PI).sin() * 0.058,
                    0.12 * smoothstep(0.0, 0.80, u),
                );
            }

            let pel = act.pos[J_PELVIS];
            let chest = act.pos[J_SPINE2];
            let tl = Vec3::new(
                0.28,
                pel.y - 0.04 + 0.18 * rec_env,
                chest.z + 0.34 - 0.10 * rec_env,
            );
            let tr = Vec3::new(
                -0.24,
                pel.y - 0.10 + 0.22 * rec_env,
                chest.z + 0.38 - 0.14 * rec_env,
            );
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.45, -0.78, -0.42));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.45, -0.78, -0.42));
            orient_hand_frame(&mut act, false, Vec3::new(0.15, -0.45, 0.88), Vec3::new(-0.15, -0.88, -0.45));
            orient_hand_frame(&mut act, true, Vec3::new(-0.15, -0.45, 0.88), Vec3::new(0.15, -0.88, -0.45));
            set_open_palm_fingers(&mut act, bind, false);
            set_open_palm_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.90, 0.95, 1.0);
            set_both_arms(&mut mask, 0.95, 0.95);
        }

        ActionChoreography::Dial911Covert { phase } => {
            let ph = finite_or(phase, 0.0);
            let speak_bob = (ph * std::f32::consts::TAU * 1.2 + seed).sin() * 0.004;

            // Left shoulder angled protectively forward (+Y yaw) shielding the covert right-ear call.
            for &(j, sw) in &[(J_SPINE, 0.26f32), (J_SPINE1, 0.36), (J_SPINE2, 0.38)] {
                let q = safe_quat(
                    Quat::from_rotation_y(0.25 * sw) * Quat::from_rotation_x(0.095 * sw),
                );
                act.rotate_subtree(j, q);
            }
            // Gently lower/open right shoulder back slightly so right hand reaches ear comfortably
            // with elbow flexion ~128-136 deg and ZERO head/ear clipping!
            act.rotate_subtree(J_R_CLAV, Quat::from_rotation_y(-0.10));
            fx.want_pelvis_off = Vec3::new(0.0, -0.025, 0.0);

            // Right hand cradles phone cleanly outside right ear/jawline (zero skull penetration).
            let head = act.pos[J_HEAD];
            let hq = safe_quat(act.dq[J_HEAD]);
            let ear_hand = head + hq * Vec3::new(-0.150, -0.018 + speak_bob, 0.112);
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, ear_hand, Vec3::new(-0.58, -0.76, 0.28));
            orient_hand_frame(&mut act, true, hq * Vec3::new(0.22, 0.88, -0.42), hq * Vec3::new(0.95, -0.18, 0.25));
            apply_grip_fingers(&mut act, Some(bind), true, 0.72, true);

            // Left arm tucked protectively across lower ribs.
            let chest = act.pos[J_SPINE2];
            let tl = Vec3::new(0.20, chest.y - 0.19, chest.z + 0.17);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.32, -0.86, -0.40));
            normalize_relaxed_hand(&mut act, bind, false);

            set_spine_mask(&mut mask, 0.75, 0.88, 0.96);
            set_both_arms(&mut mask, 0.82, 0.98);

            // Watchful covert eye glances toward incident (head stays subtly lowered/angled).
            let scan_idx = ((t * 0.90) + hash01(citizen_key, 0x9110) * 5.0).floor() as u64;
            let glance_yaw = if let Some(ay) = alert_local_yaw {
                ay.clamp(-28.0_f32.to_radians(), 28.0_f32.to_radians())
            } else {
                let s = if (scan_idx & 1) == 0 { 1.0f32 } else { -1.0 };
                s * 22.0_f32.to_radians()
            };
            fx.head_pitch_add_rad = -0.08 * w;
            fx.covert_eye_yaw_add = glance_yaw * w;
            fx.covert_eye_pitch_add = 0.06 * w;
            fx.head_turn_damp = 1.0 - 0.78 * w;
        }

        ActionChoreography::WallLeanRelaxed { phase } => {
            let ph = finite_or(phase, 0.0);
            let sway = (ph * std::f32::consts::TAU * 0.22 + seed).sin();

            // Natural back/shoulder wall-lean: pelvis slightly forward, torso reclined gently backward.
            let recline = -0.24;
            for &(j, sw) in &[(J_SPINE, 0.45f32), (J_SPINE1, 0.35), (J_SPINE2, 0.20)] {
                let q = safe_quat(
                    Quat::from_rotation_x(recline * sw)
                        * Quat::from_rotation_z(0.032 * sway * sw)
                        * Quat::from_rotation_y(0.05 * sway * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(0.020 * sway, -0.042, 0.068);
            fx.head_pitch_add_rad = 0.18 * w; // Keep head comfortably level looking at street.

            let pel = act.pos[J_PELVIS];
            let chest = act.pos[J_SPINE2];
            if (citizen_key & 1) == 0 {
                // Style A: relaxed hands loosely resting near jacket pockets/hips.
                let tl = Vec3::new(0.21 + 0.01 * sway, pel.y - 0.04, pel.z + 0.08);
                let tr = Vec3::new(-0.21 + 0.01 * sway, pel.y - 0.06, pel.z + 0.07);
                solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.45, -0.70, -0.55));
                solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.45, -0.70, -0.55));
            } else {
                // Style B: relaxed loose half-crossed forearms at midriff (strictly clear of chest).
                let tl = Vec3::new(-0.04, chest.y - 0.21, chest.z + 0.21);
                let tr = Vec3::new(0.09, chest.y - 0.19, chest.z + 0.23);
                solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.42, -0.82, -0.38));
                solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.42, -0.82, -0.38));
            }
            normalize_relaxed_hand(&mut act, bind, false);
            normalize_relaxed_hand(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.85, 0.92, 0.98);
            set_both_arms(&mut mask, 0.86, 0.86);
        }

        ActionChoreography::SmokePuffIdle { phase } => {
            let ph = finite_or(phase, 0.0).rem_euclid(1.0);
            let sway = (t * 0.45 + seed).sin();

            // Relaxed slight lean while hanging out.
            for &(j, sw) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.35), (J_SPINE2, 0.35)] {
                act.rotate_subtree(
                    j,
                    safe_quat(Quat::from_rotation_x(-0.045 * sw) * Quat::from_rotation_z(0.022 * sway * sw)),
                );
            }
            fx.want_pelvis_off = Vec3::new(0.012 * sway, -0.022, 0.018);

            // Multi-phase smooth cycle:
            //   0.00..0.20 relaxed hold at chest/hip
            //   0.20..0.40 bring hand smoothly to mouth
            //   0.40..0.55 hold at mouth + subtle chest-lift inhale
            //   0.55..0.85 lower arm & slight upward head tilt exhale
            //   0.85..1.00 relaxed rest
            let raise_u = if ph < 0.20 {
                0.0
            } else if ph < 0.40 {
                smoothstep(0.20, 0.40, ph)
            } else if ph < 0.55 {
                1.0
            } else if ph < 0.76 {
                1.0 - smoothstep(0.55, 0.76, ph)
            } else {
                0.0
            };
            let inhale_u = smoothstep(0.40, 0.50, ph) * (1.0 - smoothstep(0.54, 0.62, ph));
            let exhale_tilt_u = smoothstep(0.55, 0.66, ph) * (1.0 - smoothstep(0.76, 0.88, ph));

            fx.breath_inhale_boost = inhale_u * w;
            fx.head_pitch_add_rad = (0.165 * exhale_tilt_u) * w;
            fx.head_turn_damp = 1.0 - 0.55 * raise_u * w;

            let chest = act.pos[J_SPINE2];
            let pel = act.pos[J_PELVIS];
            let head = act.pos[J_HEAD];
            let hq = safe_quat(act.dq[J_HEAD]);

            // Casual right hold near lower chest/hip -> smooth arc to mouth clearance (`+0.175 m` in front of head).
            let hold_r = Vec3::new(-0.22, chest.y - 0.20 + 0.01 * sway, chest.z + 0.20);
            let mouth_r = head + hq * Vec3::new(-0.058, -0.062, 0.178);
            let tr = hold_r.lerp(mouth_r, raise_u);
            let r_pole = Vec3::new(-0.46, -0.80, -0.34).lerp(Vec3::new(-0.55, -0.78, 0.18), raise_u).normalize_or(Vec3::NEG_Y);
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, r_pole);
            let f_hold = Vec3::new(0.25, 0.10, 0.96).normalize();
            let f_mouth = (hq * Vec3::new(0.68, 0.55, -0.48)).normalize_or(Vec3::Y);
            let p_hold = Vec3::new(0.85, 0.35, -0.38).normalize();
            let p_mouth = (hq * Vec3::new(0.55, -0.72, -0.42)).normalize_or(Vec3::X);
            orient_hand_frame(&mut act, true, f_hold.lerp(f_mouth, raise_u), p_hold.lerp(p_mouth, raise_u));
            apply_grip_fingers(&mut act, Some(bind), true, 0.52, false);

            // Left hand rests casually near left hip/pocket.
            let tl = Vec3::new(0.22, pel.y - 0.05, pel.z + 0.08);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.38, -0.78, -0.48));
            normalize_relaxed_hand(&mut act, bind, false);

            set_spine_mask(&mut mask, 0.65, 0.80, 0.90);
            set_both_arms(&mut mask, 0.78, 0.98);
        }

        ActionChoreography::BuskerPlay { phase } => {
            let ph = finite_or(phase, 0.0);
            let groove = (ph * std::f32::consts::TAU * 0.5 + seed).sin();
            let beat = (ph * std::f32::consts::TAU + seed).sin();
            let strum = (ph * std::f32::consts::TAU * 2.0 + seed).sin();

            // Rhythmic torso sway + musical knee groove.
            for &(j, sw) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                let q = safe_quat(
                    Quat::from_rotation_y(0.11 * groove * sw)
                        * Quat::from_rotation_z(0.055 * groove * sw)
                        * Quat::from_rotation_x((0.06 + 0.03 * beat) * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(0.020 * groove, -0.028 - 0.014 * (0.5 + 0.5 * beat), 0.0);
            fx.head_pitch_add_rad = (-0.065 * beat) * w;

            // Left hand fretting guitar neck, right hand strumming across mid-torso soundhole.
            let chest = act.pos[J_SPINE2];
            let tl = Vec3::new(0.26 + 0.02 * groove, chest.y - 0.06 + 0.03 * beat, chest.z + 0.33);
            let tr = Vec3::new(-0.08 + 0.02 * groove, chest.y - 0.15 + 0.072 * strum, chest.z + 0.27);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.45, -0.82, -0.35));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.48, -0.78, -0.38));
            orient_hand_frame(&mut act, false, Vec3::new(-0.15, 0.35, 0.92), Vec3::new(-0.20, 0.92, -0.34));
            orient_hand_frame(&mut act, true, Vec3::new(0.82, -0.25 + 0.35 * strum, 0.45), Vec3::new(0.25, -0.40, -0.88));
            apply_grip_fingers(&mut act, Some(bind), false, 0.65, true);
            apply_grip_fingers(&mut act, Some(bind), true, 0.48, false);
            set_spine_mask(&mut mask, 0.80, 0.90, 0.98);
            set_both_arms(&mut mask, 0.95, 0.95);
        }

        ActionChoreography::AudienceClap { phase } => {
            let ph = finite_or(phase, 0.0);
            let sway = (ph * std::f32::consts::TAU * 0.5 + seed).sin();
            let clap_open = 0.5 + 0.5 * (ph * std::f32::consts::TAU * 2.0 + seed).sin();

            for &(j, sw) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                let q = safe_quat(
                    Quat::from_rotation_z(0.035 * sway * sw)
                        * Quat::from_rotation_x(0.035 * clap_open * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.want_pelvis_off = Vec3::new(0.015 * sway, -0.018 - 0.010 * clap_open, 0.0);

            let chest = act.pos[J_SPINE2];
            let sep = 0.036 + 0.105 * clap_open;
            let tl = Vec3::new(sep, chest.y - 0.05 + 0.022 * clap_open, chest.z + 0.29);
            let tr = Vec3::new(-sep, chest.y - 0.07 - 0.012 * clap_open, chest.z + 0.28);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.36, -0.86, -0.36));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.36, -0.86, -0.36));
            orient_hand_frame(&mut act, false, Vec3::new(-0.22, 0.72, 0.66), Vec3::new(-0.96, -0.12, -0.24));
            orient_hand_frame(&mut act, true, Vec3::new(0.22, 0.72, 0.66), Vec3::new(0.96, -0.12, -0.24));
            set_open_palm_fingers(&mut act, bind, false);
            set_open_palm_fingers(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.65, 0.80, 0.90);
            set_both_arms(&mut mask, 0.94, 0.94);
        }

        ActionChoreography::UnhousedSitRest { phase } => {
            let ph = finite_or(phase, 0.0);
            let calm_sway = (ph * std::f32::consts::TAU * 0.14 + seed).sin();
            fx.seated_rest = true;

            // Grounded seated rest: lower pelvis behind planted feet (`y - 0.48 m`, `z - 0.36 m`)
            // so both soles stay flat & locked on the pavement with ~105 deg natural knee flexion.
            fx.want_pelvis_off = Vec3::new(0.010 * calm_sway, -0.48, -0.36);

            let sit_curve = 0.15;
            for &(j, sw) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.36), (J_SPINE2, 0.34)] {
                let q = safe_quat(
                    Quat::from_rotation_x(sit_curve * sw) * Quat::from_rotation_z(0.022 * calm_sway * sw),
                );
                act.rotate_subtree(j, q);
            }
            fx.head_pitch_add_rad = -0.06 * w;

            // Arms draped comfortably on lap / knees.
            let pel = act.pos[J_PELVIS];
            let tl = Vec3::new(0.16, pel.y + 0.05, pel.z + 0.31);
            let tr = Vec3::new(-0.15, pel.y + 0.03, pel.z + 0.29);
            solve_arm_ik_aligned(&mut act, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.40, -0.82, -0.40));
            solve_arm_ik_aligned(&mut act, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.40, -0.82, -0.40));
            normalize_relaxed_hand(&mut act, bind, false);
            normalize_relaxed_hand(&mut act, bind, true);
            set_spine_mask(&mut mask, 0.85, 0.92, 0.96);
            set_both_arms(&mut mask, 0.90, 0.90);
        }
    }

    for m in &mut mask {
        *m *= w;
    }
    pose.blend_masked(&act, bind, &mask, 0.0);
    fx
}

// ------------------------------------------------------------------ Core Live-Motion Pipeline

/// Step one near-field NPC through all 6 live-motion layers on the CPU:
/// 1. Critically-damped spring-damper inertialization across clip/reaction/prop switches & pose jumps
/// 2. Eyes -> Head -> Shoulders anticipation chain + `glance_back` shoulder-check + sky-glance
/// 3. Unified respiration & exertion layer (`0.25..0.68 Hz` chest/clavicle/head counterweight)
/// 4. Composable posture, animated gesture & staged prop layers (rain hunch/shield, tension,
///    startle recoil, sidestep dodge, staged umbrella deploy, pendulum bag carry, filming,
///    greeting, nod, animated verbal snap, confront vs panic flee)
/// 5. Trajectory-driven orientation/stride warping, turn banking, stop-matching, continuous
///    single-foot pivot world-space foot-locking with soft-knee IK & slope/curb ground conformance
/// 6. Per-joint angular slew cap, hard anatomical joint limits, 55-joint finite guard & telemetry
pub fn step_npc_pose<F>(
    state: &mut LiveMotionState,
    base_pose: &BipPose,
    bind: &[[f32; 3]],
    inp: &LiveMotionInput<'_>,
    ground_fn: F,
) -> (BipPose, NpcPoseTelemetry)
where
    F: Fn(f64, f64) -> f64,
{
    let dt = finite_or(inp.dt, 1.0 / 60.0).clamp(1e-4, 0.10);
    let matched_stance = state.matched_stance.take();
    let requested_soles = state.resident_soles.take();
    if requested_soles.is_none() {
        for foot in &mut state.feet {
            foot.awaiting_floor = false;
        }
    }
    let scale = finite_or(inp.scale, 1.0).clamp(0.5, 2.0);
    let speed = finite_or(inp.speed, 0.0).max(0.0);
    let time_s = if inp.time.is_finite() { inp.time } else { 0.0 };
    let world_pos = if inp.world_pos.is_finite() { inp.world_pos } else { Vec3::ZERO };
    let world_rot = safe_quat(inp.world_rot);
    let world_rot_inv = world_rot.inverse();
    let forward_w = (world_rot * Vec3::Z).normalize_or(Vec3::Z);
    let yaw = finite_or(forward_w.x.atan2(forward_w.z), 0.0);

    let default_cue = NpcBehaviorCue::default();
    let cue = inp.rich.map_or(&default_cue, |r| &r.behavior);
    let held_prop = inp.rich.map_or(HeldPropKind::None, |r| r.held_prop);
    let social_state = inp.rich.map_or(SocialState::None, |r| r.social_state);
    let reaction = cue.reaction;

    // Normalize incoming base pose via parent-relative local quats & exact FK.
    let base_loc = pose_to_local_quats(base_pose);
    let base_pelvis = if base_pose.pos[J_PELVIS].is_finite() {
        base_pose.pos[J_PELVIS]
    } else {
        Vec3::from(bind[J_PELVIS])
    };

    // ------------------------------------------------------------------ 0. Initialization & Kinematics
    let was_first_frame = !state.initialized;
    let mut inertialized = false;
    let mut dyaw = 0.0f32;
    let mut root_yaw_snap = false;
    if was_first_frame {
        state.initialized = true;
        state.citizen_key = inp.citizen_key;
        state.breath_phase = hash01(inp.citizen_key, 0xB8E1) * std::f32::consts::TAU;
        state.last_state_key = inp.state_key;
        state.last_reaction = reaction;
        state.last_held_prop = held_prop;
        state.last_dt = dt;
        state.last_world_pos = world_pos;
        state.last_yaw = yaw;
        state.smooth_ground_y = world_pos.y;
        for f in &mut state.feet {
            f.swing_floor_y = world_pos.y;
        }
        state.vel_xz = [forward_w.x * speed, forward_w.z * speed];
        state.prev_vel_xz = state.vel_xz;
        state.yaw_rate = 0.0;
        state.prev_inert_pelvis = base_pelvis;
        state.last_inert_pelvis = base_pelvis;
        state.prev_inert_loc = base_loc;
        state.last_inert_loc = base_loc;
        state.prev_base_loc = base_loc;
        state.prev_final_loc = base_loc;
        state.prev_startle = finite_or(cue.startle, 0.0).clamp(0.0, 1.0);
        state.inertializer = FullPoseInertializer::default();
        if reaction == NpcReactionKind::BriefNod {
            state.nod_timer = 0.0;
        }
        if reaction == NpcReactionKind::RainShelter {
            state.sky_glance_timer = 0.0;
        }
        if held_prop == HeldPropKind::Umbrella {
            state.umbrella_progress = 1.0;
        }
        if matches!(held_prop, HeldPropKind::GroceryBag | HeldPropKind::Briefcase) {
            state.bag_carry_w = 1.0;
        }
        state.last_action_tag = inp.action.variant_tag();
        if inp.action.is_active() {
            state.active_action = inp.action;
            state.action_blend = 1.0;
            state.last_action_facial = inp.action.facial_drives();
            if matches!(inp.action, ActionChoreography::UnhousedSitRest { .. }) {
                state.action_pelvis_off = Vec3::new(0.0, -0.48, -0.36);
            } else if matches!(inp.action, ActionChoreography::CrouchTakeCover { .. }) {
                state.action_pelvis_off = Vec3::new(0.0, -0.26, -0.05);
            }
        }
    } else {
        state.sanitize_scalars(world_pos, yaw);
        state.prev_vel_xz = state.vel_xz;
        let disp = world_pos - state.last_world_pos;
        let raw_vx = (disp.x / dt).clamp(-9.0, 9.0);
        let raw_vz = (disp.z / dt).clamp(-9.0, 9.0);
        let av = exp_alpha(dt, 0.065);
        state.vel_xz[0] += (raw_vx - state.vel_xz[0]) * av;
        state.vel_xz[1] += (raw_vz - state.vel_xz[1]) * av;

        dyaw = wrap_angle(yaw - state.last_yaw);
        if dyaw.abs() > 0.60 {
            root_yaw_snap = true;
        }
        let raw_yr = (dyaw / dt).clamp(-8.5, 8.5);
        state.yaw_rate += (raw_yr - state.yaw_rate) * exp_alpha(dt, 0.075);

        let gy_alpha = exp_alpha(dt, 0.045);
        state.smooth_ground_y += (world_pos.y - state.smooth_ground_y) * gy_alpha;
        if (world_pos.y - state.smooth_ground_y).abs() > 0.35 {
            state.smooth_ground_y = world_pos.y;
        }

        // The matcher already inertializes leg transitions. At a low frame
        // rate a normal knee swing can exceed the discontinuity threshold;
        // repeatedly restarting the spring would hold the leg behind.
        let mut max_base_jump = 0.0f32;
        let joints = if matched_stance.is_some() { J_L_THIGH } else { LIVE_POSE_JOINTS };
        for k in 0..joints {
            let a = quat_to_scaled_axis_short(safe_quat(base_loc[k] * state.prev_base_loc[k].inverse())).length();
            max_base_jump = max_base_jump.max(a);
        }
        let reaction_changed = reaction != state.last_reaction;
        let prop_changed = held_prop != state.last_held_prop;
        let key_changed = inp.state_key != state.last_state_key;
        let action_tag = inp.action.variant_tag();
        let action_changed = action_tag != state.last_action_tag;
        // Continuous combat/struggle chains (BrawlGuard<->Windup<->Strike, CarDoorStruggle->CurbTumble)
        // share continuous poses; abrupt external action switches trigger smooth inertialization.
        let seamless_chain = matches!((state.last_action_tag, action_tag), (3..=5, 3..=5) | (8, 9) | (1, 2));
        if key_changed
            || reaction_changed
            || prop_changed
            || (action_changed && !seamless_chain)
            || max_base_jump > AUTO_INERT_JUMP_RAD
            || root_yaw_snap
        {
            let base_hl = if prop_changed || max_base_jump > 0.55 || root_yaw_snap {
                0.18
            } else if finite_or(cue.startle, 0.0) > 0.45 || reaction == NpcReactionKind::ConfrontOrFlee {
                0.14
            } else {
                0.15
            };
            state.inertializer.transition(
                state.last_inert_pelvis,
                state.prev_inert_pelvis,
                &state.last_inert_loc,
                &state.prev_inert_loc,
                base_pelvis,
                &base_loc,
                state.last_dt,
                base_hl,
            );
            inertialized = true;
            if reaction == NpcReactionKind::BriefNod && state.last_reaction != NpcReactionKind::BriefNod {
                state.nod_timer = 0.0;
            }
            if reaction == NpcReactionKind::RainShelter && state.last_reaction != NpcReactionKind::RainShelter {
                state.sky_glance_timer = 0.0;
            }
            state.last_state_key = inp.state_key;
            state.last_reaction = reaction;
            state.last_held_prop = held_prop;
            state.last_action_tag = action_tag;
        } else if action_changed {
            state.last_action_tag = action_tag;
        }
    }
    state.prev_base_loc = base_loc;

    // Update smooth opt-in ActionChoreography blend envelope & facial drive cache.
    if inp.action.is_active() {
        state.active_action = inp.action;
        state.action_blend += (1.0 - state.action_blend) * exp_alpha(dt, 0.075);
        if state.action_blend > 0.995 {
            state.action_blend = 1.0;
        }
        let raw_f = inp.action.facial_drives();
        let ab = state.action_blend;
        state.last_action_facial = ActionFacialDrives {
            fear_terror: raw_f.fear_terror * ab,
            shove_pain: raw_f.shove_pain * ab,
            anger: raw_f.anger * ab,
            surprise: raw_f.surprise * ab,
        };
    } else {
        state.action_blend += (0.0 - state.action_blend) * exp_alpha(dt, 0.11);
        if state.action_blend < 0.005 {
            state.action_blend = 0.0;
            state.active_action = ActionChoreography::None;
            state.last_action_facial = ActionFacialDrives::default();
        } else {
            let raw_f = state.active_action.facial_drives();
            let ab = state.action_blend;
            state.last_action_facial = ActionFacialDrives {
                fear_terror: raw_f.fear_terror * ab,
                shove_pain: raw_f.shove_pain * ab,
                anger: raw_f.anger * ab,
                surprise: raw_f.surprise * ab,
            };
        }
    }

    // ------------------------------------------------------------------ 1. Critically-Damped Inertialization
    let mut pose = state.inertializer.apply(base_pelvis, &base_loc, dt, bind);
    state.prev_inert_pelvis = state.last_inert_pelvis;
    state.last_inert_pelvis = pose.pos[J_PELVIS];
    state.prev_inert_loc = state.last_inert_loc;
    state.last_inert_loc = pose_to_local_quats(&pose);

    // ------------------------------------------------------------------ 2. Parse Trajectory & Continuous Cues
    let sy = yaw.sin();
    let cy = yaw.cos();
    let local_vx = state.vel_xz[0] * cy - state.vel_xz[1] * sy;
    let local_vz = state.vel_xz[0] * sy + state.vel_xz[1] * cy;

    let mut fut_curvature = 0.0f32;
    let mut fut_braking = 0.0f32;
    let mut fut_lat_angle = 0.0f32;
    let f0 = cue.future_offsets_xz[0];
    let f1 = cue.future_offsets_xz[1];
    let f2 = cue.future_offsets_xz[2];
    if f0[0].is_finite() && f0[1].is_finite() && f2[0].is_finite() && f2[1].is_finite() {
        let to_loc = |o: [f32; 2]| -> [f32; 2] { [o[0] * cy - o[1] * sy, o[0] * sy + o[1] * cy] };
        let l0 = to_loc(f0);
        let l2 = to_loc(f2);
        let d0 = l0[0].hypot(l0[1]);
        let d2 = l2[0].hypot(l2[1]);
        if d0 > 0.04 && d2 > 0.12 {
            let a0 = l0[0].atan2(l0[1]);
            let a2 = l2[0].atan2(l2[1]);
            fut_curvature = wrap_angle(a2 - a0) / 0.40;
            fut_lat_angle = a0.clamp(-0.55, 0.55);
        }
        if f1[0].is_finite() && f1[1].is_finite() && speed > 0.65 {
            let l1 = to_loc(f1);
            let seg_late = (l2[0] - l1[0]).hypot(l2[1] - l1[1]) / 0.20;
            let decel_ratio = ((speed - seg_late) / speed.max(0.5)).clamp(0.0, 1.0);
            fut_braking = smoothstep(0.25, 0.85, decel_ratio);
        }
    }

    let cue_hunch = finite_or(cue.posture_hunch, 0.0).clamp(0.0, 1.0);
    let cue_tension = finite_or(cue.tension, 0.0).clamp(0.0, 1.0);
    let cue_startle = finite_or(cue.startle, 0.0).clamp(0.0, 1.0);
    let cue_sidestep = finite_or(cue.sidestep_bias, 0.0).clamp(-1.0, 1.0);

    let want_hunch = cue_hunch
        .max(if reaction == NpcReactionKind::RainShelter && held_prop != HeldPropKind::Umbrella { 0.72 } else { 0.0 })
        .clamp(0.0, 1.0);
    let want_tension = cue_tension
        .max(match reaction {
            NpcReactionKind::WarySidestep | NpcReactionKind::CrossStreetAvoid => 0.38,
            NpcReactionKind::VerbalSnap | NpcReactionKind::ConfrontOrFlee => 0.68,
            _ => 0.0,
        })
        .clamp(0.0, 1.0);

    state.hunch += (want_hunch - state.hunch) * exp_alpha(dt, 0.22);
    state.tension += (want_tension - state.tension) * exp_alpha(dt, 0.18);
    state.sidestep += (cue_sidestep - state.sidestep) * exp_alpha(dt, 0.16);

    if cue_startle > state.prev_startle + 0.08 {
        let kick = (cue_startle - state.prev_startle).clamp(0.0, 1.0);
        state.recoil_vel = (state.recoil_vel + kick * 3.6).clamp(-4.0, 4.2);
    }
    state.prev_startle = cue_startle;
    track_spring_f32(&mut state.recoil, &mut state.recoil_vel, cue_startle, 0.19, dt);
    state.recoil = state.recoil.clamp(0.0, 1.05);

    // Smooth staged umbrella deploy (0.35 s) & grocery-bag/briefcase pendulum carry.
    let want_umbrella = held_prop == HeldPropKind::Umbrella;
    if want_umbrella {
        state.umbrella_progress = (state.umbrella_progress + dt / 0.35).min(1.0);
    } else {
        state.umbrella_progress = (state.umbrella_progress - dt / 0.30).max(0.0);
    }
    let umbrella_w = smoothstep(0.0, 1.0, state.umbrella_progress);

    let want_bag_carry = if matches!(held_prop, HeldPropKind::GroceryBag | HeldPropKind::Briefcase)
        && umbrella_w < 0.2
    {
        1.0
    } else {
        0.0
    };
    state.bag_carry_w += (want_bag_carry - state.bag_carry_w) * exp_alpha(dt, 0.14);

    // Update damped pendulum swing lag in body-local space for carried bags/briefcases.
    let accel_wx = ((state.vel_xz[0] - state.prev_vel_xz[0]) / dt).clamp(-8.0, 8.0);
    let accel_wz = ((state.vel_xz[1] - state.prev_vel_xz[1]) / dt).clamp(-8.0, 8.0);
    let accel_lx = accel_wx * cy - accel_wz * sy;
    let accel_lz = accel_wx * sy + accel_wz * cy;
    // Outward centrifugal swing during turns + inertial lag opposite acceleration (never inward into thigh!).
    let want_bag_swing = Vec3::new(
        (-accel_lx * 0.012 - state.yaw_rate.abs() * 0.014).clamp(-0.06, 0.015),
        0.0,
        (-accel_lz * 0.014 + state.yaw_rate * 0.014).clamp(-0.065, 0.065),
    );
    track_spring_vec3(&mut state.prop_swing, &mut state.prop_swing_vel, want_bag_swing, 0.18, dt);

    // Smooth reaction upper-body blend weights.
    let free_right = matches!(held_prop, HeldPropKind::None | HeldPropKind::Phone);
    let greet_hand_free = !matches!(held_prop, HeldPropKind::ShoppingCart | HeldPropKind::Umbrella);
    let want_rain_shield = if (reaction == NpcReactionKind::RainShelter || state.hunch > 0.55)
        && held_prop == HeldPropKind::None
    {
        state.hunch.max(0.72).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let want_film = if reaction == NpcReactionKind::PauseInspectOrFilm && free_right { 1.0 } else { 0.0 };
    // Earlier warm greet initiation during face-to-face approach: begin raising a friendly
    // greeting gesture as soon as a warmly-disposed citizen enters `BriefNod` approach (`alert_weight > 0.38`),
    // rather than waiting until passing abreast!
    let rich_valence = inp.rich.map_or(0.0, |r| finite_or(r.valence, 0.0));
    let rich_smile = inp.rich.map_or(0.0, |r| finite_or(r.expression.smile, 0.0));
    let rich_anger = inp.rich.map_or(0.0, |r| finite_or(r.anger, 0.0));
    let rich_stress = inp.rich.map_or(0.0, |r| finite_or(r.stress, 0.0));
    let rich_arousal = inp.rich.map_or(0.0, |r| finite_or(r.arousal, 0.0));
    let alert_w = finite_or(cue.alert_weight, 0.0).clamp(0.0, 1.0);
    // Compute greeted/alert target body-local bearing so friendly `WarmGreet` waves decay
    // smoothly once the speaker walks past or turns away from the greeted actor (S3 polish).
    let alert_local_yaw: Option<f32> = inp.rich.and_then(|r| {
        let raw_tgt = if finite_or(r.behavior.alert_weight, 0.0) > 0.02
            && r.behavior.alert_target[0].is_finite()
            && r.behavior.alert_target[2].is_finite()
        {
            Some(r.behavior.alert_target)
        } else if finite_or(r.look_at_weight, 0.0) > 0.02
            && r.look_at[0].is_finite()
            && r.look_at[2].is_finite()
        {
            Some(r.look_at)
        } else {
            None
        }?;
        let tx = inp.region_origin[0] as f32 + raw_tgt[0];
        let tz = inp.region_origin[1] as f32 + raw_tgt[2];
        let dw = Vec3::new(tx - world_pos.x, 0.0, tz - world_pos.z);
        if dw.length_squared() < 0.0225 {
            return None;
        }
        let loc = world_rot_inv * dw;
        Some(finite_or(loc.x.atan2(loc.z), 0.0))
    });
    let greet_front_gate = match alert_local_yaw {
        Some(byaw) => 1.0 - smoothstep(65.0_f32.to_radians(), 108.0_f32.to_radians(), byaw.abs()),
        None => 1.0,
    };
    let warm_friendly = (rich_valence > 0.06 || rich_smile > 0.32) && rich_anger < 0.20;
    let early_warm_approach = matches!(reaction, NpcReactionKind::BriefNod | NpcReactionKind::None)
        && warm_friendly
        && alert_w > 0.14;
    let raw_want_greet = if !greet_hand_free {
        0.0
    } else if reaction == NpcReactionKind::WarmGreet || social_state == SocialState::Greeting {
        1.0
    } else if early_warm_approach {
        smoothstep(0.14, 0.42, alert_w) * 0.92
    } else {
        0.0
    };
    let want_greet = raw_want_greet * greet_front_gate;
    let want_snap = if reaction == NpcReactionKind::VerbalSnap && held_prop == HeldPropKind::None { 1.0 } else { 0.0 };
    let is_panic_flee = social_state == SocialState::PanicFlee
        || (reaction == NpcReactionKind::ConfrontOrFlee && speed > 1.85);
    let want_confront = if (social_state == SocialState::ConfrontThief
        || (reaction == NpcReactionKind::ConfrontOrFlee && !is_panic_flee))
        && held_prop == HeldPropKind::None
    {
        1.0
    } else {
        0.0
    };
    let want_flee = if is_panic_flee { 1.0 } else { 0.0 };

    state.rain_shield_w += (want_rain_shield - state.rain_shield_w) * exp_alpha(dt, 0.22);
    state.film_w += (want_film - state.film_w) * exp_alpha(dt, 0.22);
    let greet_tau = if want_greet > state.greet_w {
        0.13
    } else if greet_front_gate < 0.35 {
        0.13
    } else {
        0.24
    };
    state.greet_w += (want_greet - state.greet_w) * exp_alpha(dt, greet_tau);
    state.snap_w += (want_snap - state.snap_w) * exp_alpha(dt, 0.22);
    state.confront_w += (want_confront - state.confront_w) * exp_alpha(dt, 0.22);
    state.flee_w += (want_flee - state.flee_w) * exp_alpha(dt, 0.20);

    // Smooth conversational speech-gesture & active-listener weights + standing-hold weight-shift.
    let cue_speaking = if cue.is_speaking { 0.72 } else { 0.0 };
    let cue_emph = finite_or(cue.speaking_emphasis, 0.0).clamp(0.0, 1.0);
    let cue_listen_nod = finite_or(cue.listening_nod, 0.0).clamp(0.0, 1.0);
    let cue_has_partner = cue.conversation_partner_pos.iter().all(|v| v.is_finite());
    // The dialogue turn supersedes ambient talk poses, including a stale
    // ChatTalk state on a resident who has just become the listener.
    let rich_speaking = inp.rich.filter(|_| !cue_has_partner).map_or(0.0, |r| {
        if matches!(r.social_state, SocialState::ChatTalk | SocialState::ArgueTalk | SocialState::Laugh) {
            finite_or(r.expression.speaking, 0.0).max(0.55)
        } else {
            finite_or(r.expression.speaking, 0.0)
        }
    });
    let eff_speak_energy = finite_or(inp.speaking_energy, 0.0)
        .max(rich_speaking)
        .max(cue_speaking)
        .clamp(0.0, 1.0);
    let explicit_emph = finite_or(inp.speaking_emphasis, 0.0).max(cue_emph).clamp(0.0, 1.0);
    let eff_speak_emph = if explicit_emph > 0.01 {
        explicit_emph
    } else if eff_speak_energy > 0.12 {
        // Organic prosodic stress envelope fallback when audio stream is not attached.
        let p = (time_s as f32 * 2.7 + hash01(inp.citizen_key, 0xC071) * std::f32::consts::TAU).sin();
        (eff_speak_energy * (0.45 + 0.55 * p.max(0.0))).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cue_listen = if cue_listen_nod > 0.02 || (!cue.is_speaking && cue_has_partner) {
        0.88
    } else {
        0.0
    };
    let eff_listen = finite_or(inp.listening_engagement, 0.0)
        .max(cue_listen)
        .max(if matches!(social_state, SocialState::ChatListen | SocialState::ArgueListen) { 0.85 } else { 0.0 })
        .clamp(0.0, 1.0);
    let want_conv_speak = if eff_speak_energy > 0.08 && speed < 1.8 && state.recoil < 0.35 {
        eff_speak_energy
    } else {
        0.0
    };
    let want_conv_listen = if eff_listen > 0.05 && want_conv_speak < 0.15 && state.recoil < 0.30 {
        eff_listen
    } else {
        0.0
    };
    state.conv_speak_w += (want_conv_speak - state.conv_speak_w) * exp_alpha(dt, 0.20);
    track_spring_f32(&mut state.conv_stress, &mut state.conv_stress_vel, eff_speak_emph, 0.12, dt);
    state.conv_stress = state.conv_stress.clamp(0.0, 1.1);
    state.conv_listen_w += (want_conv_listen - state.conv_listen_w) * exp_alpha(dt, 0.24);

    let want_stand_hold = if !inp.is_seated && !inp.in_car_transfer && speed < 0.18 { 1.0 } else { 0.0 };
    state.stand_hold_w += (want_stand_hold - state.stand_hold_w) * exp_alpha(dt, 0.45);
    let shift_seed = hash01(inp.citizen_key, 0x57A1) * std::f32::consts::TAU;
    let raw_shift = ((time_s as f32 * 0.22 * std::f32::consts::TAU + shift_seed).sin() * 0.65
        + (time_s as f32 * 0.13 * std::f32::consts::TAU + shift_seed * 1.7).cos() * 0.35)
        * 0.015
        * state.stand_hold_w;
    state.weight_shift_x += (raw_shift - state.weight_shift_x) * exp_alpha(dt, 0.22);

    if state.nod_timer >= 0.0 {
        state.nod_timer += dt;
        if state.nod_timer > 0.65 {
            state.nod_timer = -1.0;
        }
    }
    if state.sky_glance_timer >= 0.0 {
        state.sky_glance_timer += dt;
        if state.sky_glance_timer > 0.42 {
            state.sky_glance_timer = -1.0;
        }
    }

    // ------------------------------------------------------------------ 3. Orientation Warping, Turn Banking & Braking
    if !inp.is_seated && !inp.in_car_transfer {
        let want_move_ang = if speed > 0.30 && local_vz > -0.25 {
            let vel_ang = local_vx.atan2(local_vz.max(0.15)).clamp(-0.52, 0.52);
            (vel_ang * 0.65 + fut_lat_angle * 0.35).clamp(-0.55, 0.55)
        } else {
            0.0
        };
        state.move_angle += (want_move_ang - state.move_angle) * exp_alpha(dt, 0.12);

        if matched_stance.is_none() && state.move_angle.abs() > 0.015 {
            let lower_yaw = state.move_angle * 0.65;
            pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(lower_yaw));
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_y(-lower_yaw * 0.25));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(-lower_yaw * 0.35));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(-lower_yaw * 0.40));
        }

        // Trajectory curvature + sharp-turn lateral banking + softened anticipatory sidestep bank.
        let speed_gate = (speed / 0.85).clamp(0.25, 1.0);
        let eff_turn_rate = state.yaw_rate * 0.70 + fut_curvature * 0.30;
        let centripetal_bank = -(speed.max(0.7) * eff_turn_rate / 9.81 * 0.56 * speed_gate);
        let sidestep_bank = state.sidestep * 0.10;
        let want_bank = (centripetal_bank + sidestep_bank).clamp(-0.17, 0.17);
        track_spring_f32(&mut state.bank_rad, &mut state.bank_vel, want_bank, 0.16, dt);

        // Stop-matching braking lean-back + startle recoil pitch + panic flee forward lean.
        let want_brake = (-0.10 * fut_braking - 0.095 * state.recoil + 0.13 * state.flee_w).clamp(-0.16, 0.16);
        track_spring_f32(&mut state.brake_pitch, &mut state.brake_vel, want_brake, 0.16, dt);

        // Sidestep lateral pelvis shift (+right => -X) + relaxed standing weight-shift sway + recoil brace.
        let pel_shift = Vec3::new(
            -0.052 * state.sidestep + state.weight_shift_x,
            -0.016 * fut_braking - 0.016 * state.recoil.min(1.0),
            -0.036 * state.recoil.min(1.0),
        );
        if pel_shift.length_squared() > 1e-8 {
            for p in &mut pose.pos {
                *p += pel_shift;
            }
        }

        // Hip/shoulder counter-twist during sharp turns + sidestep profile narrowing + standing weight-shift roll.
        let turn_counter_yaw = (-state.yaw_rate * 0.045).clamp(-0.18, 0.18);
        let sidestep_profile_yaw = state.sidestep * 0.15 + turn_counter_yaw;
        let sway_roll = -state.weight_shift_x * 1.45;
        let total_roll = state.bank_rad + sway_roll;
        if total_roll.abs() > 1e-4 || state.brake_pitch.abs() > 1e-4 || sidestep_profile_yaw.abs() > 1e-4 {
            for &(joint, w) in &[(J_SPINE, 0.25f32), (J_SPINE1, 0.35), (J_SPINE2, 0.40)] {
                let q = safe_quat(
                    Quat::from_rotation_z(total_roll * w)
                        * Quat::from_rotation_x(state.brake_pitch * w)
                        * Quat::from_rotation_y(sidestep_profile_yaw * w),
                );
                pose.rotate_subtree(joint, q);
            }
            let q_stab = safe_quat(
                Quat::from_rotation_z(-total_roll * 0.60)
                    * Quat::from_rotation_x(-state.brake_pitch * 0.55),
            );
            pose.rotate_subtree(J_NECK, q_stab);
        }
    }

    // ------------------------------------------------------------------ 4. Composable Posture, Gesture & Prop Layers
    let mut action_fx = ActionPoseEffects::default();
    if !inp.is_seated && !inp.in_car_transfer {
        let phase_seed = hash01(inp.citizen_key, 0xA11E) * std::f32::consts::TAU;

        // 4a. Rain / fatigue forward hunch + anatomical turtle shoulders (with humerus counter-adduction!).
        if state.hunch > 1e-3 {
            let h_pitch = state.hunch * 0.32;
            for &(joint, w) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                pose.rotate_subtree(joint, Quat::from_rotation_x(h_pitch * w));
            }
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-h_pitch * 0.70));
            let shrug = state.hunch * 0.048;
            pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(shrug));
            pose.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-shrug * 0.85));
            pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-shrug));
            pose.rotate_subtree(J_R_UARM, Quat::from_rotation_z(shrug * 0.85));
        }

        // 4b. Guarded raised shoulders + tightened tucked arm carriage (counter-adducted so shoulders NEVER flare!).
        let guard_shrug = (state.tension * 0.055 + state.recoil.min(1.0) * 0.055).min(0.075);
        if guard_shrug > 1e-3 {
            pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(guard_shrug));
            pose.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-guard_shrug * 0.88));
            pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-guard_shrug));
            pose.rotate_subtree(J_R_UARM, Quat::from_rotation_z(guard_shrug * 0.88));
        }
        if state.tension > 0.05
            && held_prop == HeldPropKind::None
            && state.film_w < 0.2
            && state.greet_w < 0.2
            && state.snap_w < 0.2
            && state.confront_w < 0.2
        {
            let mut guarded = pose.clone();
            let pel = guarded.pos[J_PELVIS];
            // Natural lowered tension carriage (slight asymmetric hand readiness near hip/rib height,
            // never stiff symmetric 90-deg "tray-holding" elbows).
            let tight_l = Vec3::new(0.21, pel.y - 0.11, 0.08);
            let tight_r = Vec3::new(-0.20, pel.y - 0.15, 0.06);
            // Strictly downward-inward elbow poles prevent any outward shoulder flare!
            solve_two_bone_ik(&mut guarded, J_L_UARM, J_L_FARM, J_L_HAND, tight_l, Vec3::new(0.08, -0.92, -0.38));
            solve_two_bone_ik(&mut guarded, J_R_UARM, J_R_FARM, J_R_HAND, tight_r, Vec3::new(-0.08, -0.92, -0.38));
            let mut mask = [0.0f32; LIVE_POSE_JOINTS];
            let tw = (state.tension * 0.28).clamp(0.0, 0.30);
            for k in J_L_UARM..=J_L_HAND {
                mask[k] = tw;
            }
            for k in J_R_UARM..=J_R_HAND {
                mask[k] = tw;
            }
            pose.blend_masked(&guarded, bind, &mask, 0.0);
        }

        // 4c. Startle defensive forearm guard (elbows tucked tightly to ribs — zero chicken-wing flare).
        if state.recoil > 0.08 && held_prop == HeldPropKind::None {
            let mut flinch = pose.clone();
            let chest = flinch.pos[J_SPINE2];
            let fl = Vec3::new(0.17, chest.y - 0.13, 0.22);
            let fr = Vec3::new(-0.17, chest.y - 0.15, 0.20);
            solve_two_bone_ik(&mut flinch, J_L_UARM, J_L_FARM, J_L_HAND, fl, Vec3::new(0.08, -0.93, -0.35));
            solve_two_bone_ik(&mut flinch, J_R_UARM, J_R_FARM, J_R_HAND, fr, Vec3::new(-0.08, -0.93, -0.35));
            orient_hand_frame(&mut flinch, false, Vec3::new(-0.15, 0.85, 0.50), Vec3::new(0.0, -0.35, 0.94));
            orient_hand_frame(&mut flinch, true, Vec3::new(0.15, 0.85, 0.50), Vec3::new(0.0, -0.35, 0.94));
            let rw = (state.recoil * 0.55).clamp(0.0, 0.58);
            let mut mask = [0.0f32; LIVE_POSE_JOINTS];
            for k in J_L_UARM..=J_L_HAND {
                mask[k] = rw;
            }
            for k in J_R_UARM..=J_R_HAND {
                mask[k] = rw;
            }
            pose.blend_masked(&flinch, bind, &mask, 0.0);
        }

        // 4d. Outward-cleared grocery bag / briefcase carry with damped turn pendulum (+8 cm clear of right thigh!).
        if state.bag_carry_w > 0.02 {
            let mut carry = pose.clone();
            let pel = carry.pos[J_PELVIS];
            let r_thigh_x = carry.pos[J_R_THIGH].x;
            // Keep carried hand strictly <= -0.315 m (8+ cm lateral clearance outside right thigh!).
            let hand_x = (r_thigh_x - 0.245 + state.prop_swing.x).min(-0.315);
            let tgt = Vec3::new(hand_x, pel.y - 0.06, 0.06 + state.prop_swing.z);
            solve_two_bone_ik(&mut carry, J_R_UARM, J_R_FARM, J_R_HAND, tgt, Vec3::new(-0.36, -0.45, -0.82));
            orient_hand_frame(&mut carry, true, Vec3::new(0.04, -0.99, 0.08), Vec3::new(0.99, 0.0, -0.05));
            let mut mask = mask_right_arm();
            for m in &mut mask {
                *m *= state.bag_carry_w;
            }
            pose.blend_masked(&carry, bind, &mask, 0.0);
        }

        // 4e. Staged 0.35 s Umbrella deploy & elevated grip (+20 cm canopy clearance above head!).
        if umbrella_w > 0.01 {
            let mut umb = pose.clone();
            let head = umb.pos[J_HEAD];
            let chest = umb.pos[J_SPINE2];
            // Two-stage trajectory: lift out from hip/chest -> raise overhead to clear head & gaze arrows cleanly!
            let mid_y = chest.y + 0.08;
            let high_y = head.y + 0.10;
            let cur_y = mid_y + (high_y - mid_y) * umbrella_w;
            let tgt = Vec3::new(-0.24, cur_y, head.z + 0.19);
            solve_two_bone_ik(&mut umb, J_R_UARM, J_R_FARM, J_R_HAND, tgt, Vec3::new(-0.55, -0.72, -0.42));
            orient_hand_frame(&mut umb, true, Vec3::new(0.22, 0.05, 0.97), Vec3::new(0.97, 0.0, -0.22));
            let mut mask = mask_right_arm();
            for m in &mut mask {
                *m *= umbrella_w;
            }
            pose.blend_masked(&umb, bind, &mask, 0.0);
        }

        // 4f. Rain protective forearm/collar brow shield (umbrella-less walkers only).
        if state.rain_shield_w > 0.02 && state.film_w < 0.3 && umbrella_w < 0.2 {
            let mut shield = pose.clone();
            let head = shield.pos[J_HEAD];
            let tgt = Vec3::new(-0.13, head.y + 0.05, head.z + 0.17);
            solve_two_bone_ik(&mut shield, J_R_UARM, J_R_FARM, J_R_HAND, tgt, Vec3::new(-0.55, -0.42, 0.45));
            orient_hand_frame(&mut shield, true, Vec3::new(0.70, 0.45, 0.55), Vec3::new(0.25, -0.80, -0.55));
            let mut mask = mask_right_arm();
            let w = (state.rain_shield_w * (1.0 - state.film_w) * (1.0 - umbrella_w)).clamp(0.0, 1.0);
            for m in &mut mask {
                *m *= w;
            }
            pose.blend_masked(&shield, bind, &mask, 0.0);
        }

        // 4g. Upper-body phone-hold / filming stance (`PauseInspectOrFilm`, composable while walking!).
        if state.film_w > 0.02 {
            let mut film = pose.clone();
            let head = film.pos[J_HEAD];
            let sway = (time_s as f32 * 1.4 + phase_seed).sin() * 0.012;
            let tgt_r = Vec3::new(-0.10 + sway, head.y - 0.06, head.z + 0.35);
            solve_two_bone_ik(&mut film, J_R_UARM, J_R_FARM, J_R_HAND, tgt_r, Vec3::new(-0.48, -0.78, -0.38));
            orient_hand_frame(&mut film, true, Vec3::new(0.55, 0.55, 0.62), Vec3::new(0.25, 0.55, -0.79));
            let mut mask = mask_right_arm();
            // When standing still filming, bring left hand up lightly to steady the phone.
            if speed < 0.30 && held_prop == HeldPropKind::Phone {
                let tgt_l = Vec3::new(0.04 + sway, head.y - 0.11, head.z + 0.33);
                solve_two_bone_ik(&mut film, J_L_UARM, J_L_FARM, J_L_HAND, tgt_l, Vec3::new(0.45, -0.78, -0.42));
                for k in J_L_UARM..=J_L_HAND {
                    mask[k] = 0.72;
                }
            }
            for m in &mut mask {
                *m *= state.film_w;
            }
            pose.blend_masked(&film, bind, &mask, 0.0);
        }

        // 4h. Warm greeting wave (`WarmGreet` & early warm approach — uses right arm when free,
        //     or free left arm when right hand carries a coffee cup/briefcase/bag/phone!).
        if state.greet_w > 0.02 {
            let mut greet = pose.clone();
            let head = greet.pos[J_HEAD];
            let wave = (time_s as f32 * 6.2 + phase_seed).sin();
            let use_left = !matches!(held_prop, HeldPropKind::None | HeldPropKind::ShoppingBasket);
            let mut mask = if use_left {
                let tgt_l = Vec3::new(0.27 - wave * 0.060, head.y - 0.02 + wave.abs() * 0.024, head.z + 0.22);
                solve_two_bone_ik(&mut greet, J_L_UARM, J_L_FARM, J_L_HAND, tgt_l, Vec3::new(0.58, -0.68, -0.40));
                orient_hand_frame(&mut greet, false, Vec3::new(0.15 - wave * 0.22, 0.96, 0.15), Vec3::new(-0.10, -0.15, 0.98));
                mask_left_arm()
            } else {
                let tgt_r = Vec3::new(-0.27 + wave * 0.060, head.y - 0.02 + wave.abs() * 0.024, head.z + 0.22);
                solve_two_bone_ik(&mut greet, J_R_UARM, J_R_FARM, J_R_HAND, tgt_r, Vec3::new(-0.58, -0.68, -0.40));
                orient_hand_frame(&mut greet, true, Vec3::new(-0.15 + wave * 0.22, 0.96, 0.15), Vec3::new(0.10, -0.15, 0.98));
                mask_right_arm()
            };
            for m in &mut mask {
                *m *= state.greet_w;
            }
            pose.blend_masked(&greet, bind, &mask, 0.0);
        }

        // 4i. Animated irritated verbal snap (`VerbalSnap` — continuous rhythmic speech gesture cadence, never frozen!).
        if state.snap_w > 0.02 {
            let mut snap = pose.clone();
            let chest = snap.pos[J_SPINE2];
            let p1 = time_s as f32 * 5.2 + phase_seed;
            let beat = 0.5 + 0.5 * p1.sin();
            let sweep = (p1 * 0.55).cos();
            let tgt_r = Vec3::new(
                -0.21 - 0.05 * sweep,
                chest.y - 0.03 + 0.11 * beat,
                chest.z + 0.27 + 0.11 * beat,
            );
            solve_two_bone_ik(&mut snap, J_R_UARM, J_R_FARM, J_R_HAND, tgt_r, Vec3::new(-0.42, -0.76, -0.48));
            let tgt_l = Vec3::new(
                0.20 + 0.03 * sweep,
                chest.y - 0.12 + 0.05 * (1.0 - beat),
                chest.z + 0.18 + 0.05 * beat,
            );
            solve_two_bone_ik(&mut snap, J_L_UARM, J_L_FARM, J_L_HAND, tgt_l, Vec3::new(0.32, -0.80, -0.50));
            let mut mask = mask_right_arm();
            for k in J_L_UARM..=J_L_HAND {
                mask[k] = 0.55;
            }
            for m in &mut mask {
                *m *= state.snap_w;
            }
            pose.blend_masked(&snap, bind, &mask, 0.0);
            pose.rotate_subtree(
                J_SPINE2,
                safe_quat(
                    Quat::from_rotation_x((0.05 + 0.04 * beat) * state.snap_w)
                        * Quat::from_rotation_y((0.06 * sweep) * state.snap_w),
                ),
            );
        }

        // 4j. Assertive Confrontation stance (`ConfrontThief` / stationary `ConfrontOrFlee`: animated warning point!).
        if state.confront_w > 0.02 {
            let mut conf = pose.clone();
            let chest = conf.pos[J_SPINE2];
            let p1 = time_s as f32 * 4.4 + phase_seed;
            let jab = 0.5 + 0.5 * p1.sin();
            let tl = Vec3::new(0.23, chest.y - 0.10 + 0.03 * (1.0 - jab), chest.z + 0.24);
            let tr = Vec3::new(-0.18, chest.y + 0.04 + 0.05 * jab, chest.z + 0.34 + 0.09 * jab);
            solve_two_bone_ik(&mut conf, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.36, -0.78, -0.50));
            solve_two_bone_ik(&mut conf, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.42, -0.74, -0.52));
            conf.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.08 + 0.03 * jab));
            let mut mask = mask_upper_body();
            mask[J_NECK] = 0.0;
            mask[J_HEAD] = 0.0;
            mask[J_JAW] = 0.0;
            mask[J_LEYE] = 0.0;
            mask[J_REYE] = 0.0;
            for m in &mut mask {
                *m *= state.confront_w;
            }
            pose.blend_masked(&conf, bind, &mask, 0.0);
        }

        // 4k. Speech-synchronized conversational upper-body gestures (open-palm beat,
        //     point/illustrate, shrug on exasperation, emphatic chop when arguing — strictly
        //     additive, anatomically bounded, per-citizen amplitude/cadence asymmetric `0.72x..1.25x`,
        //     and guaranteed clear of torso & held props!).
        let override_busy = state
            .film_w
            .max(state.greet_w)
            .max(state.rain_shield_w)
            .max(state.snap_w)
            .max(state.confront_w)
            .max(state.recoil * 1.15)
            .max(state.action_blend);
        let conv_eff = (state.conv_speak_w * (1.0 - override_busy)).clamp(0.0, 1.0);
        if conv_eff > 0.02 {
            let free_r = matches!(held_prop, HeldPropKind::None | HeldPropKind::ShoppingBasket)
                && umbrella_w < 0.08
                && state.bag_carry_w < 0.08;
            let free_l = !matches!(held_prop, HeldPropKind::ShoppingBasket | HeldPropKind::ShoppingCart);
            if free_r || free_l {
                let mut conv = pose.clone();
                let chest = conv.pos[J_SPINE2];
                let head = conv.pos[J_HEAD];
                let pel = conv.pos[J_PELVIS];
                let (g_amp, g_cad) = conversational_gesture_profile(
                    inp.citizen_key,
                    inp.personality_sociability,
                    rich_arousal,
                );
                let amp_norm = ((g_amp - 0.72) / (1.25 - 0.72)).clamp(0.0, 1.0);
                // Per-citizen height & reach individuality so two dialogue partners never hit
                // identical resting-to-peak gesture spans (`0.72x..1.25x`).
                let base_y_bias = (g_amp - 1.0) * 0.11;
                let base_z_bias = (g_amp - 1.0) * 0.06;
                let mask_amp = 0.76 + 0.24 * amp_norm;
                let beat = state.conv_stress.clamp(0.0, 1.0);
                let phrase_idx = ((time_s * (0.42 * g_cad as f64)).floor() as u64).wrapping_add(inp.citizen_key);
                let sweep = (time_s as f32 * (2.1 * g_cad) + phase_seed).sin();
                let alt = (time_s as f32 * (3.1 * g_cad) + phase_seed * 1.3).cos();

                // Select natural conversational gesture family from emotion & phrase cadence:
                // 0 = open-palm beat, 1 = point/illustrate, 2 = exasperated shrug, 3 = emphatic chop.
                let style = if rich_anger > 0.42 || social_state == SocialState::ArgueTalk {
                    3u8
                } else if (rich_stress > 0.36 || rich_valence < -0.18) && (phrase_idx % 2 == 0) {
                    2u8
                } else if hash01(phrase_idx, 0x6E57) > 0.56 {
                    1u8
                } else {
                    0u8
                };

                let clamp_hand = |p: Vec3, is_right: bool| -> Vec3 {
                    let min_x = if is_right { -0.38 } else { 0.16 };
                    let max_x = if is_right { -0.16 } else { 0.38 };
                    Vec3::new(
                        p.x.clamp(min_x, max_x),
                        p.y.clamp(pel.y + 0.04, head.y - 0.08),
                        p.z.clamp(chest.z + 0.17, chest.z + 0.40),
                    )
                };

                let mut mask = [0.0f32; LIVE_POSE_JOINTS];
                match style {
                    3 => {
                        // Emphatic chop when arguing (vertical downward-forward beat + torso lean).
                        if free_r {
                            let tr = clamp_hand(
                                Vec3::new(
                                    -0.20 - 0.03 * g_amp * sweep,
                                    chest.y - 0.09 + base_y_bias + 0.11 * g_amp * beat,
                                    chest.z + 0.25 + base_z_bias + 0.09 * g_amp * beat,
                                ),
                                true,
                            );
                            solve_two_bone_ik(&mut conv, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.34, -0.82, -0.46));
                            orient_hand_frame(&mut conv, true, Vec3::new(0.06, -0.25 + 0.40 * beat, 0.92), Vec3::new(0.96, 0.18, -0.10));
                            for k in J_R_CLAV..=J_R_HAND {
                                mask[k] = 0.82 * mask_amp;
                            }
                        }
                        if free_l {
                            let tl = clamp_hand(
                                Vec3::new(
                                    0.21 + 0.02 * g_amp * sweep,
                                    chest.y - 0.15 + base_y_bias * 0.7 + 0.05 * g_amp * beat,
                                    chest.z + 0.20 + base_z_bias * 0.7 + 0.04 * g_amp * beat,
                                ),
                                false,
                            );
                            solve_two_bone_ik(&mut conv, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.30, -0.84, -0.44));
                            for k in J_L_CLAV..=J_L_HAND {
                                mask[k] = 0.58 * mask_amp;
                            }
                        }
                        conv.rotate_subtree(J_SPINE2, Quat::from_rotation_x(0.045 * g_amp * beat * conv_eff));
                    }
                    2 => {
                        // Exasperated shrug: both forearms open modestly palms-up + soft counter-adducted clav lift.
                        let lift = 0.026 * g_amp * (0.35 + 0.65 * beat);
                        if free_r {
                            let tr = clamp_hand(
                                Vec3::new(
                                    -0.27 - 0.04 * g_amp * beat,
                                    chest.y - 0.13 + base_y_bias + 0.06 * g_amp * beat,
                                    chest.z + 0.20 + base_z_bias + 0.04 * g_amp * beat,
                                ),
                                true,
                            );
                            solve_two_bone_ik(&mut conv, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.26, -0.86, -0.42));
                            orient_hand_frame(&mut conv, true, Vec3::new(-0.35, 0.25, 0.90), Vec3::new(0.18, 0.94, -0.28));
                            for k in J_R_CLAV..=J_R_HAND {
                                mask[k] = 0.78 * mask_amp;
                            }
                        }
                        if free_l {
                            let tl = clamp_hand(
                                Vec3::new(
                                    0.27 + 0.04 * g_amp * beat,
                                    chest.y - 0.13 + base_y_bias + 0.06 * g_amp * beat,
                                    chest.z + 0.20 + base_z_bias + 0.04 * g_amp * beat,
                                ),
                                false,
                            );
                            solve_two_bone_ik(&mut conv, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.26, -0.86, -0.42));
                            orient_hand_frame(&mut conv, false, Vec3::new(0.35, 0.25, 0.90), Vec3::new(-0.18, 0.94, -0.28));
                            for k in J_L_CLAV..=J_L_HAND {
                                mask[k] = 0.78 * mask_amp;
                            }
                        }
                        pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(lift * conv_eff));
                        pose.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-lift * 0.85 * conv_eff));
                        pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-lift * conv_eff));
                        pose.rotate_subtree(J_R_UARM, Quat::from_rotation_z(lift * 0.85 * conv_eff));
                    }
                    1 => {
                        // Point / illustrate: dominant hand arcs forward-laterally, off-hand supports gently.
                        if free_r {
                            let tr = clamp_hand(
                                Vec3::new(
                                    -0.19 - 0.06 * g_amp * sweep,
                                    chest.y - 0.02 + base_y_bias + 0.09 * g_amp * beat,
                                    chest.z + 0.27 + base_z_bias + 0.08 * g_amp * beat,
                                ),
                                true,
                            );
                            solve_two_bone_ik(&mut conv, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.34, -0.82, -0.46));
                            orient_hand_frame(&mut conv, true, Vec3::new(-0.12 * sweep, 0.28, 0.95), Vec3::new(0.84, 0.45, -0.22));
                            for k in J_R_CLAV..=J_R_HAND {
                                mask[k] = 0.84 * mask_amp;
                            }
                        }
                        if free_l {
                            let tl = clamp_hand(
                                Vec3::new(
                                    0.22 + 0.02 * g_amp * alt,
                                    chest.y - 0.11 + base_y_bias * 0.7 + 0.05 * g_amp * beat,
                                    chest.z + 0.20 + base_z_bias * 0.7 + 0.04 * g_amp * beat,
                                ),
                                false,
                            );
                            solve_two_bone_ik(&mut conv, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.24, -0.86, -0.45));
                            for k in J_L_CLAV..=J_L_HAND {
                                mask[k] = (if free_r { 0.50 } else { 0.82 }) * mask_amp;
                            }
                        }
                    }
                    _ => {
                        // Warm open-palm conversational beat (asymmetric natural timing).
                        if free_r {
                            let tr = clamp_hand(
                                Vec3::new(
                                    -0.22 - 0.04 * g_amp * sweep,
                                    chest.y - 0.07 + base_y_bias + 0.09 * g_amp * beat,
                                    chest.z + 0.23 + base_z_bias + 0.07 * g_amp * beat,
                                ),
                                true,
                            );
                            solve_two_bone_ik(&mut conv, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.28, -0.85, -0.44));
                            orient_hand_frame(&mut conv, true, Vec3::new(-0.18, 0.18 + 0.16 * beat, 0.94), Vec3::new(0.45, 0.82, -0.35));
                            for k in J_R_CLAV..=J_R_HAND {
                                mask[k] = 0.80 * mask_amp;
                            }
                        }
                        if free_l {
                            let l_beat = (0.35 + 0.65 * (0.5 + 0.5 * alt)) * beat;
                            let tl = clamp_hand(
                                Vec3::new(
                                    0.22 + 0.03 * g_amp * sweep,
                                    chest.y - 0.09 + base_y_bias * 0.75 + 0.08 * g_amp * l_beat,
                                    chest.z + 0.21 + base_z_bias * 0.75 + 0.06 * g_amp * l_beat,
                                ),
                                false,
                            );
                            solve_two_bone_ik(&mut conv, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.28, -0.85, -0.44));
                            orient_hand_frame(&mut conv, false, Vec3::new(0.18, 0.18 + 0.16 * l_beat, 0.94), Vec3::new(-0.45, 0.82, -0.35));
                            for k in J_L_CLAV..=J_L_HAND {
                                mask[k] = 0.72 * mask_amp;
                            }
                        }
                    }
                }
                for m in &mut mask {
                    *m *= conv_eff;
                }
                pose.blend_masked(&conv, bind, &mask, 0.0);
                // Subtle engaged torso emphasis on vocal stress peaks.
                pose.rotate_subtree(
                    J_SPINE2,
                    safe_quat(
                        Quat::from_rotation_x(0.024 * g_amp * beat * conv_eff)
                            * Quat::from_rotation_y(0.032 * g_amp * sweep * conv_eff),
                    ),
                );
            }
        }

        // 4l. Active listener attentive micro-torso lean (counter-leveled at neck).
        if state.conv_listen_w > 0.02 && state.hunch < 0.25 && state.action_blend < 0.3 {
            let lean = 0.045 * state.conv_listen_w * (1.0 - state.action_blend);
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(lean * 0.45));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x(lean * 0.55));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-lean * 0.72));
        }

        // 4m. Opt-in Living-City Physical Action Choreography Layer (`ActionChoreography`).
        if state.action_blend > 1e-3 && state.active_action.is_active() {
            action_fx = apply_action_choreography(
                &mut pose,
                bind,
                state.active_action,
                state.action_blend,
                state.action_pelvis_off,
                inp.citizen_key,
                time_s,
                alert_local_yaw,
            );
            let want_pel = action_fx.want_pelvis_off * state.action_blend;
            state.action_pelvis_off += (want_pel - state.action_pelvis_off) * exp_alpha(dt, 0.075);
        } else if state.action_pelvis_off.length_squared() > 1e-8 {
            state.action_pelvis_off += (Vec3::ZERO - state.action_pelvis_off) * exp_alpha(dt, 0.09);
            if state.action_pelvis_off.length_squared() < 1e-8 {
                state.action_pelvis_off = Vec3::ZERO;
            } else {
                for p in &mut pose.pos {
                    *p += state.action_pelvis_off;
                }
            }
        }
    }

    // ------------------------------------------------------------------ 5. Unified Breathing & Exertion Layer
    let speed_exert = smoothstep(1.5, 4.5, speed) * 0.85;
    let rich_exert = inp.rich.map_or(0.0, |r| {
        finite_or(r.behavior.exertion, 0.0)
            .max(finite_or(r.behavior.sweat_exertion, 0.0) * 0.75)
            .max(finite_or(r.stress, 0.0) * 0.55)
            .max(finite_or(r.arousal, 0.0) * 0.45)
    });
    let want_exert = speed_exert.max(rich_exert).max(state.flee_w * 0.85).clamp(0.0, 1.0);
    let ex_tau = if want_exert > state.exertion { 0.35 } else { 1.40 };
    state.exertion += (want_exert - state.exertion) * exp_alpha(dt, ex_tau);

    let calm_hz = 0.25 + hash01(inp.citizen_key, 0xB8E4) * 0.025;
    let breath_hz = (calm_hz + (0.68 - calm_hz) * state.exertion).clamp(0.25, 0.68);
    state.breath_phase = (state.breath_phase + dt * breath_hz * std::f32::consts::TAU).rem_euclid(std::f32::consts::TAU);
    let breath_inhale = ((0.5 + 0.5 * state.breath_phase.sin()).powf(1.35)
        + action_fx.breath_inhale_boost * 0.72)
        .clamp(0.0, 1.35);

    let sternum_off = Vec3::new(0.0, 0.0, 0.13);
    let sternum_y_before = (pose.pos[J_SPINE2] + pose.dq[J_SPINE2] * sternum_off).y;
    let breath_scale = 1.0 + 1.85 * state.exertion + 0.45 * action_fx.breath_inhale_boost;
    let s1_pitch = -0.0085 * breath_scale * breath_inhale;
    let s2_pitch = -0.0155 * breath_scale * breath_inhale;
    let clav_lift = 0.013 * breath_scale * breath_inhale;
    let head_counter = -(s1_pitch + s2_pitch) * 0.82;

    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(s1_pitch));
    pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x(s2_pitch));
    pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(clav_lift));
    pose.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-clav_lift * 0.75));
    pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-clav_lift));
    pose.rotate_subtree(J_R_UARM, Quat::from_rotation_z(clav_lift * 0.75));
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(head_counter));

    let sternum_y_after = (pose.pos[J_SPINE2] + pose.dq[J_SPINE2] * sternum_off).y;
    let breath_chest_lift_mm = finite_or((sternum_y_after - sternum_y_before) * scale * 1000.0, 0.0).max(0.0);

    // ------------------------------------------------------------------ 6. Eyes -> Head -> Shoulders Anticipation Chain
    // Compensate stored body-local gaze angles for body world yaw rotation so turning 180 deg
    // never wraps eyes and head in opposite directions!
    if !was_first_frame && dyaw.abs() > 1e-5 {
        state.shoulder_yaw = wrap_angle(state.shoulder_yaw - dyaw * 0.30).clamp(-MAX_SHOULDER_YAW_RAD, MAX_SHOULDER_YAW_RAD);
        let h_rel = wrap_angle(state.head_body_yaw - dyaw * 0.45 - state.shoulder_yaw)
            .clamp(-MAX_HEAD_REL_YAW_RAD, MAX_HEAD_REL_YAW_RAD);
        state.head_body_yaw = state.shoulder_yaw + h_rel;
        let e_rel = wrap_angle(state.eye_body_yaw - dyaw * 0.55 - state.head_body_yaw)
            .clamp(-MAX_EYE_REL_YAW_RAD, MAX_EYE_REL_YAW_RAD);
        state.eye_body_yaw = state.head_body_yaw + e_rel;
    }

    let mut want_total_yaw = 0.0f32;
    let mut want_total_pitch = 0.0f32;
    let mut target_side_hint: Option<f32> = None;

    let partner = inp.conversation_partner_world.filter(|v| v.is_finite()).or_else(|| {
        let p = cue.conversation_partner_pos;
        p.iter().all(|v| v.is_finite()).then(|| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))
    });
    state.gaze_world = None;
    let mut target_world_chosen: Option<(Vec3, f32)> = None;
    if let Some(rich) = inp.rich {
        let aw = finite_or(rich.behavior.alert_weight, 0.0);
        let lw = finite_or(rich.look_at_weight, 0.0);
        let use_alert = aw > 0.02
            && rich.behavior.alert_target[0].is_finite()
            && rich.behavior.alert_target[2].is_finite();
        let use_look = lw > 0.02
            && rich.look_at[0].is_finite()
            && rich.look_at[2].is_finite();
        let chosen = if use_alert {
            Some((rich.behavior.alert_target, aw))
        } else if use_look {
            Some((rich.look_at, lw))
        } else {
            None
        };
        if !use_alert && rich.interaction.is_some()
            && (cue.is_speaking || inp.speaking_energy > 0.02 || inp.listening_engagement > 0.02)
        {
            target_world_chosen = partner.map(|p| (p, 0.92));
        }
        if !use_alert && target_world_chosen.is_none() && let Some(point) = rich.interaction.and_then(|p| p.look_at) {
            let gaze = crate::pose_pool::world_point(inp.region_origin, point);
            if gaze.is_finite() {
                target_world_chosen = Some((gaze, 0.90));
            }
        }
        if target_world_chosen.is_none() && let Some((raw_tgt, raw_w)) = chosen {
            let tx = inp.region_origin[0] as f32 + raw_tgt[0];
            let tz = inp.region_origin[1] as f32 + raw_tgt[2];
            let ty = if raw_tgt[1].is_finite() {
                // Interaction alerts carry the world eye height of the observer.
                // An ordinary outdoor look-at is an offset above the feet.
                if rich.interior_y.is_finite() || (use_alert && rich.interaction.is_some()) {
                    raw_tgt[1]
                } else {
                    world_pos.y + raw_tgt[1]
                }
            } else {
                world_pos.y + 1.62 * scale
            };
            target_world_chosen = Some((Vec3::new(tx, ty, tz), raw_w));
        }
    }
    if target_world_chosen.is_none() {
        target_world_chosen = partner.map(|p| (p, 0.92));
    }
    if let Some((world_tgt, raw_w)) = target_world_chosen {
        let eye_mid_body = 0.5 * (pose.pos[J_LEYE] + pose.pos[J_REYE]);
        let mut eye_mid_world = world_pos + world_rot * (eye_mid_body * scale);
        // The contact pass seats the actor after the anticipatory gaze
        // solve. Aim from the expected eye height so the neck follows the
        // same target as the eyes on the finished pose.
        if let Some(seat) = inp.rich.and_then(|r| r.interaction).and_then(|p| p.seat)
            && seat.weight.is_finite() && seat.weight > 0. && seat.yaw.is_finite()
        {
            let chair = crate::pose_pool::world_point(inp.region_origin, seat.point);
            if chair.distance(world_pos) < 1.6 * scale {
                let hip = chair.y + crate::pose_pool::hip_clearance(bind, scale);
                let pelvis = world_pos + world_rot * (pose.pos[J_PELVIS] * scale);
                eye_mid_world.y += (hip - pelvis.y) * seat.weight.min(1.);
            }
        }
        state.gaze_world = Some(world_tgt);
        let delta_w = world_tgt - eye_mid_world;
        if delta_w.is_finite() && delta_w.length_squared() > 1e-4 {
            let to_tgt_body = world_rot_inv * delta_w;
            let raw_yaw = finite_or(to_tgt_body.x.atan2(to_tgt_body.z), 0.0);
            let horiz = to_tgt_body.x.hypot(to_tgt_body.z).max(0.05);
            let raw_pitch = finite_or(to_tgt_body.y.atan2(horiz), 0.0);
            target_side_hint = Some(if raw_yaw >= 0.0 { 1.0 } else { -1.0 });
            let w = raw_w.clamp(0.0, 1.0);
            let max_total = MAX_SHOULDER_YAW_RAD + MAX_HEAD_REL_YAW_RAD + MAX_EYE_REL_YAW_RAD;
            if raw_yaw.abs() <= 2.35 {
                want_total_yaw = (raw_yaw * w).clamp(-max_total, max_total);
                want_total_pitch = (raw_pitch * w).clamp(-0.42, 0.38);
            } else if inp.rich.is_some_and(|r| finite_or(r.behavior.glance_back, 0.0) > 0.1) {
                let side = if raw_yaw >= 0.0 { 1.0 } else { -1.0 };
                want_total_yaw = side * (1.85 * w).min(max_total);
                want_total_pitch = (raw_pitch * 0.5 * w).clamp(-0.30, 0.25);
            }
        }
    }

    // Periodic unmistakable over-the-shoulder glance-back checks while tailed (`glance_back > 0.1`).
    let gb = finite_or(cue.glance_back, 0.0).clamp(0.0, 1.0);
    let mut glance_pulse = 0.0f32;
    if gb > 0.10 {
        if !state.glance_active {
            state.glance_active = true;
            state.glance_timer = 0.0;
        } else {
            state.glance_timer += dt;
        }
        // ~1.95 s cycle with crisp ~1.0 s over-shoulder look-back window + subtle peripheral alertness.
        let period = 1.85 + hash01(inp.citizen_key, 0x61A7) * 0.30;
        let u = (state.glance_timer % period) / period;
        glance_pulse = if u < 0.10 {
            smoothstep(0.0, 0.10, u)
        } else if u < 0.48 {
            1.0
        } else if u < 0.62 {
            1.0 - smoothstep(0.48, 0.62, u)
        } else {
            0.0
        };
        let side = target_side_hint.unwrap_or_else(|| {
            if hash01(inp.citizen_key, 0x61A9) < 0.5 { 1.0 } else { -1.0 }
        });
        let peripheral = if gb > 0.45 { 0.28 * gb } else { 0.0 };
        let glance_yaw = side * ((1.92 * gb * glance_pulse).max(peripheral));
        if glance_yaw.abs() > want_total_yaw.abs() {
            want_total_yaw = glance_yaw;
        }
    } else {
        state.glance_active = false;
        state.glance_timer = 0.0;
    }

    // BriefNod downward chin pulse + Active-Listener rhythmic nods + Rain-onset sky-glance micro-beat.
    let nod_pitch_rad = if state.nod_timer >= 0.0 {
        let u = (state.nod_timer / 0.55).clamp(0.0, 1.0);
        -(u * std::f32::consts::PI).sin().powf(1.4) * 0.22
    } else {
        0.0
    };
    let listen_nod_rad = if state.conv_listen_w > 0.04 && state.recoil < 0.20 {
        let explicit_nod = finite_or(inp.listening_nod, 0.0)
            .max(finite_or(cue.listening_nod, 0.0))
            .clamp(0.0, 1.0);
        let nod_period = 1.65 + hash01(inp.citizen_key, 0x1157) * 0.60;
        let nod_t = (time_s as f32 + hash01(inp.citizen_key, 0x1158) * nod_period) % nod_period;
        // Crisp 0.50 s natural affirmative nod pulse (or subtle double-nod).
        let auto_nod = if nod_t < 0.52 {
            let u = nod_t / 0.52;
            (u * std::f32::consts::PI).sin().powf(1.3)
        } else if nod_t < 0.86 && hash01(inp.citizen_key, 0x1159) > 0.45 {
            let u = (nod_t - 0.52) / 0.34;
            0.55 * (u * std::f32::consts::PI).sin().powf(1.3)
        } else {
            0.0
        };
        // A zero from the dialogue director is intentional during a pause
        // or a confrontation. Only ambient listeners need the free-running nod.
        let pulse = if cue_has_partner || want_conv_listen == 0.0 || social_state == SocialState::ArgueListen {
            explicit_nod
        } else {
            explicit_nod.max(auto_nod)
        };
        let mag = pulse * state.conv_listen_w;
        -0.145 * mag
    } else {
        0.0
    };
    let speak_head_beat_rad = if state.conv_speak_w > 0.05 && state.recoil < 0.20 {
        // Subtle head accent on vocal stress peaks during spoken conversation.
        -0.052 * state.conv_stress.clamp(0.0, 1.0) * state.conv_speak_w
    } else {
        0.0
    };
    let sky_pitch_rad = if state.sky_glance_timer >= 0.0 {
        let u = (state.sky_glance_timer / 0.38).clamp(0.0, 1.0);
        (u * std::f32::consts::PI).sin().powf(1.2) * 0.32
    } else {
        0.0
    };

    // Strict 3-tier parent-relative anticipation hierarchy:
    //   Shoulders: tau = 0.36 s, clamped strictly to [-28 deg, +28 deg]
    //   Head/Neck: tau = 0.18 s, clamped strictly to [-68 deg, +68 deg] relative to shoulders
    //   Eyes:      tau = 0.055 s, clamped strictly to [-34 deg, +34 deg] relative to head!
    let shoulder_share = 0.27 + 0.08 * glance_pulse;
    let ht_damp = action_fx.head_turn_damp.clamp(0.15, 1.0);
    let want_shoulder_yaw = (want_total_yaw * shoulder_share * ht_damp).clamp(-MAX_SHOULDER_YAW_RAD, MAX_SHOULDER_YAW_RAD);
    let want_head_rel = ((want_total_yaw * 0.85 * ht_damp) - want_shoulder_yaw).clamp(-MAX_HEAD_REL_YAW_RAD, MAX_HEAD_REL_YAW_RAD);
    let want_head_body_yaw = want_shoulder_yaw + want_head_rel;
    let want_head_body_pitch = (want_total_pitch * 0.78
        + nod_pitch_rad
        + listen_nod_rad
        + speak_head_beat_rad
        + sky_pitch_rad
        + action_fx.head_pitch_add_rad)
        .clamp(-0.42, 0.42);
    let want_eye_body_yaw = (want_total_yaw + action_fx.covert_eye_yaw_add).clamp(
        -(MAX_SHOULDER_YAW_RAD + MAX_HEAD_REL_YAW_RAD + MAX_EYE_REL_YAW_RAD),
        MAX_SHOULDER_YAW_RAD + MAX_HEAD_REL_YAW_RAD + MAX_EYE_REL_YAW_RAD,
    );
    let want_eye_body_pitch = (want_total_pitch
        + nod_pitch_rad * 0.5
        + listen_nod_rad * 0.25
        + sky_pitch_rad * 1.15
        + action_fx.head_pitch_add_rad * 0.75
        + action_fx.covert_eye_pitch_add)
        .clamp(-0.48, 0.50);

    // 1. Shoulders follow slowest (tau = 0.36 s)
    let sh_step = wrap_angle(want_shoulder_yaw - state.shoulder_yaw) * exp_alpha(dt, TAU_SHOULDER_S);
    state.shoulder_yaw = (state.shoulder_yaw + sh_step).clamp(-MAX_SHOULDER_YAW_RAD, MAX_SHOULDER_YAW_RAD);

    // 2. Head/Neck tracks mid-speed (tau = 0.18 s), strictly clamped within ±68 deg of shoulders!
    let head_step = wrap_angle(want_head_body_yaw - state.head_body_yaw) * exp_alpha(dt, TAU_HEAD_S);
    let head_rel_yaw = wrap_angle((state.head_body_yaw + head_step) - state.shoulder_yaw)
        .clamp(-MAX_HEAD_REL_YAW_RAD, MAX_HEAD_REL_YAW_RAD);
    state.head_body_yaw = state.shoulder_yaw + head_rel_yaw;
    state.head_body_pitch += (want_head_body_pitch - state.head_body_pitch) * exp_alpha(dt, TAU_HEAD_S);
    state.head_body_pitch = state.head_body_pitch.clamp(-0.42, 0.42);

    // 3. Eyes snap fastest (tau = 0.055 s), strictly clamped within ±34 deg of current head!
    let eye_step_yaw = (wrap_angle(want_eye_body_yaw - state.eye_body_yaw) * exp_alpha(dt, TAU_EYE_S))
        .clamp(-MAX_EYE_RATE_RAD_S * dt, MAX_EYE_RATE_RAD_S * dt);
    let eye_in_head_yaw = wrap_angle((state.eye_body_yaw + eye_step_yaw) - state.head_body_yaw)
        .clamp(-MAX_EYE_REL_YAW_RAD, MAX_EYE_REL_YAW_RAD);
    state.eye_body_yaw = state.head_body_yaw + eye_in_head_yaw;

    let eye_step_pitch = ((want_eye_body_pitch - state.eye_body_pitch) * exp_alpha(dt, TAU_EYE_S))
        .clamp(-MAX_EYE_RATE_RAD_S * dt, MAX_EYE_RATE_RAD_S * dt);
    let eye_in_head_pitch = ((state.eye_body_pitch + eye_step_pitch) - state.head_body_pitch)
        .clamp(-MAX_EYE_REL_PITCH_RAD, MAX_EYE_REL_PITCH_RAD);
    state.eye_body_pitch = state.head_body_pitch + eye_in_head_pitch;

    // Apply upper-spine shoulder turn.
    if state.shoulder_yaw.abs() > 1e-4 {
        pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(state.shoulder_yaw * 0.40));
        pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(state.shoulder_yaw * 0.60));
    }
    // Apply neck + head turn relative to shoulders with physiological SCM counter-roll.
    let head_rel_pitch = state.head_body_pitch;
    if head_rel_yaw.abs() > 1e-4 || head_rel_pitch.abs() > 1e-4 {
        let scm_roll = -head_rel_yaw * 0.065;
        let q_neck = safe_quat(
            Quat::from_rotation_y(head_rel_yaw * 0.38)
                * Quat::from_rotation_x(-head_rel_pitch * 0.38)
                * Quat::from_rotation_z(scm_roll),
        );
        let q_head = safe_quat(
            Quat::from_rotation_y(head_rel_yaw * 0.62)
                * Quat::from_rotation_x(-head_rel_pitch * 0.62)
                * Quat::from_rotation_z(-scm_roll * 0.55),
        );
        pose.rotate_subtree(J_NECK, q_neck);
        pose.rotate_subtree(J_HEAD, q_head);
    }
    // Apply VOR eye rotation directly onto `J_LEYE` / `J_REYE` in exact post-IK head-local axes.
    if eye_in_head_yaw.abs() > 1e-4 || eye_in_head_pitch.abs() > 1e-4 {
        let q_h = safe_quat(pose.dq[J_HEAD]);
        let q_h_inv = q_h.inverse();
        let q_eye_loc = safe_quat(
            Quat::from_rotation_y(eye_in_head_yaw) * Quat::from_rotation_x(-eye_in_head_pitch),
        );
        let q_eye_world = safe_quat(q_h * q_eye_loc * q_h_inv);
        pose.rotate_subtree(J_LEYE, q_eye_world);
        pose.rotate_subtree(J_REYE, q_eye_world);
    }

    // Realized body-relative yaws guaranteed strictly inside anatomical parent-relative bounds!
    let realized_shoulder_yaw = state.shoulder_yaw;
    let realized_head_yaw = state.head_body_yaw;
    let realized_eye_yaw = state.eye_body_yaw;

    // ------------------------------------------------------------------ 6b. Finalize Pelvis & Upper-Body Slew BEFORE Foot-Lock IK
    // Clamping pelvis + upper body (0..J_L_THIGH) BEFORE leg IK ensures the legs solve against the
    // exact final pelvis orientation (never pulling planted feet off their world anchors afterward!).
    enforce_anatomical_joint_limits(&mut pose);
    sanitize_pose_finite(&mut pose, bind);
    if !was_first_frame {
        let mut upper_loc = pose_to_local_quats(&pose);
        let max_upper_rad = MAX_UPPER_SLEW_DEG_S.to_radians() * dt;
        let mut upper_slewed = false;
        for k in 0..J_L_THIGH {
            let prev_q = safe_quat(state.prev_final_loc[k]);
            let cur_q = safe_quat(upper_loc[k]);
            let d = safe_quat(prev_q.inverse() * cur_q);
            let ang = 2.0 * d.w.abs().min(1.0).acos();
            if ang > max_upper_rad && ang > 1e-5 {
                upper_loc[k] = safe_slerp(prev_q, cur_q, max_upper_rad / ang);
                upper_slewed = true;
            }
        }
        if upper_slewed {
            pose = pose_from_local_quats(pose.pos[J_PELVIS], &upper_loc, bind);
            sanitize_pose_finite(&mut pose, bind);
        }
    }

    // ------------------------------------------------------------------ 7. World-Space Stance Foot-Lock & Slope/Curb IK
    let mut l_contact = false;
    let mut r_contact = false;
    let mut just_touched_down = [false; 2];
    let mut planted_slide_cm = 0.0f32;
    let mut ground_err_cm = 0.0f32;
    let mut resident_soles = None;
    let mut shoe_rotations = [Quat::IDENTITY; 2];
    let mut swing_clearance = [0.; 2];
    let mut near_floor_support = [None; 2];

    let sample_ground = |wx: f64, wz: f64| -> f32 {
        if inp.flat_interior || !wx.is_finite() || !wz.is_finite() {
            world_pos.y
        } else {
            let g = ground_fn(wx, wz) as f32;
            if g.is_finite() { g } else { world_pos.y }
        }
    };

    if !inp.is_seated && !inp.in_car_transfer {
        let intrinsic_lift = [
            (pose.pos[J_L_FOOT].y - bind[J_L_FOOT][1]).max(0.0),
            (pose.pos[J_R_FOOT].y - bind[J_R_FOOT][1]).max(0.0),
        ];
        // A later grounding pass can own the legs. Only refine the soles
        // when this pass actually computed the ankle and swing targets.
        resident_soles = requested_soles;

        let curb_glide_dy = ((state.smooth_ground_y - world_pos.y) / scale).clamp(-0.22, 0.22);
        if curb_glide_dy.abs() > 1e-4 {
            for p in &mut pose.pos {
                p.y += curb_glide_dy;
            }
        }

        let leg_defs = [
            (J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE, 1.0f32),
            (J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE, -1.0f32),
        ];

        // A normal capped turn can exceed 0.35 rad between samples below
        // 16 Hz. Keep its support foot; a cut still drops the old anchors.
        let walking_turn = inp.rich.is_some_and(|r| r.interaction.is_some())
            && dyaw.abs() <= crate::feed::WALKER_TURN_RATE * dt + 1e-5;
        let root_snap = (world_pos - state.last_world_pos).length() > 0.30 * scale
            || root_yaw_snap
            || (dyaw.abs() > 0.35 && !walking_turn);
        let sharp_pivot = state.yaw_rate.abs() > 1.5;
        let standing = speed < 0.14;
        if sharp_pivot && standing {
            state.pivot_step_toggle = ((time_s * 3.0).floor() as usize) & 1;
        }

        let was_stance = [
            state.feet[0].phase == NpcFootPhase::Stance,
            state.feet[1].phase == NpcFootPhase::Stance,
        ];
        let mut anim_feet_w = [Vec3::ZERO; 2];
        let mut target_local = [pose.pos[J_L_FOOT], pose.pos[J_R_FOOT]];
        let mut ground_normals_local = [Vec3::Y; 2];
        let mut active_contacts = [false; 2];

        for (idx, &(thigh, calf, foot, _toe, _side_sign)) in leg_defs.iter().enumerate() {
            let mut anim_foot = pose.pos[foot];
            let lift = intrinsic_lift[idx];
            let is_action_step_foot = action_fx.step_foot_idx == Some(idx);

            if is_action_step_foot {
                anim_foot += action_fx.step_foot_offset;
            } else if lift > 0.025 && state.sidestep.abs() > 0.05 {
                let swing_w = smoothstep(0.025, 0.075, lift);
                anim_foot.x += -0.075 * state.sidestep * swing_w;
            }

            let anim_foot_w = world_pos + world_rot * (anim_foot * scale);
            anim_feet_w[idx] = anim_foot_w;

            let want_stance = if is_action_step_foot {
                false
            } else if standing {
                if sharp_pivot {
                    idx != state.pivot_step_toggle
                } else {
                    true
                }
            } else if let Some(stance) = matched_stance {
                stance[idx]
            } else if state.feet[idx].phase == NpcFootPhase::Stance {
                lift < 0.015
            } else {
                lift < 0.0055
            };

            let st = &mut state.feet[idx];
            if !want_stance {
                st.released_until_swing = false;
            }
            if standing && !sharp_pivot && st.lock_weight < 0.05 {
                st.released_until_swing = false;
            }
            let allow_enter_stance = want_stance && !st.released_until_swing && st.lock_weight < 0.15;
            match (st.phase, want_stance) {
                (NpcFootPhase::Swing, true) if allow_enter_stance => {
                    st.phase = NpcFootPhase::Stance;
                    st.anchor_xz = [anim_foot_w.x, anim_foot_w.z];
                    st.touchdown_xz = [anim_foot_w.x, anim_foot_w.z];
                    st.lock_weight = 1.0;
                    st.stance_time = 0.0;
                    just_touched_down[idx] = true;
                }
                (NpcFootPhase::Stance, true) => {
                    st.stance_time += dt;
                    just_touched_down[idx] = st.awaiting_floor;
                }
                (NpcFootPhase::Stance, false) => {
                    st.phase = NpcFootPhase::Swing;
                }
                _ => {}
            }

            if st.phase == NpcFootPhase::Stance {
                let drift = (st.anchor_xz[0] - anim_foot_w.x).hypot(st.anchor_xz[1] - anim_foot_w.z);
                let max_drift = if action_fx.seated_rest {
                    0.55 * scale
                } else if sharp_pivot {
                    0.18 * scale
                } else if speed > 3.2 {
                    0.24 * scale
                } else {
                    0.30 * scale
                };
                let hip_w = world_pos + world_rot * (pose.pos[thigh] * scale);
                let l1 = (pose.pos[calf] - pose.pos[thigh]).length() * scale;
                let l2 = (pose.pos[foot] - pose.pos[calf]).length() * scale;
                let hip_horiz = (st.anchor_xz[0] - hip_w.x).hypot(st.anchor_xz[1] - hip_w.z);
                let max_hip_horiz = if action_fx.seated_rest {
                    (l1 + l2) * 0.78
                } else {
                    (l1 + l2) * 0.50
                };
                if root_snap {
                    // Abrupt root position or heading snap in the sim: lift out of stance for this frame
                    // so the pre-snap world anchor is never dragged across the body while planted.
                    st.phase = NpcFootPhase::Swing;
                    st.lock_weight = 0.0;
                    st.released_until_swing = false;
                } else if drift > max_drift || hip_horiz > max_hip_horiz {
                    st.phase = NpcFootPhase::Swing;
                    st.released_until_swing = true;
                }
            }
        }

        // When BOTH feet are planted during a brisk body turn or sudden shove acceleration, release
        // the trailing foot into a quick stepping pivot so one planted foot stays locked cleanly
        // (zero differential double-support drag) instead of twisting both glued shoes at once!
        if state.feet[0].phase == NpcFootPhase::Stance
            && state.feet[1].phase == NpcFootPhase::Stance
            && (dyaw.abs() > 0.032
                || state.yaw_rate.abs() > 0.95
                || (speed > 0.20 && (state.yaw_rate.abs() > 0.55 || state.recoil > 0.12)))
        {
            let d0 = (state.feet[0].anchor_xz[0] - anim_feet_w[0].x)
                .hypot(state.feet[0].anchor_xz[1] - anim_feet_w[0].z)
                + intrinsic_lift[0];
            let d1 = (state.feet[1].anchor_xz[0] - anim_feet_w[1].x)
                .hypot(state.feet[1].anchor_xz[1] - anim_feet_w[1].z)
                + intrinsic_lift[1];
            let release_idx = if d0 >= d1 { 0 } else { 1 };
            state.feet[release_idx].phase = NpcFootPhase::Swing;
            state.feet[release_idx].released_until_swing = true;
        }

        // Continuous grounded ball-of-foot pivot guarantee: when grounded and not sprinting
        // (`speed < 2.6 m/s`), never allow a double-unplanted mid-turn gap (`l_contact || r_contact`!)
        // while keeping both feet strictly inside physical leg reach and near ground height.
        if speed < 2.6
            && matched_stance.is_none()
            && !root_snap
            && state.feet[0].phase == NpcFootPhase::Swing
            && state.feet[1].phase == NpcFootPhase::Swing
        {
            let within_reach = |idx: usize| -> bool {
                let (thigh, calf, foot, _, _) = leg_defs[idx];
                let hip_w = world_pos + world_rot * (pose.pos[thigh] * scale);
                let l1 = (pose.pos[calf] - pose.pos[thigh]).length() * scale;
                let l2 = (pose.pos[foot] - pose.pos[calf]).length() * scale;
                let hip_horiz = (state.feet[idx].anchor_xz[0] - hip_w.x)
                    .hypot(state.feet[idx].anchor_xz[1] - hip_w.z);
                hip_horiz <= (l1 + l2) * 0.52
            };
            let candidate = if was_stance[0] && !was_stance[1] {
                if intrinsic_lift[1] <= 0.015 {
                    Some(1)
                } else if within_reach(0) {
                    Some(0)
                } else if intrinsic_lift[1] <= 0.022 {
                    Some(1)
                } else {
                    None
                }
            } else if was_stance[1] && !was_stance[0] {
                if intrinsic_lift[0] <= 0.015 {
                    Some(0)
                } else if within_reach(1) {
                    Some(1)
                } else if intrinsic_lift[0] <= 0.022 {
                    Some(0)
                } else {
                    None
                }
            } else {
                let lower = if intrinsic_lift[0] <= intrinsic_lift[1] { 0 } else { 1 };
                (intrinsic_lift[lower] <= 0.022).then_some(lower)
            };
            if let Some(pivot_idx) = candidate {
                let st = &mut state.feet[pivot_idx];
                st.phase = NpcFootPhase::Stance;
                st.lock_weight = 1.0;
                st.released_until_swing = false;
                if !was_stance[pivot_idx] {
                    let aw = anim_feet_w[pivot_idx];
                    st.anchor_xz = [aw.x, aw.z];
                    st.touchdown_xz = [aw.x, aw.z];
                    st.stance_time = 0.0;
                    just_touched_down[pivot_idx] = true;
                }
            }
        }

        for (idx, &(_thigh, _calf, foot, toe, _side_sign)) in leg_defs.iter().enumerate() {
            let bind_ankle_y = bind[foot][1];
            let anim_foot_w = anim_feet_w[idx];
            let st = &mut state.feet[idx];

            if st.phase == NpcFootPhase::Stance {
                st.lock_weight = 1.0;
                st.slope_weight += (0.85 - st.slope_weight) * exp_alpha(dt, 0.080);
                active_contacts[idx] = true;
            } else {
                let is_step_foot = action_fx.step_foot_idx == Some(idx);
                let (tau_l, release_rate) = if is_step_foot { (0.050, 8.7) } else { (0.095, 5.1) };
                // An elapsed-time bound preserves the 60 Hz feel and prevents
                // a swing from dragging its old anchor for ten slow frames.
                let max_dw = release_rate * dt;
                let al = exp_alpha(dt, tau_l);
                let step_dw = ((0.0 - st.lock_weight) * al).clamp(-max_dw, max_dw);
                st.lock_weight = (st.lock_weight + step_dw).clamp(0.0, 1.0);
                st.slope_weight += (0.0 - st.slope_weight) * exp_alpha(dt, 0.080);
                active_contacts[idx] = false;
            }

            let mut lock_x = anim_foot_w.x + (st.anchor_xz[0] - anim_foot_w.x) * st.lock_weight;
            let mut lock_z = anim_foot_w.z + (st.anchor_xz[1] - anim_foot_w.z) * st.lock_weight;
            let mut travel_weight = 1.;
            if (just_touched_down[idx] || !active_contacts[idx]) && resident_soles.is_some()
                && let (Some(prev), Some(points)) = (st.last_ankle, st.last_tread)
            {
                // Take weight off the shoe before moving it. A low-rate
                // sample can skip the original heel-rise section completely.
                let heights = points.map(|p| p.y - sample_ground(f64::from(p.x), f64::from(p.z)));
                let mark = usize::from(heights[1] < heights[0]);
                let height = heights[mark];
                if !root_snap && height <= 0.015 {
                    near_floor_support[idx] = Some((mark, points[mark]));
                }
                travel_weight = smoothstep(0.004, 0.045, height);
                let travel = (lock_x - prev.x).hypot(lock_z - prev.z) / dt;
                if !active_contacts[idx] {
                    swing_clearance[idx] = smoothstep(0.10, 0.85, travel) * 0.055 * scale;
                }
                lock_x = prev.x + (lock_x - prev.x) * travel_weight;
                lock_z = prev.z + (lock_z - prev.z) * travel_weight;
            }
            let gy = sample_ground(lock_x as f64, lock_z as f64);

            let look_gy = if !active_contacts[idx] && !inp.flat_interior && speed > 0.25 {
                let g1 = sample_ground((lock_x + forward_w.x * 0.22) as f64, (lock_z + forward_w.z * 0.22) as f64);
                let g2 = sample_ground((lock_x + forward_w.x * 0.42) as f64, (lock_z + forward_w.z * 0.42) as f64);
                gy.max(g1).max(g2)
            } else {
                gy
            };
            st.swing_floor_y += (look_gy - st.swing_floor_y) * exp_alpha(dt, 0.055);

            let ground_ankle_y = gy + bind_ankle_y * scale;
            let world_ankle_y = if active_contacts[idx] {
                st.swing_floor_y = gy;
                ground_ankle_y
            } else {
                let raw_y = anim_foot_w.y;
                let min_clear_y = st.swing_floor_y.max(gy) + bind_ankle_y * scale;
                let swing_y = raw_y.max(min_clear_y);
                // Smoothly release vertical height off the ground via `lock_weight` so toe-off
                // never creates a 1-frame 1.5 cm vertical step discontinuity in leg IK!
                let released = swing_y + (ground_ankle_y - swing_y) * st.lock_weight;
                if (resident_soles.is_some() || matched_stance.is_some()) && let Some(last) = st.last_ankle {
                    // A released foot must clear the floor as it travels.
                    // Drive clearance by actual horizontal travel, including
                    // a stepping pivot, rather than the nominal body speed.
                    let travel = (lock_x - last.x).hypot(lock_z - last.z) / dt;
                    let lift = smoothstep(0.25, 1.65, travel) * 0.052 * scale;
                    released.max(min_clear_y + lift)
                } else {
                    released
                }
            };

            let world_tgt = Vec3::new(lock_x, world_ankle_y, lock_z);
            target_local[idx] = world_rot_inv * ((world_tgt - world_pos) / scale);

            if st.slope_weight > 0.01 && !inp.flat_interior {
                let foot_to_toe = pose.pos[toe] - pose.pos[foot];
                let fwd_f = (world_rot * Vec3::new(foot_to_toe.x, 0.0, foot_to_toe.z)).normalize_or(forward_w);
                let lat_f = Vec3::Y.cross(fwd_f).normalize_or(Vec3::X);
                let gy_t = sample_ground((lock_x + fwd_f.x * 0.14) as f64, (lock_z + fwd_f.z * 0.14) as f64);
                let gy_l = sample_ground((lock_x + lat_f.x * 0.07) as f64, (lock_z + lat_f.z * 0.07) as f64);
                let vf = Vec3::new(fwd_f.x * 0.14, (gy_t - gy).clamp(-0.08, 0.08), fwd_f.z * 0.14);
                let vl = Vec3::new(lat_f.x * 0.07, (gy_l - gy).clamp(-0.04, 0.04), lat_f.z * 0.07);
                let mut nw = vf.cross(vl).normalize_or(Vec3::Y);
                if nw.y < 0.0 {
                    nw = -nw;
                }
                let n_loc = (world_rot_inv * nw).normalize_or(Vec3::Y);
                let max_sin = 28.0f32.to_radians().sin();
                let h = n_loc.x.hypot(n_loc.z);
                ground_normals_local[idx] = if h > max_sin {
                    let k = max_sin / h;
                    Vec3::new(n_loc.x * k, (1.0 - max_sin * max_sin).sqrt(), n_loc.z * k)
                } else {
                    n_loc
                };
            }
            if let Some(soles) = resident_soles {
                // The incoming pose often rolls the ankle far past vertical
                // during push-off. Work in world space so turning the body
                // cannot rotate a planted shoe, including through a slow stop.
                let facing = world_rot * pose.dq[foot] * Vec3::Z;
                let angle = facing.x.atan2(facing.z);
                let previous = st.tread_yaw.unwrap_or(angle);
                let heading = if !active_contacts[idx] || just_touched_down[idx] {
                    previous + wrap_angle(angle - previous) * travel_weight
                } else {
                    previous
                };
                st.tread_yaw = Some(heading);
                let up = world_rot * ground_normals_local[idx];
                let flat = safe_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(heading);
                let pitch = if active_contacts[idx] {
                    0.
                } else {
                    (-facing.y).clamp(-1., 1.).asin().clamp(-0.20, 0.26) * (0.25 + 0.75 * travel_weight)
                };
                let q = flat * Quat::from_rotation_x(pitch);
                shoe_rotations[idx] = world_rot_inv * q;

                // With a shared foot/toe rotation the entire tread is rigid,
                // regardless of the forefoot vertex weights. Target the lower
                // material point instead of the nominal bind ankle height.
                let offset = soles[idx].map(|(point, _)| {
                    q * (point - Vec3::from(bind[foot])) * scale
                });
                let support = offset.into_iter().map(|p| {
                    sample_ground(f64::from(lock_x + p.x), f64::from(lock_z + p.z)) - p.y
                }).fold(f32::NEG_INFINITY, f32::max);
                let clearance = (world_ankle_y - ground_ankle_y).max(0.);
                if !active_contacts[idx] && let Some(previous) = st.last_tread {
                    let travel = offset.into_iter().zip(previous).map(|(delta, old)| {
                        (lock_x + delta.x - old.x).hypot(lock_z + delta.z - old.z)
                    }).fold(0., f32::max);
                    // A pivot can sweep the toe while the ankle stays still.
                    // Also lift on the first step out of a planted turn.
                    swing_clearance[idx] = swing_clearance[idx].max(smoothstep(0.12, 1.0, travel / dt) * 0.055 * scale);
                }
                let target = Vec3::new(lock_x, support + clearance.max(swing_clearance[idx]), lock_z);
                target_local[idx] = world_rot_inv * ((target - world_pos) / scale);
            }
        }

        // Smooth reach-feasibility pelvis vertical adjustment.
        let mut want_drop = 0.0f32;
        for (idx, &(thigh, calf, foot, _, _)) in leg_defs.iter().enumerate() {
            if active_contacts[idx] {
                let l1 = (pose.pos[calf] - pose.pos[thigh]).length();
                let l2 = (pose.pos[foot] - pose.pos[calf]).length();
                let soft_lim = (l1 + l2) * 0.976;
                let hip = pose.pos[thigh];
                let tgt = target_local[idx];
                let horiz_sq = (tgt.x - hip.x).powi(2) + (tgt.z - hip.z).powi(2);
                let dy = hip.y - tgt.y;
                if horiz_sq + dy * dy > soft_lim * soft_lim && horiz_sq < soft_lim * soft_lim {
                    let max_dy = (soft_lim * soft_lim - horiz_sq).max(0.0).sqrt();
                    let need_drop = (max_dy - dy).clamp(-0.36, 0.0);
                    want_drop = want_drop.min(need_drop);
                }
            }
        }
        let drop_tau = if want_drop < state.pelvis_drop { 0.036 } else { 0.088 };
        state.pelvis_drop += (want_drop - state.pelvis_drop) * exp_alpha(dt, drop_tau);
        for (idx, &(thigh, calf, foot, _, _)) in leg_defs.iter().enumerate() {
            if active_contacts[idx] {
                let l1 = (pose.pos[calf] - pose.pos[thigh]).length();
                let l2 = (pose.pos[foot] - pose.pos[calf]).length();
                let hard_lim = (l1 + l2) * 0.988;
                let hip_y = pose.pos[thigh].y + state.pelvis_drop;
                let tgt = target_local[idx];
                let horiz_sq = (tgt.x - pose.pos[thigh].x).powi(2) + (tgt.z - pose.pos[thigh].z).powi(2);
                let dy = hip_y - tgt.y;
                if horiz_sq + dy * dy > hard_lim * hard_lim && horiz_sq < hard_lim * hard_lim {
                    let max_dy = (hard_lim * hard_lim - horiz_sq).max(0.0).sqrt();
                    let extra = (max_dy - dy).clamp(-0.04, 0.0);
                    state.pelvis_drop = (state.pelvis_drop + extra).clamp(-0.36, 0.0);
                }
            }
        }
        if state.pelvis_drop.abs() > 1e-4 {
            for p in &mut pose.pos {
                p.y += state.pelvis_drop;
            }
        }

        for (idx, &(thigh, calf, foot, toe, side_sign)) in leg_defs.iter().enumerate() {
            // A two-bone solve rotates the entire subtree. Keep the authored
            // shoe attitude for a swing and stabilize it during full stance.
            let ankle = pose.dq[foot];
            let tip = pose.dq[toe];
            solve_soft_leg_ik(&mut pose, thigh, calf, foot, target_local[idx], side_sign);
            let n_loc = ground_normals_local[idx];
            let st = &mut state.feet[idx];
            let sw = st.slope_weight;
            if resident_soles.is_some() {
                align_leg_hinge(&mut pose, bind, foot);
                let correction = safe_quat(shoe_rotations[idx] * pose.dq[foot].inverse());
                pose.rotate_subtree(foot, correction);
                let toe_correction = safe_quat(shoe_rotations[idx] * pose.dq[toe].inverse());
                pose.rotate_subtree(toe, toe_correction);
            } else if matched_stance.is_some() {
                let facing = world_rot * ankle * Vec3::Z;
                let angle = facing.x.atan2(facing.z);
                if just_touched_down[idx] || st.tread_yaw.is_none() {
                    st.tread_yaw = Some(angle);
                }
                let up = if inp.flat_interior || sw <= 0.01 { Vec3::Y } else { world_rot * n_loc };
                let flat = world_rot_inv * safe_rotation_arc(Vec3::Y, up)
                    * Quat::from_rotation_y(st.tread_yaw.unwrap_or(angle));
                let q = safe_slerp(ankle, flat, st.lock_weight);
                let t = safe_slerp(tip, flat, st.lock_weight);
                let correction = safe_quat(q * pose.dq[foot].inverse());
                pose.rotate_subtree(foot, correction);
                let toe_correction = safe_quat(t * pose.dq[toe].inverse());
                pose.rotate_subtree(toe, toe_correction);
            } else if sw > 0.01 && (1.0 - n_loc.y) > 1e-4 {
                let q_slope = safe_rotation_arc(Vec3::Y, n_loc);
                pose.rotate_subtree(foot, safe_slerp(Quat::IDENTITY, q_slope, sw));
            }
        }

        l_contact = active_contacts[0];
        r_contact = active_contacts[1];
    } else {
        for f in &mut state.feet {
            f.phase = NpcFootPhase::Swing;
            f.lock_weight = 0.0;
            f.awaiting_floor = false;
        }
        state.pelvis_drop = 0.0;
    }

    // ------------------------------------------------------------------ 8. Leg Limits, Leg Slew Cap & Final Finite Guard
    enforce_anatomical_joint_limits(&mut pose);
    sanitize_pose_finite(&mut pose, bind);

    let mut final_loc = pose_to_local_quats(&pose);
    let mut max_joint_vel_deg_s = 0.0f32;
    if !was_first_frame {
        let max_upper_rad = MAX_UPPER_SLEW_DEG_S.to_radians() * dt;
        let max_leg_rad = MAX_LEG_SLEW_DEG_S.to_radians() * dt;
        let max_planted_leg_rad = MAX_PLANTED_LEG_SLEW_DEG_S.to_radians() * dt;
        let mut slew_applied = false;
        if resident_soles.is_some() && !inp.is_seated && !inp.in_car_transfer {
            // The thigh and knee normally move together. Clamping one before
            // the other can drive the heel sideways while it is trying to
            // rise, even when the IK target has zero lateral displacement.
            for (thigh, planted) in [(J_L_THIGH, l_contact), (J_R_THIGH, r_contact)] {
                let limit = if planted { max_planted_leg_rad } else { max_leg_rad };
                let largest = (thigh..=thigh + 1).map(|j| {
                    state.prev_final_loc[j].angle_between(final_loc[j])
                }).fold(0., f32::max);
                if largest > limit {
                    for j in thigh..=thigh + 1 {
                        final_loc[j] = safe_slerp(state.prev_final_loc[j], final_loc[j], limit / largest);
                    }
                    slew_applied = true;
                }
            }
        }
        for k in 0..LIVE_POSE_JOINTS {
            let is_l_leg = (J_L_THIGH..=J_L_TOE).contains(&k);
            let is_r_leg = (J_R_THIGH..=J_R_TOE).contains(&k);
            let is_leg = is_l_leg || is_r_leg;
            let is_planted_leg = (is_l_leg && l_contact) || (is_r_leg && r_contact);
            let limit = if is_planted_leg {
                max_planted_leg_rad
            } else if is_leg {
                max_leg_rad
            } else {
                max_upper_rad
            };
            let prev_q = safe_quat(state.prev_final_loc[k]);
            let cur_q = safe_quat(final_loc[k]);
            let d = safe_quat(prev_q.inverse() * cur_q);
            let ang = 2.0 * d.w.abs().min(1.0).acos();
            if ang > limit && ang > 1e-5 {
                final_loc[k] = safe_slerp(prev_q, cur_q, limit / ang);
                slew_applied = true;
            }
        }
        if slew_applied {
            pose = pose_from_local_quats(pose.pos[J_PELVIS], &final_loc, bind);
            if count_hyper_extensions(&pose) > 0 {
                enforce_anatomical_joint_limits(&mut pose);
                pose.solve_fk(bind);
            }
            sanitize_pose_finite(&mut pose, bind);
            final_loc = pose_to_local_quats(&pose);
        }
        for k in 0..LIVE_POSE_JOINTS {
            let prev_q = safe_quat(state.prev_final_loc[k]);
            if k == J_L_THIGH && resident_soles.is_some() {
                break;
            }
            let d = safe_quat(prev_q.inverse() * final_loc[k]);
            let ang_deg = (2.0 * d.w.abs().min(1.0).acos()).to_degrees();
            max_joint_vel_deg_s = max_joint_vel_deg_s.max(finite_or(ang_deg / dt, 0.0));
        }
    }
    if !was_first_frame && resident_soles.is_some() && !inp.is_seated && !inp.in_car_transfer {
        let max_leg_rad = MAX_LEG_SLEW_DEG_S.to_radians() * dt;
        let max_planted_leg_rad = MAX_PLANTED_LEG_SLEW_DEG_S.to_radians() * dt;
        // A limited knee changes the orientation of its entire subtree.
        // Recompute the ankle in the final calf frame before measuring
        // angular velocity, keeping the same local joint slew cap.
        for (idx, (foot, planted)) in [(J_L_FOOT, l_contact), (J_R_FOOT, r_contact)].into_iter().enumerate() {
            let calf = pose.dq[foot - 1];
            let goal = safe_quat(calf.inverse() * shoe_rotations[idx]);
            let prev = state.prev_final_loc[foot];
            let limit = if planted { max_planted_leg_rad } else { max_leg_rad };
            let delta = prev.angle_between(goal);
            let ankle = if delta > limit { safe_slerp(prev, goal, limit / delta) } else { goal };
            pose.rotate_subtree(foot, safe_quat(calf * ankle * pose.dq[foot].inverse()));
        }
    }

    // Use the final skinned points for support. A toe with mixed weights
    // cannot generally be located by subtracting the bind ankle height.
    let tread = |pose: &BipPose, foot: usize| {
        let side = usize::from(foot == J_R_FOOT);
        resident_soles.map(|soles| pose.skin_tread(bind, foot, soles[side])
            .map(|point| world_pos + world_rot * (point * scale)))
    };
    let clearance = |pose: &BipPose, foot: usize| {
        if let Some(points) = tread(pose, foot) {
            points.map(|p| p.y - sample_ground(f64::from(p.x), f64::from(p.z)))
                .into_iter().fold(f32::INFINITY, f32::min)
        } else {
            let ankle = world_pos + world_rot * (pose.pos[foot] * scale);
            ankle.y - bind[foot][1] * scale - sample_ground(f64::from(ankle.x), f64::from(ankle.z))
        }
    };
    // The ankle moves as the shoe rolls flat. Measure support error at the
    // same skinned point that touched down, even after the other end lands.
    let anchor_error = |pose: &BipPose, st: &NpcFootLock, foot: usize| {
        let point = if let Some(points) = tread(pose, foot) {
            points[usize::from(st.toe_anchor)]
        } else {
            world_pos + world_rot * (pose.pos[foot] * scale)
        };
        (point.x - st.touchdown_xz[0], point.z - st.touchdown_xz[1])
    };
    // Compensate any residual planted-foot offset (from soft-knee reach clamping, joint limits,
    // or angular slew clamping) strictly via bounded pelvis translation: zero extra joint angular
    // velocity, exact bone lengths preserved, and planted soles stay locked cleanly on the ground!
    if !inp.is_seated && !inp.in_car_transfer && (l_contact || r_contact) {
        // If both already-planted feet diverged through an abrupt turn/startle such that the
        // vector half-difference residual after optimal pelvis translation exceeds 0.15 cm,
        // keep the steadier pivot foot planted and lift the lagging foot into a step so
        // single-foot pelvis compensation locks cleanly!
        if l_contact && r_contact && !just_touched_down[0] && !just_touched_down[1] {
            let (elx, elz) = anchor_error(&pose, &state.feet[0], J_L_FOOT);
            let (erx, erz) = anchor_error(&pose, &state.feet[1], J_R_FOOT);
            let residual = 0.5 * (elx - erx).hypot(elz - erz);
            if residual > 0.0015 * scale {
                let el = elx.hypot(elz);
                let er = erx.hypot(erz);
                if el >= er {
                    l_contact = false;
                    state.feet[0].phase = NpcFootPhase::Swing;
                    state.feet[0].released_until_swing = true;
                } else {
                    r_contact = false;
                    state.feet[1].phase = NpcFootPhase::Swing;
                    state.feet[1].released_until_swing = true;
                }
            }
        }
        // Average horizontal anchor error ONLY over already-planted feet (newly touching-down
        // feet pin their touchdown_xz after this shift, so including them in the horizontal
        // denominator would halve the correction on the already-planted stance foot!).
        let mut sum_hx = 0.0f32;
        let mut sum_hz = 0.0f32;
        let mut h_cnt = 0.0f32;
        let mut sum_vy = 0.0f32;
        let mut v_cnt = 0.0f32;
        for (idx, &(foot, contact)) in [(J_L_FOOT, l_contact), (J_R_FOOT, r_contact)].iter().enumerate() {
            if contact {
                sum_vy += clearance(&pose, foot);
                v_cnt += 1.0;
                if !just_touched_down[idx] {
                    let (dx, dz) = anchor_error(&pose, &state.feet[idx], foot);
                    sum_hx += dx;
                    sum_hz += dz;
                    h_cnt += 1.0;
                }
            }
        }
        if v_cnt > 0.0 {
            let mean_hx = if h_cnt > 0.0 { sum_hx / h_cnt } else { 0.0 };
            let mean_hz = if h_cnt > 0.0 { sum_hz / h_cnt } else { 0.0 };
            let mean_vy = sum_vy / v_cnt;
            let horiz = Vec3::new(mean_hx, 0.0, mean_hz);
            let hlen = horiz.length();
            let clamped_h = if hlen > 0.045 * scale {
                horiz * ((0.045 * scale) / hlen)
            } else {
                horiz
            };
            let clamped_w = Vec3::new(clamped_h.x, mean_vy.clamp(-0.14 * scale, 0.14 * scale), clamped_h.z);
            if clamped_w.length_squared() > 1e-10 {
                pose.pos[J_PELVIS] -= world_rot_inv * (clamped_w / scale);
                pose.solve_fk(bind);
                sanitize_pose_finite(&mut pose, bind);
            }
        }
    }

    if resident_soles.is_some() && !inp.is_seated && !inp.in_car_transfer {
        // Restoring one support also moves the other shoe. A leg can meet
        // its vertical target while still sliding tangentially at lift-off
        // or touchdown. Recover its previous tread position until clear.
        for (idx, (foot, planted)) in [(J_L_FOOT, l_contact), (J_R_FOOT, r_contact)].into_iter().enumerate() {
            if planted && near_floor_support[idx].is_none() {
                continue;
            }
            let height = clearance(&pose, foot);
            let dy = swing_clearance[idx] - height;
            let support_error = |pose: &BipPose| {
                let (mark, previous) = near_floor_support[idx]?;
                let point = tread(pose, foot)?[mark];
                Some((previous - point).with_y(0.))
            };
            let hold = near_floor_support[idx].is_some() && height <= 0.015;
            let correction = if hold {
                let Some(held) = support_error(&pose) else { continue };
                if held.length_squared() < 1e-6 && dy < 0.001 {
                    continue;
                }
                // The leg has already tried to rise. Spending the remaining
                // angular travel on the full lift again can push the tread
                // farther forward before the lower leg straightens.
                held
            } else {
                if dy < 0.001 {
                    continue;
                }
                let ankle = world_pos + world_rot * (pose.pos[foot] * scale);
                (state.feet[idx].last_ankle.unwrap_or(ankle) - ankle).with_y(dy)
            };
            let mut adjusted = pose.clone();
            let target = pose.pos[foot] + world_rot_inv * (correction / scale);
            let side = if idx == 0 { 1. } else { -1. };
            solve_soft_leg_ik(&mut adjusted, foot - 2, foot - 1, foot, target, side);
            align_leg_hinge(&mut adjusted, bind, foot);
            let rate = if planted { MAX_PLANTED_LEG_SLEW_DEG_S } else { MAX_LEG_SLEW_DEG_S };
            let limit = rate.to_radians() * dt;
            let mut fraction = 1.;
            for j in foot - 2..foot {
                let goal = adjusted.dq[JOINT_PARENT[j].unwrap()].inverse() * adjusted.dq[j];
                let angle = state.prev_final_loc[j].angle_between(goal);
                if !was_first_frame && angle > limit {
                    fraction = f32::min(fraction, limit / angle);
                }
            }
            for j in foot - 2..=foot {
                let parent = adjusted.dq[JOINT_PARENT[j].unwrap()];
                let goal = if j == foot { shoe_rotations[idx] } else { adjusted.dq[j] };
                let prev = state.prev_final_loc[j];
                let local = safe_quat(parent.inverse() * goal);
                let delta = prev.angle_between(local);
                let q = if j != foot {
                    safe_slerp(prev, local, fraction)
                } else if !was_first_frame && delta > limit {
                    safe_slerp(prev, local, limit / delta)
                } else {
                    local
                };
                adjusted.rotate_subtree(j, safe_quat(parent * q * adjusted.dq[j].inverse()));
            }
            let new_height = clearance(&adjusted, foot);
            let improved = if hold {
                let old_error = correction.length_squared();
                new_height >= -1e-5
                    && support_error(&adjusted).is_some_and(|error| error.length_squared() < old_error)
            } else {
                (swing_clearance[idx] - new_height).abs() < dy.abs()
            };
            if improved && count_hyper_extensions(&adjusted) == 0 {
                pose = adjusted;
            }
        }
        let low = clearance(&pose, J_L_FOOT).min(clearance(&pose, J_R_FOOT));
        if low < -1e-5 {
            pose.pos[J_PELVIS] -= world_rot_inv * (Vec3::Y * (low / scale));
            pose.solve_fk(bind);
        }
        // A heel strike is a valid first support even with a raised toe.
        // When neither point reaches the floor, keep solving the requested
        // stance but do not pin the ankle in mid-air. Capture the anchor
        // on the actual touchdown frame, after all angular and root limits.
        for (idx, (foot, contact)) in [(J_L_FOOT, &mut l_contact), (J_R_FOOT, &mut r_contact)].into_iter().enumerate() {
            let pending = *contact && clearance(&pose, foot) > 0.003;
            state.feet[idx].awaiting_floor = pending;
            if pending {
                *contact = false;
            }
        }
    }
    if !was_first_frame && resident_soles.is_some() {
        final_loc = pose_to_local_quats(&pose);
        // Measure the corrected legs once the last contact has settled.
        for k in J_L_THIGH..LIVE_POSE_JOINTS {
            let prev_q = safe_quat(state.prev_final_loc[k]);
            let d = safe_quat(prev_q.inverse() * final_loc[k]);
            let ang_deg = (2.0 * d.w.abs().min(1.0).acos()).to_degrees();
            max_joint_vel_deg_s = max_joint_vel_deg_s.max(finite_or(ang_deg / dt, 0.0));
        }
    }
    // ------------------------------------------------------------------ 9. Telemetry
    // Capture the first material point on the floor after slew and pelvis
    // correction. Keep that reference through heel strike and toe settling.
    let mut sole_world = [[0.; 3]; 2];
    for (idx, (foot, contact)) in [(J_L_FOOT, l_contact), (J_R_FOOT, r_contact)].into_iter().enumerate() {
        let st = &mut state.feet[idx];
        let ankle = world_pos + world_rot * (pose.pos[foot] * scale);
        let marks = tread(&pose, foot);
        let sole = if let Some(points) = marks {
            if just_touched_down[idx] || !contact {
                let heights = points.map(|p| p.y - sample_ground(f64::from(p.x), f64::from(p.z)));
                st.toe_anchor = heights[1] < heights[0];
            }
            points[usize::from(st.toe_anchor)]
        } else {
            ankle - Vec3::Y * (bind[foot][1] * scale)
        };
        if contact {
            if just_touched_down[idx] {
                st.touchdown_xz = [sole.x, sole.z];
            }
            // The next IK target follows the ankle around the fixed support.
            if just_touched_down[idx] || marks.is_some() {
                st.anchor_xz = [ankle.x, ankle.z];
            }
            ground_err_cm = ground_err_cm.max(clearance(&pose, foot).abs() * 100.0);
            let td = st.touchdown_xz;
            let slide_cm = (sole.x - td[0]).hypot(sole.z - td[1]) * 100.0;
            planted_slide_cm = planted_slide_cm.max(slide_cm);
        }
        st.last_ankle = Some(ankle);
        st.last_tread = marks;
        sole_world[idx] = sole.to_array();
    }

    let telemetry = NpcPoseTelemetry {
        time_s,
        dt_s: dt,
        l_foot_world: sole_world[0],
        r_foot_world: sole_world[1],
        l_contact,
        r_contact,
        planted_foot_slide_cm: finite_or(planted_slide_cm, 0.0),
        ground_err_cm: finite_or(ground_err_cm, 0.0),
        max_bone_drift_mm: finite_or(max_bone_length_drift_mm(&pose, bind), 0.0),
        max_joint_vel_deg_s: finite_or(max_joint_vel_deg_s, 0.0),
        hyper_ext_count: count_hyper_extensions(&pose),
        eye_yaw_deg: finite_or(realized_eye_yaw.to_degrees(), 0.0),
        head_yaw_deg: finite_or(realized_head_yaw.to_degrees(), 0.0),
        shoulder_yaw_deg: finite_or(realized_shoulder_yaw.to_degrees(), 0.0),
        breath_chest_lift_mm,
        breath_hz,
        breath_inhale: breath_inhale.clamp(0.0, 1.0),
        exertion: state.exertion,
        tension: state.tension,
        startle_recoil: state.recoil.clamp(0.0, 1.0),
        inertialized,
    };

    state.prev_final_loc = final_loc;
    state.last_dt = dt;
    state.last_world_pos = world_pos;
    state.last_yaw = yaw;
    state.last_telemetry = telemetry;

    (pose, telemetry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_bind_and_synthesized_walk_keep_exact_bone_lengths() {
        let bind = canonical_bip_bind();
        let rich = NpcRichState::default();
        for &spd in &[0.0f32, 0.7, 1.35, 2.8, 4.5] {
            for i in 0..16 {
                let ph = i as f32 / 16.0;
                let pose = synthesize_locomotion_base_pose(&bind, spd, ph, 0.08, NpcReactionKind::None, &rich, ph);
                assert!(is_pose_finite(&pose), "spd={spd} ph={ph}: non-finite pose");
                let drift = max_bone_length_drift_mm(&pose, &bind);
                assert!(drift < 0.05, "spd={spd} ph={ph}: bone drift {drift} mm");
                assert_eq!(count_hyper_extensions(&pose), 0, "spd={spd} ph={ph}: hyper extension");
            }
        }
    }

    #[test]
    fn dialogue_listener_follows_only_the_directed_nod_and_releases_it_on_cut() {
        let bind = canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let mut state = LiveMotionState::new(32);
        let mut rich = NpcRichState {
            social_state: SocialState::ChatTalk,
            ..Default::default()
        };
        rich.expression.speaking = 0.8;
        rich.behavior.conversation_partner_pos = [0.0, 1.62, 1.2];
        let mut quiet_min = f32::MAX;
        let mut quiet_max = f32::MIN;
        let mut nod_min = f32::MAX;
        let mut final_pitch = 0.0;
        for frame in 0..360 {
            // A stale ambient talk pose must not mask the actual listener.
            rich.behavior.listening_nod = if (270..300).contains(&frame) {
                (std::f32::consts::PI * (frame - 270) as f32 / 30.0).sin()
            } else {
                0.0
            };
            if frame == 300 {
                rich.behavior.conversation_partner_pos = [f64::NAN; 3];
                rich.social_state = SocialState::None;
                rich.expression.speaking = 0.0;
            }
            let input = LiveMotionInput {
                citizen_key: 32,
                time: f64::from(frame) / 60.0,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, _) = step_npc_pose(&mut state, &base, &bind, &input, |_, _| 0.0);
            let pitch = (pose.dq[J_HEAD] * Vec3::Z).y;
            if (60..270).contains(&frame) {
                quiet_min = quiet_min.min(pitch);
                quiet_max = quiet_max.max(pitch);
            } else if frame >= 270 {
                nod_min = nod_min.min(pitch);
            }
            final_pitch = pitch;
        }
        assert!(quiet_max - quiet_min < 0.035, "undirected nod: {quiet_min}..{quiet_max}");
        assert!(quiet_min - nod_min > 0.04, "missed listener pulse: {quiet_min} to {nod_min}");
        assert!(final_pitch - nod_min > 0.04, "head did not recover: {final_pitch}");
    }

    #[test]
    fn npc_live_motion_exterior_wave_uses_world_eye_height_and_relative_look_at() {
        let bind = canonical_bip_bind();
        let pose = BipPose::bind(&bind);
        let mut state = LiveMotionState::new(41);
        let mut rich = NpcRichState {
            interaction: Some(Default::default()),
            look_at: [1.5, 1.55, 4.],
            look_at_weight: 1.,
            ..Default::default()
        };
        rich.behavior.alert_target = [1.8, 11.62, 4.5];
        for (frame, weight, expected) in [
            (0, 1., Vec3::new(41.8, 11.62, -7.5)),
            (1, 0., Vec3::new(41.5, 11.55, -8.)),
        ] {
            rich.behavior.alert_weight = weight;
            let input = LiveMotionInput {
                citizen_key: 41,
                world_pos: Vec3::new(41., 10., -9.),
                region_origin: [40., -12.],
                rich: Some(&rich),
                time: frame as f64 / 60.,
                dt: 1. / 60.,
                ..Default::default()
            };
            step_npc_pose(&mut state, &pose, &bind, &input, |_, _| 10.);
            let gaze = state.gaze_world.unwrap();
            assert!(gaze.distance(expected) < 1e-5, "{gaze:?} != {expected:?}");
        }
    }

    #[test]
    fn npc_live_motion_resident_turn_keeps_a_pivot_at_slow_render_rates() {
        let bind = canonical_bip_bind();
        let pose = BipPose::bind(&bind);
        let rich = NpcRichState {
            interaction: Some(Default::default()),
            interior_y: 0.,
            ..Default::default()
        };
        let soles = [J_L_FOOT, J_R_FOOT].map(|foot| {
            [foot, foot + 1].map(|j| {
                let mut point = Vec3::from(bind[j]);
                point.y = 0.;
                (point, (j - foot) as f32)
            })
        });
        for hz in [12, 15, 30, 60] {
            let dt = 1. / hz as f32;
            let mut state = LiveMotionState::new(41);
            let mut input = LiveMotionInput {
                citizen_key: 41,
                dt,
                rich: Some(&rich),
                flat_interior: true,
                ..Default::default()
            };
            // The walking rate applies on the first step out of a queue,
            // while the smoothed speed is still in the standing range.
            for _ in 0..hz {
                state.resident_soles = Some(soles);
                step_npc_pose(&mut state, &pose, &bind, &input, |_, _| 0.);
                input.time += f64::from(dt);
            }
            let before = state.feet.each_ref().map(|f| f.last_tread.unwrap());
            input.world_rot = Quat::from_rotation_y(crate::feed::WALKER_TURN_RATE * dt);
            input.speed = 0.12;
            state.resident_soles = Some(soles);
            let (_, turn) = step_npc_pose(&mut state, &pose, &bind, &input, |_, _| 0.);
            assert!(turn.l_contact || turn.r_contact, "{hz} Hz turn lost both supports");
            for (side, planted) in [turn.l_contact, turn.r_contact].into_iter().enumerate() {
                if planted {
                    let after = state.feet[side].last_tread.unwrap();
                    for (old, new) in before[side].into_iter().zip(after) {
                        let travel = new - old;
                        assert!(travel.x.hypot(travel.z) <= MAX_FOOT_SLIDE_CM_GATE * 0.01);
                    }
                }
            }
            // A genuine heading discontinuity invalidates every old lock.
            input.time += f64::from(dt);
            input.world_rot *= Quat::from_rotation_y(std::f32::consts::PI);
            state.resident_soles = Some(soles);
            let (_, cut) = step_npc_pose(&mut state, &pose, &bind, &input, |_, _| 0.);
            assert!(!cut.l_contact && !cut.r_contact);
        }
    }

    #[test]
    fn kill_switch_defaults_off_and_toggles_cleanly() {
        set_enabled(false);
        assert!(!enabled());
        set_enabled(true);
        assert!(enabled());
        set_enabled(false);
        assert!(!enabled());
    }

    #[test]
    fn eyes_lead_head_lead_shoulders_strict_order() {
        let bind = canonical_bip_bind();
        let mut state = LiveMotionState::new(42);
        let mut rich = NpcRichState::default();
        rich.behavior.alert_target = [3.0, 1.62, 3.0];
        rich.behavior.alert_weight = 1.0;

        let dt = 1.0 / 60.0;
        let mut frames = Vec::new();
        for step in 0..120 {
            let t = step as f64 * dt as f64;
            let base = synthesize_locomotion_base_pose(&bind, 0.0, 0.0, 0.0, NpcReactionKind::None, &rich, t as f32);
            let inp = LiveMotionInput {
                citizen_key: 42,
                time: t,
                dt,
                rich: Some(&rich),
                ..Default::default()
            };
            let (pose, tel) = step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            assert!(is_pose_finite(&pose));
            assert!((tel.eye_yaw_deg - tel.head_yaw_deg).abs() <= 34.1);
            assert!((tel.head_yaw_deg - tel.shoulder_yaw_deg).abs() <= 68.1);
            assert!(tel.shoulder_yaw_deg.abs() <= 28.1);
            frames.push(tel);
        }
        let last = frames.last().unwrap();
        let eye_half = last.eye_yaw_deg * 0.5;
        let head_half = last.head_yaw_deg * 0.5;
        let sh_half = last.shoulder_yaw_deg * 0.5;
        assert!(eye_half > 15.0 && head_half > 12.0 && sh_half > 5.0, "steady yaws: {last:?}");

        let t_eye = frames.iter().find(|f| f.eye_yaw_deg >= eye_half).unwrap().time_s;
        let t_head = frames.iter().find(|f| f.head_yaw_deg >= head_half).unwrap().time_s;
        let t_sh = frames.iter().find(|f| f.shoulder_yaw_deg >= sh_half).unwrap().time_s;
        assert!(
            t_eye < t_head && t_head < t_sh,
            "expected strict lag order t_eye ({t_eye:.3}s) < t_head ({t_head:.3}s) < t_shoulder ({t_sh:.3}s)"
        );
        let audit = audit_pose_frames(&frames);
        assert!(audit.passed, "audit failed: {:?}", audit.failure_summary());
    }
}
