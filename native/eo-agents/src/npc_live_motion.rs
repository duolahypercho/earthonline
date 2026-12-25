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
    J_SPINE2, JOINT_PARENT, LIVE_POSE_JOINTS, mask_right_arm, mask_upper_body,
    normalize_relaxed_hand, orient_hand_frame, solve_two_bone_ik,
};
use eo_sim::output::{HeldPropKind, NpcBehaviorCue, NpcReactionKind, NpcRichState};
use glam::{Quat, Vec3};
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

// Anticipation chain time constants (seconds): eyes lead head lead shoulders.
const TAU_EYE_S: f32 = 0.08;
const TAU_HEAD_S: f32 = 0.22;
const TAU_SHOULDER_S: f32 = 0.40;
/// Human saccade peak angular speed saturation (rad/s, ~650 deg/s).
const MAX_EYE_RATE_RAD_S: f32 = 11.35;

// ------------------------------------------------------------------ Math Helpers

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[inline]
fn exp_alpha(dt: f32, tau: f32) -> f32 {
    if tau <= 1e-5 {
        1.0
    } else {
        1.0 - (-dt / tau).exp()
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
fn decay_spring_damper_f32(x: &mut f32, v: &mut f32, halflife: f32, dt: f32) {
    let y = (4.0 * std::f32::consts::LN_2) / halflife.max(1e-4);
    let j1 = *v + *x * y;
    let eydt = (-y * dt).exp();
    *x = eydt * (*x + j1 * dt);
    *v = eydt * (*v - j1 * y * dt);
}

#[inline]
fn decay_spring_damper_vec3(x: &mut Vec3, v: &mut Vec3, halflife: f32, dt: f32) {
    let y = (4.0 * std::f32::consts::LN_2) / halflife.max(1e-4);
    let j1 = *v + *x * y;
    let eydt = (-y * dt).exp();
    *x = (*x + j1 * dt) * eydt;
    *v = (*v - j1 * y * dt) * eydt;
}

#[inline]
fn track_spring_f32(x: &mut f32, v: &mut f32, goal: f32, halflife: f32, dt: f32) {
    let mut dx = *x - goal;
    decay_spring_damper_f32(&mut dx, v, halflife, dt);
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
    let len = v.length();
    if len < 1e-6 || !len.is_finite() {
        Quat::IDENTITY
    } else {
        Quat::from_axis_angle(v / len, len).normalize()
    }
}

fn pose_to_local_quats(pose: &BipPose) -> [Quat; LIVE_POSE_JOINTS] {
    let mut loc = [Quat::IDENTITY; LIVE_POSE_JOINTS];
    loc[0] = if pose.dq[0].is_finite() && pose.dq[0].length_squared() > 1e-6 {
        pose.dq[0].normalize()
    } else {
        Quat::IDENTITY
    };
    for k in 1..LIVE_POSE_JOINTS {
        let par = JOINT_PARENT[k].unwrap_or(0);
        let qp = if pose.dq[par].is_finite() && pose.dq[par].length_squared() > 1e-6 {
            pose.dq[par].normalize()
        } else {
            Quat::IDENTITY
        };
        let qk = if pose.dq[k].is_finite() && pose.dq[k].length_squared() > 1e-6 {
            pose.dq[k].normalize()
        } else {
            qp
        };
        let mut rel = (qp.inverse() * qk).normalize();
        if rel.w < 0.0 {
            rel = -rel;
        }
        loc[k] = rel;
    }
    loc
}

fn pose_from_local_quats(pelvis_pos: Vec3, loc: &[Quat; LIVE_POSE_JOINTS], bind: &[[f32; 3]]) -> BipPose {
    let mut out = BipPose::bind(bind);
    out.pos[0] = pelvis_pos;
    out.dq[0] = loc[0].normalize();
    for k in 1..LIVE_POSE_JOINTS {
        let par = JOINT_PARENT[k].unwrap_or(0);
        out.dq[k] = (out.dq[par] * loc[k]).normalize();
    }
    out.solve_fk(bind);
    out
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
    // Left fingers: 0 = thumb, 1..4 = index..pinky (3 phalanges each)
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
    let p_r = pose.pos[thigh];
    let p_m = pose.pos[calf];
    let p_e = pose.pos[foot];
    let l1 = (p_m - p_r).length();
    let l2 = (p_e - p_m).length();
    if l1 < 1e-4 || l2 < 1e-4 {
        return;
    }
    let d_vec = target - p_r;
    let raw_dist = d_vec.length();
    let max_reach = l1 + l2;
    let min_reach = (l1 - l2).abs() + 0.02;
    // Keep soft reach cap at 99.1% so the knee retains at least ~7.5 deg natural flexion.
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

    // Knee bends anatomically forward (+Z in pelvis/body space), slightly outward.
    let pelvis_fwd = (pose.dq[J_PELVIS] * Vec3::Z).normalize_or(Vec3::Z);
    let pelvis_lat = (pose.dq[J_PELVIS] * Vec3::X).normalize_or(Vec3::X);
    let want_pole_raw = (pelvis_fwd + pelvis_lat * (0.06 * side_sign)).normalize_or(Vec3::Z);
    let mut pole = (want_pole_raw - dn * want_pole_raw.dot(dn)).normalize_or(Vec3::Z);
    // Valgus guard: never let knee pole tilt medially inward.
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
    pose.rotate_subtree(thigh, Quat::from_rotation_arc(cur_u, want_u));

    let cur_l = (pose.pos[foot] - pose.pos[calf]).normalize_or(dn);
    let want_l = (end_want - pose.pos[calf]).normalize_or(dn);
    pose.rotate_subtree(calf, Quat::from_rotation_arc(cur_l, want_l));
}

/// Signed anatomical hinge flexion angle (radians, `> 0` normal flexion, `< 0` hyper-extension)
/// about `hinge_axis` for a 3-joint limb chain `(root, mid, end)`.
#[inline]
fn signed_hinge_flexion(p_root: Vec3, p_mid: Vec3, p_end: Vec3, hinge_axis: Vec3) -> f32 {
    let u = (p_mid - p_root).normalize_or(Vec3::NEG_Y);
    let l = (p_end - p_mid).normalize_or(Vec3::NEG_Y);
    let cos_a = u.dot(l).clamp(-1.0, 1.0);
    let sin_a = u.cross(l).dot(hinge_axis.normalize_or(Vec3::X));
    sin_a.atan2(cos_a)
}

/// Enforce hard anatomical knee and elbow flexion bounds (`>= 3 deg`, `<= 142 deg`) so
/// neither limb can ever hyper-extend backwards or snap past physiological limits.
fn enforce_anatomical_joint_limits(pose: &mut BipPose) {
    // Knees: normal flexion bends calf toward -Z (hinge_axis = dq[thigh] * +X).
    for &(thigh, calf, foot) in &[(J_L_THIGH, J_L_CALF, J_L_FOOT), (J_R_THIGH, J_R_CALF, J_R_FOOT)] {
        let axis = (pose.dq[thigh] * Vec3::X).normalize_or(Vec3::X);
        let flex = signed_hinge_flexion(pose.pos[thigh], pose.pos[calf], pose.pos[foot], axis);
        let min_flex = 0.055f32; // ~3.2 deg soft knee minimum
        let max_flex = 2.45f32; // ~140 deg
        if flex < min_flex || flex > max_flex {
            let clamped = flex.clamp(min_flex, max_flex);
            let corr = clamped - flex;
            pose.rotate_subtree(calf, Quat::from_axis_angle(axis, corr));
        }
    }

    // Elbows: normal flexion bends forearm forward/inward (hinge_axis = dq[uarm] * -X).
    for &(uarm, farm, hand) in &[(J_L_UARM, J_L_FARM, J_L_HAND), (J_R_UARM, J_R_FARM, J_R_HAND)] {
        let u = (pose.pos[farm] - pose.pos[uarm]).normalize_or(Vec3::NEG_Y);
        let l = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
        let mut axis = (pose.dq[uarm] * Vec3::NEG_X).normalize_or(Vec3::NEG_X);
        // Align humeral axial roll cleanly if an arm IK bend plane drifted from axis.
        let bend_n = u.cross(l);
        if bend_n.length_squared() > 0.04 {
            let bn = bend_n.normalize();
            if bn.dot(axis) < 0.0 {
                // Check if the bend itself is physically forward (in chest/body space) rather
                // than an inverted humeral twist; if forward, align humeral axis with bend plane.
                let body_fwd = (pose.dq[J_SPINE2] * Vec3::Z).normalize_or(Vec3::Z);
                let arm_inward = l - u * l.dot(u);
                if arm_inward.dot(body_fwd) > 0.0 {
                    let ax_perp = (axis - u * axis.dot(u)).normalize_or(axis);
                    let bn_perp = (bn - u * bn.dot(u)).normalize_or(bn);
                    let q_twist = Quat::from_rotation_arc(ax_perp, bn_perp);
                    pose.dq[uarm] = (q_twist * pose.dq[uarm]).normalize();
                    axis = (pose.dq[uarm] * Vec3::NEG_X).normalize_or(Vec3::NEG_X);
                }
            }
        }
        let flex = signed_hinge_flexion(pose.pos[uarm], pose.pos[farm], pose.pos[hand], axis);
        let min_flex = 0.075f32; // ~4.3 deg natural relaxed elbow bend
        let max_flex = 2.48f32; // ~142 deg
        if flex < min_flex || flex > max_flex {
            let clamped = flex.clamp(min_flex, max_flex);
            let corr = clamped - flex;
            pose.rotate_subtree(farm, Quat::from_axis_angle(axis, corr));
        }
    }
}

/// Count knee or elbow hyper-extension violations (`flex < -1.1 deg`) on a pose.
pub fn count_hyper_extensions(pose: &BipPose) -> u32 {
    let mut count = 0u32;
    let thresh = -0.02f32; // -1.15 deg tolerance for numerical noise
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
    let spd = speed.max(0.0);
    let phase = gait_phase.rem_euclid(1.0);
    let walk_w = smoothstep(0.06, 0.42, spd);
    let run_w = smoothstep(2.10, 3.80, spd);

    // Compute ground-matched stride travel so stance feet naturally travel backward at ~speed.
    let body_h = (bind[J_HEAD][1] + 0.16).clamp(1.30, 2.10) as f64;
    let cycle_stride = gait::stride(spd.max(0.35) as f64, body_h) as f32;
    let stance_frac = 0.60 - 0.16 * run_w;
    // Match anatomical flat-foot stance span (initial contact -> heel-off) to natural leg reach.
    let max_stance_span = 0.58 + 0.08 * run_w;
    let stance_span = (cycle_stride * stance_frac).min(max_stance_span) * walk_w;
    let front_reach = stance_span * 0.52;
    let back_reach = stance_span * 0.48;

    // 1. Pelvis vertical bob, subtle standing knee-softness drop, lateral stance shift, and counter-twist.
    let double_freq = (phase * 2.0 * std::f32::consts::TAU).cos();
    let base_knee_soft_drop = 0.012 + 0.018 * walk_w + 0.028 * run_w;
    let bob_amp = (0.016 + 0.020 * run_w) * walk_w;
    let pelvis_dy = -base_knee_soft_drop - bob_amp * double_freq;

    let idle_sway = (1.0 - walk_w) * (time * 0.16 * std::f32::consts::TAU).sin() * 0.007;
    // Left mid-stance at phase 0.25 -> shift +X (left); right mid-stance at 0.75 -> shift -X (right).
    let walk_sway = walk_w * (phase * std::f32::consts::TAU).sin() * (0.018 - 0.005 * run_w);
    let pelvis_dx = idle_sway + walk_sway;

    pose.pos[J_PELVIS] += Vec3::new(pelvis_dx, pelvis_dy, 0.0);
    pose.solve_fk(bind);

    // Pelvis yaw: at phase=0 (left heel strike) left hip (+X) advances (+Z) => negative Y rotation.
    let pelvis_yaw = -(0.075 + 0.055 * run_w) * walk_w * (phase * std::f32::consts::TAU).cos();
    let pelvis_roll = (0.028 * walk_w) * (phase * std::f32::consts::TAU).sin();
    pose.rotate_subtree(
        J_PELVIS,
        (Quat::from_rotation_y(pelvis_yaw) * Quat::from_rotation_z(pelvis_roll)).normalize(),
    );

    // Thorax counter-rotation + forward locomotion & slope lean.
    let counter_yaw = -pelvis_yaw * 1.15;
    let urgency_lean = match reaction {
        NpcReactionKind::ConfrontOrFlee if spd > 1.8 => 0.06,
        NpcReactionKind::RainShelter if spd > 0.6 => 0.04,
        _ => 0.0,
    };
    let forward_lean = (0.035 * walk_w
        + 0.115 * run_w
        + slope_pitch.clamp(-0.35, 0.35) * 0.36 * walk_w
        + urgency_lean)
        .clamp(-0.14, 0.28);

    for &(joint, w) in &[(J_SPINE, 0.30f32), (J_SPINE1, 0.35), (J_SPINE2, 0.35)] {
        let q = (Quat::from_rotation_y(counter_yaw * w)
            * Quat::from_rotation_x(forward_lean * w)
            * Quat::from_rotation_z(-pelvis_roll * 0.65 * w))
        .normalize();
        pose.rotate_subtree(joint, q);
    }
    // Keep neck/head level on the horizon.
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-forward_lean * 0.72));

    // 2. Foot trajectories & soft-knee 2-bone leg IK with heel-strike / toe-off ankle articulation.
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
            // C0/C1 continuous flat stance (0..0.60) -> anatomical heel-off / pre-swing rise (0.60..1.0).
            let toe_lift = (0.036 + 0.028 * run_w) * walk_w;
            let lift = smoothstep(0.60, 1.0, u) * toe_lift;
            // Ankle pitch: continuous from -0.16 at u=0 (heel strike) to +toe_pitch at u=1 (toe off).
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
            // Matches `toe_lift` exactly at v=0 and `0.0` exactly at v=1!
            let lift = toe_lift * (1.0 - smoothstep(0.0, 0.28, v)) + arc * lift_peak;
            let toe_pitch = (0.24 + 0.12 * run_w) * walk_w;
            // Matches `toe_pitch` at v=0 and `-0.16 * walk_w` at v=1!
            let pitch = toe_pitch * (1.0 - smoothstep(0.0, 0.35, v))
                - (0.16 * walk_w) * smoothstep(0.65, 1.0, v);
            (z, lift, pitch)
        };

        let target_x = stand_x + (bind_foot.x - stand_x) * walk_w;
        let target_z = stand_z + (foot_z - stand_z) * walk_w;
        let target_y = bind_foot.y + foot_lift;
        let target = Vec3::new(target_x, target_y, target_z);

        solve_soft_leg_ik(&mut pose, thigh, calf, foot, target, side_sign);

        // Orient ankle/sole cleanly relative to horizontal + heel/toe-off pitch.
        let cur_fwd = (pose.dq[foot] * Vec3::Z).normalize_or(Vec3::Z);
        let cur_pitch = (-cur_fwd.y).atan2(cur_fwd.x.hypot(cur_fwd.z).max(0.05));
        let delta_pitch = (ankle_pitch - cur_pitch).clamp(-0.65, 0.65);
        pose.rotate_subtree(foot, Quat::from_rotation_x(delta_pitch));
    }

    // 3. Contralateral arm swing & natural elbow flexion.
    let swing_cos = (phase * std::f32::consts::TAU).cos();
    let arm_amp = (0.24 + 0.34 * run_w) * walk_w;
    // Left arm swings backward at phase=0 (left heel strike -> +X rotation), right arm swings forward (-X rotation).
    let l_sh_pitch = arm_amp * swing_cos;
    let r_sh_pitch = -arm_amp * swing_cos;
    let l_fwd01 = ((-swing_cos) * 0.5 + 0.5) * walk_w;
    let r_fwd01 = (swing_cos * 0.5 + 0.5) * walk_w;
    let l_elbow = -(0.22 + (0.14 + 0.20 * l_fwd01) * walk_w + (0.68 + 0.34 * l_fwd01) * run_w);
    let r_elbow = -(0.22 + (0.14 + 0.20 * r_fwd01) * walk_w + (0.68 + 0.34 * r_fwd01) * run_w);

    // Slight natural shoulder adduction so arms hang comfortably close to ribs.
    pose.rotate_subtree(
        J_L_UARM,
        (Quat::from_rotation_x(l_sh_pitch) * Quat::from_rotation_z(-0.06)).normalize(),
    );
    pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(l_elbow));

    pose.rotate_subtree(
        J_R_UARM,
        (Quat::from_rotation_x(r_sh_pitch) * Quat::from_rotation_z(0.06)).normalize(),
    );
    pose.rotate_subtree(J_R_FARM, Quat::from_rotation_x(r_elbow));

    // Relaxed natural hands & curled fingers (preserving prop slots cleanly).
    if rich.held_prop == HeldPropKind::None {
        normalize_relaxed_hand(&mut pose, bind, false);
        normalize_relaxed_hand(&mut pose, bind, true);
    }

    enforce_anatomical_joint_limits(&mut pose);
    pose.solve_fk(bind);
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
    anchor_xz: [f32; 2],
    touchdown_xz: [f32; 2],
    lock_weight: f32,
    slope_weight: f32,
    swing_floor_y: f32,
    stance_time: f32,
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
            halflife: 0.115,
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
        self.pos_vel = cur_v;

        let mut max_off_rad = 0.0f32;
        for k in 0..LIVE_POSE_JOINTS {
            let dq_off = (cur_loc[k] * new_loc[k].inverse()).normalize();
            let off_v = quat_to_scaled_axis_short(dq_off);
            let cur_w = (quat_to_scaled_axis_short(cur_loc[k] * prev_loc[k].inverse()) / pdt)
                .clamp(Vec3::splat(-8.5), Vec3::splat(8.5));
            max_off_rad = max_off_rad.max(off_v.length());
            self.rot_off[k] = off_v;
            self.rot_vel[k] = cur_w;
        }
        // Adapt spring halflife to discontinuity magnitude so peak return angular velocity
        // stays comfortably below ~550 deg/s even across sudden 180-deg or reaction switches.
        self.halflife = base_halflife.max(max_off_rad / 7.2).clamp(0.085, 0.26);
    }

    fn apply(&mut self, target_pelvis: Vec3, target_loc: &[Quat; LIVE_POSE_JOINTS], dt: f32, bind: &[[f32; 3]]) -> BipPose {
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
                out_loc[k] = (quat_from_scaled_axis(self.rot_off[k]) * out_loc[k]).normalize();
            }
        }
        pose_from_local_quats(target_pelvis + self.pos_off, &out_loc, bind)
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
    /// Body-relative eye gaze yaw (deg, +left / -right).
    pub eye_yaw_deg: f32,
    /// Body-relative head yaw (deg, +left / -right).
    pub head_yaw_deg: f32,
    /// Body-relative upper-spine / shoulder yaw (deg, +left / -right).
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

    // Independent continuous stance-window slide verification directly from world foot coords.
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
    last_dt: f32,
    last_world_pos: Vec3,
    last_yaw: f32,
    smooth_ground_y: f32,
    vel_xz: [f32; 2],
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

    // Layer 3: Unified respiration & exertion
    breath_phase: f32,
    exertion: f32,

    // Layer 4: Composable posture & reaction springs/blends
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
    nod_timer: f32,

    // Layer 5: Trajectory banking, orientation warp, stop-matching & foot-locking
    move_angle: f32,
    bank_rad: f32,
    bank_vel: f32,
    brake_pitch: f32,
    brake_vel: f32,
    feet: [NpcFootLock; 2],
    pelvis_drop: f32,
    pivot_step_toggle: usize,

    // Layer 6: Previous final output for exact joint-velocity telemetry
    prev_final_loc: [Quat; LIVE_POSE_JOINTS],
    last_telemetry: NpcPoseTelemetry,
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
            last_dt: 1.0 / 60.0,
            last_world_pos: Vec3::ZERO,
            last_yaw: 0.0,
            smooth_ground_y: 0.0,
            vel_xz: [0.0; 2],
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
            nod_timer: -1.0,
            move_angle: 0.0,
            bank_rad: 0.0,
            bank_vel: 0.0,
            brake_pitch: 0.0,
            brake_vel: 0.0,
            feet: [NpcFootLock::default(); 2],
            pelvis_drop: 0.0,
            pivot_step_toggle: 0,
            prev_final_loc: [Quat::IDENTITY; LIVE_POSE_JOINTS],
            last_telemetry: NpcPoseTelemetry::default(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.citizen_key);
    }

    /// Last per-frame telemetry produced by [`step_npc_pose`].
    pub fn last_telemetry(&self) -> NpcPoseTelemetry {
        self.last_telemetry
    }
}

// ------------------------------------------------------------------ Core Live-Motion Pipeline

/// Step one near-field NPC through all 6 live-motion layers on the CPU:
/// 1. Critically-damped spring-damper inertialization across clip/reaction switches
/// 2. Eyes -> Head -> Shoulders anticipation chain + `glance_back` shoulder-check
/// 3. Unified respiration & exertion layer (`0.25..0.68 Hz` chest/clavicle/head counterweight)
/// 4. Composable posture & upper-body modifiers (rain hunch/shield, tension, startle recoil,
///    sidestep dodge, filming, greeting, nod, verbal snap, confront/flee)
/// 5. Trajectory-driven orientation/stride warping, turn banking, stop-matching, world-space
///    stance foot-locking with soft-knee IK & slope/curb ground conformance + joint limits
/// 6. Per-frame biomechanical telemetry (`NpcPoseTelemetry`)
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
    let dt = inp.dt.clamp(1e-4, 0.10);
    let scale = inp.scale.max(0.5);
    let world_rot = if inp.world_rot.is_finite() && inp.world_rot.length_squared() > 1e-6 {
        inp.world_rot.normalize()
    } else {
        Quat::IDENTITY
    };
    let world_rot_inv = world_rot.inverse();
    let forward_w = world_rot * Vec3::Z;
    let yaw = forward_w.x.atan2(forward_w.z);

    let default_cue = NpcBehaviorCue::default();
    let cue = inp.rich.map_or(&default_cue, |r| &r.behavior);
    let held_prop = inp.rich.map_or(HeldPropKind::None, |r| r.held_prop);
    let reaction = cue.reaction;

    // Normalize incoming base pose via parent-relative local quats & exact FK.
    let base_loc = pose_to_local_quats(base_pose);
    let base_pelvis = base_pose.pos[J_PELVIS];

    // ------------------------------------------------------------------ 0. Initialization & Kinematics
    let was_first_frame = !state.initialized;
    let mut inertialized = false;
    let mut root_yaw_snap = false;
    if was_first_frame {
        state.initialized = true;
        state.citizen_key = inp.citizen_key;
        state.breath_phase = hash01(inp.citizen_key, 0xB8E1) * std::f32::consts::TAU;
        state.last_state_key = inp.state_key;
        state.last_reaction = reaction;
        state.last_dt = dt;
        state.last_world_pos = inp.world_pos;
        state.last_yaw = yaw;
        state.smooth_ground_y = inp.world_pos.y;
        for f in &mut state.feet {
            f.swing_floor_y = inp.world_pos.y;
        }
        state.vel_xz = [forward_w.x * inp.speed, forward_w.z * inp.speed];
        state.yaw_rate = 0.0;
        state.prev_inert_pelvis = base_pelvis;
        state.last_inert_pelvis = base_pelvis;
        state.prev_inert_loc = base_loc;
        state.last_inert_loc = base_loc;
        state.prev_base_loc = base_loc;
        state.prev_final_loc = base_loc;
        state.prev_startle = cue.startle;
        state.inertializer = FullPoseInertializer::default();
        if reaction == NpcReactionKind::BriefNod {
            state.nod_timer = 0.0;
        }
    } else {
        let disp = inp.world_pos - state.last_world_pos;
        let raw_vx = (disp.x / dt).clamp(-9.0, 9.0);
        let raw_vz = (disp.z / dt).clamp(-9.0, 9.0);
        let av = exp_alpha(dt, 0.065);
        state.vel_xz[0] += (raw_vx - state.vel_xz[0]) * av;
        state.vel_xz[1] += (raw_vz - state.vel_xz[1]) * av;

        let dyaw = wrap_angle(yaw - state.last_yaw);
        if dyaw.abs() > 0.65 {
            // Sudden large root-facing snap (e.g. abrupt 180-deg turn step).
            root_yaw_snap = true;
        }
        let raw_yr = (dyaw / dt).clamp(-8.5, 8.5);
        state.yaw_rate += (raw_yr - state.yaw_rate) * exp_alpha(dt, 0.075);

        // Smooth curb / vertical root steps so pelvis glides over sheer curb drops cleanly.
        let gy_alpha = exp_alpha(dt, 0.045);
        state.smooth_ground_y += (inp.world_pos.y - state.smooth_ground_y) * gy_alpha;
        if (inp.world_pos.y - state.smooth_ground_y).abs() > 0.35 {
            state.smooth_ground_y = inp.world_pos.y;
        }

        // Detect discrete clip/reaction switch OR large single-frame base-pose jump.
        let mut max_base_jump = 0.0f32;
        for k in [J_PELVIS, J_SPINE1, J_SPINE2, J_L_THIGH, J_R_THIGH, J_L_UARM, J_R_UARM] {
            let a = quat_to_scaled_axis_short(base_loc[k] * state.prev_base_loc[k].inverse()).length();
            max_base_jump = max_base_jump.max(a);
        }
        let reaction_changed = reaction != state.last_reaction;
        let key_changed = inp.state_key != state.last_state_key;
        if key_changed || reaction_changed || max_base_jump > 0.34 || root_yaw_snap {
            let base_hl = if cue.startle > 0.45 || reaction == NpcReactionKind::ConfrontOrFlee {
                0.095
            } else {
                0.125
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
            if root_yaw_snap {
                for f in &mut state.feet {
                    f.phase = NpcFootPhase::Swing;
                }
            }
            state.last_state_key = inp.state_key;
            state.last_reaction = reaction;
        }
    }
    state.prev_base_loc = base_loc;

    // ------------------------------------------------------------------ 1. Critically-Damped Inertialization
    let mut pose = state.inertializer.apply(base_pelvis, &base_loc, dt, bind);
    state.prev_inert_pelvis = state.last_inert_pelvis;
    state.last_inert_pelvis = pose.pos[J_PELVIS];
    state.prev_inert_loc = state.last_inert_loc;
    state.last_inert_loc = pose_to_local_quats(&pose);

    // ------------------------------------------------------------------ 2. Parse Future Trajectory & Continuous Cues
    let sy = yaw.sin();
    let cy = yaw.cos();
    let local_vx = state.vel_xz[0] * cy - state.vel_xz[1] * sy;
    let local_vz = state.vel_xz[0] * sy + state.vel_xz[1] * cy;

    // Read future_offsets_xz (+0.20, +0.40, +0.60 s) when finite to predict curvature, lateral drift, and braking.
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
        // Upcoming deceleration / curb stop prediction: distance over 0.4..0.6 s drops sharply vs current speed.
        if f1[0].is_finite() && f1[1].is_finite() && inp.speed > 0.65 {
            let l1 = to_loc(f1);
            let seg_late = (l2[0] - l1[0]).hypot(l2[1] - l1[1]) / 0.20;
            let decel_ratio = ((inp.speed - seg_late) / inp.speed.max(0.5)).clamp(0.0, 1.0);
            fut_braking = smoothstep(0.25, 0.85, decel_ratio);
        }
    }

    // Smooth continuous posture/reaction cues so nothing ever pops.
    let want_hunch = cue
        .posture_hunch
        .max(if reaction == NpcReactionKind::RainShelter && held_prop != HeldPropKind::Umbrella { 0.62 } else { 0.0 })
        .clamp(0.0, 1.0);
    let want_tension = cue
        .tension
        .max(match reaction {
            NpcReactionKind::WarySidestep | NpcReactionKind::CrossStreetAvoid => 0.35,
            NpcReactionKind::VerbalSnap | NpcReactionKind::ConfrontOrFlee => 0.65,
            _ => 0.0,
        })
        .clamp(0.0, 1.0);
    let want_sidestep = cue.sidestep_bias.clamp(-1.0, 1.0);

    state.hunch += (want_hunch - state.hunch) * exp_alpha(dt, 0.22);
    state.tension += (want_tension - state.tension) * exp_alpha(dt, 0.18);
    state.sidestep += (want_sidestep - state.sidestep) * exp_alpha(dt, 0.16);

    // Critically-damped startle recoil spring with impulse kick on rising startle.
    let startle_in = cue.startle.clamp(0.0, 1.0);
    if startle_in > state.prev_startle + 0.08 {
        let kick = (startle_in - state.prev_startle).clamp(0.0, 1.0);
        state.recoil_vel = (state.recoil_vel + kick * 5.2).clamp(-6.0, 6.5);
    }
    state.prev_startle = startle_in;
    track_spring_f32(&mut state.recoil, &mut state.recoil_vel, startle_in, 0.15, dt);
    state.recoil = state.recoil.clamp(0.0, 1.15);

    // Smooth reaction upper-body blend weights.
    let free_right = matches!(held_prop, HeldPropKind::None | HeldPropKind::Phone);
    let want_rain_shield = if (reaction == NpcReactionKind::RainShelter || state.hunch > 0.55)
        && held_prop == HeldPropKind::None
    {
        (state.hunch.max(0.65)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let want_film = if reaction == NpcReactionKind::PauseInspectOrFilm && free_right { 1.0 } else { 0.0 };
    let want_greet = if reaction == NpcReactionKind::WarmGreet && held_prop == HeldPropKind::None { 1.0 } else { 0.0 };
    let want_snap = if reaction == NpcReactionKind::VerbalSnap && held_prop == HeldPropKind::None { 1.0 } else { 0.0 };
    let want_confront = if reaction == NpcReactionKind::ConfrontOrFlee
        && inp.speed <= 1.85
        && held_prop == HeldPropKind::None
    {
        1.0
    } else {
        0.0
    };
    state.rain_shield_w += (want_rain_shield - state.rain_shield_w) * exp_alpha(dt, 0.20);
    state.film_w += (want_film - state.film_w) * exp_alpha(dt, 0.18);
    state.greet_w += (want_greet - state.greet_w) * exp_alpha(dt, 0.18);
    state.snap_w += (want_snap - state.snap_w) * exp_alpha(dt, 0.15);
    state.confront_w += (want_confront - state.confront_w) * exp_alpha(dt, 0.18);
    if state.nod_timer >= 0.0 {
        state.nod_timer += dt;
        if state.nod_timer > 0.65 {
            state.nod_timer = -1.0;
        }
    }

    // ------------------------------------------------------------------ 3. Orientation Warping, Turn Banking & Braking
    if !inp.is_seated && !inp.in_car_transfer {
        let want_move_ang = if inp.speed > 0.30 && local_vz > -0.25 {
            let vel_ang = local_vx.atan2(local_vz.max(0.15)).clamp(-0.55, 0.55);
            (vel_ang * 0.65 + fut_lat_angle * 0.35).clamp(-0.58, 0.58)
        } else {
            0.0
        };
        state.move_angle += (want_move_ang - state.move_angle) * exp_alpha(dt, 0.11);

        if state.move_angle.abs() > 0.015 {
            let lower_yaw = state.move_angle * 0.65;
            pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(lower_yaw));
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_y(-lower_yaw * 0.25));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(-lower_yaw * 0.35));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(-lower_yaw * 0.40));
        }

        // Trajectory curvature + yaw-rate banking + anticipatory sidestep bank (+right = +Z roll).
        let speed_gate = (inp.speed / 1.0).clamp(0.0, 1.0);
        let eff_turn_rate = state.yaw_rate * 0.65 + fut_curvature * 0.35;
        let centripetal_bank = -(inp.speed * eff_turn_rate / 9.81 * 0.58 * speed_gate);
        let sidestep_bank = state.sidestep * 0.15;
        let want_bank = (centripetal_bank + sidestep_bank).clamp(-0.26, 0.26);
        track_spring_f32(&mut state.bank_rad, &mut state.bank_vel, want_bank, 0.12, dt);

        // Stop-matching braking lean-back + startle recoil pitch.
        let want_brake = (-0.11 * fut_braking - 0.18 * state.recoil).clamp(-0.22, 0.08);
        track_spring_f32(&mut state.brake_pitch, &mut state.brake_vel, want_brake, 0.12, dt);

        // Sidestep lateral pelvis shift (+right => -X) + startle recoil step-back brace + braking drop.
        let pel_shift = Vec3::new(
            -0.055 * state.sidestep,
            -0.022 * fut_braking - 0.032 * state.recoil.min(1.0),
            -0.048 * state.recoil.min(1.0),
        );
        if pel_shift.length_squared() > 1e-8 {
            for p in &mut pose.pos {
                *p += pel_shift;
            }
        }

        let sidestep_profile_yaw = state.sidestep * 0.16;
        if state.bank_rad.abs() > 1e-4 || state.brake_pitch.abs() > 1e-4 || sidestep_profile_yaw.abs() > 1e-4 {
            for &(joint, w) in &[(J_SPINE, 0.25f32), (J_SPINE1, 0.35), (J_SPINE2, 0.40)] {
                let q = (Quat::from_rotation_z(state.bank_rad * w)
                    * Quat::from_rotation_x(state.brake_pitch * w)
                    * Quat::from_rotation_y(sidestep_profile_yaw * w))
                .normalize();
                pose.rotate_subtree(joint, q);
            }
            // Vestibular horizon stabilization keeps head level.
            let q_stab = (Quat::from_rotation_z(-state.bank_rad * 0.60)
                * Quat::from_rotation_x(-state.brake_pitch * 0.55))
            .normalize();
            pose.rotate_subtree(J_NECK, q_stab);
        }
    }

    // ------------------------------------------------------------------ 4. Composable Posture & Upper-Body Modifiers
    if !inp.is_seated && !inp.in_car_transfer {
        // 4a. Rain / fatigue forward hunch + turtle shoulders.
        if state.hunch > 1e-3 {
            let h_pitch = state.hunch * 0.27;
            for &(joint, w) in &[(J_SPINE, 0.28f32), (J_SPINE1, 0.36), (J_SPINE2, 0.36)] {
                pose.rotate_subtree(joint, Quat::from_rotation_x(h_pitch * w));
            }
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-h_pitch * 0.68));
            let shrug = state.hunch * 0.065;
            pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(shrug));
            pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-shrug));
        }

        // 4b. Guarded raised shoulders + tightened arm carriage (`tension` + `recoil` flinch).
        let guard_shrug = (state.tension * 0.095 + state.recoil.min(1.0) * 0.105).min(0.18);
        if guard_shrug > 1e-3 {
            pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(guard_shrug));
            pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-guard_shrug));
        }
        if state.tension > 0.05 && held_prop == HeldPropKind::None && state.film_w < 0.2 && state.greet_w < 0.2 {
            let mut guarded = pose.clone();
            let chest = guarded.pos[J_SPINE2];
            let pel = guarded.pos[J_PELVIS];
            let tight_l = Vec3::new(0.21, pel.y + 0.06, 0.14);
            let tight_r = Vec3::new(-0.21, pel.y + 0.06, 0.14);
            solve_two_bone_ik(&mut guarded, J_L_UARM, J_L_FARM, J_L_HAND, tight_l, Vec3::new(0.4, -0.5, -0.8));
            solve_two_bone_ik(&mut guarded, J_R_UARM, J_R_FARM, J_R_HAND, tight_r, Vec3::new(-0.4, -0.5, -0.8));
            let _ = chest;
            let mut mask = [0.0f32; LIVE_POSE_JOINTS];
            let tw = (state.tension * 0.42).clamp(0.0, 0.45);
            for k in J_L_UARM..=J_L_HAND {
                mask[k] = tw;
            }
            for k in J_R_UARM..=J_R_HAND {
                mask[k] = tw;
            }
            pose.blend_masked(&guarded, bind, &mask, 0.0);
        }

        // 4c. Startle defensive forearm flinch raise.
        if state.recoil > 0.08 && held_prop == HeldPropKind::None {
            let mut flinch = pose.clone();
            let chest = flinch.pos[J_SPINE2];
            let fl = Vec3::new(0.22, chest.y - 0.04, 0.28);
            let fr = Vec3::new(-0.22, chest.y - 0.04, 0.28);
            solve_two_bone_ik(&mut flinch, J_L_UARM, J_L_FARM, J_L_HAND, fl, Vec3::new(0.45, -0.65, -0.55));
            solve_two_bone_ik(&mut flinch, J_R_UARM, J_R_FARM, J_R_HAND, fr, Vec3::new(-0.45, -0.65, -0.55));
            orient_hand_frame(&mut flinch, false, Vec3::new(-0.15, 0.85, 0.50), Vec3::new(0.0, -0.35, 0.94));
            orient_hand_frame(&mut flinch, true, Vec3::new(0.15, 0.85, 0.50), Vec3::new(0.0, -0.35, 0.94));
            let rw = (state.recoil * 0.78).clamp(0.0, 0.82);
            let mut mask = [0.0f32; LIVE_POSE_JOINTS];
            for k in J_L_CLAV..=J_L_HAND {
                mask[k] = rw;
            }
            for k in J_R_CLAV..=J_R_HAND {
                mask[k] = rw;
            }
            pose.blend_masked(&flinch, bind, &mask, 0.0);
        }

        // 4d. Rain protective forearm/collar shield (right arm raised toward brow/collar).
        if state.rain_shield_w > 0.02 && state.film_w < 0.3 {
            let mut shield = pose.clone();
            let head = shield.pos[J_HEAD];
            let tgt = Vec3::new(-0.14, head.y + 0.03, head.z + 0.16);
            solve_two_bone_ik(&mut shield, J_R_UARM, J_R_FARM, J_R_HAND, tgt, Vec3::new(-0.65, -0.30, 0.40));
            orient_hand_frame(&mut shield, true, Vec3::new(0.70, 0.45, 0.55), Vec3::new(0.25, -0.80, -0.55));
            let mut mask = mask_right_arm();
            let w = (state.rain_shield_w * (1.0 - state.film_w)).clamp(0.0, 1.0);
            for m in &mut mask {
                *m *= w;
            }
            pose.blend_masked(&shield, bind, &mask, 0.0);
        }

        // 4e. Upper-body phone-hold / filming pose (`PauseInspectOrFilm`, composable while walking!).
        if state.film_w > 0.02 {
            let mut film = pose.clone();
            let head = film.pos[J_HEAD];
            let tgt_r = Vec3::new(-0.11, head.y - 0.08, head.z + 0.34);
            solve_two_bone_ik(&mut film, J_R_UARM, J_R_FARM, J_R_HAND, tgt_r, Vec3::new(-0.55, -0.72, -0.35));
            orient_hand_frame(&mut film, true, Vec3::new(0.55, 0.55, 0.62), Vec3::new(0.25, 0.55, -0.79));
            let mut mask = mask_right_arm();
            for m in &mut mask {
                *m *= state.film_w;
            }
            pose.blend_masked(&film, bind, &mask, 0.0);
        }

        // 4f. Warm greeting wave (`WarmGreet`).
        if state.greet_w > 0.02 {
            let mut greet = pose.clone();
            let head = greet.pos[J_HEAD];
            let wave = (inp.time as f32 * 7.5).sin();
            let tgt_r = Vec3::new(-0.29 + wave * 0.06, head.y - 0.02 + wave.abs() * 0.02, head.z + 0.22);
            solve_two_bone_ik(&mut greet, J_R_UARM, J_R_FARM, J_R_HAND, tgt_r, Vec3::new(-0.75, -0.55, -0.30));
            orient_hand_frame(&mut greet, true, Vec3::new(-0.15 + wave * 0.25, 0.96, 0.15), Vec3::new(0.10, -0.15, 0.98));
            let mut mask = mask_right_arm();
            for m in &mut mask {
                *m *= state.greet_w;
            }
            pose.blend_masked(&greet, bind, &mask, 0.0);
        }

        // 4g. Crisp irritated verbal snap (`VerbalSnap`).
        if state.snap_w > 0.02 {
            let mut snap = pose.clone();
            let chest = snap.pos[J_SPINE2];
            let beat = (inp.time as f32 * 9.0).sin().max(0.0);
            let tgt_r = Vec3::new(-0.20, chest.y + 0.03 + beat * 0.04, chest.z + 0.34 + beat * 0.04);
            solve_two_bone_ik(&mut snap, J_R_UARM, J_R_FARM, J_R_HAND, tgt_r, Vec3::new(-0.55, -0.68, -0.45));
            let mut mask = mask_right_arm();
            for m in &mut mask {
                *m *= state.snap_w;
            }
            pose.blend_masked(&snap, bind, &mask, 0.0);
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x(0.07 * state.snap_w));
        }

        // 4h. Stationary confrontational stance (`ConfrontOrFlee` when not fleeing).
        if state.confront_w > 0.02 {
            let mut conf = pose.clone();
            let chest = conf.pos[J_SPINE2];
            let tl = Vec3::new(0.24, chest.y - 0.10, chest.z + 0.25);
            let tr = Vec3::new(-0.24, chest.y - 0.10, chest.z + 0.25);
            solve_two_bone_ik(&mut conf, J_L_UARM, J_L_FARM, J_L_HAND, tl, Vec3::new(0.55, -0.60, -0.55));
            solve_two_bone_ik(&mut conf, J_R_UARM, J_R_FARM, J_R_HAND, tr, Vec3::new(-0.55, -0.60, -0.55));
            conf.rotate_subtree(J_SPINE1, Quat::from_rotation_x(0.07));
            let mut mask = mask_upper_body();
            // Keep head/neck free for the anticipation gaze layer below.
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
    }

    // ------------------------------------------------------------------ 5. Unified Breathing & Exertion Layer
    let speed_exert = smoothstep(1.5, 4.5, inp.speed) * 0.85;
    let rich_exert = inp.rich.map_or(0.0, |r| {
        r.behavior.exertion.max(r.stress * 0.55).max(r.arousal * 0.45)
    });
    let want_exert = speed_exert.max(rich_exert).clamp(0.0, 1.0);
    let ex_tau = if want_exert > state.exertion { 0.35 } else { 1.40 };
    state.exertion += (want_exert - state.exertion) * exp_alpha(dt, ex_tau);

    let calm_hz = 0.25 + hash01(inp.citizen_key, 0xB8E4) * 0.025;
    let breath_hz = (calm_hz + (0.68 - calm_hz) * state.exertion).clamp(0.25, 0.68);
    state.breath_phase = (state.breath_phase + dt * breath_hz * std::f32::consts::TAU).rem_euclid(std::f32::consts::TAU);
    let breath_inhale = (0.5 + 0.5 * state.breath_phase.sin()).powf(1.35);

    // Measure anterior ribcage (sternum point 0.13 m ahead of J_SPINE2) before vs after breathing.
    let sternum_off = Vec3::new(0.0, 0.0, 0.13);
    let sternum_y_before = (pose.pos[J_SPINE2] + pose.dq[J_SPINE2] * sternum_off).y;
    let breath_scale = 1.0 + 1.85 * state.exertion;
    let s1_pitch = -0.0085 * breath_scale * breath_inhale;
    let s2_pitch = -0.0155 * breath_scale * breath_inhale;
    let clav_lift = 0.015 * breath_scale * breath_inhale;
    let head_counter = -(s1_pitch + s2_pitch) * 0.82;

    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(s1_pitch));
    pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x(s2_pitch));
    pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(clav_lift));
    pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-clav_lift));
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(head_counter));

    let sternum_y_after = (pose.pos[J_SPINE2] + pose.dq[J_SPINE2] * sternum_off).y;
    let breath_chest_lift_mm = ((sternum_y_after - sternum_y_before) * scale * 1000.0).max(0.0);

    // ------------------------------------------------------------------ 6. Eyes -> Head -> Shoulders Anticipation Chain
    let mut want_total_yaw = 0.0f32;
    let mut want_total_pitch = 0.0f32;
    let mut target_side_hint: Option<f32> = None;

    if let Some(rich) = inp.rich {
        let use_alert = rich.behavior.alert_weight > 0.02
            && rich.behavior.alert_target[0].is_finite()
            && rich.behavior.alert_target[2].is_finite();
        let use_look = rich.look_at_weight > 0.02
            && rich.look_at[0].is_finite()
            && rich.look_at[2].is_finite();
        let chosen = if use_alert {
            Some((rich.behavior.alert_target, rich.behavior.alert_weight))
        } else if use_look {
            Some((rich.look_at, rich.look_at_weight))
        } else {
            None
        };
        if let Some((raw_tgt, raw_w)) = chosen {
            let tx = inp.region_origin[0] as f32 + raw_tgt[0];
            let tz = inp.region_origin[1] as f32 + raw_tgt[2];
            let ty = if raw_tgt[1].is_finite() {
                if rich.interior_y.is_finite() {
                    raw_tgt[1]
                } else {
                    inp.world_pos.y + raw_tgt[1]
                }
            } else {
                inp.world_pos.y + 1.62 * scale
            };
            let world_tgt = Vec3::new(tx, ty, tz);
            let eye_mid_body = 0.5 * (pose.pos[J_LEYE] + pose.pos[J_REYE]);
            let eye_mid_world = inp.world_pos + world_rot * (eye_mid_body * scale);
            let to_tgt_body = world_rot_inv * (world_tgt - eye_mid_world);
            let raw_yaw = to_tgt_body.x.atan2(to_tgt_body.z);
            let horiz = to_tgt_body.x.hypot(to_tgt_body.z).max(0.05);
            let raw_pitch = to_tgt_body.y.atan2(horiz);
            target_side_hint = Some(if raw_yaw >= 0.0 { 1.0 } else { -1.0 });
            let w = raw_w.clamp(0.0, 1.0);
            if raw_yaw.abs() <= 2.35 {
                want_total_yaw = (raw_yaw * w).clamp(-1.40, 1.40);
                want_total_pitch = (raw_pitch * w).clamp(-0.42, 0.38);
            } else if rich.behavior.glance_back > 0.1 {
                // Target directly behind while vigilant -> look over the nearer shoulder.
                let side = if raw_yaw >= 0.0 { 1.0 } else { -1.0 };
                want_total_yaw = side * 1.25 * w;
                want_total_pitch = (raw_pitch * 0.5 * w).clamp(-0.30, 0.25);
            }
        }
    }

    // Natural `glance_back` over-the-shoulder check oscillation when tailed (`glance_back > 0.1`).
    let gb = cue.glance_back.clamp(0.0, 1.0);
    let mut glance_pulse = 0.0f32;
    if gb > 0.10 {
        if !state.glance_active {
            state.glance_active = true;
            state.glance_timer = 0.0;
        } else {
            state.glance_timer += dt;
        }
        let period = 2.45 + hash01(inp.citizen_key, 0x61A7) * 0.65;
        let u = (state.glance_timer % period) / period;
        // Crisp 0.9 s over-the-shoulder check shortly after tailing begins, then repeats periodically.
        glance_pulse = if u < 0.12 {
            smoothstep(0.0, 0.12, u)
        } else if u < 0.28 {
            1.0
        } else if u < 0.44 {
            1.0 - smoothstep(0.28, 0.44, u)
        } else {
            0.0
        };
        if glance_pulse > 1e-3 {
            let side = target_side_hint.unwrap_or_else(|| {
                if hash01(inp.citizen_key, 0x61A9) < 0.5 { 1.0 } else { -1.0 }
            });
            let glance_yaw = side * (1.28 * gb * glance_pulse);
            if glance_yaw.abs() > want_total_yaw.abs() {
                want_total_yaw = glance_yaw;
            }
        }
    } else {
        state.glance_active = false;
        state.glance_timer = 0.0;
    }

    // Add subtle BriefNod pitch pulse when active.
    let nod_pitch_rad = if state.nod_timer >= 0.0 {
        let u = (state.nod_timer / 0.55).clamp(0.0, 1.0);
        // Downward nod (+X = pitch down, so negative want_total_pitch).
        -(u * std::f32::consts::PI).sin().powf(1.4) * 0.22
    } else {
        0.0
    };

    // 3-tier hierarchical lagged tracking:
    //   Eyes:      tau = 0.08 s (fastest, main-sequence saccade rate cap)
    //   Head/Neck: tau = 0.22 s (natural damped follow)
    //   Shoulders: tau = 0.40 s (subtle upper-spine follow)
    let shoulder_share = 0.24 + 0.08 * glance_pulse;
    let want_shoulder_yaw = (want_total_yaw * shoulder_share).clamp(-0.38, 0.38);
    let want_head_body_yaw = (want_total_yaw * 0.84).clamp(-1.05, 1.05);
    let want_head_body_pitch = (want_total_pitch * 0.78 + nod_pitch_rad).clamp(-0.42, 0.36);

    let eye_step_yaw = ((want_total_yaw - state.eye_body_yaw) * exp_alpha(dt, TAU_EYE_S))
        .clamp(-MAX_EYE_RATE_RAD_S * dt, MAX_EYE_RATE_RAD_S * dt);
    let eye_step_pitch = ((want_total_pitch + nod_pitch_rad * 0.5 - state.eye_body_pitch) * exp_alpha(dt, TAU_EYE_S))
        .clamp(-MAX_EYE_RATE_RAD_S * dt, MAX_EYE_RATE_RAD_S * dt);
    state.eye_body_yaw += eye_step_yaw;
    state.eye_body_pitch += eye_step_pitch;

    state.head_body_yaw += (want_head_body_yaw - state.head_body_yaw) * exp_alpha(dt, TAU_HEAD_S);
    state.head_body_pitch += (want_head_body_pitch - state.head_body_pitch) * exp_alpha(dt, TAU_HEAD_S);
    state.shoulder_yaw += (want_shoulder_yaw - state.shoulder_yaw) * exp_alpha(dt, TAU_SHOULDER_S);

    // Apply upper-spine shoulder turn.
    if state.shoulder_yaw.abs() > 1e-4 {
        pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(state.shoulder_yaw * 0.40));
        pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(state.shoulder_yaw * 0.60));
    }
    // Apply neck + head turn (relative to shoulders, with physiological SCM counter-roll).
    let head_rel_yaw = (state.head_body_yaw - state.shoulder_yaw).clamp(-0.88, 0.88);
    let head_rel_pitch = state.head_body_pitch.clamp(-0.42, 0.36);
    if head_rel_yaw.abs() > 1e-4 || head_rel_pitch.abs() > 1e-4 {
        let scm_roll = -head_rel_yaw * 0.065;
        let q_neck = (Quat::from_rotation_y(head_rel_yaw * 0.38)
            * Quat::from_rotation_x(-head_rel_pitch * 0.38)
            * Quat::from_rotation_z(scm_roll))
        .normalize();
        let q_head = (Quat::from_rotation_y(head_rel_yaw * 0.62)
            * Quat::from_rotation_x(-head_rel_pitch * 0.62)
            * Quat::from_rotation_z(-scm_roll * 0.55))
        .normalize();
        pose.rotate_subtree(J_NECK, q_neck);
        pose.rotate_subtree(J_HEAD, q_head);
    }

    // Apply VOR residual eye rotation directly onto `J_LEYE` / `J_REYE` in head-local space.
    let eye_in_head_yaw = (state.eye_body_yaw - state.head_body_yaw).clamp(-0.34, 0.34);
    let eye_in_head_pitch = (state.eye_body_pitch - state.head_body_pitch).clamp(-0.20, 0.18);
    if eye_in_head_yaw.abs() > 1e-4 || eye_in_head_pitch.abs() > 1e-4 {
        let q_h = pose.dq[J_HEAD];
        let q_h_inv = q_h.inverse();
        let q_eye_loc = (Quat::from_rotation_y(eye_in_head_yaw)
            * Quat::from_rotation_x(-eye_in_head_pitch))
        .normalize();
        let q_eye_world = (q_h * q_eye_loc * q_h_inv).normalize();
        pose.rotate_subtree(J_LEYE, q_eye_world);
        pose.rotate_subtree(J_REYE, q_eye_world);
    }

    // Realized body-relative yaws for telemetry (reflecting physical eyeball socket clamp!).
    let realized_eye_yaw = state.head_body_yaw + eye_in_head_yaw;
    let realized_head_yaw = state.shoulder_yaw + head_rel_yaw;
    let realized_shoulder_yaw = state.shoulder_yaw;

    // ------------------------------------------------------------------ 7. World-Space Stance Foot-Lock & Slope/Curb IK
    let mut l_contact = false;
    let mut r_contact = false;
    let mut planted_slide_cm = 0.0f32;
    let mut ground_err_cm = 0.0f32;

    let sample_ground = |wx: f64, wz: f64| -> f32 {
        if inp.flat_interior {
            inp.world_pos.y
        } else {
            ground_fn(wx, wz) as f32
        }
    };

    if !inp.is_seated && !inp.in_car_transfer {
        // Record intrinsic animation foot lift BEFORE applying curb glide offset so a
        // sudden curb step on `world_pos.y` never falsely triggers stance in mid-swing!
        let intrinsic_lift = [
            (pose.pos[J_L_FOOT].y - bind[J_L_FOOT][1]).max(0.0),
            (pose.pos[J_R_FOOT].y - bind[J_R_FOOT][1]).max(0.0),
        ];

        // Apply smooth curb pelvis glide offset.
        let curb_glide_dy = ((state.smooth_ground_y - inp.world_pos.y) / scale).clamp(-0.22, 0.22);
        if curb_glide_dy.abs() > 1e-4 {
            for p in &mut pose.pos {
                p.y += curb_glide_dy;
            }
        }

        let leg_defs = [
            (J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE, 1.0f32),
            (J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE, -1.0f32),
        ];

        let sharp_pivot = state.yaw_rate.abs() > 1.8;
        let standing = inp.speed < 0.14;
        if sharp_pivot && standing {
            // Alternate pivot-step foot during rapid turn-in-place so one foot stays planted while the other steps.
            let cycle_idx = ((inp.time * 3.2).floor() as usize) & 1;
            state.pivot_step_toggle = cycle_idx;
        }

        let mut target_local = [pose.pos[J_L_FOOT], pose.pos[J_R_FOOT]];
        let mut target_world_gy = [inp.world_pos.y; 2];
        let mut ground_normals_local = [Vec3::Y; 2];
        let mut active_contacts = [false; 2];

        for (idx, &(thigh, calf, foot, toe, _side_sign)) in leg_defs.iter().enumerate() {
            let mut anim_foot = pose.pos[foot];
            let bind_ankle_y = bind[foot][1];
            let lift = intrinsic_lift[idx];

            // Subtle lateral swing-foot landing offset when dodging (`sidestep_bias`).
            if lift > 0.025 && state.sidestep.abs() > 0.05 {
                let swing_w = smoothstep(0.025, 0.075, lift);
                anim_foot.x += -0.075 * state.sidestep * swing_w;
            }

            let anim_foot_w = inp.world_pos + world_rot * (anim_foot * scale);

            // Determine whether this foot wants ground stance contact (tight 9 mm touchdown,
            // 16 mm liftoff hysteresis so touchdown never drops the foot abruptly).
            let want_stance = if standing {
                if sharp_pivot {
                    idx != state.pivot_step_toggle
                } else {
                    true
                }
            } else if state.feet[idx].phase == NpcFootPhase::Stance {
                lift < 0.016
            } else {
                lift < 0.009
            };

            let st = &mut state.feet[idx];
            if !want_stance {
                st.released_until_swing = false;
            }
            // Also allow re-anchoring cleanly once standing still and previous lock has finished releasing.
            if standing && !sharp_pivot && st.lock_weight < 0.05 {
                st.released_until_swing = false;
            }
            let allow_enter_stance = want_stance && !st.released_until_swing && st.lock_weight < 0.15;
            match (st.phase, want_stance) {
                (NpcFootPhase::Swing, true) if allow_enter_stance => {
                    // Zero-onset-slip immediate world anchor snap on touchdown!
                    st.phase = NpcFootPhase::Stance;
                    st.anchor_xz = [anim_foot_w.x, anim_foot_w.z];
                    st.touchdown_xz = [anim_foot_w.x, anim_foot_w.z];
                    st.lock_weight = 1.0;
                    st.stance_time = 0.0;
                }
                (NpcFootPhase::Stance, true) => {
                    st.stance_time += dt;
                }
                (NpcFootPhase::Stance, false) => {
                    st.phase = NpcFootPhase::Swing;
                }
                _ => {}
            }

            // Release stance cleanly if world anchor drifts beyond comfortable anatomical leg reach
            // or if a sharp turn twists the stance anchor across the pelvis midline.
            if st.phase == NpcFootPhase::Stance {
                let drift = (st.anchor_xz[0] - anim_foot_w.x).hypot(st.anchor_xz[1] - anim_foot_w.z);
                let max_drift = if sharp_pivot {
                    0.16 * scale
                } else if inp.speed > 3.2 {
                    0.24 * scale
                } else {
                    0.30 * scale
                };
                // Also check direct horizontal distance from hip to anchor against 66% of total leg length.
                let hip_w = inp.world_pos + world_rot * (pose.pos[thigh] * scale);
                let l1 = (pose.pos[calf] - pose.pos[thigh]).length() * scale;
                let l2 = (pose.pos[foot] - pose.pos[calf]).length() * scale;
                let hip_horiz = (st.anchor_xz[0] - hip_w.x).hypot(st.anchor_xz[1] - hip_w.z);
                if drift > max_drift || hip_horiz > (l1 + l2) * 0.64 {
                    st.phase = NpcFootPhase::Swing;
                    st.released_until_swing = true;
                }
            }

            // Instant lock engagement on touchdown; smooth velocity-capped release during swing.
            if st.phase == NpcFootPhase::Stance {
                st.lock_weight = 1.0;
                st.slope_weight += (0.85 - st.slope_weight) * exp_alpha(dt, 0.055);
                active_contacts[idx] = true;
            } else {
                let al = exp_alpha(dt, 0.072);
                let step_dw = ((0.0 - st.lock_weight) * al).clamp(-0.12, 0.12);
                st.lock_weight = (st.lock_weight + step_dw).clamp(0.0, 1.0);
                st.slope_weight += (0.0 - st.slope_weight) * exp_alpha(dt, 0.055);
                active_contacts[idx] = false;
            }

            // Blend world XZ toward anchor by `lock_weight` (exact anchor when Stance!).
            let lock_x = anim_foot_w.x + (st.anchor_xz[0] - anim_foot_w.x) * st.lock_weight;
            let lock_z = anim_foot_w.z + (st.anchor_xz[1] - anim_foot_w.z) * st.lock_weight;
            let gy = sample_ground(lock_x as f64, lock_z as f64);
            target_world_gy[idx] = gy;

            // Smooth anticipatory curb lookahead during swing so approaching a vertical curb lifts
            // the swing foot smoothly ahead of the riser instead of snapping upward at the edge.
            let look_gy = if !active_contacts[idx] && !inp.flat_interior && inp.speed > 0.25 {
                let g1 = sample_ground((lock_x + forward_w.x * 0.22) as f64, (lock_z + forward_w.z * 0.22) as f64);
                let g2 = sample_ground((lock_x + forward_w.x * 0.42) as f64, (lock_z + forward_w.z * 0.42) as f64);
                gy.max(g1).max(g2)
            } else {
                gy
            };
            st.swing_floor_y += (look_gy - st.swing_floor_y) * exp_alpha(dt, 0.055);

            let world_ankle_y = if active_contacts[idx] {
                st.swing_floor_y = gy;
                gy + bind_ankle_y * scale
            } else {
                // Continuous ground clearance during swing (exact `bind_ankle_y` floor, zero touchdown step!).
                let raw_y = anim_foot_w.y;
                let min_clear_y = st.swing_floor_y.max(gy) + bind_ankle_y * scale;
                raw_y.max(min_clear_y)
            };

            let world_tgt = Vec3::new(lock_x, world_ankle_y, lock_z);
            target_local[idx] = world_rot_inv * ((world_tgt - inp.world_pos) / scale);

            // Sample local terrain normal under planted foot for sole conformance.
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
        }

        // Exact reach-feasibility pelvis vertical adjustment so EVERY planted foot reaches its
        // exact ground/slope/curb surface cleanly without stretching the knee straight!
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
                    let need_drop = (max_dy - dy).clamp(-0.38, 0.0);
                    want_drop = want_drop.min(need_drop);
                }
            }
        }
        // Smooth asymmetric tracking (fast downward absorption to maintain exact ground lock,
        // gentle upward recovery so pelvis and knees never pop!).
        let drop_tau = if want_drop < state.pelvis_drop { 0.026 } else { 0.090 };
        state.pelvis_drop += (want_drop - state.pelvis_drop) * exp_alpha(dt, drop_tau);
        // Hard safety floor only if a sudden curb drop would exceed physical leg reach (0.990 * (l1+l2)).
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
                    state.pelvis_drop = (state.pelvis_drop + extra).clamp(-0.38, 0.0);
                }
            }
        }
        if state.pelvis_drop.abs() > 1e-4 {
            for p in &mut pose.pos {
                p.y += state.pelvis_drop;
            }
        }

        // Solve soft-limit 2-bone leg IK on both legs + smooth slope sole conformance.
        for (idx, &(thigh, calf, foot, _toe, side_sign)) in leg_defs.iter().enumerate() {
            solve_soft_leg_ik(&mut pose, thigh, calf, foot, target_local[idx], side_sign);
            let n_loc = ground_normals_local[idx];
            let sw = state.feet[idx].slope_weight;
            if sw > 0.01 && (1.0 - n_loc.y) > 1e-4 {
                let q_slope = Quat::from_rotation_arc(Vec3::Y, n_loc).normalize();
                pose.rotate_subtree(foot, Quat::IDENTITY.slerp(q_slope, sw).normalize());
            }
        }

        l_contact = active_contacts[0];
        r_contact = active_contacts[1];

        // Measure exact post-IK world foot contact slide & ground error.
        for (idx, &foot) in [J_L_FOOT, J_R_FOOT].iter().enumerate() {
            if active_contacts[idx] {
                let ankle_w = inp.world_pos + world_rot * (pose.pos[foot] * scale);
                let sole_y = ankle_w.y - bind[foot][1] * scale;
                let gy = sample_ground(ankle_w.x as f64, ankle_w.z as f64);
                let err_cm = (sole_y - gy).abs() * 100.0;
                ground_err_cm = ground_err_cm.max(err_cm);

                let td = state.feet[idx].touchdown_xz;
                let slide_cm = (ankle_w.x - td[0]).hypot(ankle_w.z - td[1]) * 100.0;
                planted_slide_cm = planted_slide_cm.max(slide_cm);
            }
        }
    } else {
        for f in &mut state.feet {
            f.phase = NpcFootPhase::Swing;
            f.lock_weight = 0.0;
        }
        state.pelvis_drop = 0.0;
    }

    // ------------------------------------------------------------------ 8. Anatomical Joint Clamps & Final Exact FK
    enforce_anatomical_joint_limits(&mut pose);
    pose.solve_fk(bind);

    // Parent-relative angular-velocity measurement (and protective non-stance slew guard if needed).
    let mut final_loc = pose_to_local_quats(&pose);
    let mut max_joint_vel_deg_s = 0.0f32;
    let max_non_stance_rad = (780.0f32).to_radians() * dt;
    let mut slew_applied = false;
    if !was_first_frame {
        for k in 0..LIVE_POSE_JOINTS {
            let is_planted_leg = (l_contact && matches!(k, J_L_THIGH | J_L_CALF | J_L_FOOT | J_L_TOE))
                || (r_contact && matches!(k, J_R_THIGH | J_R_CALF | J_R_FOOT | J_R_TOE));
            let d = (state.prev_final_loc[k].inverse() * final_loc[k]).normalize();
            let ang = 2.0 * d.w.abs().min(1.0).acos();
            if !is_planted_leg && ang > max_non_stance_rad && ang > 1e-5 {
                let b = if state.prev_final_loc[k].dot(final_loc[k]) < 0.0 {
                    -final_loc[k]
                } else {
                    final_loc[k]
                };
                final_loc[k] = state.prev_final_loc[k].slerp(b, max_non_stance_rad / ang).normalize();
                slew_applied = true;
            }
        }
        if slew_applied {
            pose = pose_from_local_quats(pose.pos[J_PELVIS], &final_loc, bind);
            enforce_anatomical_joint_limits(&mut pose);
            pose.solve_fk(bind);
            final_loc = pose_to_local_quats(&pose);
        }
        for k in 0..LIVE_POSE_JOINTS {
            let d = (state.prev_final_loc[k].inverse() * final_loc[k]).normalize();
            let ang_deg = (2.0 * d.w.abs().min(1.0).acos()).to_degrees();
            max_joint_vel_deg_s = max_joint_vel_deg_s.max(ang_deg / dt);
        }
    }

    // ------------------------------------------------------------------ 9. Telemetry
    let l_ankle_w = inp.world_pos + world_rot * (pose.pos[J_L_FOOT] * scale);
    let r_ankle_w = inp.world_pos + world_rot * (pose.pos[J_R_FOOT] * scale);
    let l_sole_w = [l_ankle_w.x, l_ankle_w.y - bind[J_L_FOOT][1] * scale, l_ankle_w.z];
    let r_sole_w = [r_ankle_w.x, r_ankle_w.y - bind[J_R_FOOT][1] * scale, r_ankle_w.z];

    let telemetry = NpcPoseTelemetry {
        time_s: inp.time,
        dt_s: dt,
        l_foot_world: l_sole_w,
        r_foot_world: r_sole_w,
        l_contact,
        r_contact,
        planted_foot_slide_cm: planted_slide_cm,
        ground_err_cm,
        max_bone_drift_mm: max_bone_length_drift_mm(&pose, bind),
        max_joint_vel_deg_s,
        hyper_ext_count: count_hyper_extensions(&pose),
        eye_yaw_deg: realized_eye_yaw.to_degrees(),
        head_yaw_deg: realized_head_yaw.to_degrees(),
        shoulder_yaw_deg: realized_shoulder_yaw.to_degrees(),
        breath_chest_lift_mm,
        breath_hz,
        breath_inhale,
        exertion: state.exertion,
        tension: state.tension,
        startle_recoil: state.recoil.clamp(0.0, 1.0),
        inertialized,
    };

    state.prev_final_loc = final_loc;
    state.last_dt = dt;
    state.last_world_pos = inp.world_pos;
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
                let drift = max_bone_length_drift_mm(&pose, &bind);
                assert!(drift < 0.05, "spd={spd} ph={ph}: bone drift {drift} mm");
                assert_eq!(count_hyper_extensions(&pose), 0, "spd={spd} ph={ph}: hyper extension");
            }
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
        // Target 45 deg to the left (+X, +Z) at eye height.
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
            let (_pose, tel) = step_npc_pose(&mut state, &base, &bind, &inp, |_, _| 0.0);
            frames.push(tel);
        }
        let last = frames.last().unwrap();
        let eye_half = last.eye_yaw_deg * 0.5;
        let head_half = last.head_yaw_deg * 0.5;
        let sh_half = last.shoulder_yaw_deg * 0.5;
        assert!(eye_half > 15.0 && head_half > 12.0 && sh_half > 4.0, "steady yaws: {last:?}");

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
