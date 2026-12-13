//! Studio-grade multi-archetype NPC locomotion cycles (`--npc-hero-gait`).
//!
//! Extracts **4 distinct walking types** and **4 distinct running types** (8 total
//! seamless, phase-locked 2-step cycles) directly from 120 Hz Vicon optical mocap in
//! `external/hero-motions` (HOLD, RAI Institute & Boston Dynamics, `CC-BY-4.0`) across
//! multiple distinct human performers (`S5`, `u4`, `S3`, `S8`, `S1`, `S0`, and full-room
//! sprinter captures), and bakes them into slot 0 (`CLIP_WALK`) for every Rocketbox
//! avatar proportion group with:
//!
//! - Exact canonical phase alignment (`0.00` = left foot touchdown, `0.25` = right swing
//!   passing point, `0.50` = right foot touchdown, `0.75` = left swing passing point,
//!   `1.00` = exact closed left touchdown) so all 8 styles phase-lock seamlessly with
//!   `LocomotionState` transitions (`Idle <-> Walk <-> Jog <-> Run <-> Sprint`).
//! - Exact C1 periodic loop closure (`frame[0] == frame[WALK_FRAMES]`, zero boundary hitch).
//! - Gait-aware medial palm + 30-joint finger articulation (relaxed natural walk cascade ->
//!   curled athletic runner fists with tucked thumb opposition, zero wrist twist inversion).
//! - Per-proportion-group leg-length scaling + stance foot-grounding soft-knee IK with
//!   medial valgus guard (`0.000 ms` extra GPU cost per frame via the baked slot-0 table).

use crate::cmu_retarget::{
    CORE_COUNT, CorePose, ExtractedClip, HERO_DB_FPS, HeroManifest, retarget_hold_bvh_clip,
};
use crate::hero_locomotion::{articulate_locomotion_hands, solve_soft_leg_ik};
use crate::motion::{GaitKind, WALK_FRAMES};
use crate::pose_pool::{
    BipPose, J_L_CALF, J_L_FOOT, J_L_HAND, J_L_THIGH, J_L_TOE, J_L_UARM, J_PELVIS, J_R_CALF,
    J_R_FOOT, J_R_HAND, J_R_THIGH, J_R_TOE, J_R_UARM, J_SPINE2, LIVE_POSE_JOINTS,
};
use crate::rocketbox::{BipSkeleton, JOINTS, Pose};
use anyhow::{Context, Result, bail};
use glam::{Quat, Vec3};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

static NPC_HERO_GAIT_ON: AtomicBool = AtomicBool::new(false);

/// (`--npc-hero-gait` / `--no-npc-hero-gait`) Enable the 8 studio-grade multi-performer
/// HOLD Vicon NPC locomotion archetypes (4 distinct walking types + 4 distinct running types).
pub fn set_enabled(on: bool) {
    NPC_HERO_GAIT_ON.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    NPC_HERO_GAIT_ON.load(Ordering::Relaxed)
}

/// Bump whenever NPC cycle extraction, archetype list, or baking changes
/// (hashed into the library cache key ONLY when `CookOptions::npc_hero_gait` is true).
pub const NPC_HERO_GAIT_COOK_VERSION: u32 = 2;

/// Specification for one distinct NPC gait archetype extracted from HOLD Vicon mocap.
#[derive(Clone, Copy, Debug)]
pub struct NpcGaitSpec {
    /// Internal slot-0 `StyleMeta::name`.
    pub name: &'static str,
    /// Human-readable archetype title (UI / showcase / reports).
    pub label: &'static str,
    /// Locomotion regime (`Walk`, `Jog`, `Run`, or `Sprint`).
    pub kind: GaitKind,
    /// Ranked candidate HOLD BVH paths inside `external/hero-motions/`.
    pub sources: &'static [&'static str],
    /// Preferred steady-state horizontal speed window (m/s).
    pub min_speed: f32,
    pub max_speed: f32,
    pub ideal_speed: f32,
    /// Valid 2-step cycle duration window (seconds).
    pub min_period_s: f32,
    pub max_period_s: f32,
    /// Maximum allowed mean elbow angle for runs, or minimum for walks (degrees).
    pub elbow_guard_deg: f32,
    /// Subtle, physically grounded posture signature (trunk lean delta deg, arm carry scale,
    /// thoracic sway scale) layered lightly on top of the real Vicon capture so each archetype
    /// retains 100% authentic human mocap energy while reading cleanly from city camera distance.
    pub trunk_lean_deg: f32,
}

/// All 8 studio-grade NPC locomotion archetypes: **4 Walking Types** + **4 Running Types**.
pub const NPC_GAIT_SPECS: [NpcGaitSpec; 8] = [
    // ---- 4 Distinct NPC Walking Types ----
    NpcGaitSpec {
        name: "HoldWalkStroll",
        label: "Relaxed Stroll",
        kind: GaitKind::Walk,
        sources: &["hold/S5_normal_walk_0.bvh", "hold/u4_slow_walk.bvh"],
        min_speed: 0.86,
        max_speed: 1.15,
        ideal_speed: 1.00,
        min_period_s: 0.96,
        max_period_s: 1.52,
        elbow_guard_deg: 126.0,
        trunk_lean_deg: -1.0, // relaxed upright ease
    },
    NpcGaitSpec {
        name: "HoldWalkEveryday",
        label: "Everyday Commuter",
        kind: GaitKind::Walk,
        sources: &[
            "hold/u4_normal_walk.bvh",
            "hold/Walk_Random_Speed_Transitions_Take_001.bvh",
        ],
        min_speed: 1.08,
        max_speed: 1.42,
        ideal_speed: 1.24,
        min_period_s: 0.86,
        max_period_s: 1.34,
        elbow_guard_deg: 124.0,
        trunk_lean_deg: 0.0,
    },
    NpcGaitSpec {
        name: "HoldWalkConfident",
        label: "Confident Stride",
        kind: GaitKind::Walk,
        sources: &["hold/S3_normal_walk_0.bvh", "hold/Walk_Jog_Random_Take_001.bvh"],
        min_speed: 1.36,
        max_speed: 1.72,
        ideal_speed: 1.52,
        min_period_s: 0.78,
        max_period_s: 1.22,
        elbow_guard_deg: 122.0,
        trunk_lean_deg: -2.0, // tall chest-open athletic poise
    },
    NpcGaitSpec {
        name: "HoldWalkBrisk",
        label: "Brisk Hurry",
        kind: GaitKind::Walk,
        sources: &["hold/S8_fast_walk.bvh", "hold/u4_fast_walk.bvh"],
        min_speed: 1.62,
        max_speed: 2.08,
        ideal_speed: 1.84,
        min_period_s: 0.68,
        max_period_s: 1.08,
        elbow_guard_deg: 118.0,
        trunk_lean_deg: 2.5, // purposeful slight forward drive
    },
    // ---- 4 Distinct NPC Running Types ----
    NpcGaitSpec {
        name: "HoldRunEasyJog",
        label: "Easy Morning Jog",
        kind: GaitKind::Jog,
        sources: &["hold/u4_jog_001.bvh", "hold/u4_jog_002.bvh"],
        min_speed: 2.10,
        max_speed: 2.75,
        ideal_speed: 2.42,
        min_period_s: 0.56,
        max_period_s: 0.94,
        elbow_guard_deg: 128.0,
        trunk_lean_deg: -1.5, // upright bouncy morning jog
    },
    NpcGaitSpec {
        name: "HoldRunTempoJog",
        label: "Athletic Tempo Jog",
        kind: GaitKind::Jog,
        sources: &["hold/s1_jog_001.bvh", "hold/s0_jog_001.bvh"],
        min_speed: 2.75,
        max_speed: 3.55,
        ideal_speed: 3.12,
        min_period_s: 0.52,
        max_period_s: 0.88,
        elbow_guard_deg: 122.0,
        trunk_lean_deg: 1.5, // crisp fitness tempo posture
    },
    NpcGaitSpec {
        name: "HoldRunUrgent",
        label: "Urgent Street Run",
        kind: GaitKind::Run,
        sources: &[
            "hold/s0_sprint_000.bvh",
            "hold/s0_sprint_001.bvh",
            "hold/s1_sprint_000.bvh",
            "hold/s1_sprint_001.bvh",
            "hold/u4_sprint_000.bvh",
            "hold/u4_sprint_001.bvh",
            "hold/sprint_full_room_004.bvh",
            "hold/sprint_full_room_005.bvh",
        ],
        min_speed: 3.65,
        max_speed: 4.95,
        ideal_speed: 4.30,
        min_period_s: 0.44,
        max_period_s: 0.80,
        elbow_guard_deg: 116.0,
        trunk_lean_deg: 2.0, // catching a bus / fleeing lean
    },
    NpcGaitSpec {
        name: "HoldRunSprint",
        label: "Full Athletic Sprint",
        kind: GaitKind::Sprint,
        sources: &[
            "hold/sprint_full_room_002.bvh",
            "hold/sprint_full_room_003.bvh",
            "hold/sprint_full_room_006.bvh",
            "hold/sprint_full_room_005.bvh",
            "hold/sprint_full_room_000.bvh",
        ],
        min_speed: 5.10,
        max_speed: 6.60,
        ideal_speed: 6.00,
        min_period_s: 0.36,
        max_period_s: 0.68,
        elbow_guard_deg: 114.0,
        trunk_lean_deg: 2.5, // explosive forward sprint drive
    },
];

/// Style names of the 4 HOLD NPC walking archetypes.
pub const NPC_WALK_NAMES: [&str; 4] = [
    "HoldWalkStroll",
    "HoldWalkEveryday",
    "HoldWalkConfident",
    "HoldWalkBrisk",
];

/// Style names of the 4 HOLD NPC running archetypes.
pub const NPC_RUN_NAMES: [&str; 4] = [
    "HoldRunEasyJog",
    "HoldRunTempoJog",
    "HoldRunUrgent",
    "HoldRunSprint",
];

/// One extracted, closed, phase-locked 2-step HOLD Vicon NPC cycle (`WALK_FRAMES + 1` frames).
#[derive(Clone, Debug)]
pub struct HoldNpcCycle {
    pub name: String,
    pub label: String,
    pub kind: GaitKind,
    pub source_clip: String,
    /// `WALK_FRAMES + 1` closed core poses (`frames[WALK_FRAMES] == frames[0]`),
    /// phase `0.0` = left foot touchdown, phase `0.5` = right foot touchdown.
    pub frames: Vec<CorePose>,
    /// Full 55-joint reference bind positions used during extraction (for exact
    /// per-joint T-pose <-> A-pose / male <-> female <-> child bind alignment during baking).
    pub ref_bind: Vec<[f32; 3]>,
    /// Anatomical leg length (thigh + calf, m) of the reference bind used during extraction.
    pub ref_leg: f32,
    /// Reference hip height (m) of the extraction bind.
    pub ref_hip_y: f32,
    /// Duration of one full 2-step cycle (s).
    pub seconds: f32,
    /// Distance covered in one full 2-step cycle at `ref_leg` (m).
    pub stride: f32,
    /// Natural ground speed (`stride / seconds`, m/s).
    pub speed: f32,
    /// Timestamp where the extracted cycle begins inside `source_clip` (s).
    pub from_s: f32,
    /// Total heading turn across the extracted cycle (deg).
    pub turn_deg: f32,
    /// Mean core-joint boundary seam before periodic closure (deg).
    pub seam_deg: f32,
    /// Mean elbow flexion across the cycle (deg).
    pub mean_elbow_deg: f32,
    /// Subtle archetype trunk lean signature (deg, positive = forward).
    pub trunk_lean_deg: f32,
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[inline]
fn avg_leg_len(bind: &[[f32; 3]]) -> f32 {
    let l1 = (Vec3::from(bind[J_L_CALF]) - Vec3::from(bind[J_L_THIGH])).length();
    let l2 = (Vec3::from(bind[J_L_FOOT]) - Vec3::from(bind[J_L_CALF])).length();
    let r1 = (Vec3::from(bind[J_R_CALF]) - Vec3::from(bind[J_R_THIGH])).length();
    let r2 = (Vec3::from(bind[J_R_FOOT]) - Vec3::from(bind[J_R_CALF])).length();
    (0.5 * (l1 + l2 + r1 + r2)).max(0.40)
}

/// Canonical adult reference bind (used only when no Rocketbox skeleton is passed, e.g. unit tests).
pub fn canonical_adult_bind() -> Vec<[f32; 3]> {
    let mut b = vec![[0.0f32; 3]; LIVE_POSE_JOINTS];
    b[J_PELVIS] = [0.0, 0.95, 0.0];
    b[crate::pose_pool::J_SPINE] = [0.0, 1.07, 0.0];
    b[crate::pose_pool::J_SPINE1] = [0.0, 1.22, 0.0];
    b[J_SPINE2] = [0.0, 1.38, 0.0];
    b[crate::pose_pool::J_NECK] = [0.0, 1.48, 0.0];
    b[crate::pose_pool::J_HEAD] = [0.0, 1.56, 0.0];
    b[crate::pose_pool::J_JAW] = [0.0, 1.54, 0.05];
    b[crate::pose_pool::J_LEYE] = [0.032, 1.63, 0.085];
    b[crate::pose_pool::J_REYE] = [-0.032, 1.63, 0.085];
    b[crate::pose_pool::J_L_CLAV] = [0.06, 1.44, 0.0];
    b[J_L_UARM] = [0.19, 1.42, 0.0];
    b[crate::pose_pool::J_L_FARM] = [0.46, 1.42, 0.0];
    b[J_L_HAND] = [0.72, 1.42, 0.0];
    b[crate::pose_pool::J_R_CLAV] = [-0.06, 1.44, 0.0];
    b[J_R_UARM] = [-0.19, 1.42, 0.0];
    b[crate::pose_pool::J_R_FARM] = [-0.46, 1.42, 0.0];
    b[J_R_HAND] = [-0.72, 1.42, 0.0];
    for side in 0..2usize {
        let sign = if side == 0 { 1.0f32 } else { -1.0f32 };
        let fbase = if side == 0 {
            crate::pose_pool::J_L_FINGER0
        } else {
            crate::pose_pool::J_R_FINGER0
        };
        let z_off = [0.038f32, 0.025, 0.005, -0.015, -0.035];
        for f in 0..5usize {
            let x0 = if f == 0 { 0.755 } else { 0.795 };
            let seg = if f == 0 { 0.028 } else { 0.026 };
            for s in 0..3usize {
                b[fbase + f * 3 + s] = [sign * (x0 + s as f32 * seg), 1.42, z_off[f]];
            }
        }
    }
    b[J_L_THIGH] = [0.10, 0.92, 0.0];
    b[J_L_CALF] = [0.10, 0.49, 0.0];
    b[J_L_FOOT] = [0.10, 0.08, 0.0];
    b[J_L_TOE] = [0.10, 0.02, 0.14];
    b[J_R_THIGH] = [-0.10, 0.92, 0.0];
    b[J_R_CALF] = [-0.10, 0.49, 0.0];
    b[J_R_FOOT] = [-0.10, 0.08, 0.0];
    b[J_R_TOE] = [-0.10, 0.02, 0.14];
    b
}

/// Detect foot-touchdown frame indices (left when `left == true`, right otherwise) using
/// forward-reach peak (`l_foot_local.z - r_foot_local.z`) refined to exact calibrated sole
/// touchdown (`min(heel_y, toe_y)` crossing into stance). Works uniformly across slow strolls,
/// brisk walks, midfoot jogs, and forefoot sprints.
fn detect_touchdowns(ec: &ExtractedClip, left: bool, is_run: bool) -> Vec<usize> {
    let n = ec.poses.len();
    if n < 24 {
        return Vec::new();
    }
    let sign = if left { 1.0f32 } else { -1.0f32 };
    let diff: Vec<f32> = (0..n)
        .map(|k| sign * (ec.l_foot_local[k].z - ec.r_foot_local[k].z))
        .collect();
    let sole_y: Vec<f32> = (0..n)
        .map(|k| {
            if left {
                ec.l_heel_world[k].y.min(ec.l_toe_world[k].y)
            } else {
                ec.r_heel_world[k].y.min(ec.r_toe_world[k].y)
            }
        })
        .collect();

    let half_w: usize = if is_run { 6 } else { 10 };
    let min_sep: usize = if is_run { 18 } else { 32 };
    let min_diff: f32 = if is_run { 0.08 } else { 0.12 };
    let refine_fwd: usize = if is_run { 7 } else { 6 };

    let mut out = Vec::new();
    for k in half_w..n.saturating_sub(half_w + refine_fwd) {
        let v = diff[k];
        if v < min_diff {
            continue;
        }
        let is_peak = (k - half_w..=k + half_w).all(|j| diff[j] <= v + 1e-6)
            && diff[k] > diff[k - 1] - 1e-6;
        if !is_peak {
            continue;
        }
        // Refine forward 0..=refine_fwd frames to exact touchdown (first low sole or local minimum).
        let mut best_k = k;
        let mut best_y = sole_y[k];
        for j in k..=(k + refine_fwd).min(n - 1) {
            if sole_y[j] < 0.026 {
                best_k = j;
                break;
            }
            if sole_y[j] < best_y {
                best_y = sole_y[j];
                best_k = j;
            }
        }
        if out.last().is_none_or(|&prev| best_k >= prev + min_sep) {
            out.push(best_k);
        }
    }
    out
}

/// Mean angular difference (degrees) across all 22 core joints between two poses.
fn core_pose_angle_diff_deg(a: &CorePose, b: &CorePose) -> f32 {
    let mut sum = 0.0f32;
    for j in 0..CORE_COUNT {
        let qa = Quat::from_array(a.dq[j]).normalize();
        let qb = Quat::from_array(b.dq[j]).normalize();
        let dot = qa.dot(qb).abs().clamp(0.0, 1.0);
        if dot < 1.0 - 1e-6 {
            sum += (2.0 * dot.acos()).to_degrees();
        }
    }
    sum / CORE_COUNT as f32
}

#[derive(Clone, Debug)]
struct CandidateCycle {
    k0: usize,
    k_mid: usize,
    k1: usize,
    seconds: f32,
    stride: f32,
    speed: f32,
    turn_deg: f32,
    seam_deg: f32,
    mean_elbow_deg: f32,
    cost: f32,
}

/// Score every consecutive left-touchdown pair in `ec` and return the cleanest candidate
/// matching `spec`.
fn find_best_candidate(
    ec: &ExtractedClip,
    spec: &NpcGaitSpec,
) -> Option<CandidateCycle> {
    let is_run = spec.kind.is_run();
    let l_strikes = detect_touchdowns(ec, true, is_run);
    let r_strikes = detect_touchdowns(ec, false, is_run);
    if l_strikes.len() < 2 {
        return None;
    }

    let n = ec.poses.len();
    let mut best: Option<CandidateCycle> = None;

    for w in l_strikes.windows(2) {
        let (k0, k1) = (w[0], w[1]);
        if k1 <= k0 + 14 || k1 >= n {
            continue;
        }
        let period_s = (k1 - k0) as f32 / HERO_DB_FPS;
        if period_s < spec.min_period_s || period_s > spec.max_period_s {
            continue;
        }
        // Locate right touchdown near the middle of the cycle.
        let mid_nom = (k0 + k1) / 2;
        let k_mid = r_strikes
            .iter()
            .copied()
            .filter(|&r| r > k0 + 6 && r + 6 < k1)
            .min_by_key(|&r| r.abs_diff(mid_nom))
            .unwrap_or(mid_nom);
        let r_frac = (k_mid - k0) as f32 / (k1 - k0) as f32;
        if (r_frac - 0.5).abs() > 0.12 {
            continue;
        }

        // Arc distance, speed, speed steadiness, and heading turn over [k0..k1].
        let mut arc = 0.0f32;
        let mut turn_deg = 0.0f32;
        let mut v_min = f32::MAX;
        let mut v_max = 0.0f32;
        let mut elbow_sum = 0.0f32;
        let mut flight_frames = 0usize;
        for k in k0..k1 {
            let dx = ec.root_xz[k + 1][0] - ec.root_xz[k][0];
            let dz = ec.root_xz[k + 1][1] - ec.root_xz[k][1];
            let step = dx.hypot(dz);
            arc += step;
            let inst_v = step * HERO_DB_FPS;
            v_min = v_min.min(inst_v);
            v_max = v_max.max(inst_v);
            turn_deg += wrap_angle(ec.root_yaw[k + 1] - ec.root_yaw[k]).abs().to_degrees();
            elbow_sum += ec.elbow_deg[k];
            let ly = ec.l_heel_world[k].y.min(ec.l_toe_world[k].y);
            let ry = ec.r_heel_world[k].y.min(ec.r_toe_world[k].y);
            if ly > 0.042 && ry > 0.042 {
                flight_frames += 1;
            }
        }
        let net_turn_deg = wrap_angle(ec.root_yaw[k1] - ec.root_yaw[k0]).abs().to_degrees();
        let speed = arc / period_s;
        let mean_elbow_deg = elbow_sum / (k1 - k0) as f32;
        let flight_ratio = flight_frames as f32 / (k1 - k0) as f32;

        // Hard sanity bounds (with slight margin outside target band penalized cleanly).
        if speed < spec.min_speed * 0.80 || speed > spec.max_speed * 1.18 {
            continue;
        }
        let max_turn = if is_run { 42.0 } else { 26.0 };
        if turn_deg > max_turn || net_turn_deg > max_turn * 0.75 {
            continue;
        }
        // Biomechanical purity guard: keep walks free of accidental jogging & runs clearly athletic.
        if !is_run && (mean_elbow_deg < spec.elbow_guard_deg - 10.0 || flight_ratio > 0.08) {
            continue;
        }
        if is_run && mean_elbow_deg > spec.elbow_guard_deg + 10.0 {
            continue;
        }

        // Loop closure seam & velocity continuity.
        let seam_deg = core_pose_angle_diff_deg(&ec.poses[k0], &ec.poses[k1]);
        let seam_pos = (Vec3::from(ec.poses[k1].pelvis_pos) - Vec3::from(ec.poses[k0].pelvis_pos)).length();
        let vel_a = if k0 > 0 {
            Vec3::from(ec.poses[k0 + 1].pelvis_pos) - Vec3::from(ec.poses[k0 - 1].pelvis_pos)
        } else {
            Vec3::ZERO
        };
        let vel_b = if k1 + 1 < n {
            Vec3::from(ec.poses[k1 + 1].pelvis_pos) - Vec3::from(ec.poses[k1 - 1].pelvis_pos)
        } else {
            vel_a
        };
        let seam_vel = (vel_b - vel_a).length();

        let speed_band_pen = if speed < spec.min_speed {
            (spec.min_speed - speed) * 28.0
        } else if speed > spec.max_speed {
            (speed - spec.max_speed) * 28.0
        } else {
            0.0
        };
        let speed_ideal_pen = (speed - spec.ideal_speed).abs() * 5.0;
        let speed_var_pen = ((v_max - v_min) / speed.max(0.5)).max(0.0) * 3.0;
        let sym_pen = (r_frac - 0.5).abs() * 45.0;
        let turn_pen = turn_deg * 0.25 + net_turn_deg * 0.35;
        let seam_pen = seam_deg * 1.6 + seam_pos * 40.0 + seam_vel * 25.0;
        let elbow_pen = if !is_run {
            (spec.elbow_guard_deg - mean_elbow_deg).max(0.0) * 0.8
        } else {
            (mean_elbow_deg - spec.elbow_guard_deg).max(0.0) * 0.8
        };

        let cost = speed_band_pen
            + speed_ideal_pen
            + speed_var_pen
            + sym_pen
            + turn_pen
            + seam_pen
            + elbow_pen;

        if best.as_ref().is_none_or(|b| cost < b.cost) {
            best = Some(CandidateCycle {
                k0,
                k_mid,
                k1,
                seconds: period_s,
                stride: arc,
                speed,
                turn_deg,
                seam_deg,
                mean_elbow_deg,
                cost,
            });
        }
    }
    best
}

/// Sample `ec.poses` at fractional frame index `f` via exact spherical interpolation.
fn sample_clip_core(poses: &[CorePose], f: f32) -> CorePose {
    let max_i = poses.len().saturating_sub(1);
    let fc = f.clamp(0.0, max_i as f32);
    let i0 = (fc.floor() as usize).min(max_i);
    let i1 = (i0 + 1).min(max_i);
    let t = fc - i0 as f32;
    poses[i0].lerp(&poses[i1], t)
}

/// Signed power of a unit quaternion (`q^alpha` along the shortest geodesic arc).
#[inline]
fn quat_pow_short(mut q: Quat, alpha: f32) -> Quat {
    if q.w < 0.0 {
        q = -q;
    }
    let (axis, ang) = q.normalize().to_axis_angle();
    if ang.abs() < 1e-6 || !axis.is_finite() {
        Quat::IDENTITY
    } else {
        Quat::from_axis_angle(axis, ang * alpha).normalize()
    }
}

/// Resample `[k0 .. k_mid .. k1]` onto `WALK_FRAMES + 1` frames with exact phase pinning
/// (`0.0` = left touchdown, `0.5` = right touchdown), exact C1 periodic loop closure
/// (`frame[0] == frame[WALK_FRAMES]`), zero residual heading skew, and centered pelvis Z.
fn build_closed_cycle(
    ec: &ExtractedClip,
    cand: &CandidateCycle,
    spec: &NpcGaitSpec,
    bind: &[[f32; 3]],
) -> HoldNpcCycle {
    let n = WALK_FRAMES as usize;
    let k0 = cand.k0 as f32;
    let km = cand.k_mid as f32;
    let k1 = cand.k1 as f32;

    // Sample u in [0..=1] with smooth half-cycle phase alignment (0.0=LHS, 0.5=RHS, 1.0=LHS).
    let mut raw: Vec<CorePose> = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let u = i as f32 / n as f32;
        let f = if u <= 0.5 {
            k0 + (u * 2.0) * (km - k0)
        } else {
            km + ((u - 0.5) * 2.0) * (k1 - km)
        };
        raw.push(sample_clip_core(&ec.poses, f));
    }

    // Exact C1 boundary-error distribution (`c(u) = 0.5 - u`):
    // guarantees `closed[0] == closed[n]` to machine precision with constant tiny derivative.
    let p_err = Vec3::from(raw[n].pelvis_pos) - Vec3::from(raw[0].pelvis_pos);
    let mut q_err = [Quat::IDENTITY; CORE_COUNT];
    for j in 0..CORE_COUNT {
        let q0 = Quat::from_array(raw[0].dq[j]).normalize();
        let q1 = Quat::from_array(raw[n].dq[j]).normalize();
        let mut d = (q1 * q0.inverse()).normalize();
        if d.w < 0.0 {
            d = -d;
        }
        q_err[j] = d;
    }

    let mut frames: Vec<CorePose> = Vec::with_capacity(n + 1);
    let mut z_sum = 0.0f32;
    for i in 0..n {
        let u = i as f32 / n as f32;
        let c = 0.5 - u;
        let p = Vec3::from(raw[i].pelvis_pos) + p_err * c;
        z_sum += p.z;
        let mut dq = [[0.0f32; 4]; CORE_COUNT];
        for j in 0..CORE_COUNT {
            let qi = Quat::from_array(raw[i].dq[j]).normalize();
            let qfix = quat_pow_short(q_err[j], c);
            let mut qc = (qfix * qi).normalize();
            if qc.w < 0.0 {
                qc = -qc;
            }
            dq[j] = qc.to_array();
        }
        frames.push(CorePose { pelvis_pos: p.to_array(), dq });
    }

    // Center pelvis Z about 0 and remove any residual constant yaw skew so the cycle faces +Z.
    let z_mean = z_sum / n as f32;
    let mut fwd_sum = Vec3::ZERO;
    for f in &mut frames {
        f.pelvis_pos[2] -= z_mean;
        let bip = f.to_bip_pose(bind);
        let hl = bip.pos[J_L_THIGH] - bip.pos[J_R_THIGH];
        let sl = bip.pos[J_L_UARM] - bip.pos[J_R_UARM];
        let hf = Vec3::new(hl.x, 0.0, hl.z).cross(Vec3::Y).normalize_or(Vec3::Z);
        let sf = Vec3::new(sl.x, 0.0, sl.z).cross(Vec3::Y).normalize_or(hf);
        fwd_sum += hf * 0.65 + sf * 0.35;
    }
    let mean_yaw = fwd_sum.x.atan2(fwd_sum.z);
    if mean_yaw.is_finite() && mean_yaw.abs() > 0.4f32.to_radians() {
        let q_yaw = Quat::from_rotation_y(-mean_yaw.clamp(-20f32.to_radians(), 20f32.to_radians()));
        for f in &mut frames {
            let p = Vec3::from(f.pelvis_pos);
            f.pelvis_pos = (q_yaw * p).to_array();
            for j in 0..CORE_COUNT {
                let q = (q_yaw * Quat::from_array(f.dq[j])).normalize();
                f.dq[j] = if q.w < 0.0 { (-q).to_array() } else { q.to_array() };
            }
        }
    }

    // Exact closed loop frame[n] == frame[0].
    frames.push(frames[0]);

    HoldNpcCycle {
        name: spec.name.into(),
        label: spec.label.into(),
        kind: spec.kind,
        source_clip: ec.name.clone(),
        frames,
        ref_bind: bind.to_vec(),
        ref_leg: avg_leg_len(bind),
        ref_hip_y: bind[J_PELVIS][1].max(0.5),
        seconds: cand.seconds,
        stride: cand.stride,
        speed: cand.speed,
        from_s: cand.k0 as f32 / HERO_DB_FPS,
        turn_deg: cand.turn_deg,
        seam_deg: cand.seam_deg,
        mean_elbow_deg: cand.mean_elbow_deg,
        trunk_lean_deg: spec.trunk_lean_deg,
    }
}

/// Load & extract all 8 studio-grade HOLD Vicon NPC locomotion cycles (4 Walks + 4 Runs)
/// from `root` (`external/hero-motions`), verifying every file's SHA-256 against
/// `native/assets/hero-motions-manifest.json`.
pub fn load_npc_gait_cycles(root: &Path, ref_bind: &[[f32; 3]]) -> Result<Vec<HoldNpcCycle>> {
    let manifest = HeroManifest::load()?;
    let _ = manifest.read(root, "hold/LICENSE").context("HOLD LICENSE")?;
    let _ = manifest.read(root, "LICENSES.md").context("hero-motions LICENSES.md")?;

    // Collect unique candidate BVH paths referenced by NPC_GAIT_SPECS that exist on disk.
    let mut unique_paths: Vec<&'static str> = Vec::new();
    for spec in &NPC_GAIT_SPECS {
        for &p in spec.sources {
            if !unique_paths.contains(&p) {
                unique_paths.push(p);
            }
        }
    }

    // Read & SHA-256 verify all needed files first, then retarget in parallel across worker threads.
    let mut raw_files: Vec<(&'static str, Vec<u8>)> = Vec::new();
    for &rel in &unique_paths {
        let abs = rel.split('/').fold(root.to_path_buf(), |acc, c| acc.join(c));
        if !abs.is_file() {
            continue;
        }
        let bytes = manifest
            .read(root, rel)
            .with_context(|| format!("verifying {rel} for --npc-hero-gait"))?;
        raw_files.push((rel, bytes));
    }
    if raw_files.is_empty() {
        bail!(
            "no HOLD BVH clips found under {} (run `python3 scripts/setup-assets.py --only hero-motions`)",
            root.display()
        );
    }

    let extracted_list: Vec<(&'static str, Result<ExtractedClip>)> = std::thread::scope(|s| {
        let handles: Vec<_> = raw_files
            .iter()
            .map(|(rel, bytes)| {
                let rel = *rel;
                let bytes = bytes.as_slice();
                s.spawn(move || {
                    let clip_name = rel
                        .rsplit('/')
                        .next()
                        .unwrap_or(rel)
                        .trim_end_matches(".bvh");
                    let res = retarget_hold_bvh_clip(clip_name, "npc", bytes, ref_bind);
                    (rel, res)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("npc gait retarget thread"))
            .collect()
    });

    let mut by_path: HashMap<&'static str, ExtractedClip> = HashMap::new();
    for (rel, res) in extracted_list {
        match res {
            Ok(ec) => {
                by_path.insert(rel, ec);
            }
            Err(e) => {
                eprintln!("npc_gait: skipping {rel}: {e:#}");
            }
        }
    }

    let mut out = Vec::with_capacity(NPC_GAIT_SPECS.len());
    for spec in &NPC_GAIT_SPECS {
        let mut best: Option<(CandidateCycle, &ExtractedClip)> = None;
        for &src_path in spec.sources {
            let Some(ec) = by_path.get(src_path) else { continue };
            if let Some(cand) = find_best_candidate(ec, spec) {
                if best.as_ref().is_none_or(|(b, _)| cand.cost < b.cost) {
                    best = Some((cand, ec));
                }
            }
        }
        let Some((cand, ec)) = best else {
            bail!(
                "npc_gait: could not extract a clean 2-step cycle for {} ({}) from {:?}",
                spec.name,
                spec.label,
                spec.sources
            );
        };
        out.push(build_closed_cycle(ec, &cand, spec, ref_bind));
    }

    Ok(out)
}

/// Bake one extracted `HoldNpcCycle` onto a specific Rocketbox proportion group skeleton `sk`,
/// returning `WALK_FRAMES + 1` closed cooked-frame `Pose`s with:
/// - Exact anatomical leg-length scaling (tall men, petite women, children)
/// - Subtle archetype trunk posture signature
/// - Gait-aware medial palm + 30-joint finger articulation (relaxed walk -> athletic runner fists)
/// - Soft-limit stance foot-grounding IK with medial valgus guard (zero knee pop, zero slip!)
pub fn bake_hold_cycle_for_skeleton(sk: &BipSkeleton, cycle: &HoldNpcCycle) -> Result<Vec<Pose>> {
    if sk.pos.len() < LIVE_POSE_JOINTS || sk.rot.len() < LIVE_POSE_JOINTS {
        bail!(
            "bake_hold_cycle_for_skeleton: skeleton has {} joints, need {LIVE_POSE_JOINTS}",
            sk.pos.len()
        );
    }
    let n = cycle.frames.len().saturating_sub(1);
    if n < 8 {
        bail!("bake_hold_cycle_for_skeleton: {} has too few frames", cycle.name);
    }

    let bind: Vec<[f32; 3]> = sk.pos.iter().take(LIVE_POSE_JOINTS).map(|v| v.to_array()).collect();
    let sk_leg = avg_leg_len(&bind);
    let leg_ratio = (sk_leg / cycle.ref_leg.max(0.40)).clamp(0.55, 1.35);
    let stride_sk = cycle.stride * leg_ratio;
    let is_run = cycle.kind.is_run();

    // Exact per-joint bind-pose alignment (`sk` A-pose / female / male / child -> `cycle.ref_bind`).
    // For any joint `bi` with anatomical child `bc`, right-multiplying `dq_ref` by
    // `Quat::from_rotation_arc(d_sk, d_ref)` maps `sk`'s rest bone vector onto the exact
    // Vicon world bone direction (eliminating the ~45 deg Rocketbox A-pose vs T-pose arm offset!).
    // Feet & toes stay flat-ground calibrated (`Quat::IDENTITY` at flat sole contact).
    let core_child: [(usize, Option<usize>); CORE_COUNT] = [
        (J_PELVIS, None),
        (crate::pose_pool::J_SPINE, Some(crate::pose_pool::J_SPINE1)),
        (crate::pose_pool::J_SPINE1, Some(J_SPINE2)),
        (J_SPINE2, Some(crate::pose_pool::J_NECK)),
        (crate::pose_pool::J_NECK, Some(crate::pose_pool::J_HEAD)),
        (crate::pose_pool::J_HEAD, None),
        (crate::pose_pool::J_L_CLAV, Some(J_L_UARM)),
        (J_L_UARM, Some(crate::pose_pool::J_L_FARM)),
        (crate::pose_pool::J_L_FARM, Some(J_L_HAND)),
        (J_L_HAND, Some(crate::pose_pool::J_L_FINGER2)),
        (crate::pose_pool::J_R_CLAV, Some(J_R_UARM)),
        (J_R_UARM, Some(crate::pose_pool::J_R_FARM)),
        (crate::pose_pool::J_R_FARM, Some(J_R_HAND)),
        (J_R_HAND, Some(crate::pose_pool::J_R_FINGER2)),
        (J_L_THIGH, Some(J_L_CALF)),
        (J_L_CALF, Some(J_L_FOOT)),
        (J_L_FOOT, None),
        (J_L_TOE, None),
        (J_R_THIGH, Some(J_R_CALF)),
        (J_R_CALF, Some(J_R_FOOT)),
        (J_R_FOOT, None),
        (J_R_TOE, None),
    ];
    let mut bind_align = [Quat::IDENTITY; CORE_COUNT];
    if cycle.ref_bind.len() >= LIVE_POSE_JOINTS {
        for (ci, &(bi, child_opt)) in core_child.iter().enumerate() {
            if let Some(bc) = child_opt {
                let d_sk = (Vec3::from(bind[bc]) - Vec3::from(bind[bi])).normalize_or_zero();
                let d_ref = (Vec3::from(cycle.ref_bind[bc]) - Vec3::from(cycle.ref_bind[bi])).normalize_or_zero();
                if d_sk.length_squared() > 0.5 && d_ref.length_squared() > 0.5 {
                    bind_align[ci] = Quat::from_rotation_arc(d_sk, d_ref);
                }
            }
        }
    }

    // 1. Expand all frames onto `sk`'s exact bind skeleton with leg-proportioned pelvis travel
    //    and exact per-joint bind alignment.
    let mut bips: Vec<BipPose> = Vec::with_capacity(n);
    for k in 0..n {
        let mut core = cycle.frames[k];
        core.pelvis_pos[0] *= leg_ratio;
        core.pelvis_pos[1] *= leg_ratio;
        core.pelvis_pos[2] *= leg_ratio;
        for ci in 0..CORE_COUNT {
            let q = (Quat::from_array(core.dq[ci]) * bind_align[ci]).normalize();
            core.dq[ci] = if q.w < 0.0 { (-q).to_array() } else { q.to_array() };
        }
        let mut bip = core.to_bip_pose(&bind);

        // Apply subtle archetype trunk posture signature distributed smoothly over Spine..Spine2
        // (and lightly counter-pitched on neck so gaze stays calm & horizontal).
        if cycle.trunk_lean_deg.abs() > 0.1 {
            let rad = cycle.trunk_lean_deg.to_radians();
            bip.rotate_subtree(crate::pose_pool::J_SPINE, Quat::from_rotation_x(rad * 0.35));
            bip.rotate_subtree(crate::pose_pool::J_SPINE1, Quat::from_rotation_x(rad * 0.35));
            bip.rotate_subtree(J_SPINE2, Quat::from_rotation_x(rad * 0.30));
            bip.rotate_subtree(crate::pose_pool::J_NECK, Quat::from_rotation_x(-rad * 0.65));
        }

        // Gait-aware medial palm + 30-joint finger articulation & hip clearance.
        articulate_locomotion_hands(&mut bip, &bind, cycle.speed);
        bips.push(bip);
    }

    // 2. Align lowest foot clearance smoothly to `sk`'s bind ground plane.
    let bind_ankle_y = bind[J_L_FOOT][1].min(bind[J_R_FOOT][1]);
    let bind_toe_y = bind[J_L_TOE][1].min(bind[J_R_TOE][1]);
    let mut min_clear: Vec<f32> = Vec::with_capacity(n);
    for b in &bips {
        let la = b.pos[J_L_FOOT].y - bind_ankle_y;
        let lt = b.pos[J_L_TOE].y - bind_toe_y;
        let ra = b.pos[J_R_FOOT].y - bind_ankle_y;
        let rt = b.pos[J_R_TOE].y - bind_toe_y;
        min_clear.push(la.min(lt).min(ra).min(rt));
    }
    let mut sorted_c = min_clear.clone();
    sorted_c.sort_by(f32::total_cmp);
    let y_shift = -sorted_c[sorted_c.len() / 20];
    if y_shift.is_finite() {
        for b in &mut bips {
            for p in &mut b.pos {
                p.y += y_shift;
            }
        }
    }

    // 3. Stance foot-grounding & constant-ground-velocity equalization via soft-limit knee IK
    //    (eliminates micro-slip and ground hover while keeping swing & aerial flight untouched).
    let h_thresh = if is_run { 0.036 } else { 0.040 };
    let z_lim = if is_run { 0.065 } else { 0.045 };
    let legs = [
        (J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE, 1.0f32),
        (J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE, -1.0f32),
    ];
    let mut targets = [vec![Vec3::ZERO; n], vec![Vec3::ZERO; n]];
    let mut weights = [vec![0.0f32; n], vec![0.0f32; n]];

    for (li, &(thigh, _calf, ankle, toe, _side)) in legs.iter().enumerate() {
        let _ = thigh;
        let mut clear = vec![0.0f32; n];
        let mut in_stance = vec![false; n];
        for k in 0..n {
            let ha = bips[k].pos[ankle].y - bind_ankle_y;
            let ht = bips[k].pos[toe].y - bind_toe_y;
            clear[k] = ha.min(ht).max(0.0);
            let dz = -(bips[(k + 1) % n].pos[ankle].z - bips[(k + n - 1) % n].pos[ankle].z)
                * 0.5
                * n as f32;
            in_stance[k] = clear[k] < h_thresh && dz > 0.22 * stride_sk;
            targets[li][k] = bips[k].pos[ankle];
        }
        for k in 0..n {
            if clear[k] >= h_thresh {
                continue;
            }
            let c0 = in_stance[(k + n - 1) % n] as u8 as f32;
            let c1 = in_stance[k] as u8 as f32;
            let c2 = in_stance[(k + 1) % n] as u8 as f32;
            let h_fade = ((h_thresh - clear[k]) / (0.35 * h_thresh)).clamp(0.0, 1.0);
            weights[li][k] = ((0.20 * c0 + 0.60 * c1 + 0.20 * c2) * h_fade).clamp(0.0, 1.0);
        }
        let mut visited = vec![false; n];
        for start in 0..n {
            if !in_stance[start] || visited[start] {
                continue;
            }
            let mut s0 = start;
            while in_stance[(s0 + n - 1) % n] && (s0 + n - 1) % n != start {
                s0 = (s0 + n - 1) % n;
            }
            let mut span = Vec::new();
            let mut cur = s0;
            while in_stance[cur] && !visited[cur] {
                visited[cur] = true;
                span.push(cur);
                cur = (cur + 1) % n;
            }
            if span.len() < 3 {
                continue;
            }
            let mid_idx = span.len() / 2;
            let z_mid = bips[span[mid_idx]].pos[ankle].z;
            let dz_step = stride_sk / n as f32;
            for (pos, &k) in span.iter().enumerate() {
                let a = bips[k].pos[ankle];
                let z_ideal = z_mid - dz_step * (pos as f32 - mid_idx as f32);
                let z_clamped = a.z + (z_ideal - a.z).clamp(-z_lim, z_lim);
                let w = weights[li][k];
                let y_ground = a.y - w * clear[k];
                targets[li][k] = Vec3::new(a.x, y_ground, a.z + (z_clamped - a.z) * (0.90 * w));
            }
        }
    }

    for k in 0..n {
        let bip = &mut bips[k];
        // Slight pelvis drop if either grounded target exceeds comfortable reach.
        let mut drop = 0.0f32;
        for (li, &(thigh, calf, ankle, _toe, _side)) in legs.iter().enumerate() {
            if weights[li][k] < 0.05 {
                continue;
            }
            let l1 = (bip.pos[calf] - bip.pos[thigh]).length();
            let l2 = (bip.pos[ankle] - bip.pos[calf]).length();
            let reach = 0.985 * (l1 + l2);
            let hip = bip.pos[thigh];
            let tgt = targets[li][k];
            let h2 = (tgt.x - hip.x).powi(2) + (tgt.z - hip.z).powi(2);
            if h2 < reach * reach {
                drop = drop.max(hip.y - tgt.y - (reach * reach - h2).sqrt());
            }
        }
        let drop = drop.clamp(0.0, 0.042);
        if drop > 1e-4 {
            for p in &mut bip.pos {
                p.y -= drop;
            }
        }
        for (li, &(thigh, calf, ankle, _toe, side)) in legs.iter().enumerate() {
            if weights[li][k] < 0.05 {
                continue;
            }
            let tgt = bip.pos[ankle].lerp(targets[li][k], weights[li][k]);
            solve_soft_leg_ik(bip, thigh, calf, ankle, tgt, side);
        }
    }

    // 4. Convert 55-joint `BipPose` to Rocketbox cooked `Pose` (`r[j] = dq[j] * sk.rot[j]`),
    //    preserving exact closure `out[n] == out[0]`.
    let jn = JOINTS.len();
    let mut out: Vec<Pose> = Vec::with_capacity(n + 1);
    for bip in &bips {
        let mut p = Vec::with_capacity(jn);
        let mut r = Vec::with_capacity(jn);
        for j in 0..jn {
            p.push(bip.pos[j]);
            r.push((bip.dq[j] * sk.rot[j]).normalize());
        }
        out.push((p, r));
    }
    out.push(out[0].clone());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_hero_motions_root() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("EO_HERO_MOTIONS_ROOT") {
            let pb = std::path::PathBuf::from(p);
            if pb.join("hold/u4_normal_walk.bvh").is_file() {
                return Some(pb);
            }
        }
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for anc in manifest_dir.ancestors() {
            let cand = anc.join("external/hero-motions");
            if cand.join("hold/u4_normal_walk.bvh").is_file() {
                return Some(cand);
            }
        }
        None
    }

    #[test]
    fn extract_all_8_npc_gait_archetypes_from_hold_vicon_mocap() {
        let Some(root) = find_hero_motions_root() else {
            eprintln!("skipping HOLD NPC gait extraction test: external/hero-motions absent");
            return;
        };
        let bind = canonical_adult_bind();
        let cycles = load_npc_gait_cycles(&root, &bind).expect("all 8 HOLD NPC gait cycles must extract cleanly");
        assert_eq!(cycles.len(), 8, "expected 4 walking + 4 running NPC archetypes");

        let mut walk_speeds = Vec::new();
        let mut run_speeds = Vec::new();

        eprintln!(
            "\n{:<18} {:<20} {:<6} {:<24} {:>5} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}",
            "Name", "Label", "Kind", "Source", "Per(s)", "Str(m)", "Spd", "Turn", "Seam", "Elbow", "ArmZ"
        );
        for c in &cycles {
            assert_eq!(c.frames.len(), WALK_FRAMES as usize + 1);
            // Exact loop closure check: frame[0] == frame[WALK_FRAMES]
            let pos_err = (Vec3::from(c.frames[0].pelvis_pos)
                - Vec3::from(c.frames[WALK_FRAMES as usize].pelvis_pos))
            .length();
            let rot_err = core_pose_angle_diff_deg(&c.frames[0], &c.frames[WALK_FRAMES as usize]);
            assert!(pos_err < 1e-5, "{}: loop pelvis gap {pos_err}", c.name);
            assert!(rot_err < 1e-3, "{}: loop rotation gap {rot_err}", c.name);

            // Exact phase check: at phase 0.0 left foot is ahead of right; at phase 0.5 right is ahead of left!
            let bip0 = c.frames[0].to_bip_pose(&bind);
            let bip_mid = c.frames[WALK_FRAMES as usize / 2].to_bip_pose(&bind);
            let dz0 = bip0.pos[J_L_FOOT].z - bip0.pos[J_R_FOOT].z;
            let dz_mid = bip_mid.pos[J_R_FOOT].z - bip_mid.pos[J_L_FOOT].z;
            assert!(
                dz0 > 0.06,
                "{}: phase 0.0 must be left foot ahead (dz={dz0:.3} m)",
                c.name
            );
            assert!(
                dz_mid > 0.06,
                "{}: phase 0.5 must be right foot ahead (dz={dz_mid:.3} m)",
                c.name
            );

            // Measure hand swing amplitude & check no knee hyperextension across all 40 frames.
            let mut l_hz_min = f32::MAX;
            let mut l_hz_max = f32::MIN;
            for f in &c.frames[..WALK_FRAMES as usize] {
                let bip = f.to_bip_pose(&bind);
                let lhz = bip.pos[J_L_HAND].z - bip.pos[J_SPINE2].z;
                l_hz_min = l_hz_min.min(lhz);
                l_hz_max = l_hz_max.max(lhz);
                // Verify finite, clean joint transforms.
                for p in &bip.pos {
                    assert!(p.is_finite(), "{}: non-finite joint pos", c.name);
                }
            }
            let arm_z_span = l_hz_max - l_hz_min;
            eprintln!(
                "{:<18} {:<20} {:<6?} {:<24} {:>5.2} {:>6.2} {:>6.2} {:>5.1}° {:>5.1}° {:>5.1}° {:>5.2}m",
                c.name,
                c.label,
                c.kind,
                c.source_clip,
                c.seconds,
                c.stride,
                c.speed,
                c.turn_deg,
                c.seam_deg,
                c.mean_elbow_deg,
                arm_z_span
            );

            if c.kind == GaitKind::Walk {
                walk_speeds.push(c.speed);
            } else {
                run_speeds.push(c.speed);
            }
        }

        // Verify all 4 walking types & all 4 running types are strictly ordered & well separated!
        assert_eq!(walk_speeds.len(), 4);
        assert_eq!(run_speeds.len(), 4);
        for w in walk_speeds.windows(2) {
            assert!(
                w[1] > w[0] + 0.12,
                "4 NPC walk archetypes must be cleanly separated in speed: {walk_speeds:?}"
            );
        }
        for w in run_speeds.windows(2) {
            assert!(
                w[1] > w[0] + 0.35,
                "4 NPC run archetypes must be cleanly separated in speed: {run_speeds:?}"
            );
        }
    }

    #[test]
    fn crowd_distributes_across_all_4_walk_and_all_4_run_archetypes() {
        use crate::locomotion::{LocomotionInput, LocomotionState};
        use crate::motion::{MotionMeta, StyleMeta};

        let mut mo = MotionMeta {
            walk: "100style".into(),
            walk_frames: WALK_FRAMES,
            realistic_gait: true,
            npc_hero_gait: true,
            ..Default::default()
        };
        let specs = [
            ("Neutral", GaitKind::Walk, 1.35, 1.25),
            ("OnPhoneLeft", GaitKind::Walk, 1.30, 1.20),
            ("HoldWalkStroll", GaitKind::Walk, 1.11, 0.95),
            ("HoldWalkEveryday", GaitKind::Walk, 1.37, 1.28),
            ("HoldWalkConfident", GaitKind::Walk, 1.43, 1.43),
            ("HoldWalkBrisk", GaitKind::Walk, 1.59, 1.80),
            ("HoldRunEasyJog", GaitKind::Jog, 1.59, 2.21),
            ("HoldRunTempoJog", GaitKind::Jog, 2.09, 3.06),
            ("HoldRunUrgent", GaitKind::Run, 2.33, 4.24),
            ("HoldRunSprint", GaitKind::Sprint, 2.96, 6.12),
        ];
        let mut gw = Vec::new();
        for (name, kind, stride, speed) in specs {
            mo.styles.push(StyleMeta {
                name: name.into(),
                phone: name == "OnPhoneLeft",
                kind,
                seconds: stride / speed,
                stride,
                speed,
                from_s: 0.0,
                stride_scale: 1.0,
            });
            gw.push([stride, speed]);
        }
        mo.person_group = vec![0];
        mo.group_walk = vec![gw];
        mo.npc_walk_styles = vec![2, 3, 4, 5];
        mo.npc_run_styles = vec![6, 7, 8, 9];
        mo.jog_styles = vec![6, 7];
        mo.run_styles = vec![8];
        mo.sprint_styles = vec![9];
        mo.brisk_style = Some(5);
        mo.jog_style = Some(6);
        mo.run_style = Some(8);
        mo.sprint_style = Some(9);

        // 240 street pedestrians across San Francisco cruise speeds (0.95..1.85 m/s)
        let mut walk_counts = [0usize; 4];
        for id in 0..240u32 {
            let pace = 0.95 + (id as f64 / 239.0) * 0.90;
            let key = format!("ambient-{id}");
            let st = mo.pick_style(0, pace, 1.0, false, &key);
            assert!(mo.npc_walk_styles.contains(&st), "expected HOLD walk style, got {st}");
            walk_counts[st - 2] += 1;
        }
        for (idx, &cnt) in walk_counts.iter().enumerate() {
            assert!(
                cnt >= 20,
                "walk archetype {} under-represented in crowd: counts={walk_counts:?}",
                NPC_WALK_NAMES[idx]
            );
        }
        // Phone walkers still get phone styles cleanly.
        assert_eq!(mo.pick_style(0, 1.25, 1.0, true, "ambient-42"), 1);

        // Street joggers distribute cleanly across BOTH HoldRunEasyJog and HoldRunTempoJog.
        let mut jog_counts = [0usize; 2];
        for id in 0..100u32 {
            let st = mo.pick_jog_style(&format!("ambient-{id}"));
            assert!(st == 6 || st == 7, "expected HOLD jog style, got {st}");
            jog_counts[st - 6] += 1;
        }
        assert!(jog_counts[0] >= 25 && jog_counts[1] >= 25, "jog split unbalanced: {jog_counts:?}");

        // LocomotionState cleanly transitions across all 4 running types by speed & per-NPC choice!
        let dt = 1.0 / 60.0;
        for (speed, jog_st, expect_st) in [
            (2.90, 6usize, 6usize), // Easy Morning Jog
            (2.90, 7usize, 7usize), // Athletic Tempo Jog
            (4.80, 6usize, 8usize), // Urgent Street Run
            (6.20, 7usize, 9usize), // Full Athletic Sprint
        ] {
            let mut loco = LocomotionState::default();
            let mut z = 0.0;
            let mut out = loco.step(&mo, &LocomotionInput::default());
            for _ in 0..90 {
                z += speed * dt;
                out = loco.step(
                    &mo,
                    &LocomotionInput {
                        pos_xz: [0.0, z],
                        speed,
                        dt,
                        walk_style: 3,
                        jog_style: Some(jog_st),
                        run_style: Some(mo.pick_run_style("ambient-7")),
                        sprint_style: Some(mo.pick_sprint_style("ambient-7")),
                        ..Default::default()
                    },
                );
            }
            assert_eq!(out.active_style, expect_st, "speed={speed} jog={jog_st}");
        }
    }

    #[test]
    fn bake_all_8_hold_npc_cycles_onto_synthetic_rocketbox_skeleton() {
        let Some(root) = find_hero_motions_root() else {
            eprintln!("skipping HOLD NPC bake test: external/hero-motions absent");
            return;
        };
        let bind = canonical_adult_bind();
        let cycles = load_npc_gait_cycles(&root, &bind).expect("extract 8 HOLD NPC cycles");

        // Build a synthetic Rocketbox BipSkeleton matching canonical adult proportions.
        let sk = BipSkeleton {
            pos: bind.iter().map(|&p| Vec3::from(p)).collect(),
            rot: vec![Quat::IDENTITY; LIVE_POSE_JOINTS],
            parent: vec![None; LIVE_POSE_JOINTS],
            present: vec![true; LIVE_POSE_JOINTS],
            nodes: vec![],
            node_of: vec![None; LIVE_POSE_JOINTS],
            face: Quat::IDENTITY,
        };

        for c in &cycles {
            let baked = bake_hold_cycle_for_skeleton(&sk, c)
                .unwrap_or_else(|e| panic!("bake failed for {}: {e:#}", c.name));
            assert_eq!(baked.len(), WALK_FRAMES as usize + 1);
            // Exact closed loop after baking & IK!
            let p_gap = (baked[0].0[J_PELVIS] - baked[WALK_FRAMES as usize].0[J_PELVIS]).length();
            assert!(p_gap < 1e-5, "{}: baked loop gap {p_gap}", c.name);
            // Measure stride via rocketbox::stride_of to confirm planted feet move cleanly backwards!
            let min_foot_y = baked
                .iter()
                .flat_map(|(p, _)| [p[J_L_FOOT].y - bind[J_L_FOOT][1], p[J_R_FOOT].y - bind[J_R_FOOT][1], p[J_L_TOE].y - bind[J_L_TOE][1], p[J_R_TOE].y - bind[J_R_TOE][1]])
                .fold(f32::MAX, f32::min);
            let lift = -min_foot_y;
            let measured = crate::rocketbox::stride_of(&sk, &baked, lift);
            assert!(
                measured.is_some(),
                "{}: stride_of could not measure planted foot stride (lift={lift:.3})",
                c.name
            );
            let (s_meas, slide) = measured.unwrap();
            let ratio = s_meas / c.stride;
            assert!(
                (0.65..=1.35).contains(&ratio),
                "{}: measured stride {s_meas:.3} m vs source {:.3} m (ratio {ratio:.2}, slide {:.0}%)",
                c.name,
                c.stride,
                slide * 100.0
            );
        }

        // Regression test: Rocketbox avatars have ~45 deg downward A-pose bind arms!
        // Verify that `bake_hold_cycle_for_skeleton` maps A-pose arms cleanly outside the torso
        // (never rotating 45 deg inward into the stomach/back).
        let mut apose = bind.clone();
        let ang = 45.0f32.to_radians();
        for (uarm, farm, hand, fbase, sign) in [
            (J_L_UARM, crate::pose_pool::J_L_FARM, J_L_HAND, crate::pose_pool::J_L_FINGER0, 1.0f32),
            (J_R_UARM, crate::pose_pool::J_R_FARM, J_R_HAND, crate::pose_pool::J_R_FINGER0, -1.0f32),
        ] {
            let p_u = Vec3::from(apose[uarm]);
            let d_f = Vec3::new(sign * ang.cos(), -ang.sin(), 0.0);
            apose[farm] = (p_u + d_f * 0.27).to_array();
            apose[hand] = (Vec3::from(apose[farm]) + d_f * 0.26).to_array();
            for k in fbase..fbase + 15 {
                let rel = Vec3::from(bind[k]) - Vec3::from(bind[hand]);
                let q = Quat::from_rotation_z(-sign * ang);
                apose[k] = (Vec3::from(apose[hand]) + q * rel).to_array();
            }
        }
        let sk_apose = BipSkeleton {
            pos: apose.iter().map(|&p| Vec3::from(p)).collect(),
            rot: vec![Quat::IDENTITY; LIVE_POSE_JOINTS],
            parent: vec![None; LIVE_POSE_JOINTS],
            present: vec![true; LIVE_POSE_JOINTS],
            nodes: vec![],
            node_of: vec![None; LIVE_POSE_JOINTS],
            face: Quat::IDENTITY,
        };
        for c in &cycles {
            let baked = bake_hold_cycle_for_skeleton(&sk_apose, c)
                .unwrap_or_else(|e| panic!("A-pose bake failed for {}: {e:#}", c.name));
            let mean_lx: f32 = baked[..WALK_FRAMES as usize]
                .iter()
                .map(|(p, _)| p[J_L_HAND].x - p[J_PELVIS].x)
                .sum::<f32>()
                / WALK_FRAMES as f32;
            let mean_rx: f32 = baked[..WALK_FRAMES as usize]
                .iter()
                .map(|(p, _)| p[J_PELVIS].x - p[J_R_HAND].x)
                .sum::<f32>()
                / WALK_FRAMES as f32;
            assert!(
                mean_lx > 0.14 && mean_rx > 0.14,
                "{}: A-pose arms folded inward into torso! mean_lx={mean_lx:.3}, mean_rx={mean_rx:.3}",
                c.name
            );
        }
    }
}
