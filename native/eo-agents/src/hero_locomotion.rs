//! 6-layer AAA-grade hero character locomotion engine (`--hero-locomotion`).
//!
//! Combines six tightly coupled real-time animation stages on the CPU (~0.10 ms/frame)
//! to evaluate a full 55-joint `BipPose` every frame from the 60 fps HOLD + CMU
//! continuous motion database:
//!
//! 1. **Physics-Coupled Trajectory Prediction & 8-Regime Bucketed Motion Matching**:
//!    predicts future local positions/facings (`+0.20, +0.40, +0.60 s`) directly from
//!    exact character momentum & acceleration plus past trajectory (`-0.20 s`), foot
//!    states, arm-swing phase, and torso counter-twist across 8 partitioned regimes
//!    (`Idle`, `Walk`, `Jog`, `Run`, `Sprint`, `Stop`, `TurnInPlace`, `Jump`) with
//!    minimum-dwell anti-thrash stability, 18% continuing-pose bias, and dedicated
//!    180° plant-and-cut pivot routing.
//! 2. **Distance Matching**: drives braking stops monotonically by remaining physical
//!    stopping distance (`v^2 / 2a`) so the braking foot plants at the exact rest point.
//! 3. **Spring-Damper Inertialization**: switches clips instantaneously and decays
//!    parent-relative joint pose & angular-velocity discontinuities analytically via
//!    an exact critically damped spring damper (zero crossfade lag, exact bone lengths).
//! 4. **Orientation Warping & Gait-Aware Hand Articulation**: aligns the lower body to
//!    the velocity vector while counter-rotating the spine, preserves full athletic arm
//!    swing, and dynamically curls the 30 finger joints from relaxed walk cascade into
//!    semi-closed athletic runner fists with hip-clearance protection.
//! 5. **Spine-Distributed Weight, Banking, SF Hill Posture, Root-Yaw Lag & Gaze**:
//!    keeps world root upright while distributing centripetal turn banking, plant-and-cut
//!    lean, accel/brake pitch, uphill/downhill SF hill posture, footstrike pelvis impact
//!    absorption, idle turn-in-place root yaw lag, and anticipatory gaze + camera look-at.
//! 6. **Unified Single-Pass Stride Warp + Two-Phase Heel/Toe-Ball World Foot Locking**:
//!    combines stride warping, zero-onset-slip world-space heel/ankle locking, push-off
//!    toe-ball anchoring (letting the heel roll up naturally while keeping the forefoot
//!    pinned), uphill swing clearance, soft-limit knee IK (zero knee pop), and terrain-
//!    normal sole conformance in one clean leg IK solve.

use crate::cmu_retarget::{
    CORE_COUNT, CorePose, FEATURE_DIM, FrameMeta, HERO_DB_FPS, MotionDatabase, MotionRegime,
};
use crate::pose_pool::{
    BipPose, J_HEAD, J_L_CALF, J_L_CLAV, J_L_FARM, J_L_FINGER0, J_L_FOOT, J_L_HAND, J_L_THIGH,
    J_L_TOE, J_L_UARM, J_NECK, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM, J_R_FINGER0, J_R_FOOT,
    J_R_HAND, J_R_THIGH, J_R_TOE, J_R_UARM, J_SPINE, J_SPINE1, J_SPINE2, LIVE_POSE_JOINTS,
};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};

static HERO_LOCOMOTION_ON: AtomicBool = AtomicBool::new(false);

/// (`--hero-locomotion` / `--no-hero-locomotion`) Enable the 6-layer continuous
/// motion-matching player locomotion system.
pub fn set_enabled(on: bool) {
    HERO_LOCOMOTION_ON.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    HERO_LOCOMOTION_ON.load(Ordering::Relaxed)
}

/// Write exact `joints * 3` 3x4 skinning rows (matching `agents_common.wgsl`'s live palette)
/// into `out` without padding to `HERO_MAX_JOINTS`.
pub fn write_skin_rows_exact(pose: &BipPose, bind: &[[f32; 3]], joints: usize, out: &mut Vec<[f32; 4]>) {
    let n = joints.min(LIVE_POSE_JOINTS).min(bind.len());
    out.reserve(joints * 3);
    for k in 0..n {
        let b = Vec3::from(bind[k]);
        let m = Mat4::from_translation(pose.pos[k]) * Mat4::from_quat(pose.dq[k]) * Mat4::from_translation(-b);
        let rows = m.transpose().to_cols_array_2d();
        out.push(rows[0]);
        out.push(rows[1]);
        out.push(rows[2]);
    }
    for _ in n..joints {
        out.push([1.0, 0.0, 0.0, 0.0]);
        out.push([0.0, 1.0, 0.0, 0.0]);
        out.push([0.0, 0.0, 1.0, 0.0]);
    }
}

/// Parent index within the 22-joint `CORE_BIP` table (`None` for pelvis).
const CORE_PARENT: [Option<usize>; CORE_COUNT] = [
    None,     // 0 Pelvis
    Some(0),  // 1 Spine
    Some(1),  // 2 Spine1
    Some(2),  // 3 Spine2
    Some(3),  // 4 Neck
    Some(4),  // 5 Head
    Some(3),  // 6 L Clav
    Some(6),  // 7 L UArm
    Some(7),  // 8 L FArm
    Some(8),  // 9 L Hand
    Some(3),  // 10 R Clav
    Some(10), // 11 R UArm
    Some(11), // 12 R FArm
    Some(12), // 13 R Hand
    Some(0),  // 14 L Thigh
    Some(14), // 15 L Calf
    Some(15), // 16 L Foot
    Some(16), // 17 L Toe
    Some(0),  // 18 R Thigh
    Some(18), // 19 R Calf
    Some(19), // 20 R Foot
    Some(20), // 21 R Toe
];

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
fn track_spring_f32(x: &mut f32, v: &mut f32, x_goal: f32, halflife: f32, dt: f32) {
    let mut dx = *x - x_goal;
    decay_spring_damper_f32(&mut dx, v, halflife, dt);
    *x = x_goal + dx;
}

#[inline]
fn quat_to_scaled_axis_short(mut q: Quat) -> Vec3 {
    if q.w < 0.0 {
        q = -q;
    }
    let (axis, angle) = q.normalize().to_axis_angle();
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

#[inline]
fn wrap_angle(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn core_to_local_quats(p: &CorePose) -> [Quat; CORE_COUNT] {
    let mut w = [Quat::IDENTITY; CORE_COUNT];
    for i in 0..CORE_COUNT {
        let q = Quat::from_array(p.dq[i]);
        w[i] = if q.is_finite() && q.length_squared() > 1e-6 { q.normalize() } else { Quat::IDENTITY };
    }
    let mut loc = [Quat::IDENTITY; CORE_COUNT];
    loc[0] = w[0];
    for i in 1..CORE_COUNT {
        let par = CORE_PARENT[i].unwrap_or(0);
        loc[i] = (w[par].inverse() * w[i]).normalize();
    }
    loc
}

fn core_from_local_quats(pelvis_pos: Vec3, loc: &[Quat; CORE_COUNT]) -> CorePose {
    let mut w = [Quat::IDENTITY; CORE_COUNT];
    w[0] = loc[0].normalize();
    for i in 1..CORE_COUNT {
        let par = CORE_PARENT[i].unwrap_or(0);
        w[i] = (w[par] * loc[i]).normalize();
    }
    let mut dq = [[0.0f32; 4]; CORE_COUNT];
    for i in 0..CORE_COUNT {
        dq[i] = w[i].to_array();
    }
    CorePose { pelvis_pos: pelvis_pos.to_array(), dq }
}

// ------------------------------------------------------------------ Soft-Limit 2-Bone Leg IK

/// 2-bone analytical leg IK with smooth asymptotic soft-knee extension clamping
/// (prevents harsh knee hyperextension pops during long sprint strides), singularity-free
/// knee-plane tracking, and a medial valgus guard (`side_sign = +1` left, `-1` right) so
/// knees never bow inward.
pub(crate) fn solve_soft_leg_ik(pose: &mut BipPose, thigh: usize, calf: usize, foot: usize, target: Vec3, side_sign: f32) {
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
    let min_reach = (l1 - l2).abs() + 0.015;
    let soft_start = max_reach * 0.976;
    let soft_cap = max_reach * 0.994;
    let dist = if raw_dist <= min_reach {
        min_reach
    } else if raw_dist > soft_start {
        let margin = (soft_cap - soft_start).max(1e-4);
        soft_start + margin * ((raw_dist - soft_start) / margin).tanh()
    } else {
        raw_dist
    };
    let dn = d_vec.normalize_or(Vec3::NEG_Y);

    let anim_off = (p_m - p_r) - dn * (p_m - p_r).dot(dn);
    let bend_w = smoothstep(0.025, 0.095, anim_off.length());
    let thigh_fwd = (pose.dq[thigh] * Vec3::Z).normalize_or(Vec3::Z);
    let fallback = (thigh_fwd - dn * thigh_fwd.dot(dn)).normalize_or(Vec3::Z);
    let mut pole = if bend_w > 1e-4 {
        fallback.lerp(anim_off.normalize(), bend_w).normalize_or(fallback)
    } else {
        fallback
    };
    // Anatomical valgus guard: prevent knee bend pole from tilting medially inward
    // (left leg is +X so medial is -X; right leg is -X so medial is +X).
    let medial_tilt = -pole.x * side_sign;
    if medial_tilt > 0.06 {
        pole.x = -0.06 * side_sign;
        pole = (pole - dn * pole.dot(dn)).normalize_or(fallback);
    }

    let ca = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sa = (1.0 - ca * ca).max(0.0).sqrt();
    let mid_want = p_r + dn * (l1 * ca) + pole * (l1 * sa);
    let end_want = p_r + dn * dist;

    let cur_u = (pose.pos[calf] - p_r).normalize_or(dn);
    let want_u = (mid_want - p_r).normalize_or(dn);
    let q_root = Quat::from_rotation_arc(cur_u, want_u);
    pose.rotate_subtree(thigh, q_root);

    let cur_l = (pose.pos[foot] - pose.pos[calf]).normalize_or(dn);
    let want_l = (end_want - pose.pos[calf]).normalize_or(dn);
    let q_mid = Quat::from_rotation_arc(cur_l, want_l);
    pose.rotate_subtree(calf, q_mid);
}

// ------------------------------------------------------------------ Gait-Aware Athletic Hand Articulation

/// Compute orthonormal `(fingers_dir, thumb_side_lat, palm_normal)` basis for left or right hand
/// (matches `pose_pool::hand_local_basis` exactly on the Rocketbox 55-joint Bip01 rig).
fn loco_hand_basis(pose: &BipPose, right: bool) -> (Vec3, Vec3, Vec3) {
    let (hand, fbase, sign) = if right {
        (J_R_HAND, J_R_FINGER0, 1.0f32)
    } else {
        (J_L_HAND, J_L_FINGER0, -1.0f32)
    };
    let f1 = fbase + 3; // index
    let f2 = fbase + 6; // middle
    let f4 = fbase + 12; // pinky
    let f_dir = (pose.pos[f2] - pose.pos[hand]).normalize_or(Vec3::NEG_Y);
    let lat_raw = (pose.pos[f1] - pose.pos[f4]).normalize_or(Vec3::Z);
    let palm_n = (sign * lat_raw.cross(f_dir)).normalize_or(if right { Vec3::X } else { Vec3::NEG_X });
    let lat = (f_dir.cross(palm_n) * sign).normalize_or(lat_raw);
    (f_dir, lat, palm_n)
}

/// Orient wrist + distribute 48% axial pronation/supination twist onto the forearm so the
/// palm ALWAYS faces naturally inward toward the torso without wrist candy-wrapper pinching.
fn orient_loco_hand_frame(pose: &mut BipPose, right: bool, want_fdir: Vec3, want_palm: Vec3) {
    let (farm, hand) = if right { (J_R_FARM, J_R_HAND) } else { (J_L_FARM, J_L_HAND) };
    let tu = want_fdir.normalize_or(Vec3::NEG_Y);
    let tv_raw = want_palm - tu * want_palm.dot(tu);
    let tv = tv_raw.normalize_or(if right { Vec3::X } else { Vec3::NEG_X });
    let tw = tu.cross(tv).normalize_or(Vec3::Z);
    let m_tgt = Mat3::from_cols(tu, tv, tw);

    let rot_to_target = |p: &BipPose| -> Quat {
        let (cu, _cl, cv) = loco_hand_basis(p, right);
        let cw = cu.cross(cv).normalize_or(Vec3::Z);
        let m_cur = Mat3::from_cols(cu, cv, cw);
        let q = Quat::from_mat3(&(m_tgt * m_cur.transpose())).normalize();
        if q.w < 0.0 { -q } else { q }
    };

    let q_total = rot_to_target(pose);
    let fa = (pose.pos[hand] - pose.pos[farm]).normalize_or(tu);
    let proj = fa * q_total.xyz().dot(fa);
    let twist_sq = proj.length_squared() + q_total.w * q_total.w;
    if twist_sq > 1e-6 {
        let mut q_twist = Quat::from_xyzw(proj.x, proj.y, proj.z, q_total.w).normalize();
        if q_twist.w < 0.0 {
            q_twist = -q_twist;
        }
        pose.rotate_subtree(farm, Quat::IDENTITY.slerp(q_twist, 0.48).normalize());
    }
    let q_rem = rot_to_target(pose);
    pose.rotate_subtree(hand, q_rem);
}

/// Articulate both hands & all 30 finger joints for continuous athletic locomotion:
/// - Preserves 100% of natural optical-mocap upper-arm & forearm swing (NEVER forces
///   swinging arms downward!).
/// - Orients BOTH left and right palms cleanly inward toward the body (with 48% forearm
///   pronation split, fixing any mocap forearm roll offset so neither hand ever flips outward).
/// - Adducts fingers cleanly and curls all 30 finger joints from a natural relaxed walk
///   cascade into athletic semi-closed runner fists with tucked thumb opposition!
pub(crate) fn articulate_locomotion_hands(pose: &mut BipPose, bind: &[[f32; 3]], speed: f32) {
    let run_curl = smoothstep(1.95, 4.60, speed);
    let pelvis = pose.pos[J_PELVIS];

    for (right, uarm, farm, hand, fbase, sign) in [
        (false, J_L_UARM, J_L_FARM, J_L_HAND, J_L_FINGER0, -1.0f32),
        (true, J_R_UARM, J_R_FARM, J_R_HAND, J_R_FINGER0, 1.0f32),
    ] {
        // 1. Subtle hip/thigh clearance guard (only nudges outward if hand penetrates hip volume).
        let hp = pose.pos[hand];
        let rel_h = hp - pelvis;
        let lat_out = rel_h.x * (-sign);
        if rel_h.y > -0.25 && rel_h.y < 0.22 && rel_h.z.abs() < 0.16 && lat_out < 0.175 {
            let push = (0.175 - lat_out).min(0.055);
            let cur_u = (pose.pos[farm] - pose.pos[uarm]).normalize_or(Vec3::NEG_Y);
            let want_u = (cur_u + Vec3::new(-sign * push * 2.4, 0.0, 0.0)).normalize_or(cur_u);
            pose.rotate_subtree(uarm, Quat::from_rotation_arc(cur_u, want_u));
        }

        // 2. Align wrist along forearm (<= 14° natural wrist freedom) and smoothly roll BOTH palms
        //    inward toward the medial torso plane (thumb forward/up, palm facing body!).
        let fa_dir = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
        let (cur_f, _cur_l, cur_p) = loco_hand_basis(pose, right);
        let max_wrist = (14.0 - 4.0 * run_curl).to_radians();
        let wrist_ang = fa_dir.dot(cur_f).clamp(-1.0, 1.0).acos();
        let want_f = if wrist_ang > max_wrist && wrist_ang > 1e-4 {
            let q = Quat::from_rotation_arc(fa_dir, cur_f);
            (Quat::IDENTITY.slerp(q, max_wrist / wrist_ang).normalize() * fa_dir).normalize_or(fa_dir)
        } else {
            cur_f
        };
        // Natural anatomical palm inward normal: left hand faces -X (sign=-1), right faces +X (sign=+1),
        // slightly tilted downward-back at rest and squarely medial during running!
        let medial_palm = Vec3::new(sign * 0.94, -0.10 * (1.0 - run_curl), -0.32 + 0.16 * run_curl).normalize();
        let want_p = (Quat::IDENTITY
            .slerp(Quat::from_rotation_arc(cur_p, medial_palm), 0.88)
            .normalize()
            * cur_p)
            .normalize_or(medial_palm);
        orient_loco_hand_frame(pose, right, want_f, want_p);

        // 3. Reset all 15 finger joints cleanly to bind under `pose.dq[hand]`, gently adduct outer
        //    fingers together (eliminating spider-claw splay), and curl cleanly inward toward +palm_n!
        let q_hand = pose.dq[hand];
        for k in fbase..fbase + 15 {
            pose.dq[k] = q_hand;
        }
        pose.solve_fk(bind);

        let (f_dir, lat, palm_n) = loco_hand_basis(pose, right);
        let flex_axis = f_dir.cross(palm_n).normalize_or(lat);

        let adduct_degs = [5.0f32, 0.5, -4.5, -8.0];
        let walk_degs: [[f32; 3]; 4] = [
            [15.0, 22.0, 12.0], // index
            [18.0, 25.0, 14.0], // middle
            [22.0, 29.0, 16.0], // ring
            [26.0, 33.0, 18.0], // pinky
        ];
        let run_degs: [[f32; 3]; 4] = [
            [48.0, 68.0, 42.0], // index
            [52.0, 72.0, 44.0], // middle
            [55.0, 75.0, 46.0], // ring
            [58.0, 78.0, 48.0], // pinky
        ];
        for f in 0..4usize {
            let j0 = fbase + (f + 1) * 3;
            let add_rad = (sign * adduct_degs[f]).to_radians();
            if add_rad.abs() > 1e-4 {
                pose.rotate_subtree(j0, Quat::from_axis_angle(palm_n, add_rad));
            }
            for seg in 0..3usize {
                let deg = walk_degs[f][seg] + (run_degs[f][seg] - walk_degs[f][seg]) * run_curl;
                pose.rotate_subtree(j0 + seg, Quat::from_axis_angle(flex_axis, deg.to_radians()));
            }
        }

        // 4. Anatomical thumb opposition tucked neatly along the index finger (NEVER splayed outward!).
        let t0 = fbase;
        let t1 = fbase + 1;
        let t2 = fbase + 2;
        let t_dir = (pose.pos[t1] - pose.pos[t0]).normalize_or(f_dir);
        let want_t = (f_dir * (0.82 - 0.14 * run_curl)
            + palm_n * (0.44 + 0.24 * run_curl)
            + lat * (0.18 - 0.10 * run_curl))
            .normalize_or(f_dir);
        let q_opp = Quat::IDENTITY
            .slerp(Quat::from_rotation_arc(t_dir, want_t), 0.52 + 0.28 * run_curl)
            .normalize();
        pose.rotate_subtree(t0, q_opp);
        let t_dir1 = (pose.pos[t2] - pose.pos[t1]).normalize_or(f_dir);
        let t_axis = t_dir1.cross(palm_n).normalize_or(flex_axis);
        pose.rotate_subtree(t1, Quat::from_axis_angle(t_axis, (12.0 + 20.0 * run_curl).to_radians()));
        pose.rotate_subtree(t2, Quat::from_axis_angle(t_axis, (14.0 + 22.0 * run_curl).to_radians()));
    }
}

// ------------------------------------------------------------------ Layer 3: Inertializer

/// Parent-relative spring-damper pose inertializer over all 22 core joints.
#[derive(Clone, Debug)]
pub struct PoseInertializer {
    pos_off: Vec3,
    pos_vel: Vec3,
    rot_off: [Vec3; CORE_COUNT],
    rot_vel: [Vec3; CORE_COUNT],
    halflife: f32,
}

impl Default for PoseInertializer {
    fn default() -> Self {
        Self {
            pos_off: Vec3::ZERO,
            pos_vel: Vec3::ZERO,
            rot_off: [Vec3::ZERO; CORE_COUNT],
            rot_vel: [Vec3::ZERO; CORE_COUNT],
            halflife: 0.095,
        }
    }
}

impl PoseInertializer {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn transition(
        &mut self,
        cur_output: &CorePose,
        prev_output: &CorePose,
        new_src: &CorePose,
        new_next: &CorePose,
        dt: f32,
        new_dt: f32,
        halflife: f32,
    ) {
        let dt = dt.max(1e-3);
        let new_dt = new_dt.max(1e-3);
        self.halflife = halflife.clamp(0.045, 0.22);

        let cur_p = Vec3::from(cur_output.pelvis_pos);
        let prev_p = Vec3::from(prev_output.pelvis_pos);
        let new_p = Vec3::from(new_src.pelvis_pos);
        let next_p = Vec3::from(new_next.pelvis_pos);

        let cur_v = ((cur_p - prev_p) / dt).clamp(Vec3::splat(-4.5), Vec3::splat(4.5));
        let new_v = ((next_p - new_p) / new_dt).clamp(Vec3::splat(-4.5), Vec3::splat(4.5));
        self.pos_off = (cur_p - new_p).clamp(Vec3::splat(-0.45), Vec3::splat(0.45));
        self.pos_vel = (cur_v - new_v).clamp(Vec3::splat(-6.5), Vec3::splat(6.5));

        let cur_l = core_to_local_quats(cur_output);
        let prev_l = core_to_local_quats(prev_output);
        let new_l = core_to_local_quats(new_src);
        let next_l = core_to_local_quats(new_next);

        for i in 0..CORE_COUNT {
            let dq_off = (cur_l[i] * new_l[i].inverse()).normalize();
            let cur_w = quat_to_scaled_axis_short(cur_l[i] * prev_l[i].inverse()) / dt;
            let new_w = quat_to_scaled_axis_short(next_l[i] * new_l[i].inverse()) / new_dt;
            self.rot_off[i] = quat_to_scaled_axis_short(dq_off);
            self.rot_vel[i] = (cur_w - new_w).clamp(Vec3::splat(-12.0), Vec3::splat(12.0));
        }
    }

    pub fn apply(&mut self, target: &CorePose, dt: f32) -> CorePose {
        if dt > 0.0 {
            decay_spring_damper_vec3(&mut self.pos_off, &mut self.pos_vel, self.halflife, dt);
            for i in 0..CORE_COUNT {
                decay_spring_damper_vec3(&mut self.rot_off[i], &mut self.rot_vel[i], self.halflife, dt);
            }
        }
        let mut loc = core_to_local_quats(target);
        for i in 0..CORE_COUNT {
            if self.rot_off[i].length_squared() > 1e-8 {
                loc[i] = (quat_from_scaled_axis(self.rot_off[i]) * loc[i]).normalize();
            }
        }
        let pelvis = Vec3::from(target.pelvis_pos) + self.pos_off;
        core_from_local_quats(pelvis, &loc)
    }
}

// ------------------------------------------------------------------ Layer 6: Two-Phase World Foot Lock

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum LockPhase {
    #[default]
    Swing,
    FullFoot,
    ToeOff,
}

#[derive(Clone, Copy, Debug, Default)]
struct FootLockState {
    phase: LockPhase,
    ankle_anchor_xz: [f32; 2],
    toe_anchor_xz: [f32; 2],
    lock_weight: f32,
    toe_weight: f32,
    was_contact: bool,
}

// ------------------------------------------------------------------ Inputs / Outputs / State

#[derive(Clone, Debug)]
pub struct HeroLocoInput {
    /// Player feet world position (metres).
    pub pos: Vec3,
    /// Character facing yaw (radians; forward = `(sin yaw, 0, cos yaw)`).
    pub yaw: f32,
    /// Optional player camera / look yaw (radians) for subtle idle & cruise gaze awareness.
    pub look_yaw: Option<f32>,
    /// Exact world horizontal velocity `[vx, vz]` (m/s) from `player.momentum`.
    pub vel_xz: Option<[f32; 2]>,
    /// Exact world horizontal acceleration `[ax, az]` (m/s²) from `player.momentum`.
    pub accel_xz: Option<[f32; 2]>,
    /// Exact 180° planted reversal heading (`player.momentum.plant_yaw`) when cutting back.
    pub plant_yaw: Option<f32>,
    /// Smooth sprint build factor `0.0..=1.0` (`player.sprint`).
    pub sprint_blend: f32,
    /// Ground speed magnitude (m/s).
    pub speed: f32,
    /// Frame delta time (seconds).
    pub dt: f32,
    /// Elapsed world time (seconds).
    pub time: f64,
    /// Drawn avatar visual scale (`eo_data::groundscale::people() * height_scale`).
    pub scale: f32,
    pub crouching: bool,
    pub airborne: bool,
    /// Optional native standing idle pose (from Rocketbox neutral idle clip).
    pub idle_pose: Option<CorePose>,
    /// Pelvis height ratio when evaluating onto a different proportion group's bind
    /// (e.g. a `--player-dna` archetype whose bind pelvis height differs from `hl.bind`);
    /// `1.0` for the primary player skeleton.
    pub pelvis_y_scale: f32,
}

impl Default for HeroLocoInput {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            yaw: 0.0,
            look_yaw: None,
            vel_xz: None,
            accel_xz: None,
            plant_yaw: None,
            sprint_blend: 0.0,
            speed: 0.0,
            dt: 1.0 / 60.0,
            time: 0.0,
            scale: 1.0,
            crouching: false,
            airborne: false,
            idle_pose: None,
            pelvis_y_scale: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HeroLocoDiagnostics {
    pub clip_idx: u16,
    pub frame: f32,
    pub regime: MotionRegime,
    pub stride_warp: f32,
    pub playrate: f32,
    pub bank_rad: f32,
    pub pitch_rad: f32,
    pub gaze_yaw_rad: f32,
    pub l_locked: bool,
    pub r_locked: bool,
    pub l_toe_locked: bool,
    pub r_toe_locked: bool,
    pub pivoting: bool,
    pub searches: u64,
    pub switches: u64,
}

#[derive(Clone, Copy, Debug)]
struct PastSample {
    time: f64,
    pos_xz: [f32; 2],
}

/// Persistent per-character state for the 6-layer hero locomotion engine.
#[derive(Clone, Debug)]
pub struct HeroLocomotionController {
    initialized: bool,
    last_pos: Vec3,
    last_yaw: f32,
    last_speed: f32,
    shown_speed: f32,
    vel_xz: [f32; 2],
    accel_fwd: f32,
    yaw_rate: f32,
    past_ring: VecDeque<PastSample>,

    // Motion Matching playback & anti-thrash state
    active_frame: f32,
    active_regime: MotionRegime,
    search_timer: f32,
    dwell_timer: f32,
    in_idle: bool,
    in_stop: bool,
    in_pivot: bool,
    pivot_cooldown: f32,
    was_airborne: bool,
    stop_dist_rem: f32,

    // Inertialization state
    inertializer: PoseInertializer,
    prev_core_out: CorePose,
    last_core_out: CorePose,

    // Procedural weight / banking / orientation warping / root-yaw-lag springs
    move_angle: f32,
    root_yaw_offset: f32,
    bank_rad: f32,
    bank_vel: f32,
    pitch_rad: f32,
    pitch_vel: f32,
    gaze_yaw: f32,
    gaze_vel: f32,
    pelvis_impact_y: f32,
    pelvis_impact_vel: f32,
    pelvis_ground_drop: f32,
    pelvis_reach_drop: f32,
    crouch_blend: f32,

    // Two-phase world-space foot lock states
    feet: [FootLockState; 2],

    // Diagnostics
    searches: u64,
    switches: u64,
}

impl Default for HeroLocomotionController {
    fn default() -> Self {
        Self {
            initialized: false,
            last_pos: Vec3::ZERO,
            last_yaw: 0.0,
            last_speed: 0.0,
            shown_speed: 0.0,
            vel_xz: [0.0, 0.0],
            accel_fwd: 0.0,
            yaw_rate: 0.0,
            past_ring: VecDeque::with_capacity(32),
            active_frame: 0.0,
            active_regime: MotionRegime::Idle,
            search_timer: 0.0,
            dwell_timer: 1.0,
            in_idle: true,
            in_stop: false,
            in_pivot: false,
            pivot_cooldown: 0.0,
            was_airborne: false,
            stop_dist_rem: 0.0,
            inertializer: PoseInertializer::default(),
            prev_core_out: CorePose::default(),
            last_core_out: CorePose::default(),
            move_angle: 0.0,
            root_yaw_offset: 0.0,
            bank_rad: 0.0,
            bank_vel: 0.0,
            pitch_rad: 0.0,
            pitch_vel: 0.0,
            gaze_yaw: 0.0,
            gaze_vel: 0.0,
            pelvis_impact_y: 0.0,
            pelvis_impact_vel: 0.0,
            pelvis_ground_drop: 0.0,
            pelvis_reach_drop: 0.0,
            crouch_blend: 0.0,
            feet: [FootLockState::default(); 2],
            searches: 0,
            switches: 0,
        }
    }
}

impl HeroLocomotionController {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Evaluate one frame of the 6-layer AAA locomotion pipeline, returning the
    /// full 55-joint `BipPose` plus diagnostics.
    pub fn step(
        &mut self,
        db: &MotionDatabase,
        bind: &[[f32; 3]],
        inp: &HeroLocoInput,
        ground_fn: impl Fn(f64, f64) -> f64,
    ) -> (BipPose, HeroLocoDiagnostics) {
        self.evaluate(db, bind, inp, ground_fn, None)
    }

    /// Residents use the same search, inertialization and stride warping.
    /// Return their unpinned pose and recorded stance to the live pose layer,
    /// which owns their world anchors after upper-body and prop blending.
    pub(crate) fn sample_resident(
        &mut self,
        db: &MotionDatabase,
        bind: &[[f32; 3]],
        inp: &HeroLocoInput,
        future_offsets_xz: &[[f32; 2]; 3],
        ground_fn: impl Fn(f64, f64) -> f64,
    ) -> (BipPose, HeroLocoDiagnostics) {
        let (mut pose, motion) = self.evaluate(db, bind, inp, ground_fn, Some(future_offsets_xz));
        let factor = motion.stride_warp - 1.0;
        if !inp.airborne && factor.abs() > 0.015 {
            let travel = Vec3::new(self.move_angle.sin(), 0.0, self.move_angle.cos());
            let hips = (pose.pos[J_L_THIGH] + pose.pos[J_R_THIGH]) * 0.5;
            for (thigh, calf, foot, side) in [
                (J_L_THIGH, J_L_CALF, J_L_FOOT, 1.0),
                (J_R_THIGH, J_R_CALF, J_R_FOOT, -1.0),
            ] {
                let ankle = pose.pos[foot];
                let target = ankle + travel * ((ankle - hips).dot(travel) * factor);
                solve_soft_leg_ik(&mut pose, thigh, calf, foot, target, side);
            }
        }
        (pose, motion)
    }

    fn evaluate(
        &mut self,
        db: &MotionDatabase,
        bind: &[[f32; 3]],
        inp: &HeroLocoInput,
        ground_fn: impl Fn(f64, f64) -> f64,
        resident_offsets: Option<&[[f32; 2]; 3]>,
    ) -> (BipPose, HeroLocoDiagnostics) {
        let dt = inp.dt.clamp(1e-4, 0.12);
        let scale = inp.scale.max(0.25);
        let idle_core = inp.idle_pose.unwrap_or(db.idle_pose);
        let resident = resident_offsets.is_some();
        let sy = inp.yaw.sin();
        let cy = inp.yaw.cos();
        // The database stores local metres at the source rig size. Use the
        // same conversion as resident cadence and stride warping.
        let rig_scale = scale * inp.pelvis_y_scale.clamp(0.75, 1.35);
        let path = resident_offsets
            .map(|samples| {
                samples.map(|[x, z]| Vec2::new(x * cy - z * sy, x * sy + z * cy) / rig_scale)
            })
            .filter(|samples| samples.iter().all(|p| p.is_finite()));
        // Navigation clamps both later samples at the goal. Measure along
        // the bend so the stop clip has room for the last step around it.
        let stop_distance = path.and_then(|[near, middle, far]| {
            (middle == far).then(|| near.length() + near.distance(middle))
        });

        // 0. Initialize on first frame or teleport (> 3.0 m single-frame jump).
        let jumped = self.initialized && (inp.pos - self.last_pos).length_squared() > 9.0;
        if !self.initialized || jumped {
            self.reset();
            self.initialized = true;
            self.last_pos = inp.pos;
            self.last_yaw = inp.yaw;
            self.last_speed = inp.speed.max(0.0);
            self.shown_speed = inp.speed.max(0.0);
            let fwd = [inp.yaw.sin(), inp.yaw.cos()];
            self.vel_xz = inp.vel_xz.unwrap_or([fwd[0] * self.shown_speed, fwd[1] * self.shown_speed]);
            self.was_airborne = inp.airborne;
            self.in_idle = self.shown_speed < 0.14 && !inp.airborne;
            self.last_core_out = idle_core;
            self.prev_core_out = idle_core;
            self.past_ring.push_back(PastSample { time: inp.time, pos_xz: [inp.pos.x, inp.pos.z] });
            if !self.in_idle && !db.search_frames.is_empty() {
                self.active_frame = self.initial_match(db, inp.yaw, path);
            }
        }

        // 1. Observe exact momentum velocity, acceleration, yaw rate, and past trajectory.
        let target_speed = if inp.airborne { self.shown_speed } else { inp.speed.max(0.0) };
        let disp_xz = [inp.pos.x - self.last_pos.x, inp.pos.z - self.last_pos.z];
        let raw_vel = inp.vel_xz.unwrap_or_else(|| {
            let d = disp_xz[0].hypot(disp_xz[1]);
            if d > 1e-4 && d < 3.0 {
                [disp_xz[0] / dt, disp_xz[1] / dt]
            } else {
                [sy * target_speed, cy * target_speed]
            }
        });
        let av = if inp.vel_xz.is_some() { 1.0 - (-dt / 0.035).exp() } else { 1.0 - (-dt / 0.060).exp() };
        self.vel_xz[0] += (raw_vel[0] - self.vel_xz[0]) * av;
        self.vel_xz[1] += (raw_vel[1] - self.vel_xz[1]) * av;

        let tau_s = if target_speed > self.shown_speed { 0.065 } else { 0.12 };
        let aspd = 1.0 - (-dt / tau_s).exp();
        self.shown_speed += (target_speed - self.shown_speed) * aspd;

        let dyaw_step = wrap_angle(inp.yaw - self.last_yaw);
        let raw_yaw_rate = (dyaw_step / dt).clamp(-12.0, 12.0);
        let ay = 1.0 - (-dt / 0.065).exp();
        let prev_yaw_rate = self.yaw_rate;
        self.yaw_rate += (raw_yaw_rate - self.yaw_rate) * ay;

        let raw_acc = if let Some([ax, az]) = inp.accel_xz {
            (ax * sy + az * cy).clamp(-18.0, 18.0)
        } else {
            ((target_speed - self.last_speed) / dt).clamp(-18.0, 18.0)
        };
        let aa = 1.0 - (-dt / 0.09).exp();
        self.accel_fwd += (raw_acc - self.accel_fwd) * aa;

        self.past_ring.push_back(PastSample { time: inp.time, pos_xz: [inp.pos.x, inp.pos.z] });
        while self.past_ring.len() > 2 && inp.time - self.past_ring.front().unwrap().time > 0.45 {
            self.past_ring.pop_front();
        }

        // Landing impulse detection!
        if !inp.airborne && self.was_airborne {
            let drop_v = ((self.last_pos.y - inp.pos.y) / dt).clamp(0.5, 6.5);
            self.pelvis_impact_vel -= (0.45 + drop_v * 0.13).min(1.15);
        }
        self.was_airborne = inp.airborne;

        // 1b. Detect Turn-in-Place root yaw lag and 180° Plant-and-Cut pivots!
        self.pivot_cooldown = (self.pivot_cooldown - dt).max(0.0);
        let vel_mag = self.vel_xz[0].hypot(self.vel_xz[1]);
        let vel_vs_facing = if vel_mag > 0.6 {
            let v_yaw = self.vel_xz[0].atan2(self.vel_xz[1]);
            wrap_angle(inp.yaw - v_yaw).abs()
        } else {
            0.0
        };
        let want_pivot = !inp.airborne
            && self.shown_speed > 1.25
            && (inp.plant_yaw.is_some() || vel_vs_facing > 1.55);
        let started_pivot = want_pivot && !self.in_pivot && self.pivot_cooldown <= 0.0;
        if started_pivot {
            self.pivot_cooldown = 0.35;
        }
        self.in_pivot = want_pivot;

        if self.shown_speed < 0.22 && !inp.airborne {
            self.root_yaw_offset = wrap_angle(self.root_yaw_offset - dyaw_step).clamp(-1.15, 1.15);
        } else {
            self.root_yaw_offset *= (-dt / 0.10).exp();
        }
        let turning_in_place = !inp.airborne
            && self.shown_speed < 0.24
            && (self.yaw_rate.abs() > 0.60 || self.root_yaw_offset.abs() > 0.56);
        if turning_in_place {
            // Feet step around to catch up with desired facing!
            self.root_yaw_offset *= (-dt / 0.16).exp();
        }

        let want_idle = !inp.airborne && !turning_in_place && target_speed < 0.12 && self.shown_speed < 0.15;
        let want_stop = !inp.airborne
            && !want_idle
            && !want_pivot
            && (stop_distance.is_some()
                || (target_speed < 0.16 && self.shown_speed >= 0.24)
                || (self.accel_fwd < -5.5 && target_speed < 0.40 && self.shown_speed >= 0.45));

        let (cur_raw_pose, cur_meta) = if self.in_idle {
            let meta = if resident {
                frame_meta_idle()
            } else {
                db.meta.first().copied().unwrap_or_else(frame_meta_idle)
            };
            (idle_core, meta)
        } else {
            db.sample_pose(self.active_frame)
        };

        let mut stride_warp = 1.0f32;
        let mut playrate = 1.0f32;
        let mut active_meta = cur_meta;
        let mut raw_core = cur_raw_pose;

        if want_idle {
            if !self.in_idle {
                self.in_idle = true;
                self.in_stop = false;
                self.active_regime = MotionRegime::Idle;
                self.dwell_timer = 0.0;
                self.switches += 1;
                // Release stale locomotion world foot anchors so the inertializer settles
                // both feet cleanly onto the balanced idle stance (never twisting knees to reach
                // an old mid-stride run-stop anchor!).
                for f in &mut self.feet {
                    f.phase = LockPhase::Swing;
                }
                self.inertializer.transition(
                    &self.last_core_out,
                    &self.prev_core_out,
                    &idle_core,
                    &idle_core,
                    dt,
                    dt,
                    0.145,
                );
            } else {
                self.dwell_timer += dt;
            }
            raw_core = idle_core;
            active_meta = frame_meta_idle();
        } else if !db.search_frames.is_empty() {
            let left_idle = self.in_idle;
            self.in_idle = false;

            // Choose regime cleanly with small hysteresis bands around boundaries to prevent chatter!
            let desired_regime = self.choose_regime(inp, turning_in_place, want_stop);

            let span = db.span_of(self.active_frame.floor() as usize);
            let clip_end_f = (span.start + span.len).saturating_sub(2) as f32;
            let near_clip_end = self.active_frame >= clip_end_f - 7.0;
            let regime_changed = desired_regime != self.active_regime;
            let sharp_turn_impulse = (self.yaw_rate - prev_yaw_rate).abs() > 2.2;

            self.search_timer += dt;
            self.dwell_timer += dt;

            if want_stop {
                // Physical braking distance: v^2 / (2 * a_brake), matched to eo-player BRAKE_MPS2 ~ 16-20.
                let a_brake = (-self.accel_fwd).clamp(6.0, 22.0);
                self.stop_dist_rem = stop_distance
                    .unwrap_or(self.shown_speed * self.shown_speed / (2.0 * a_brake))
                    .clamp(0.0, 2.2);
            } else {
                self.in_stop = false;
                self.stop_dist_rem = 0.0;
            }

            let must_switch = left_idle
                || near_clip_end
                || started_pivot
                || (desired_regime == MotionRegime::Jump && self.active_regime != MotionRegime::Jump)
                || (self.active_regime == MotionRegime::Jump && desired_regime != MotionRegime::Jump)
                || (want_stop && !self.in_stop)
                || (regime_changed && self.dwell_timer >= 0.14);

            // Anti-thrash minimum dwell: ride long natural Vicon phrases during steady cruise,
            // while reacting instantaneously on starts, stops, pivots, sharp turns, and regime changes!
            let dwell_ok = must_switch || sharp_turn_impulse || self.dwell_timer >= 0.42;
            let should_search = dwell_ok
                && (must_switch
                    || regime_changed
                    || sharp_turn_impulse
                    || (!self.in_stop && self.search_timer >= 0.085));

            if should_search {
                self.search_timer = 0.0;
                self.searches += 1;
                let query = self.build_query_feature(inp, &cur_meta, want_stop, path);
                let cur_f_u = (self.active_frame.round() as u32).min(db.poses.len().saturating_sub(1) as u32);

                if let Some((best_f, switched)) = self.pose_search(
                    db,
                    &query,
                    desired_regime,
                    cur_f_u,
                    must_switch,
                    want_stop,
                    want_pivot,
                    inp,
                ) {
                    if switched {
                        let new_f = best_f as f32;
                        let (new_p, _) = db.sample_pose(new_f);
                        let (new_next, _) = db.sample_pose(new_f + 1.0);
                        let hl = if want_pivot || want_stop || left_idle || sharp_turn_impulse {
                            0.068
                        } else if regime_changed {
                            0.095
                        } else {
                            0.115
                        };
                        self.inertializer.transition(
                            &self.last_core_out,
                            &self.prev_core_out,
                            &new_p,
                            &new_next,
                            dt,
                            1.0 / HERO_DB_FPS,
                            hl,
                        );
                        self.active_frame = new_f;
                        self.active_regime = desired_regime;
                        self.in_stop = want_stop;
                        self.dwell_timer = 0.0;
                        self.switches += 1;
                    }
                }
            }

            // Advance active clip playback: Distance Matching on stops, Stride-Warped cadence otherwise.
            let (_, m_now) = db.sample_pose(self.active_frame);
            let span_now = db.span_of(self.active_frame.floor() as usize);
            let span_end = (span_now.start + span_now.len).saturating_sub(2) as f32;

            if self.in_stop && m_now.stop_dist_m >= 0.0 {
                let mut f_idx = self.active_frame.floor() as usize;
                let max_step = (f_idx + 4).min(span_end as usize);
                while f_idx < max_step && db.meta[f_idx].stop_dist_m > self.stop_dist_rem {
                    f_idx += 1;
                }
                let advance = ((f_idx as f32) - self.active_frame).max(0.65 * dt * HERO_DB_FPS);
                self.active_frame = (self.active_frame + advance).min(span_end);
                playrate = advance / (dt * HERO_DB_FPS).max(1e-4);
                stride_warp = 1.0;
            } else if inp.airborne {
                playrate = 0.65;
                self.active_frame = (self.active_frame + dt * HERO_DB_FPS * playrate).min(span_end);
                stride_warp = 1.0;
            } else if turning_in_place {
                let clip_yr = m_now.root_yaw_rate.abs().max(0.6);
                playrate = (self.yaw_rate.abs() / clip_yr).clamp(0.75, 1.35);
                stride_warp = 1.0;
                self.active_frame = (self.active_frame + dt * HERO_DB_FPS * playrate).min(span_end);
            } else if resident {
                // The avatar may slow to a shuffle at a queue. Use the clip
                // average so a single slow source frame cannot lengthen a
                // step. Account for the target skeleton and world scale.
                let source_speed = span_now.mean_speed.max(0.45) * rig_scale;
                let ratio = (self.shown_speed / source_speed).clamp(0.12, 1.55);
                playrate = ratio.powf(0.42).clamp(0.55, 1.26);
                stride_warp = (ratio / playrate).clamp(0.20, 1.24);
                self.active_frame = (self.active_frame + dt * HERO_DB_FPS * playrate).min(span_end);
            } else {
                // Split speed mismatch naturally: 42% cadence, 58% stride length (tight AAA bounds!).
                let clip_spd = m_now.speed().max(0.45);
                let eff_spd = self.shown_speed.max(0.25);
                let ratio = (eff_spd / clip_spd).clamp(0.62, 1.55);
                playrate = ratio.powf(0.42).clamp(0.78, 1.26);
                stride_warp = (ratio / playrate).clamp(0.78, 1.24);
                self.active_frame = (self.active_frame + dt * HERO_DB_FPS * playrate).min(span_end);
            }

            let (p_adv, m_adv) = db.sample_pose(self.active_frame);
            raw_core = p_adv;
            active_meta = m_adv;
        }

        // 3. Apply analytical C1 Spring-Damper Inertialization in parent-relative space.
        let blended_core = self.inertializer.apply(&raw_core, dt);
        self.prev_core_out = self.last_core_out;
        self.last_core_out = blended_core;

        // Expand 22-joint core pose into full 55-joint BipPose with exact FK.
        let mut pose = blended_core.to_bip_pose(bind);
        if (inp.pelvis_y_scale - 1.0).abs() > 1e-3 && inp.pelvis_y_scale.is_finite() {
            pose.pos[J_PELVIS].y *= inp.pelvis_y_scale.clamp(0.75, 1.35);
            pose.solve_fk(bind);
        }

        // 4a. Gait-Aware Hand & Finger Articulation (preserves full natural athletic arm swing!).
        articulate_locomotion_hands(&mut pose, bind, self.shown_speed);

        // 4b. Orientation Warping (aligns lower body to travel vector while counter-rotating spine).
        let local_vx = self.vel_xz[0] * cy - self.vel_xz[1] * sy;
        let local_vz = self.vel_xz[0] * sy + self.vel_xz[1] * cy;

        let want_move_ang = if !inp.airborne && self.shown_speed > 0.35 && local_vz > -0.25 {
            local_vx.atan2(local_vz.max(0.1)).clamp(-0.62, 0.62)
        } else {
            0.0
        };
        let am = 1.0 - (-dt / 0.080).exp();
        self.move_angle += (want_move_ang - self.move_angle) * am;

        if !self.in_idle && !inp.airborne && self.move_angle.abs() > 0.015 {
            let lower_yaw = self.move_angle * 0.70;
            pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(lower_yaw));
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_y(-lower_yaw * 0.25));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(-lower_yaw * 0.35));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(-lower_yaw * 0.40));
        }

        // Idle Turn-in-Place root yaw lag (upper body leads turn while feet wait to pivot!).
        if self.in_idle && self.root_yaw_offset.abs() > 0.01 {
            let lag = self.root_yaw_offset.clamp(-0.55, 0.55);
            pose.rotate_subtree(J_PELVIS, Quat::from_rotation_y(lag));
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_y(-lag * 0.25));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_y(-lag * 0.35));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(-lag * 0.40));
        }

        // 5. Layer 5: Spine-Distributed Weight, Turn Banking, Pivot Lean, SF Slope Posture & Gaze.
        let fwd_w = Vec3::new(sy, 0.0, cy);
        let g_fwd = ground_fn((inp.pos.x + fwd_w.x * 0.55) as f64, (inp.pos.z + fwd_w.z * 0.55) as f64) as f32;
        let g_bwd = ground_fn((inp.pos.x - fwd_w.x * 0.55) as f64, (inp.pos.z - fwd_w.z * 0.55) as f64) as f32;
        let slope_grade = ((g_fwd - g_bwd) / 1.10).clamp(-0.45, 0.45);

        let speed_gate = (self.shown_speed / 1.1).clamp(0.0, 1.0);
        let want_bank = if !inp.airborne {
            let centripetal = -(self.shown_speed * self.yaw_rate / 9.81 * 0.62 * speed_gate);
            let pivot_extra = if self.in_pivot { -self.yaw_rate.signum() * 0.10 } else { 0.0 };
            (centripetal + pivot_extra).clamp(-0.28, 0.28)
        } else {
            0.0
        };
        let want_pitch = if !inp.airborne {
            let run_acc_gate = smoothstep(0.95, 2.85, self.shown_speed);
            let p_acc = (self.accel_fwd * 0.017 * run_acc_gate).clamp(-0.15, 0.15);
            let p_sprint = smoothstep(3.8, 7.0, self.shown_speed) * 0.08 + inp.sprint_blend * 0.04;
            let p_slope = if slope_grade >= 0.0 {
                (slope_grade * 0.34 * speed_gate).min(0.16)
            } else {
                (slope_grade * 0.24 * speed_gate).max(-0.12)
            };
            (p_acc + p_sprint + p_slope).clamp(-0.20, 0.26)
        } else {
            0.06
        };
        let look_delta = inp
            .look_yaw
            .map(|ly| wrap_angle(ly - inp.yaw).clamp(-0.70, 0.70))
            .unwrap_or(0.0);
        let want_gaze_yaw = if !inp.airborne {
            let turn_lead = (self.yaw_rate * 0.25).clamp(-0.40, 0.40);
            let look_w = if self.in_idle { 0.55 } else { 0.28 };
            (turn_lead + look_delta * look_w).clamp(-0.55, 0.55)
        } else {
            0.0
        };

        track_spring_f32(&mut self.bank_rad, &mut self.bank_vel, want_bank, 0.105, dt);
        track_spring_f32(&mut self.pitch_rad, &mut self.pitch_vel, want_pitch, 0.105, dt);
        track_spring_f32(&mut self.gaze_yaw, &mut self.gaze_vel, want_gaze_yaw, 0.085, dt);

        if self.bank_rad.abs() > 1e-4 || self.pitch_rad.abs() > 1e-4 {
            let weights = [(J_SPINE, 0.25f32), (J_SPINE1, 0.35), (J_SPINE2, 0.40)];
            for &(joint, w) in &weights {
                let q = (Quat::from_rotation_z(self.bank_rad * w)
                    * Quat::from_rotation_x(self.pitch_rad * w))
                    .normalize();
                pose.rotate_subtree(joint, q);
            }
            // Vestibular head horizon stabilization (keeps eyes level while torso banks/leans).
            let q_stab = (Quat::from_rotation_z(-self.bank_rad * 0.58)
                * Quat::from_rotation_x(-self.pitch_rad * 0.52))
                .normalize();
            pose.rotate_subtree(J_NECK, q_stab);
        }

        // Gentle steady-gaze head centering (58% damping preserves organic HOLD head movement
        // while keeping gaze oriented cleanly down the San Francisco street corridor).
        if !self.in_idle {
            let head_fwd = (pose.dq[J_HEAD] * Vec3::Z).normalize_or(Vec3::Z);
            let baked_yaw = head_fwd.x.atan2(head_fwd.z);
            let baked_horiz = head_fwd.x.hypot(head_fwd.z).max(0.05);
            let baked_pitch = head_fwd.y.atan2(baked_horiz);
            let fix_yaw = (-baked_yaw * 0.62).clamp(-0.75, 0.75);
            let fix_pitch = (baked_pitch * 0.52).clamp(-0.30, 0.30);
            if fix_yaw.abs() > 1e-4 || fix_pitch.abs() > 1e-4 {
                pose.rotate_subtree(
                    J_NECK,
                    (Quat::from_rotation_y(fix_yaw * 0.35) * Quat::from_rotation_x(fix_pitch * 0.35)).normalize(),
                );
                pose.rotate_subtree(
                    J_HEAD,
                    (Quat::from_rotation_y(fix_yaw * 0.65) * Quat::from_rotation_x(fix_pitch * 0.65)).normalize(),
                );
            }
        }

        // Anticipatory gaze lead into turns + subtle camera awareness (neck 35%, head 65%).
        if self.gaze_yaw.abs() > 1e-4 {
            let scm_roll = -self.gaze_yaw * 0.055;
            pose.rotate_subtree(
                J_NECK,
                (Quat::from_rotation_y(self.gaze_yaw * 0.35) * Quat::from_rotation_z(scm_roll)).normalize(),
            );
            pose.rotate_subtree(
                J_HEAD,
                (Quat::from_rotation_y(self.gaze_yaw * 0.65) * Quat::from_rotation_z(-scm_roll * 0.55)).normalize(),
            );
        }

        // Subtle organic breathing & micro weight-shift while standing idle.
        if self.in_idle && !inp.airborne {
            let breath_ph = (inp.time * 0.23 * std::f64::consts::TAU) as f32;
            let breath = 0.5 + 0.5 * breath_ph.sin();
            let lift = breath * 0.008;
            pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(lift));
            pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-lift));
            pose.rotate_subtree(J_SPINE2, Quat::from_rotation_x(-breath * 0.007));
            let sway = (inp.time * 0.13 * std::f64::consts::TAU).sin() as f32 * 0.006;
            pose.pos[J_PELVIS].x += sway;
            pose.solve_fk(bind);
        }

        // Footstrike pelvis vertical absorption spring (tactile weight on runs/sprints).
        let raw_contacts = [
            !inp.airborne && (self.in_idle || active_meta.l_contact()),
            !inp.airborne && (self.in_idle || active_meta.r_contact()),
        ];
        let toe_only = [
            !inp.airborne && !self.in_idle && active_meta.l_toe_only(),
            !inp.airborne && !self.in_idle && active_meta.r_toe_only(),
        ];
        for side in 0..2 {
            if raw_contacts[side] && !self.feet[side].was_contact && self.shown_speed > 2.4 {
                let impact = ((self.shown_speed - 2.2) * 0.065).clamp(0.03, 0.28);
                self.pelvis_impact_vel -= impact;
            }
            self.feet[side].was_contact = raw_contacts[side];
        }
        decay_spring_damper_f32(&mut self.pelvis_impact_y, &mut self.pelvis_impact_vel, 0.072, dt);
        self.pelvis_impact_y = self.pelvis_impact_y.clamp(-0.055, 0.020);
        if self.pelvis_impact_y.abs() > 1e-4 {
            for p in &mut pose.pos {
                p.y += self.pelvis_impact_y;
            }
        }

        // Smooth crouching posture before unified leg IK.
        let want_crouch = if inp.crouching && !inp.airborne { 1.0 } else { 0.0 };
        let ac = 1.0 - (-dt / 0.11).exp();
        self.crouch_blend += (want_crouch - self.crouch_blend) * ac;
        let saved_crouch_feet = if self.crouch_blend > 1e-3 {
            let saved = [pose.pos[J_L_FOOT], pose.pos[J_R_FOOT]];
            let drop = -0.24 * self.crouch_blend;
            for p in &mut pose.pos {
                p.y += drop;
            }
            let c_lean = (15.0f32 * self.crouch_blend).to_radians();
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(c_lean * 0.45));
            pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(c_lean * 0.55));
            pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-c_lean * 0.65));
            Some(saved)
        } else {
            None
        };

        // 6. UNIFIED Layer 4+6: Single-Pass Stride Warp + Two-Phase Heel/Toe-Ball World Foot Lock
        //    + Uphill Swing Clearance + Soft-Limit Knee IK + Terrain-Normal Sole Conformance!
        let world_rot = Quat::from_rotation_y(inp.yaw);
        let world_rot_inv = world_rot.inverse();
        if !inp.airborne && !resident {
            let leg_defs = [
                (J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE),
                (J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE),
            ];

            // 6a. Compute stride-warped desired local foot positions (NO separate IK pass!).
            let warp_w = if !self.in_idle { smoothstep(0.25, 0.75, self.shown_speed) } else { 0.0 };
            let eff_warp = 1.0 + (stride_warp - 1.0) * warp_w;
            let travel_dir = Vec3::new(self.move_angle.sin(), 0.0, self.move_angle.cos()).normalize_or(Vec3::Z);
            let hip_mid = 0.5 * (pose.pos[J_L_THIGH] + pose.pos[J_R_THIGH]);
            if (eff_warp - 1.0) > 0.015 {
                let stretch_drop = -0.036 * (eff_warp - 1.0);
                for p in &mut pose.pos {
                    p.y += stretch_drop;
                }
            }

            let mut target_local = [pose.pos[J_L_FOOT], pose.pos[J_R_FOOT]];
            let mut dy_ground = [0.0f32; 2];
            let mut foot_weights = [0.0f32; 2];
            let mut ground_normals_local = [Vec3::Y; 2];
            let mut toe_push_w = [0.0f32; 2];

            for (idx, &(_, _, foot, toe)) in leg_defs.iter().enumerate() {
                let base_foot = if let Some(saved) = saved_crouch_feet {
                    saved[idx]
                } else {
                    pose.pos[foot]
                };
                let mut warped_foot = base_foot;
                if (eff_warp - 1.0).abs() > 0.015 {
                    let rel = base_foot - hip_mid;
                    let along = rel.dot(travel_dir);
                    warped_foot += travel_dir * (along * (eff_warp - 1.0));
                }
                let foot_to_toe = pose.pos[toe] - pose.pos[foot];
                let warped_toe = warped_foot + foot_to_toe;

                let bind_ankle_y = bind[foot][1];
                let lift = (warped_foot.y - bind_ankle_y).max(0.0);
                let lift_w = 1.0 - smoothstep(0.028, 0.095, lift);

                let want_phase = if self.in_idle {
                    // Only re-lock idle feet once the settle blend has placed both feet cleanly
                    // under the pelvis; before that, let stale stop anchors release smoothly!
                    if self.dwell_timer >= 0.22 { LockPhase::FullFoot } else { LockPhase::Swing }
                } else if toe_only[idx] && lift < 0.16 {
                    LockPhase::ToeOff
                } else if (raw_contacts[idx] && lift < 0.075) || lift < 0.018 {
                    LockPhase::FullFoot
                } else {
                    LockPhase::Swing
                };

                let anim_ankle_w = inp.pos + world_rot * (warped_foot * scale);
                let anim_toe_w = inp.pos + world_rot * (warped_toe * scale);
                let st = &mut self.feet[idx];

                match (st.phase, want_phase) {
                    (LockPhase::Swing, LockPhase::FullFoot) => {
                        // Zero-onset-slip immediate world anchor snap on heel/foot strike!
                        st.phase = LockPhase::FullFoot;
                        st.ankle_anchor_xz = [anim_ankle_w.x, anim_ankle_w.z];
                        st.toe_anchor_xz = [anim_toe_w.x, anim_toe_w.z];
                        st.lock_weight = 1.0;
                        st.toe_weight = 0.0;
                    }
                    (LockPhase::Swing, LockPhase::ToeOff) => {
                        st.phase = LockPhase::ToeOff;
                        st.ankle_anchor_xz = [anim_ankle_w.x, anim_ankle_w.z];
                        st.toe_anchor_xz = [anim_toe_w.x, anim_toe_w.z];
                        st.lock_weight = 1.0;
                        st.toe_weight = 1.0;
                    }
                    (LockPhase::FullFoot, LockPhase::ToeOff) => {
                        // Seamless transition from flat stance -> toe-ball push-off anchor!
                        st.phase = LockPhase::ToeOff;
                        let locked_ankle_w = Vec3::new(st.ankle_anchor_xz[0], anim_ankle_w.y, st.ankle_anchor_xz[1]);
                        let locked_toe_w = locked_ankle_w + world_rot * (foot_to_toe * scale);
                        st.toe_anchor_xz = [locked_toe_w.x, locked_toe_w.z];
                    }
                    (LockPhase::ToeOff, LockPhase::FullFoot) => {
                        st.phase = LockPhase::FullFoot;
                        st.ankle_anchor_xz = [anim_ankle_w.x, anim_ankle_w.z];
                    }
                    (_, LockPhase::Swing) => {
                        st.phase = LockPhase::Swing;
                    }
                    _ => {}
                }

                // Graceful anatomical reach release + soft tether so high-speed sprinting
                // never builds up a spring-loaded slingshot kick on liftoff.
                let max_drift = if self.shown_speed > 4.2 { 0.19 * scale } else { 0.28 * scale };
                let drift = match st.phase {
                    LockPhase::FullFoot => (st.ankle_anchor_xz[0] - anim_ankle_w.x).hypot(st.ankle_anchor_xz[1] - anim_ankle_w.z),
                    LockPhase::ToeOff => (st.toe_anchor_xz[0] - anim_toe_w.x).hypot(st.toe_anchor_xz[1] - anim_toe_w.z),
                    LockPhase::Swing => 0.0,
                };
                if st.phase != LockPhase::Swing && drift > max_drift {
                    st.phase = LockPhase::Swing;
                }

                // Instant lock engagement, smooth velocity-capped release during liftoff (zero kick!).
                let target_lw = if st.phase != LockPhase::Swing { 1.0 } else { 0.0 };
                if target_lw > st.lock_weight {
                    st.lock_weight = 1.0;
                } else {
                    let rel_tau = if self.shown_speed > 4.2 { 0.082 } else { 0.062 };
                    let al = 1.0 - (-dt / rel_tau).exp();
                    let step_dw = ((target_lw - st.lock_weight) * al).clamp(-0.18, 0.18);
                    st.lock_weight = (st.lock_weight + step_dw).clamp(0.0, 1.0);
                }
                let target_tw = if st.phase == LockPhase::ToeOff { 1.0 } else { 0.0 };
                let atw = 1.0 - (-dt / 0.035).exp();
                st.toe_weight += (target_tw - st.toe_weight) * atw;
                toe_push_w[idx] = st.toe_weight * st.lock_weight;

                // Compute world XZ target (either ankle-anchored in FullFoot or toe-ball-anchored in ToeOff!).
                let ankle_from_toe_w = Vec3::new(
                    st.toe_anchor_xz[0] - (world_rot * (foot_to_toe * scale)).x,
                    anim_ankle_w.y,
                    st.toe_anchor_xz[1] - (world_rot * (foot_to_toe * scale)).z,
                );
                let anchor_ankle_x = st.ankle_anchor_xz[0] + (ankle_from_toe_w.x - st.ankle_anchor_xz[0]) * st.toe_weight;
                let anchor_ankle_z = st.ankle_anchor_xz[1] + (ankle_from_toe_w.z - st.ankle_anchor_xz[1]) * st.toe_weight;

                let lock_x = anim_ankle_w.x + (anchor_ankle_x - anim_ankle_w.x) * st.lock_weight;
                let lock_z = anim_ankle_w.z + (anchor_ankle_z - anim_ankle_w.z) * st.lock_weight;

                let gy = ground_fn(lock_x as f64, lock_z as f64) as f32;
                let dy = ((gy - inp.pos.y) / scale).clamp(-0.34, 0.34);
                // Uphill swing clearance so climbing steep SF hills never clips lifted toes into asphalt!
                let swing_w = 1.0 - st.lock_weight;
                let uphill_clear = (slope_grade.max(0.0) * 0.14 * swing_w * smoothstep(0.02, 0.10, lift)).min(0.055);

                let w = lift_w.max(st.lock_weight * 0.94).clamp(0.0, 1.0);
                dy_ground[idx] = dy;
                foot_weights[idx] = w;

                let world_tgt = Vec3::new(lock_x, inp.pos.y + (warped_foot.y + dy * w + uphill_clear) * scale, lock_z);
                let loc_tgt = world_rot_inv * ((world_tgt - inp.pos) / scale);
                target_local[idx] = Vec3::new(
                    warped_foot.x + (loc_tgt.x - warped_foot.x) * st.lock_weight,
                    warped_foot.y + dy * w + uphill_clear,
                    warped_foot.z + (loc_tgt.z - warped_foot.z) * st.lock_weight,
                );

                // Sample terrain normal under sole for exact hill conformance.
                if w > 0.05 {
                    let foot_fwd_w = (world_rot * Vec3::new(foot_to_toe.x, 0.0, foot_to_toe.z)).normalize_or(fwd_w);
                    let foot_lat_w = Vec3::Y.cross(foot_fwd_w).normalize_or(Vec3::X);
                    let gy_toe = ground_fn((lock_x + foot_fwd_w.x * 0.16) as f64, (lock_z + foot_fwd_w.z * 0.16) as f64) as f32;
                    let gy_lat = ground_fn((lock_x + foot_lat_w.x * 0.08) as f64, (lock_z + foot_lat_w.z * 0.08) as f64) as f32;
                    let v_f = Vec3::new(foot_fwd_w.x * 0.16, (gy_toe - gy).clamp(-0.10, 0.10), foot_fwd_w.z * 0.16);
                    let v_l = Vec3::new(foot_lat_w.x * 0.08, (gy_lat - gy).clamp(-0.05, 0.05), foot_lat_w.z * 0.08);
                    let n_w = v_f.cross(v_l).normalize_or(Vec3::Y);
                    let n_w = if n_w.y < 0.0 { -n_w } else { n_w };
                    let n_loc = (world_rot_inv * n_w).normalize_or(Vec3::Y);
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

            // Smooth pelvis lowering for the lowest planted foot on slopes/curbs, PLUS
            // smoothly-damped stride-reach drop so locked stance feet stay pinned with
            // zero vertical pelvis pops on liftoff!
            let want_drop = (dy_ground[0] * self.feet[0].lock_weight.max(0.5))
                .min(dy_ground[1] * self.feet[1].lock_weight.max(0.5))
                .min(0.0);
            let ad = 1.0 - (-dt / 0.055).exp();
            self.pelvis_ground_drop += (want_drop - self.pelvis_ground_drop) * ad;
            let mut want_reach_drop = 0.0f32;
            for (idx, &(thigh, calf, foot, _)) in leg_defs.iter().enumerate() {
                let lw = self.feet[idx].lock_weight;
                if lw > 0.05 {
                    let l1 = (pose.pos[calf] - pose.pos[thigh]).length();
                    let l2 = (pose.pos[foot] - pose.pos[calf]).length();
                    let soft_lim = (l1 + l2) * 0.974;
                    let hip_y = pose.pos[thigh].y + self.pelvis_ground_drop;
                    let dx = target_local[idx].x - pose.pos[thigh].x;
                    let dz = target_local[idx].z - pose.pos[thigh].z;
                    let horiz_sq = dx * dx + dz * dz;
                    let dy = hip_y - target_local[idx].y;
                    let cur_dist_sq = horiz_sq + dy * dy;
                    if cur_dist_sq > soft_lim * soft_lim && horiz_sq < soft_lim * soft_lim {
                        let need_dy = (soft_lim * soft_lim - horiz_sq).max(0.0).sqrt();
                        let drop_need = (need_dy - dy).clamp(-0.065, 0.0) * lw;
                        want_reach_drop = want_reach_drop.min(drop_need);
                    }
                }
            }
            let r_tau = if want_reach_drop < self.pelvis_reach_drop { 0.022 } else { 0.085 };
            let ar = 1.0 - (-dt / r_tau).exp();
            self.pelvis_reach_drop += (want_reach_drop - self.pelvis_reach_drop) * ar;
            let total_pelvis_drop = self.pelvis_ground_drop + self.pelvis_reach_drop;
            if total_pelvis_drop.abs() > 1e-4 {
                for p in &mut pose.pos {
                    p.y += total_pelvis_drop;
                }
            }

            // Always run single-pass soft-limit 2-bone leg IK on BOTH legs continuously:
            // eliminates any binary IK on/off snap AND protects swing legs from 180° knee hyperextension!
            for (idx, &(thigh, calf, foot, toe)) in leg_defs.iter().enumerate() {
                let side_sign = if idx == 0 { 1.0f32 } else { -1.0f32 };
                solve_soft_leg_ik(&mut pose, thigh, calf, foot, target_local[idx], side_sign);

                let n_loc = ground_normals_local[idx];
                let slope_w = self.feet[idx].lock_weight.max(0.5 * foot_weights[idx]);
                if (1.0 - n_loc.y) > 1e-4 && slope_w > 0.05 {
                    let q_slope = Quat::IDENTITY
                        .slerp(Quat::from_rotation_arc(Vec3::Y, n_loc), slope_w * 0.85)
                        .normalize();
                    pose.rotate_subtree(foot, q_slope);
                }

                // During Toe-Off push-off, keep toe pad flush with the ground normal while heel lifts!
                if toe_push_w[idx] > 0.05 {
                    let cur_toe_up = (pose.dq[toe] * Vec3::Y).normalize_or(Vec3::Y);
                    let q_flat = Quat::from_rotation_arc(cur_toe_up, n_loc);
                    pose.rotate_subtree(toe, Quat::IDENTITY.slerp(q_flat, toe_push_w[idx] * 0.80).normalize());
                }
            }
        } else if inp.airborne {
            for f in &mut self.feet {
                f.phase = LockPhase::Swing;
                f.lock_weight = 0.0;
                f.toe_weight = 0.0;
            }
            self.pelvis_ground_drop *= (-dt / 0.08).exp();
            self.pelvis_reach_drop *= (-dt / 0.08).exp();
        }

        // Update history for next step.
        self.last_pos = inp.pos;
        self.last_yaw = inp.yaw;
        self.last_speed = target_speed;

        let diag = HeroLocoDiagnostics {
            clip_idx: active_meta.clip_idx,
            frame: self.active_frame,
            regime: self.active_regime,
            stride_warp,
            playrate,
            bank_rad: self.bank_rad,
            pitch_rad: self.pitch_rad,
            gaze_yaw_rad: self.gaze_yaw,
            l_locked: if resident { raw_contacts[0] } else { self.feet[0].phase != LockPhase::Swing },
            r_locked: if resident { raw_contacts[1] } else { self.feet[1].phase != LockPhase::Swing },
            l_toe_locked: if resident { toe_only[0] } else { self.feet[0].phase == LockPhase::ToeOff },
            r_toe_locked: if resident { toe_only[1] } else { self.feet[1].phase == LockPhase::ToeOff },
            pivoting: self.in_pivot,
            searches: self.searches,
            switches: self.switches,
        };
        (pose, diag)
    }

    /// Regime chooser with clean hysteresis bands around gait speed transitions so the
    /// character never chatters between Walk/Jog/Run/Sprint on steady cruises.
    fn choose_regime(&self, inp: &HeroLocoInput, turning_in_place: bool, want_stop: bool) -> MotionRegime {
        if inp.airborne {
            return MotionRegime::Jump;
        }
        if want_stop {
            return MotionRegime::Stop;
        }
        if turning_in_place {
            return MotionRegime::TurnInPlace;
        }
        let s = self.shown_speed;
        match self.active_regime {
            MotionRegime::Walk => {
                if s >= 2.38 { MotionRegime::Jog } else { MotionRegime::Walk }
            }
            MotionRegime::Jog => {
                if s < 2.05 {
                    MotionRegime::Walk
                } else if s >= 3.80 {
                    MotionRegime::Run
                } else {
                    MotionRegime::Jog
                }
            }
            MotionRegime::Run => {
                if s < 3.45 {
                    MotionRegime::Jog
                } else if s >= 5.15 || inp.sprint_blend > 0.35 {
                    MotionRegime::Sprint
                } else {
                    MotionRegime::Run
                }
            }
            MotionRegime::Sprint => {
                if s < 4.75 && inp.sprint_blend < 0.20 {
                    MotionRegime::Run
                } else {
                    MotionRegime::Sprint
                }
            }
            _ => {
                if s < 2.25 {
                    MotionRegime::Walk
                } else if s < 3.65 {
                    MotionRegime::Jog
                } else if s < 5.05 {
                    MotionRegime::Run
                } else {
                    MotionRegime::Sprint
                }
            }
        }
    }

    /// Build the 36-D raw query vector from physics-predicted trajectory + current pose states.
    fn build_query_feature(
        &self,
        inp: &HeroLocoInput,
        cur_meta: &FrameMeta,
        want_stop: bool,
        path: Option<[Vec2; 3]>,
    ) -> [f32; FEATURE_DIM] {
        let mut q = [0.0f32; FEATURE_DIM];
        let sy = inp.yaw.sin();
        let cy = inp.yaw.cos();
        let loc_vx = self.vel_xz[0] * cy - self.vel_xz[1] * sy;
        let loc_vz = self.vel_xz[0] * sy + self.vel_xz[1] * cy;

        if let Some(samples) = path {
            let mut previous = Vec2::ZERO;
            let mut facing = Vec2::Y;
            for (i, point) in samples.into_iter().enumerate() {
                // Preserve the last heading at a stationary endpoint.
                let step = point - previous;
                if let Some(direction) = step.try_normalize() {
                    facing = direction;
                }
                q[i * 2..i * 2 + 2].copy_from_slice(&point.to_array());
                q[6 + i * 2..8 + i * 2].copy_from_slice(&facing.to_array());
                previous = point;
            }
        } else {
            let horizons = [0.20f32, 0.40, 0.60];
            let target_v = if want_stop { 0.0 } else { inp.speed.max(0.0) };
            let mut px = 0.0f32;
            let mut pz = 0.0f32;
            let mut pyaw = 0.0f32;
            let mut vx = loc_vx;
            let mut vz = loc_vz;
            let mut yr = self.yaw_rate;
            let sub_dt = 0.05f32;
            let mut h_idx = 0usize;
            let mut t = 0.0f32;
            while h_idx < 3 {
                t += sub_dt;
                let k_v = 1.0 - (-sub_dt / 0.16).exp();
                let k_y = 1.0 - (-sub_dt / 0.24).exp();
                let want_vx = pyaw.sin() * target_v;
                let want_vz = pyaw.cos() * target_v;
                vx += (want_vx - vx) * k_v;
                vz += (want_vz - vz) * k_v;
                pyaw += yr * sub_dt;
                yr *= 1.0 - k_y * 0.45;
                px += vx * sub_dt;
                pz += vz * sub_dt;
                if t + 1e-4 >= horizons[h_idx] {
                    q[h_idx * 2] = px;
                    q[h_idx * 2 + 1] = pz;
                    q[6 + h_idx * 2] = pyaw.sin();
                    q[6 + h_idx * 2 + 1] = pyaw.cos();
                    h_idx += 1;
                }
            }
        }

        let (past_x, past_z) = self
            .past_ring
            .iter()
            .rev()
            .find(|s| inp.time - s.time >= 0.18)
            .map(|s| {
                let dx = s.pos_xz[0] - inp.pos.x;
                let dz = s.pos_xz[1] - inp.pos.z;
                (dx * cy - dz * sy, dx * sy + dz * cy)
            })
            .unwrap_or((-loc_vx * 0.20, -loc_vz * 0.20));
        q[12] = past_x;
        q[13] = past_z;

        q[14] = cur_meta.l_foot_pos[0];
        q[15] = cur_meta.l_foot_pos[1];
        q[16] = cur_meta.l_foot_pos[2];
        q[17] = cur_meta.r_foot_pos[0];
        q[18] = cur_meta.r_foot_pos[1];
        q[19] = cur_meta.r_foot_pos[2];
        q[20] = cur_meta.l_foot_vel[0];
        q[21] = cur_meta.l_foot_vel[1];
        q[22] = cur_meta.l_foot_vel[2];
        q[23] = cur_meta.r_foot_vel[0];
        q[24] = cur_meta.r_foot_vel[1];
        q[25] = cur_meta.r_foot_vel[2];
        q[26] = cur_meta.l_hand_xz[0];
        q[27] = cur_meta.l_hand_xz[1];
        q[28] = cur_meta.r_hand_xz[0];
        q[29] = cur_meta.r_hand_xz[1];
        q[30] = loc_vx;
        q[31] = loc_vz;
        q[32] = cur_meta.pelvis_twist;
        q[33] = cur_meta.spine_twist;
        q[34] = if want_stop { self.shown_speed * 0.5 } else { self.shown_speed };
        q[35] = self.yaw_rate;
        q
    }

    fn initial_match(&mut self, db: &MotionDatabase, yaw: f32, path: Option<[Vec2; 3]>) -> f32 {
        let inp = HeroLocoInput { yaw, speed: self.shown_speed, ..Default::default() };
        let meta = frame_meta_idle();
        let query = self.build_query_feature(&inp, &meta, false, path);
        let regime = self.choose_regime(&inp, false, false);
        self.active_regime = regime;
        self.pose_search(db, &query, regime, u32::MAX, true, false, false, &inp)
            .map_or(0.0, |(f, _)| f as f32)
    }

    /// 8-regime bucketed coarse-to-fine pose search (~0.04 ms over 220k+ frames!) with
    /// directional filtering, pivot-cut routing, distance-matching stop bias, and
    /// 18% continuing-pose hysteresis.
    #[allow(clippy::too_many_arguments)]
    fn pose_search(
        &self,
        db: &MotionDatabase,
        query: &[f32; FEATURE_DIM],
        desired: MotionRegime,
        cur_frame: u32,
        must_switch: bool,
        want_stop: bool,
        want_pivot: bool,
        inp: &HeroLocoInput,
    ) -> Option<(u32, bool)> {
        let cur_clip = if (cur_frame as usize) < db.meta.len() {
            db.meta[cur_frame as usize].clip_idx
        } else {
            u16::MAX
        };
        let sy = inp.yaw.sin();
        let cy = inp.yaw.cos();
        let loc_vx = self.vel_xz[0] * cy - self.vel_xz[1] * sy;
        let loc_vz = self.vel_xz[0] * sy + self.vel_xz[1] * cy;
        let want_strafe_or_back = loc_vz < -0.22 || loc_vx.abs() > loc_vz.abs() * 0.78;
        // Use the same 0.4 s turn threshold as the database flags. A
        // corner ahead is relevant even while the current yaw rate is zero.
        let turning_ahead = query[8].atan2(query[9]).abs() > 0.45;
        let straight_travel =
            !want_strafe_or_back && !want_pivot && self.yaw_rate.abs() < 0.35 && !turning_ahead;
        let query = db.normalize_query(query);

        let eval_candidate = |si: usize| -> f32 {
            let fi = db.search_frames[si];
            let m = db.meta[fi as usize];
            if !want_strafe_or_back && m.strafe_or_back() {
                return f32::MAX;
            }
            let r_pen = regime_penalty(m.regime_enum(), desired);
            if r_pen >= 1e5 {
                return f32::MAX;
            }
            let mut cost = feature_dist_sq(&query, &db.search_features[si]) + r_pen;
            if straight_travel && m.sharp_turn() {
                cost += 8.0;
            }
            if want_pivot {
                if m.pivot_cut() {
                    cost *= 0.72;
                } else if !m.sharp_turn() {
                    cost += 7.5;
                }
            }
            if want_stop {
                if m.stop_dist_m >= 0.0 {
                    let dd = m.stop_dist_m - self.stop_dist_rem;
                    cost += dd * dd * 4.0;
                } else {
                    cost += 30.0;
                }
            }
            cost
        };

        // Compute current continuing-pose cost if searchable and valid.
        let mut cur_cost = f32::MAX;
        if !must_switch && (cur_frame as usize) < db.meta.len() {
            if let Ok(pos) = db.search_frames.binary_search(&cur_frame) {
                let cm = db.meta[cur_frame as usize];
                let mut c = feature_dist_sq(&query, &db.search_features[pos])
                    + regime_penalty(cm.regime_enum(), desired);
                if !want_strafe_or_back && cm.strafe_or_back() {
                    c += 50.0;
                } else if straight_travel && cm.sharp_turn() {
                    c += 7.5;
                }
                cur_cost = c;
            }
        }

        // Select only primary + strictly compatible regime buckets:
        // Walk NEVER leaks into Jog/Run so 1.6 m/s walking stays 100% upright double-support walking!
        let candidate_regimes: &[MotionRegime] = match desired {
            MotionRegime::Idle => &[MotionRegime::Idle, MotionRegime::Walk],
            MotionRegime::Walk => &[MotionRegime::Walk],
            MotionRegime::Jog => &[MotionRegime::Jog, MotionRegime::Run],
            MotionRegime::Run => &[MotionRegime::Run, MotionRegime::Sprint, MotionRegime::Jog],
            MotionRegime::Sprint => &[MotionRegime::Sprint, MotionRegime::Run],
            MotionRegime::Stop => &[MotionRegime::Stop, MotionRegime::Walk, MotionRegime::Jog],
            MotionRegime::TurnInPlace => &[MotionRegime::TurnInPlace, MotionRegime::Walk],
            MotionRegime::Jump => &[MotionRegime::Jump],
        };

        let mut best_cost = f32::MAX;
        let mut best_frame = cur_frame;
        let mut best_si = 0usize;
        let mut found = false;

        // Coarse stride-2 pass across active regime buckets (stride-1 on small buckets like Sprint/Jump).
        for &reg in candidate_regimes {
            let bucket = &db.regime_buckets[reg as usize];
            let step = if bucket.len() > 4000 { 2 } else { 1 };
            let mut bi = 0usize;
            while bi < bucket.len() {
                let si = bucket[bi] as usize;
                let fi = db.search_frames[si];
                if !must_switch && db.meta[fi as usize].clip_idx == cur_clip && fi.abs_diff(cur_frame) < 18 {
                    bi += step;
                    continue;
                }
                let cost = eval_candidate(si);
                if cost < best_cost {
                    best_cost = cost;
                    best_frame = fi;
                    best_si = si;
                    found = true;
                }
                bi += step;
            }
        }

        // Exact +-2 neighbor refinement around coarse winner (recovers single-frame precision!).
        if found {
            let lo = best_si.saturating_sub(2);
            let hi = (best_si + 2).min(db.search_frames.len() - 1);
            for si in lo..=hi {
                let fi = db.search_frames[si];
                if !must_switch && db.meta[fi as usize].clip_idx == cur_clip && fi.abs_diff(cur_frame) < 18 {
                    continue;
                }
                let cost = eval_candidate(si);
                if cost < best_cost {
                    best_cost = cost;
                    best_frame = fi;
                }
            }
        }

        if !found {
            return None;
        }
        // 26% continuing-pose hysteresis rides long, silky continuous Vicon phrases cleanly.
        let switched = must_switch || best_cost < cur_cost * 0.74;
        Some((if switched { best_frame } else { cur_frame }, switched))
    }
}

#[inline]
fn feature_dist_sq(a: &[f32; FEATURE_DIM], b: &[f32; FEATURE_DIM]) -> f32 {
    let mut sum = 0.0f32;
    for d in 0..FEATURE_DIM {
        let diff = a[d] - b[d];
        sum += diff * diff;
    }
    sum
}

#[inline]
fn regime_penalty(cand: MotionRegime, want: MotionRegime) -> f32 {
    use MotionRegime::*;
    if cand == want {
        return 0.0;
    }
    match (want, cand) {
        (Jump, _) | (_, Jump) => 1e6,
        (Walk, Jog) => 24.0,
        (Sprint, Run) => 2.2,
        (Run, Sprint) => 2.0,
        (Run, Jog) | (Jog, Run) => 2.6,
        (Jog, Walk) => 6.0,
        (Stop, Walk | Jog) => 5.0,
        (TurnInPlace, Walk) => 5.5,
        _ => 14.0,
    }
}

fn frame_meta_idle() -> FrameMeta {
    FrameMeta {
        clip_idx: 0,
        flags: crate::cmu_retarget::FLAG_L_CONTACT | crate::cmu_retarget::FLAG_R_CONTACT,
        regime: MotionRegime::Idle as u8,
        root_vel_xz: [0.0, 0.0],
        root_yaw_rate: 0.0,
        stop_dist_m: 0.0,
        l_foot_pos: [0.095, 0.08, 0.0],
        r_foot_pos: [-0.095, 0.08, 0.0],
        l_foot_vel: [0.0; 3],
        r_foot_vel: [0.0; 3],
        l_hand_xz: [0.22, 0.02],
        r_hand_xz: [-0.22, 0.02],
        pelvis_twist: 0.0,
        spine_twist: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmu_retarget::{core_pose_from_bip, load_or_build_from, root_from_env};

    fn synthetic_bind() -> Vec<[f32; 3]> {
        crate::cmu_retarget::tests::synthetic_bind()
    }

    #[test]
    fn resident_trajectory_anticipates_corners_and_stops_in_rig_space() {
        use crate::cmu_retarget::{ClipSpan, FLAG_SHARP_TURN, HERO_DB_VERSION};

        let bind = synthetic_bind();
        let idle = core_pose_from_bip(&BipPose::bind(&bind));
        let mut db = MotionDatabase {
            version: HERO_DB_VERSION,
            fps: HERO_DB_FPS,
            clips: vec![],
            poses: vec![],
            meta: vec![],
            search_features: vec![],
            search_frames: vec![],
            regime_buckets: Default::default(),
            feat_mean: [0.; FEATURE_DIM],
            feat_inv_std: [1.; FEATURE_DIM],
            idle_pose: idle,
            bind: bind.clone(),
        };
        // Identical stance and speed isolate the path as the only signal
        // that can distinguish the two turns before any change of heading.
        for (clip, side) in [0., -1., 1., 1.].into_iter().enumerate() {
            let stopping = clip == 3;
            let regime = if stopping {
                MotionRegime::Stop
            } else {
                MotionRegime::Walk
            };
            let start = db.poses.len() as u32;
            db.clips.push(ClipSpan {
                name: clip.to_string(),
                role: "walk".into(),
                mirrored: side < 0.,
                start,
                len: 24,
                mean_speed: 1.,
            });
            let mut meta = frame_meta_idle();
            meta.clip_idx = clip as u16;
            meta.regime = regime as u8;
            meta.root_vel_xz = [0., 1.];
            if side != 0. {
                meta.flags |= FLAG_SHARP_TURN;
            }
            for frame in 0..24 {
                meta.stop_dist_m = if stopping {
                    0.4 - frame as f32 / 60.
                } else {
                    -1.
                };
                db.meta.push(meta);
                db.poses.push(idle);
            }
            let mut raw = [0.; FEATURE_DIM];
            let forward = if side == 0. { 1. } else { 0. };
            let last_x = if stopping { side * 0.2 } else { side * 0.4 };
            raw[..12].copy_from_slice(&[
                0.,
                0.2,
                side * 0.2,
                0.2 + forward * 0.2,
                last_x,
                0.2 + forward * 0.4,
                0.,
                1.,
                side,
                forward,
                side,
                forward,
            ]);
            db.search_frames.push(start);
            db.search_features.push(db.normalize_query(&raw));
            db.regime_buckets[regime as usize].push(clip as u32);
        }

        // The resident faces world +X. A local +X turn heads toward world -Z.
        let mut input = HeroLocoInput {
            speed: 1.25,
            scale: 1.25,
            yaw: std::f32::consts::FRAC_PI_2,
            ..Default::default()
        };
        let mut controller = HeroLocomotionController::default();
        for (side, expected) in [(-1., 1), (1., 2)] {
            controller.reset();
            let route = [[0.25, 0.], [0.25, -0.25 * side], [0.25, -0.5 * side]];
            let (_, motion) = controller.sample_resident(&db, &bind, &input, &route, |_, _| 0.);
            assert_eq!(motion.clip_idx, expected);
        }
        let stop = [[0.25, 0.], [0.25, -0.25], [0.25, -0.25]];
        input.time += f64::from(input.dt);
        let (_, motion) = controller.sample_resident(&db, &bind, &input, &stop, |_, _| 0.);
        assert_eq!(motion.regime, MotionRegime::Stop);
        assert_eq!(motion.clip_idx, 3);
        assert!((controller.stop_dist_rem - 0.4).abs() < 1e-5);
        input.speed = 0.;
        for _ in 0..24 {
            input.time += f64::from(input.dt);
            controller.sample_resident(&db, &bind, &input, &[[0.; 2]; 3], |_, _| 0.);
        }
        assert!(controller.in_idle);
        input.speed = 1.25;
        input.time += f64::from(input.dt);
        let missing = [[0.25, 0.], [f32::NAN, 0.], [0.25, 0.5]];
        let (_, restart) = controller.sample_resident(&db, &bind, &input, &missing, |_, _| 0.);
        assert_eq!(restart.regime, MotionRegime::Walk);
        assert_eq!(restart.clip_idx, 0);
    }

    #[test]
    fn inertializer_decays_discontinuity_smoothly_and_preserves_bone_lengths() {
        let bind = synthetic_bind();
        let mut a = CorePose::default();
        a.pelvis_pos = [0.0, 0.95, 0.0];
        a.dq[14] = Quat::from_rotation_x(-0.55).to_array();
        a.dq[15] = Quat::from_rotation_x(0.85).to_array();

        let mut b = CorePose::default();
        b.pelvis_pos = [0.0, 0.90, 0.0];
        b.dq[14] = Quat::from_rotation_x(0.35).to_array();
        b.dq[15] = Quat::from_rotation_x(0.15).to_array();

        let mut inert = PoseInertializer::default();
        inert.transition(&a, &a, &b, &b, 1.0 / 60.0, 1.0 / 60.0, 0.09);

        let p0 = inert.apply(&b, 0.0).to_bip_pose(&bind);
        let pa = a.to_bip_pose(&bind);
        assert!((p0.pos[J_L_FOOT] - pa.pos[J_L_FOOT]).length() < 0.015, "no initial snap");

        let l_thigh = (Vec3::from(bind[J_L_CALF]) - Vec3::from(bind[J_L_THIGH])).length();
        let mut last = p0;
        for _ in 0..36 {
            last = inert.apply(&b, 1.0 / 60.0).to_bip_pose(&bind);
            let cur_len = (last.pos[J_L_CALF] - last.pos[J_L_THIGH]).length();
            assert!((cur_len - l_thigh).abs() < 1e-3, "bone length must stay exact");
        }
        let pb = b.to_bip_pose(&bind);
        assert!((last.pos[J_L_FOOT] - pb.pos[J_L_FOOT]).length() < 0.01, "converged to target pose");
    }

    #[test]
    fn full_6_layer_walk_run_sprint_pivot_stop_and_sf_hill_biomechanics() {
        let Some(root) = root_from_env() else {
            eprintln!("skipping full_6_layer_walk_run_sprint_pivot_stop_and_sf_hill_biomechanics: external/hero-motions absent");
            return;
        };
        let bind = synthetic_bind();
        let idle = core_pose_from_bip(&BipPose::bind(&bind));
        let (db, _) = load_or_build_from(&root, &bind, idle, None).expect("build hero db");

        let mut ctrl = HeroLocomotionController::default();
        let dt = 1.0 / 60.0;
        let mut pos = Vec3::ZERO;
        let mut yaw = 0.0f32;
        let mut time = 0.0f64;

        // Quantitative biomechanical metrics:
        //  - world foot-sliding distance while flat-locked (cm/frame & mean cm/step)
        //  - CPU step time (ms)
        let mut prev_l_world: Option<Vec3> = None;
        let mut prev_r_world: Option<Vec3> = None;
        let mut locked_frames = 0usize;
        let mut total_slip_m = 0.0f32;
        let mut max_slip_m = 0.0f32;
        let mut toe_off_frames = 0usize;

        let t_bench = std::time::Instant::now();
        let mut total_steps = 0usize;

        // 1. Steady City Walk at 1.6 m/s (120 frames = 2.0 s)
        let mut d_walk = None;
        let sw0 = ctrl.switches;
        for _ in 0..120 {
            let speed = 1.6f32;
            pos.z += speed * dt;
            time += dt as f64;
            let (pose, diag) = ctrl.step(
                &db,
                &bind,
                &HeroLocoInput { pos, yaw, vel_xz: Some([0.0, speed]), speed, dt, time, ..Default::default() },
                |_, _| 0.0,
            );
            total_steps += 1;
            let lw = pos + Quat::from_rotation_y(yaw) * pose.pos[J_L_FOOT];
            let rw = pos + Quat::from_rotation_y(yaw) * pose.pos[J_R_FOOT];
            if diag.l_locked && !diag.l_toe_locked {
                if let Some(pl) = prev_l_world {
                    let slip = (lw.x - pl.x).hypot(lw.z - pl.z);
                    total_slip_m += slip;
                    max_slip_m = max_slip_m.max(slip);
                    locked_frames += 1;
                }
                prev_l_world = Some(lw);
            } else {
                prev_l_world = None;
            }
            if diag.r_locked && !diag.r_toe_locked {
                if let Some(pr) = prev_r_world {
                    let slip = (rw.x - pr.x).hypot(rw.z - pr.z);
                    total_slip_m += slip;
                    max_slip_m = max_slip_m.max(slip);
                    locked_frames += 1;
                }
                prev_r_world = Some(rw);
            } else {
                prev_r_world = None;
            }
            if diag.l_toe_locked || diag.r_toe_locked {
                toe_off_frames += 1;
            }
            assert!(pose.pos[J_PELVIS].is_finite());
            assert!(pose.pos[J_L_FOOT].y > -0.02 && pose.pos[J_R_FOOT].y > -0.02);
            d_walk = Some(diag);
        }
        let d_walk = d_walk.unwrap();
        let walk_switches = ctrl.switches - sw0;
        assert_eq!(d_walk.regime, MotionRegime::Walk);
        assert!(walk_switches <= 6, "anti-thrash dwell must prevent rapid walk clip hopping: {walk_switches}");

        // 2. Full Sprint at 6.2 m/s curving left (+1.2 rad/s) -> Sprint regime, left bank, left gaze lead!
        let mut d_sprint = None;
        for _ in 0..90 {
            let speed = 6.2f32;
            yaw += 1.2 * dt;
            let vx = yaw.sin() * speed;
            let vz = yaw.cos() * speed;
            pos.x += vx * dt;
            pos.z += vz * dt;
            time += dt as f64;
            let (_, diag) = ctrl.step(
                &db,
                &bind,
                &HeroLocoInput {
                    pos,
                    yaw,
                    vel_xz: Some([vx, vz]),
                    sprint_blend: 0.85,
                    speed,
                    dt,
                    time,
                    ..Default::default()
                },
                |_, _| 0.0,
            );
            total_steps += 1;
            d_sprint = Some(diag);
        }
        let d_sprint = d_sprint.unwrap();
        assert_eq!(d_sprint.regime, MotionRegime::Sprint);
        assert!(d_sprint.bank_rad < -0.06, "left sprint curve must bank left: {}", d_sprint.bank_rad);
        assert!(d_sprint.gaze_yaw_rad > 0.08, "left sprint curve must lead gaze left: {}", d_sprint.gaze_yaw_rad);
        assert!(
            d_sprint.stride_warp >= 0.78 && d_sprint.stride_warp <= 1.24,
            "HOLD 6+ m/s sprint clips keep stride warp tight: {}",
            d_sprint.stride_warp
        );

        // 3. Hard 180-deg Plant-and-Cut Pivot -> triggers pivoting!
        let mut saw_pivot = false;
        let rev_yaw = wrap_angle(yaw + std::f32::consts::PI);
        for f in 0..24 {
            let speed = (5.0 * (1.0 - f as f32 / 24.0)).max(1.4);
            let vx = yaw.sin() * speed;
            let vz = yaw.cos() * speed;
            pos.x += vx * dt;
            pos.z += vz * dt;
            time += dt as f64;
            let (_, diag) = ctrl.step(
                &db,
                &bind,
                &HeroLocoInput {
                    pos,
                    yaw: rev_yaw,
                    vel_xz: Some([vx, vz]),
                    plant_yaw: Some(rev_yaw),
                    speed,
                    dt,
                    time,
                    ..Default::default()
                },
                |_, _| 0.0,
            );
            total_steps += 1;
            if diag.pivoting {
                saw_pivot = true;
            }
        }
        assert!(saw_pivot, "180-deg reversal must trigger pivot state");

        // 4. Hard braking stop to 0 m/s -> enters Stop then settles into Idle with both feet locked.
        let mut saw_stop = false;
        let mut end_diag = None;
        for f in 0..120 {
            let speed = if f < 18 { 4.2 * (1.0 - f as f32 / 18.0) } else { 0.0 };
            let vx = rev_yaw.sin() * speed;
            let vz = rev_yaw.cos() * speed;
            pos.x += vx * dt;
            pos.z += vz * dt;
            time += dt as f64;
            let (_, diag) = ctrl.step(
                &db,
                &bind,
                &HeroLocoInput {
                    pos,
                    yaw: rev_yaw,
                    vel_xz: Some([vx, vz]),
                    accel_xz: Some([if f < 18 { -vx * 3.0 } else { 0.0 }, if f < 18 { -vz * 3.0 } else { 0.0 }]),
                    speed,
                    dt,
                    time,
                    ..Default::default()
                },
                |_, _| 0.0,
            );
            total_steps += 1;
            if diag.regime == MotionRegime::Stop {
                saw_stop = true;
            }
            end_diag = Some(diag);
        }
        assert!(saw_stop, "hard deceleration must engage distance-matched Stop regime");
        let d_end = end_diag.unwrap();
        assert_eq!(d_end.regime, MotionRegime::Idle);
        assert!(d_end.l_locked && d_end.r_locked, "settled idle locks both feet");

        // 5. Steep 25% SF hill conformance: uphill foot stands higher than downhill foot.
        let mut hill_ctrl = HeroLocomotionController::default();
        let (hill_pose, _) = hill_ctrl.step(
            &db,
            &bind,
            &HeroLocoInput { pos: Vec3::ZERO, yaw: 0.0, vel_xz: Some([0.0, 0.0]), speed: 0.0, dt, time: 0.0, ..Default::default() },
            |x, _z| x * 0.45,
        );
        assert!(
            hill_pose.pos[J_L_FOOT].y > hill_pose.pos[J_R_FOOT].y + 0.03,
            "left uphill foot ({:.3}) must stand higher than right downhill foot ({:.3})",
            hill_pose.pos[J_L_FOOT].y,
            hill_pose.pos[J_R_FOOT].y
        );

        let mean_ms = t_bench.elapsed().as_secs_f64() * 1e3 / total_steps as f64;
        let mean_slip_mm = if locked_frames > 0 { (total_slip_m / locked_frames as f32) * 1000.0 } else { 0.0 };
        let max_slip_mm = max_slip_m * 1000.0;
        eprintln!(
            "AAA Biomechanical Scorecard: mean_step={mean_ms:.3} ms, walk_switches={walk_switches}, locked_frames={locked_frames}, toe_off_frames={toe_off_frames}, mean_foot_slip={mean_slip_mm:.2} mm/frame, max_slip={max_slip_mm:.2} mm/frame, sprint_warp={:.2}",
            d_sprint.stride_warp
        );
        assert!(mean_slip_mm < 1.5, "flat-locked foot slip must stay < 1.5 mm/frame, got {mean_slip_mm:.2} mm");
    }

    #[test]
    fn comprehensive_biomechanical_audit_all_regimes() {
        let Some(root) = root_from_env() else {
            eprintln!("skipping comprehensive_biomechanical_audit_all_regimes: external/hero-motions absent");
            return;
        };
        let bind = synthetic_bind();
        let idle = core_pose_from_bip(&BipPose::bind(&bind));
        let (db, _) = load_or_build_from(&root, &bind, idle, None).expect("build hero db");
        let dt = 1.0 / 60.0;

        let scenarios: [(&str, f32, f32, f32, f32); 6] = [
            ("Steady Walk 1.6 m/s", 1.6, 0.0, 0.0, 0.0),
            ("Brisk Walk 2.1 m/s", 2.1, 0.0, 0.0, 0.0),
            ("Steady Jog 3.0 m/s", 3.0, 0.0, 0.0, 0.0),
            ("Steady Run 5.0 m/s", 5.0, 0.0, 0.0, 0.2),
            ("Full Run 5.6 m/s", 5.6, 0.0, 0.0, 0.5),
            ("Full Sprint 7.4 m/s", 7.4, 0.0, 0.0, 1.0),
        ];

        eprintln!("\n=== AAA BIOMECHANICAL AUDIT ACROSS ALL SPEEDS (180 frames = 3.0s each) ===");
        for (label, speed, yaw_rate, slope, sprint_blend) in scenarios {
            let mut ctrl = HeroLocomotionController::default();
            let mut pos = Vec3::ZERO;
            let mut yaw = 0.0f32;
            let mut time = 0.0f64;

            let mut prev_l_w: Option<Vec3> = None;
            let mut prev_r_w: Option<Vec3> = None;
            let mut slip_sum = 0.0f32;
            let mut slip_n = 0usize;
            let mut toe_n = 0usize;
            let mut max_knee_deg = 0.0f32;
            let mut min_knee_deg = 180.0f32;
            let mut min_hand_z = 9.0f32;
            let mut max_hand_z = -9.0f32;
            let mut max_pelvis_jump = 0.0f32;
            let mut prev_pelvis: Option<Vec3> = None;
            let mut max_foot_rot_jump = 0.0f32;
            let mut prev_l_dq: Option<Quat> = None;
            let mut warp_min = 9.0f32;
            let mut warp_max = 0.0f32;
            let mut clips_seen = std::collections::BTreeSet::new();

            // Warmup 30 frames to settle from start into steady cruise.
            for f in 0..210 {
                yaw += yaw_rate * dt;
                let vx = yaw.sin() * speed;
                let vz = yaw.cos() * speed;
                pos.x += vx * dt;
                pos.z += vz * dt;
                pos.y = pos.z * slope;
                time += dt as f64;
                let (pose, diag) = ctrl.step(
                    &db,
                    &bind,
                    &HeroLocoInput {
                        pos,
                        yaw,
                        vel_xz: Some([vx, vz]),
                        sprint_blend,
                        speed,
                        dt,
                        time,
                        ..Default::default()
                    },
                    |_x, z| z * slope as f64,
                );
                if f < 30 {
                    continue;
                }
                clips_seen.insert(db.clips[diag.clip_idx as usize].name.clone());
                warp_min = warp_min.min(diag.stride_warp);
                warp_max = warp_max.max(diag.stride_warp);
                if diag.l_toe_locked || diag.r_toe_locked {
                    toe_n += 1;
                }
                let qy = Quat::from_rotation_y(yaw);
                let lw = pos + qy * pose.pos[J_L_FOOT];
                let rw = pos + qy * pose.pos[J_R_FOOT];
                if diag.l_locked && !diag.l_toe_locked {
                    if let Some(pl) = prev_l_w {
                        slip_sum += (lw.x - pl.x).hypot(lw.z - pl.z);
                        slip_n += 1;
                    }
                    prev_l_w = Some(lw);
                } else {
                    prev_l_w = None;
                }
                if diag.r_locked && !diag.r_toe_locked {
                    if let Some(pr) = prev_r_w {
                        slip_sum += (rw.x - pr.x).hypot(rw.z - pr.z);
                        slip_n += 1;
                    }
                    prev_r_w = Some(rw);
                } else {
                    prev_r_w = None;
                }
                // Knee angle (180 deg = straight, < 180 = flexed)
                for (th, ca, fo) in [(J_L_THIGH, J_L_CALF, J_L_FOOT), (J_R_THIGH, J_R_CALF, J_R_FOOT)] {
                    let u = (pose.pos[th] - pose.pos[ca]).normalize_or(Vec3::Y);
                    let l = (pose.pos[fo] - pose.pos[ca]).normalize_or(Vec3::NEG_Y);
                    let deg = u.dot(l).clamp(-1.0, 1.0).acos().to_degrees();
                    max_knee_deg = max_knee_deg.max(deg);
                    min_knee_deg = min_knee_deg.min(deg);
                }
                let hz = pose.pos[J_L_HAND].z - pose.pos[J_PELVIS].z;
                min_hand_z = min_hand_z.min(hz);
                max_hand_z = max_hand_z.max(hz);
                if let Some(pp) = prev_pelvis {
                    max_pelvis_jump = max_pelvis_jump.max((pose.pos[J_PELVIS] - pp).length());
                }
                prev_pelvis = Some(pose.pos[J_PELVIS]);
                if let Some(pq) = prev_l_dq {
                    let step_deg = pq.angle_between(pose.dq[J_L_THIGH]).to_degrees();
                    if step_deg > max_foot_rot_jump {
                        max_foot_rot_jump = step_deg;
                        if step_deg > 18.0 {
                            let bl_th = Quat::from_array(ctrl.last_core_out.dq[14]);
                            let pr_th = Quat::from_array(ctrl.prev_core_out.dq[14]);
                            let core_step = pr_th.angle_between(bl_th).to_degrees();
                            eprintln!(
                                "  [SPIKE {label} f={f}] thighStep={step_deg:.1}° coreStep={core_step:.1}° sw={} clip={} f_act={:.1} lw0={:.2} l_lock={} l_toe={} warp={:.2} pelv={:.3}",
                                ctrl.switches,
                                db.clips[diag.clip_idx as usize].name,
                                diag.frame,
                                ctrl.feet[0].lock_weight,
                                diag.l_locked,
                                diag.l_toe_locked,
                                diag.stride_warp,
                                pose.pos[J_PELVIS].y
                            );
                        }
                    }
                }
                prev_l_dq = Some(pose.dq[J_L_THIGH]);
            }
            let mean_slip_mm = if slip_n > 0 { slip_sum / slip_n as f32 * 1000.0 } else { 0.0 };
            let hand_swing_cm = (max_hand_z - min_hand_z) * 100.0;
            eprintln!(
                "{label:22} | slip={mean_slip_mm:4.2}mm | toeOff={toe_n:3} | knee=[{min_knee_deg:5.1},{max_knee_deg:5.1}]° | armSwing={hand_swing_cm:4.1}cm | warp=[{warp_min:.2},{warp_max:.2}] | maxPelvJump={:.1}mm | maxThighStep={max_foot_rot_jump:4.1}° | sw={} | clips={:?}",
                max_pelvis_jump * 1000.0,
                ctrl.switches,
                clips_seen.into_iter().take(3).collect::<Vec<_>>()
            );
            assert!(max_knee_deg < 177.5, "{label}: knee hyperextended to {max_knee_deg:.1}°");
            let min_arm_cm = if speed >= 4.5 { 28.0 } else { 14.0 };
            assert!(hand_swing_cm > min_arm_cm, "{label}: arms too stiff ({hand_swing_cm:.1} cm < {min_arm_cm})");
            assert!(mean_slip_mm < 2.0, "{label}: excessive foot slip ({mean_slip_mm:.2} mm/frame)");
        }
    }

    #[test]
    fn both_hands_have_medial_palms_and_inward_finger_curl() {
        let bind = synthetic_bind();
        for speed in [0.0f32, 1.6, 5.6] {
            let mut pose = BipPose::bind(&bind);
            // Twist left wrist outward 150° deliberately to verify medial palm recovery!
            pose.rotate_subtree(J_L_HAND, Quat::from_rotation_y(150.0f32.to_radians()));
            pose.rotate_subtree(J_R_HAND, Quat::from_rotation_y(-150.0f32.to_radians()));
            articulate_locomotion_hands(&mut pose, &bind, speed);

            for (right, hand, fbase, sign) in [
                (false, J_L_HAND, J_L_FINGER0, -1.0f32),
                (true, J_R_HAND, J_R_FINGER0, 1.0f32),
            ] {
                let (f_dir, _lat, palm_n) = loco_hand_basis(&pose, right);
                // Palm must face medially inward (`-X` on left, `+X` on right).
                assert!(
                    palm_n.x * sign > 0.55,
                    "speed={speed} right={right}: palm must face medially inward, got {:?}",
                    palm_n
                );
                // Middle fingertip must curl INWARD toward `+palm_n` relative to knuckle->base line!
                let base_p = pose.pos[fbase + 6];
                let tip_p = pose.pos[fbase + 8];
                let to_tip = (tip_p - base_p).normalize_or(f_dir);
                assert!(
                    to_tip.dot(palm_n) > 0.25,
                    "speed={speed} right={right}: fingers must curl inward toward palm, dot={:.3}",
                    to_tip.dot(palm_n)
                );
                let _ = hand;
            }
        }
    }
}
