//! 64-slot near-field `LivePosePool` for visible NPCs (~0-22 m):
//! - Smooth clip/state crossfading (zero snap transitions)
//! - Upper-body & single-arm bone-mask layering (walk while holding bags/coffee/umbrella or pushing a cart)
//! - Head + neck + binocular eye look-at IK + rigid jaw assist
//! - 2-bone analytical foot-locking IK on San Francisco slopes and curbs
//! - Seated-driver steering wheel IK poses inside fleet vehicles
//! - Synchronized car-enter / car-exit door-aligned poses retargeted onto the 55-joint bind
//! - Live `FacialController` morph weight & physiological flush / hair inertia output
//!
//! Distant NPCs (>22 m) remain on the zero-CPU-cost baked joint table.

pub(crate) mod actor_retarget;
mod cadence;
mod carry;
pub(crate) mod posture;
pub mod struck; // (`--struck-joints`) a person whom a car knocked down, from the physics' parts

use crate::library::Library;
use crate::morphs::{FacialController, FacialInput, FacialOutput, SpeechVisemeInput};
use crate::skeleton::JOINTS;
use crate::{
    CLASS_PERSON, GpuAgent, HERO_AGE_SHIFT, HERO_CLOTH_KIND_SHIFT, HERO_EYE_COLOR_SHIFT,
    HERO_FLAG_HAS_HD_BODY, HERO_FLAG_HD_HEAD,
    HERO_FLAG_IN_BORE, HERO_FLAG_IS_MALE, HERO_FLAG_MORPHS,
    HERO_FLAG_SEATED, HERO_MAX_JOINTS, HERO_MAX_SLOTS, HERO_MELANIN_SHIFT,
    HeroFrameOutput, HeroInstanceData, HeroStrandInstance,
};
use eo_sim::output::{CarAccessPhase, HeldPropKind, NpcActivityHint, NpcRichState, SocialState};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use std::collections::{HashMap, HashSet};

pub const LIVE_POSE_JOINTS: usize = 55;
pub const LIVE_POSE_RADIUS_M: f32 = 22.0;
/// (`--struck-joints`) As far as someone struck keeps a body near a car (eo-app `sync_people_bodies`).
pub const STRUCK_RADIUS_M: f32 = 36.0;
/// The sphere round a body (per unit of its scale) kept in view for the hero.
pub const HERO_VIEW_SPHERE_M: f32 = 1.4;
const TORSO_M: f32 = 0.9;

/// Shared by live pose selection and the final draw. Feet and eye are in
/// local metres. Each plane has a unit normal facing into the view.
pub fn hero_view_distance(eye: Vec3, planes: Option<&[Vec4; 6]>, feet: Vec3, scale: f32, radius: f32) -> Option<f32> {
    let s = scale.max(0.25);
    let c = Vec3::new(feet.x, feet.y + TORSO_M * s, feet.z);
    let d = c.distance(eye);
    (d <= radius && planes.is_none_or(|pl| pl.iter().all(|q| {
        q.truncate().dot(c) + q.w >= -HERO_VIEW_SPHERE_M * s
    }))).then_some(d)
}

/// A talking hero's lip motion is whole within `LIPS_NEAR_M` of the eye and gone past `LIPS_FAR_M`.
pub const LIPS_NEAR_M: f32 = 3.0;
pub const LIPS_FAR_M: f32 = 6.0;

// Key Bip01 joint indices in `skeleton::JOINTS`.
pub const J_PELVIS: usize = 0;
pub const J_SPINE: usize = 1;
pub const J_SPINE1: usize = 2;
pub const J_SPINE2: usize = 3;
pub const J_NECK: usize = 4;
pub const J_HEAD: usize = 5;
pub const J_JAW: usize = 6;
pub const J_LEYE: usize = 7;
pub const J_REYE: usize = 8;
pub const J_L_CLAV: usize = 9;
pub const J_L_UARM: usize = 10;
pub const J_L_FARM: usize = 11;
pub const J_L_HAND: usize = 12;
pub const J_L_FINGER0: usize = 13;
pub const J_L_FINGER1: usize = 16;
pub const J_L_FINGER2: usize = 19;
pub const J_L_FINGER4: usize = 25;
pub const J_R_CLAV: usize = 28;
pub const J_R_UARM: usize = 29;
pub const J_R_FARM: usize = 30;
pub const J_R_HAND: usize = 31;
pub const J_R_FINGER0: usize = 32;
pub const J_R_FINGER1: usize = 35;
pub const J_R_FINGER2: usize = 38;
pub const J_R_FINGER4: usize = 44;
pub const J_L_THIGH: usize = 47;
pub const J_L_CALF: usize = 48;
pub const J_L_FOOT: usize = 49;
pub const J_L_TOE: usize = 50;
pub const J_R_THIGH: usize = 51;
pub const J_R_CALF: usize = 52;
pub const J_R_FOOT: usize = 53;
pub const J_R_TOE: usize = 54;

/// Static parent table for the 55 Bip01 joints (matches `skeleton::JOINTS`, parents always < child).
pub const JOINT_PARENT: [Option<usize>; LIVE_POSE_JOINTS] = [
    None,     // 0 Pelvis
    Some(0),  // 1 Spine
    Some(1),  // 2 Spine1
    Some(2),  // 3 Spine2
    Some(3),  // 4 Neck
    Some(4),  // 5 Head
    Some(5),  // 6 MJaw
    Some(5),  // 7 LEye
    Some(5),  // 8 REye
    Some(3),  // 9 L Clavicle
    Some(9),  // 10 L UpperArm
    Some(10), // 11 L Forearm
    Some(11), // 12 L Hand
    Some(12), // 13 L Finger0
    Some(13), // 14 L Finger01
    Some(14), // 15 L Finger02
    Some(12), // 16 L Finger1
    Some(16), // 17 L Finger11
    Some(17), // 18 L Finger12
    Some(12), // 19 L Finger2
    Some(19), // 20 L Finger21
    Some(20), // 21 L Finger22
    Some(12), // 22 L Finger3
    Some(22), // 23 L Finger31
    Some(23), // 24 L Finger32
    Some(12), // 25 L Finger4
    Some(25), // 26 L Finger41
    Some(26), // 27 L Finger42
    Some(3),  // 28 R Clavicle
    Some(28), // 29 R UpperArm
    Some(29), // 30 R Forearm
    Some(30), // 31 R Hand
    Some(31), // 32 R Finger0
    Some(32), // 33 R Finger01
    Some(33), // 34 R Finger02
    Some(31), // 35 R Finger1
    Some(35), // 36 R Finger11
    Some(36), // 37 R Finger12
    Some(31), // 38 R Finger2
    Some(38), // 39 R Finger21
    Some(39), // 40 R Finger22
    Some(31), // 41 R Finger3
    Some(41), // 42 R Finger31
    Some(42), // 43 R Finger32
    Some(31), // 44 R Finger4
    Some(44), // 45 R Finger41
    Some(45), // 46 R Finger42
    Some(0),  // 47 L Thigh
    Some(47), // 48 L Calf
    Some(48), // 49 L Foot
    Some(49), // 50 L Toe0
    Some(0),  // 51 R Thigh
    Some(51), // 52 R Calf
    Some(52), // 53 R Foot
    Some(53), // 54 R Toe0
];

/// Cooked-space pose of the 55 Bip01 joints: joint world positions (body-local) and
/// delta-from-bind world rotations `dq[k] = r[k] * bind_r[k].inverse()`.
#[derive(Clone, Debug)]
pub struct BipPose {
    pub pos: [Vec3; LIVE_POSE_JOINTS],
    pub dq: [Quat; LIVE_POSE_JOINTS],
}

impl Default for BipPose {
    fn default() -> Self {
        Self {
            pos: [Vec3::ZERO; LIVE_POSE_JOINTS],
            dq: [Quat::IDENTITY; LIVE_POSE_JOINTS],
        }
    }
}

/// Hand frame in world space returned from a live pose for socketed prop attachment
/// (the handheld props' own type, `props::HandSocketWorld`).
pub use crate::props::HandSocketWorld;

impl BipPose {
    /// Identity bind pose from `bind` positions (`MotionMeta::group_bind`).
    pub fn bind(bind: &[[f32; 3]]) -> Self {
        let mut out = Self::default();
        for k in 0..LIVE_POSE_JOINTS.min(bind.len()) {
            out.pos[k] = Vec3::from(bind[k]);
        }
        out
    }

    /// Recompute every child joint's position from `pos[0]` and `dq[0..55]` via exact FK.
    pub fn solve_fk(&mut self, bind: &[[f32; 3]]) {
        let n = LIVE_POSE_JOINTS.min(bind.len());
        for k in 1..n {
            if let Some(par) = JOINT_PARENT[k] {
                let offset = Vec3::from(bind[k]) - Vec3::from(bind[par]);
                self.pos[k] = self.pos[par] + self.dq[par] * offset;
            }
        }
    }

    /// Rotate joint `root` and every descendant by world-space delta rotation `delta` about `pos[root]`.
    pub fn rotate_subtree(&mut self, root: usize, delta: Quat) {
        if !delta.is_finite() || delta.length_squared() < 1e-8 {
            return;
        }
        let delta = delta.normalize();
        let pivot = self.pos[root];
        if !pivot.is_finite() {
            return;
        }
        let mut in_sub = [false; LIVE_POSE_JOINTS];
        in_sub[root] = true;
        for k in root + 1..LIVE_POSE_JOINTS {
            if let Some(p) = JOINT_PARENT[k] {
                if in_sub[p] {
                    in_sub[k] = true;
                }
            }
        }
        for k in root..LIVE_POSE_JOINTS {
            if in_sub[k] {
                self.pos[k] = pivot + delta * (self.pos[k] - pivot);
                let q = delta * self.dq[k];
                if q.is_finite() && q.length_squared() > 1e-8 {
                    self.dq[k] = q.normalize();
                }
            }
        }
    }

    /// Blend `self` toward `other` using per-joint mask weights `w[0..55]` (`0` keep self, `1` take other),
    /// blending relative local rotations so bone lengths and hierarchy stay exact, then re-solving FK.
    pub fn blend_masked(&mut self, other: &BipPose, bind: &[[f32; 3]], weights: &[f32; LIVE_POSE_JOINTS], pelvis_w: f32) {
        if pelvis_w > 0.0 {
            self.pos[0] = self.pos[0].lerp(other.pos[0], pelvis_w);
        }
        // Convert both to parent-relative delta rotations so upper-body layering inherits lower-body pelvis twist cleanly.
        let mut rel_a = [Quat::IDENTITY; LIVE_POSE_JOINTS];
        let mut rel_b = [Quat::IDENTITY; LIVE_POSE_JOINTS];
        rel_a[0] = self.dq[0];
        rel_b[0] = other.dq[0];
        for k in 1..LIVE_POSE_JOINTS {
            let p = JOINT_PARENT[k].unwrap_or(0);
            rel_a[k] = (self.dq[p].inverse() * self.dq[k]).normalize();
            rel_b[k] = (other.dq[p].inverse() * other.dq[k]).normalize();
        }
        for k in 0..LIVE_POSE_JOINTS {
            let w = weights[k].clamp(0.0, 1.0);
            let rel = if w <= 1e-5 {
                rel_a[k]
            } else if w >= 1.0 - 1e-5 {
                rel_b[k]
            } else {
                let b = if rel_a[k].dot(rel_b[k]) < 0.0 { -rel_b[k] } else { rel_b[k] };
                rel_a[k].slerp(b, w).normalize()
            };
            self.dq[k] = match JOINT_PARENT[k] {
                None => rel,
                Some(p) => (self.dq[p] * rel).normalize(),
            };
        }
        self.solve_fk(bind);
    }

    /// Blend all 55 joints and the pelvis position uniformly from `self` (`w = 0`) to `other` (`w = 1`).
    pub fn blend_uniform(&mut self, other: &BipPose, bind: &[[f32; 3]], w: f32) {
        let w = w.clamp(0.0, 1.0);
        if w <= 1e-5 {
            return;
        }
        let weights = [w; LIVE_POSE_JOINTS];
        self.blend_masked(other, bind, &weights, w);
    }

    /// Write the 55 3x4 skinning matrices into a `HERO_MAX_JOINTS * 3` slot slice (remaining joints identity).
    pub fn write_skin_rows(&self, bind: &[[f32; 3]], out: &mut Vec<[f32; 4]>) {
        let n = LIVE_POSE_JOINTS.min(bind.len());
        for k in 0..n {
            let b = Vec3::from(bind[k]);
            let m = Mat4::from_translation(self.pos[k]) * Mat4::from_quat(self.dq[k]) * Mat4::from_translation(-b);
            let rows = m.transpose().to_cols_array_2d();
            out.push(rows[0]);
            out.push(rows[1]);
            out.push(rows[2]);
        }
        for _ in n..HERO_MAX_JOINTS {
            out.push([1.0, 0.0, 0.0, 0.0]);
            out.push([0.0, 1.0, 0.0, 0.0]);
            out.push([0.0, 0.0, 1.0, 0.0]);
        }
    }

    /// Extract world-space hand socket frame for left (`right = false`) or right (`right = true`) hand.
    pub fn hand_socket_world(&self, world_pos: Vec3, world_rot: Quat, scale: f32, right: bool) -> HandSocketWorld {
        let (hj, f1, f2, f4, sign) = if right {
            (J_R_HAND, J_R_FINGER1, J_R_FINGER2, J_R_FINGER4, 1.0f32)
        } else {
            (J_L_HAND, J_L_FINGER1, J_L_FINGER2, J_L_FINGER4, -1.0f32)
        };
        let to_world = |p: Vec3| world_pos + world_rot * (p * scale);
        let wrist = to_world(self.pos[hj]);
        let fingers = (to_world(self.pos[f2]) - wrist).normalize_or(world_rot * Vec3::NEG_Y);
        let lat_raw = (to_world(self.pos[f1]) - to_world(self.pos[f4])).normalize_or(world_rot * Vec3::Z);
        let palm_normal = (sign * lat_raw.cross(fingers)).normalize_or(world_rot * Vec3::X);
        let lateral = (fingers.cross(palm_normal) * sign).normalize_or(lat_raw);
        HandSocketWorld { wrist, fingers, palm_normal, lateral }
    }
}

/// Bone mask constants for upper-body and arm layering.
pub fn mask_all() -> [f32; LIVE_POSE_JOINTS] {
    [1.0; LIVE_POSE_JOINTS]
}

pub fn mask_upper_body() -> [f32; LIVE_POSE_JOINTS] {
    let mut m = [0.0f32; LIVE_POSE_JOINTS];
    m[J_SPINE] = 0.35;
    m[J_SPINE1] = 0.70;
    for k in J_SPINE2..=J_R_FINGER4 + 2 {
        m[k] = 1.0;
    }
    m
}

pub fn mask_right_arm() -> [f32; LIVE_POSE_JOINTS] {
    let mut m = [0.0f32; LIVE_POSE_JOINTS];
    m[J_SPINE2] = 0.15;
    for k in J_R_CLAV..=J_R_FINGER4 + 2 {
        m[k] = 1.0;
    }
    m
}

pub fn mask_left_arm() -> [f32; LIVE_POSE_JOINTS] {
    let mut m = [0.0f32; LIVE_POSE_JOINTS];
    m[J_SPINE2] = 0.15;
    for k in J_L_CLAV..=J_L_FINGER4 + 2 {
        m[k] = 1.0;
    }
    m
}

// ------------------------------------------------------------------ Sampling baked tables into BipPose

#[inline]
fn fract_f32(x: f32) -> f32 {
    x - x.floor()
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Sample one exact baked frame `frame` (index within this skeleton's bake) into `(pos, dq)`.
fn sample_baked_frame(lib: &Library, base: usize, joints: usize, frame: usize, bind: &[[f32; 3]]) -> BipPose {
    let mut out = BipPose::bind(bind);
    let n = LIVE_POSE_JOINTS.min(joints).min(bind.len());
    for k in 0..n {
        let at = (base + frame * joints + k) * 3;
        if at + 2 >= lib.bones.len() {
            continue;
        }
        let r0 = Vec4::from(lib.bones[at]);
        let r1 = Vec4::from(lib.bones[at + 1]);
        let r2 = Vec4::from(lib.bones[at + 2]);
        let bp = Vec3::from(bind[k]).extend(1.0);
        out.pos[k] = Vec3::new(r0.dot(bp), r1.dot(bp), r2.dot(bp));
        let rot_m = Mat3::from_cols(
            Vec3::new(r0.x, r1.x, r2.x),
            Vec3::new(r0.y, r1.y, r2.y),
            Vec3::new(r0.z, r1.z, r2.z),
        );
        let q = Quat::from_mat3(&rot_m);
        out.dq[k] = if q.is_finite() && q.length_squared() > 1e-6 { q.normalize() } else { Quat::IDENTITY };
    }
    out
}

/// Each row table has one matching rest. A reference bind cannot be
/// multiplied by a different actor's matrices, even at identical phase.
pub(crate) fn actor_rest(lib: &Library, model: u32) -> Option<&actor_retarget::ActorRest> {
    lib.meta.metahuman_actor.iter().chain(&lib.meta.metahuman_crowd)
        .find_map(|cast| cast.rest(model))
}

/// An articulated jaw owns its geometric aperture. The crowd's mouth
/// occlusion estimate should not also drive this model's jaw.
pub fn portrait_speech_rig(lib: &Library, model: u32) -> bool {
    lib.meta.metahuman_actor.iter().chain(&lib.meta.metahuman_crowd)
        .any(|c| c.speech_rig_for(model))
}

/// The bind pose that a person's live bones turn from.
pub fn live_bind(lib: &Library, model: u32) -> Option<&[[f32; 3]]> {
    lib.meta.model_bind(model).filter(|bind| bind.len() >= LIVE_POSE_JOINTS)
}

pub(crate) fn blend_sample(p: &mut BipPose, b: &BipPose, t: f32, bind: &[[f32; 3]], rest: Option<&actor_retarget::ActorRest>) {
    if let Some(rest) = rest {
        // Extreme transient targets can lie outside the reach of both legs.
        // Prefer a valid angular blend to a discontinuous step in that case.
        if let Ok(mixed) = rest.blend(p, b, t) {
            *p = mixed;
            return;
        }
    }
    p.blend_uniform(b, bind, t);
}

/// Sample a fractional phase inside clip slot `slot` (0=walk, 1..3=standing) from `Library::bones`.
pub fn sample_baked_slot(lib: &Library, base: usize, joints: usize, slot: usize, phase: f32, bind: &[[f32; 3]]) -> BipPose {
    let rest = lib.meta.metahuman_actor.iter().chain(&lib.meta.metahuman_crowd).find_map(|c| {
        // The current pack format carries one fitted source per cast.
        let &id = c.models.first()?;
        let model = lib.models.get(id as usize)?;
        c.rest(id).filter(|_| model.skeleton as usize == base)
    });
    let bind = rest.map_or(bind, |r| r.bind.as_slice());
    let slot = slot.min(3);
    let cn = lib.meta.clip_frames[slot].max(1) as usize;
    let cb = lib.meta.clip_base[slot] as usize;
    let f = fract_f32(phase) * cn as f32;
    let f0 = cb + (f.floor() as usize) % cn;
    let f1 = cb + (f.floor() as usize + 1) % cn;
    let t = fract_f32(f);
    let mut p0 = sample_baked_frame(lib, base, joints, f0, bind);
    if t > 1e-4 {
        let p1 = sample_baked_frame(lib, base, joints, f1, bind);
        blend_sample(&mut p0, &p1, t, bind, rest);
    }
    p0
}

/// Sample the standard walk/standing blend matching `agents_common.wgsl` for a `GpuAgent`.
pub fn sample_agent_base_pose(lib: &Library, a: &GpuAgent, bind: &[[f32; 3]]) -> Option<BipPose> {
    let m = lib.models.get(a.model as usize)?;
    if m.class != CLASS_PERSON {
        return None;
    }
    let mesh = lib.meshes.get(m.meshes[0] as usize)?;
    let (base, joints) = (mesh.pad[0] as usize, mesh.pad[1] as usize);
    let ww = if a.clip < 4 && a.steer >= 1.0 {
        (a.steer - 1.0).clamp(0.0, 1.0)
    } else {
        smoothstep(0.15, 0.60, a.speed)
    };
    if ww <= 1e-4 {
        Some(sample_baked_slot(lib, base, joints, a.clip as usize, a.clip_phase, bind))
    } else if ww >= 1.0 - 1e-4 {
        Some(sample_baked_slot(lib, base, joints, 0, a.anim, bind))
    } else {
        let mut stand = sample_baked_slot(lib, base, joints, a.clip as usize, a.clip_phase, bind);
        let walk = sample_baked_slot(lib, base, joints, 0, a.anim, bind);
        let rest = actor_rest(lib, a.model);
        blend_sample(&mut stand, &walk, ww, rest.map_or(bind, |r| r.bind.as_slice()), rest);
        Some(stand)
    }
}

// ------------------------------------------------------------------ Analytical 2-Bone IK & Procedural Poses

/// Safe shortest-arc rotation between two directions, immune to zero/non-finite/antipodal inputs.
#[inline]
fn safe_arc(from: Vec3, to: Vec3) -> Quat {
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
    let q = Quat::from_rotation_arc(a, b);
    if q.is_finite() && q.length_squared() > 1e-8 { q.normalize() } else { Quat::IDENTITY }
}

/// 2-bone analytical IK solver (used for both legs on SF hills and arms for props/steering wheel).
pub(crate) fn solve_two_bone_ik(pose: &mut BipPose, root: usize, mid: usize, end: usize, target: Vec3, pole_hint: Vec3) {
    if !target.is_finite() || !pole_hint.is_finite() {
        return;
    }
    let p_r = pose.pos[root];
    let p_m = pose.pos[mid];
    let p_e = pose.pos[end];
    if !p_r.is_finite() || !p_m.is_finite() || !p_e.is_finite() {
        return;
    }
    let l1 = (p_m - p_r).length();
    let l2 = (p_e - p_m).length();
    if l1 < 1e-4 || l2 < 1e-4 {
        return;
    }
    let d_vec = target - p_r;
    let dist = d_vec.length().clamp((l1 - l2).abs() + 0.005, (l1 + l2) * 0.996);
    let dn = d_vec.normalize_or(Vec3::NEG_Y);

    // Bend plane from pole_hint orthogonalized against dn.
    let bend = pole_hint - dn * pole_hint.dot(dn);
    let pole = if bend.length_squared() > 1e-6 {
        bend.normalize()
    } else {
        let cur = (p_m - p_r) - dn * (p_m - p_r).dot(dn);
        cur.normalize_or(Vec3::Z)
    };
    let ca = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sa = (1.0 - ca * ca).max(0.0).sqrt();
    let mid_want = p_r + dn * (l1 * ca) + pole * (l1 * sa);
    let end_want = p_r + dn * dist;

    // Rotate root subtree so root->mid aligns with mid_want.
    let cur_u = (pose.pos[mid] - p_r).normalize_or(dn);
    let want_u = (mid_want - p_r).normalize_or(dn);
    let q_root = safe_arc(cur_u, want_u);
    pose.rotate_subtree(root, q_root);

    // Rotate mid subtree so mid->end aligns with end_want.
    let cur_l = (pose.pos[end] - pose.pos[mid]).normalize_or(dn);
    let want_l = (end_want - pose.pos[mid]).normalize_or(dn);
    let q_mid = safe_arc(cur_l, want_l);
    pose.rotate_subtree(mid, q_mid);
}

/// Apply 2-bone foot-locking IK on San Francisco slopes & curbs.
/// `ground_fn(world_x, world_z)` returns exact surface height in world metres.
pub fn apply_foot_slope_ik(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    world_pos: Vec3,
    world_rot: Quat,
    scale: f32,
    ground_fn: impl Fn(f64, f64) -> f64,
) {
    let s = scale.max(0.5);
    let feet = [(J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE), (J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE)];
    let mut deltas = [0.0f32; 2];
    let mut weights = [0.0f32; 2];
    for (idx, &(_, _, foot, toe)) in feet.iter().enumerate() {
        let f_world = world_pos + world_rot * (pose.pos[foot] * s);
        let gy = ground_fn(f_world.x as f64, f_world.z as f64) as f32;
        let dy = ((gy - world_pos.y) / s).clamp(-0.42, 0.42);
        let bind_ankle_y = bind[foot][1];
        let lift = (pose.pos[foot].y - bind_ankle_y).max(0.0);
        // Strongly plant stance foot; smoothly release during swing phase.
        let w = 1.0 - smoothstep(0.025, 0.095, lift);
        deltas[idx] = dy;
        weights[idx] = w;
        let _ = toe;
    }
    if weights[0] < 1e-3 && weights[1] < 1e-3 {
        return;
    }
    // Lower pelvis to follow the lowest planted foot so downhill leg never overstretches.
    let drop = (deltas[0] * weights[0]).min(deltas[1] * weights[1]).min(0.0);
    if drop.abs() > 1e-4 {
        for p in &mut pose.pos {
            p.y += drop;
        }
    }
    for (idx, &(thigh, calf, foot, _toe)) in feet.iter().enumerate() {
        let w = weights[idx];
        if w < 1e-3 {
            continue;
        }
        let target_y = pose.pos[foot].y + (deltas[idx] * w - drop);
        let target = Vec3::new(pose.pos[foot].x, target_y, pose.pos[foot].z);
        // Knee bends forward (+Z in cooked frame).
        let knee_pole = (pose.dq[thigh] * Vec3::Z + Vec3::Z * 0.5).normalize_or(Vec3::Z);
        solve_two_bone_ik(pose, thigh, calf, foot, target, knee_pole);
    }
}

/// (`--people-alive`) `apply_foot_slope_ik`, then what a person does on a hill:
/// the soles lie along the paving (the two-bone solve alone turns them with the
/// shin, so a shoe stood on its heel or toe), and the trunk leans into a climb,
/// a little back going down, with the head kept level.
pub fn walk_on_slope(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    world_pos: Vec3,
    world_rot: Quat,
    scale: f32,
    ground_fn: impl Fn(f64, f64) -> f64,
) {
    let ahead = (world_rot * Vec3::Z * Vec3::new(1.0, 0.0, 1.0)).normalize_or(Vec3::Z);
    let grade = |at: Vec3, half: f32| {
        let (a, b) = (at + ahead * half, at - ahead * half);
        (((ground_fn(a.x.into(), a.z.into()) - ground_fn(b.x.into(), b.z.into())) as f32) / (2.0 * half)).clamp(-0.45, 0.45)
    };
    let soles = [J_L_FOOT, J_R_FOOT].map(|foot| {
        let lift = (pose.pos[foot].y - bind[foot][1]).max(0.0);
        (foot, 1.0 - smoothstep(0.025, 0.095, lift), pose.dq[foot])
    });
    apply_foot_slope_ik(pose, bind, world_pos, world_rot, scale, &ground_fn);
    for (foot, planted, before) in soles {
        let at = world_pos + world_rot * (pose.pos[foot] * scale.max(0.5));
        let pitch = grade(at, 0.12).atan() * planted;
        // Turning +x tips the toes down: a climb turns them up.
        let want = Quat::from_rotation_x(-pitch) * before;
        let turn = want * pose.dq[foot].inverse();
        pose.rotate_subtree(foot, turn.normalize());
    }
    let climb = grade(world_pos, 0.55).atan();
    let lean = (if climb > 0.0 { 0.55 * climb } else { 0.25 * climb }).clamp(-0.06, 0.14);
    pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(lean));
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.7 * lean));
}

/// Compute orthonormal `(fingers_dir, thumb_side_lat, palm_normal)` basis for left or right hand.
fn hand_local_basis(pose: &BipPose, right: bool) -> (Vec3, Vec3, Vec3) {
    let (hand, f1, f2, f4, sign) = if right {
        (J_R_HAND, J_R_FINGER1, J_R_FINGER2, J_R_FINGER4, 1.0f32)
    } else {
        (J_L_HAND, J_L_FINGER1, J_L_FINGER2, J_L_FINGER4, -1.0f32)
    };
    let f_dir = (pose.pos[f2] - pose.pos[hand]).normalize_or(Vec3::NEG_Y);
    let lat_raw = (pose.pos[f1] - pose.pos[f4]).normalize_or(Vec3::Z);
    let palm_n = (sign * lat_raw.cross(f_dir)).normalize_or(if right { Vec3::X } else { Vec3::NEG_X });
    let lat = (f_dir.cross(palm_n) * sign).normalize_or(lat_raw);
    (f_dir, lat, palm_n)
}

/// Orient the wrist (`J_L_HAND` / `J_R_HAND`) so fingers point along `want_fdir` and palm faces
/// `want_palm`, distributing 48% of longitudinal forearm pronation/supination twist onto the
/// forearm bone (`J_L_FARM` / `J_R_FARM`) so the wrist skin never candy-wrapper pinches.
pub(crate) fn orient_hand_frame(pose: &mut BipPose, right: bool, want_fdir: Vec3, want_palm: Vec3) {
    let (farm, hand) = if right { (J_R_FARM, J_R_HAND) } else { (J_L_FARM, J_L_HAND) };
    let tu = want_fdir.normalize_or(Vec3::Z);
    let tv_raw = want_palm - tu * want_palm.dot(tu);
    let tv = tv_raw.normalize_or(if right { Vec3::X } else { Vec3::NEG_X });
    let tw = tu.cross(tv).normalize_or(Vec3::Y);
    let m_tgt = Mat3::from_cols(tu, tv, tw);

    let rot_to_target = |p: &BipPose| -> Quat {
        let (cu, _cl, cv) = hand_local_basis(p, right);
        let cw = cu.cross(cv).normalize_or(Vec3::Y);
        let m_cur = Mat3::from_cols(cu, cv, cw);
        let q = Quat::from_mat3(&(m_tgt * m_cur.transpose()));
        if !q.is_finite() || q.length_squared() < 1e-8 {
            return Quat::IDENTITY;
        }
        let q = q.normalize();
        if q.w < 0.0 { -q } else { q }
    };

    // Split axial forearm roll (twist around elbow->wrist, keeping wrist position invariant).
    let q_total = rot_to_target(pose);
    let fa = (pose.pos[hand] - pose.pos[farm]).normalize_or(tu);
    let proj = fa * q_total.xyz().dot(fa);
    let twist_sq = proj.length_squared() + q_total.w * q_total.w;
    if twist_sq > 1e-6 {
        let mut q_twist = Quat::from_xyzw(proj.x, proj.y, proj.z, q_total.w).normalize();
        if q_twist.w < 0.0 {
            q_twist = -q_twist;
        }
        let q_forearm = Quat::IDENTITY.slerp(q_twist, 0.48).normalize();
        pose.rotate_subtree(farm, q_forearm);
    }

    // Apply remaining swing + residual wrist roll cleanly at the hand joint.
    let q_rem = rot_to_target(pose);
    pose.rotate_subtree(hand, q_rem);
}

/// Reset the 15 finger joints of left (`right=false`) or right (`right=true`) hand cleanly to
/// their bind-relative open hand pose under `pose.dq[hand]` (wiping out baked clip finger
/// splay/twist/hyper-extension).
pub(crate) fn reset_fingers_to_bind(pose: &mut BipPose, bind: Option<&[[f32; 3]]>, right: bool) {
    let base_idx = if right { J_R_FINGER0 } else { J_L_FINGER0 };
    let hand = if right { J_R_HAND } else { J_L_HAND };
    if let Some(b) = bind {
        if b.len() >= LIVE_POSE_JOINTS {
            let q_hand = pose.dq[hand];
            for k in base_idx..base_idx + 15 {
                pose.dq[k] = q_hand;
                if let Some(par) = JOINT_PARENT[k] {
                    let off = Vec3::from(b[k]) - Vec3::from(b[par]);
                    pose.pos[k] = pose.pos[par] + pose.dq[par] * off;
                }
            }
        }
    }
}

/// Normalize a relaxed free hand (`HeldPropKind::None` or non-prop free hand) so baked
/// standing/idle/talk clips NEVER twist hanging wrists backward, splay fingers into spider claws,
/// or freeze standing arms in stiff outstretched T-pose angles:
/// - Softly adducts stiff straight outstretched arms (`> 34°` lateral abduction with straight elbow)
///   back toward natural conversational relaxation.
/// - Clamps hanging wrist bend strictly (`<= 11°` from forearm axis, `<= 18°` when raised gesturing)
///   and rolls hanging palms inward toward thighs (48% forearm pronation + 52% wrist roll).
/// - Resets fingers cleanly, gently adducts outer fingers toward the middle finger, applies natural
///   anatomical resting cascade curl (`14°/20°/11°` -> `24°/31°/16°`), and drapes thumb softly.
pub fn normalize_relaxed_hand(pose: &mut BipPose, bind: &[[f32; 3]], right: bool) {
    let (uarm, farm, hand, base_idx, sign) = if right {
        (J_R_UARM, J_R_FARM, J_R_HAND, J_R_FINGER0, 1.0f32)
    } else {
        (J_L_UARM, J_L_FARM, J_L_HAND, J_L_FINGER0, -1.0f32)
    };

    // 0. Relax stiff laterally-outstretched or sideways-flung arms (e.g. wide shrug T-pose or
    //    awkward sideways elbow wing) while preserving genuine forward conversational gestures.
    let u_dir = (pose.pos[farm] - pose.pos[uarm]).normalize_or(Vec3::NEG_Y);
    let fa_dir0 = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
    let arm_dir = (pose.pos[hand] - pose.pos[uarm]).normalize_or(Vec3::NEG_Y);
    let out_abduct = u_dir.x * (-sign); // +X on left arm, -X on right arm
    let fa_out0 = fa_dir0.x * (-sign);
    let arm_out = arm_dir.x * (-sign);
    let arm_fwd = arm_dir.z;
    let straight_elbow = u_dir.dot(fa_dir0);
    let fwd_damp = 1.0 - smoothstep(0.18, 0.38, arm_fwd);
    let tpose_excess = if out_abduct > 0.50 && straight_elbow > 0.70 && u_dir.y < 0.20 {
        smoothstep(0.50, 0.78, out_abduct) * smoothstep(0.70, 0.88, straight_elbow) * fwd_damp
    } else {
        0.0
    };
    let wing_excess = if arm_out > 0.36 && arm_fwd < 0.38 && arm_dir.y < 0.15 {
        smoothstep(0.36, 0.70, arm_out) * fwd_damp
    } else {
        0.0
    };
    // Weight the sideways component in the original pose. A bent elbow can
    // point forward even when the whole arm is hanging out at the side.
    let taper = 1. - smoothstep(0.10, 0.35, fa_dir0.y);
    let lateral = smoothstep(0.45, 0.64, fa_out0) * taper;
    let ratio = fa_out0 / fa_dir0.z.max(0.05);
    let side = (1. - smoothstep(0.34, 0.58, fa_dir0.z)) * smoothstep(1.15, 1.45, ratio);
    let side_wing_excess = lateral * fwd_damp.max(side);
    let arm_excess = tpose_excess.max(wing_excess).max(side_wing_excess);
    if arm_excess > 1e-3 {
        // Keep the captured backward elbow on a low gesture. A shoulder
        // turn can otherwise throw the lower arm upward and out again.
        let shoulder = arm_excess * smoothstep(0.32, 0.60, out_abduct);
        let relaxed_u = Vec3::new(-sign * 0.21, -0.965, 0.14).normalize();
        let q_adduct = Quat::IDENTITY
            .slerp(Quat::from_rotation_arc(u_dir, relaxed_u), 0.65 * shoulder)
            .normalize();
        pose.rotate_subtree(uarm, q_adduct);

        let fa_post = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
        let fa_post_out = fa_post.x * (-sign);
        let settle = smoothstep(0.34, 0.61, fa_post_out);
        let lateral = 0.34;
        let forward = fa_post.z.clamp(-0.50, 0.55);
        let down = (1. - lateral * lateral - forward * forward).sqrt();
        let relaxed_fa = Vec3::new(-sign * lateral, -down, forward);
        let q_fa = Quat::IDENTITY
            .slerp(Quat::from_rotation_arc(fa_post, relaxed_fa), 0.88 * settle * arm_excess)
            .normalize();
        let bend_axis = Vec3::new(-1.0, 0.0, sign * 0.20).normalize();
        let bend = (14.0 * (1. - settle) * shoulder).to_radians();
        pose.rotate_subtree(farm, Quat::from_axis_angle(bend_axis, bend) * q_fa);
    }

    let fa_dir = (pose.pos[hand] - pose.pos[farm]).normalize_or(Vec3::NEG_Y);
    let (cur_f, _cur_l, cur_p) = hand_local_basis(pose, right);

    // 1. Align hanging wrists tightly along the forearm axis (`<= 4.5°` around gravity-softened
    //    forearm line when hanging, `<= 15°` when raised gesturing) and clamp outward lateral
    //    wrist deviation so hanging free hands NEVER flare outward past the forearm.
    let hang_w = smoothstep(-0.35, -0.72, fa_dir.y);
    let gravity_f = Vec3::new(sign * 0.04, -0.992, 0.12).normalize();
    let ref_f = fa_dir.lerp(gravity_f, 0.16 * hang_w).normalize_or(fa_dir);
    let max_bend_rad = (15.0 - 10.5 * hang_w).to_radians();
    let bend_ang = ref_f.dot(cur_f).clamp(-1.0, 1.0).acos();
    let mut want_f = if bend_ang > max_bend_rad && bend_ang > 1e-4 {
        let q = Quat::from_rotation_arc(ref_f, cur_f);
        let q_clamped = Quat::IDENTITY.slerp(q, max_bend_rad / bend_ang).normalize();
        (q_clamped * ref_f).normalize_or(ref_f)
    } else {
        cur_f
    };
    if hang_w > 0.20 {
        let max_out_x = (fa_dir.x * (-sign) - 0.015 * hang_w).max(-0.25);
        let cur_out_x = want_f.x * (-sign);
        if cur_out_x > max_out_x {
            want_f.x = max_out_x * (-sign);
            want_f = want_f.normalize_or(ref_f);
        }
    }

    // 2. When the arm hangs relaxed near the sides, roll palm smoothly inward toward the thigh
    //    via arc-slerp (singularity-free even when clip starts with palm facing outward).
    let natural_palm = Vec3::new(sign * 0.92, 0.0, -0.39).normalize();
    let want_p = if hang_w > 0.02 {
        let q_palm = Quat::IDENTITY
            .slerp(Quat::from_rotation_arc(cur_p, natural_palm), 0.92 * hang_w)
            .normalize();
        (q_palm * cur_p).normalize_or(natural_palm)
    } else {
        cur_p
    };
    if bend_ang > max_bend_rad || hang_w > 0.02 {
        orient_hand_frame(pose, right, want_f, want_p);
    }

    // 3. Reset fingers to bind-relative rest, gently adduct outer fingers, and apply natural
    //    physiological resting cascade curl (zero backward hyper-extension or claw splay).
    reset_fingers_to_bind(pose, Some(bind), right);
    let (f_dir, lat, palm_n) = hand_local_basis(pose, right);
    let flex_axis = f_dir.cross(palm_n).normalize_or(lat);

    let adduct_degs = [5.0f32, 0.5, -4.5, -8.0];
    let relax_degs: [[f32; 3]; 4] = [
        [14.0, 20.0, 11.0], // index
        [17.0, 23.0, 13.0], // middle
        [20.0, 27.0, 14.0], // ring
        [24.0, 31.0, 16.0], // pinky
    ];
    for f in 0..4 {
        let j0 = base_idx + (f + 1) * 3;
        let add_rad = (sign * adduct_degs[f]).to_radians();
        if add_rad.abs() > 1e-4 {
            pose.rotate_subtree(j0, Quat::from_axis_angle(palm_n, add_rad));
        }
        for seg in 0..3 {
            let j = j0 + seg;
            pose.rotate_subtree(j, Quat::from_axis_angle(flex_axis, relax_degs[f][seg].to_radians()));
        }
    }

    // Soft resting thumb drape tucked naturally forward-inward beside index finger.
    let t0 = base_idx;
    let t1 = base_idx + 1;
    let t2 = base_idx + 2;
    let t_dir = (pose.pos[t1] - pose.pos[t0]).normalize_or(f_dir);
    let want_t = (f_dir * 0.84 + palm_n * 0.42 + lat * 0.18).normalize_or(f_dir);
    let q_opp = Quat::IDENTITY.slerp(Quat::from_rotation_arc(t_dir, want_t), 0.45).normalize();
    pose.rotate_subtree(t0, q_opp);
    let t_dir1 = (pose.pos[t2] - pose.pos[t1]).normalize_or(f_dir);
    let t_axis = t_dir1.cross(palm_n).normalize_or(flex_axis);
    pose.rotate_subtree(t1, Quat::from_axis_angle(t_axis, 10.0f32.to_radians()));
    pose.rotate_subtree(t2, Quat::from_axis_angle(t_axis, 12.0f32.to_radians()));
}

/// Reset the 15 finger joints cleanly to their bind-relative open hand pose under `pose.dq[hand]`
/// (eliminating additive over-curl or twist from underlying idle clips), then apply natural
/// anatomical curl inward toward the palm plus dedicated inward thumb opposition.
pub(crate) fn apply_grip_fingers(pose: &mut BipPose, bind: Option<&[[f32; 3]]>, right: bool, amount: f32, cylindrical: bool) {
    let base_idx = if right { J_R_FINGER0 } else { J_L_FINGER0 };
    let sign = if right { 1.0f32 } else { -1.0f32 };
    reset_fingers_to_bind(pose, bind, right);

    let (f_dir, lat, palm_n) = hand_local_basis(pose, right);
    let flex_axis = f_dir.cross(palm_n).normalize_or(lat);
    let amount = amount.clamp(0.0, 1.0);

    // Gently adduct fingers slightly together, then curl cleanly inward toward `+palm_n`
    // (`[44°, 52°, 32°]` cylindrical cup/rim wrap vs `[46°, 58°, 36°]` bag/basket hook grip).
    let adduct_degs = [3.0f32, 0.0, -3.0, -5.5];
    let base_degs = if cylindrical {
        [44.0f32, 52.0, 32.0]
    } else {
        [46.0f32, 58.0, 36.0]
    };
    let grad = [0.95f32, 1.00, 1.05, 1.10];
    for f in 0..4 {
        let j0 = base_idx + (f + 1) * 3;
        let add_rad = (sign * adduct_degs[f] * amount).to_radians();
        if add_rad.abs() > 1e-4 {
            pose.rotate_subtree(j0, Quat::from_axis_angle(palm_n, add_rad));
        }
        let g = grad[f];
        for seg in 0..3 {
            let j = j0 + seg;
            pose.rotate_subtree(j, Quat::from_axis_angle(flex_axis, (base_degs[seg] * amount * g).to_radians()));
        }
    }

    // Thumb (finger 0): strong inward opposition gripping the opposite side of the cup sleeve / handle.
    let t0 = base_idx;
    let t1 = base_idx + 1;
    let t2 = base_idx + 2;
    let t_dir = (pose.pos[t1] - pose.pos[t0]).normalize_or(f_dir);
    let want_t = (f_dir * 0.42 + palm_n * 0.80 + lat * 0.18).normalize_or(f_dir);
    let q_opp = Quat::IDENTITY.slerp(Quat::from_rotation_arc(t_dir, want_t), 0.80 * amount).normalize();
    pose.rotate_subtree(t0, q_opp);
    let t_dir1 = (pose.pos[t2] - pose.pos[t1]).normalize_or(f_dir);
    let t_axis = t_dir1.cross(palm_n).normalize_or(flex_axis);
    pose.rotate_subtree(t1, Quat::from_axis_angle(t_axis, (24.0 * amount).to_radians()));
    pose.rotate_subtree(t2, Quat::from_axis_angle(t_axis, (28.0 * amount).to_radians()));
}

/// Apply procedural upper-body/arm grip layering for handheld props while walking or standing.
pub fn apply_prop_upper_body_layer(pose: &mut BipPose, prop: HeldPropKind, speed: f32) {
    apply_prop_upper_body_layer_with_bind(pose, None, prop, speed);
}

/// Apply procedural upper-body/arm grip layering with exact bind-pose finger reset and
/// anatomically oriented wrist/forearm pronation.
pub fn apply_prop_upper_body_layer_with_bind(pose: &mut BipPose, bind: Option<&[[f32; 3]]>, prop: HeldPropKind, speed: f32) {
    let pelvis_y = pose.pos[J_PELVIS].y;
    let chest = pose.pos[J_SPINE2];
    match prop {
        HeldPropKind::None => {}
        HeldPropKind::GroceryBag | HeldPropKind::Briefcase => {
            // Right arm hangs slightly outward carrying weighted bag/briefcase cleanly clear of thigh,
            // palm facing inward (+X) hooking the front-to-back top handle.
            let target = Vec3::new(-0.27, pelvis_y - 0.10, 0.05);
            solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, Vec3::new(-0.6, -0.2, -0.8));
            orient_hand_frame(pose, true, Vec3::new(0.04, -0.99, 0.08), Vec3::new(0.99, 0.0, -0.05));
            apply_grip_fingers(pose, bind, true, 0.92, false);
        }
        HeldPropKind::ShoppingBasket => {
            // Left arm carries basket cleanly beside left hip (handle aligned front-to-back along Z),
            // palm facing inward (-X) with curled fingers hooked directly underneath handle bar.
            let target = Vec3::new(0.29, pelvis_y - 0.04, 0.05);
            solve_two_bone_ik(pose, J_L_UARM, J_L_FARM, J_L_HAND, target, Vec3::new(0.55, -0.35, -0.8));
            orient_hand_frame(pose, false, Vec3::new(-0.04, -0.99, 0.08), Vec3::new(-0.99, 0.0, -0.06));
            apply_grip_fingers(pose, bind, false, 0.94, false);
        }
        HeldPropKind::ShoppingCart => {
            // Both hands forward gripping shopping cart handlebar at y ~ 0.96 m, slight forward push lean.
            let lean = if speed > 0.15 { 0.08 } else { 0.03 };
            pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(lean));
            let bar_y = (pelvis_y + 0.04).clamp(0.88, 1.02);
            solve_two_bone_ik(pose, J_L_UARM, J_L_FARM, J_L_HAND, Vec3::new(0.22, bar_y, 0.42), Vec3::new(0.45, -0.7, -0.5));
            solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, Vec3::new(-0.22, bar_y, 0.42), Vec3::new(-0.45, -0.7, -0.5));
            orient_hand_frame(pose, false, Vec3::new(0.0, -0.15, 0.99), Vec3::new(0.0, -0.99, -0.15));
            orient_hand_frame(pose, true, Vec3::new(0.0, -0.15, 0.99), Vec3::new(0.0, -0.99, -0.15));
            apply_grip_fingers(pose, bind, false, 0.92, true);
            apply_grip_fingers(pose, bind, true, 0.92, true);
        }
        HeldPropKind::CoffeeCup => {
            // Right forearm bent ~85 deg holding takeout cup upright in front of chest,
            // thumb/index edge UP (+Y), palm cradling cup inward (+X), fingers wrapped snugly around sleeve.
            let target = Vec3::new(-0.17, chest.y - 0.08, 0.28);
            solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, Vec3::new(-0.5, -0.75, -0.4));
            orient_hand_frame(pose, true, Vec3::new(0.42, 0.02, 0.91), Vec3::new(0.91, 0.0, -0.42));
            apply_grip_fingers(pose, bind, true, 1.0, true);
        }
        HeldPropKind::Phone => {
            // Hand held up near chest/chin looking at screen.
            let target = Vec3::new(-0.14, chest.y + 0.05, 0.30);
            solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, Vec3::new(-0.5, -0.75, -0.4));
            orient_hand_frame(pose, true, Vec3::new(0.65, 0.45, 0.61), Vec3::new(0.25, 0.65, -0.72));
            apply_grip_fingers(pose, bind, true, 0.62, true);
        }
        HeldPropKind::Umbrella => {
            // Right hand raised near shoulder height holding umbrella shaft vertically.
            let (target, elbow) = if crate::props::umbrella_hold() {
                // (`--umbrella-hold`) close before the shoulder, elbow down
                (Vec3::new(-0.12, chest.y + 0.02, 0.24), Vec3::new(-0.25, -1.0, -0.15))
            } else {
                (Vec3::new(-0.23, chest.y + 0.16, 0.22), Vec3::new(-0.6, -0.65, -0.35))
            };
            solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, elbow);
            orient_hand_frame(pose, true, Vec3::new(0.25, 0.0, 0.97), Vec3::new(0.97, 0.0, -0.25));
            apply_grip_fingers(pose, bind, true, 0.95, true);
        }
    }
}

/// Conservative vertical offset (m) from the seated driver's `seat_local.y` anchor to
/// the top of a tall adult's scalp/hair crown in `build_seated_driver_pose`.
pub const SEATED_CROWN_ABOVE_SEAT_M: f32 = 0.78;

/// Construct an anatomically grounded seated-driver pose on the 55-joint bind,
/// with hands gripping the steering wheel rim at 10-and-2 rotated by `steer_rad`.
pub fn build_seated_driver_pose(bind: &[[f32; 3]], steer_rad: f32, wheel_local: Vec3) -> BipPose {
    let mut pose = BipPose::bind(bind);
    // Shift pelvis down into the seat cushion bolster (`-0.14 m` below the GLB seat node
    // datum, slightly back into the seatback) so even tall 1.88 m adults clear every sedan,
    // SUV, coupe, and pickup roof cleanly with eyes centered behind the windshield.
    let pelvis_bind = Vec3::from(bind[J_PELVIS]);
    let target_pelvis = Vec3::new(0.0, -0.14, -0.05);
    let shift = target_pelvis - pelvis_bind;
    for p in &mut pose.pos {
        *p += shift;
    }

    // Recline torso comfortably (~18 deg automotive seatback recline) while keeping head level.
    pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(-0.18));
    pose.rotate_subtree(J_SPINE1, Quat::from_rotation_x(-0.14));
    pose.rotate_subtree(J_NECK, Quat::from_rotation_x(0.24)); // keep head level looking ahead!

    // Legs bent into cabin footwell: thighs forward, calves bent down toward pedals.
    let l_hip = pose.pos[J_L_THIGH];
    let r_hip = pose.pos[J_R_THIGH];
    let l_ankle = Vec3::new(l_hip.x + 0.05, l_hip.y - 0.34, l_hip.z + 0.54);
    let r_ankle = Vec3::new(r_hip.x - 0.04, r_hip.y - 0.32, r_hip.z + 0.56);
    solve_two_bone_ik(&mut pose, J_L_THIGH, J_L_CALF, J_L_FOOT, l_ankle, Vec3::new(0.15, 0.9, 0.4));
    solve_two_bone_ik(&mut pose, J_R_THIGH, J_R_CALF, J_R_FOOT, r_ankle, Vec3::new(-0.12, 0.9, 0.4));

    // Steering wheel 10-and-2 hand grip targets rotated by steering wheel angle (lock-to-lock ~3.2x road wheel angle).
    let wheel_rot = steer_rad * 3.2;
    let wheel_r = 0.175f32;
    let wheel_tilt = Quat::from_rotation_x(0.36); // wheel faces slightly up toward driver's chest
    let rim_pt = |base_ang: f32| -> Vec3 {
        let a = base_ang + wheel_rot;
        let local_rim = Vec3::new(a.cos() * wheel_r, a.sin() * wheel_r, 0.0);
        wheel_local + wheel_tilt * local_rim
    };
    let l_grip = rim_pt(std::f32::consts::PI - 0.45); // ~10 o'clock (+X left)
    let r_grip = rim_pt(0.45); // ~2 o'clock (-X right)
    solve_two_bone_ik(&mut pose, J_L_UARM, J_L_FARM, J_L_HAND, l_grip, Vec3::new(0.55, -0.65, -0.5));
    solve_two_bone_ik(&mut pose, J_R_UARM, J_R_FARM, J_R_HAND, r_grip, Vec3::new(-0.55, -0.65, -0.5));
    orient_hand_frame(&mut pose, false, Vec3::new(-0.25, 0.10, 0.96), Vec3::new(-0.92, -0.30, -0.24));
    orient_hand_frame(&mut pose, true, Vec3::new(0.25, 0.10, 0.96), Vec3::new(0.92, -0.30, -0.24));
    apply_grip_fingers(&mut pose, Some(bind), false, 0.90, true);
    apply_grip_fingers(&mut pose, Some(bind), true, 0.90, true);

    // Subtle head glance into turn.
    let turn_yaw = (steer_rad * 0.45).clamp(-0.35, 0.35);
    pose.rotate_subtree(J_NECK, Quat::from_rotation_y(turn_yaw * 0.35));
    pose.rotate_subtree(J_HEAD, Quat::from_rotation_y(turn_yaw * 0.65));
    pose
}

/// Ground-relative vertical lift (m) bringing `build_seated_driver_pose` from seat-datum
/// space (`pelvis.y = -0.14 m`) into standing ground-datum space (`pelvis.y = +0.54 m`,
/// `feet.y >= 0.15 m`, `head.y >= 1.10 m`) during `EnterCar` / `ExitCar` transfers.
pub const CAR_TRANSFER_SEAT_LIFT_M: f32 = 0.68;

/// Synchronized car-enter / car-exit pose aligned cleanly with vehicle door opening `progress` (0..1).
/// Blends standing -> reach-for-door -> roof-clearing duck (with arms naturally tucked beside torso) ->
/// seated driver (with steering-wheel hands arriving late once inside the cabin), and reverse for exit.
pub fn build_car_transfer_pose(
    stand: &BipPose,
    bind: &[[f32; 3]],
    entering: bool,
    progress: f32,
    wheel_local: Vec3,
) -> BipPose {
    let p = progress.clamp(0.0, 1.0);
    let mut seated_wheel = build_seated_driver_pose(bind, 0.0, wheel_local);
    for pos in &mut seated_wheel.pos {
        pos.y += CAR_TRANSFER_SEAT_LIFT_M;
    }
    // Keep arms naturally relaxed/tucked beside torso during step-in (avoiding horizontal
    // outstretched arms outside the door before the character is actually seated).
    let mut arms_full = [0.0f32; LIVE_POSE_JOINTS];
    for k in J_L_CLAV..=J_R_FINGER4 + 2 {
        arms_full[k] = 1.0;
    }
    let mut seated_tucked = seated_wheel.clone();
    seated_tucked.blend_masked(stand, bind, &arms_full, 0.0);

    let (seat_w, duck_w, reach_w, wheel_w) = if entering {
        let reach = (1.0 - smoothstep(0.16, 0.30, p)) * smoothstep(0.0, 0.12, p);
        let duck = smoothstep(0.20, 0.44, p) * (1.0 - smoothstep(0.64, 0.88, p));
        let seat = smoothstep(0.22, 0.74, p);
        let wheel = smoothstep(0.76, 0.96, p);
        (seat, duck, reach, wheel)
    } else {
        let wheel = 1.0 - smoothstep(0.04, 0.24, p);
        let reach = smoothstep(0.0, 0.12, p) * (1.0 - smoothstep(0.18, 0.30, p));
        let duck = smoothstep(0.18, 0.42, p) * (1.0 - smoothstep(0.66, 0.88, p));
        let seat = 1.0 - smoothstep(0.26, 0.78, p);
        (seat, duck, reach, wheel)
    };

    let mut pose = stand.clone();
    pose.blend_uniform(&seated_tucked, bind, seat_w);
    // Late blend of arms onto the 10-and-2 steering wheel rim once seated inside the cabin.
    if wheel_w > 1e-4 {
        let mut w_arms = [0.0f32; LIVE_POSE_JOINTS];
        for k in J_L_CLAV..=J_R_FINGER4 + 2 {
            w_arms[k] = wheel_w;
        }
        pose.blend_masked(&seated_wheel, bind, &w_arms, 0.0);
    }
    // Duck torso & head cleanly under the vehicle roof rail during entry/exit transition.
    if duck_w > 0.01 {
        pose.rotate_subtree(J_SPINE, Quat::from_rotation_x(0.34 * duck_w));
        pose.rotate_subtree(J_NECK, Quat::from_rotation_x(0.18 * duck_w));
    }
    // Reach right hand gently toward the driver door handle while opening the door.
    if reach_w > 0.01 {
        let handle_t = Vec3::new(-0.20, pose.pos[J_PELVIS].y + 0.02, 0.30);
        let cur = pose.pos[J_R_HAND];
        let tgt = cur.lerp(handle_t, reach_w * 0.70);
        solve_two_bone_ik(&mut pose, J_R_UARM, J_R_FARM, J_R_HAND, tgt, Vec3::new(-0.5, -0.6, -0.5));
        apply_grip_fingers(&mut pose, Some(bind), true, 0.70 * reach_w, false);
    }
    pose
}

// ------------------------------------------------------------------ 64-Slot LivePosePool

/// Persistent per-NPC animation/facial/IK state held inside `LivePosePool`.
#[derive(Clone, Debug)]
struct LiveSlotState {
    portrait_model: Option<u32>,
    tread: Option<Box<actor_retarget::Footing>>,
    standing: f32,
    carry: Option<Box<carry::Transition>>,
    last_pose: BipPose,
    blend_from: BipPose,
    blend_elapsed: f32,
    blend_duration: f32,
    last_state_key: u64,
    head_yaw: f32,
    head_pitch: f32,
    head_initialized: bool,
    facial: FacialController,
    last_face: Option<cadence::Sample>,
    prev_world_pos: Vec3,
    prev_yaw: f32,
    hair_inertia: Vec3,
    last_time: f64,
    live_motion: Option<Box<crate::npc_live_motion::LiveMotionState>>,
}

/// Request for evaluating one near-field person (Player or NPC — identical pipeline!) inside `LivePosePool`.
#[derive(Clone, Copy, Debug)]
pub struct LiveHeroRequest<'a> {
    pub citizen_key: u64,
    pub agent_index: u32,
    pub agent: &'a GpuAgent,
    pub rich: Option<&'a NpcRichState>,
    pub region_origin: [f64; 2],
    pub dist_to_cam: f32,
    pub seated_wheel_local: Option<Vec3>,
    pub seated_steer_rad: f32,
    pub ev100: f32,
    pub cold_fog: f32,
    pub rain_wetness: f32,
    pub wind_world: Vec3,
    /// Emit `.eohair` GPU 3D strand instances when `Library::strand_grooms` is loaded (`--strand-hair`).
    pub emit_strands: bool,
    /// (`--hero-locomotion`) Optional pre-evaluated 55-joint locomotion pose (already
    /// motion-matched, inertialized, warped, spine-banked, and world-foot-locked).
    pub pose_override: Option<&'a BipPose>,
}

// Resolve only for contact. Fabricating a rich state would change the
// original clip, gaze and grip IK before the hand socket has been sampled.
fn occupied_prop(
    agent: u32,
    rich: Option<&NpcRichState>,
    attached: Option<(usize, HeldPropKind)>,
) -> HeldPropKind {
    attached.filter(|p| p.0 == agent as usize)
        .map(|p| p.1)
        .or_else(|| rich.map(|r| r.held_prop))
        .unwrap_or(HeldPropKind::None)
}

/// Output of evaluating one live hero slot (including post-IK hand sockets for props).
#[derive(Clone, Debug)]
pub struct EvaluatedHero {
    pub instance: HeroInstanceData,
    pub facial: FacialOutput,
    pub left_hand: HandSocketWorld,
    pub right_hand: HandSocketWorld,
    pub(crate) carry_origin: Option<crate::props::GripContact>,
    pub pelvis_world: Vec3,
}

impl EvaluatedHero {
    /// Both post-IK hands, for a prop held in them (`props::emit_handheld_prop`).
    pub fn live_hands(&self) -> crate::props::LiveHands {
        crate::props::LiveHands { left: self.left_hand, right: self.right_hand }
    }
}

/// (`--npc-live-motion` / `--npc-voice`) Per-citizen live audio viseme, conversational
/// gesture/listener cues, and physiological overrides flowing from `eo-app` / `eo-audio`
/// through `Feeder` -> `LivePosePool` -> `HeroFrameOutput` -> `eo-render`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LiveCitizenSpeechCue {
    /// Audio-synchronized (or text-timeline) 15-viseme + prosody frame.
    pub speech_viseme: Option<SpeechVisemeInput>,
    /// Active listener engagement `[0, 1]` (head-nods, micro-torso lean, eye contact).
    pub listening_engagement: f32,
    /// Explicit active-listener nod pulse `[0, 1]`.
    pub listening_nod: f32,
    /// Optional world-space conversation partner position `[x, y, z]`.
    pub conversation_partner_world: Option<[f32; 3]>,
    /// Optional per-citizen rain wetness override `[0, 1]` (`None` = use `FeedContext::rain_wetness`).
    pub rain_wetness_override: Option<f32>,
    /// Optional per-citizen exertion / sweat sheen drive `[0, 1]`.
    pub sweat_exertion: f32,
}

#[derive(Default)]
struct FootwearCache {
    source: Option<(crate::library::LiveMeshSpans, usize, usize)>,
    models: HashMap<u32, Option<actor_retarget::ActorRest>>,
}

impl FootwearCache {
    fn get(&mut self, lib: &Library, model: u32, bind: &[[f32; 3]]) -> Option<&actor_retarget::ActorRest> {
        let spans = &lib.meta.live_mesh_spans;
        let vertices = lib.vertices.as_ptr() as usize;
        let skeleton = bind.as_ptr() as usize;
        if !self.source.as_ref().is_some_and(|(old, v, b)| {
            old.same_source(spans) && *v == vertices && *b == skeleton
        }) {
            self.models.clear();
            self.source = Some((spans.clone(), vertices, skeleton));
        }
        self.models.entry(model).or_insert_with(|| {
            let id = lib.models.get(model as usize)?.meshes[0];
            let mesh = lib.meshes.get(id as usize)?;
            let start = mesh.base_vertex as usize;
            let count = lib.live_vertex_count(id, mesh) as usize;
            let vertices = lib.vertices.get(start..start + count)?;
            actor_retarget::ActorRest::with_footwear(bind, vertices)
        }).as_ref()
    }
}

/// 64-slot near-field dynamic pose & facial animation pool.
#[derive(Default)]
pub struct LivePosePool {
    states: HashMap<u64, LiveSlotState>,
    live_cues: HashMap<u64, LiveCitizenSpeechCue>,
    action_cues: HashMap<u64, crate::npc_live_motion::ActionChoreography>,
    interrupted_portraits: HashSet<u32>,
    shoes: FootwearCache,
    pub max_slots: usize,
    /// (`--struck-joints`) The agents that get a slot before anyone nearer: only a live pose shows
    /// that they fell.
    pub first: Vec<u32>,
}

impl LivePosePool {
    pub fn new(max_slots: usize) -> Self {
        Self {
            states: HashMap::new(),
            live_cues: HashMap::new(),
            action_cues: HashMap::new(),
            interrupted_portraits: HashSet::new(),
            shoes: FootwearCache::default(),
            max_slots: max_slots.clamp(1, HERO_MAX_SLOTS),
            first: Vec::new(),
        }
    }

    /// (`--npc-live-motion` / `--npc-voice`) Replace per-citizen live speech/physiological cues
    /// keyed by `citizen_key` or `citizen_id`. Ignored when `npc_live_motion::enabled()` is false.
    pub fn set_live_cues(&mut self, cues: HashMap<u64, LiveCitizenSpeechCue>) {
        self.live_cues = cues;
    }

    /// (`--npc-live-motion` / `--npc-voice`) Update a single citizen's audio-synchronized viseme frame.
    pub fn set_speech_viseme(&mut self, citizen_key: u64, viseme: SpeechVisemeInput) {
        self.live_cues.entry(citizen_key).or_default().speech_viseme = Some(viseme);
    }

    /// Clear all per-citizen live speech/physiological cues.
    pub fn clear_live_cues(&mut self) {
        self.live_cues.clear();
    }

    /// (`--npc-live-motion`) Replace per-citizen physical action choreographies keyed by
    /// `citizen_key` or `citizen_id`. Strictly ignored when `npc_live_motion::enabled()` is false.
    pub fn set_action_choreographies(&mut self, actions: HashMap<u64, crate::npc_live_motion::ActionChoreography>) {
        self.action_cues = actions;
    }

    /// (`--npc-live-motion`) Update a single citizen's active physical action choreography.
    /// Strictly ignored when `npc_live_motion::enabled()` is false.
    pub fn set_action_choreography(&mut self, citizen_key: u64, action: crate::npc_live_motion::ActionChoreography) {
        if action.is_active() {
            self.action_cues.insert(citizen_key, action);
        } else {
            self.action_cues.remove(&citizen_key);
        }
    }

    /// Clear all per-citizen physical action choreographies.
    pub fn clear_action_choreographies(&mut self) {
        self.action_cues.clear();
    }

    pub(crate) fn interrupt_portrait(&mut self, model: u32) {
        self.interrupted_portraits.insert(model);
    }

    /// Remove stale slot states not seen for > 4 s.
    pub fn prune(&mut self, now: f64) {
        if self.states.len() > HERO_MAX_SLOTS * 4 {
            self.states.retain(|_, s| now - s.last_time < 4.0);
        }
    }

    /// (`--npc-live-motion`) Return the last biomechanical pose telemetry recorded for `citizen_key`, if any.
    pub fn last_live_motion_telemetry(&self, citizen_key: u64) -> Option<crate::npc_live_motion::NpcPoseTelemetry> {
        self.states
            .get(&citizen_key)
            .and_then(|s| s.live_motion.as_deref())
            .map(|lm| lm.last_telemetry())
    }

    /// Evaluate up to `self.max_slots` nearest hero requests, filling `HeroFrameOutput`
    /// and returning per-hero hand sockets for handheld prop attachment.
    pub fn evaluate<F>(
        &mut self,
        lib: &Library,
        requests: &[LiveHeroRequest<'_>],
        time: f64,
        ground_fn: F,
    ) -> (HeroFrameOutput, Vec<EvaluatedHero>)
    where
        F: Fn(f64, f64) -> f64,
    {
        self.evaluate_with_attachment(lib, requests, time, &[], LIVE_POSE_RADIUS_M, ground_fn)
    }

    pub(crate) fn evaluate_with_attachment<F>(
        &mut self,
        lib: &Library,
        requests: &[LiveHeroRequest<'_>],
        time: f64,
        attached: &[(usize, HeldPropKind, usize)],
        live_radius: f32,
        ground_fn: F,
    ) -> (HeroFrameOutput, Vec<EvaluatedHero>)
    where
        F: Fn(f64, f64) -> f64,
    {
        self.evaluate_with_feed(lib, requests, time, attached, live_radius, None, ground_fn)
    }

    pub(crate) fn evaluate_with_feed<F>(
        &mut self,
        lib: &Library,
        requests: &[LiveHeroRequest<'_>],
        time: f64,
        attached: &[(usize, HeldPropKind, usize)],
        live_radius: f32,
        speech: Option<&HashMap<u32, LiveCitizenSpeechCue>>,
        ground_fn: F,
    ) -> (HeroFrameOutput, Vec<EvaluatedHero>)
    where
        F: Fn(f64, f64) -> f64,
    {
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_by(|&a, &b| requests[a].dist_to_cam.total_cmp(&requests[b].dist_to_cam));
        let cast = lib.meta.metahuman_actor.as_ref();
        // Keep the existing singleton reservation. A larger cast shares
        // the remaining slots after struck walkers, with the primary
        // subject first and the other actors nearest first.
        if let Some(cast) = cast.filter(|c| c.models.len() > 1) {
            order.sort_by_key(|&i| {
                let req = &requests[i];
                if self.first.contains(&req.agent_index) {
                    0
                } else if cast.models.first() == Some(&req.agent.model) {
                    1
                } else if cast.models.contains(&req.agent.model) {
                    2
                } else {
                    3
                }
            });
        } else {
            if !self.first.is_empty() {
                order.sort_by_key(|&i| !self.first.contains(&requests[i].agent_index));
            }
            if let Some(model) = cast.and_then(|c| c.models.first().copied())
                && let Some(i) = order.iter().position(|&i| requests[i].agent.model == model)
            {
                order[..=i].rotate_right(1);
            }
        }
        let cap = self.max_slots.min(HERO_MAX_SLOTS);
        let first_excluded = order.get(cap).map(|&i| requests[i].dist_to_cam);
        order.truncate(cap);

        let mut out = HeroFrameOutput::default();
        let mut evaluated = Vec::with_capacity(order.len());
        let mut dyn_vb_offset = 0u32;

        let grip_enabled = lib.meta.carry_grip.iter().any(|&p| p);
        for &req_i in &order {
            let req = &requests[req_i];
            let Some(m) = lib.models.get(req.agent.model as usize) else { continue };
            if m.class != CLASS_PERSON {
                continue;
            }
            let Some(mesh) = lib.meshes.get(m.meshes[0] as usize) else { continue };
            let rest = actor_rest(lib, req.agent.model);
            let Some(bind) = live_bind(lib, req.agent.model) else {
                continue;
            };

            let world_pos = Vec3::from(req.agent.pos);
            let world_rot = Quat::from_array(req.agent.rot).normalize();
            let scale = req.agent.scale.max(0.5);

            // 1. Base pose from baked tables, seated driver, or car transfer.
            let is_seated = req.seated_wheel_local.is_some()
                || req.rich.is_some_and(|r| r.car_access == CarAccessPhase::Driving || r.activity_hint == NpcActivityHint::SeatedDriver);
            let car_transfer = req.rich.and_then(|r| match r.car_access {
                CarAccessPhase::EnterCar => Some((true, r.car_access_progress)),
                CarAccessPhase::ExitCar => Some((false, r.car_access_progress)),
                _ => None,
            });
            let wheel_local = req.seated_wheel_local.unwrap_or(Vec3::new(0.0, 0.56, 0.31));

            let walker = req.pose_override.is_none() && !is_seated && car_transfer.is_none();
            let index = req.agent_index as usize;
            let attached = if walker && (rest.is_some() || grip_enabled) {
                attached.binary_search_by_key(&index, |a| a.0).ok().map(|k| (index, attached[k].1))
            } else {
                None
            };
            let carry = attached.map(|a| a.1).filter(|&kind| {
                req.agent.flags & crate::AGENT_PLAYER == 0
                    && crate::props::prop_slot(kind).is_some_and(|i| lib.meta.carry_grip[i])
            });
            let live_motion_on = crate::npc_live_motion::enabled() && req.pose_override.is_none();
            let portrait_model = cast.filter(|c| c.models.contains(&req.agent.model)).map(|_| req.agent.model);
            let portrait = portrait_model.is_some();
            let fitted_portrait = portrait && walker && rest.is_some()
                && cast.is_some_and(|c| c.portrait_mesh_for(req.agent.model).is_some());
            let free = fitted_portrait && carry.is_none()
                && occupied_prop(req.agent_index, req.rich, attached) == HeldPropKind::None;
            let action_cue = if live_motion_on {
                let explicit = if !self.action_cues.is_empty() {
                    self.action_cues
                        .get(&req.citizen_key)
                        .copied()
                        .or_else(|| {
                            req.rich
                                .filter(|r| r.citizen_id != eo_sim::output::ID_NONE)
                                .and_then(|r| self.action_cues.get(&u64::from(r.citizen_id)).copied())
                        })
                        .filter(|a| a.is_active())
                } else {
                    None
                };
                explicit.unwrap_or_else(|| {
                    req.rich.map_or(crate::npc_live_motion::ActionChoreography::None, |r| {
                        action_choreography_from_behavior(&r.behavior, world_rot, time)
                    })
                })
            } else {
                crate::npc_live_motion::ActionChoreography::None
            };
            let walk = req.agent.speed < 2.6 && !action_cue.is_active();
            // A fitted actor owns its measured rest. Residents on the shared
            // bind can measure the imported footwear once per mesh instead.
            let shared_bind = live_motion_on && walker && walk && rest.is_none()
                && mesh.pad[0] == lib.meta.reference_palette
                && req.agent.flags & crate::AGENT_PLAYER == 0
                && lib.meta.people_models.contains(&req.agent.model)
                && lib.meta.motion.group_bind.len() == 1
                && (lib.meta.motion.styled()
                    || occupied_prop(req.agent_index, req.rich, attached) == HeldPropKind::None);
            // Measure the active model's shoe once, including missing soles.
            let shoes = if shared_bind {
                self.shoes.get(lib, req.agent.model, bind)
            } else {
                None
            };
            let measured_tread = rest.is_some_and(actor_retarget::ActorRest::is_authored);
            let has_walk = if req.agent.clip < 4 && req.agent.steer >= 1. {
                req.agent.steer > 1.
            } else {
                req.agent.speed > 0.15
            };
            let motion = &lib.meta.motion;
            let walk_frame = (motion.styled() && has_walk)
                .then(|| (fract_f32(req.agent.anim) * lib.meta.clip_frames[0] as f32) as usize);
            // Follow the sampled gait. The player blends a jog into a
            // walk below running speed and still needs a measured sole.
            let run_tread = live_motion_on && walker && measured_tread
                && !action_cue.is_active()
                && walk_frame.is_some_and(|frame| {
                    let style = frame / (motion.walk_frames as usize + 1);
                    motion.styles.get(style).is_some_and(|s| s.kind.is_run())
                });
            let level_tread = run_tread || !measured_tread
                || walk_frame.is_none_or(|frame| actor_retarget::level_tread(motion, frame));
            // Carry controls the upper body. Keep the fitted sole anchored
            // when the same walk gains or loses a held prop.
            let track_tread = run_tread
                || (walk && level_tread && (free || (walker && measured_tread) || shoes.is_some()));
            let forward = world_rot * Vec3::Z;
            let yaw = forward.x.atan2(forward.z);
            // Choose the step length before sampling, using the last valid
            // support only. A cut, a turn or a new actor starts on the input phase.
            let previous = self.states.get_mut(&req.citizen_key).filter(|state|
                track_tread && state.portrait_model == portrait_model
                    && (0.0..=0.1).contains(&(time - state.last_time))
                    && world_pos.distance_squared(state.prev_world_pos) <= (0.3 * scale).powi(2)
                    && (yaw - state.prev_yaw).cos() >= 0.35f32.cos()
                    && !(portrait && self.interrupted_portraits.contains(&req.agent.model))
            );
            let (mut tread, travel) = previous.map_or((None, Vec3::ZERO), |state| {
                (state.tread.take(), world_pos - state.prev_world_pos)
            });
            let mut gait = *req.agent;
            if live_motion_on && track_tread && !lib.meta.motion.styled() {
                gait.anim = tread.get_or_insert_with(Default::default).cadence(req.agent, bind, travel);
            }
            let req = &LiveHeroRequest { agent: &gait, ..*req };
            let idle = matches!(req.agent.clip, crate::CLIP_IDLE | crate::CLIP_TALK);
            let relaxed = free && idle && req.agent.speed < 0.15;
            let mut baked = None;
            let mut pose = if let Some(ov) = req.pose_override {
                ov.clone()
            } else if is_seated {
                build_seated_driver_pose(bind, req.seated_steer_rad, wheel_local)
            } else {
                let mut base = sample_agent_base_pose(lib, req.agent, bind).unwrap_or_else(|| BipPose::bind(bind));
                if carry.is_some() {
                    baked = Some(carry::Arm::read(&base));
                }
                if let Some((entering, prog)) = car_transfer {
                    base = build_car_transfer_pose(&base, bind, entering, prog, wheel_local);
                } else {
                    // Upper-body / arm layering when carrying a prop or pushing a cart.
                    let held = carry.unwrap_or_else(|| req.rich.map_or(HeldPropKind::None, |r| r.held_prop));
                    if held != HeldPropKind::None && carry.is_none() {
                        // Layer baked prop standing clip if available, then refine hand grip with IK.
                        if req.agent.speed > 0.15 {
                            let stand_prop = sample_baked_slot(lib, mesh.pad[0] as usize, mesh.pad[1] as usize, req.agent.clip as usize, req.agent.clip_phase, bind);
                            let mask = match held {
                                HeldPropKind::ShoppingCart => mask_upper_body(),
                                HeldPropKind::ShoppingBasket => mask_left_arm(),
                                _ => mask_right_arm(),
                            };
                            let toes = [base.pos[J_L_TOE], base.pos[J_R_TOE]];
                            base.blend_masked(&stand_prop, bind, &mask, 0.0);
                            if rest.is_some() {
                                [base.pos[J_L_TOE], base.pos[J_R_TOE]] = toes;
                            }
                        }
                        // When `--npc-live-motion` is enabled, `step_npc_pose` owns staged umbrella deploy
                        // and outward-cleared pendulum carry for grocery bags & briefcases.
                        let lm_owns_prop = live_motion_on
                            && matches!(held, HeldPropKind::Umbrella | HeldPropKind::GroceryBag | HeldPropKind::Briefcase);
                        if !lm_owns_prop {
                            apply_prop_upper_body_layer_with_bind(&mut base, Some(bind), held, req.agent.speed);
                        }
                    }
                    // Normalize every free hand (both hands when `HeldPropKind::None`, or the free hand
                    // opposite a single-handed prop) so the baked clips never splay fingers like claws
                    // or twist hanging wrists backward.
                    // A retargeted hand carries its own measured finger axes
                    // and free-arm clearance through the clip.
                    match held {
                        _ if rest.is_some() => {}
                        HeldPropKind::None => {
                            normalize_relaxed_hand(&mut base, bind, false);
                            normalize_relaxed_hand(&mut base, bind, true);
                        }
                        HeldPropKind::ShoppingBasket => {
                            normalize_relaxed_hand(&mut base, bind, true);
                        }
                        HeldPropKind::ShoppingCart => {}
                        _ => {
                            normalize_relaxed_hand(&mut base, bind, false);
                        }
                    }
                    // Foot-locking 2-bone IK on SF slopes & curbs (skip inside flat interiors with explicit interior_y).
                    // When `--npc-live-motion` is enabled, `npc_live_motion::step_npc_pose` owns world-space foot-locking.
                    let flat_interior = req.rich.is_some_and(|r| r.interior_y.is_finite());
                    if rest.is_none() && !flat_interior && !live_motion_on {
                        if crate::alive::on() {
                            walk_on_slope(&mut base, bind, world_pos, world_rot, scale, &ground_fn);
                        } else {
                            apply_foot_slope_ik(&mut base, bind, world_pos, world_rot, scale, &ground_fn);
                        }
                    }
                }
                base
            };

            let shift = relaxed.then(|| posture::support(time, req.citizen_key));
            if let Some(shift) = shift {
                posture::upper(&mut pose, shift);
                if !live_motion_on {
                    posture::relax_hands(&mut pose, shift, [0.; 2]);
                }
            } else if free && has_walk && !action_cue.is_active() && req.agent.speed > 0.15
                && walk_frame.is_none_or(|frame| {
                    actor_retarget::free_swing(motion, frame / (motion.walk_frames as usize + 1))
                })
            {
                let weight = smoothstep(0.15, 0.60, req.agent.speed);
                posture::swing(&mut pose, weight);
            }
            // 2. Smooth clip/activity crossfading per persistent citizen key.
            let state_key = {
                let social = req.rich.map_or(0u64, |r| r.social_state as u64);
                let act = req.rich.map_or(0u64, |r| r.activity_hint as u64);
                let car = req.rich.map_or(0u64, |r| r.car_access as u64);
                let moving = (req.agent.speed > 0.25) as u64;
                ((req.agent.clip as u64) & 0xf) | (social << 4) | (act << 10) | (car << 16) | (moving << 22) | ((relaxed as u64) << 23)
            };
            // Honour the same expiry as prune even for small pools.
            if self.states.get(&req.citizen_key).is_some_and(|s| s.portrait_model != portrait_model
                || portrait && !(0.0..4.0).contains(&(time - s.last_time))) {
                self.states.remove(&req.citizen_key);
            }
            let is_new_slot = !self.states.contains_key(&req.citizen_key);
            let slot_state = self.states.entry(req.citizen_key).or_insert_with(|| LiveSlotState {
                portrait_model,
                tread: None,
                standing: f32::from(relaxed),
                carry: None,
                last_pose: pose.clone(),
                blend_from: pose.clone(),
                blend_elapsed: 1.0,
                blend_duration: 0.24,
                last_state_key: state_key,
                head_yaw: 0.0,
                head_pitch: 0.0,
                head_initialized: false,
                facial: FacialController::default(),
                last_face: None,
                prev_world_pos: world_pos,
                prev_yaw: yaw,
                hair_inertia: Vec3::ZERO,
                last_time: time,
                live_motion: None,
            });
            let elapsed = time - slot_state.last_time;
            if portrait {
                // Match the feed's 0.5 s reappearance boundary even when
                // mailbox coalescing skipped every intervening frame.
                if self.interrupted_portraits.remove(&req.agent.model) || elapsed > 0.5 {
                    slot_state.prev_world_pos = world_pos;
                    slot_state.prev_yaw = yaw;
                    slot_state.hair_inertia = Vec3::ZERO;
                    slot_state.tread = None;
                }
                if elapsed > 0.5 {
                    slot_state.blend_elapsed = slot_state.blend_duration;
                    slot_state.last_state_key = state_key;
                }
            }
            slot_state.tread = tread;
            let dt = elapsed.clamp(1e-4, 0.1) as f32;
            let live_cue = if !live_motion_on {
                None
            } else if let Some(speech) = speech {
                speech.get(&req.agent_index).copied()
            } else {
                self.live_cues.get(&req.citizen_key).copied().or_else(|| {
                    req.rich
                        .filter(|r| r.citizen_id != eo_sim::output::ID_NONE)
                        .and_then(|r| self.live_cues.get(&u64::from(r.citizen_id)).copied())
                })
            };
            let mut live_telemetry: Option<crate::npc_live_motion::NpcPoseTelemetry> = None;
            let mut live_target = None;
            let mut action_facial = crate::npc_live_motion::ActionFacialDrives::default();
            if live_motion_on {
                let lm_dt = if is_new_slot { 1.0 / 60.0 } else { dt };
                let flat_interior = req.rich.is_some_and(|r| r.interior_y.is_finite());
                let lm_state = slot_state
                    .live_motion
                    .get_or_insert_with(|| Box::new(crate::npc_live_motion::LiveMotionState::new(req.citizen_key)));
                let sv_opt = live_cue.and_then(|c| c.speech_viseme);
                let beh_opt = req.rich.map(|r| r.behavior);
                let beh_partner = beh_opt.and_then(|b| {
                    b.conversation_partner_pos
                        .iter()
                        .all(|v| v.is_finite())
                        .then(|| {
                            Vec3::new(
                                b.conversation_partner_pos[0] as f32,
                                b.conversation_partner_pos[1] as f32,
                                b.conversation_partner_pos[2] as f32,
                            )
                        })
                });
                let beh_listen_nod = beh_opt.map_or(0.0, |b| b.listening_nod.clamp(0.0, 1.0));
                let beh_listen_eng = beh_opt.map_or(0.0, |b| {
                    if b.listening_nod > 0.02 || (!b.is_speaking && beh_partner.is_some()) {
                        0.88
                    } else {
                        0.0
                    }
                });
                let lm_inp = crate::npc_live_motion::LiveMotionInput {
                    citizen_key: req.citizen_key,
                    world_pos,
                    world_rot,
                    scale,
                    speed: req.agent.speed,
                    gait_phase: req.agent.anim,
                    time,
                    dt: lm_dt,
                    region_origin: req.region_origin,
                    state_key,
                    rich: req.rich,
                    is_seated,
                    in_car_transfer: car_transfer.is_some(),
                    flat_interior,
                    speaking_emphasis: sv_opt
                        .filter(|s| s.is_speaking)
                        .map_or(0.0, |s| s.stress_beat)
                        .max(beh_opt.map_or(0.0, |b| b.speaking_emphasis.clamp(0.0, 1.0))),
                    speaking_energy: sv_opt
                        .filter(|s| s.is_speaking)
                        .map_or(0.0, |s| s.vocal_energy)
                        .max(beh_opt.map_or(0.0, |b| if b.is_speaking { 0.72 } else { 0.0 })),
                    listening_engagement: live_cue.map_or(0.0, |c| c.listening_engagement).max(beh_listen_eng),
                    listening_nod: live_cue.map_or(0.0, |c| c.listening_nod).max(beh_listen_nod),
                    conversation_partner_world: live_cue
                        .and_then(|c| c.conversation_partner_world)
                        .map(Vec3::from_array)
                        .or(beh_partner),
                    personality_sociability: Some(derive_personality_sociability(req.citizen_key, req.rich)),
                    action: action_cue,
                };
                use crate::npc_live_motion::MotionProfile;
                let profile = if fitted_portrait {
                    if let Some(shift) = shift {
                        MotionProfile::RestingPortrait(shift)
                    } else if free && has_walk && walk && !is_seated && car_transfer.is_none() {
                        MotionProfile::WalkingPortrait
                    } else {
                        MotionProfile::FittedPortrait
                    }
                } else {
                    MotionProfile::Standard
                };
                let (mut live_pose, tel, target) = crate::npc_live_motion::step_profiled_pose(
                    lm_state, &pose, bind, &lm_inp, &ground_fn, profile, track_tread,
                );
                live_target = target;
                // The tread solver needs the authored heel roll and toe lift.
                // It owns the lower body, including the first reach correction.
                if track_tread {
                    for foot in [J_L_FOOT, J_R_FOOT] {
                        for j in [foot, foot + 1] {
                            live_pose.pos[j] = pose.pos[j];
                            live_pose.dq[j] = pose.dq[j];
                        }
                    }
                }
                pose = live_pose;
                live_telemetry = Some(tel);
                action_facial = lm_state.last_action_facial_drives();
                slot_state.blend_elapsed = slot_state.blend_duration;
                slot_state.last_state_key = state_key;
            } else if req.pose_override.is_none() {
                if slot_state.last_state_key != state_key {
                    slot_state.blend_from = slot_state.last_pose.clone();
                    slot_state.blend_elapsed = 0.0;
                    slot_state.blend_duration = if is_seated || car_transfer.is_some() { 0.18 } else { 0.24 };
                    slot_state.last_state_key = state_key;
                }
                if slot_state.blend_elapsed < slot_state.blend_duration {
                    slot_state.blend_elapsed += dt;
                    let u = (slot_state.blend_elapsed / slot_state.blend_duration).clamp(0.0, 1.0);
                    let w = u * u * (3.0 - 2.0 * u);
                    let mut blended = slot_state.blend_from.clone();
                    blend_sample(&mut blended, &pose, w, bind, rest);
                    pose = blended;
                }
            } else {
                slot_state.blend_elapsed = slot_state.blend_duration;
                slot_state.last_state_key = state_key;
            }
            slot_state.last_pose = pose.clone();

            let goal = f32::from(relaxed);
            if elapsed > 0.5 || !walker {
                slot_state.standing = goal;
            } else if slot_state.standing != goal {
                let step = dt / slot_state.blend_duration;
                slot_state.standing += (goal - slot_state.standing).clamp(-step, step);
            }

            let tracks = track_tread.then(|| {
                let track = slot_state.tread.get_or_insert_with(Default::default);
                // Shared-bind walkers step when the heading changes.
                let standing = idle && req.agent.speed < 0.05;
                if shoes.is_some() {
                    track.shared_bind_turn(yaw, dt, standing);
                } else {
                    track.turn(yaw, dt, standing && (free || measured_tread));
                }
                if !lib.meta.motion.styled() {
                    track.stride(&mut pose, req.agent, yaw, slot_state.prev_yaw, world_pos - slot_state.prev_world_pos, dt);
                } else if run_tread {
                    track.sampled_run(req.agent.speed / scale);
                } else {
                    track.sampled_walk(&pose, req.agent.speed / scale);
                }
                if live_motion_on {
                    actor_retarget::Footing::preserve_levers(&mut pose, bind);
                }
                track.as_mut()
            });
            // The measured sole must meet the ground in the final blended pose.
            // Its toe roll is independent of the shin, even on a flat floor.
            if let Some(rest) = rest.or(shoes)
                && level_tread
                && req.pose_override.is_none() && !is_seated && car_transfer.is_none()
            {
                let interior = req.rich.is_some_and(|r| r.interior_y.is_finite());
                let floor = |x, z| if interior { f64::from(world_pos.y) } else { ground_fn(x, z) };
                let loaded = (slot_state.standing > 0.).then(|| {
                    posture::transfer(&pose, slot_state.standing * shift.unwrap_or_else(|| posture::support(time, req.citizen_key)))
                });
                match rest.grounded(loaded.as_ref().unwrap_or(&pose), world_pos, world_rot, scale, floor, tracks) {
                    Ok(aligned) => {
                        pose = aligned;
                        if live_motion_on && let Some(track) = &slot_state.tread
                            && let Some(state) = &mut slot_state.live_motion
                        {
                            state.finish_tread(&pose, bind, track.planted(bind, scale), floor, is_new_slot);
                        }
                    }
                    Err(error) => {
                        slot_state.tread = None;
                        static WARN: std::sync::Once = std::sync::Once::new();
                        WARN.call_once(|| eprintln!("Keeping authored pose for unreachable foot contact: {error}"));
                    }
                }
            }

            // 3. Head + Neck look-at IK toward attention target, plus residual eye target.
            let mut look_local_for_eyes: Option<Vec3> = None;
            let mut want_head_yaw = 0.0f32;
            let mut want_head_pitch = 0.0f32;
            if live_motion_on && fitted_portrait && let Some(state) = &slot_state.live_motion {
                state.ground_gaze(&slot_state.last_pose, &mut pose, scale);
            }
            if let Some(rich) = req.rich && !(live_motion_on && fitted_portrait) {
                let (raw_tgt, raw_w) = if live_motion_on
                    && rich.behavior.alert_weight > 0.02
                    && rich.behavior.alert_target[0].is_finite()
                    && rich.behavior.alert_target[2].is_finite()
                {
                    (rich.behavior.alert_target, rich.behavior.alert_weight)
                } else {
                    (rich.look_at, rich.look_at_weight)
                };
                if raw_w > 0.02 && raw_tgt[0].is_finite() && raw_tgt[2].is_finite() {
                    let tx = req.region_origin[0] as f32 + raw_tgt[0];
                    let tz = req.region_origin[1] as f32 + raw_tgt[2];
                    let ty = if raw_tgt[1].is_finite() {
                        if rich.interior_y.is_finite() {
                            raw_tgt[1]
                        } else {
                            world_pos.y + raw_tgt[1]
                        }
                    } else {
                        world_pos.y + 1.62 * scale
                    };
                    let world_look_target = Vec3::new(tx, ty, tz);
                    let eye_mid_body = 0.5 * (pose.pos[J_LEYE] + pose.pos[J_REYE]);
                    let eye_mid_world = world_pos + world_rot * (eye_mid_body * scale);
                    let to_tgt_body = world_rot.inverse() * (world_look_target - eye_mid_world);
                    let raw_yaw = to_tgt_body.x.atan2(to_tgt_body.z);
                    // Only turn head toward targets roughly in front/side hemisphere (<= 115 deg).
                    if raw_yaw.abs() < 2.0 {
                        // Measure yaw/pitch relative to the baked clip's current head pose so look-at
                        // compensates baked head turns instead of stacking on top of them.
                        let to_tgt_baked_head = pose.dq[J_HEAD].inverse() * to_tgt_body;
                        let rel_horiz = to_tgt_baked_head.x.hypot(to_tgt_baked_head.z).max(0.05);
                        let rel_yaw = to_tgt_baked_head.x.atan2(to_tgt_baked_head.z);
                        let rel_pitch = to_tgt_baked_head.y.atan2(rel_horiz);
                        let w = raw_w.clamp(0.0, 1.0);
                        want_head_yaw = (rel_yaw * 0.86 * w).clamp(-0.95, 0.95);
                        want_head_pitch = (rel_pitch * 0.70 * w).clamp(-0.40, 0.35);
                        look_local_for_eyes = Some(to_tgt_body);
                    }
                }
            }
            if !live_motion_on {
                // Snap head turn on first frame (still captures & freshly promoted heroes) so eyes
                // never over-rotate to compensate for a lagged head_yaw == 0.0!
                let head_alpha = if slot_state.head_initialized {
                    1.0 - (-dt / 0.11).exp()
                } else {
                    slot_state.head_initialized = true;
                    1.0
                };
                slot_state.head_yaw += (want_head_yaw - slot_state.head_yaw) * head_alpha;
                slot_state.head_pitch += (want_head_pitch - slot_state.head_pitch) * head_alpha;
                if slot_state.head_yaw.abs() > 1e-4 || slot_state.head_pitch.abs() > 1e-4 {
                    // Coupled cervical mechanics: turning the head induces subtle contralateral
                    // sternocleidomastoid (SCM) axial counter-roll (~7% of yaw) in the neck.
                    let scm_roll = -slot_state.head_yaw * 0.065;
                    let q_neck = Quat::from_rotation_y(slot_state.head_yaw * 0.35)
                        * Quat::from_rotation_x(-slot_state.head_pitch * 0.35)
                        * Quat::from_rotation_z(scm_roll);
                    let q_head = Quat::from_rotation_y(slot_state.head_yaw * 0.65)
                        * Quat::from_rotation_x(-slot_state.head_pitch * 0.65)
                        * Quat::from_rotation_z(-scm_roll * 0.55);
                    pose.rotate_subtree(J_NECK, q_neck);
                    pose.rotate_subtree(J_HEAD, q_head);
                }
                // Subtle organic thoracic/clavicle breathing lift (~0.26 Hz) when standing/idle.
                if !is_seated && car_transfer.is_none() && req.agent.speed < 0.35 {
                    let phase = (time * (0.25 + ((req.citizen_key % 7) as f64) * 0.012) * std::f64::consts::TAU
                        + (req.citizen_key as f64 * 0.73)) as f32;
                    let breath = 0.5 + 0.5 * phase.sin();
                    let lift = breath * 0.0085;
                    pose.rotate_subtree(J_L_CLAV, Quat::from_rotation_z(lift));
                    pose.rotate_subtree(J_R_CLAV, Quat::from_rotation_z(-lift));
                }
            }
            // Breathing moves the shoulders after the clip crossfade. Keep
            // this constraint out of the next frame's blend history.
            if let Some(rest) = rest
                && req.pose_override.is_none() && !is_seated && car_transfer.is_none()
            {
                let held = occupied_prop(req.agent_index, req.rich, attached);
                let vertices = &lib.vertices[mesh.base_vertex as usize..];
                if relaxed {
                    rest.clear_forearms(&mut pose, vertices);
                }
                rest.clear_hands(&mut pose, held, vertices, world_rot);
            }
            // Keep the constrained arm out of clip history. The emitted item
            // follows the final wrist through a pickup or a live-slot change.
            let carry_origin = if grip_enabled && walker
                && req.agent.flags & crate::AGENT_PLAYER == 0
                && (carry.is_some() || occupied_prop(req.agent_index, req.rich, attached) == HeldPropKind::None)
            {
                if !(0.0..=0.5).contains(&elapsed) {
                    slot_state.carry = None;
                }
                // A reserved portrait has no competitor. Other walkers can
                // retain their slot while a different walker enters or leaves
                // the queue. Never let that event move the arm in one frame.
                let crowd = if portrait {
                    1.
                } else {
                    carry::crowd_progress(slot_state.carry.as_deref(), first_excluded, req.dist_to_cam, elapsed)
                };
                // Keep the real radius exact even during a crowd transition.
                let radius = ((live_radius - req.dist_to_cam) / 2.).clamp(0., 1.);
                let weight = smoothstep(0., 1., radius.min(crowd));
                let origin = carry.map(|kind| {
                    let local = carry::solve(&mut pose, bind, kind, world_rot, scale, rest.is_some());
                    let offset = pose.dq[J_R_HAND].inverse() * (local - pose.pos[J_R_HAND]);
                    (kind, offset)
                });
                // Admission shapes the target before temporal blending. The
                // next pickup, swap or release starts on the published arm.
                let handoff = baked.filter(|_| weight < 1.).map(|arm| {
                    let solved = carry::Arm::read(&pose);
                    arm.mix_into(&mut pose, bind, 1.);
                    let end = pose.hand_socket_world(world_pos, world_rot, scale, true);
                    if weight > 0. {
                        solved.mix_into(&mut pose, bind, weight);
                    }
                    (end, weight)
                });
                let fitted = rest.map(|_| {
                    let right = (world_rot * Vec3::Z).cross(Vec3::Y).normalize_or(Vec3::NEG_X);
                    world_rot.inverse() * right * (weight / scale)
                });
                let transition_settled =
                    carry::transition(&mut slot_state.carry, &mut pose, bind, carry, time, crowd, weight, fitted);
                origin.map(|(kind, offset)| {
                    let mut local = pose.pos[J_R_HAND] + pose.dq[J_R_HAND] * offset;
                    let mut transition_candidate = None;
                    if let Some(actor) = rest.filter(|_| !transition_settled && weight > 0.) {
                        let state = slot_state.carry.as_mut().expect("active carry transition");
                        let (offset, correction, found) = actor.carry_during_transition(
                            &mut pose, &lib.vertices[mesh.base_vertex as usize..], kind, world_rot,
                            scale, local, state.previous(time), time, weight,
                        );
                        state.publish(&pose, correction);
                        transition_candidate = Some(found);
                        local = offset;
                    }
                    crate::props::GripContact {
                        kind,
                        position: world_pos + world_rot * (local * scale),
                        handoff,
                        transition_settled,
                        transition_candidate,
                    }
                })
            } else {
                slot_state.carry = None;
                None
            };
            // Transform eye target into exact post-clip + post-IK head-local space for binocular vergence.
            let head_local_target = if live_motion_on && fitted_portrait {
                live_target.map(|target| {
                    let mid = 0.5 * (pose.pos[J_LEYE] + pose.pos[J_REYE]);
                    let delta = world_rot.inverse() * (target - world_pos) - mid * scale;
                    pose.dq[J_HEAD].inverse() * delta
                })
            } else {
                look_local_for_eyes.map(|v| pose.dq[J_HEAD].inverse() * v)
                    .or_else(|| relaxed.then(|| posture::fixation(time, req.citizen_key)))
            };

            // 4. Procedural FacialController (67 morph weights + slot 67 SCM tension, binocular eyes,
            //    corneal-bulge eyelid tracking, asymmetric micro-blinks/twitches, pupil, flush, wrinkles).
            // Total head-on-thorax yaw (baked clip head yaw + IK look-at yaw) drives SCM neck-tendon tension.
            let rel_head_fwd = (pose.dq[J_SPINE2].inverse() * (pose.dq[J_HEAD] * Vec3::Z)).normalize_or(Vec3::Z);
            let total_head_yaw = rel_head_fwd.x.atan2(rel_head_fwd.z);
            let mut facial_in = match req.rich {
                Some(rich) => FacialInput::from_rich(rich, time, dt, head_local_target, req.ev100, req.cold_fog),
                None => FacialInput {
                    citizen_id: req.citizen_key,
                    time,
                    dt,
                    speaking: if req.agent.clip == crate::CLIP_TALK { 0.45 } else { 0.0 },
                    look_target_local: head_local_target,
                    ev100: req.ev100,
                    cold_fog: req.cold_fog,
                    ..Default::default()
                },
            };
            // Ambient records may omit the citizen ID between social events.
            // Keep blink and eye jitter on the social record seed for the
            // same fitted walker without changing the target coordinates.
            if rest.is_some() && !is_seated && car_transfer.is_none()
                && let Some(rich) = req.rich
                && rich.car_access == CarAccessPhase::None
                && rich.citizen_id == eo_sim::output::ID_NONE
                && rich.walker_id < eo_sim::life::RESIDENT_WALKER_ID_BASE
            {
                facial_in.citizen_id = u64::from(rich.walker_id);
            }
            facial_in.head_yaw_rad = total_head_yaw;
            facial_in.walking_speed = req.agent.speed;
            if let Some(tel) = live_telemetry {
                let beh_sweat = req.rich.map_or(0.0, |r| r.behavior.sweat_exertion.clamp(0.0, 1.0));
                let sweat_ex = live_cue.map_or(0.0, |c| c.sweat_exertion.clamp(0.0, 1.0)).max(beh_sweat);
                facial_in.exertion = tel.exertion.max(sweat_ex);
                facial_in.tension = tel.tension;
                facial_in.startle = tel.startle_recoil;
                facial_in.breath_inhale = tel.breath_inhale;
                facial_in.flush_drive = facial_in.flush_drive.max(facial_in.exertion * 0.42);
            }
            if live_motion_on {
                if action_facial.any_active() {
                    facial_in.fear_terror = facial_in.fear_terror.max(action_facial.fear_terror);
                    facial_in.shove_pain = facial_in.shove_pain.max(action_facial.shove_pain);
                    facial_in.anger = facial_in.anger.max(action_facial.anger);
                    facial_in.surprise = facial_in.surprise.max(action_facial.surprise);
                    facial_in.stress = facial_in.stress.max(action_facial.fear_terror * 0.75);
                    facial_in.arousal = facial_in
                        .arousal
                        .max(action_facial.fear_terror.max(action_facial.anger).max(action_facial.shove_pain));
                }
                if let Some(rich) = req.rich {
                    let b = rich.behavior;
                    let has_partner = b.conversation_partner_pos.iter().all(|v| v.is_finite());
                    if b.is_speaking || has_partner || b.listening_nod > 0.02 {
                        facial_in.in_conversation = true;
                    }
                    if !b.is_speaking && (b.listening_nod > 0.02 || has_partner) {
                        facial_in.is_listening = true;
                    }
                }
                if let Some(cue) = live_cue {
                    if cue.listening_engagement > 0.05 {
                        facial_in.is_listening = true;
                        facial_in.in_conversation = true;
                    }
                    if cue.conversation_partner_world.is_some() {
                        facial_in.in_conversation = true;
                    }
                    if let Some(mut sv) = cue.speech_viseme {
                        if sv.is_speaking {
                            facial_in.in_conversation = true;
                            // Attenuate conversational viseme amplitude smoothly past 6..10 m so distant mouths stay crisp.
                            if !facial_in.shouting {
                                let t_dist = ((req.dist_to_cam - LIPS_FAR_M) / 4.0).clamp(0.0, 1.0);
                                let atten = 1.0 - t_dist * t_dist * (3.0 - 2.0 * t_dist);
                                for v in &mut sv.visemes[1..] {
                                    *v *= atten;
                                }
                                sv.jaw_open *= atten;
                                sv.lip_round *= atten;
                                sv.vocal_energy *= atten;
                                sv.stress_beat *= atten;
                                if atten < 0.05 {
                                    sv.is_speaking = false;
                                }
                            }
                        }
                        facial_in.speech_viseme = Some(sv);
                    }
                }
            }
            // Conversation's lip motion only where it can be read (gone past 6 m from the eye): further
            // off, a parted mouth is a few dark pixels, a hole in the face (round 3's blind pass, Geary
            // Street at 5-8 m). A shout still shows.
            if !facial_in.shouting {
                let t = ((req.dist_to_cam - LIPS_NEAR_M) / (LIPS_FAR_M - LIPS_NEAR_M)).clamp(0.0, 1.0);
                facial_in.speaking *= 1.0 - t * t * (3.0 - 2.0 * t);
            }
            let articulated = portrait_speech_rig(lib, req.agent.model);
            let quiet_resident = walker && req.agent.flags & crate::AGENT_PLAYER == 0
                && !portrait && !action_cue.is_active() && req.dist_to_cam >= 10.
                && lib.meta.metahuman_crowd.as_ref().is_some_and(|cast| cast.models.contains(&req.agent.model));
            let facial = cadence::evaluate(&mut slot_state.last_face, req.agent.model, req.dist_to_cam,
                quiet_resident, facial_in, |facial_in| {
                    if articulated {
                        let resident = req.dist_to_cam < LIPS_FAR_M && walker && req.agent.flags & crate::AGENT_PLAYER == 0
                            && lib.meta.metahuman_crowd.as_ref().is_some_and(|c| c.speech_rig_for(req.agent.model));
                        if resident {
                            let strength = if action_cue.is_active() { 0. } else {
                                1. - smoothstep(LIPS_NEAR_M, LIPS_FAR_M, req.dist_to_cam)
                            };
                            slot_state.facial.step_resident(facial_in, req.citizen_key, strength)
                        } else {
                            slot_state.facial.step_portrait(facial_in)
                        }
                    } else {
                        slot_state.facial.step_live_lids(facial_in)
                    }
                });

            // Apply binocular eye bone rotations + subtle jaw pitch in exact post-IK head-local axes.
            // When `--npc-live-motion` is active, `step_npc_pose` already posed macro eye anticipation on
            // `J_LEYE`/`J_REYE`; apply only the subtle micro-saccade / cognitive gaze-aversion offset so
            // eyeballs never double-rotate while still showing living conversational eye behavior!
            let q_head_post = pose.dq[J_HEAD];
            let q_head_inv = q_head_post.inverse();
            if !live_motion_on {
                let q_le_local = Quat::from_rotation_y(facial.eye_left_yaw_pitch[0]) * Quat::from_rotation_x(-facial.eye_left_yaw_pitch[1]);
                let q_re_local = Quat::from_rotation_y(facial.eye_right_yaw_pitch[0]) * Quat::from_rotation_x(-facial.eye_right_yaw_pitch[1]);
                pose.rotate_subtree(J_LEYE, (q_head_post * q_le_local * q_head_inv).normalize());
                pose.rotate_subtree(J_REYE, (q_head_post * q_re_local * q_head_inv).normalize());
            } else {
                let off_y = facial.gaze_offset_yaw_pitch[0].clamp(-0.175, 0.175);
                let off_p = facial.gaze_offset_yaw_pitch[1].clamp(-0.14, 0.13);
                if off_y.abs() > 1e-4 || off_p.abs() > 1e-4 {
                    let q_off = (Quat::from_rotation_y(off_y) * Quat::from_rotation_x(-off_p)).normalize();
                    let q_off_world = (q_head_post * q_off * q_head_inv).normalize();
                    pose.rotate_subtree(J_LEYE, q_off_world);
                    pose.rotate_subtree(J_REYE, q_off_world);
                }
            }
            if facial.jaw_open_rad > 1e-4 {
                let q_jaw_local = Quat::from_rotation_x(facial.jaw_open_rad);
                pose.rotate_subtree(J_JAW, (q_head_post * q_jaw_local * q_head_inv).normalize());
            }
            // Emit exact post-IK world optical gaze point along the posed eyeball axis so
            // `people_hero_eye.wgsl`'s caustic/iris basis always agrees with the painted iris.
            let eye_mid_post = 0.5 * (pose.pos[J_LEYE] + pose.pos[J_REYE]);
            let eye_mid_world_post = world_pos + world_rot * (eye_mid_post * scale);
            let eye_fwd_world = (world_rot * (0.5 * (pose.dq[J_LEYE] * Vec3::Z + pose.dq[J_REYE] * Vec3::Z)))
                .normalize_or(world_rot * Vec3::Z);
            let world_eye_target = eye_mid_world_post + eye_fwd_world * 5.0;

            // 5. Hair wind & head-turn inertia sway (spring-damped in world space).
            let vel = (world_pos - slot_state.prev_world_pos) / dt.max(1e-3);
            let mut dyaw = yaw - slot_state.prev_yaw;
            while dyaw > std::f32::consts::PI { dyaw -= std::f32::consts::TAU; }
            while dyaw < -std::f32::consts::PI { dyaw += std::f32::consts::TAU; }
            let yaw_rate = (dyaw / dt.max(1e-3)).clamp(-6.0, 6.0);
            let right_w = world_rot * Vec3::NEG_X;
            let want_inertia = ((-vel * 0.04) + right_w * (-yaw_rate * 0.025) + req.wind_world * 0.015).clamp(Vec3::splat(-0.18), Vec3::splat(0.18));
            let hair_a = 1.0 - (-dt / 0.18).exp();
            slot_state.hair_inertia += (want_inertia - slot_state.hair_inertia) * hair_a;
            slot_state.prev_world_pos = world_pos;
            slot_state.prev_yaw = yaw;
            slot_state.last_time = time;

            // 6. Emit GPU live bones, morph weights, and HeroInstanceData.
            let row = out.live_bones.len();
            pose.write_skin_rows(bind, &mut out.live_bones);
            let mut has_knees = false;
            if let Some(knees) = cast.and_then(|c| c.knee_rig(req.agent.model)) {
                let rows = &mut out.live_bones[row..];
                const FIRST: usize = crate::dna::knee::FIRST as usize;
                const _: () = assert!(FIRST == LIVE_POSE_JOINTS);
                const _: () = assert!(FIRST + crate::dna::knee::EXTRA <= HERO_MAX_JOINTS);
                match knees.evaluate(rows) {
                    Ok(extra) => {
                        rows[FIRST * 3..][..extra.len()].copy_from_slice(&extra);
                        has_knees = true;
                    }
                    Err(error) => {
                        // An invalid input rotation cannot drive a helper.
                        // Never sample the identity padding as a joint.
                        static WARN: std::sync::Once = std::sync::Once::new();
                        WARN.call_once(|| eprintln!("invalid live knee pose: {error}"));
                    }
                }
            }
            out.morph_weights.extend_from_slice(&facial.weights);
            // The articulated head's jaw follows its speech controls. A cavity
            // shadow can be stronger than the corresponding jaw opening.
            if live_motion_on && !articulated && facial.mouth_open_ao.is_finite() && facial.mouth_open_ao > 0.0 {
                let jaw_idx = out.morph_weights.len() - crate::HERO_MORPH_WEIGHTS + crate::morphs::AK_JAW_OPEN;
                out.morph_weights[jaw_idx] = out.morph_weights[jaw_idx].max(facial.mouth_open_ao.clamp(0.0, 1.0));
            }

            let hero_meta = lib.meta.hero_models.iter().find(|h| h.model == req.agent.model);
            let vert_count = hero_meta.map_or_else(
                || lib.live_vertex_count(m.meshes[0], mesh),
                |h| h.vertex_count,
            );
            let hd_layer = hero_meta.map_or(u32::MAX, |h| h.hd_head_layer);
            let iris_idx = hero_meta.filter(|h| h.iris_color_idx < 8)
                .map_or(0, |h| h.iris_color_idx as u32);
            let mut flags = (iris_idx << HERO_EYE_COLOR_SHIFT) & crate::HERO_EYE_COLOR_MASK;
            if has_knees {
                flags |= crate::HERO_FLAG_KNEES;
            }
            if hero_meta.is_some_and(|h| h.has_morphs) {
                flags |= HERO_FLAG_MORPHS;
            }
            if hd_layer != u32::MAX {
                flags |= HERO_FLAG_HD_HEAD;
            }
            if is_seated {
                flags |= HERO_FLAG_SEATED;
            }
            if req.agent.flags & crate::AGENT_IN_BORE != 0 {
                flags |= HERO_FLAG_IN_BORE;
            }
            let hair_rgb = hero_meta.map_or([0.; 3], |hm| hm.hair_rgb);
            if let Some(hm) = hero_meta {
                if hm.is_male {
                    flags |= HERO_FLAG_IS_MALE;
                }
                flags |= ((hm.cloth_kind as u32) & 0x3) << HERO_CLOTH_KIND_SHIFT;
                flags |= ((hm.age_wrinkle as u32) & 0x3) << HERO_AGE_SHIFT;
                flags |= ((hm.skin_melanin as u32) & 0xff) << HERO_MELANIN_SHIFT;
            }
            let (_, body_layer) = crate::people::unpack_hd_layer(hd_layer);
            if lib.hd_heads.get(body_layer as usize).is_some_and(|h| !h.body_albedo_bc3.is_empty()) {
                flags |= HERO_FLAG_HAS_HD_BODY;
            }

            let base_wetness = if live_motion_on {
                live_cue
                    .and_then(|c| c.rain_wetness_override)
                    .map_or_else(
                        || {
                            req.rich.map_or(req.rain_wetness, |r| {
                                if r.behavior.rain_wetness.is_finite() && r.behavior.rain_wetness > 0.0 {
                                    r.behavior.rain_wetness.clamp(0.0, 1.0)
                                } else {
                                    req.rain_wetness
                                }
                            })
                        },
                        |w| w.clamp(0.0, 1.0),
                    )
            } else {
                req.rain_wetness
            };
            let wetness = if req.rich.is_some_and(|r| r.held_prop == HeldPropKind::Umbrella) {
                base_wetness * 0.25
            } else if live_motion_on && req.rich.is_some_and(|r| r.interior_y.is_finite()) {
                base_wetness * 0.15
            } else {
                base_wetness
            };
            let out_slot = out.instances.len() as u32;
            let flush_packed = if live_motion_on {
                if facial.flush.is_finite() { facial.flush.clamp(-1.0, 1.0) } else { 0.0 }
            } else {
                facial.flush
            };
            let inst = HeroInstanceData {
                pos_scale: [world_pos.x, world_pos.y, world_pos.z, scale],
                rot: world_rot.to_array(),
                mesh_slice: [mesh.base_vertex as u32, vert_count, dyn_vb_offset, req.agent_index],
                rig_info: [out_slot, JOINTS.len() as u32, hd_layer, flags],
                physiology: [flush_packed, facial.pupil_dilation, facial.wrinkles[0], facial.wrinkles[1]],
                eye_target: [world_eye_target.x, world_eye_target.y, world_eye_target.z, facial.blink],
                hair_dynamics: [slot_state.hair_inertia.x, slot_state.hair_inertia.y, slot_state.hair_inertia.z, wetness],
                // Preserve source colour, including black. Alpha zero leaves atlas cards untinted.
                hair_tint: [hair_rgb[0], hair_rgb[1], hair_rgb[2], 0.0],
            };
            dyn_vb_offset = dyn_vb_offset.saturating_add(vert_count);
            out.instances.push(inst);
            out.crowd_dedup_indices.push(req.agent_index);

            // Emit `.eohair` GPU 3D strand instances identically for Player and every nearby NPC!
            if req.emit_strands && !lib.strand_grooms.is_empty() {
                let face_first = hero_meta.map_or(mesh.first_index, |h| h.face_first_index);
                let grooms = hero_meta.map_or([u32::MAX; 4], |h| h.default_grooms);
                let color_tint = [hair_rgb[0], hair_rgb[1], hair_rgb[2], 0.25];
                for &gid in &grooms {
                    if let Some(gm) = lib.strand_grooms.get(gid as usize) {
                        out.strand_instances.push(HeroStrandInstance {
                            hero_slot: out_slot,
                            groom_id: gid,
                            face_first_index: face_first,
                            flags: gm.kind & 0xf,
                            color_tint,
                        });
                    }
                }
            }

            let left_hand = pose.hand_socket_world(world_pos, world_rot, scale, false);
            let right_hand = pose.hand_socket_world(world_pos, world_rot, scale, true);
            let pelvis_world = world_pos + world_rot * (pose.pos[J_PELVIS] * scale);
            evaluated.push(EvaluatedHero {
                instance: inst,
                facial,
                left_hand,
                right_hand,
                carry_origin,
                pelvis_world,
            });
        }
        (out, evaluated)
    }
}

/// Map `eo_sim`'s compact [`NpcBehaviorCue`](eo_sim::output::NpcBehaviorCue) action cue & phase
/// fields into a body-local [`ActionChoreography`](crate::npc_live_motion::ActionChoreography).
///
/// Returns `ActionChoreography::None` when `behavior.action_cue` is `None` or handled by
/// handheld prop layering (`CoffeeSip`, `CartPush`, `FilmPhone`).
pub fn action_choreography_from_behavior(
    behavior: &eo_sim::output::NpcBehaviorCue,
    world_rot: Quat,
    time: f64,
) -> crate::npc_live_motion::ActionChoreography {
    use crate::npc_live_motion::ActionChoreography;
    use eo_sim::output::NpcActionCue;

    let phase = if behavior.action_phase.is_finite() {
        behavior.action_phase.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Cyclic sway/groove poses expect a continuous non-wrapping phase so low-frequency
    // oscillation never discontinuities when a 0..1 normalized cue wraps; fall back to `phase`
    // when `time <= 0.0`.
    let cyc_phase = if time.is_finite() && time > 0.0 {
        time as f32
    } else {
        phase
    };
    match behavior.action_cue {
        NpcActionCue::None
        | NpcActionCue::CoffeeSip
        | NpcActionCue::CartPush
        | NpcActionCue::FilmPhone => ActionChoreography::None,
        NpcActionCue::WallLean => ActionChoreography::WallLeanRelaxed { phase: cyc_phase },
        NpcActionCue::SmokePuff => {
            let sp = if behavior.smoke_phase.is_finite() && behavior.smoke_phase > 0.0 {
                behavior.smoke_phase.rem_euclid(1.0)
            } else {
                phase
            };
            ActionChoreography::SmokePuffIdle { phase: sp }
        }
        NpcActionCue::UnhousedSit => ActionChoreography::UnhousedSitRest { phase: cyc_phase },
        NpcActionCue::BuskerPlay => ActionChoreography::BuskerPlay { phase: cyc_phase },
        NpcActionCue::AudienceClap => ActionChoreography::AudienceClap { phase: cyc_phase },
        NpcActionCue::ShoveRecoil => {
            let intensity = if behavior.shove_pain.is_finite() && behavior.shove_pain > 0.05 {
                behavior.shove_pain.clamp(0.0, 1.0)
            } else if behavior.startle.is_finite() && behavior.startle > 0.05 {
                behavior.startle.clamp(0.0, 1.0)
            } else {
                0.85
            };
            let dx = if behavior.action_dir_xz[0].is_finite() { behavior.action_dir_xz[0] } else { 0.0 };
            let dz = if behavior.action_dir_xz[1].is_finite() { behavior.action_dir_xz[1] } else { 0.0 };
            let dir_local_xz = if dx.hypot(dz) > 1e-4 {
                let rot_n = if world_rot.is_finite() && world_rot.length_squared() > 1e-8 {
                    world_rot.normalize()
                } else {
                    Quat::IDENTITY
                };
                let loc = rot_n.inverse() * Vec3::new(dx, 0.0, dz);
                let l = loc.x.hypot(loc.z);
                if l > 1e-4 { [loc.x / l, loc.z / l] } else { [0.0, -1.0] }
            } else {
                [0.0, -1.0]
            };
            ActionChoreography::ShoveRecoil { intensity, dir_local_xz, phase }
        }
        NpcActionCue::PushBack => ActionChoreography::PushBack { phase },
        NpcActionCue::BrawlGuard | NpcActionCue::BrandishThreat => {
            ActionChoreography::BrawlGuard { phase: cyc_phase }
        }
        NpcActionCue::BrawlWindup => ActionChoreography::BrawlWindup { phase },
        NpcActionCue::BrawlStrike => ActionChoreography::BrawlStrike { phase },
        NpcActionCue::HandsUpSurrender => {
            let tremble = if behavior.fear_terror.is_finite() && behavior.fear_terror > 0.01 {
                behavior.fear_terror.clamp(0.0, 1.0)
            } else {
                0.65
            };
            ActionChoreography::HandsUpSurrender { tremble }
        }
        NpcActionCue::CrouchCover | NpcActionCue::PanicCower => {
            ActionChoreography::CrouchTakeCover { phase }
        }
        NpcActionCue::CarDoorStruggle => ActionChoreography::CarDoorStruggle { phase: cyc_phase },
        NpcActionCue::CurbTumble => ActionChoreography::CurbTumble { phase },
        NpcActionCue::Dial911 => ActionChoreography::Dial911Covert { phase: cyc_phase },
    }
}

/// Derive deterministic per-citizen sociability `[0, 1]` for asymmetric conversational gesture
/// amplitude & cadence (`npc_live_motion::conversational_gesture_profile`), using `eo_sim`'s
/// citizen personality hash when `rich` provides a valid `citizen_id` (modulated subtly by live
/// emotional warmth) or falling back to a deterministic `citizen_key` hash.
fn derive_personality_sociability(citizen_key: u64, rich: Option<&NpcRichState>) -> f32 {
    let base = if let Some(r) = rich.filter(|r| r.citizen_id != eo_sim::output::ID_NONE) {
        eo_sim::social::Personality::for_citizen(r.citizen_id, 0).sociability
    } else {
        eo_sim::social::Personality::for_citizen(
            (citizen_key & 0xffff_ffff) as u32,
            (citizen_key >> 32) as u32,
        )
        .sociability
    };
    let warmth = rich.map_or(0.0, |r| {
        let v = if r.valence.is_finite() { r.valence.clamp(-1.0, 1.0) } else { 0.0 };
        let sm = if r.expression.smile.is_finite() { r.expression.smile.clamp(0.0, 1.0) } else { 0.0 };
        v * 0.10 + sm * 0.08
    });
    (base + warmth).clamp(0.0, 1.0)
}

/// Helper: does `social_state` want an expressive standing override even at low speed?
pub fn is_expressive_social(s: SocialState) -> bool {
    !matches!(s, SocialState::None | SocialState::StormOff | SocialState::ColdAvoid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sole_cache_tracks_replaced_libraries_and_missing_shoes() {
        let mut lib = Library::default();
        crate::humans::bake(&mut lib, false);
        lib.vertices = actor_retarget::shoe_fixture(&lib.meta.motion.group_bind[0]);
        lib.indices = (0..lib.vertices.len() as u32).collect();
        lib.models.push(crate::GpuModel { class: CLASS_PERSON, ..Default::default() });
        lib.meshes.push(crate::GpuMesh { index_count: lib.indices.len() as u32, ..Default::default() });
        let mut next = lib.clone();
        for v in &mut next.vertices {
            if v.joints[0] >= J_L_FOOT as u8 {
                v.pos[1] -= 0.02;
            }
        }
        let mut missing = lib.clone();
        missing.vertices.clear();
        let mut shoes = FootwearCache::default();
        let ankle = |cache: &mut FootwearCache, source: &Library| {
            let bind = &source.meta.motion.group_bind[0];
            let rest = cache.get(source, 0, bind)?;
            let pose = BipPose::bind(bind);
            let pose = rest.grounded(&pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., None).unwrap();
            Some(pose.pos[J_L_FOOT].y)
        };
        let base = ankle(&mut shoes, &lib).unwrap();
        let adjusted = ankle(&mut shoes, &next).unwrap();
        assert!((adjusted - base - 0.02).abs() < 1e-5);
        assert!(ankle(&mut shoes, &missing).is_none());
        assert_eq!(ankle(&mut shoes, &lib), Some(base));
    }

    #[test]
    fn baked_portraits_keep_their_own_crowns_and_share_the_verified_bind() {
        let mut lib = Library::default();
        lib.meta.people_models.extend([73, 81]);
        lib.meta.motion.person_group.extend([1, 1]);
        lib.meta.motion.group_bind = vec![vec![], synthetic_bind()];
        lib.meta.metahuman_actor = Some(crate::library::metahuman::Installed::test_portraits([73, 81]));
        lib.models.resize(83, crate::GpuModel {
            class: CLASS_PERSON, joints: 55, meshes: [0; 4], ..Default::default()
        });
        lib.meshes.push(crate::GpuMesh { pad: [0, 55, 0], ..Default::default() });
        lib.bones = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]].repeat(55);

        for (model, crown) in [(73, 1.71), (81, 1.87)] {
            let agent = GpuAgent { model, scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
            let bind = live_bind(&lib, model).unwrap();
            let head = crate::rig::head(&lib, &agent).unwrap();
            assert!((head.crown.y - (crown - 0.005)).abs() < 1e-5);
            assert_eq!(crate::rig::left_hand(&lib, &agent).unwrap().0, Vec3::from(bind[J_L_HAND]));
            assert_eq!(crate::rig::right_hand(&lib, &agent).unwrap().0, Vec3::from(bind[J_R_HAND]));
            assert!(!crate::rig::contacts(&lib, &agent, 0.).unwrap().is_empty());
        }
        assert!(crate::rig::head(&lib, &GpuAgent { model: 82, ..Default::default() }).is_none());
    }

    #[test]
    fn portrait_cast_keeps_per_model_rigs_and_bounded_live_slots() {
        let mut lib = Library::default();
        lib.meta.people_models.extend([0, 1, 2]);
        lib.meta.motion.person_group.extend([0, 0, 0]);
        lib.meta.motion.group_bind.push(synthetic_bind());
        // Cast order differs from the library's mesh order.
        lib.meta.metahuman_actor = Some(crate::library::metahuman::Installed::test_portraits([2, 1]));
        assert!(portrait_speech_rig(&lib, 2));
        assert!(!portrait_speech_rig(&lib, 1));
        assert!(!portrait_speech_rig(&lib, 0));
        for model in 0..3 {
            lib.models.push(crate::GpuModel {
                class: CLASS_PERSON, joints: 55, meshes: [model; 4], ..Default::default()
            });
            lib.meshes.push(crate::GpuMesh {
                base_vertex: model as i32 * 100, pad: [0, 55, 0], ..Default::default()
            });
            lib.meta.hero_models.push(crate::people::HeroModelMeta {
                model, lod0_mesh: model, base_vertex: model * 100, vertex_count: 20 + model,
                has_morphs: model == 2, hd_head_layer: model, ..Default::default()
            });
        }
        let pose = BipPose::bind(&synthetic_bind());
        let agents = [0, 1, 2, 0].map(|model| GpuAgent {
            model, rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default()
        });
        let mut requests: Vec<_> = agents.iter().enumerate().map(|(i, agent)| LiveHeroRequest {
            citizen_key: i as u64, agent_index: i as u32, agent, rich: None, region_origin: [0.; 2],
            dist_to_cam: i as f32 + 1., seated_wheel_local: None, seated_steer_rad: 0.,
            ev100: 10., cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO,
            emit_strands: false, pose_override: Some(&pose),
        }).collect();
        let mut pool = LivePosePool::new(2);
        pool.first.push(3);
        let (frame, _) = pool.evaluate(&lib, &requests, 0., |_, _| 0.);
        assert_eq!(frame.crowd_dedup_indices, [3, 2]);
        pool.first.clear();
        requests.reverse();
        let (frame, _) = pool.evaluate(&lib, &requests, 0.1, |_, _| 0.);
        assert_eq!(frame.crowd_dedup_indices, [2, 1]);
        assert_eq!(frame.instances[0].mesh_slice, [200, 22, 0, 2]);
        assert_eq!(frame.instances[1].mesh_slice, [100, 21, 22, 1]);
        assert_eq!(frame.instances[0].rig_info[2], 2);
        assert_eq!(frame.instances[1].rig_info[2], 1);
        assert_ne!(frame.instances[0].rig_info[3] & HERO_FLAG_MORPHS, 0);
        assert_eq!(frame.instances[1].rig_info[3] & HERO_FLAG_MORPHS, 0);
        assert_eq!(frame.morph_weights.len(), 2 * crate::HERO_MORPH_WEIGHTS);
        // Only the actor returning from a missed frame resets inertia.
        pool.interrupt_portrait(1);
        pool.evaluate(&lib, &requests[..2], 0.2, |_, _| 0.);
        let moved = requests.iter().map(|r| GpuAgent {
            pos: [1., 0., 0.], ..*r.agent
        }).collect::<Vec<_>>();
        let resumed = requests.iter().zip(&moved).map(|(r, agent)| LiveHeroRequest {
            agent, ..*r
        }).collect::<Vec<_>>();
        let (frame, _) = pool.evaluate(&lib, &resumed, 0.3, |_, _| 0.);
        assert!(frame.instances[0].hair_dynamics[0] < 0.);
        assert_eq!(frame.instances[1].hair_dynamics[0], 0.);
    }

    #[test]
    fn portrait_rest_motion_keeps_the_foot_targets_and_hand_lengths() {
        let p = BipPose::bind(&synthetic_bind());
        let mut q = p.clone();
        posture::upper(&mut q, 0.85);
        posture::relax_hands(&mut q, 0.85, [0.; 2]);
        let q = posture::transfer(&q, 0.85);
        assert!(q.pos[J_PELVIS].x > p.pos[J_PELVIS].x);
        for foot in [J_L_FOOT, J_L_TOE, J_R_FOOT, J_R_TOE] {
            assert_eq!(q.pos[foot], p.pos[foot]);
            assert_eq!(q.dq[foot], p.dq[foot]);
        }
        for wrist in [J_L_HAND, J_R_HAND] {
            for digit in 0..4 {
                let base = wrist + 4 + digit * 3;
                for i in base..base + 2 {
                    let length = |p: &BipPose| (p.pos[i + 1] - p.pos[i]).length();
                    assert!((length(&q) - length(&p)).abs() < 1e-5);
                    assert!(q.dq[i].is_normalized());
                }
            }
        }
        assert!(posture::fixation(2., 5).distance(posture::fixation(2.001, 5)) < 0.01);
    }

    #[test]
    fn portrait_relaxes_only_the_hanging_ungestured_hand() {
        let mut pose = BipPose::bind(&synthetic_bind());
        pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(-1.5));
        let mut resting = pose.clone();
        posture::relax_hands(&mut resting, 0.4, [0.; 2]);
        for j in J_L_UARM..J_R_CLAV {
            assert_eq!(resting.dq[j], pose.dq[j]);
            assert_eq!(resting.pos[j], pose.pos[j]);
        }
        assert!(resting.dq[J_R_HAND].angle_between(pose.dq[J_R_HAND]) > 0.1);

        let mut speaking = pose.clone();
        posture::relax_hands(&mut speaking, 0.4, [0., 1.]);
        for j in J_R_UARM..J_L_THIGH {
            assert_eq!(speaking.dq[j], pose.dq[j]);
            assert_eq!(speaking.pos[j], pose.pos[j]);
        }
    }

    #[test]
    fn portrait_walk_gathers_the_forward_hand_and_leaves_a_raised_hand_alone() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut pose = BipPose::bind(&bind);
        pose.rotate_subtree(J_L_UARM, Quat::from_rotation_x(-0.31));
        pose.rotate_subtree(J_R_UARM, Quat::from_rotation_x(0.31));
        let before = pose.clone();
        posture::swing(&mut pose, 1.);
        let flex = |wrist: usize| {
            let (along, _, palm) = hand_local_basis(&pose, wrist == J_R_HAND);
            let finger = pose.pos[wrist + 6] - pose.pos[wrist + 4];
            finger.dot(palm).atan2(finger.dot(along))
        };
        assert!(flex(J_L_HAND) > flex(J_R_HAND));
        for wrist in [J_L_HAND, J_R_HAND] {
            assert_eq!(pose.pos[wrist].z, before.pos[wrist].z);
        }
        assert!(crate::npc_live_motion::max_bone_length_drift_mm(&pose, &bind) < 0.01);

        let mut raised = before.clone();
        raised.rotate_subtree(J_L_FARM, Quat::from_rotation_x(-1.3));
        let gesture = raised.clone();
        posture::swing(&mut raised, 1.);
        for joint in J_L_UARM..J_R_CLAV {
            assert_eq!(raised.pos[joint], gesture.pos[joint]);
            assert_eq!(raised.dq[joint], gesture.dq[joint]);
        }
    }

    #[test]
    fn portrait_free_thumb_follows_the_index_without_rewriting_a_gesture() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut pose = BipPose::bind(&bind);
        let base = pose.clone();
        posture::relax_hands(&mut pose, 0.0, [0.; 2]);
        for wrist in [J_L_HAND, J_R_HAND] {
            let thumb = wrist + 3;
            let pad = pose.dq[thumb].angle_between(pose.dq[thumb - 1]);
            assert!(pad > 0.01 && pad <= 0.211, "wrist {wrist}, thumb {pad}");
            for end in [thumb, wrist + 6, wrist + 9, wrist + 12, wrist + 15] {
                assert!(pose.dq[end].is_normalized());
                let length = |p: &BipPose| p.pos[end].distance(p.pos[end - 1]);
                assert!((length(&base) - length(&pose)).abs() < 1e-5);
            }
        }
        let free = pose.clone();
        posture::relax_hands(&mut pose, 0.6, [1.; 2]);
        assert_eq!(pose.pos, free.pos);
        assert_eq!(pose.dq, free.dq);
    }

    #[test]
    fn portrait_walk_retains_stride_and_wrist_swing() {
        let p = BipPose::bind(&synthetic_bind());
        let mut q = p.clone();
        posture::swing(&mut q, 1.);
        for j in [J_L_HAND, J_R_HAND] {
            let span = |p: &BipPose| p.pos[j].distance(p.pos[j - 2]);
            assert!((span(&q) - span(&p)).abs() < 1e-5);
            assert!((q.pos[j].z - p.pos[j].z).abs() < 1e-5);
        }
        for i in J_L_THIGH..LIVE_POSE_JOINTS {
            assert_eq!(q.pos[i], p.pos[i]);
            assert_eq!(q.dq[i], p.dq[i]);
        }
    }

    fn synthetic_bind() -> Vec<[f32; 3]> {
        let mut b = vec![[0.0f32; 3]; LIVE_POSE_JOINTS];
        b[J_PELVIS] = [0.0, 0.95, 0.0];
        b[J_SPINE] = [0.0, 1.07, 0.0];
        b[J_SPINE1] = [0.0, 1.22, 0.0];
        b[J_SPINE2] = [0.0, 1.38, 0.0];
        b[J_NECK] = [0.0, 1.48, 0.0];
        b[J_HEAD] = [0.0, 1.56, 0.0];
        b[J_JAW] = [0.0, 1.54, 0.05];
        b[J_LEYE] = [0.032, 1.63, 0.085];
        b[J_REYE] = [-0.032, 1.63, 0.085];
        // Arms
        b[J_L_CLAV] = [0.06, 1.44, 0.0];
        b[J_L_UARM] = [0.18, 1.42, 0.0];
        b[J_L_FARM] = [0.22, 1.14, 0.0];
        b[J_L_HAND] = [0.24, 0.88, 0.02];
        for f in 0..5 {
            for s in 0..3 {
                let k = J_L_FINGER0 + f * 3 + s;
                b[k] = [0.24, 0.84 - s as f32 * 0.025, 0.04 - f as f32 * 0.015];
            }
        }
        b[J_R_CLAV] = [-0.06, 1.44, 0.0];
        b[J_R_UARM] = [-0.18, 1.42, 0.0];
        b[J_R_FARM] = [-0.22, 1.14, 0.0];
        b[J_R_HAND] = [-0.24, 0.88, 0.02];
        for f in 0..5 {
            for s in 0..3 {
                let k = J_R_FINGER0 + f * 3 + s;
                b[k] = [-0.24, 0.84 - s as f32 * 0.025, 0.04 - f as f32 * 0.015];
            }
        }
        // Legs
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

    #[test]
    fn fk_and_foot_ik_keep_bone_lengths_on_steep_sf_slope() {
        let bind = synthetic_bind();
        let mut pose = BipPose::bind(&bind);
        let l1_0 = (pose.pos[J_L_CALF] - pose.pos[J_L_THIGH]).length();
        let l2_0 = (pose.pos[J_L_FOOT] - pose.pos[J_L_CALF]).length();
        // Steep 25% SF hill rising along +X (left foot uphill by +0.06 m, right foot downhill by -0.06 m).
        apply_foot_slope_ik(&mut pose, &bind, Vec3::ZERO, Quat::IDENTITY, 1.0, |x, _z| x * 0.6);
        // (`--people-alive`) climbing toward +z: trunk forward, toes up
        let mut walking = BipPose::bind(&bind);
        walk_on_slope(&mut walking, &bind, Vec3::ZERO, Quat::IDENTITY, 1.0, |_x, z| z * 0.2);
        assert!((walking.dq[J_SPINE] * Vec3::Y).z > 0.08, "leans into the climb");
        assert!((walking.dq[J_L_FOOT] * Vec3::Z).y > 0.15, "sole along the paving");
        let l1_1 = (pose.pos[J_L_CALF] - pose.pos[J_L_THIGH]).length();
        let l2_1 = (pose.pos[J_L_FOOT] - pose.pos[J_L_CALF]).length();
        assert!((l1_1 - l1_0).abs() < 1e-3 && (l2_1 - l2_0).abs() < 1e-3, "leg bone lengths preserved");
        assert!(pose.pos[J_L_FOOT].y > pose.pos[J_R_FOOT].y + 0.04, "left uphill foot stands higher than right");
    }

    #[test]
    fn seated_driver_hands_reach_steering_wheel_and_turn_with_steer() {
        let bind = synthetic_bind();
        let wheel = Vec3::new(0.0, 0.46, 0.31);
        let p0 = build_seated_driver_pose(&bind, 0.0, wheel);
        let p1 = build_seated_driver_pose(&bind, 0.45, wheel);
        assert!((p0.pos[J_L_HAND] - wheel).length() < 0.25, "left hand on wheel rim");
        assert!((p0.pos[J_R_HAND] - wheel).length() < 0.25, "right hand on wheel rim");
        assert!((p1.pos[J_L_HAND] - p0.pos[J_L_HAND]).length() > 0.08, "hands rotate with steering wheel");
        assert!(
            p0.pos[J_HEAD].y + 0.24 <= SEATED_CROWN_ABOVE_SEAT_M,
            "seated head crown ({:.3} m) must stay <= {:.3} m above seat datum",
            p0.pos[J_HEAD].y + 0.24,
            SEATED_CROWN_ABOVE_SEAT_M
        );
    }

    #[test]
    fn car_transfer_ducks_mid_entry_and_reaches_seat() {
        let bind = synthetic_bind();
        let stand = BipPose::bind(&bind);
        let wheel = Vec3::new(0.0, 0.46, 0.31);
        let start = build_car_transfer_pose(&stand, &bind, true, 0.0, wheel);
        let early = build_car_transfer_pose(&stand, &bind, true, 0.15, wheel);
        let mid = build_car_transfer_pose(&stand, &bind, true, 0.5, wheel);
        let end = build_car_transfer_pose(&stand, &bind, true, 1.0, wheel);
        // At p = 0.0 (and early door-reach before seat_w ramps), legs must stay planted in the
        // standing pose (never snapped 100% into a midair seated pose).
        for k in [J_PELVIS, J_L_THIGH, J_L_CALF, J_L_FOOT, J_R_THIGH, J_R_CALF, J_R_FOOT] {
            assert!(
                (start.pos[k] - stand.pos[k]).length() < 1e-4,
                "p=0.0 joint {k} snapped away from stand"
            );
            assert!(
                (early.pos[k] - stand.pos[k]).length() < 1e-4,
                "p=0.15 joint {k} snapped into seated pose before step-in"
            );
        }
        assert!(start.pos[J_PELVIS].y > mid.pos[J_PELVIS].y && mid.pos[J_PELVIS].y > end.pos[J_PELVIS].y);
        assert!(mid.pos[J_HEAD].y < start.pos[J_HEAD].y - 0.18, "head ducks below roof rail");
        // Mid-entry knee bend should be smoothly halfway between standing and seated (not snapped).
        let mid_l_foot_z = mid.pos[J_L_FOOT].z;
        assert!(
            mid_l_foot_z > stand.pos[J_L_FOOT].z + 0.05 && mid_l_foot_z < end.pos[J_L_FOOT].z - 0.05,
            "mid-entry left foot z={mid_l_foot_z:.3} should interpolate smoothly between stand={:.3} and seated={:.3}",
            stand.pos[J_L_FOOT].z,
            end.pos[J_L_FOOT].z,
        );
        // Arms stay naturally relaxed/tucked below shoulders during step-in (no outstretched zombie arms).
        assert!(
            mid.pos[J_L_HAND].y < mid.pos[J_L_UARM].y - 0.15 && mid.pos[J_R_HAND].y < mid.pos[J_R_UARM].y - 0.15,
            "arms stay tucked during mid-entry: L_hand={:.3} L_sh={:.3} R_hand={:.3} R_sh={:.3}",
            mid.pos[J_L_HAND].y,
            mid.pos[J_L_UARM].y,
            mid.pos[J_R_HAND].y,
            mid.pos[J_R_UARM].y,
        );
        // Once seated (p = 1.0), hands reach the ground-lifted steering wheel rim cleanly.
        let wheel_ground = wheel + Vec3::Y * CAR_TRANSFER_SEAT_LIFT_M;
        assert!((end.pos[J_L_HAND] - wheel_ground).length() < 0.25, "seated left hand on wheel rim");
        assert!((end.pos[J_R_HAND] - wheel_ground).length() < 0.25, "seated right hand on wheel rim");
        // Height-floor invariant: across every phase of BOTH entry and exit, character stays
        // cleanly above asphalt (never sinks underground).
        for entering in [true, false] {
            for i in 0..=20 {
                let p = i as f32 / 20.0;
                let pose = build_car_transfer_pose(&stand, &bind, entering, p, wheel);
                assert!(
                    pose.pos[J_PELVIS].y >= 0.45,
                    "entering={entering} p={p:.2}: pelvis.y={:.3} < 0.45",
                    pose.pos[J_PELVIS].y
                );
                assert!(
                    pose.pos[J_HEAD].y >= 1.05,
                    "entering={entering} p={p:.2}: head.y={:.3} < 1.05",
                    pose.pos[J_HEAD].y
                );
                assert!(
                    pose.pos[J_L_FOOT].y >= -0.02 && pose.pos[J_R_FOOT].y >= -0.02,
                    "entering={entering} p={p:.2}: feet ({:.3}, {:.3}) sunk below ground",
                    pose.pos[J_L_FOOT].y,
                    pose.pos[J_R_FOOT].y
                );
            }
        }
    }
}
