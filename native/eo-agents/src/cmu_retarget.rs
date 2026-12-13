//! Curated 60 fps AAA continuous locomotion motion database (`--hero-locomotion`).
//!
//! Reads the hash-verified captures pinned in `native/assets/hero-motions-manifest.json`
//! from `<repo>/external/hero-motions` (or `EO_HERO_MOTIONS_ROOT`):
//! - **Primary locomotion (`hold-bvh`)**: 120 Hz Vicon optical mocap from HOLD
//!   (RAI Institute & Boston Dynamics, CC-BY-4.0) with calibrated `SoleHeel_Estimated`
//!   and `SoleToe_Estimated` ground-contact bones, cleanly downsampled to 60 Hz.
//! - **Airborne jump supplement (`cmu-glb`)**: 60 fps glTF 2.0 `skeleton/` captures
//!   from the CMU Graphics Lab Motion Capture Database (`LicenseRef-CMU-Mocap`).
//!
//! Retargets every clip onto the 55-joint Bip01 skeleton with exact sole-calibrated
//! foot/toe alignment, mirrors every clip across the sagittal plane, extracts smooth
//! ground-projected virtual-root trajectories, separate heel and toe-off contact states,
//! arm-swing phase, torso counter-twist, pivot-cut tags, and remaining stop distances,
//! builds an 8-regime bucketed 36-D pose-search index, and caches it to disk for fast
//! warm launches (~20 ms).

use crate::motion::{glb_clip, rest_nodes, topo_nodes};
use crate::packed_glb::Glb;
use crate::people::{Clip, RestNode};
use crate::pose_pool::{
    BipPose, J_HEAD, J_JAW, J_L_CALF, J_L_CLAV, J_L_FARM, J_L_FINGER0, J_L_FOOT, J_L_HAND,
    J_L_THIGH, J_L_TOE, J_L_UARM, J_LEYE, J_NECK, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM,
    J_R_FINGER0, J_R_FOOT, J_R_HAND, J_R_THIGH, J_R_TOE, J_R_UARM, J_REYE, J_SPINE, J_SPINE1,
    J_SPINE2, LIVE_POSE_JOINTS,
};
use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub const HERO_MOTIONS_MANIFEST_JSON: &str =
    include_str!("../../assets/hero-motions-manifest.json");
pub const HERO_HOLD_REVISION: &str = "f80b04d384d4ec8922c88deada878c88597a3cf9";
pub const HERO_HOLD_LICENCE: &str = "CC-BY-4.0";
pub const HERO_MOTIONS_REVISION: &str = "acfbd6e18d3f928a83767fa677de1b390f52291d";
pub const HERO_MOTIONS_LICENCE: &str = "LicenseRef-CMU-Mocap";
pub const HERO_MOTIONS_CREDIT: &str =
    "HOLD: Humanoid Omniskill Loco-manipulation Dataset, RAI Institute & Boston Dynamics (CC-BY-4.0); jump supplement: CMU Graphics Lab Motion Capture Database (NSF EIA-0196217).";

/// Bump whenever retargeting, virtual-root smoothing, contact flags, or feature layout changes.
pub const HERO_DB_VERSION: u32 = 4;
/// Uniform database playback rate (Hz). 120 Hz HOLD captures are downsampled 2:1 to 60 Hz.
pub const HERO_DB_FPS: f32 = 60.0;
pub const HERO_DB_DT: f32 = 1.0 / HERO_DB_FPS;
/// Number of `MotionRegime` buckets.
pub const REGIME_COUNT: usize = 8;

/// 36-D pose-search feature vector:
///  0..6  : future local pos (x, z) at +0.20, +0.40, +0.60 s
///  6..12 : future local facing (fx, fz) at +0.20, +0.40, +0.60 s
/// 12..14 : past local pos (x, z) at -0.20 s
/// 14..20 : L/R foot local pos (x, y, z)
/// 20..26 : L/R foot local vel (vx, vy, vz)
/// 26..30 : L/R hand local (x, z) relative to thorax (matches arm-swing phase)
/// 30..32 : local hip horizontal velocity (vx, vz)
/// 32..34 : pelvis & spine2 axial yaw sin (matches torso/hip counter-rotation phase)
/// 34     : root horizontal speed magnitude
/// 35     : root yaw rate (rad/s)
pub const FEATURE_DIM: usize = 36;

/// Per-dimension importance weights applied on top of z-score normalization.
pub const FEATURE_WEIGHTS: [f32; FEATURE_DIM] = [
    // Future trajectory local positions (x, z) at +0.20 s, +0.40 s, +0.60 s
    1.45, 1.45, 1.30, 1.30, 1.05, 1.05,
    // Future trajectory local facing (fx, fz) at +0.20 s, +0.40 s, +0.60 s
    1.05, 1.05, 0.95, 0.95, 0.80, 0.80,
    // Past trajectory local position (x, z) at -0.20 s
    0.85, 0.85,
    // Left foot local pos (x, y, z), right foot local pos (x, y, z)
    0.95, 0.95, 0.95, 0.95, 0.95, 0.95,
    // Left foot local vel (vx, vy, vz), right foot local vel (vx, vy, vz)
    0.72, 0.72, 0.72, 0.72, 0.72, 0.72,
    // L/R hand local (x, z) relative to thorax — softly matches arm-swing phase on switches
    0.24, 0.34, 0.24, 0.34,
    // Local hip horizontal velocity (vx, vz)
    1.15, 1.15,
    // Pelvis & thorax axial counter-twist
    0.55, 0.55,
    // Root horizontal speed magnitude & yaw rate
    1.40, 0.95,
];

/// Trajectory sample offsets in frames at 60 fps: +0.20 s, +0.40 s, +0.60 s, -0.20 s.
pub const TRAJ_FUTURE_FRAMES: [isize; 3] = [12, 24, 36];
pub const TRAJ_PAST_FRAMES: isize = -12;

/// The 22 animated skeletal body joints stored per database frame.
pub const CORE_COUNT: usize = 22;
pub const CORE_BIP: [usize; CORE_COUNT] = [
    J_PELVIS, J_SPINE, J_SPINE1, J_SPINE2, J_NECK, J_HEAD,
    J_L_CLAV, J_L_UARM, J_L_FARM, J_L_HAND,
    J_R_CLAV, J_R_UARM, J_R_FARM, J_R_HAND,
    J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE,
    J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE,
];

/// Mirror swap table for the 22 core joints across the sagittal (YZ) plane.
pub const CORE_MIRROR: [usize; CORE_COUNT] = [
    0, 1, 2, 3, 4, 5,
    10, 11, 12, 13,
    6, 7, 8, 9,
    18, 19, 20, 21,
    14, 15, 16, 17,
];

static CACHE_ENABLED: AtomicBool = AtomicBool::new(true);

/// (`--no-hero-motions-cache`) Disable reading/writing the on-disk hero motion database cache.
pub fn set_cache_enabled(on: bool) {
    CACHE_ENABLED.store(on, Ordering::Relaxed);
}

pub fn cache_enabled() -> bool {
    CACHE_ENABLED.load(Ordering::Relaxed)
}

// ------------------------------------------------------------------ Manifest

#[derive(Clone, Debug, Deserialize)]
pub struct HeroManifestSource {
    pub dataset: String,
    pub revision: String,
    pub licence: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HeroManifestFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub clip: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub seconds: Option<f32>,
    #[serde(default)]
    pub fps: Option<f32>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HeroManifest {
    pub source: HeroManifestSource,
    pub credit: String,
    pub files: Vec<HeroManifestFile>,
}

impl HeroManifest {
    pub fn load() -> Result<Self> {
        let m: Self = serde_json::from_str(HERO_MOTIONS_MANIFEST_JSON)
            .context("native/assets/hero-motions-manifest.json")?;
        if m.source.licence != HERO_HOLD_LICENCE || m.source.revision != HERO_HOLD_REVISION {
            bail!(
                "hero motions manifest: unexpected primary licence ({}) or revision ({})",
                m.source.licence,
                m.source.revision
            );
        }
        Ok(m)
    }

    pub fn read(&self, root: &Path, rel: &str) -> Result<Vec<u8>> {
        if rel.is_empty()
            || rel.split('/').any(|c| {
                c.is_empty()
                    || c == "."
                    || c == ".."
                    || !c.chars().all(|ch| ch.is_ascii_alphanumeric() || "-_.".contains(ch))
            })
        {
            bail!("refused path {rel}");
        }
        let f = self
            .files
            .iter()
            .find(|f| f.path == rel)
            .ok_or_else(|| anyhow!("{rel} is not in hero-motions-manifest.json"))?;
        let p = rel.split('/').fold(root.to_path_buf(), |acc, c| acc.join(c));
        let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
        if bytes.len() as u64 != f.bytes {
            bail!("{rel}: {} bytes, manifest expects {}", bytes.len(), f.bytes);
        }
        let sha = eo_assets::glb::sha256_hex(&bytes);
        if sha != f.sha256 {
            bail!("{rel}: SHA-256 {sha} differs from manifest");
        }
        Ok(bytes)
    }
}

/// Resolve `<repo>/external/hero-motions` (or `EO_HERO_MOTIONS_ROOT`) when populated.
pub fn root_from_env() -> Option<PathBuf> {
    let p = eo_data::external::HERO_MOTIONS.root()?;
    (p.join("hold").join("LICENSE").is_file() && p.join("LICENSES.md").is_file()).then_some(p)
}

// ------------------------------------------------------------------ Data types

/// 8-regime locomotion taxonomy used by the bucketed chooser during pose search.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MotionRegime {
    Idle = 0,
    Walk = 1,
    Jog = 2,
    Run = 3,
    Sprint = 4,
    Stop = 5,
    TurnInPlace = 6,
    Jump = 7,
}

impl MotionRegime {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Idle,
            1 => Self::Walk,
            2 => Self::Jog,
            3 => Self::Run,
            4 => Self::Sprint,
            5 => Self::Stop,
            6 => Self::TurnInPlace,
            _ => Self::Jump,
        }
    }
}

/// Compact 22-joint cooked-space pose (pelvis position + delta-from-bind world quats)
/// in the frame's ground-projected virtual-root coordinate frame (`+Z` forward, `+Y` up, `+X` left).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CorePose {
    pub pelvis_pos: [f32; 3],
    pub dq: [[f32; 4]; CORE_COUNT],
}

impl Default for CorePose {
    fn default() -> Self {
        Self {
            pelvis_pos: [0.0, 0.95, 0.0],
            dq: [[0.0, 0.0, 0.0, 1.0]; CORE_COUNT],
        }
    }
}

impl CorePose {
    /// Interpolate between two core poses (bone lengths stay exact after `to_bip_pose` FK).
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        if t <= 1e-5 {
            return *self;
        }
        if t >= 1.0 - 1e-5 {
            return *other;
        }
        let p = Vec3::from(self.pelvis_pos).lerp(Vec3::from(other.pelvis_pos), t);
        let mut dq = [[0.0f32; 4]; CORE_COUNT];
        for i in 0..CORE_COUNT {
            let qa = Quat::from_array(self.dq[i]);
            let mut qb = Quat::from_array(other.dq[i]);
            if qa.dot(qb) < 0.0 {
                qb = -qb;
            }
            dq[i] = qa.slerp(qb, t).normalize().to_array();
        }
        Self { pelvis_pos: p.to_array(), dq }
    }

    /// Sagittal-plane (YZ) mirror: flips X, negates quaternion Y and Z components, swaps L/R joints.
    pub fn mirrored(&self) -> Self {
        let mut dq = [[0.0f32; 4]; CORE_COUNT];
        for i in 0..CORE_COUNT {
            let src = self.dq[CORE_MIRROR[i]];
            let q = Quat::from_xyzw(src[0], -src[1], -src[2], src[3]).normalize();
            dq[i] = q.to_array();
        }
        Self {
            pelvis_pos: [-self.pelvis_pos[0], self.pelvis_pos[1], self.pelvis_pos[2]],
            dq,
        }
    }

    /// Expand this 22-joint core pose into a full 55-joint `BipPose` with exact FK
    /// and clean bind-aligned head/finger subtrees.
    pub fn to_bip_pose(&self, bind: &[[f32; 3]]) -> BipPose {
        let mut out = BipPose::bind(bind);
        out.pos[J_PELVIS] = Vec3::from(self.pelvis_pos);
        for (ci, &bi) in CORE_BIP.iter().enumerate() {
            let q = Quat::from_array(self.dq[ci]);
            out.dq[bi] = if q.is_finite() && q.length_squared() > 1e-6 {
                q.normalize()
            } else {
                Quat::IDENTITY
            };
        }
        let q_head = out.dq[J_HEAD];
        out.dq[J_JAW] = q_head;
        out.dq[J_LEYE] = q_head;
        out.dq[J_REYE] = q_head;
        let q_lh = out.dq[J_L_HAND];
        for k in J_L_FINGER0..J_L_FINGER0 + 15 {
            out.dq[k] = q_lh;
        }
        let q_rh = out.dq[J_R_HAND];
        for k in J_R_FINGER0..J_R_FINGER0 + 15 {
            out.dq[k] = q_rh;
        }
        out.solve_fk(bind);
        out
    }
}

pub const FLAG_L_CONTACT: u8 = 1 << 0;
pub const FLAG_R_CONTACT: u8 = 1 << 1;
pub const FLAG_SEARCHABLE: u8 = 1 << 2;
pub const FLAG_STRAFE_OR_BACK: u8 = 1 << 3;
pub const FLAG_SHARP_TURN: u8 = 1 << 4;
pub const FLAG_L_TOE_ONLY: u8 = 1 << 5;
pub const FLAG_R_TOE_ONLY: u8 = 1 << 6;
pub const FLAG_PIVOT_CUT: u8 = 1 << 7;

/// Per-frame kinematic metadata paired 1:1 with `MotionDatabase::poses`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FrameMeta {
    pub clip_idx: u16,
    pub flags: u8,
    pub regime: u8,
    pub root_vel_xz: [f32; 2],
    pub root_yaw_rate: f32,
    pub stop_dist_m: f32,
    pub l_foot_pos: [f32; 3],
    pub r_foot_pos: [f32; 3],
    pub l_foot_vel: [f32; 3],
    pub r_foot_vel: [f32; 3],
    pub l_hand_xz: [f32; 2],
    pub r_hand_xz: [f32; 2],
    pub pelvis_twist: f32,
    pub spine_twist: f32,
}

impl FrameMeta {
    #[inline]
    pub fn l_contact(self) -> bool {
        self.flags & FLAG_L_CONTACT != 0
    }
    #[inline]
    pub fn r_contact(self) -> bool {
        self.flags & FLAG_R_CONTACT != 0
    }
    #[inline]
    pub fn l_toe_only(self) -> bool {
        self.flags & FLAG_L_TOE_ONLY != 0
    }
    #[inline]
    pub fn r_toe_only(self) -> bool {
        self.flags & FLAG_R_TOE_ONLY != 0
    }
    #[inline]
    pub fn searchable(self) -> bool {
        self.flags & FLAG_SEARCHABLE != 0
    }
    #[inline]
    pub fn strafe_or_back(self) -> bool {
        self.flags & FLAG_STRAFE_OR_BACK != 0
    }
    #[inline]
    pub fn sharp_turn(self) -> bool {
        self.flags & FLAG_SHARP_TURN != 0
    }
    #[inline]
    pub fn pivot_cut(self) -> bool {
        self.flags & FLAG_PIVOT_CUT != 0
    }
    #[inline]
    pub fn speed(self) -> f32 {
        self.root_vel_xz[0].hypot(self.root_vel_xz[1])
    }
    #[inline]
    pub fn regime_enum(self) -> MotionRegime {
        MotionRegime::from_u8(self.regime)
    }
}

/// Summary descriptor of one clip (original or mirrored) inside `MotionDatabase`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipSpan {
    pub name: String,
    pub role: String,
    pub mirrored: bool,
    pub start: u32,
    pub len: u32,
    pub mean_speed: f32,
}

/// Complete continuous pose-search database ready for real-time Motion Matching.
#[derive(Clone, Debug)]
pub struct MotionDatabase {
    pub version: u32,
    pub fps: f32,
    pub clips: Vec<ClipSpan>,
    pub poses: Vec<CorePose>,
    pub meta: Vec<FrameMeta>,
    /// Pre-normalized and importance-weighted feature vectors, 1:1 with `search_frames`.
    pub search_features: Vec<[f32; FEATURE_DIM]>,
    /// Global frame indices into `poses` / `meta` corresponding to each entry of `search_features`.
    pub search_frames: Vec<u32>,
    /// Indices into `search_features` / `search_frames`, partitioned by `MotionRegime as usize`.
    pub regime_buckets: [Vec<u32>; REGIME_COUNT],
    pub feat_mean: [f32; FEATURE_DIM],
    pub feat_inv_std: [f32; FEATURE_DIM],
    pub idle_pose: CorePose,
    pub bind: Vec<[f32; 3]>,
}

impl MotionDatabase {
    /// Sample a fractional frame index `frame_f` clamped inside its clip span.
    pub fn sample_pose(&self, frame_f: f32) -> (CorePose, FrameMeta) {
        if self.poses.is_empty() {
            return (self.idle_pose, empty_meta());
        }
        let max_i = (self.poses.len() - 1) as f32;
        let f = frame_f.clamp(0.0, max_i);
        let i0 = f.floor() as usize;
        let t = f - i0 as f32;
        let m0 = self.meta[i0];
        let span = &self.clips[m0.clip_idx as usize];
        let clip_end = (span.start + span.len).saturating_sub(1) as usize;
        let i1 = (i0 + 1).min(clip_end);
        let p = self.poses[i0].lerp(&self.poses[i1], t);
        (p, m0)
    }

    #[inline]
    pub fn normalize_query(&self, raw: &[f32; FEATURE_DIM]) -> [f32; FEATURE_DIM] {
        let mut out = [0.0f32; FEATURE_DIM];
        for d in 0..FEATURE_DIM {
            out[d] = (raw[d] - self.feat_mean[d]) * self.feat_inv_std[d] * FEATURE_WEIGHTS[d];
        }
        out
    }

    #[inline]
    pub fn span_of(&self, frame_idx: usize) -> &ClipSpan {
        &self.clips[self.meta[frame_idx].clip_idx as usize]
    }
}

fn build_regime_buckets(search_frames: &[u32], meta: &[FrameMeta]) -> [Vec<u32>; REGIME_COUNT] {
    let mut buckets: [Vec<u32>; REGIME_COUNT] = Default::default();
    for (si, &fi) in search_frames.iter().enumerate() {
        let r = (meta[fi as usize].regime as usize).min(REGIME_COUNT - 1);
        buckets[r].push(si as u32);
    }
    buckets
}

fn empty_meta() -> FrameMeta {
    FrameMeta {
        clip_idx: 0,
        flags: FLAG_L_CONTACT | FLAG_R_CONTACT,
        regime: MotionRegime::Idle as u8,
        root_vel_xz: [0.0, 0.0],
        root_yaw_rate: 0.0,
        stop_dist_m: -1.0,
        l_foot_pos: [0.09, 0.08, 0.0],
        r_foot_pos: [-0.09, 0.08, 0.0],
        l_foot_vel: [0.0; 3],
        r_foot_vel: [0.0; 3],
        l_hand_xz: [0.22, 0.02],
        r_hand_xz: [-0.22, 0.02],
        pelvis_twist: 0.0,
        spine_twist: 0.0,
    }
}

// ------------------------------------------------------------------ Shared clip extraction

pub(crate) struct ExtractedClip {
    pub(crate) name: String,
    pub(crate) role: String,
    pub(crate) poses: Vec<CorePose>,
    pub(crate) root_xz: Vec<[f32; 2]>,
    pub(crate) root_yaw: Vec<f32>,
    /// Ground-calibrated heel & toe world positions (y ≈ 0 when planted on ground!).
    pub(crate) l_heel_world: Vec<Vec3>,
    pub(crate) l_toe_world: Vec<Vec3>,
    pub(crate) r_heel_world: Vec<Vec3>,
    pub(crate) r_toe_world: Vec<Vec3>,
    pub(crate) l_foot_local: Vec<Vec3>,
    pub(crate) r_foot_local: Vec<Vec3>,
    pub(crate) l_hand_xz: Vec<[f32; 2]>,
    pub(crate) r_hand_xz: Vec<[f32; 2]>,
    pub(crate) elbow_deg: Vec<f32>,
    pub(crate) pelvis_twist: Vec<f32>,
    pub(crate) spine_twist: Vec<f32>,
}

#[inline]
fn wrap_angle_f32(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

#[inline]
fn axial_yaw_sin(q: Quat) -> f32 {
    let f = q * Vec3::Z;
    let h = f.x.hypot(f.z);
    if h > 1e-4 { (f.x / h).clamp(-1.0, 1.0) } else { 0.0 }
}

fn gaussian_smooth_1d(vals: &[f32], sigma: f32) -> Vec<f32> {
    let n = vals.len();
    if n <= 2 || sigma <= 0.1 {
        return vals.to_vec();
    }
    let rad = (sigma * 2.5).ceil() as isize;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let mut sum = 0.0f32;
        let mut wsum = 0.0f32;
        for d in -rad..=rad {
            let j = (i as isize + d).clamp(0, n as isize - 1) as usize;
            let w = (-0.5 * (d as f32 / sigma).powi(2)).exp();
            sum += vals[j] * w;
            wsum += w;
        }
        out[i] = sum / wsum.max(1e-6);
    }
    out
}

// ------------------------------------------------------------------ HOLD 120 Hz BVH Retargeting

/// Proper right-handed rotation from HOLD Z-up (`+X` right, `+Y` forward, `+Z` up)
/// to Earth Online cooked Y-up (`+X` left, `+Y` up, `+Z` forward):
/// `M = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]`, `det(M) = +1`.
#[inline]
fn hold_to_eo_quat() -> Quat {
    Quat::from_mat3(&Mat3::from_cols(Vec3::NEG_X, Vec3::Z, Vec3::Y)).normalize()
}

/// Convert a calibrated HOLD `SoleHeel_Estimated` / `SoleToe_Estimated` world orientation
/// (`+X` toe forward, `+Y` left, `+Z` up in HOLD space) directly into EO cooked world rotation
/// (`+X` left, `+Y` up, `+Z` forward), giving `Quat::IDENTITY` when the shoe lies dead flat!
#[inline]
fn hold_sole_world_to_eo_quat(r_sole_hold: Quat, q_conv: Quat) -> Quat {
    let eo_fwd = q_conv * (r_sole_hold * Vec3::X);
    let eo_left = q_conv * (r_sole_hold * Vec3::Y);
    let eo_up = q_conv * (r_sole_hold * Vec3::Z);
    Quat::from_mat3(&Mat3::from_cols(eo_left, eo_up, eo_fwd)).normalize()
}

#[derive(Clone, Copy, Debug)]
enum BvhCh {
    Tx,
    Ty,
    Tz,
    Rx,
    Ry,
    Rz,
}

struct BvhJoint {
    name: String,
    parent: Option<usize>,
    offset: Vec3,
    channels: Vec<BvhCh>,
    ch_start: usize,
}

fn parse_bvh_header(bytes: &[u8]) -> Result<(Vec<BvhJoint>, usize, f32, usize)> {
    let mut joints: Vec<BvhJoint> = Vec::with_capacity(32);
    let mut stack: Vec<isize> = Vec::with_capacity(16);
    let mut in_end = false;
    let mut pos = 0usize;
    let len = bytes.len();

    let next_line = |pos: &mut usize| -> Option<&str> {
        if *pos >= len {
            return None;
        }
        let start = *pos;
        while *pos < len && bytes[*pos] != b'\n' {
            *pos += 1;
        }
        let mut end = *pos;
        if *pos < len {
            *pos += 1;
        }
        if end > start && bytes[end - 1] == b'\r' {
            end -= 1;
        }
        std::str::from_utf8(&bytes[start..end]).ok()
    };

    let mut found_motion = false;
    while let Some(line) = next_line(&mut pos) {
        let mut it = line.split_whitespace();
        let Some(tok) = it.next() else { continue };
        match tok {
            "ROOT" | "JOINT" => {
                let name = it.next().ok_or_else(|| anyhow!("BVH missing joint name"))?.to_string();
                let parent = stack.last().copied().filter(|&p| p >= 0).map(|p| p as usize);
                let idx = joints.len();
                joints.push(BvhJoint { name, parent, offset: Vec3::ZERO, channels: Vec::new(), ch_start: 0 });
                stack.push(idx as isize);
                in_end = false;
            }
            "End" => {
                in_end = true;
                stack.push(-2);
            }
            "OFFSET" => {
                if !in_end
                    && let Some(&top) = stack.last()
                    && top >= 0
                {
                    let x: f32 = it.next().unwrap_or("0").parse().unwrap_or(0.0);
                    let y: f32 = it.next().unwrap_or("0").parse().unwrap_or(0.0);
                    let z: f32 = it.next().unwrap_or("0").parse().unwrap_or(0.0);
                    joints[top as usize].offset = Vec3::new(x, y, z);
                }
            }
            "CHANNELS" => {
                if let Some(&top) = stack.last()
                    && top >= 0
                {
                    let n: usize = it.next().unwrap_or("0").parse().unwrap_or(0);
                    let mut chs = Vec::with_capacity(n);
                    for _ in 0..n {
                        let c = match it.next().unwrap_or("") {
                            "Xposition" => BvhCh::Tx,
                            "Yposition" => BvhCh::Ty,
                            "Zposition" => BvhCh::Tz,
                            "Xrotation" => BvhCh::Rx,
                            "Yrotation" => BvhCh::Ry,
                            "Zrotation" => BvhCh::Rz,
                            other => bail!("unknown BVH channel {other}"),
                        };
                        chs.push(c);
                    }
                    joints[top as usize].channels = chs;
                }
            }
            "}" => {
                if let Some(top) = stack.pop()
                    && top == -2
                {
                    in_end = false;
                }
            }
            "MOTION" => {
                found_motion = true;
                break;
            }
            _ => {}
        }
    }
    if !found_motion {
        bail!("BVH missing MOTION section");
    }
    let mut ch_off = 0usize;
    for j in &mut joints {
        j.ch_start = ch_off;
        ch_off += j.channels.len();
    }
    let frames_line = next_line(&mut pos).ok_or_else(|| anyhow!("BVH missing Frames:"))?;
    let n_frames: usize = frames_line
        .split(':')
        .nth(1)
        .ok_or_else(|| anyhow!("malformed Frames line"))?
        .trim()
        .parse()?;
    let dt_line = next_line(&mut pos).ok_or_else(|| anyhow!("BVH missing Frame Time:"))?;
    let frame_time: f32 = dt_line
        .split(':')
        .nth(1)
        .ok_or_else(|| anyhow!("malformed Frame Time line"))?
        .trim()
        .parse()?;
    Ok((joints, n_frames, frame_time, pos))
}

/// Fast ASCII whitespace-separated float line parser (avoids String allocations).
fn parse_bvh_floats_fast(line: &[u8], out: &mut Vec<f32>) {
    out.clear();
    let mut i = 0usize;
    let n = line.len();
    while i < n {
        while i < n && line[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start = i;
        while i < n && !line[i].is_ascii_whitespace() {
            i += 1;
        }
        if let Ok(s) = std::str::from_utf8(&line[start..i])
            && let Ok(v) = s.parse::<f32>()
        {
            out.push(v);
        }
    }
}

/// HOLD joint -> Bip01 core joint mapping `(core_idx, hold_joint, hold_child_for_limb_align, bip_child)`.
const HOLD_MAP: [(usize, &str, &str, Option<usize>); CORE_COUNT] = [
    (0, "Hips", "", None),
    (1, "Spine", "", None),
    (2, "Spine2", "", None),
    (3, "Spine3", "", None),
    (4, "Neck1", "", None),
    (5, "Head", "", None),
    (6, "LeftShoulder", "", None),
    (7, "LeftArm", "LeftForeArm", Some(J_L_FARM)),
    (8, "LeftForeArm", "LeftHand", Some(J_L_HAND)),
    (9, "LeftHand", "", Some(J_L_FINGER0 + 6)), // aligned along +X in EO
    (10, "RightShoulder", "", None),
    (11, "RightArm", "RightForeArm", Some(J_R_FARM)),
    (12, "RightForeArm", "RightHand", Some(J_R_HAND)),
    (13, "RightHand", "", Some(J_R_FINGER0 + 6)), // aligned along -X in EO
    (14, "LeftUpLeg", "LeftLeg", Some(J_L_CALF)),
    (15, "LeftLeg", "LeftFoot", Some(J_L_FOOT)),
    (16, "LeftFoot", "", None),    // driven by calibrated LeftSoleHeel_Estimated!
    (17, "LeftToeBase", "", None), // driven by calibrated LeftSoleToe_Estimated!
    (18, "RightUpLeg", "RightLeg", Some(J_R_CALF)),
    (19, "RightLeg", "RightFoot", Some(J_R_FOOT)),
    (20, "RightFoot", "", None),    // driven by calibrated RightSoleHeel_Estimated!
    (21, "RightToeBase", "", None), // driven by calibrated RightSoleToe_Estimated!
];

/// Retarget one HOLD 120 Hz Vicon BVH clip onto the 55-joint Bip01 bind pose at 60 Hz,
/// using calibrated `SoleHeel_Estimated` / `SoleToe_Estimated` bones for exact flat-grounded
/// ankle & toe articulation and ground-truth heel/toe contact detection.
pub(crate) fn retarget_hold_bvh_clip(
    name: &str,
    role: &str,
    bytes: &[u8],
    bind: &[[f32; 3]],
) -> Result<ExtractedClip> {
    if bind.len() < LIVE_POSE_JOINTS {
        bail!("retarget_hold_bvh_clip: bind has {} joints, need {LIVE_POSE_JOINTS}", bind.len());
    }
    let (joints, n_src_frames, frame_time, mut cursor) = parse_bvh_header(bytes)?;
    let n_joints = joints.len();
    let total_ch: usize = joints.iter().map(|j| j.channels.len()).sum();
    let jmap: HashMap<&str, usize> = joints.iter().enumerate().map(|(i, j)| (j.name.as_str(), i)).collect();

    let q_conv = hold_to_eo_quat();
    let q_conv_inv = q_conv.inverse();

    // Rest FK in EO coordinates (BVH zero angles = exact T-pose rest!).
    let mut rest_p_eo = vec![Vec3::ZERO; n_joints];
    for i in 0..n_joints {
        let off_eo = q_conv * joints[i].offset;
        rest_p_eo[i] = match joints[i].parent {
            Some(p) => rest_p_eo[p] + off_eo,
            None => off_eo,
        };
    }

    let hips_i = *jmap.get("Hips").ok_or_else(|| anyhow!("{name}: missing Hips"))?;
    let l_heel_i = *jmap.get("LeftSoleHeel_Estimated").ok_or_else(|| anyhow!("{name}: missing LeftSoleHeel_Estimated"))?;
    let l_toe_sole_i = *jmap.get("LeftSoleToe_Estimated").ok_or_else(|| anyhow!("{name}: missing LeftSoleToe_Estimated"))?;
    let r_heel_i = *jmap.get("RightSoleHeel_Estimated").ok_or_else(|| anyhow!("{name}: missing RightSoleHeel_Estimated"))?;
    let r_toe_sole_i = *jmap.get("RightSoleToe_Estimated").ok_or_else(|| anyhow!("{name}: missing RightSoleToe_Estimated"))?;

    let mut src_idx = [0usize; CORE_COUNT];
    let mut align = [Quat::IDENTITY; CORE_COUNT];
    for &(ci, hname, hchild, bip_child) in &HOLD_MAP {
        let s = *jmap.get(hname).ok_or_else(|| anyhow!("{name}: missing HOLD joint {hname}"))?;
        src_idx[ci] = s;
        if ci == 9 || ci == 13 {
            // Align Bip01 hand->middle-finger direction to HOLD's horizontal T-pose hand axis (+X left, -X right).
            if let Some(bc) = bip_child {
                let bi = CORE_BIP[ci];
                let db = (Vec3::from(bind[bc]) - Vec3::from(bind[bi])).normalize_or_zero();
                let ds = if ci == 9 { Vec3::X } else { Vec3::NEG_X };
                if db.length_squared() > 0.5 {
                    align[ci] = Quat::from_rotation_arc(db, ds);
                }
            }
        } else if !hchild.is_empty()
            && let Some(bc) = bip_child
            && let Some(&sc) = jmap.get(hchild)
        {
            let bi = CORE_BIP[ci];
            let db = (Vec3::from(bind[bc]) - Vec3::from(bind[bi])).normalize_or_zero();
            let ds = (rest_p_eo[sc] - rest_p_eo[s]).normalize_or_zero();
            if db.length_squared() > 0.5 && ds.length_squared() > 0.5 {
                align[ci] = Quat::from_rotation_arc(db, ds);
            }
        }
    }

    // Exact anatomical leg-length scaling between HOLD actor and Bip01 avatar.
    let lu = *jmap.get("LeftUpLeg").unwrap();
    let ll = *jmap.get("LeftLeg").unwrap();
    let lf = *jmap.get("LeftFoot").unwrap();
    let ru = *jmap.get("RightUpLeg").unwrap();
    let rl = *jmap.get("RightLeg").unwrap();
    let rf = *jmap.get("RightFoot").unwrap();
    let hold_leg = 0.5
        * ((rest_p_eo[ll] - rest_p_eo[lu]).length()
            + (rest_p_eo[lf] - rest_p_eo[ll]).length()
            + (rest_p_eo[rl] - rest_p_eo[ru]).length()
            + (rest_p_eo[rf] - rest_p_eo[rl]).length())
        .max(0.4);
    let bip_leg = 0.5
        * ((Vec3::from(bind[J_L_CALF]) - Vec3::from(bind[J_L_THIGH])).length()
            + (Vec3::from(bind[J_L_FOOT]) - Vec3::from(bind[J_L_CALF])).length()
            + (Vec3::from(bind[J_R_CALF]) - Vec3::from(bind[J_R_THIGH])).length()
            + (Vec3::from(bind[J_R_FOOT]) - Vec3::from(bind[J_R_CALF])).length())
        .max(0.4);
    let hip_scale = (bip_leg / hold_leg).clamp(0.80, 1.25);

    let src_fps = if frame_time > 1e-4 { 1.0 / frame_time } else { 120.0 };
    let stride = (src_fps / HERO_DB_FPS).round().max(1.0) as usize;
    let est_out = n_src_frames / stride + 1;

    let mut world_poses: Vec<CorePose> = Vec::with_capacity(est_out);
    let mut raw_x: Vec<f32> = Vec::with_capacity(est_out);
    let mut raw_z: Vec<f32> = Vec::with_capacity(est_out);
    let mut raw_yaw: Vec<f32> = Vec::with_capacity(est_out);
    let mut lh_w: Vec<Vec3> = Vec::with_capacity(est_out);
    let mut lt_w: Vec<Vec3> = Vec::with_capacity(est_out);
    let mut rh_w: Vec<Vec3> = Vec::with_capacity(est_out);
    let mut rt_w: Vec<Vec3> = Vec::with_capacity(est_out);

    let mut wp = vec![Vec3::ZERO; n_joints];
    let mut wr = vec![Quat::IDENTITY; n_joints];
    let mut vals: Vec<f32> = Vec::with_capacity(total_ch + 4);

    let len = bytes.len();
    let mut src_f = 0usize;
    while cursor < len && src_f < n_src_frames {
        let start = cursor;
        while cursor < len && bytes[cursor] != b'\n' {
            cursor += 1;
        }
        let mut end = cursor;
        if cursor < len {
            cursor += 1;
        }
        if end > start && bytes[end - 1] == b'\r' {
            end -= 1;
        }
        let keep = src_f % stride == 0;
        src_f += 1;
        if !keep || end <= start {
            continue;
        }
        parse_bvh_floats_fast(&bytes[start..end], &mut vals);
        if vals.len() < total_ch {
            continue;
        }

        // Exact BVH FK (parent precedes child in BVH tree order).
        for i in 0..n_joints {
            let j = &joints[i];
            let mut t = Vec3::ZERO;
            let mut q = Quat::IDENTITY;
            for (k, &ch) in j.channels.iter().enumerate() {
                let v = vals[j.ch_start + k];
                match ch {
                    BvhCh::Tx => t.x = v,
                    BvhCh::Ty => t.y = v,
                    BvhCh::Tz => t.z = v,
                    BvhCh::Rx => q = q * Quat::from_rotation_x(v.to_radians()),
                    BvhCh::Ry => q = q * Quat::from_rotation_y(v.to_radians()),
                    BvhCh::Rz => q = q * Quat::from_rotation_z(v.to_radians()),
                }
            }
            let local_p = j.offset + t;
            match j.parent {
                Some(p) => {
                    wp[i] = wp[p] + wr[p] * local_p;
                    wr[i] = (wr[p] * q).normalize();
                }
                None => {
                    wp[i] = local_p;
                    wr[i] = q.normalize();
                }
            }
        }

        // Convert world rotations to EO cooked space (`dq` relative to Bip01 bind).
        let mut dq = [[0.0f32; 4]; CORE_COUNT];
        for ci in 0..CORE_COUNT {
            let q_eo = match ci {
                16 => hold_sole_world_to_eo_quat(wr[l_heel_i], q_conv),
                17 => hold_sole_world_to_eo_quat(wr[l_toe_sole_i], q_conv),
                20 => hold_sole_world_to_eo_quat(wr[r_heel_i], q_conv),
                21 => hold_sole_world_to_eo_quat(wr[r_toe_sole_i], q_conv),
                _ => {
                    let s = src_idx[ci];
                    let r_eo = (q_conv * wr[s] * q_conv_inv).normalize();
                    (r_eo * align[ci]).normalize()
                }
            };
            dq[ci] = q_eo.to_array();
        }
        // Softly damp clavicles toward Spine2 (thorax): preserves natural athletic shoulder
        // counter-swing while preventing mesh pinching on narrow Rocketbox collars.
        let q_spine2 = Quat::from_array(dq[3]);
        for ci in [6usize, 10usize] {
            let mut q_clav = Quat::from_array(dq[ci]);
            if q_spine2.dot(q_clav) < 0.0 {
                q_clav = -q_clav;
            }
            dq[ci] = q_spine2.slerp(q_clav, 0.42).normalize().to_array();
        }

        let pelvis_eo = (q_conv * wp[hips_i]) * hip_scale;
        let pose_w = CorePose { pelvis_pos: pelvis_eo.to_array(), dq };
        let bip_w = pose_w.to_bip_pose(bind);

        // Smooth horizontal forward facing from pelvis + shoulders.
        let hip_lat = bip_w.pos[J_L_THIGH] - bip_w.pos[J_R_THIGH];
        let sh_lat = bip_w.pos[J_L_UARM] - bip_w.pos[J_R_UARM];
        let hip_fwd = Vec3::new(hip_lat.x, 0.0, hip_lat.z).cross(Vec3::Y).normalize_or(Vec3::Z);
        let sh_fwd = Vec3::new(sh_lat.x, 0.0, sh_lat.z).cross(Vec3::Y).normalize_or(hip_fwd);
        let fwd = (hip_fwd * 0.65 + sh_fwd * 0.35).normalize_or(Vec3::Z);
        let yaw = fwd.x.atan2(fwd.z);

        world_poses.push(pose_w);
        raw_x.push(pelvis_eo.x);
        raw_z.push(pelvis_eo.z);
        raw_yaw.push(yaw);
        lh_w.push((q_conv * wp[l_heel_i]) * hip_scale);
        lt_w.push((q_conv * wp[l_toe_sole_i]) * hip_scale);
        rh_w.push((q_conv * wp[r_heel_i]) * hip_scale);
        rt_w.push((q_conv * wp[r_toe_sole_i]) * hip_scale);
    }

    let n = world_poses.len();
    if n < 16 {
        bail!("{name}: too few frames ({n})");
    }

    // Calibrate sole ground height from 5th-percentile lowest calibrated sole contact point,
    // AND calibrate pelvis height so Bip01's standing lowest ankle aligns with `bind_ankle_y`.
    let mut sole_ys: Vec<f32> = (0..n)
        .map(|i| lh_w[i].y.min(lt_w[i].y).min(rh_w[i].y).min(rt_w[i].y))
        .collect();
    sole_ys.sort_by(|a, b| a.total_cmp(b));
    let sole_floor_y = sole_ys[sole_ys.len() / 20];

    let bind_ankle_y = bind[J_L_FOOT][1].min(bind[J_R_FOOT][1]);
    let mut ankle_ys: Vec<f32> = Vec::with_capacity(n);
    for p in &world_poses {
        let bp = p.to_bip_pose(bind);
        ankle_ys.push(bp.pos[J_L_FOOT].y.min(bp.pos[J_R_FOOT].y));
    }
    ankle_ys.sort_by(|a, b| a.total_cmp(b));
    let ground_ankle_y = ankle_ys[ankle_ys.len() / 12];
    let y_shift = (bind_ankle_y - ground_ankle_y).clamp(-0.6, 0.6);

    finalize_extracted_clip(
        name,
        role,
        &world_poses,
        &raw_x,
        &raw_z,
        &raw_yaw,
        y_shift,
        &lh_w,
        &lt_w,
        &rh_w,
        &rt_w,
        sole_floor_y,
        bind,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_extracted_clip(
    name: &str,
    role: &str,
    world_poses: &[CorePose],
    rx: &[f32],
    rz: &[f32],
    raw_yaw: &[f32],
    y_shift: f32,
    lh_raw: &[Vec3],
    lt_raw: &[Vec3],
    rh_raw: &[Vec3],
    rt_raw: &[Vec3],
    sole_floor_y: f32,
    bind: &[[f32; 3]],
) -> Result<ExtractedClip> {
    let n = world_poses.len();
    let mut ryaw_unwrap = vec![0.0f32; n];
    ryaw_unwrap[0] = raw_yaw[0];
    for i in 1..n {
        let d = wrap_angle_f32(raw_yaw[i] - raw_yaw[i - 1]);
        ryaw_unwrap[i] = ryaw_unwrap[i - 1] + d;
    }

    // Smooth ground-projected virtual simulation root (keeps natural lateral pelvic sway!).
    let sx = gaussian_smooth_1d(rx, 5.5);
    let sz = gaussian_smooth_1d(rz, 5.5);
    let syaw = gaussian_smooth_1d(&ryaw_unwrap, 4.5);

    let mut local_poses = Vec::with_capacity(n);
    let mut root_xz = Vec::with_capacity(n);
    let mut root_yaw = Vec::with_capacity(n);
    let mut lh_world = Vec::with_capacity(n);
    let mut lt_world = Vec::with_capacity(n);
    let mut rh_world = Vec::with_capacity(n);
    let mut rt_world = Vec::with_capacity(n);
    let mut lf_local = Vec::with_capacity(n);
    let mut rf_local = Vec::with_capacity(n);
    let mut lh_xz = Vec::with_capacity(n);
    let mut rh_xz = Vec::with_capacity(n);
    let mut elbow_deg = Vec::with_capacity(n);
    let mut p_twist = Vec::with_capacity(n);
    let mut s_twist = Vec::with_capacity(n);

    for i in 0..n {
        let rpos = Vec3::new(sx[i], 0.0, sz[i]);
        let r_inv = Quat::from_rotation_y(-syaw[i]);
        let mut p = world_poses[i];
        p.pelvis_pos[1] += y_shift;
        let rel_pelvis = r_inv * (Vec3::from(p.pelvis_pos) - rpos);
        p.pelvis_pos = rel_pelvis.to_array();
        for ci in 0..CORE_COUNT {
            let q = (r_inv * Quat::from_array(p.dq[ci])).normalize();
            p.dq[ci] = q.to_array();
        }
        let bip_l = p.to_bip_pose(bind);
        let chest = bip_l.pos[J_SPINE2];

        local_poses.push(p);
        root_xz.push([sx[i], sz[i]]);
        root_yaw.push(syaw[i]);
        lh_world.push(Vec3::new(lh_raw[i].x, lh_raw[i].y - sole_floor_y, lh_raw[i].z));
        lt_world.push(Vec3::new(lt_raw[i].x, lt_raw[i].y - sole_floor_y, lt_raw[i].z));
        rh_world.push(Vec3::new(rh_raw[i].x, rh_raw[i].y - sole_floor_y, rh_raw[i].z));
        rt_world.push(Vec3::new(rt_raw[i].x, rt_raw[i].y - sole_floor_y, rt_raw[i].z));
        lf_local.push(bip_l.pos[J_L_FOOT]);
        rf_local.push(bip_l.pos[J_R_FOOT]);
        lh_xz.push([bip_l.pos[J_L_HAND].x - chest.x, bip_l.pos[J_L_HAND].z - chest.z]);
        rh_xz.push([bip_l.pos[J_R_HAND].x - chest.x, bip_l.pos[J_R_HAND].z - chest.z]);
        let l_u = (bip_l.pos[J_L_UARM] - bip_l.pos[J_L_FARM]).normalize_or(Vec3::Y);
        let l_f = (bip_l.pos[J_L_HAND] - bip_l.pos[J_L_FARM]).normalize_or(Vec3::NEG_Y);
        let r_u = (bip_l.pos[J_R_UARM] - bip_l.pos[J_R_FARM]).normalize_or(Vec3::Y);
        let r_f = (bip_l.pos[J_R_HAND] - bip_l.pos[J_R_FARM]).normalize_or(Vec3::NEG_Y);
        let l_ang = l_u.dot(l_f).clamp(-1.0, 1.0).acos().to_degrees();
        let r_ang = r_u.dot(r_f).clamp(-1.0, 1.0).acos().to_degrees();
        elbow_deg.push(0.5 * (l_ang + r_ang));
        p_twist.push(axial_yaw_sin(bip_l.dq[J_PELVIS]));
        s_twist.push(axial_yaw_sin(bip_l.dq[J_SPINE2]));
    }

    Ok(ExtractedClip {
        name: name.to_string(),
        role: role.to_string(),
        poses: local_poses,
        root_xz,
        root_yaw,
        l_heel_world: lh_world,
        l_toe_world: lt_world,
        r_heel_world: rh_world,
        r_toe_world: rt_world,
        l_foot_local: lf_local,
        r_foot_local: rf_local,
        l_hand_xz: lh_xz,
        r_hand_xz: rh_xz,
        elbow_deg,
        pelvis_twist: p_twist,
        spine_twist: s_twist,
    })
}

// ------------------------------------------------------------------ CMU GLB Retargeting (Jumps)

const CMU_MAP: [(usize, &str, &str, Option<usize>); CORE_COUNT] = [
    (0, "root", "", None),
    (1, "lowerback", "", None),
    (2, "upperback", "", None),
    (3, "thorax", "", None),
    (4, "upperneck", "", None),
    (5, "head", "", None),
    (6, "lclavicle", "", None),
    (7, "lhumerus", "lradius", Some(J_L_FARM)),
    (8, "lradius", "lwrist", Some(J_L_HAND)),
    (9, "lhand", "lfingers", Some(J_L_FINGER0 + 6)),
    (10, "rclavicle", "", None),
    (11, "rhumerus", "rradius", Some(J_R_FARM)),
    (12, "rradius", "rwrist", Some(J_R_HAND)),
    (13, "rhand", "rfingers", Some(J_R_FINGER0 + 6)),
    (14, "lfemur", "ltibia", Some(J_L_CALF)),
    (15, "ltibia", "lfoot", Some(J_L_FOOT)),
    (16, "lfoot", "", None),
    (17, "ltoes", "", None),
    (18, "rfemur", "rtibia", Some(J_R_CALF)),
    (19, "rtibia", "rfoot", Some(J_R_FOOT)),
    (20, "rfoot", "", None),
    (21, "rtoes", "", None),
];

fn fk_cmu(nodes: &[RestNode], order: &[usize], local_t: &[Vec3], local_r: &[Quat]) -> (Vec<Vec3>, Vec<Quat>) {
    let n = nodes.len();
    let mut wp = vec![Vec3::ZERO; n];
    let mut wr = vec![Quat::IDENTITY; n];
    for &i in order {
        match nodes[i].parent {
            Some(p) => {
                wp[i] = wp[p] + wr[p] * (local_t[i] * nodes[p].s);
                wr[i] = (wr[p] * local_r[i]).normalize();
            }
            None => {
                wp[i] = local_t[i];
                wr[i] = local_r[i].normalize();
            }
        }
    }
    (wp, wr)
}

pub(crate) fn retarget_cmu_clip(
    name: &str,
    role: &str,
    nodes: &[RestNode],
    clip: &Clip,
    bind: &[[f32; 3]],
) -> Result<ExtractedClip> {
    if bind.len() < LIVE_POSE_JOINTS {
        bail!("retarget_cmu_clip: bind has {} joints, need {LIVE_POSE_JOINTS}", bind.len());
    }
    let nidx: HashMap<&str, usize> = nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let order = topo_nodes(nodes);
    let root_i = *nidx.get("root").ok_or_else(|| anyhow!("{name}: missing root"))?;
    let rest_t: Vec<Vec3> = nodes.iter().map(|n| n.t).collect();
    let rest_r: Vec<Quat> = nodes.iter().map(|n| n.r).collect();
    let (rest_p, rest_w) = fk_cmu(nodes, &order, &rest_t, &rest_r);

    let mut src_idx = [0usize; CORE_COUNT];
    let mut align = [Quat::IDENTITY; CORE_COUNT];

    let l_calf_rest = (*nidx.get("lfoot").ok_or_else(|| anyhow!("{name}: no lfoot"))?, *nidx.get("ltibia").ok_or_else(|| anyhow!("{name}: no ltibia"))?);
    let r_calf_rest = (*nidx.get("rfoot").ok_or_else(|| anyhow!("{name}: no rfoot"))?, *nidx.get("rtibia").ok_or_else(|| anyhow!("{name}: no rtibia"))?);
    let l_shin_dir = (rest_p[l_calf_rest.0] - rest_p[l_calf_rest.1]).normalize_or(Vec3::NEG_Y);
    let r_shin_dir = (rest_p[r_calf_rest.0] - rest_p[r_calf_rest.1]).normalize_or(Vec3::NEG_Y);
    let l_foot_unroll = Quat::from_rotation_arc(Vec3::NEG_Y, l_shin_dir);
    let r_foot_unroll = Quat::from_rotation_arc(Vec3::NEG_Y, r_shin_dir);

    for &(ci, cname, cchild, bip_child) in &CMU_MAP {
        let s = *nidx.get(cname).ok_or_else(|| anyhow!("{name}: missing CMU joint {cname}"))?;
        src_idx[ci] = s;
        if ci == 16 || ci == 17 {
            align[ci] = l_foot_unroll;
        } else if ci == 20 || ci == 21 {
            align[ci] = r_foot_unroll;
        } else if !cchild.is_empty()
            && let Some(bc) = bip_child
            && let Some(&sc) = nidx.get(cchild)
        {
            let bi = CORE_BIP[ci];
            let db = (Vec3::from(bind[bc]) - Vec3::from(bind[bi])).normalize_or_zero();
            let ds = (rest_p[sc] - rest_p[s]).normalize_or_zero();
            if db.length_squared() > 0.5 && ds.length_squared() > 0.5 {
                align[ci] = Quat::from_rotation_arc(db, ds);
            }
        }
    }

    let mut rot_ch: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut trn_ch: Vec<Option<usize>> = vec![None; nodes.len()];
    for (ci, ch) in clip.channels.iter().enumerate() {
        if let Some(&ni) = nidx.get(ch.node.as_str()) {
            match ch.path {
                0 => trn_ch[ni] = Some(ci),
                1 => rot_ch[ni] = Some(ci),
                _ => {}
            }
        }
    }

    let l_femur_i = *nidx.get("lfemur").ok_or_else(|| anyhow!("{name}: no lfemur"))?;
    let r_femur_i = *nidx.get("rfemur").ok_or_else(|| anyhow!("{name}: no rfemur"))?;
    let cmu_leg = (0.5
        * ((rest_p[l_calf_rest.1] - rest_p[l_femur_i]).length()
            + (rest_p[l_calf_rest.0] - rest_p[l_calf_rest.1]).length()
            + (rest_p[r_calf_rest.1] - rest_p[r_femur_i]).length()
            + (rest_p[r_calf_rest.0] - rest_p[r_calf_rest.1]).length()))
    .max(0.4);
    let bip_leg = (0.5
        * ((Vec3::from(bind[J_L_CALF]) - Vec3::from(bind[J_L_THIGH])).length()
            + (Vec3::from(bind[J_L_FOOT]) - Vec3::from(bind[J_L_CALF])).length()
            + (Vec3::from(bind[J_R_CALF]) - Vec3::from(bind[J_R_THIGH])).length()
            + (Vec3::from(bind[J_R_FOOT]) - Vec3::from(bind[J_R_CALF])).length()))
    .max(0.4);
    let hip_scale = (bip_leg / cmu_leg).clamp(0.75, 1.35);

    let total_frames = ((clip.duration * HERO_DB_FPS).round() as usize).max(2);
    let mut world_poses: Vec<CorePose> = Vec::with_capacity(total_frames);
    let mut raw_x = Vec::with_capacity(total_frames);
    let mut raw_z = Vec::with_capacity(total_frames);
    let mut raw_yaw = Vec::with_capacity(total_frames);
    let mut l_foot_w = Vec::with_capacity(total_frames);
    let mut l_toe_w = Vec::with_capacity(total_frames);
    let mut r_foot_w = Vec::with_capacity(total_frames);
    let mut r_toe_w = Vec::with_capacity(total_frames);
    let mut is_tpose = Vec::with_capacity(total_frames);

    let mut local_t = rest_t.clone();
    let mut local_r = rest_r.clone();

    for f in 0..total_frames {
        let t_sec = (f as f32 * HERO_DB_DT).min(clip.duration);
        for i in 0..nodes.len() {
            local_t[i] = match trn_ch[i] {
                Some(ci) => {
                    let v = clip.sample(&clip.channels[ci], t_sec);
                    Vec3::new(v[0], v[1], v[2])
                }
                None => rest_t[i],
            };
            local_r[i] = match rot_ch[i] {
                Some(ci) => Quat::from_array(clip.sample(&clip.channels[ci], t_sec)).normalize(),
                None => rest_r[i],
            };
        }
        let (wp, wr) = fk_cmu(nodes, &order, &local_t, &local_r);

        let mut dq = [[0.0f32; 4]; CORE_COUNT];
        for ci in 0..CORE_COUNT {
            let s = src_idx[ci];
            let delta = (wr[s] * rest_w[s].inverse()).normalize();
            dq[ci] = (delta * align[ci]).normalize().to_array();
        }
        let q_spine2 = Quat::from_array(dq[3]);
        for ci in [6usize, 10usize] {
            let mut q_clav = Quat::from_array(dq[ci]);
            if q_spine2.dot(q_clav) < 0.0 {
                q_clav = -q_clav;
            }
            dq[ci] = q_spine2.slerp(q_clav, 0.22).normalize().to_array();
        }
        let pelvis_world = wp[root_i] * hip_scale;
        let pose_w = CorePose { pelvis_pos: pelvis_world.to_array(), dq };
        let bip_w = pose_w.to_bip_pose(bind);

        let hip_lat = bip_w.pos[J_L_THIGH] - bip_w.pos[J_R_THIGH];
        let sh_lat = bip_w.pos[J_L_UARM] - bip_w.pos[J_R_UARM];
        let hip_fwd = Vec3::new(hip_lat.x, 0.0, hip_lat.z).cross(Vec3::Y).normalize_or(Vec3::Z);
        let sh_fwd = Vec3::new(sh_lat.x, 0.0, sh_lat.z).cross(Vec3::Y).normalize_or(hip_fwd);
        let fwd = (hip_fwd * 0.65 + sh_fwd * 0.35).normalize_or(Vec3::Z);
        let yaw = fwd.x.atan2(fwd.z);

        let sh_axis = Vec3::new(sh_lat.x, 0.0, sh_lat.z).normalize_or(Vec3::X);
        let lu_dir = (bip_w.pos[J_L_FARM] - bip_w.pos[J_L_UARM]).normalize_or(Vec3::NEG_Y);
        let ru_dir = (bip_w.pos[J_R_FARM] - bip_w.pos[J_R_UARM]).normalize_or(Vec3::NEG_Y);
        let tpose = (lu_dir.dot(sh_axis) > 0.72 && lu_dir.y > -0.35)
            || (ru_dir.dot(-sh_axis) > 0.72 && ru_dir.y > -0.35);

        world_poses.push(pose_w);
        raw_x.push(pelvis_world.x);
        raw_z.push(pelvis_world.z);
        raw_yaw.push(yaw);
        l_foot_w.push(bip_w.pos[J_L_FOOT]);
        l_toe_w.push(bip_w.pos[J_L_TOE]);
        r_foot_w.push(bip_w.pos[J_R_FOOT]);
        r_toe_w.push(bip_w.pos[J_R_TOE]);
        is_tpose.push(tpose);
    }

    let mut first = 0usize;
    while first < total_frames && (first < 2 || is_tpose[first]) {
        first += 1;
    }
    let mut last = total_frames;
    while last > first && (last > total_frames.saturating_sub(2) || is_tpose[last - 1]) {
        last -= 1;
    }
    if last.saturating_sub(first) < 16 {
        bail!("{name}: too few valid frames after T-pose trimming ({first}..{last})");
    }

    let bind_ankle_y = bind[J_L_FOOT][1].min(bind[J_R_FOOT][1]);
    let mut foot_ys: Vec<f32> = (first..last).map(|i| l_foot_w[i].y.min(r_foot_w[i].y)).collect();
    foot_ys.sort_by(|a, b| a.total_cmp(b));
    let ground_ankle_y = foot_ys[foot_ys.len() / 10];
    let y_shift = (bind_ankle_y - ground_ankle_y).clamp(-1.5, 1.5);

    let lh: Vec<Vec3> = l_foot_w[first..last].iter().map(|&v| Vec3::new(v.x, v.y - ground_ankle_y, v.z)).collect();
    let lt: Vec<Vec3> = l_toe_w[first..last].iter().map(|&v| Vec3::new(v.x, v.y - ground_ankle_y + 0.04, v.z)).collect();
    let rh: Vec<Vec3> = r_foot_w[first..last].iter().map(|&v| Vec3::new(v.x, v.y - ground_ankle_y, v.z)).collect();
    let rt: Vec<Vec3> = r_toe_w[first..last].iter().map(|&v| Vec3::new(v.x, v.y - ground_ankle_y + 0.04, v.z)).collect();

    finalize_extracted_clip(
        name,
        role,
        &world_poses[first..last],
        &raw_x[first..last],
        &raw_z[first..last],
        &raw_yaw[first..last],
        y_shift,
        &lh,
        &lt,
        &rh,
        &rt,
        0.0,
        bind,
    )
}

fn mirror_extracted(c: &ExtractedClip) -> ExtractedClip {
    ExtractedClip {
        name: format!("{}_mirror", c.name),
        role: c.role.clone(),
        poses: c.poses.iter().map(CorePose::mirrored).collect(),
        root_xz: c.root_xz.iter().map(|&[x, z]| [-x, z]).collect(),
        root_yaw: c.root_yaw.iter().map(|&y| -y).collect(),
        l_heel_world: c.r_heel_world.iter().map(|&v| Vec3::new(-v.x, v.y, v.z)).collect(),
        l_toe_world: c.r_toe_world.iter().map(|&v| Vec3::new(-v.x, v.y, v.z)).collect(),
        r_heel_world: c.l_heel_world.iter().map(|&v| Vec3::new(-v.x, v.y, v.z)).collect(),
        r_toe_world: c.l_toe_world.iter().map(|&v| Vec3::new(-v.x, v.y, v.z)).collect(),
        l_foot_local: c.r_foot_local.iter().map(|&v| Vec3::new(-v.x, v.y, v.z)).collect(),
        r_foot_local: c.l_foot_local.iter().map(|&v| Vec3::new(-v.x, v.y, v.z)).collect(),
        l_hand_xz: c.r_hand_xz.iter().map(|&[x, z]| [-x, z]).collect(),
        r_hand_xz: c.l_hand_xz.iter().map(|&[x, z]| [-x, z]).collect(),
        elbow_deg: c.elbow_deg.clone(),
        pelvis_twist: c.pelvis_twist.iter().map(|&v| -v).collect(),
        spine_twist: c.spine_twist.iter().map(|&v| -v).collect(),
    }
}

fn classify_regime(
    role: &str,
    speed: f32,
    yaw_rate: f32,
    accel: f32,
    stop_dist: f32,
    is_jog_gait: bool,
) -> MotionRegime {
    if role == "jump" {
        return MotionRegime::Jump;
    }
    if role == "turn_in_place" {
        return if speed < 0.45 { MotionRegime::TurnInPlace } else { MotionRegime::Walk };
    }
    if stop_dist >= 0.0 && speed >= 0.25 && (role.contains("stop") || (accel < -0.55 && stop_dist < 1.8)) {
        return MotionRegime::Stop;
    }
    if speed < 0.20 {
        if yaw_rate.abs() > 0.45 {
            MotionRegime::TurnInPlace
        } else {
            MotionRegime::Idle
        }
    } else if speed < 2.25 && !is_jog_gait {
        MotionRegime::Walk
    } else if speed < 3.65 {
        MotionRegime::Jog
    } else if speed < 5.05 {
        MotionRegime::Run
    } else {
        MotionRegime::Sprint
    }
}

fn detect_sole_contact(pts: &[Vec3], height_thresh: f32, speed_thresh: f32) -> Vec<bool> {
    let n = pts.len();
    let mut raw = vec![false; n];
    for i in 0..n {
        let i0 = i.saturating_sub(1);
        let i1 = (i + 1).min(n - 1);
        let dt = ((i1 - i0) as f32 * HERO_DB_DT).max(HERO_DB_DT);
        let dx = pts[i1].x - pts[i0].x;
        let dz = pts[i1].z - pts[i0].z;
        let spd_xz = dx.hypot(dz) / dt;
        raw[i] = spd_xz < speed_thresh && pts[i].y < height_thresh;
    }
    // Close brief 1..2 frame gaps so contacts never chatter.
    let mut closed = raw.clone();
    for i in 1..n.saturating_sub(1) {
        if !closed[i] && raw[i - 1] && raw[i + 1] {
            closed[i] = true;
        }
    }
    closed
}

fn build_database_from_clips(
    extracted: Vec<ExtractedClip>,
    bind: &[[f32; 3]],
    idle_pose: CorePose,
) -> Result<MotionDatabase> {
    let mut clips: Vec<ClipSpan> = Vec::with_capacity(extracted.len() * 2);
    let mut poses: Vec<CorePose> = Vec::new();
    let mut meta: Vec<FrameMeta> = Vec::new();
    let mut raw_feats: Vec<[f32; FEATURE_DIM]> = Vec::new();
    let mut search_frames: Vec<u32> = Vec::new();

    for orig in extracted {
        let mir = mirror_extracted(&orig);
        for (mirrored, c) in [(false, orig), (true, mir)] {
            let n = c.poses.len();
            if n < 16 {
                continue;
            }
            let clip_idx = clips.len() as u16;
            let start = poses.len() as u32;

            let mut vel_local = vec![[0.0f32; 2]; n];
            let mut yaw_rate = vec![0.0f32; n];
            let mut speed = vec![0.0f32; n];
            for i in 0..n {
                let i0 = i.saturating_sub(1);
                let i1 = (i + 1).min(n - 1);
                let dt = ((i1 - i0) as f32 * HERO_DB_DT).max(HERO_DB_DT);
                let vx_w = (c.root_xz[i1][0] - c.root_xz[i0][0]) / dt;
                let vz_w = (c.root_xz[i1][1] - c.root_xz[i0][1]) / dt;
                let sy = c.root_yaw[i].sin();
                let cy = c.root_yaw[i].cos();
                let vx_l = vx_w * cy - vz_w * sy;
                let vz_l = vx_w * sy + vz_w * cy;
                vel_local[i] = [vx_l, vz_l];
                speed[i] = vx_l.hypot(vz_l);
                yaw_rate[i] = (c.root_yaw[i1] - c.root_yaw[i0]) / dt;
            }
            let mut accel = vec![0.0f32; n];
            for i in 0..n {
                let i0 = i.saturating_sub(4);
                let i1 = (i + 4).min(n - 1);
                let dt = ((i1 - i0) as f32 * HERO_DB_DT).max(HERO_DB_DT);
                accel[i] = (speed[i1] - speed[i0]) / dt;
            }

            // Ground-truth separate heel & toe-ball contacts from calibrated SoleHeel/SoleToe!
            let lh_c = detect_sole_contact(&c.l_heel_world, 0.042, 0.45);
            let lt_c = detect_sole_contact(&c.l_toe_world, 0.036, 0.45);
            let rh_c = detect_sole_contact(&c.r_heel_world, 0.042, 0.45);
            let rt_c = detect_sole_contact(&c.r_toe_world, 0.036, 0.45);

            // Remaining stopping distance (metres until speed < 0.16 m/s within 1.4 s).
            let mut stop_dist = vec![-1.0f32; n];
            let mut cum_dist = vec![0.0f32; n];
            for i in 1..n {
                let d = (c.root_xz[i][0] - c.root_xz[i - 1][0]).hypot(c.root_xz[i][1] - c.root_xz[i - 1][1]);
                cum_dist[i] = cum_dist[i - 1] + d;
            }
            for i in 0..n {
                let end = (i + 84).min(n);
                if let Some(rest_j) = (i..end).find(|&j| speed[j] < 0.16) {
                    stop_dist[i] = (cum_dist[rest_j] - cum_dist[i]).max(0.0);
                }
            }

            // Local foot velocities.
            let mut l_fvel = vec![Vec3::ZERO; n];
            let mut r_fvel = vec![Vec3::ZERO; n];
            for i in 0..n {
                let i0 = i.saturating_sub(1);
                let i1 = (i + 1).min(n - 1);
                let dt = ((i1 - i0) as f32 * HERO_DB_DT).max(HERO_DB_DT);
                l_fvel[i] = (c.l_foot_local[i1] - c.l_foot_local[i0]) / dt;
                r_fvel[i] = (c.r_foot_local[i1] - c.r_foot_local[i0]) / dt;
            }

            let edge_lo = 6usize.min(n / 4);
            let edge_hi = if c.role.contains("stop") || c.role == "sprint" { 4usize } else { 10usize }.min(n / 4);
            let mean_speed = speed.iter().sum::<f32>() / n as f32;
            let role_strafe_or_back = matches!(c.role.as_str(), "walk_back" | "walk_strafe");
            let role_jog_or_faster = matches!(c.role.as_str(), "jog" | "run" | "sprint" | "mixed_sharp");
            let flight: Vec<bool> = (0..n).map(|k| !(lh_c[k] || lt_c[k]) && !(rh_c[k] || rt_c[k])).collect();

            for i in 0..n {
                let searchable = i >= edge_lo && i + edge_hi < n;
                let l_any = lh_c[i] || lt_c[i];
                let r_any = rh_c[i] || rt_c[i];
                // Detect true jogging biomechanics (flight phase OR folded <118° jogging elbows)
                // over a 0.5 s window so Walk regime stays 100% pure upright double-support walking!
                let w0 = i.saturating_sub(15);
                let w1 = (i + 15).min(n);
                let mut flight_run = 0usize;
                let mut max_flight_run = 0usize;
                let mut elbow_sum = 0.0f32;
                for k in w0..w1 {
                    if flight[k] {
                        flight_run += 1;
                        max_flight_run = max_flight_run.max(flight_run);
                    } else {
                        flight_run = 0;
                    }
                    elbow_sum += c.elbow_deg[k];
                }
                let mean_elbow = elbow_sum / (w1 - w0).max(1) as f32;
                let is_jog_gait = role_jog_or_faster || max_flight_run >= 3 || mean_elbow < 118.0;
                let mut flags = 0u8;
                if l_any {
                    flags |= FLAG_L_CONTACT;
                }
                if r_any {
                    flags |= FLAG_R_CONTACT;
                }
                if !lh_c[i] && lt_c[i] {
                    flags |= FLAG_L_TOE_ONLY;
                }
                if !rh_c[i] && rt_c[i] {
                    flags |= FLAG_R_TOE_ONLY;
                }
                if searchable {
                    flags |= FLAG_SEARCHABLE;
                }
                // Per-frame strafe/back check guarantees no backwards/sideways frames leak into forward runs!
                let [vx_l, vz_l] = vel_local[i];
                if role_strafe_or_back
                    || (speed[i] > 0.30 && (vz_l < -0.15 || vx_l.abs() > vz_l.abs() * 0.72))
                {
                    flags |= FLAG_STRAFE_OR_BACK;
                }
                let (_, f_dir_40) = sample_traj_at(i, 24, &c.root_xz, &c.root_yaw);
                let fut_turn = f_dir_40[0].atan2(f_dir_40[1]).abs();
                if yaw_rate[i].abs() > 0.70 || fut_turn > 0.45 {
                    flags |= FLAG_SHARP_TURN;
                }
                // Pivot-cut detection: sharp reversal/cut between incoming (-0.40s) and outgoing (+0.50s) travel.
                let (past_p, _) = sample_traj_at(i, -24, &c.root_xz, &c.root_yaw);
                let (fut_p, fut_dir) = sample_traj_at(i, 30, &c.root_xz, &c.root_yaw);
                let incoming = Vec3::new(-past_p[0], 0.0, -past_p[1]);
                let outgoing = Vec3::new(fut_p[0], 0.0, fut_p[1]);
                let heading_turn = fut_dir[0].atan2(fut_dir[1]).abs();
                if (incoming.length() > 0.30 && outgoing.length() > 0.30
                    && incoming.normalize().dot(outgoing.normalize()) < 0.35)
                    || (speed[i] > 0.85 && heading_turn > 1.05)
                {
                    flags |= FLAG_PIVOT_CUT | FLAG_SHARP_TURN;
                }

                let regime = classify_regime(&c.role, speed[i], yaw_rate[i], accel[i], stop_dist[i], is_jog_gait);
                let global_f = start + i as u32;
                poses.push(c.poses[i]);
                meta.push(FrameMeta {
                    clip_idx,
                    flags,
                    regime: regime as u8,
                    root_vel_xz: vel_local[i],
                    root_yaw_rate: yaw_rate[i],
                    stop_dist_m: stop_dist[i],
                    l_foot_pos: c.l_foot_local[i].to_array(),
                    r_foot_pos: c.r_foot_local[i].to_array(),
                    l_foot_vel: l_fvel[i].to_array(),
                    r_foot_vel: r_fvel[i].to_array(),
                    l_hand_xz: c.l_hand_xz[i],
                    r_hand_xz: c.r_hand_xz[i],
                    pelvis_twist: c.pelvis_twist[i],
                    spine_twist: c.spine_twist[i],
                });

                if searchable {
                    let feat = compute_frame_feature(
                        i,
                        &c.root_xz,
                        &c.root_yaw,
                        c.l_foot_local[i],
                        c.r_foot_local[i],
                        l_fvel[i],
                        r_fvel[i],
                        c.l_hand_xz[i],
                        c.r_hand_xz[i],
                        vel_local[i],
                        c.pelvis_twist[i],
                        c.spine_twist[i],
                        speed[i],
                        yaw_rate[i],
                    );
                    raw_feats.push(feat);
                    search_frames.push(global_f);
                }
            }

            clips.push(ClipSpan {
                name: c.name,
                role: c.role,
                mirrored,
                start,
                len: n as u32,
                mean_speed,
            });
        }
    }

    if search_frames.is_empty() {
        bail!("hero motion database: zero searchable frames extracted");
    }

    // Z-score normalize features across the searchable database, then bake weights.
    let m = raw_feats.len() as f64;
    let mut feat_mean = [0.0f32; FEATURE_DIM];
    let mut feat_inv_std = [1.0f32; FEATURE_DIM];
    for d in 0..FEATURE_DIM {
        let mean = raw_feats.iter().map(|f| f[d] as f64).sum::<f64>() / m;
        let var = raw_feats
            .iter()
            .map(|f| {
                let x = f[d] as f64 - mean;
                x * x
            })
            .sum::<f64>()
            / m;
        let std = var.sqrt().max(0.05) as f32;
        feat_mean[d] = mean as f32;
        feat_inv_std[d] = 1.0 / std;
    }

    let search_features: Vec<[f32; FEATURE_DIM]> = raw_feats
        .iter()
        .map(|raw| {
            let mut out = [0.0f32; FEATURE_DIM];
            for d in 0..FEATURE_DIM {
                out[d] = (raw[d] - feat_mean[d]) * feat_inv_std[d] * FEATURE_WEIGHTS[d];
            }
            out
        })
        .collect();

    let regime_buckets = build_regime_buckets(&search_frames, &meta);

    Ok(MotionDatabase {
        version: HERO_DB_VERSION,
        fps: HERO_DB_FPS,
        clips,
        poses,
        meta,
        search_features,
        search_frames,
        regime_buckets,
        feat_mean,
        feat_inv_std,
        idle_pose,
        bind: bind.to_vec(),
    })
}

fn sample_traj_at(i: usize, di: isize, root_xz: &[[f32; 2]], root_yaw: &[f32]) -> ([f32; 2], [f32; 2]) {
    let n = root_xz.len() as isize;
    let j = i as isize + di;
    let (px, pz, pyaw) = if j >= 0 && j < n {
        let ju = j as usize;
        (root_xz[ju][0], root_xz[ju][1], root_yaw[ju])
    } else if j < 0 {
        let dt_ex = j as f32 * HERO_DB_DT;
        let vx = (root_xz[1][0] - root_xz[0][0]) * HERO_DB_FPS;
        let vz = (root_xz[1][1] - root_xz[0][1]) * HERO_DB_FPS;
        let w = (root_yaw[1] - root_yaw[0]) * HERO_DB_FPS;
        (root_xz[0][0] + vx * dt_ex, root_xz[0][1] + vz * dt_ex, root_yaw[0] + w * dt_ex)
    } else {
        let last = (n - 1) as usize;
        let dt_ex = (j - (n - 1)) as f32 * HERO_DB_DT;
        let vx = (root_xz[last][0] - root_xz[last - 1][0]) * HERO_DB_FPS;
        let vz = (root_xz[last][1] - root_xz[last - 1][1]) * HERO_DB_FPS;
        let w = (root_yaw[last] - root_yaw[last - 1]) * HERO_DB_FPS;
        let damp = (-dt_ex * 1.5).exp();
        (
            root_xz[last][0] + vx * dt_ex * damp,
            root_xz[last][1] + vz * dt_ex * damp,
            root_yaw[last] + w * dt_ex * damp,
        )
    };
    let dx = px - root_xz[i][0];
    let dz = pz - root_xz[i][1];
    let sy = root_yaw[i].sin();
    let cy = root_yaw[i].cos();
    let lx = dx * cy - dz * sy;
    let lz = dx * sy + dz * cy;
    let dyaw = pyaw - root_yaw[i];
    ([lx, lz], [dyaw.sin(), dyaw.cos()])
}

#[allow(clippy::too_many_arguments)]
fn compute_frame_feature(
    i: usize,
    root_xz: &[[f32; 2]],
    root_yaw: &[f32],
    lf_pos: Vec3,
    rf_pos: Vec3,
    lf_vel: Vec3,
    rf_vel: Vec3,
    lh_xz: [f32; 2],
    rh_xz: [f32; 2],
    vel_local: [f32; 2],
    pelvis_twist: f32,
    spine_twist: f32,
    speed: f32,
    yaw_rate: f32,
) -> [f32; FEATURE_DIM] {
    let mut f = [0.0f32; FEATURE_DIM];
    for (k, &df) in TRAJ_FUTURE_FRAMES.iter().enumerate() {
        let (p, dir) = sample_traj_at(i, df, root_xz, root_yaw);
        f[k * 2] = p[0];
        f[k * 2 + 1] = p[1];
        f[6 + k * 2] = dir[0];
        f[6 + k * 2 + 1] = dir[1];
    }
    let (past_p, _) = sample_traj_at(i, TRAJ_PAST_FRAMES, root_xz, root_yaw);
    f[12] = past_p[0];
    f[13] = past_p[1];
    f[14] = lf_pos.x;
    f[15] = lf_pos.y;
    f[16] = lf_pos.z;
    f[17] = rf_pos.x;
    f[18] = rf_pos.y;
    f[19] = rf_pos.z;
    f[20] = lf_vel.x;
    f[21] = lf_vel.y;
    f[22] = lf_vel.z;
    f[23] = rf_vel.x;
    f[24] = rf_vel.y;
    f[25] = rf_vel.z;
    f[26] = lh_xz[0];
    f[27] = lh_xz[1];
    f[28] = rh_xz[0];
    f[29] = rh_xz[1];
    f[30] = vel_local[0];
    f[31] = vel_local[1];
    f[32] = pelvis_twist;
    f[33] = spine_twist;
    f[34] = speed;
    f[35] = yaw_rate;
    f
}

// ------------------------------------------------------------------ Disk Cache & Loading

fn db_cache_key(bind: &[[f32; 3]], idle_pose: &CorePose) -> String {
    let mut h = Sha256::new();
    h.update(b"eo-hero-motion-db-v");
    h.update(HERO_DB_VERSION.to_le_bytes());
    h.update(HERO_MOTIONS_MANIFEST_JSON.as_bytes());
    for b in bind.iter().take(LIVE_POSE_JOINTS) {
        for &c in b {
            h.update(c.to_bits().to_le_bytes());
        }
    }
    for &c in &idle_pose.pelvis_pos {
        h.update(c.to_bits().to_le_bytes());
    }
    for q in &idle_pose.dq {
        for &c in q {
            h.update(c.to_bits().to_le_bytes());
        }
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn cache_path_for(cache_dir: &Path, key: &str) -> PathBuf {
    cache_dir.join(format!("hero-motion-db-v{HERO_DB_VERSION}-{key}.bin"))
}

fn write_db_cache(path: &Path, db: &MotionDatabase) -> Result<()> {
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024 * 1024);
    buf.extend_from_slice(b"EOHMD002");
    buf.extend_from_slice(&db.version.to_le_bytes());
    buf.extend_from_slice(&db.fps.to_le_bytes());

    let push_f32 = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
    let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    let push_str = |b: &mut Vec<u8>, s: &str| {
        push_u32(b, s.len() as u32);
        b.extend_from_slice(s.as_bytes());
    };

    push_u32(&mut buf, db.clips.len() as u32);
    for c in &db.clips {
        push_str(&mut buf, &c.name);
        push_str(&mut buf, &c.role);
        buf.push(c.mirrored as u8);
        push_u32(&mut buf, c.start);
        push_u32(&mut buf, c.len);
        push_f32(&mut buf, c.mean_speed);
    }

    push_u32(&mut buf, db.poses.len() as u32);
    for p in &db.poses {
        for &v in &p.pelvis_pos {
            push_f32(&mut buf, v);
        }
        for q in &p.dq {
            for &c in q {
                let qi = (c.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                buf.extend_from_slice(&qi.to_le_bytes());
            }
        }
    }

    push_u32(&mut buf, db.meta.len() as u32);
    for m in &db.meta {
        buf.extend_from_slice(&m.clip_idx.to_le_bytes());
        buf.push(m.flags);
        buf.push(m.regime);
        push_f32(&mut buf, m.root_vel_xz[0]);
        push_f32(&mut buf, m.root_vel_xz[1]);
        push_f32(&mut buf, m.root_yaw_rate);
        push_f32(&mut buf, m.stop_dist_m);
        for v in m
            .l_foot_pos
            .iter()
            .chain(&m.r_foot_pos)
            .chain(&m.l_foot_vel)
            .chain(&m.r_foot_vel)
            .chain(&m.l_hand_xz)
            .chain(&m.r_hand_xz)
        {
            push_f32(&mut buf, *v);
        }
        push_f32(&mut buf, m.pelvis_twist);
        push_f32(&mut buf, m.spine_twist);
    }

    push_u32(&mut buf, db.search_frames.len() as u32);
    for &fi in &db.search_frames {
        push_u32(&mut buf, fi);
    }
    for feat in &db.search_features {
        for &v in feat {
            push_f32(&mut buf, v);
        }
    }
    for &v in &db.feat_mean {
        push_f32(&mut buf, v);
    }
    for &v in &db.feat_inv_std {
        push_f32(&mut buf, v);
    }
    for &v in &db.idle_pose.pelvis_pos {
        push_f32(&mut buf, v);
    }
    for q in &db.idle_pose.dq {
        for &v in q {
            push_f32(&mut buf, v);
        }
    }
    push_u32(&mut buf, db.bind.len() as u32);
    for b in &db.bind {
        for &v in b {
            push_f32(&mut buf, v);
        }
    }

    if let Some(par) = path.parent() {
        std::fs::create_dir_all(par)?;
    }
    let tmp = path.with_extension("bin.part");
    std::fs::write(&tmp, &buf)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn read_db_cache(path: &Path) -> Result<MotionDatabase> {
    let data = std::fs::read(path)?;
    let mut cur = 0usize;
    let take = |cur: &mut usize, n: usize| -> Result<&[u8]> {
        if *cur + n > data.len() {
            bail!("truncated hero motion cache");
        }
        let s = &data[*cur..*cur + n];
        *cur += n;
        Ok(s)
    };
    let rd_u32 = |cur: &mut usize| -> Result<u32> { Ok(u32::from_le_bytes(take(cur, 4)?.try_into().unwrap())) };
    let rd_u16 = |cur: &mut usize| -> Result<u16> { Ok(u16::from_le_bytes(take(cur, 2)?.try_into().unwrap())) };
    let rd_i16 = |cur: &mut usize| -> Result<i16> { Ok(i16::from_le_bytes(take(cur, 2)?.try_into().unwrap())) };
    let rd_f32 = |cur: &mut usize| -> Result<f32> { Ok(f32::from_le_bytes(take(cur, 4)?.try_into().unwrap())) };
    let rd_str = |cur: &mut usize| -> Result<String> {
        let len = rd_u32(cur)? as usize;
        Ok(std::str::from_utf8(take(cur, len)?)?.to_string())
    };

    if take(&mut cur, 8)? != b"EOHMD002" {
        bail!("invalid hero motion cache magic");
    }
    let version = rd_u32(&mut cur)?;
    if version != HERO_DB_VERSION {
        bail!("stale hero motion cache version {version}");
    }
    let fps = rd_f32(&mut cur)?;

    let n_clips = rd_u32(&mut cur)? as usize;
    let mut clips = Vec::with_capacity(n_clips);
    for _ in 0..n_clips {
        let name = rd_str(&mut cur)?;
        let role = rd_str(&mut cur)?;
        let mirrored = take(&mut cur, 1)?[0] != 0;
        let start = rd_u32(&mut cur)?;
        let len = rd_u32(&mut cur)?;
        let mean_speed = rd_f32(&mut cur)?;
        clips.push(ClipSpan { name, role, mirrored, start, len, mean_speed });
    }

    let n_poses = rd_u32(&mut cur)? as usize;
    let mut poses = Vec::with_capacity(n_poses);
    for _ in 0..n_poses {
        let pelvis_pos = [rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let mut dq = [[0.0f32; 4]; CORE_COUNT];
        for q in &mut dq {
            let v = Quat::from_xyzw(
                rd_i16(&mut cur)? as f32 / 32767.0,
                rd_i16(&mut cur)? as f32 / 32767.0,
                rd_i16(&mut cur)? as f32 / 32767.0,
                rd_i16(&mut cur)? as f32 / 32767.0,
            )
            .normalize();
            *q = v.to_array();
        }
        poses.push(CorePose { pelvis_pos, dq });
    }

    let n_meta = rd_u32(&mut cur)? as usize;
    let mut meta = Vec::with_capacity(n_meta);
    for _ in 0..n_meta {
        let clip_idx = rd_u16(&mut cur)?;
        let fl = take(&mut cur, 2)?;
        let root_vel_xz = [rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let root_yaw_rate = rd_f32(&mut cur)?;
        let stop_dist_m = rd_f32(&mut cur)?;
        let l_foot_pos = [rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let r_foot_pos = [rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let l_foot_vel = [rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let r_foot_vel = [rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let l_hand_xz = [rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let r_hand_xz = [rd_f32(&mut cur)?, rd_f32(&mut cur)?];
        let pelvis_twist = rd_f32(&mut cur)?;
        let spine_twist = rd_f32(&mut cur)?;
        meta.push(FrameMeta {
            clip_idx,
            flags: fl[0],
            regime: fl[1],
            root_vel_xz,
            root_yaw_rate,
            stop_dist_m,
            l_foot_pos,
            r_foot_pos,
            l_foot_vel,
            r_foot_vel,
            l_hand_xz,
            r_hand_xz,
            pelvis_twist,
            spine_twist,
        });
    }

    let n_search = rd_u32(&mut cur)? as usize;
    let mut search_frames = Vec::with_capacity(n_search);
    for _ in 0..n_search {
        search_frames.push(rd_u32(&mut cur)?);
    }
    let mut search_features = Vec::with_capacity(n_search);
    for _ in 0..n_search {
        let mut f = [0.0f32; FEATURE_DIM];
        for v in &mut f {
            *v = rd_f32(&mut cur)?;
        }
        search_features.push(f);
    }
    let mut feat_mean = [0.0f32; FEATURE_DIM];
    for v in &mut feat_mean {
        *v = rd_f32(&mut cur)?;
    }
    let mut feat_inv_std = [0.0f32; FEATURE_DIM];
    for v in &mut feat_inv_std {
        *v = rd_f32(&mut cur)?;
    }
    let idle_pelvis = [rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?];
    let mut idle_dq = [[0.0f32; 4]; CORE_COUNT];
    for q in &mut idle_dq {
        *q = [rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?];
    }
    let n_bind = rd_u32(&mut cur)? as usize;
    let mut bind = Vec::with_capacity(n_bind);
    for _ in 0..n_bind {
        bind.push([rd_f32(&mut cur)?, rd_f32(&mut cur)?, rd_f32(&mut cur)?]);
    }
    let regime_buckets = build_regime_buckets(&search_frames, &meta);
    Ok(MotionDatabase {
        version,
        fps,
        clips,
        poses,
        meta,
        search_features,
        search_frames,
        regime_buckets,
        feat_mean,
        feat_inv_std,
        idle_pose: CorePose { pelvis_pos: idle_pelvis, dq: idle_dq },
        bind,
    })
}

pub fn core_pose_from_bip(bip: &BipPose) -> CorePose {
    let mut dq = [[0.0f32; 4]; CORE_COUNT];
    for (ci, &bi) in CORE_BIP.iter().enumerate() {
        dq[ci] = bip.dq[bi].normalize().to_array();
    }
    CorePose { pelvis_pos: bip.pos[J_PELVIS].to_array(), dq }
}

pub fn load_or_build(
    bind: &[[f32; 3]],
    idle_pose: CorePose,
    cache_dir: Option<&Path>,
) -> Result<Option<(MotionDatabase, bool)>> {
    let Some(root) = root_from_env() else {
        return Ok(None);
    };
    load_or_build_from(&root, bind, idle_pose, cache_dir).map(Some)
}

pub fn load_or_build_from(
    root: &Path,
    bind: &[[f32; 3]],
    idle_pose: CorePose,
    cache_dir: Option<&Path>,
) -> Result<(MotionDatabase, bool)> {
    let key = db_cache_key(bind, &idle_pose);
    if cache_enabled()
        && let Some(dir) = cache_dir
    {
        let p = cache_path_for(dir, &key);
        if p.is_file()
            && let Ok(db) = read_db_cache(&p)
        {
            return Ok((db, true));
        }
    }

    let manifest = HeroManifest::load()?;
    let _ = manifest.read(root, "hold/LICENSE")?;
    let _ = manifest.read(root, "LICENSES.md")?;

    let mut extracted = Vec::new();
    for f in &manifest.files {
        let Some(clip_id) = f.clip.as_deref() else { continue };
        let role = f.role.as_deref().unwrap_or("walk");
        // Multi-subject NPC-only gait captures stay out of the single-performer hero player DB.
        if role.starts_with("npc_") {
            continue;
        }
        let fmt = f.format.as_deref().unwrap_or_else(|| {
            if f.path.ends_with(".bvh") { "hold-bvh" } else { "cmu-glb" }
        });
        let bytes = manifest.read(root, &f.path)?;
        let ec = match fmt {
            "hold-bvh" => retarget_hold_bvh_clip(clip_id, role, &bytes, bind)
                .with_context(|| format!("retargeting HOLD {clip_id}"))?,
            _ => {
                let glb = Glb::parse(&bytes).with_context(|| format!("parsing {clip_id}"))?;
                let nodes = rest_nodes(&glb);
                let clip = glb_clip(&glb, clip_id)?;
                retarget_cmu_clip(clip_id, role, &nodes, &clip, bind)
                    .with_context(|| format!("retargeting CMU {clip_id}"))?
            }
        };
        extracted.push(ec);
    }
    let db = build_database_from_clips(extracted, bind, idle_pose)?;

    if cache_enabled()
        && let Some(dir) = cache_dir
    {
        let p = cache_path_for(dir, &key);
        let _ = write_db_cache(&p, &db);
    }
    Ok((db, false))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn synthetic_bind() -> Vec<[f32; 3]> {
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
    fn hold_coordinate_basis_is_exact_proper_rotation() {
        let q = hold_to_eo_quat();
        assert!((q * Vec3::X - Vec3::NEG_X).length() < 1e-5, "HOLD +X (right) -> EO -X (right)");
        assert!((q * Vec3::Y - Vec3::Z).length() < 1e-5, "HOLD +Y (fwd) -> EO +Z (fwd)");
        assert!((q * Vec3::Z - Vec3::Y).length() < 1e-5, "HOLD +Z (up) -> EO +Y (up)");
        // Flat sole facing HOLD +Y (toe=+Y, left=-X, up=+Z):
        let r_flat_hold = Quat::from_mat3(&Mat3::from_cols(Vec3::Y, Vec3::NEG_X, Vec3::Z)).normalize();
        let q_eo_foot = hold_sole_world_to_eo_quat(r_flat_hold, q);
        assert!(q_eo_foot.angle_between(Quat::IDENTITY) < 1e-5, "flat HOLD sole -> identity EO foot");
    }

    #[test]
    fn manifest_parses_and_pins_hold_plus_cmu_clips() {
        let m = HeroManifest::load().expect("manifest loads");
        let hold_count = m.files.iter().filter(|f| f.format.as_deref() == Some("hold-bvh")).count();
        let npc_hold_count = m.files.iter().filter(|f| f.role.as_deref().is_some_and(|r| r.starts_with("npc_"))).count();
        let cmu_count = m.files.iter().filter(|f| f.format.as_deref() == Some("cmu-glb")).count();
        assert_eq!(hold_count, 36, "31 hero + 5 multi-subject NPC HOLD 120 Hz locomotion clips");
        assert_eq!(npc_hold_count, 5, "5 multi-subject NPC-only HOLD clips");
        assert_eq!(cmu_count, 2, "2 CMU jump clips");
        for f in &m.files {
            assert_eq!(f.sha256.len(), 64, "valid sha256 for {}", f.path);
            assert!(f.bytes > 0, "non-empty {}", f.path);
        }
    }

    #[test]
    fn sagittal_mirror_is_exact_involution_and_flips_x() {
        let bind = synthetic_bind();
        let mut p = CorePose::default();
        p.pelvis_pos = [0.04, 0.93, 0.02];
        p.dq[0] = Quat::from_rotation_y(0.25).to_array();
        p.dq[7] = Quat::from_euler(glam::EulerRot::XYZ, -0.45, 0.12, -0.20).to_array();
        p.dq[14] = Quat::from_euler(glam::EulerRot::XYZ, -0.35, 0.08, -0.05).to_array();
        p.dq[15] = Quat::from_euler(glam::EulerRot::XYZ, 0.55, 0.04, -0.05).to_array();

        let m = p.mirrored();
        let mm = m.mirrored();
        assert!((mm.pelvis_pos[0] - p.pelvis_pos[0]).abs() < 1e-5);
        assert!((m.pelvis_pos[0] + p.pelvis_pos[0]).abs() < 1e-5);

        let bip_orig = p.to_bip_pose(&bind);
        let bip_mir = m.to_bip_pose(&bind);
        assert!((bip_orig.pos[J_L_FOOT].x + bip_mir.pos[J_R_FOOT].x).abs() < 1e-4);
        assert!((bip_orig.pos[J_L_FOOT].y - bip_mir.pos[J_R_FOOT].y).abs() < 1e-4);
        assert!((bip_orig.pos[J_L_FOOT].z - bip_mir.pos[J_R_FOOT].z).abs() < 1e-4);
        assert!((bip_orig.pos[J_L_HAND].x + bip_mir.pos[J_R_HAND].x).abs() < 1e-4);
        assert!((bip_orig.pos[J_L_HAND].y - bip_mir.pos[J_R_HAND].y).abs() < 1e-4);
        assert!((bip_orig.pos[J_L_HAND].z - bip_mir.pos[J_R_HAND].z).abs() < 1e-4);
    }

    #[test]
    fn external_hero_motions_retarget_and_cache_roundtrip() {
        let Some(root) = root_from_env() else {
            eprintln!("skipping external_hero_motions_retarget_and_cache_roundtrip: external/hero-motions absent");
            return;
        };
        let bind = synthetic_bind();
        let idle = core_pose_from_bip(&BipPose::bind(&bind));
        let tmp = std::env::temp_dir().join(format!("eo-hero-db-v3-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let t0 = std::time::Instant::now();
        let (db1, hit1) = load_or_build_from(&root, &bind, idle, Some(&tmp)).expect("cook db");
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(!hit1);
        assert_eq!(db1.clips.len(), 66, "33 clips * 2 (original + mirrored)");
        assert!(db1.poses.len() > 200_000, "expected >200k 60Hz poses, got {}", db1.poses.len());
        // Verify all 8 regimes are populated!
        for r in 0..REGIME_COUNT {
            assert!(
                !db1.regime_buckets[r].is_empty(),
                "regime {r} bucket must be non-empty"
            );
        }
        // Verify bone lengths, finite quaternions, and toe-off contact flags present.
        let l_thigh_len = (Vec3::from(bind[J_L_CALF]) - Vec3::from(bind[J_L_THIGH])).length();
        let mut toe_only_count = 0usize;
        let mut pivot_count = 0usize;
        for &fi in db1.search_frames.iter().step_by(200) {
            let bp = db1.poses[fi as usize].to_bip_pose(&bind);
            let len = (bp.pos[J_L_CALF] - bp.pos[J_L_THIGH]).length();
            assert!((len - l_thigh_len).abs() < 1e-3, "frame {fi}: bone length drift");
            assert!(bp.pos[J_PELVIS].y > 0.45 && bp.pos[J_PELVIS].y < 1.35, "frame {fi}: pelvis y={}", bp.pos[J_PELVIS].y);
        }
        for m in &db1.meta {
            if m.l_toe_only() || m.r_toe_only() {
                toe_only_count += 1;
            }
            if m.pivot_cut() {
                pivot_count += 1;
            }
        }
        assert!(toe_only_count > 5_000, "expected rich ground-truth toe-off frames, got {toe_only_count}");
        assert!(pivot_count > 1_000, "expected rich pivot-cut frames, got {pivot_count}");

        let t1 = std::time::Instant::now();
        let (db2, hit2) = load_or_build_from(&root, &bind, idle, Some(&tmp)).expect("reload cache");
        let warm_ms = t1.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "HOLD+CMU Hero DB v3: {} clips, {} poses, {} searchable; cold={cold_ms:.1} ms, warm={warm_ms:.1} ms; buckets={:?}; toe_only={toe_only_count}, pivots={pivot_count}",
            db1.clips.len(),
            db1.poses.len(),
            db1.search_frames.len(),
            db1.regime_buckets.iter().map(|b| b.len()).collect::<Vec<_>>()
        );
        assert!(hit2);
        assert_eq!(db2.poses.len(), db1.poses.len());
        assert_eq!(db2.search_frames.len(), db1.search_frames.len());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
