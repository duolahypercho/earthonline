//! Dedicated LOD0 Hero NPC Photorealistic Rendering Pipeline (`--people-hd-head`,
//! `--people-morphs`, `--people-sss`, `--people-eyes`, `--people-hair-hq`,
//! `--people-live-pose`, `--people-hero-cast`).
//!
//! Architectural guarantees:
//! 1. **Apple Metal Compiler IR Safety:** Built from 5 separate, compact WGSL
//!    modules (`people_skin_morph.wgsl`, `people_hero_skin.wgsl`,
//!    `people_hero_eye.wgsl`, `people_hero_hair.wgsl`, `people_hero_ssss.wgsl`)
//!    completely decoupled from `agents_draw.wgsl` and `draw.wgsl`, so Metal
//!    compiles them cleanly alongside `--car-finish`, `--tunnels`,
//!    `--soft-shadows`, and `--look cinematic`.
//! 2. **Zero `medium` Regression (+0.00 ms):** Every feature sits behind
//!    `HeroPeopleFeatures` (all `false` by default). When all switches are off,
//!    `PeopleHeroGpu` is never constructed, zero shader modules or GPU targets
//!    are created, and zero passes execute.
//! 3. **Seamless Crowd & Hero Cast Interop:** Splits every person mesh into
//!    `(skin, eye_opaque, eye_cornea, hair)` index sub-ranges once at attach
//!    time using explicit `HERO_ROLE_*` tags (falling back gracefully to
//!    Rocketbox ORM roughness bands when legacy libraries have role 0).

use crate::camera::Camera;
use crate::look::{HDR_FORMAT, LookGpu};
use crate::{DEPTH_FORMAT, GpuContext, IDS_FORMAT};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use eo_agents::library::Library;
use glam::Vec3;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use wgpu::util::DeviceExt;

mod inset;
mod portrait;
mod wardrobe;
#[cfg(test)]
mod lock_clearance;
mod skin_sample;
mod field_receivers;
pub use skin_sample::PortraitSkinSample;
pub use field_receivers::SWITCHES as HERO_LIGHT_FIELD_RECEIVER_SWITCHES;

/// Maximum LOD0 hero characters processed per frame.
pub const HERO_MAX_INSTANCES: usize = 64;
/// How far from the drawn eye a person is drawn as a hero (the feed's live-pose radius): past
/// it, or out of view, the crowd draws them.
pub const HERO_DRAW_RADIUS_M: f32 = eo_agents::pose_pool::LIVE_POSE_RADIUS_M;
/// Tighter default non-hyper hero draw radius (keeps every foreground face < 15 m 100% hero
/// while handing mid-distance crowd pedestrians cleanly to `agents_draw`).
pub const HERO_PLAY_DRAW_RADIUS_M: f32 = 16.0;
/// Tighter default non-hyper active hero slot cap (closest in-frustum pedestrians).
pub const HERO_PLAY_MAX_SLOTS: usize = 12;
/// How far from the eye a hero's skin takes the separable subsurface blur (fading over the last
/// 2 m; people_hero_skin.wgsl): past it the blur is under two pixels at 1080p and 40 degrees.
pub const HERO_SSS_FAR_M: f32 = 8.0;
/// A drawn hero's centre (1 m over the feet) within this of the eye can show blurred skin.
const HERO_SSS_REACH_M: f32 = HERO_SSS_FAR_M + 1.5;
/// CPU distance gate for separate wet cornea / tear-meniscus sub-pass (`eye_opaque` stays full-range).
const HERO_EYE_CORNEA_MAX_DIST_M: f32 = 8.0;
/// CPU distance gate for alpha-blended hair card fringe & layered scalp cards (`hair_core` stays full-range).
const HERO_HAIR_FRINGE_MAX_DIST_M: f32 = 12.0;
/// CPU distance gate for 3D micro-groom strands (flyaways/brows/lashes/stubble all fade to 0 by 7.0 m).
const HERO_HAIR_MICRO_MAX_DIST_M: f32 = 7.2;
/// Max distance from camera to nearest hero eye for updating the local street eye reflection probe.
const HERO_PROBE_MAX_DIST_M: f32 = 8.0;
pub use eo_agents::pose_pool::HERO_VIEW_SPHERE_M;
/// Active ARKit (52) + viseme (15) morph weights plus 1 padding float (= 17 vec4).
pub const HERO_MORPH_WEIGHTS: usize = 68;
/// Maximum joints per live palette slot (covers Rocketbox 55+24=79 & Hero Cast rigs).
pub const HERO_MAX_JOINTS: usize = 128;
/// Dynamic morphed+skinned vertex pool capacity (80 B/vert -> ~120 MiB only when enabled;
/// fits all 64 Loop-subdivided + v4 3D stubble/scalp-card/micro-groom hero slots at <= 24,576 verts each!).
pub const HERO_VERTEX_POOL_CAP: u32 = 1_572_864;
/// Sentinel for "no live palette / no HD layer / no morphs / standalone agent".
pub const HERO_NO_INDEX: u32 = u32::MAX;

/// Material role shift in `AgentVertex::tag` (bits 24..27).
pub const HERO_ROLE_SHIFT: u32 = 24;
/// Material role shift in `AgentMaterial::flags` (bits 27..30).
pub const HERO_M_ROLE_SHIFT: u32 = 27;

pub const HERO_ROLE_UNKNOWN: u32 = 0;
pub const HERO_ROLE_FACE_SKIN: u32 = 1;
pub const HERO_ROLE_BODY_SKIN: u32 = 2;
pub const HERO_ROLE_LIPS: u32 = 3;
pub const HERO_ROLE_SCLERA: u32 = 4;
pub const HERO_ROLE_CORNEA_IRIS: u32 = 5;
pub const HERO_ROLE_HAIR: u32 = 6;
pub const HERO_ROLE_BROW_LASH: u32 = 7;
pub const HERO_ROLE_TEETH: u32 = 8;
pub const HERO_ROLE_CLOTH: u32 = 9;
pub const HERO_ROLE_GEAR: u32 = 10;

/// Bit flags in `HeroVertexExtra::attrs[3]` (high nibble, locked with `eo-agents` #94, #117).
pub const HERO_VFLAG_HD_UV: u8 = 1 << 4;
pub const HERO_VFLAG_CORNEA_SHELL: u8 = 1 << 5;
pub const HERO_VFLAG_HD_BODY: u8 = 1 << 6;
pub const HERO_VFLAG_MICRO_GROOM: u8 = 1 << 7;

/// Bit flags in `HeroInstanceData::rig_info[3]` (locked with `eo-agents` #94, #117).
pub const HERO_IFLAG_MORPHS: u32 = 1 << 0;
pub const HERO_IFLAG_HD_HEAD: u32 = 1 << 1;
pub const HERO_IFLAG_HERO_CAST: u32 = 1 << 2;
pub const HERO_IFLAG_SEATED: u32 = 1 << 3;
pub const HERO_IFLAG_IRIS_SHIFT: u32 = 4;
pub const HERO_IFLAG_IN_BORE: u32 = 1 << 8;
pub const HERO_IFLAG_IS_MALE: u32 = 1 << 9;
pub const HERO_CLOTH_KIND_SHIFT: u32 = 10;
pub const HERO_IFLAG_HAS_HD_BODY: u32 = 1 << 12;
pub const HERO_AGE_SHIFT: u32 = 13;
pub const HERO_IFLAG_STUBBLE: u32 = 1 << 15;
pub const HERO_IFLAG_FRECKLES: u32 = 1 << 16;
pub const HERO_IFLAG_HUMAN_DNA: u32 = 1 << 17;
/// (`--npc-realism`) 4-bit quantized exertion sweat `[0..15]` -> `[0..1]` in `rig_info[3]` bits 18..21.
pub const HERO_IFLAG_SWEAT_SHIFT: u32 = 18;
pub const HERO_IFLAG_SWEAT_MASK: u32 = 0xf << HERO_IFLAG_SWEAT_SHIFT;
/// (`--npc-realism`) Citizen is sheltered under an umbrella or awning (preserves dry appearance in rain).
pub const HERO_IFLAG_SHELTERED: u32 = 1 << 22;
/// (`--npc-realism`) `hair_dynamics[3]` carries authoritative per-person rain wetness `[0..1]`.
pub const HERO_IFLAG_EXPLICIT_WETNESS: u32 = 1 << 23;
// Job.pad only. Bit zero is the clothing flag. Bits 8..12 select a head.
const HERO_JOB_LOCK_CLEARANCE: u32 = 1 << 1;

// The shared 32-bit physiology field is full. These bits belong only
// to the renderer's compact job and to the GPU copy of the joint count.
// The simulation, diagnostics and pose history retain the original count.
const HERO_JOB_CLOSEUP: u32 = 1 << 29;
pub(super) const HERO_JOB_PORTRAIT: u32 = 1 << 30;
const HERO_JOB_REDUCED: u32 = 1 << 31;
const HERO_LIP_TINT_MASK: u32 = 0xff << 16;
const HERO_GPU_FLAGS: u32 = HERO_LIP_TINT_MASK | HERO_JOB_PORTRAIT | HERO_JOB_REDUCED | HERO_JOB_CLOSEUP;
const _: () = assert!(HERO_MAX_JOINTS < (1 << 16));
pub const HERO_IFLAG_MELANIN_SHIFT: u32 = 24;

const _: () = assert!(HERO_VFLAG_HD_BODY == eo_agents::HERO_ATTR_IS_HD_BODY);
const _: () = assert!(HERO_IFLAG_IS_MALE == eo_agents::HERO_FLAG_IS_MALE);
const _: () = assert!(HERO_CLOTH_KIND_SHIFT == eo_agents::HERO_CLOTH_KIND_SHIFT);
const _: () = assert!(HERO_IFLAG_HAS_HD_BODY == eo_agents::HERO_FLAG_HAS_HD_BODY);
const _: () = assert!(
    (HERO_IFLAG_SWEAT_MASK | HERO_IFLAG_SHELTERED | HERO_IFLAG_EXPLICIT_WETNESS)
        & (HERO_IFLAG_HUMAN_DNA | eo_agents::HERO_FLAG_STRUCK | (0xff << HERO_IFLAG_MELANIN_SHIFT) | 0x3_ffff)
        == 0
);

/// Pack per-person physiological exertion sweat `[0..1]`, umbrella/awning shelter state, and
/// optional authoritative per-person rain wetness `[0..1]` into `HeroInstanceData` without
/// changing its 128-byte GPU layout (`rig_info[3]` bits 18..23 and `hair_dynamics[3]`).
/// Shaders only read these channels when `npc_realism()` is enabled.
#[inline]
pub fn pack_hero_realism(
    inst: &mut HeroInstanceData,
    sweat_exertion: f32,
    sheltered: bool,
    rain_wetness: Option<f32>,
) {
    let q_sweat = (sweat_exertion.clamp(0.0, 1.0) * 15.0).round() as u32;
    let mut flags = inst.rig_info[3]
        & !(HERO_IFLAG_SWEAT_MASK | HERO_IFLAG_SHELTERED | HERO_IFLAG_EXPLICIT_WETNESS);
    flags |= (q_sweat & 0xf) << HERO_IFLAG_SWEAT_SHIFT;
    if sheltered {
        flags |= HERO_IFLAG_SHELTERED;
    }
    if let Some(wet) = rain_wetness {
        flags |= HERO_IFLAG_EXPLICIT_WETNESS;
        inst.hair_dynamics[3] = wet.clamp(0.0, 1.0);
    }
    inst.rig_info[3] = flags;
}

/// Extended hero realism packer adding signed bi-directional vascular response
/// (`vascular` in `-1.0..=1.0`: `< 0` adrenaline fear pallor, `> 0` anger/brawl/exertion flush)
/// into `HeroInstanceData::physiology[0]` alongside exertion sweat, umbrella/awning shelter,
/// and optional authoritative rain wetness. Preserves `HeroInstanceData`'s 128-byte GPU layout.
#[inline]
pub fn pack_hero_realism_ext(
    inst: &mut HeroInstanceData,
    vascular: f32,
    sweat_exertion: f32,
    sheltered: bool,
    rain_wetness: Option<f32>,
) {
    pack_hero_realism(inst, sweat_exertion, sheltered, rain_wetness);
    inst.physiology[0] = vascular.clamp(-1.0, 1.0);
}

/// Optional helper to drive or boost a hero slot's live mouth-opening (`AK_JAW_OPEN`, shape 39)
/// directly in `HeroFrameOutput::morph_weights` for dynamic oral-cavity AO & wet enamel catchlights.
#[inline]
pub fn pack_hero_mouth_open(morph_weights: &mut [f32], hero_slot: usize, mouth_open_ao: f32) {
    let idx = hero_slot.saturating_mul(HERO_MORPH_WEIGHTS).saturating_add(eo_agents::morphs::AK_JAW_OPEN);
    if let Some(w) = morph_weights.get_mut(idx) {
        *w = (*w).max(mouth_open_ao.clamp(0.0, 1.0));
    }
}

/// Jimenez 2015 / Jensen skin1 calibrated 11-tap separable SSSS offsets
/// (normalized scatter-radius units, mirrored identically in `people_hero_ssss.wgsl`).
pub const SSSS_OFFSETS: [f32; 11] = [-3.0, -2.0, -1.2, -0.65, -0.25, 0.0, 0.25, 0.65, 1.2, 2.0, 3.0];

/// Per-channel RGB sum-of-Gaussians SSSS weights (each channel sums to 1.0000).
/// Mirrored identically in `people_hero_ssss.wgsl`.
pub const SSSS_WEIGHTS: [[f32; 3]; 11] = [
    [0.0150, 0.0020, 0.0002],
    [0.0420, 0.0100, 0.0013],
    [0.0880, 0.0360, 0.0075],
    [0.1250, 0.0840, 0.0280],
    [0.1200, 0.1480, 0.0880],
    [0.2200, 0.4400, 0.7500],
    [0.1200, 0.1480, 0.0880],
    [0.1250, 0.0840, 0.0280],
    [0.0880, 0.0360, 0.0075],
    [0.0420, 0.0100, 0.0013],
    [0.0150, 0.0020, 0.0002],
];

// ---- Feature Toggle Registry (all OFF by default -> +0.00 ms on `medium`) ----

/// Feature toggles for the dedicated LOD0 hero NPC rendering pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeroPeopleFeatures {
    pub hd_head: bool,
    pub morphs: bool,
    pub sss: bool,
    pub eyes: bool,
    pub hair_hq: bool,
    pub live_pose: bool,
    pub hero_cast: bool,
    pub wrinkles: bool,
    pub fur: bool,
    pub human_dna: bool,
    pub strand_hair: bool,
    pub hero_probe: bool,
    pub portrait_dof: bool,
    pub inset_shadows: bool,
    pub eye_chart: bool,
    pub strand_depth_order: bool,
    pub people_wardrobe: bool,
    pub people_portrait: bool,
}

impl HeroPeopleFeatures {
    pub const NONE: Self = Self {
        hd_head: false,
        morphs: false,
        sss: false,
        eyes: false,
        hair_hq: false,
        live_pose: false,
        hero_cast: false,
        wrinkles: false,
        fur: false,
        human_dna: false,
        strand_hair: false,
        hero_probe: false,
        portrait_dof: false,
        inset_shadows: false,
        eye_chart: false,
        strand_depth_order: false,
        people_wardrobe: false,
        people_portrait: false,
    };

    pub const ALL: Self = Self {
        hd_head: true,
        morphs: true,
        sss: true,
        eyes: true,
        hair_hq: true,
        live_pose: true,
        hero_cast: true,
        wrinkles: true,
        fur: true,
        human_dna: true,
        strand_hair: true,
        hero_probe: true,
        portrait_dof: true,
        inset_shadows: true,
        eye_chart: true,
        strand_depth_order: true,
        people_wardrobe: true,
        people_portrait: true,
    };

    /// Whether any dedicated hero shader/pipeline feature is enabled.
    pub fn any_hero_shader(self) -> bool {
        self.hd_head
            || self.morphs
            || self.sss
            || self.eyes
            || self.hair_hq
            || self.hero_cast
            || self.wrinkles
            || self.fur
            || self.human_dna
            || self.strand_hair
            || self.hero_probe
    }

    /// Whether the hero subsystem should be constructed at all.
    pub fn any_enabled(self) -> bool {
        self.any_hero_shader() || self.live_pose
    }

    fn hair_pipelines(self) -> bool {
        self.hair_hq || self.hero_cast || self.hd_head
    }

    // Keep the complete atlas draw when the live renderer cannot also
    // draw the imported scalp, brows and lashes split from the skin.
    fn can_claim(self, mesh: &MeshSplit) -> bool {
        !mesh.portrait || (self.live_pose && self.hair_pipelines())
    }

    fn apply_actor_controls(self, mesh: &MeshSplit, inst: &mut HeroInstanceData, weights: &mut [f32]) {
        // Imported actors already contain deltas. Disabling the switch must
        // suppress them in both motion histories and the optical shader.
        if mesh.portrait && !self.morphs {
            inst.rig_info[3] &= !HERO_IFLAG_MORPHS;
            weights.fill(0.);
            inst.eye_target[3] = 0.;
            inst.physiology[2..].fill(0.);
        } else if self.people_portrait && mesh.speech_rig {
            eo_agents::morphs::articulate_portrait(weights);
            let paired = mesh.paired_head(inst);
            eo_agents::morphs::couple_portrait_expression(weights, paired);
            if paired {
                // Keep the optical receiver in step with the uploaded lids.
                let blink = weights[eo_agents::morphs::AK_EYE_BLINK_L]
                    .max(weights[eo_agents::morphs::AK_EYE_BLINK_R]);
                inst.eye_target[3] = inst.eye_target[3].max(blink);
            }
        }
    }

    pub fn to_bits(self) -> u32 {
        (self.hd_head as u32)
            | ((self.morphs as u32) << 1)
            | ((self.sss as u32) << 2)
            | ((self.eyes as u32) << 3)
            | ((self.hair_hq as u32) << 4)
            | ((self.live_pose as u32) << 5)
            | ((self.hero_cast as u32) << 6)
            | ((self.wrinkles as u32) << 7)
            | ((self.fur as u32) << 8)
            | ((self.human_dna as u32) << 9)
            | ((self.strand_hair as u32) << 10)
            | ((self.hero_probe as u32) << 11)
            | ((self.portrait_dof as u32) << 12)
            | ((self.inset_shadows as u32) << 13)
            | ((self.eye_chart as u32) << 14)
            | ((self.strand_depth_order as u32) << 15)
            | ((self.people_wardrobe as u32) << 16)
            | ((self.people_portrait as u32) << 17)
    }

    pub fn from_bits(bits: u32) -> Self {
        Self {
            hd_head: bits & 1 != 0,
            morphs: bits & 2 != 0,
            sss: bits & 4 != 0,
            eyes: bits & 8 != 0,
            hair_hq: bits & 16 != 0,
            live_pose: bits & 32 != 0,
            hero_cast: bits & 64 != 0,
            wrinkles: bits & 128 != 0,
            fur: bits & 256 != 0,
            human_dna: bits & 512 != 0,
            strand_hair: bits & 1024 != 0,
            hero_probe: bits & 2048 != 0,
            portrait_dof: bits & 4096 != 0,
            inset_shadows: bits & 8192 != 0,
            eye_chart: bits & (1 << 14) != 0,
            strand_depth_order: bits & (1 << 15) != 0,
            people_wardrobe: bits & (1 << 16) != 0,
            people_portrait: bits & (1 << 17) != 0,
        }
    }

    /// Compile-time WGSL feature constants injected into hero modules.
    pub fn wgsl_consts(self) -> String {
        let npc_real = crate::agents::npc_realism();
        format!(
            "const HF_HD_HEAD: bool = {};\nconst HF_MORPHS: bool = {};\nconst HF_SSS: bool = {};\nconst HF_EYES: bool = {};\nconst HF_HAIR_HQ: bool = {};\nconst HF_LIVE_POSE: bool = {};\nconst HF_HERO_CAST: bool = {};\nconst HF_WRINKLES: bool = {};\nconst HF_FUR: bool = {};\nconst HF_HUMAN_DNA: bool = {};\nconst HF_STRAND_HAIR: bool = {};\nconst HF_HERO_PROBE: bool = {};\nconst HF_NPC_REALISM: bool = {};\n",
            self.hd_head,
            self.morphs,
            self.sss,
            self.eyes,
            self.hair_hq,
            self.live_pose,
            self.hero_cast,
            self.wrinkles,
            self.fur,
            self.human_dna,
            self.strand_hair,
            self.hero_probe,
            npc_real,
        ) + &format!("const HERO_SSS_FAR_M: f32 = {HERO_SSS_FAR_M:?};\n")
            + &format!("const HF_PORTRAIT: bool = {};\n", self.people_portrait)
            + &format!("const HF_CROWD_LAMPS: bool = {};\n", station_lamps::on())
    }
}

static HERO_FEATURES_BITS: AtomicU32 = AtomicU32::new(0);
static HERO_FEATURES_LOCK: Mutex<()> = Mutex::new(());

pub fn set_hero_features(f: HeroPeopleFeatures) {
    HERO_FEATURES_BITS.store(f.to_bits(), Ordering::Relaxed);
}

pub fn hero_features() -> HeroPeopleFeatures {
    HeroPeopleFeatures::from_bits(HERO_FEATURES_BITS.load(Ordering::Relaxed))
}

pub fn set_people_hd_head(on: bool) {
    let mut f = hero_features();
    f.hd_head = on;
    set_hero_features(f);
}
pub fn set_people_morphs(on: bool) {
    let mut f = hero_features();
    f.morphs = on;
    set_hero_features(f);
}
pub fn set_people_sss(on: bool) {
    let mut f = hero_features();
    f.sss = on;
    set_hero_features(f);
}
pub fn set_people_eyes(on: bool) {
    let mut f = hero_features();
    f.eyes = on;
    set_hero_features(f);
}
pub fn set_people_hair_hq(on: bool) {
    let mut f = hero_features();
    f.hair_hq = on;
    set_hero_features(f);
}
pub fn set_people_live_pose(on: bool) {
    let mut f = hero_features();
    f.live_pose = on;
    set_hero_features(f);
}
pub fn set_people_hero_cast(on: bool) {
    let mut f = hero_features();
    f.hero_cast = on;
    set_hero_features(f);
}
pub fn set_people_wrinkles(on: bool) {
    let mut f = hero_features();
    f.wrinkles = on;
    set_hero_features(f);
}
pub fn set_people_fur(on: bool) {
    let mut f = hero_features();
    f.fur = on;
    set_hero_features(f);
}
pub fn set_people_human_dna(on: bool) {
    let mut f = hero_features();
    f.human_dna = on;
    set_hero_features(f);
}
pub fn set_people_strand_hair(on: bool) {
    let mut f = hero_features();
    f.strand_hair = on;
    set_hero_features(f);
}
pub fn set_people_hero_probe(on: bool) {
    let mut f = hero_features();
    f.hero_probe = on;
    set_hero_features(f);
}
pub fn set_people_portrait_dof(on: bool) {
    let mut f = hero_features();
    f.portrait_dof = on;
    set_hero_features(f);
}

/// Unified opt-in character realism switch (`--npc-realism` / live lab toggle `npc_realism`,
/// default `false`). Re-exported from `eo_render::agents` so one switch governs both crowd
/// and hero shaders identically.
pub use crate::agents::{npc_realism, set_npc_realism, with_npc_realism};

/// Compute tasteful portrait bokeh `(focus_m, f_number)` for a subject's eyes at `eye_dist_m`.
/// Keeps the entire face & hair razor-sharp (`f/5.4` at 0.68 m macro -> `f/2.8` at 3 m lineup)
/// while softening distant street walls & backgrounds cleanly via `look_cine_camera.wgsl`.
pub fn portrait_dof_params(eye_dist_m: f32) -> (f32, f32) {
    let d = eye_dist_m.clamp(0.35, 6.0);
    let f_num = (2.2 + 2.2 / d.max(0.55)).clamp(2.4, 5.6);
    (d, f_num)
}

/// Run `body` with `features` temporarily active (serialized for tests).
pub fn with_hero_features<R>(features: HeroPeopleFeatures, body: impl FnOnce() -> R) -> R {
    let _guard = HERO_FEATURES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = hero_features();
    set_hero_features(features);
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
    set_hero_features(prev);
    match out {
        Ok(v) => v,
        Err(e) => std::panic::resume_unwind(e),
    }
}

// ---- GPU Pod Buffer Types (re-exported directly from eo-agents — zero conversion!) ----

pub use eo_agents::{HeroFrameOutput, HeroInstanceData, HeroMorphDelta, HeroMorphHeader, HeroVertexExtra};

/// Convert IEEE-754 f32 to IEEE-754 binary16 (fp16) bits without external crates.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 1 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

/// Construct a packed sparse fp16 morph delta from f32 position & normal deltas.
pub fn make_morph_delta(shape: u16, dp: [f32; 3], dn: [f32; 3]) -> HeroMorphDelta {
    let dx = f32_to_f16_bits(dp[0]) as u32;
    let dy = f32_to_f16_bits(dp[1]) as u32;
    let dz = f32_to_f16_bits(dp[2]) as u32;
    let dnx = f32_to_f16_bits(dn[0]) as u32;
    let dny = f32_to_f16_bits(dn[1]) as u32;
    let dnz = f32_to_f16_bits(dn[2]) as u32;
    HeroMorphDelta {
        shape_and_dx: (shape as u32) | (dx << 16),
        dy_dz: dy | (dz << 16),
        dnx_dny: dnx | (dny << 16),
        dnz_pad: dnz,
    }
}

/// Output vertex written by `people_skin_morph.wgsl` (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct HeroSkinnedVertex {
    pub world_thick: [f32; 4],
    pub normal_root: [f32; 4],
    pub tangent_sign: [f32; 4],
    pub head_local_ao: [f32; 4],
    pub uv: [f32; 2],
    pub packed_tag: u32,
    pub hero_aux: u32,
}
const _: () = assert!(std::mem::size_of::<HeroSkinnedVertex>() == 80);

/// One HD head/hair texture layer (RGBA8 at `res` x `res`, mip chain generated on upload).
#[derive(Clone, Debug)]
pub struct HeroHdHeadLayer {
    pub res: u32,
    /// sRGB head albedo (A = subtle oiliness hint).
    pub head_albedo: Vec<u8>,
    /// Linear tangent-space head normal (RG or RGBA).
    pub head_normal: Vec<u8>,
    /// sRGB hair/eyelash albedo + soft alpha in A.
    pub hair_albedo: Vec<u8>,
    /// Linear hair aux (`R=opacity, G=flow_u, B=flow_v, A=root_to_tip`).
    pub hair_aux: Vec<u8>,
}

/// Optional static hero mesh extensions uploaded once when attaching hero assets.
#[derive(Clone, Debug, Default)]
pub struct HeroStaticData<'a> {
    pub hero_extra: &'a [HeroVertexExtra],
    pub morph_headers: &'a [HeroMorphHeader],
    pub morph_deltas: &'a [HeroMorphDelta],
    pub hd_layers: &'a [HeroHdHeadLayer],
}

/// Per-frame hero pose, expression, and instance payload.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeroFrameUpload<'a> {
    pub instances: &'a [HeroInstanceData],
    /// Flat `instances.len() * HERO_MORPH_WEIGHTS` f32s (may be empty if unmorphed).
    pub morph_weights: &'a [f32],
    /// Flat `live_slots * HERO_MAX_JOINTS * 3` `[f32; 4]` affine rows (may be empty).
    pub live_bones: &'a [[f32; 4]],
    /// Active GPU 3D strand hair/brow/lash/beard attachments (`--strand-hair`; empty on Rocketbox/`medium`).
    pub strand_instances: &'a [eo_agents::HeroStrandInstance],
}

impl<'a> HeroFrameUpload<'a> {
    pub fn from_output(hero: &'a HeroFrameOutput) -> Self {
        Self {
            instances: &hero.instances,
            morph_weights: &hero.morph_weights,
            live_bones: &hero.live_bones,
            strand_instances: &hero.strand_instances,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct HeroMorphDispatch {
    counts: [u32; 4],
    baked: [u32; 4],
    wind_time: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct HeroJob {
    hero_slot: u32,
    src_base: u32,
    dst_base: u32,
    vert_count: u32,
    baked_skel: u32,
    baked_joints: u32,
    baked_frame: u32,
    pad: u32,
    /// Bind-space eye midpoint (xyz) + face height (w) from `HeroModelMeta` (0 = shader fallback).
    head_origin: [f32; 4],
    /// Generated close-up orbital dimensions in metres, or zero for other rigs.
    lid_fit: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<HeroJob>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct HeroFrame {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct SsssParams {
    screen: [f32; 4],
    proj: [f32; 4],
    bilateral: [f32; 4],
    rect: [f32; 4],
}

/// Previous-frame per-hero transform & rig state for `people_hero_velocity.wgsl` (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HeroPrevInstance {
    /// Previous world position (xyz) + scale (w).
    pos_scale: [f32; 4],
    /// Previous orientation quaternion (xyzw).
    rot: [f32; 4],
    /// x = prev_live_slot (0..63 or HERO_NO_INDEX), y = prev_morph_slot (0..63 or HERO_NO_INDEX),
    /// z = prev_flags (`rig_info[3]`), w = valid (1 = valid prev pose, 0 = first frame / spawn / teleport).
    prev_rig: [u32; 4],
    /// xyz = prev hair_dynamics inertia (m/s), w = prev_time_sec.
    prev_dyn: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<HeroPrevInstance>() == 64);

impl HeroPrevInstance {
    const fn invalid() -> Self {
        Self {
            pos_scale: [0.0; 4],
            rot: [0.0, 0.0, 0.0, 1.0],
            prev_rig: [HERO_NO_INDEX, HERO_NO_INDEX, 0, 0],
            prev_dyn: [0.0; 4],
        }
    }
}

/// Uniform block for `people_hero_velocity.wgsl` (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HeroVelParams {
    /// Jittered camera view-projection matching `city_pass` depth.
    view_proj: [[f32; 4]; 4],
    /// `[active_heroes, active_verts, morph_headers_len, extra_first]`.
    counts: [u32; 4],
    /// `[prev_wind_x, 0.0, prev_wind_z, prev_time_sec]` for DNA secondary cloth sway parity.
    prev_wind_time: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<HeroVelParams>() == 96);

/// Maximum single-frame world displacement (metres) before a hero is treated as teleported/respawned
/// and emits zero object motion (`valid = 0`) to prevent first-frame/teleport temporal smear.
const HERO_PREV_MAX_STEP_M: f32 = 6.0;

#[derive(Default)]
struct PrevHeroState {
    /// Compacted hero instances currently sitting in `instances_buf` (index == `job.hero_slot`).
    cur_instances: Vec<HeroInstanceData>,
    /// Mirror of `live_bones_buf` for `cur_instances`.
    cur_live_bones: Vec<[f32; 4]>,
    /// Mirror of `morph_weights_buf` for `cur_instances`.
    cur_morph_weights: Vec<f32>,
    /// `[wind_x, 0.0, wind_z, t_mod]` evaluated by `people_skin_morph.wgsl` on the previous frame.
    prev_wind_time: [f32; 4],
    /// `[wind_x, 0.0, wind_z, t_mod]` written to `dispatch_buf` on the latest `update_inner`.
    cur_wind_time: [f32; 4],
    /// Whether `upload_frame` ran since the last `update_inner`.
    uploaded_this_frame: bool,
    /// Whether `prev_*` GPU buffers already hold an exact identity copy of `cur_*` (held-frame fast path).
    prev_synced_to_cur: bool,
}

impl PrevHeroState {
    // The velocity pass keeps the relevant upload. Bone rows use the original
    // pose slot. Weight rows follow the compacted visible draw list.
    fn portrait_pose(&self, slot: usize, inst: &HeroInstanceData) -> Option<serde_json::Value> {
        use eo_agents::pose_pool::{J_L_FOOT, J_L_HAND, J_PELVIS, J_R_FOOT, J_R_HAND, LIVE_POSE_JOINTS};
        use eo_assets::glb::sha256_hex;
        let pose = inst.rig_info[0] as usize;
        if self.cur_instances.get(slot)? != inst || pose >= HERO_MAX_INSTANCES
            || inst.rig_info[1] as usize != LIVE_POSE_JOINTS
        {
            return None;
        }
        let base = pose * HERO_MAX_JOINTS * 3;
        let bones = self.cur_live_bones.get(base..base + LIVE_POSE_JOINTS * 3)?;
        if !bones.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let weights = if inst.rig_info[3] & HERO_IFLAG_MORPHS != 0 {
            let start = slot * HERO_MORPH_WEIGHTS;
            let values = self.cur_morph_weights.get(start..start + HERO_MORPH_WEIGHTS)?;
            let values = &values[..eo_agents::HERO_MORPH_COUNT];
            if !values.iter().all(|x| x.is_finite()) {
                return None;
            }
            Some(values)
        } else {
            None
        };
        // Express each uploaded skin transform relative to the pelvis
        // basis. A common rigid turn or translation cancels. Keep all axes
        // so opposite swings remain distinguishable at equal speed.
        let relative = |joint: usize| {
            let mut local = [[0.0f64; 4]; 3];
            for (i, row) in local.iter_mut().enumerate() {
                for (j, out) in row.iter_mut().enumerate() {
                    for k in 0..3 {
                        let root = bones[J_PELVIS * 3 + k];
                        let origin = if j == 3 { root[3] } else { 0.0 };
                        *out += f64::from(root[i])
                            * (f64::from(bones[joint * 3 + k][j]) - f64::from(origin));
                    }
                }
            }
            local
        };
        Some(serde_json::json!({
            "bone_sha256": sha256_hex(bytemuck::cast_slice(bones)),
            "morph_sha256": weights.map(|v| sha256_hex(bytemuck::cast_slice(v))),
            // The shader's optical blink is the larger of the two. Keep both
            // source channels from this exact compacted upload for diagnostics.
            "blink_lr": weights.map(|v| [v[eo_agents::morphs::AK_EYE_BLINK_L], v[eo_agents::morphs::AK_EYE_BLINK_R]]),
            "hand_relative": [relative(J_L_HAND), relative(J_R_HAND)],
            // Exact rows from the live-palette upload mirror; these are skin
            // transforms, so apply them to the fitted rest joints.
            "hand_skin_rows": [&bones[J_L_HAND * 3..J_L_HAND * 3 + 3], &bones[J_R_HAND * 3..J_R_HAND * 3 + 3]],
            "foot_relative": [relative(J_L_FOOT), relative(J_R_FOOT)],
        }))
    }
}

/// Dedicated single-sample hero velocity pipeline & previous-frame pose buffers (~405 KiB total;
/// constructed ONLY when `PeopleHeroGpu` is enabled AND `sample_count == 1 && !debug_ids`).
struct HeroVelocityGpu {
    bgl: wgpu::BindGroupLayout,
    bg: Mutex<wgpu::BindGroup>,
    params_buf: wgpu::Buffer,
    prev_instances_buf: wgpu::Buffer,
    prev_morph_weights_buf: wgpu::Buffer,
    prev_live_bones_buf: wgpu::Buffer,
    state: Mutex<PrevHeroState>,
}

/// Match compacted current-frame hero instances against compacted previous-frame hero instances
/// for `people_hero_velocity.wgsl`. Unmatched heroes (frame 0, newly spawned, or teleported > 6 m)
/// receive `valid = 0` so the velocity shader sets `prev_world = cur_world` (zero spawn smear).
#[cfg(test)]
fn match_hero_prev_instances(cur: &[HeroInstanceData], prev: &[HeroInstanceData], prev_time_sec: f32, unique_bases: impl IntoIterator<Item = u32> + Clone) -> Vec<HeroPrevInstance> {
    match_hero_prev_instances_by_base(cur, prev, prev_time_sec, unique_bases, |base| base)
}

fn match_hero_prev_instances_by_base(
    cur: &[HeroInstanceData],
    prev: &[HeroInstanceData],
    prev_time_sec: f32,
    unique_bases: impl IntoIterator<Item = u32> + Clone,
    source_base: impl Fn(u32) -> u32,
) -> Vec<HeroPrevInstance> {
    let n = cur.len();
    let mut out = vec![HeroPrevInstance::invalid(); n];
    if n == 0 || prev.is_empty() {
        return out;
    }
    let max_d2 = HERO_PREV_MAX_STEP_M * HERO_PREV_MAX_STEP_M;
    let dist_sq = |a: [f32; 4], b: [f32; 4]| {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        dx * dx + dy * dy + dz * dz
    };
    let make_valid = |prev_slot: usize, p: &HeroInstanceData| HeroPrevInstance {
        pos_scale: p.pos_scale,
        rot: p.rot,
        prev_rig: [p.rig_info[0], prev_slot as u32, p.rig_info[3], 1],
        prev_dyn: [p.hair_dynamics[0], p.hair_dynamics[1], p.hair_dynamics[2], prev_time_sec],
    };
    let mut claimed = vec![false; prev.len()];

    // Pass 1: primary key match on crowd `ag_agent_index` (`mesh_slice[3] != HERO_NO_INDEX`) +
    // same mesh `base_vertex` (`mesh_slice[0]`) within `HERO_PREV_MAX_STEP_M`.
    for (ci, c) in cur.iter().enumerate() {
        if c.mesh_slice[3] == HERO_NO_INDEX {
            continue;
        }
        // Each registered portrait can occur once in the feed. Its mesh is
        // stable even if vehicles or walkers move between compacted slots.
        let unique = unique_bases.clone().into_iter().any(|b| b == c.mesh_slice[0]);
        for (pi, p) in prev.iter().enumerate() {
            if claimed[pi] {
                continue;
            }
            if (p.mesh_slice[3] == c.mesh_slice[3] || unique)
                && source_base(p.mesh_slice[0]) == source_base(c.mesh_slice[0])
                && dist_sq(c.pos_scale, p.pos_scale) <= max_d2
            {
                claimed[pi] = true;
                out[ci] = make_valid(pi, p);
                break;
            }
        }
    }

    // Pass 2: standalone fallback (`mesh_slice[3] == HERO_NO_INDEX`) matching unclaimed standalone
    // prev instances with identical `mesh_slice[0]` and `rig_info[2]`, nearest within `HERO_PREV_MAX_STEP_M`.
    for (ci, c) in cur.iter().enumerate() {
        if c.mesh_slice[3] != HERO_NO_INDEX || out[ci].prev_rig[3] != 0 {
            continue;
        }
        let mut best: Option<(f32, usize)> = None;
        for (pi, p) in prev.iter().enumerate() {
            if claimed[pi] || p.mesh_slice[3] != HERO_NO_INDEX {
                continue;
            }
            if p.mesh_slice[0] != c.mesh_slice[0] || p.rig_info[2] != c.rig_info[2] {
                continue;
            }
            let d2 = dist_sq(c.pos_scale, p.pos_scale);
            if d2 <= max_d2 && best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, pi));
            }
        }
        if let Some((_, pi)) = best {
            claimed[pi] = true;
            out[ci] = make_valid(pi, &prev[pi]);
        }
    }

    out
}

/// Build an identity `cur -> prev` table for held frames (`upload_keeping_heroes`), so held heroes
/// emit zero residual object motion instead of repeating their previous frame's velocity delta.
fn identity_hero_prev_instances(cur: &[HeroInstanceData], prev_time_sec: f32) -> Vec<HeroPrevInstance> {
    cur.iter()
        .enumerate()
        .map(|(slot, p)| HeroPrevInstance {
            pos_scale: p.pos_scale,
            rot: p.rot,
            prev_rig: [p.rig_info[0], slot as u32, p.rig_info[3], 1],
            prev_dyn: [p.hair_dynamics[0], p.hair_dynamics[1], p.hair_dynamics[2], prev_time_sec],
        })
        .collect()
}

/// Pre-split index ranges in `hero_ibuf` for one person mesh (relative to mesh base_vertex = 0).
#[derive(Clone, Copy, Debug, Default)]
struct MeshSplit {
    long_locks: bool,
    generated_wardrobe: bool,
    resident_wardrobe: bool,
    lid_fit: [f32; 4],
    wardrobe_origin: [f32; 3],
    measured_head: bool,
    speech_rig: bool,
    near_base: Option<u32>,
    // Generated tiers have the same bind but different topology. Keep these
    // links separate from the fitted portrait's dedicated live and ray maps.
    generated_near: Option<u32>,
    generated_source: Option<u32>,
    reduced: bool,
    portrait: bool,
    head_tile: Option<u32>,
    model: u32,
    lod: u32,
    base_vertex: u32,
    vert_count: u32,
    baked_skel: u32,
    baked_joints: u32,
    head_origin: [f32; 4],
    skin_first: u32,
    skin_count: u32,
    /// Half-open ranges within the same skin indices, in original order.
    sss_spans: [[u32; 2]; 2],
    eye_opaque_first: u32,
    eye_opaque_count: u32,
    eye_cornea_first: u32,
    eye_cornea_count: u32,
    /// Opaque/feathery regular hair cards (and Unified DNA distant hair-card LOD).
    hair_card_first: u32,
    hair_card_count: u32,
    /// Layered 3D cranial scalp strand cards (`kind == 5`, alpha <= 0.68 -> fringe only).
    hair_scalp_first: u32,
    hair_scalp_count: u32,
    /// Close-up 3D micro-groom strands (`kind 1..=4`: flyaways, brows, lashes, stubble -> fringe <= 7.2 m).
    hair_micro_first: u32,
    hair_micro_count: u32,
}

impl MeshSplit {
    fn paired_head(&self, inst: &HeroInstanceData) -> bool {
        let layers = inst.rig_info[2];
        self.head_tile.is_some() && layers != u32::MAX && layers >> 16 != 0
    }
}

/// Recorded per-frame draw range for one active hero slot in `hero_skinned_vb`.
#[derive(Clone, Copy, Debug, Default)]
struct ActiveHeroDraw {
    outfit: u32,
    complete_pose: bool,
    inset_center: Option<Vec3>,
    dst_base: i32,
    world_pos: Vec3,
    scale: f32,
    cloth_kind: u8,
    is_dna: bool,
    split: MeshSplit,
}

/// The live eye midpoint and scaled head radius are in world metres.
/// Keep partial silhouettes at the edge. Without a camera the ordinary
/// hair and cascade paths retain ownership.
pub(crate) fn visible_portrait_head(
    planes: Option<&[glam::Vec4; 6]>,
    center: Vec3,
    radius: f32,
) -> Option<Vec3> {
    let planes = planes?;
    ((0.05..=1.0).contains(&radius)
        && center.is_finite()
        && planes.iter().all(|p| p.dot(center.extend(1.0)) >= -radius))
        .then_some(center)
}

impl ActiveHeroDraw {
    fn head_radius(&self) -> f32 {
        self.split.head_origin[3] * self.scale
    }

    fn visible_head(&self, planes: Option<&[glam::Vec4; 6]>) -> Option<Vec3> {
        visible_portrait_head(planes, self.inset_center?, self.head_radius())
    }
}

/// Screen-sized SSSS intermediate targets (lazily created/resized ONLY when `sss` is enabled).
#[allow(dead_code)]
struct SsssTargets {
    size: (u32, u32),
    sample_count: u32,
    mask_tex: wgpu::Texture,
    mask_view: wgpu::TextureView,
    mask_msaa_view: Option<wgpu::TextureView>,
    spec_tex: wgpu::Texture,
    spec_view: wgpu::TextureView,
    spec_msaa_view: Option<wgpu::TextureView>,
    temp_tex: wgpu::Texture,
    temp_view: wgpu::TextureView,
    h_bg_hdr_ptr: Option<wgpu::Texture>,
    h_bg: Option<wgpu::BindGroup>,
    v_bg: wgpu::BindGroup,
}

/// Complete LOD0 Hero NPC GPU renderer (constructed ONLY when `hero_features().any_enabled()`).
/// The hero people's pipelines, made from their WGSL (`PeopleHeroGpu::new`, and again in the
/// resident lab: `lab_pipes_build`).
pub(crate) struct HeroPipes {
    light_field_receivers: [bool; 2],
    morph_pipe: wgpu::ComputePipeline,
    gb_pipe: wgpu::ComputePipeline,
    shadow_pipe: wgpu::RenderPipeline,
    shadow_pipe_sloped: wgpu::RenderPipeline,
    skin_pipe: wgpu::RenderPipeline,
    sss_mask_pipe: Option<wgpu::RenderPipeline>,
    eye_opaque_pipe: Option<wgpu::RenderPipeline>,
    eye_cornea_pipe: Option<wgpu::RenderPipeline>,
    /// Post-SSSS premultiplied cornea + 3D tear-meniscus/caruncle pipeline (`sample_count == 1 && features.sss`)
    /// so the wet lower tear meniscus & pink inner caruncle sit cleanly OVER finished SSSS eyelid skin!
    eye_cornea_post_pipe: Option<wgpu::RenderPipeline>,
    hair_core_pipe: Option<wgpu::RenderPipeline>,
    hair_fringe_pipe: Option<wgpu::RenderPipeline>,
    /// Post-SSSS alpha-blended hair fringe pipeline (`sample_count == 1 && features.sss`)
    /// so translucent hair wisps/temple tufts blend cleanly OVER finished SSSS+spec skin!
    hair_fringe_post_pipe: Option<wgpu::RenderPipeline>,
    /// Dedicated 6-shell volumetric fur/peach-fuzz/stubble/wool pipelines (`--people-fur`).
    fur_pipe: Option<wgpu::RenderPipeline>,
    fur_post_pipe: Option<wgpu::RenderPipeline>,
    /// 2-pass Jimenez Separable SSS compute + render pipelines.
    ssss_h_pipe: Option<wgpu::ComputePipeline>,
    ssss_v_pipe: Option<wgpu::RenderPipeline>,
    /// `people_hero_velocity.wgsl` (with `PeopleHeroGpu::velocity`).
    vel_pipe: Option<wgpu::RenderPipeline>,
}

/// (the resident lab) The hero pipelines' builder and the shader features it ran under.
type LabHeroBuild = (crate::look::ShaderFeatures, Box<dyn Fn() -> HeroPipes + Send + Sync>);

pub struct PeopleHeroGpu {
    /// Reset on both upload and camera update. No per-draw queries or
    /// readbacks. Only the status request expands the flags per subject.
    portrait_passes: AtomicU32,
    skin_sample: std::sync::OnceLock<Mutex<Option<PortraitSkinSample>>>,
    inset: Option<inset::Shadow>,
    features: HeroPeopleFeatures,
    sample_count: u32,
    debug_ids: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Shared references to base `AgentsGpu` buffers.
    base_vbuf: wgpu::Buffer,
    base_bones: wgpu::Buffer,
    base_materials: wgpu::Buffer,
    atlas_views: [wgpu::TextureView; 3],
    /// Hero index buffer pre-split by `(skin, eye_opaque, eye_cornea, hair)` per person mesh.
    hero_ibuf: Mutex<wgpu::Buffer>,
    /// Lookup from `base_vertex` -> `MeshSplit`.
    splits_by_base: Mutex<HashMap<u32, MeshSplit>>,
    /// Static hero buffers (extra vertex attrs, morph headers/deltas).
    extra_buf: Mutex<wgpu::Buffer>,
    morph_headers_buf: Mutex<wgpu::Buffer>,
    morph_deltas_buf: Mutex<wgpu::Buffer>,
    extra_first: AtomicU32,
    morph_headers_len: AtomicU32,
    hd_layer_count: AtomicU32,
    hd_body_layer_count: AtomicU32,
    /// Per-frame dynamic GPU buffers.
    dispatch_buf: wgpu::Buffer,
    instances_buf: wgpu::Buffer,
    morph_weights_buf: wgpu::Buffer,
    live_bones_buf: wgpu::Buffer,
    jobs_buf: wgpu::Buffer,
    skinned_vb: wgpu::Buffer,
    frame_buf: wgpu::Buffer,
    ssss_params_buf: wgpu::Buffer,
    ground_bounce_buf: wgpu::Buffer,
    /// (`--hero-bounce-light`) the near people's irradiance from the radiance cache.
    bounce: Option<bounce_light::BounceLight>,
    /// Detail pack & HD head/body/DNA skin-aux/wrinkle textures (swappable if HD layers attach later).
    detail_views: [wgpu::TextureView; 7], // pore, face_zones, iris_atlas, hair_strands, hair_flow, cloth_weave, fur_shells
    hd_views: Mutex<[wgpu::TextureView; 8]>, // hd_albedo, hd_normal, hd_hair_albedo, hd_hair_aux, hd_body_albedo, hd_body_normal, dna_skin_aux, dna_wrinkle_normal
    /// Active local 64x64 SF street reflection cubemap + SH9 buffer (`--hero-probe`, 1x1 stand-in when off).
    probe_binding: Mutex<(wgpu::TextureView, wgpu::Buffer)>,
    /// Active 256x256 4-layer Strand DOM resources (`--strand-hair`, 1x1 stand-ins when off).
    dom_views: (wgpu::TextureView, wgpu::TextureView, wgpu::Buffer),
    /// Dedicated Metal GPU 3D Strand Hair renderer (`None` when `--strand-hair` is off -> 0 bytes).
    strands: Option<crate::people_strands::PeopleStrandsGpu>,
    samp_clamp: wgpu::Sampler,
    samp_repeat: wgpu::Sampler,
    /// Bind group layouts & bind groups.
    morph_bgl: wgpu::BindGroupLayout,
    morph_bg: Mutex<wgpu::BindGroup>,
    draw_bgl: wgpu::BindGroupLayout,
    draw_bg: Mutex<wgpu::BindGroup>,
    /// The pipelines (`HeroPipes`) and, in the resident lab, their builder.
    pipes: HeroPipes,
    lab_pipes: Option<LabHeroBuild>,
    gb_bg: wgpu::BindGroup,
    ssss_h_bgl: Option<wgpu::BindGroupLayout>,
    ssss_v_bgl: Option<wgpu::BindGroupLayout>,
    ssss_targets: Mutex<Option<SsssTargets>>,
    /// Dedicated single-sample dynamic velocity pass (`people_hero_velocity.wgsl`, `None` on MSAA / debug_ids).
    velocity: Option<HeroVelocityGpu>,
    /// Per-frame active state.
    active_draws: Mutex<Vec<ActiveHeroDraw>>,
    last_instances: Mutex<Vec<HeroInstanceData>>,
    last_dst_bases: Mutex<Vec<u32>>,
    pending_strands: Mutex<Vec<eo_agents::HeroStrandInstance>>,
    last_time_sec: Mutex<Option<f64>>,
    cam_eye: Mutex<Vec3>,
    portrait_view: Mutex<portrait::View>,
    /// The selection camera's frustum. A hero out of view is the crowd's.
    cam_planes: Mutex<Option<[glam::Vec4; 6]>>,
    /// Runtime hero draw budget (`HERO_DRAW_RADIUS_M` / `HERO_MAX_INSTANCES` by default; tightened by `eo-app` on non-hyper).
    draw_radius_m: Mutex<f32>,
    max_draw_slots: AtomicU32,
    /// Which of the last hero frame's instances were drawn (bit per instance, `hero_selection`).
    selection: std::sync::atomic::AtomicU64,
    active_verts: AtomicU32,
    active_heroes: AtomicU32,
    frame_counter: AtomicU32,
    /// Last claimed `ag_agents` indices (for crowd camera dedup).
    claimed_agents: Mutex<Vec<u32>>,
    pub bytes: u64,
}

// ---- Pure Rust Math Mirrors for Unit Testing ----

/// Exact Rust mirror of `people_hero_hair.wgsl::hhair_bsdf` (Marschner R + TT + TRT + Dual-Scattering).
pub fn marschner_hair_bsdf(t: Vec3, n: Vec3, v: Vec3, l: Vec3, albedo: Vec3, beta_r: f32, shift_jitter: f32) -> Vec3 {
    const ALPHA_R: f32 = -0.0908;
    const ALPHA_TT: f32 = 0.0454;
    const ALPHA_TRT: f32 = 0.1361;
    let gaussian = |x: f32, beta: f32| -> f32 {
        let b = beta.max(0.035);
        (-(x * x) / (2.0 * b * b)).exp() / (2.506_628_3 * b)
    };
    let fresnel = |cos_t: f32| -> f32 {
        let f0 = 0.0465_f32;
        let m = (1.0 - cos_t).clamp(0.0, 1.0);
        f0 + (1.0 - f0) * m.powi(5)
    };
    let t = t.normalize_or_zero();
    let n = n.normalize_or_zero();
    let v = v.normalize_or_zero();
    let l = l.normalize_or_zero();

    let sin_ti = l.dot(t).clamp(-0.995, 0.995);
    let sin_to = v.dot(t).clamp(-0.995, 0.995);
    let ti = sin_ti.asin();
    let to = sin_to.asin();
    let theta_h = 0.5 * (ti + to);
    let theta_d = 0.5 * (to - ti);
    let cos_d = theta_d.cos().max(0.05);
    let inv_cos2 = (1.0 / (cos_d * cos_d).max(0.08)).min(1.35);

    let l_perp = l - t * sin_ti;
    let v_perp = v - t * sin_to;
    let lp2 = l_perp.length_squared();
    let vp2 = v_perp.length_squared();
    let cos_phi = if lp2 > 1e-6 && vp2 > 1e-6 {
        (l_perp.dot(v_perp) / (lp2 * vp2).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let fres_r = fresnel(cos_d * (0.5 * (1.0 + cos_phi)).clamp(0.0, 1.0).sqrt());
    // For TT (forward transmission through the cylinder center at phi ~ pi / cos_phi ~ -1),
    // light enters near normal incidence: cos_gamma_i ~ cos_d * sin(phi/2) = cos_d * sqrt(0.5*(1 - cos_phi)).
    let fres_tt = fresnel(cos_d * (0.5 * (1.0 - cos_phi)).clamp(0.0, 1.0).sqrt());
    let fres_trt = fresnel((cos_d * 0.85).clamp(0.0, 1.0));
    let col = albedo.clamp(Vec3::splat(0.012), Vec3::splat(0.96));

    // R lobe (silky tip-shifted uncolored cuticle highlight, synced with `people_hero_hair.wgsl::hhair_bsdf`)
    let m_r = gaussian(theta_h - (ALPHA_R + shift_jitter), beta_r);
    let n_r = 0.25 * (0.5 * (1.0 + cos_phi)).clamp(0.0, 1.0).sqrt();
    let lobe_r = Vec3::splat(fres_r * m_r * n_r * 0.26);

    // TT lobe (forward backlit transmission halo — peaks cleanly when cos_phi -> -1!)
    let m_tt = gaussian(theta_h - (ALPHA_TT - shift_jitter * 0.5), beta_r * 0.78);
    let phi_back = (-cos_phi).clamp(-1.0, 1.0).acos();
    let n_tt = (-(phi_back * phi_back) / 0.42).exp() * 0.55;
    let a_tt = Vec3::new(col.x.powf(0.55), col.y.powf(0.55), col.z.powf(0.55));
    let t_fres_tt = (1.0 - fres_tt) * (1.0 - fres_tt);
    let lobe_tt = a_tt * (t_fres_tt * m_tt * n_tt * 0.58);

    // TRT lobe (melanin-tinted root-shifted secondary internal reflection)
    let m_trt = gaussian(theta_h - (ALPHA_TRT + shift_jitter * 1.2), beta_r * 1.95);
    let n_trt = 0.22 + 0.30 * (-((cos_phi - 0.65).powi(2)) / 0.28).exp();
    let t_fres_trt = (1.0 - fres_trt) * (1.0 - fres_trt) * fres_trt;
    let a_trt = Vec3::new(col.x.powf(1.15), col.y.powf(1.15), col.z.powf(1.15)) * t_fres_trt;
    let lobe_trt = a_trt * (m_trt * n_trt * 1.45);

    let single_raw = (lobe_r + lobe_tt + lobe_trt) * inv_cos2;
    let single = single_raw / (Vec3::ONE + single_raw * 0.45);

    // Dual-scattering multiple-scatter approximation (achromatic luminance-scaled `k_ms` matching `people_hero_hair.wgsl`)
    let wrap_nl = (n.dot(l) * 0.5 + 0.5).clamp(0.0, 1.0);
    let c_lum = col.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let k_ms = (0.56 + 0.56 * c_lum.max(1e-4).powf(0.40)).clamp(0.56, 1.06);
    let multi = (col * k_ms / std::f32::consts::PI) * (0.28 + 0.72 * wrap_nl);

    (single + multi).max(Vec3::ZERO)
}

/// Extract `#ifdef_<tag>` .. `#endif_<tag>` from a WGSL template (matches `props_wires.wgsl`).
fn preprocess_ifdef(src: &str, active_tag: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut keep = true;
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(tag) = trimmed.strip_prefix("#ifdef_") {
            keep = tag == active_tag;
            continue;
        }
        if trimmed.starts_with("#endif_") {
            keep = true;
            continue;
        }
        if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub mod station_lamps;
pub mod bounce_light;

/// Group 0 of the hero skin, eye, hair, fur and strand draws.
pub(crate) fn draw_layout_entries(inset: bool, bounce: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
    let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
    let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
    let tex_arr = |b| entry(b, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false });
    let tex_2d = |b| entry(b, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false });
    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let fs = wgpu::ShaderStages::FRAGMENT;
    let mut entries = vec![
        entry(0, vf, ubuf),
        entry(1, vf, sbuf(true)),
        entry(2, vf, sbuf(true)),
        tex_arr(3),
        tex_arr(4),
        tex_arr(5),
        tex_arr(6),
        tex_arr(7),
        tex_arr(8),
        tex_arr(9),
        tex_2d(10),
        tex_2d(11),
        tex_2d(12),
        tex_2d(13),
        tex_2d(14),
        entry(15, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        entry(16, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        tex_arr(17),
        tex_arr(18),
        tex_2d(19),
        tex_2d(20),
        // Phase 1 Unified DNA, Local SF Probe & GPU 3D Strand DOM
        tex_arr(21),
        tex_arr(22),
        entry(23, fs, sbuf(true)),
        tex_arr(24),
        entry(25, fs, sbuf(true)),
        entry(26, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
        tex_2d(27),
        entry(28, fs, ubuf),
        entry(29, fs, sbuf(true)),
    ];
    if inset {
        entries.push(entry(30, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }));
        entries.push(entry(31, fs, ubuf));
    }
    if bounce {
        entries.push(entry(bounce_light::BINDING, fs, sbuf(true)));
    }
    entries
}

/// Build validated WGSL source for each dedicated hero module (also used by compilation tests).
pub fn hero_shader_sources(features: HeroPeopleFeatures, debug_ids: bool) -> HeroShaderSources {
    let ids_wrap = |entries: &[(&str, &str)]| -> String {
        if !debug_ids {
            return String::new();
        }
        let mut s = String::from("\nstruct HeroIdsOut { @location(0) color: vec4<f32>, @location(1) ids: vec2<u32> };\n");
        for &(entry, eval) in entries {
            s.push_str(&format!(
                "@fragment fn {entry}_ids(in: HeroVertOut, @builtin(front_facing) is_front: bool) -> HeroIdsOut {{ var o: HeroIdsOut; o.color = {eval}(in, is_front); o.ids = vec2<u32>(0xffffffffu, 0xffffffffu); return o; }}\n"
            ));
        }
        s
    };
    let fur_ids_wrap = if debug_ids {
        "\nstruct HeroIdsOut { @location(0) color: vec4<f32>, @location(1) ids: vec2<u32> };\n@fragment fn hero_fur_fs_ids(in: HeroFurVertOut) -> HeroIdsOut { var o: HeroIdsOut; o.color = hero_fur_eval(in); o.ids = vec2<u32>(0xffffffffu, 0xffffffffu); return o; }\n"
    } else {
        ""
    };
    let header = format!(
        "{}\n{}\n{}\n{}\n{}\n",
        crate::look::look_common_source(),
        features.wgsl_consts(),
        crate::wgsl!("people_hero_common.wgsl"),
        crate::wgsl!("people_hero_collection.wgsl"),
        hero_ambient_source(),
    );
    let inset = if features.inset_shadows {
        crate::wgsl!("people_hero_inset.wgsl").to_string()
    } else {
        concat!(
            "fn hero_inset_limit(world: vec3<f32>, ng: vec3<f32>, slot: u32) -> f32 { return 1.0; }\n",
            "fn hero_inset_receiver(world: vec3<f32>, ng: vec3<f32>, slot: u32, globe: bool) -> f32 { return 1.0; }",
        ).to_string()
    };
    let field_header = field_receivers::header(&header, debug_ids);
    let receiver_header = field_header.as_deref().unwrap_or(&header);
    let cloth = wardrobe::source(features.people_wardrobe);
    let generated = wardrobe::generated_skin();
    let skin_header = wardrobe::header(features.people_wardrobe, receiver_header);
    let ssss_raw = crate::wgsl!("people_hero_ssss.wgsl");
    HeroShaderSources {
        light_field_receivers: field_header.is_some(),
        morph: format!("{}\n{}", hero_skin_deformation(), crate::wgsl!("people_skin_morph.wgsl")),
        ground_bounce: format!("{}\n{}", crate::look::look_common_source(), crate::wgsl!("people_hero_ground_bounce.wgsl")),
        skin: bounce_light::apply(format!("{skin_header}{inset}\n{cloth}\n{generated}\n{}\n{}", crate::wgsl!("people_hero_skin.wgsl"), ids_wrap(&[("hero_skin_fs", "hero_skin_eval")]))),
        eye: bounce_light::apply(format!("{receiver_header}{inset}\nconst HEYE_SOURCE_CHART: bool = {};\n{}\n{}", features.eye_chart, crate::wgsl!("people_hero_eye.wgsl"), ids_wrap(&[("hero_eye_fs", "hero_eye_eval")]))),
        hair: bounce_light::apply(format!(
            "{header}{}\n{}",
            crate::wgsl!("people_hero_hair.wgsl"),
            ids_wrap(&[("hero_hair_core_fs", "hero_hair_core_eval"), ("hero_hair_fringe_fs", "hero_hair_fringe_eval")])
        )),
        fur: bounce_light::apply(format!("{header}{}\n{fur_ids_wrap}", crate::wgsl!("people_hero_fur.wgsl"))),
        ssss_h: preprocess_ifdef(ssss_raw, "h"),
        ssss_v: preprocess_ifdef(ssss_raw, "v"),
        velocity: hero_velocity_shader_source(),
    }
}

fn hero_skin_deformation() -> String {
    format!("{}\n{}", wardrobe::lids(), crate::wgsl!("people_hero/lock_clearance.wgsl"))
}

/// Composed WGSL source for `people_hero_velocity.wgsl` (shared by runtime pipeline & tests).
pub fn hero_velocity_shader_source() -> String {
    format!("{}\n{}\n{}", crate::look::look_common_source(), hero_skin_deformation(), crate::wgsl!("people_hero_velocity.wgsl"))
}

/// The city's ambient volume (ambient.wgsl, its plane and both levels), multi-volume interior
/// evaluator (`interior_volumes.wgsl`), and clustered light-shadow lookup (`light_shadow_use.wgsl`)
/// shared by all hero shaders (`people_hero_skin/eye/hair/fur` and `people_strands`), with the
/// street's own sky read at the point as the agents' module reads it (`AMB_OL_STREET` off), and
/// the physical daylight's weight it reads (look_light.wgsl `lk_phys`).
pub(crate) fn hero_ambient_source() -> String {
    let amb = crate::ambient::wgsl(crate::ambient::ShaderLevels::Full).replacen("const AMB_OL_STREET: bool = true;", "const AMB_OL_STREET: bool = false;", 1);
    let ls = crate::light_shadow::use_wgsl(crate::look::shader_features().light_shadows());
    format!(
        "fn lk_phys() -> f32 {{\n    if (!SF_PHYS_SKY) {{\n        return 0.0;\n    }}\n    return clamp(look.hemi_sky.w, 0.0, 1.0);\n}}\n{amb}\n{}\n{ls}",
        crate::interior_volumes::WGSL,
    )
}

pub struct HeroShaderSources {
    pub light_field_receivers: bool,
    pub morph: String,
    pub ground_bounce: String,
    pub skin: String,
    pub eye: String,
    pub hair: String,
    pub fur: String,
    pub ssss_h: String,
    pub ssss_v: String,
    pub velocity: String,
}

// ---- Hero Detail Pack Loading & Procedural Fallbacks ----

/// The bytes of a shipped detail map, refused (None: the procedural stand-in) unless
/// its `<name>.provenance.json` beside it exists and its `bytes` and `sha256` match.
fn read_verified_png(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    let prov: serde_json::Value = serde_json::from_slice(&std::fs::read(path.with_extension("provenance.json")).ok()?).ok()?;
    let ok = prov.get("bytes").and_then(|v| v.as_u64()) == Some(bytes.len() as u64)
        && prov.get("sha256").and_then(|v| v.as_str()) == Some(eo_assets::glb::sha256_hex(&bytes).as_str());
    if !ok {
        eprintln!("people_hero: {} does not match its provenance; the procedural stand-in instead", path.display());
    }
    ok.then_some(bytes)
}

fn decode_png_rgba(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    let bytes = read_verified_png(path)?;
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf.chunks_exact(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        png::ColorType::Grayscale => buf.into_iter().flat_map(|g| [g, g, g, 255]).collect(),
        _ => return None,
    };
    Some((info.width, info.height, rgba))
}

fn hero_assets_dir() -> Option<PathBuf> {
    let paths = eo_data::DataPaths::discover().ok()?;
    let dir = paths.repo_root.join("public/assets/characters/hero");
    dir.is_dir().then_some(dir)
}

fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263)) as u32 ^ seed.wrapping_mul(1_274_126_177);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) >> 8) as f32 / 16_777_216.0
}

/// Synthesize a tileable procedural skin pore micro-normal + cavity + oiliness texture (256x256).
fn synth_pore_detail(res: u32) -> Vec<u8> {
    let mut height = vec![0.0f32; (res * res) as usize];
    let cells = 32i32;
    for y in 0..res {
        for x in 0..res {
            let u = x as f32 / res as f32 * cells as f32;
            let v = y as f32 / res as f32 * cells as f32;
            let ix = u.floor() as i32;
            let iy = v.floor() as i32;
            let mut d1 = 10.0f32;
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let cx = (ix + ox).rem_euclid(cells);
                    let cy = (iy + oy).rem_euclid(cells);
                    let px = (ix + ox) as f32 + 0.15 + 0.70 * hash2(cx, cy, 11);
                    let py = (iy + oy) as f32 + 0.15 + 0.70 * hash2(cx, cy, 29);
                    let d = ((u - px).powi(2) + (v - py).powi(2)).sqrt();
                    d1 = d1.min(d);
                }
            }
            // Concave pore dimple + fine dermal grain
            let pore = (d1 / 0.42).clamp(0.0, 1.0);
            let dimple = pore * pore * (3.0 - 2.0 * pore);
            let grain = 0.08 * ((u * 2.3).sin() * (v * 2.1).cos() + 0.5 * ((u + v) * 3.7).sin());
            height[(y * res + x) as usize] = (dimple * 0.85 + 0.15 + grain).clamp(0.0, 1.0);
        }
    }
    let mut out = vec![0u8; (res * res * 4) as usize];
    for y in 0..res {
        let ym = (y + res - 1) % res;
        let yp = (y + 1) % res;
        for x in 0..res {
            let xm = (x + res - 1) % res;
            let xp = (x + 1) % res;
            let hx = height[(y * res + xp) as usize] - height[(y * res + xm) as usize];
            let hy = height[(yp * res + x) as usize] - height[(ym * res + x) as usize];
            let n = Vec3::new(-hx * 2.2, -hy * 2.2, 1.0).normalize();
            let h = height[(y * res + x) as usize];
            let oil = (0.48 + 0.18 * (x as f32 * 0.12).sin() * (y as f32 * 0.14).cos()).clamp(0.0, 1.0);
            let o = ((y * res + x) * 4) as usize;
            out[o] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 2] = (h.clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 3] = (oil * 255.0) as u8;
        }
    }
    out
}

/// Synthesize anatomical facial roughness/thickness/wrinkle zone map (256x256).
fn synth_face_zones(res: u32) -> Vec<u8> {
    let mut out = vec![0u8; (res * res * 4) as usize];
    for y in 0..res {
        let v = y as f32 / res as f32;
        for x in 0..res {
            let u = x as f32 / res as f32;
            let dx = (u - 0.5).abs();
            // T-zone oilier (lower R -> rough ~0.32), cheeks/jaw matter (higher R -> rough ~0.52)
            let nose = (-((dx / 0.10).powi(2) + ((v - 0.48) / 0.22).powi(2))).exp();
            let forehead = (-((dx / 0.28).powi(2) + ((v - 0.24) / 0.12).powi(2))).exp();
            let chin = (-((dx / 0.12).powi(2) + ((v - 0.78) / 0.10).powi(2))).exp();
            let t_zone = (nose + forehead * 0.8 + chin * 0.7).clamp(0.0, 1.0);
            let zone_r = (0.88 - 0.72 * t_zone).clamp(0.0, 1.0);
            // Thin features: ears at u edges, nostrils, lips
            let ear = ((dx - 0.36) / 0.12).clamp(0.0, 1.0);
            let lip = (-((dx / 0.14).powi(2) + ((v - 0.67) / 0.05).powi(2))).exp();
            let thick = (0.85 - 0.65 * ear - 0.45 * lip - 0.25 * nose).clamp(0.10, 1.0);
            // Frown wrinkle mask: forehead + glabella
            let frown = (forehead + (-((dx / 0.08).powi(2) + ((v - 0.34) / 0.07).powi(2))).exp()).clamp(0.0, 1.0);
            // Smile wrinkle mask: outer eye crow's-feet + nasolabial
            let crow = (-(((dx - 0.23) / 0.08).powi(2) + ((v - 0.42) / 0.07).powi(2))).exp();
            let naso = (-(((dx - 0.14) / 0.06).powi(2) + ((v - 0.60) / 0.11).powi(2))).exp();
            let smile = (crow + naso).clamp(0.0, 1.0);
            let o = ((y * res + x) * 4) as usize;
            out[o] = (zone_r * 255.0) as u8;
            out[o + 1] = (thick * 255.0) as u8;
            out[o + 2] = (frown * 255.0) as u8;
            out[o + 3] = (smile * 255.0) as u8;
        }
    }
    out
}

/// Synthesize canonical 512x256 4x2 iris atlas (8 realistic eye colors).
fn synth_iris_atlas_4x2(cell: u32) -> (u32, u32, Vec<u8>) {
    let w = cell * 4;
    let h = cell * 2;
    let palettes: [([f32; 3], [f32; 3]); 8] = [
        ([0.32, 0.17, 0.07], [0.52, 0.30, 0.12]), // 0 brown
        ([0.24, 0.26, 0.12], [0.54, 0.40, 0.14]), // 1 hazel
        ([0.14, 0.30, 0.48], [0.34, 0.56, 0.72]), // 2 blue
        ([0.15, 0.33, 0.20], [0.40, 0.52, 0.24]), // 3 green
        ([0.12, 0.06, 0.03], [0.24, 0.12, 0.06]), // 4 dark brown
        ([0.46, 0.28, 0.07], [0.72, 0.48, 0.14]), // 5 amber
        ([0.22, 0.32, 0.42], [0.45, 0.55, 0.64]), // 6 steel blue
        ([0.36, 0.15, 0.06], [0.56, 0.26, 0.11]), // 7 warm chestnut
    ];
    let mut out = vec![0u8; (w * h * 4) as usize];
    for idx in 0..8u32 {
        let cx0 = (idx % 4) * cell;
        let cy0 = (idx / 4) * cell;
        let (outer, inner) = palettes[idx as usize];
        for ly in 0..cell {
            let py = (ly as f32 + 0.5) / cell as f32 - 0.5;
            for lx in 0..cell {
                let px = (lx as f32 + 0.5) / cell as f32 - 0.5;
                let r = (px * px + py * py).sqrt() / 0.46;
                let ang = py.atan2(px);
                let fib = 0.5 + 0.28 * (ang * 54.0 + r * 6.0).sin() + 0.22 * (ang * 92.0 - r * 11.0).cos();
                let col_t = (1.0 - r).clamp(0.0, 1.0);
                let limbus = ((r - 0.80) / 0.20).clamp(0.0, 1.0);
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    let base = outer[c] * (1.0 - col_t * 0.55) + inner[c] * (col_t * 0.55);
                    let f = base * (0.72 + 0.52 * fib) * (1.0 - 0.78 * limbus);
                    // sRGB encode for Rgba8UnormSrgb upload
                    rgb[c] = if f <= 0.003_130_8 { f * 12.92 } else { 1.055 * f.clamp(0.0, 1.0).powf(1.0 / 2.4) - 0.055 };
                }
                let o = (((cy0 + ly) * w + (cx0 + lx)) * 4) as usize;
                out[o] = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                out[o + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                out[o + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                out[o + 3] = 255;
            }
        }
    }
    (w, h, out)
}

/// Synthesize canonical hair strand alpha/flow_x/root_to_tip/strand_id atlas + flow map (256x256).
fn synth_hair_strands(res: u32) -> (Vec<u8>, Vec<u8>) {
    let mut strands = vec![0u8; (res * res * 4) as usize];
    let mut flow = vec![0u8; (res * res * 4) as usize];
    let cols = 8.0f32;
    for y in 0..res {
        let v = y as f32 / res as f32; // 0 root -> 1 tip
        for x in 0..res {
            let u = x as f32 / res as f32;
            let col_f = u * cols;
            let col_id = col_f.floor() as i32;
            let lu = col_f.fract();
            // Taper clump width smoothly toward tips
            let half_w = 0.46 * (1.0 - 0.65 * v * v);
            let center = 0.5 + 0.07 * (v * 5.0 + col_id as f32 * 1.7).sin();
            let dist = (lu - center).abs();
            // Fine individual hair strands inside each clump
            let strand_idx = ((lu * 24.0).floor() as i32) + col_id * 31;
            let sid = hash2(strand_idx, 7, 131);
            let tip_len = 0.72 + 0.28 * hash2(strand_idx, 19, 97);
            let in_len = ((tip_len - v) / 0.14).clamp(0.0, 1.0);
            let strand_wave = 0.5 + 0.5 * ((lu * 24.0 * std::f32::consts::TAU).sin());
            let clump_env = ((half_w - dist) / 0.10).clamp(0.0, 1.0);
            let alpha = (clump_env * in_len * (0.45 + 0.55 * strand_wave)).clamp(0.0, 1.0);
            let fx = (0.5 + 0.25 * (v * 5.0 + col_id as f32 * 1.7).cos()).clamp(0.0, 1.0);
            let depth_ao = (0.35 + 0.65 * clump_env * (0.4 + 0.6 * v)).clamp(0.0, 1.0);
            let o = ((y * res + x) * 4) as usize;
            // Canonical #19: R=alpha, G=flow_x, B=root_to_tip, A=strand_id
            strands[o] = (alpha * 255.0) as u8;
            strands[o + 1] = (fx * 255.0) as u8;
            strands[o + 2] = (v * 255.0) as u8;
            strands[o + 3] = (sid * 255.0) as u8;
            // Flow map: RG=tangentXY, B=curv, A=depthAO
            flow[o] = (fx * 255.0) as u8;
            flow[o + 1] = 242;
            flow[o + 2] = 128;
            flow[o + 3] = (depth_ao * 255.0) as u8;
        }
    }
    (strands, flow)
}

/// Synthesize a tileable procedural 2/2 cotton twill weave micro-normal (RG) +
/// inter-thread cavity AO (B) + raised microfiber fuzz height (A) fallback.
fn synth_cloth_weave(res: u32) -> Vec<u8> {
    let mut height = vec![0.0f32; (res * res) as usize];
    let mut fuzz = vec![0.0f32; (res * res) as usize];
    let threads = 32.0f32;
    for y in 0..res {
        let v = y as f32 / res as f32 * threads;
        let iy = v.floor() as i32;
        let fy = v.fract();
        for x in 0..res {
            let u = x as f32 / res as f32 * threads;
            let ix = u.floor() as i32;
            let fx = u.fract();
            // 2/2 diagonal twill: warp sits on top when (ix + iy) mod 4 < 2
            let warp_top = ((ix + iy).rem_euclid(4)) < 2;
            let wx = (fx * std::f32::consts::PI).sin().max(0.0);
            let wy = (fy * std::f32::consts::PI).sin().max(0.0);
            let h = if warp_top { 0.40 + 0.58 * wx * (0.65 + 0.35 * wy) } else { 0.40 + 0.58 * wy * (0.65 + 0.35 * wx) };
            let jitter = (hash2(ix, iy, 71) - 0.5) * 0.08;
            let idx = (y * res + x) as usize;
            height[idx] = (h + jitter).clamp(0.0, 1.0);
            fuzz[idx] = (0.35 + 0.55 * h + 0.15 * hash2(x as i32, y as i32, 193)).clamp(0.0, 1.0);
        }
    }
    let mut out = vec![0u8; (res * res * 4) as usize];
    for y in 0..res {
        let ym = (y + res - 1) % res;
        let yp = (y + 1) % res;
        for x in 0..res {
            let xm = (x + res - 1) % res;
            let xp = (x + 1) % res;
            let hx = height[(y * res + xp) as usize] - height[(y * res + xm) as usize];
            let hy = height[(yp * res + x) as usize] - height[(ym * res + x) as usize];
            let n = Vec3::new(-hx * 2.6, -hy * 2.6, 1.0).normalize();
            let idx = (y * res + x) as usize;
            let o = idx * 4;
            out[o] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 1] = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 2] = (height[idx] * 255.0) as u8;
            out[o + 3] = (fuzz[idx] * 255.0) as u8;
        }
    }
    out
}

/// Synthesize a tileable procedural 6-shell volumetric fur / stubble / peach-fuzz atlas fallback:
/// R = tapered strand height, G = periodic clump/curl phase, B = per-fiber AO/shade, A = fine micro-fuzz.
fn synth_fur_shells(res: u32) -> Vec<u8> {
    let mut out = vec![0u8; (res * res * 4) as usize];
    let cells_main = 48i32;
    let cells_fine = 72i32;
    let tau = std::f32::consts::TAU;
    for y in 0..res {
        let vf = y as f32 / res as f32;
        for x in 0..res {
            let uf = x as f32 / res as f32;
            let sample_layer = |cells: i32, seed: u32| -> (f32, f32) {
                let u = uf * cells as f32;
                let v = vf * cells as f32;
                let ix = u.floor() as i32;
                let iy = v.floor() as i32;
                let mut best_h = 0.0f32;
                let mut best_s = 0.5f32;
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let cx = (ix + ox).rem_euclid(cells);
                        let cy = (iy + oy).rem_euclid(cells);
                        let px = (ix + ox) as f32 + 0.12 + 0.76 * hash2(cx, cy, seed);
                        let py = (iy + oy) as f32 + 0.12 + 0.76 * hash2(cx, cy, seed + 17);
                        let d = ((u - px).powi(2) + (v - py).powi(2)).sqrt();
                        let rad = 0.28 + 0.24 * hash2(cx, cy, seed + 41);
                        if d < rad {
                            let max_h = 0.28 + 0.72 * hash2(cx, cy, seed + 73).powf(1.4);
                            let h = max_h * (1.0 - d / rad).powf(0.85);
                            if h > best_h {
                                best_h = h;
                                best_s = 0.35 + 0.65 * hash2(cx, cy, seed + 97);
                            }
                        }
                    }
                }
                (best_h, best_s)
            };
            let (h_main, s_main) = sample_layer(cells_main, 211);
            let (h_fine, _) = sample_layer(cells_fine, 353);
            let clump = 0.5 + 0.28 * (uf * tau * 4.0 + (vf * tau * 3.0).sin()).sin() + 0.22 * (vf * tau * 6.0 - (uf * tau * 5.0).cos()).cos();
            let o = ((y * res + x) * 4) as usize;
            out[o] = (h_main.clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 1] = (clump.clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 2] = (s_main.clamp(0.0, 1.0) * 255.0) as u8;
            out[o + 3] = (h_fine.clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    out
}

/// Repack a 2x2 square iris atlas (+ optional dark-brown iris) into canonical 4x2 layout.
fn repack_iris_2x2_to_4x2(w: u32, h: u32, rgba: &[u8], dark_brown: Option<(u32, u32, Vec<u8>)>) -> (u32, u32, Vec<u8>) {
    let cell = (w / 2).min(h / 2).max(1);
    let out_w = cell * 4;
    let out_h = cell * 2;
    let mut out = vec![0u8; (out_w * out_h * 4) as usize];
    let copy_cell = |dst: &mut [u8], dst_idx: u32, src: &[u8], sw: u32, sh: u32, sx0: u32, sy0: u32, scell: u32, mul: [f32; 3]| {
        let dx0 = (dst_idx % 4) * cell;
        let dy0 = (dst_idx / 4) * cell;
        for ly in 0..cell {
            let sy = (sy0 + (ly * scell / cell)).min(sh - 1);
            for lx in 0..cell {
                let sx = (sx0 + (lx * scell / cell)).min(sw - 1);
                let si = ((sy * sw + sx) * 4) as usize;
                let di = (((dy0 + ly) * out_w + (dx0 + lx)) * 4) as usize;
                for c in 0..3 {
                    dst[di + c] = ((src[si + c] as f32) * mul[c]).clamp(0.0, 255.0) as u8;
                }
                dst[di + 3] = 255;
            }
        }
    };
    // Cells 0..3 straight from 2x2 (brown, hazel, blue, green)
    copy_cell(&mut out, 0, rgba, w, h, 0, 0, cell, [1.0, 1.0, 1.0]);
    copy_cell(&mut out, 1, rgba, w, h, cell, 0, cell, [1.0, 1.0, 1.0]);
    copy_cell(&mut out, 2, rgba, w, h, 0, cell, cell, [1.0, 1.0, 1.0]);
    copy_cell(&mut out, 3, rgba, w, h, cell, cell, cell, [1.0, 1.0, 1.0]);
    // Cell 4: dark brown (dedicated file if present, else darkened brown)
    if let Some((dw, dh, db)) = dark_brown {
        copy_cell(&mut out, 4, &db, dw, dh, 0, 0, dw.min(dh), [1.0, 1.0, 1.0]);
    } else {
        copy_cell(&mut out, 4, rgba, w, h, 0, 0, cell, [0.55, 0.48, 0.44]);
    }
    // Cells 5..7: amber, steel-blue, warm chestnut variations
    copy_cell(&mut out, 5, rgba, w, h, cell, 0, cell, [1.20, 0.96, 0.62]);
    copy_cell(&mut out, 6, rgba, w, h, 0, cell, cell, [0.82, 0.88, 0.96]);
    copy_cell(&mut out, 7, rgba, w, h, 0, 0, cell, [1.14, 0.88, 0.76]);
    (out_w, out_h, out)
}

fn upload_rgba_2d(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, w: u32, h: u32, rgba: &[u8], srgb: bool) -> (wgpu::Texture, wgpu::TextureView, u64) {
    let fmt = if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
    let pot_mips = w.is_power_of_two() && h.is_power_of_two() && (w > 1 || h > 1);
    let mips = if pot_mips { w.max(h).ilog2() + 1 } else { 1 };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = 0u64;
    if pot_mips && w == h {
        let chain = crate::authored::mip_chain(rgba, w as usize, srgb);
        for (mip, level) in chain.iter().enumerate().take(mips as usize) {
            let r = (w >> mip).max(1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                level,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) },
                wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 },
            );
            bytes += level.len() as u64;
        }
    } else if pot_mips {
        // Rectangular power-of-two mip chain (e.g. `2048x1024` 4x2 `iris-atlas.png`)
        let to_lin = |c: u8| -> f32 {
            let x = c as f32 / 255.0;
            if srgb { if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) } } else { x }
        };
        let to_u8 = |v: f32| -> u8 {
            let x = v.clamp(0.0, 1.0);
            let e = if srgb { if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 } } else { x };
            (e.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        };
        let mut cur = rgba.to_vec();
        let mut cw = w;
        let mut ch = h;
        for mip in 0..mips {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &cur,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(cw * 4), rows_per_image: Some(ch) },
                wgpu::Extent3d { width: cw, height: ch, depth_or_array_layers: 1 },
            );
            bytes += cur.len() as u64;
            if mip + 1 == mips {
                break;
            }
            let nw = (cw / 2).max(1);
            let nh = (ch / 2).max(1);
            let mut next = vec![0u8; (nw * nh * 4) as usize];
            for y in 0..nh {
                let sy0 = (y * 2).min(ch - 1);
                let sy1 = (sy0 + 1).min(ch - 1);
                for x in 0..nw {
                    let sx0 = (x * 2).min(cw - 1);
                    let sx1 = (sx0 + 1).min(cw - 1);
                    let idxs = [
                        ((sy0 * cw + sx0) * 4) as usize,
                        ((sy0 * cw + sx1) * 4) as usize,
                        ((sy1 * cw + sx0) * 4) as usize,
                        ((sy1 * cw + sx1) * 4) as usize,
                    ];
                    let dst = ((y * nw + x) * 4) as usize;
                    for c in 0..3 {
                        let avg = 0.25 * (to_lin(cur[idxs[0] + c]) + to_lin(cur[idxs[1] + c]) + to_lin(cur[idxs[2] + c]) + to_lin(cur[idxs[3] + c]));
                        next[dst + c] = to_u8(avg);
                    }
                    let a_avg = 0.25 * (cur[idxs[0] + 3] as f32 + cur[idxs[1] + 3] as f32 + cur[idxs[2] + 3] as f32 + cur[idxs[3] + 3] as f32);
                    next[dst + 3] = a_avg.clamp(0.0, 255.0) as u8;
                }
            }
            cur = next;
            cw = nw;
            ch = nh;
        }
    } else {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        bytes = rgba.len() as u64;
    }
    let view = tex.create_view(&Default::default());
    (tex, view, bytes)
}

fn make_standin_array(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, srgb: bool, px: [u8; 4]) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &px,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

fn make_standin_depth_2d(device: &wgpu::Device, label: &str) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

fn make_standin_2d(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, px: [u8; 4]) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &px,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    tex.create_view(&Default::default())
}

fn make_standin_probe_cube(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hero-probe-standin"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 6 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let zero = [0u8; 24];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &zero,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 6 },
    );
    tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

/// Infer the exact power-of-two base resolution `(res, mip_count)` of a BC3/BC5 mip chain
/// (16 bytes per 4x4 block = `r * r` bytes per level for `r >= 4`) from its byte length.
pub fn infer_bc_square_res(byte_len: usize, fallback: u32) -> (u32, u32) {
    let mut res = 0u32;
    let mut cand = 4096u32;
    while cand >= 4 {
        if (cand as usize) * (cand as usize) <= byte_len {
            res = cand;
            break;
        }
        cand >>= 1;
    }
    if res == 0 {
        return (fallback.max(4), 1);
    }
    let mut mips = 0u32;
    let mut rem = byte_len;
    let mut r = res;
    while r >= 4 {
        let lvl = (r as usize) * (r as usize);
        if rem < lvl {
            break;
        }
        rem -= lvl;
        mips += 1;
        if r == 4 {
            break;
        }
        r >>= 1;
    }
    (res, mips.max(1))
}

/// Pack decoupled `(skin_layer, body_layer)` into `HeroInstanceData::rig_info[2]` (`#264`):
/// low 16 bits = `skin_layer`, high 16 bits = `0` (same as `skin_layer`) or `body_layer + 1`.
pub fn pack_hd_layer(skin_layer: u32, body_layer: Option<u32>) -> u32 {
    let lo = skin_layer & 0xffff;
    match body_layer {
        Some(b) if b != lo => lo | (((b + 1) & 0xffff) << 16),
        _ => lo,
    }
}

fn build_hd_arrays_from_bc(device: &wgpu::Device, queue: &wgpu::Queue, layers: &[eo_agents::people::HdHeadLayer]) -> ([wgpu::TextureView; 8], u64, u32, u32) {
    if layers.is_empty() {
        let (v, b) = build_hd_arrays(device, queue, &[]);
        return (v, b, 0, 0);
    }
    let count_for = |pred: fn(&eo_agents::people::HdHeadLayer) -> bool| -> u32 {
        layers.iter().rposition(pred).map_or(0, |i| (i + 1) as u32)
    };
    let n_head = count_for(|l| !l.head_albedo_bc3.is_empty());
    let n_head_nrm = count_for(|l| !l.head_normal_bc5.is_empty());
    let n_hair_alb = count_for(|l| !l.hair_albedo_bc3.is_empty());
    let n_hair_aux = count_for(|l| !l.hair_aux_bc3.is_empty());
    let n_body = count_for(|l| !l.body_albedo_bc3.is_empty() && !l.body_normal_bc5.is_empty());
    let n_skin_aux = count_for(|l| !l.skin_aux_bc3.is_empty());
    let n_wrinkle = count_for(|l| !l.wrinkle_normal_bc5.is_empty());

    if n_head == 0 && n_body == 0 {
        let (v, b) = build_hd_arrays(device, queue, &[]);
        return (v, b, 0, 0);
    }

    let fallback_res = layers.iter().find_map(|l| (l.res > 0).then_some(l.res.max(4))).unwrap_or(1024);
    let fallback_body_res = layers.iter().find_map(|l| (l.body_res > 0).then_some(l.body_res.max(4))).unwrap_or(fallback_res);
    let bc_native = device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    let labels = [
        "hero-hd-albedo",
        "hero-hd-normal",
        "hero-hd-hair-albedo",
        "hero-hd-hair-aux",
        "hero-hd-body-albedo",
        "hero-hd-body-normal",
        "hero-dna-skin-aux",
        "hero-dna-wrinkle-normal",
    ];
    let formats = if bc_native {
        [
            wgpu::TextureFormat::Bc3RgbaUnormSrgb,
            wgpu::TextureFormat::Bc5RgUnorm,
            wgpu::TextureFormat::Bc3RgbaUnormSrgb,
            wgpu::TextureFormat::Bc3RgbaUnorm,
            wgpu::TextureFormat::Bc3RgbaUnormSrgb,
            wgpu::TextureFormat::Bc5RgUnorm,
            wgpu::TextureFormat::Bc3RgbaUnorm,
            wgpu::TextureFormat::Bc5RgUnorm,
        ]
    } else {
        [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ]
    };
    let bc_kind = [0usize, 1, 0, 0, 0, 1, 0, 1]; // 0 = BC3, 1 = BC5
    let layer_counts = [n_head, n_head_nrm, n_hair_alb, n_hair_aux, n_body, n_body, n_skin_aux, n_wrinkle];
    fn slice_for(layer: &eo_agents::people::HdHeadLayer, k: usize) -> &[u8] {
        match k {
            0 => &layer.head_albedo_bc3,
            1 => &layer.head_normal_bc5,
            2 => &layer.hair_albedo_bc3,
            3 => &layer.hair_aux_bc3,
            4 => &layer.body_albedo_bc3,
            5 => &layer.body_normal_bc5,
            6 => &layer.skin_aux_bc3,
            _ => &layer.wrinkle_normal_bc5,
        }
    }
    let standin_for = |k: usize| -> wgpu::TextureView {
        match k {
            0 => make_standin_array(device, queue, "hero-hd-albedo-standin", true, [200, 155, 130, 128]),
            1 => make_standin_array(device, queue, "hero-hd-normal-standin", false, [128, 128, 255, 255]),
            2 => make_standin_array(device, queue, "hero-hd-hair-alb-standin", true, [45, 32, 22, 255]),
            3 => make_standin_array(device, queue, "hero-hd-hair-aux-standin", false, [255, 128, 255, 128]),
            4 => make_standin_array(device, queue, "hero-hd-body-alb-standin", true, [140, 140, 145, 0]),
            5 => make_standin_array(device, queue, "hero-hd-body-nrm-standin", false, [128, 128, 255, 255]),
            6 => make_standin_array(device, queue, "hero-dna-skin-aux-standin", false, [128, 255, 210, 128]),
            _ => make_standin_array(device, queue, "hero-dna-wrinkle-standin", false, [128, 128, 255, 255]),
        }
    };
    let mut bytes = 0u64;
    let views: Vec<wgpu::TextureView> = (0..8)
        .map(|k| {
            let n_k = layer_counts[k];
            if n_k == 0 {
                bytes += 4;
                return standin_for(k);
            }
            let sample_len = layers.iter().take(n_k as usize).map(|l| slice_for(l, k).len()).find(|&len| len > 0).unwrap_or(0);
            if sample_len == 0 {
                bytes += 4;
                return standin_for(k);
            }
            let fb = match k {
                2 | 3 => fallback_res.min(1024),
                4 | 5 => fallback_body_res,
                _ => fallback_res,
            };
            let (res_k, mips_k) = infer_bc_square_res(sample_len, fb);
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(labels[k]),
                size: wgpu::Extent3d { width: res_k, height: res_k, depth_or_array_layers: n_k },
                mip_level_count: mips_k,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: formats[k],
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (li, layer) in layers.iter().take(n_k as usize).enumerate() {
                let data = slice_for(layer, k);
                if data.is_empty() {
                    continue;
                }
                let mut at = 0usize;
                for mip in 0..mips_k {
                    let r = (res_k >> mip).max(4);
                    let lvl_bytes = eo_agents::rocketbox::bc_level_bytes(bc_kind[k], r);
                    let Some(level) = data.get(at..at + lvl_bytes) else { break };
                    at += lvl_bytes;
                    let origin = wgpu::Origin3d { x: 0, y: 0, z: li as u32 };
                    let size = wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 };
                    if bc_native {
                        let blocks = r.div_ceil(4);
                        let bpb = (lvl_bytes as u32) / (blocks * blocks);
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip, origin, aspect: wgpu::TextureAspect::All },
                            level,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(blocks * bpb), rows_per_image: Some(blocks) },
                            size,
                        );
                        bytes += lvl_bytes as u64;
                    } else {
                        let rgba = eo_agents::rocketbox::bc_level_rgba(bc_kind[k], level, r);
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip, origin, aspect: wgpu::TextureAspect::All },
                            &rgba,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) },
                            size,
                        );
                        bytes += rgba.len() as u64;
                    }
                }
            }
            tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
        })
        .collect();
    (
        [
            views[0].clone(),
            views[1].clone(),
            views[2].clone(),
            views[3].clone(),
            views[4].clone(),
            views[5].clone(),
            views[6].clone(),
            views[7].clone(),
        ],
        bytes,
        n_head,
        n_body,
    )
}

fn build_hd_arrays(device: &wgpu::Device, queue: &wgpu::Queue, layers: &[HeroHdHeadLayer]) -> ([wgpu::TextureView; 8], u64) {
    if layers.is_empty() {
        return (
            [
                make_standin_array(device, queue, "hero-hd-albedo-standin", true, [200, 155, 130, 128]),
                make_standin_array(device, queue, "hero-hd-normal-standin", false, [128, 128, 255, 255]),
                make_standin_array(device, queue, "hero-hd-hair-alb-standin", true, [45, 32, 22, 255]),
                make_standin_array(device, queue, "hero-hd-hair-aux-standin", false, [255, 128, 255, 128]),
                make_standin_array(device, queue, "hero-hd-body-alb-standin", true, [140, 140, 145, 0]),
                make_standin_array(device, queue, "hero-hd-body-nrm-standin", false, [128, 128, 255, 255]),
                make_standin_array(device, queue, "hero-dna-skin-aux-standin", false, [128, 255, 210, 128]),
                make_standin_array(device, queue, "hero-dna-wrinkle-standin", false, [128, 128, 255, 255]),
            ],
            32,
        );
    }
    let res = layers[0].res.max(1);
    let n = layers.len() as u32;
    let mips = if res.is_power_of_two() && res > 1 { res.ilog2() + 1 } else { 1 };
    let labels = ["hero-hd-albedo", "hero-hd-normal", "hero-hd-hair-albedo", "hero-hd-hair-aux"];
    let srgbs = [true, false, true, false];
    let mut bytes = 0u64;
    let views: Vec<wgpu::TextureView> = (0..4)
        .map(|k| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(labels[k]),
                size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: n },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if srgbs[k] { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (li, layer) in layers.iter().enumerate() {
                let data = match k {
                    0 => &layer.head_albedo,
                    1 => &layer.head_normal,
                    2 => &layer.hair_albedo,
                    _ => &layer.hair_aux,
                };
                if data.len() == (res * res * 4) as usize {
                    if mips > 1 {
                        let chain = crate::authored::mip_chain(data, res as usize, srgbs[k]);
                        for (mip, level) in chain.iter().enumerate().take(mips as usize) {
                            let r = (res >> mip).max(1);
                            queue.write_texture(
                                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: li as u32 }, aspect: wgpu::TextureAspect::All },
                                level,
                                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) },
                                wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 },
                            );
                            bytes += level.len() as u64;
                        }
                    } else {
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: li as u32 }, aspect: wgpu::TextureAspect::All },
                            data,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(res * 4), rows_per_image: Some(res) },
                            wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
                        );
                        bytes += data.len() as u64;
                    }
                }
            }
            tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
        })
        .collect();
    let body_alb = make_standin_array(device, queue, "hero-hd-body-alb-standin", true, [140, 140, 145, 0]);
    let body_nrm = make_standin_array(device, queue, "hero-hd-body-nrm-standin", false, [128, 128, 255, 255]);
    let dna_aux = make_standin_array(device, queue, "hero-dna-skin-aux-standin", false, [128, 255, 210, 128]);
    let dna_wrk = make_standin_array(device, queue, "hero-dna-wrinkle-standin", false, [128, 128, 255, 255]);
    ([views[0].clone(), views[1].clone(), views[2].clone(), views[3].clone(), body_alb, body_nrm, dna_aux, dna_wrk], bytes + 16)
}

/// Match the packed role in people_skin_morph.wgsl before any shader
/// fallback. Unknown roles can become skin through the atlas or HD head.
fn may_scatter(
    vertex: &eo_agents::AgentVertex,
    extra: Option<&HeroVertexExtra>,
    materials: &[eo_agents::AgentMaterial],
) -> bool {
    let flags = extra.map_or(0, |ex| ex.attrs[3]);
    let role = match u32::from(flags & 15) {
        HERO_ROLE_UNKNOWN => eo_agents::vertex_role(vertex.tag),
        role => role,
    };
    if matches!(role, HERO_ROLE_UNKNOWN | HERO_ROLE_FACE_SKIN | HERO_ROLE_BODY_SKIN | HERO_ROLE_LIPS) {
        return true;
    }
    if matches!(role, HERO_ROLE_TEETH | HERO_ROLE_GEAR) || flags & HERO_VFLAG_HD_BODY == 0 {
        return false;
    }
    // The generic HD body path can promote cloth to skin by texture alpha.
    // A collection page bypasses that path. If morphing clears the HD flags
    // (missing page or optical fallback), the explicit role still wins.
    let collection_page = flags & HERO_VFLAG_HD_UV != 0
        && materials.get((vertex.tag & 0xffff) as usize).is_some_and(|mat| {
            mat.flags & eo_agents::M_ATLAS != 0 && mat.flags & eo_agents::M_PERSON_ROLE_MASK != 0
        });
    !collection_page
}

/// Trim the ends and skip the largest interior run of certain discards.
/// This keeps face and body in order with at most two draws and no new
/// index storage, even if the reduced mesh interleaves surface types.
fn portrait_sss_spans(
    lib: &Library,
    extra: &[HeroVertexExtra],
    base: u32,
    first: u32,
    skin: &[u32],
) -> [[u32; 2]; 2] {
    let mut start = None;
    let mut end = first;
    let mut gap = first..first;
    for (i, tri) in skin.chunks_exact(3).enumerate() {
        // Keep mixed triangles regardless of which vertex supplies the flat tag.
        if !tri.iter().any(|&local| {
            let index = base as usize + local as usize;
            lib.vertices.get(index).is_none_or(|v| may_scatter(v, extra.get(index), &lib.materials))
        }) {
            continue;
        }
        let offset = first + 3 * i as u32;
        if start.is_some() && offset - end > gap.end - gap.start {
            gap = end..offset;
        }
        start.get_or_insert(offset);
        end = offset + 3;
    }
    let start = start.unwrap_or(first);
    if gap.is_empty() {
        [[start, end], [0, 0]]
    } else {
        [[start, gap.start], [gap.end, end]]
    }
}

// Hero attributes use library vertex indices. Vehicles before the first
// person and models after the last person cannot occur in a skin job.
// Keep a single borrowed span so shared meshes and gaps keep their indices.
// The empty binding is a dummy vertex and must never be read as vertex 0.
fn person_attributes<'a>(
    extra: &'a [HeroVertexExtra],
    splits: &HashMap<u32, MeshSplit>,
    portrait: bool,
) -> (u32, &'a [HeroVertexExtra]) {
    if extra.is_empty() {
        return (HERO_NO_INDEX, &[]);
    }
    if !portrait {
        return (0, extra);
    }
    let mut first = extra.len();
    let mut end = 0;
    for s in splits.values().filter(|s| s.vert_count != 0) {
        first = first.min(s.base_vertex as usize);
        end = end.max(s.base_vertex.saturating_add(s.vert_count) as usize);
    }
    let end = end.min(extra.len());
    if first >= end {
        return (HERO_NO_INDEX, &[]);
    }
    (first as u32, &extra[first..end])
}

/// Build pre-split `(skin, eye_opaque, eye_cornea, hair)` index buffer for all person meshes.
fn build_mesh_splits(lib: &Library, extra: &[HeroVertexExtra], features: HeroPeopleFeatures) -> (Vec<u32>, HashMap<u32, MeshSplit>) {
    let mut out_idx: Vec<u32> = Vec::new();
    let mut map: HashMap<u32, MeshSplit> = HashMap::new();
    let wardrobe = features.live_pose
        .then(|| crate::agents::rt_wardrobe::Wardrobe::original(lib));

    // Map each person model index to its bind-space eye midpoint + face height from `HeroModelMeta`
    // so 3D head-local anatomical zones stay 100% locked across all 115 Rocketbox avatars.
    let mut head_origins: HashMap<u32, [f32; 4]> = HashMap::new();
    for hm in &lib.meta.hero_models {
        let scale = if hm.head_center[3] > 0.05 { hm.head_center[3] } else { 0.22 };
        let origin = if hm.eye_left[3] > 0.001 && hm.eye_right[3] > 0.001 {
            [
                0.5 * (hm.eye_left[0] + hm.eye_right[0]),
                0.5 * (hm.eye_left[1] + hm.eye_right[1]),
                0.5 * (hm.eye_left[2] + hm.eye_right[2]),
                scale,
            ]
        } else if hm.head_center[3] > 0.01 {
            [hm.head_center[0], hm.head_center[1], hm.head_center[2], scale]
        } else {
            [0.0; 4]
        };
        head_origins.insert(hm.model, origin);
    }

    for (model_idx, m) in lib.models.iter().enumerate() {
        if m.class != eo_agents::CLASS_PERSON {
            continue;
        }
        let head_origin = head_origins.get(&(model_idx as u32)).copied().unwrap_or([0.0; 4]);
        // Register LOD0 (hero) and LOD1 (near) person meshes
        let collection = lib.meta.metahuman_actor.iter().chain(&lib.meta.metahuman_crowd)
            .find(|cast| cast.models.contains(&(model_idx as u32)));
        let resident = features.people_wardrobe && lib.meta.metahuman_crowd.as_ref()
            .is_some_and(|cast| cast.models.contains(&(model_idx as u32)));
        let near = collection.filter(|_| features.people_portrait).and_then(|cast| cast.portrait_mesh_for(model_idx as u32));
        for (lod, mesh_id) in m.meshes.iter().take(2).copied().chain(near).enumerate() {
            if mesh_id == eo_agents::NO_MESH || mesh_id as usize >= lib.meshes.len() {
                continue;
            }
            let gm = lib.meshes[mesh_id as usize];
            if gm.base_vertex < 0 || gm.index_count == 0 {
                continue;
            }
            let base = gm.base_vertex as u32;
            if map.contains_key(&base) {
                continue;
            }
            let first = gm.first_index as usize;
            let end = (first + gm.index_count as usize).min(lib.indices.len());
            let generated = collection.is_none()
                && wardrobe.as_ref().is_some_and(|w| w.contains(model_idx as u32));
            // Original close-up materials encode orbital centre and span in metres.
            // Legacy generated swatches store [1; 4] here.
            let lid_fit = if features.people_portrait && generated && lod == 0 {
                lib.generated_lid_fit(&gm).unwrap_or([0.; 4])
            } else {
                [0.; 4]
            };
            let hd_eyes = features.hd_head && features.eyes;
            let mut max_local = 0u32;
            let mut measured_head = false;
            let mut resident_wardrobe = false;
            let (mut skin, mut eye_op, mut eye_co, mut hair_card, mut hair_scalp, mut hair_micro) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

            for tri in lib.indices[first..end].chunks_exact(3) {
                max_local = max_local.max(tri[0]).max(tri[1]).max(tri[2]);
                let v0_idx = base as usize + tri[0] as usize;
                let Some(v0) = lib.vertices.get(v0_idx) else { continue };
                let mut role = (v0.tag >> HERO_ROLE_SHIFT) & 15;
                let mut is_cornea = false;
                let mut is_micro = false;
                let mut groom_kind = 0u8;
                if let Some(ex) = extra.get(v0_idx) {
                    measured_head |= ex.attrs[3] == 0x11 && matches!(ex.attrs[0], 154 | 157 | 158);
                    // With optical shading disabled, render the same globe
                    // with the ordinary atlas UV chosen by the morph pass.
                    if !hd_eyes && collection.is_some() && matches!(ex.attrs, [152 | 156, _, _, 0x54 | 0x55]) {
                        skin.extend_from_slice(tri);
                        continue;
                    }
                    let ex_role = (ex.attrs[3] & 15) as u32;
                    if ex_role != HERO_ROLE_UNKNOWN {
                        role = ex_role;
                    }
                    is_cornea = (ex.attrs[3] & HERO_VFLAG_CORNEA_SHELL) != 0;
                    is_micro = (ex.attrs[3] & HERO_VFLAG_MICRO_GROOM) != 0;
                    groom_kind = ex.attrs[0];
                }
                if role == HERO_ROLE_UNKNOWN {
                    let mat_id = (v0.tag & 0xffff) as usize;
                    if let Some(mat) = lib.materials.get(mat_id) {
                        role = (mat.flags >> HERO_M_ROLE_SHIFT) & 15;
                    }
                }
                if resident && !resident_wardrobe && role == HERO_ROLE_CLOTH {
                    resident_wardrobe = lib.materials.get((v0.tag & 0xffff) as usize)
                        .is_some_and(|mat| mat.flags & eo_agents::M_RESIDENT_DYE != 0);
                }
                match role {
                    HERO_ROLE_HAIR | HERO_ROLE_BROW_LASH => {
                        // The sky resolve replaces fragments with no depth.
                        // Reuse the card core pass for opaque strand centres.
                        let scalp_ribbon = is_micro && groom_kind == 1 && role == HERO_ROLE_HAIR
                            && lib.materials.get((v0.tag & 0xffff) as usize).is_some_and(|mat| {
                                mat.flags & eo_agents::M_ATLAS != 0 && (mat.flags & eo_agents::M_PERSON_ROLE_MASK) >> HERO_M_ROLE_SHIFT == HERO_ROLE_HAIR
                            });
                        if scalp_ribbon {
                            hair_card.extend_from_slice(tri);
                        } else if is_micro && groom_kind == 5 {
                            hair_scalp.extend_from_slice(tri);
                        } else if is_micro && !matches!(groom_kind, eo_agents::HERO_GROOM_DNA_CARD_LOD | eo_agents::HERO_GROOM_LOCK) {
                            hair_micro.extend_from_slice(tri);
                        } else {
                            hair_card.extend_from_slice(tri);
                        }
                    }
                    HERO_ROLE_SCLERA => eye_op.extend_from_slice(tri),
                    HERO_ROLE_CORNEA_IRIS if is_cornea => eye_co.extend_from_slice(tri),
                    HERO_ROLE_CORNEA_IRIS => eye_op.extend_from_slice(tri),
                    _ => skin.extend_from_slice(tri),
                }
            }
            // Include glass sub-range triangles if any (e.g. separate cornea shells stored in glass range)
            let g_first = gm.glass_first as usize;
            let g_end = (g_first + gm.glass_count as usize).min(lib.indices.len());
            for tri in lib.indices[g_first..g_end].chunks_exact(3) {
                max_local = max_local.max(tri[0]).max(tri[1]).max(tri[2]);
                let v0_idx = base as usize + tri[0] as usize;
                let ex = extra.get(v0_idx);
                let is_cornea = ex.is_some_and(|ex| (ex.attrs[3] & HERO_VFLAG_CORNEA_SHELL) != 0);
                let is_micro = ex.is_some_and(|ex| (ex.attrs[3] & HERO_VFLAG_MICRO_GROOM) != 0);
                let groom_kind = ex.map_or(0, |ex| ex.attrs[0]);
                let role = lib.vertices.get(v0_idx).map_or(0, |v| (v.tag >> HERO_ROLE_SHIFT) & 15);
                if is_cornea || role == HERO_ROLE_CORNEA_IRIS {
                    eye_co.extend_from_slice(tri);
                } else if role == HERO_ROLE_HAIR || role == HERO_ROLE_BROW_LASH {
                    if is_micro && groom_kind == 5 {
                        hair_scalp.extend_from_slice(tri);
                    } else if is_micro && !matches!(groom_kind, eo_agents::HERO_GROOM_DNA_CARD_LOD | eo_agents::HERO_GROOM_LOCK) {
                        hair_micro.extend_from_slice(tri);
                    } else {
                        hair_card.extend_from_slice(tri);
                    }
                } else {
                    skin.extend_from_slice(tri);
                }
            }

            if hd_eyes && let Some(cast) = collection {
                let shell = cast.eye_overlay(mesh_id);
                if let Some(&last) = shell.iter().max() {
                    max_local = max_local.max(last);
                    eye_co.extend_from_slice(shell);
                }
            }
            // Ray-only source vertices follow the last raster vertex. Only
            // dispatch those extra rows when the live ray gather is requested.
            if near == Some(mesh_id) && crate::pbr_pipeline::metahuman_trace_pose()
                && let Some((count, _)) = collection.and_then(|p| p.reduced_trace(model_idx as u32))
                && base as usize + count as usize <= lib.vertices.len()
            {
                max_local = max_local.max(count.saturating_sub(1));
            }
            let skin_first = out_idx.len() as u32;
            out_idx.extend_from_slice(&skin);
            let sss_spans = if features.sss && features.people_portrait
                && (lod == 0 || near == Some(mesh_id))
                && collection.is_some_and(|cast| cast.models.len() == 1 && cast.fit_sha256.is_some())
            {
                portrait_sss_spans(lib, extra, base, skin_first, &skin)
            } else {
                [[skin_first, out_idx.len() as u32], [0, 0]]
            };
            let eye_opaque_first = out_idx.len() as u32;
            out_idx.extend_from_slice(&eye_op);
            let eye_cornea_first = out_idx.len() as u32;
            out_idx.extend_from_slice(&eye_co);
            let hair_card_first = out_idx.len() as u32;
            out_idx.extend_from_slice(&hair_card);
            let hair_scalp_first = out_idx.len() as u32;
            out_idx.extend_from_slice(&hair_scalp);
            let hair_micro_first = out_idx.len() as u32;
            out_idx.extend_from_slice(&hair_micro);

            map.insert(
                base,
                MeshSplit {
                    wardrobe_origin: [m.wheel[0][0], m.wheel[0][1], m.wheel[0][2]],
                    long_locks: matches!(
                        collection.and_then(|cast| cast.portrait_hair_for(model_idx as u32)),
                        Some(eo_agents::PortraitHair::Lob | eo_agents::PortraitHair::Waves)
                    ),
                    generated_wardrobe: features.people_wardrobe && generated,
                    resident_wardrobe,
                    lid_fit,
                    measured_head,
                    speech_rig: lod != 1 && collection.is_some_and(|c| c.speech_rig_for(model_idx as u32)),
                    near_base: near.filter(|_| lod == 0)
                        .and_then(|id| lib.meshes.get(id as usize)).map(|g| g.base_vertex as u32),
                    generated_near: None,
                    generated_source: None,
                    reduced: near == Some(mesh_id),
                    portrait: collection.is_some(),
                    head_tile: collection.and_then(|cast| cast.head_tile(model_idx as u32)),
                    model: model_idx as u32,
                    lod: lod.min(1) as u32,
                    base_vertex: base,
                    vert_count: max_local + 1,
                    baked_skel: gm.pad[0],
                    baked_joints: gm.pad[1],
                    head_origin: if lid_fit[1] > 0.0 {
                        // Preserve the generator's projection under --shared-skeleton.
                        let [x, y, z, _] = m.wheel[0];
                        [x, y + 1.60, z + 0.04, 0.22]
                    } else {
                        head_origin
                    },
                    skin_first,
                    skin_count: skin.len() as u32,
                    sss_spans,
                    eye_opaque_first,
                    eye_opaque_count: eye_op.len() as u32,
                    eye_cornea_first,
                    eye_cornea_count: eye_co.len() as u32,
                    hair_card_first,
                    hair_card_count: hair_card.len() as u32,
                    hair_scalp_first,
                    hair_scalp_count: hair_scalp.len() as u32,
                    hair_micro_first,
                    hair_micro_count: hair_micro.len() as u32,
                },
            );
        }
    }
    if features.people_portrait && let Some(wardrobe) = wardrobe {
        for &model in &lib.meta.people_models {
            if wardrobe.contains(model) {
                portrait::link_generated_tiers(lib, model, &mut map);
            }
        }
    }
    if out_idx.is_empty() {
        out_idx.extend_from_slice(&[0, 0, 0]);
    }
    (out_idx, map)
}

impl PeopleHeroGpu {
    const VERT_ATTRS: [wgpu::VertexAttribute; 7] = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 2 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 48, shader_location: 3 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 64, shader_location: 4 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 72, shader_location: 5 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 76, shader_location: 6 },
    ];

    const VEL_VERT_ATTRS: [wgpu::VertexAttribute; 2] = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 76, shader_location: 6 },
    ];

    /// Construct the dedicated LOD0 hero renderer. Only called by `AgentsGpu::new` when
    /// `hero_features().any_enabled()` is true (so `medium` pays +0.00 ms and 0 bytes).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &GpuContext,
        look: &LookGpu,
        lib: &Library,
        base_vbuf: &wgpu::Buffer,
        base_ibuf: &wgpu::Buffer,
        base_bones: &wgpu::Buffer,
        base_materials: &wgpu::Buffer,
        atlas_views: [wgpu::TextureView; 3],
        shadow_view_bgl: &wgpu::BindGroupLayout,
        sample_count: u32,
        debug_ids: bool,
    ) -> Result<Self> {
        let mut features = hero_features();
        let d = &ctx.device;
        let q = &ctx.queue;
        use wgpu::BufferUsages as U;

        let empty = |label: &str, size: u64, usage: U| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16).next_multiple_of(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let init = |label: &str, bytes: &[u8], usage: U| {
            let contents = if bytes.is_empty() { &[0u8; 16][..] } else { bytes };
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };

        // Pre-split person meshes into (skin, eye_opaque, eye_cornea, hair) sub-ranges using
        // `lib.hero_extra` directly when cooked by eo-agents.
        let (split_indices, splits_map) = build_mesh_splits(lib, &lib.hero_extra, features);
        let hero_ibuf = init("hero-indices", bytemuck::cast_slice(&split_indices), U::INDEX);

        // Static hero buffers (automatically populated from `Library` when cooked; also upgradable via `attach_static_data`).
        let (extra_first, attributes) = person_attributes(&lib.hero_extra, &splits_map, features.people_portrait);
        let extra_buf = init("hero-extra", bytemuck::cast_slice(attributes), U::STORAGE);
        let morph_headers_buf = init("hero-morph-headers", bytemuck::cast_slice(&lib.morph_headers), U::STORAGE);
        let morph_deltas_buf = init("hero-morph-deltas", bytemuck::cast_slice(&lib.morph_deltas), U::STORAGE);
        let initial_mh_len = lib.morph_headers.len() as u32;

        // Dynamic per-frame buffers.
        let dispatch_buf = empty("hero-morph-dispatch", std::mem::size_of::<HeroMorphDispatch>() as u64, U::UNIFORM | U::COPY_DST);
        let instances_buf = empty("hero-instances", (HERO_MAX_INSTANCES * std::mem::size_of::<HeroInstanceData>()) as u64, U::STORAGE | U::COPY_DST);
        let morph_weights_buf = empty("hero-morph-weights", (HERO_MAX_INSTANCES * HERO_MORPH_WEIGHTS * 4) as u64, U::STORAGE | U::COPY_DST);
        let live_bones_buf = empty("hero-live-bones", (HERO_MAX_INSTANCES * HERO_MAX_JOINTS * 48) as u64, U::STORAGE | U::COPY_DST);
        let jobs_buf = empty("hero-jobs", (HERO_MAX_INSTANCES * std::mem::size_of::<HeroJob>()) as u64, U::STORAGE | U::COPY_DST);
        let skinned_vb = empty("hero-skinned-vb", (HERO_VERTEX_POOL_CAP as u64) * std::mem::size_of::<HeroSkinnedVertex>() as u64, U::STORAGE | U::VERTEX | U::COPY_SRC);
        let frame_bytes = std::mem::size_of::<HeroFrame>() +
            if features.people_wardrobe { HERO_MAX_INSTANCES * 16 } else { 0 };
        let frame_buf = empty("hero-frame", frame_bytes as u64, U::UNIFORM | U::COPY_DST);
        let ssss_params_buf = empty("hero-ssss-params", std::mem::size_of::<SsssParams>() as u64, U::UNIFORM | U::COPY_DST);
        let ground_bounce_buf = empty("hero-ground-bounce", (HERO_MAX_INSTANCES * 16) as u64, U::STORAGE | U::COPY_DST);

        // Load Hero Detail Pack PNGs from `public/assets/characters/hero/` (with clean procedural fallbacks).
        let dir = hero_assets_dir();
        let mut tex_bytes = 0u64;
        let (_t_pore, v_pore, b0) = match dir.as_ref().and_then(|p| decode_png_rgba(&p.join("skin-pore-detail.png"))) {
            Some((w, h, data)) => upload_rgba_2d(d, q, "hero-pore-detail", w, h, &data, false),
            None => upload_rgba_2d(d, q, "hero-pore-detail-proc", 256, 256, &synth_pore_detail(256), false),
        };
        tex_bytes += b0;
        let (_t_zones, v_zones, b1) = match dir.as_ref().and_then(|p| decode_png_rgba(&p.join("face-zones.png"))) {
            Some((w, h, data)) => upload_rgba_2d(d, q, "hero-face-zones", w, h, &data, false),
            None => upload_rgba_2d(d, q, "hero-face-zones-proc", 256, 256, &synth_face_zones(256), false),
        };
        tex_bytes += b1;
        let (_t_iris, v_iris, b2) = match dir.as_ref().and_then(|p| decode_png_rgba(&p.join("iris-atlas.png"))) {
            Some((w, h, data)) if w == h => {
                let db = dir.as_ref().and_then(|p| decode_png_rgba(&p.join("iris-dark-brown.png")));
                let (rw, rh, repacked) = repack_iris_2x2_to_4x2(w, h, &data, db);
                upload_rgba_2d(d, q, "hero-iris-atlas-repacked", rw, rh, &repacked, true)
            }
            Some((w, h, data)) => upload_rgba_2d(d, q, "hero-iris-atlas", w, h, &data, true),
            None => {
                let (iw, ih, data) = synth_iris_atlas_4x2(128);
                upload_rgba_2d(d, q, "hero-iris-atlas-proc", iw, ih, &data, true)
            }
        };
        tex_bytes += b2;
        let (proc_strands, proc_flow) = synth_hair_strands(256);
        let (_t_strands, v_strands, b3) = match dir.as_ref().and_then(|p| decode_png_rgba(&p.join("hair-strands-atlas.png"))) {
            Some((w, h, data)) => upload_rgba_2d(d, q, "hero-hair-strands", w, h, &data, false),
            None => upload_rgba_2d(d, q, "hero-hair-strands-proc", 256, 256, &proc_strands, false),
        };
        tex_bytes += b3;
        let (_t_flow, v_flow, b4) = match dir.as_ref().and_then(|p| decode_png_rgba(&p.join("hair-strands-flow.png"))) {
            Some((w, h, data)) => upload_rgba_2d(d, q, "hero-hair-flow", w, h, &data, false),
            None => upload_rgba_2d(d, q, "hero-hair-flow-proc", 256, 256, &proc_flow, false),
        };
        tex_bytes += b4;
        let (_t_cloth, v_cloth, b5) = match dir.as_ref().and_then(|p| decode_png_rgba(&p.join("cloth-weave-detail.png"))) {
            Some((w, h, data)) => upload_rgba_2d(d, q, "hero-cloth-weave", w, h, &data, false),
            None => upload_rgba_2d(d, q, "hero-cloth-weave-proc", 256, 256, &synth_cloth_weave(256), false),
        };
        tex_bytes += b5;
        let (_t_fur, v_fur, b6) = match dir.as_ref().and_then(|p| decode_png_rgba(&p.join("fur-fiber-shells.png"))) {
            Some((w, h, data)) => upload_rgba_2d(d, q, "hero-fur-shells", w, h, &data, false),
            None => upload_rgba_2d(d, q, "hero-fur-shells-proc", 256, 256, &synth_fur_shells(256), false),
        };
        tex_bytes += b6;
        let detail_views = [v_pore, v_zones, v_iris, v_strands, v_flow, v_cloth, v_fur];
        let has_any_hd = lib.hd_heads.iter().any(|l| l.res > 0 || !l.head_albedo_bc3.is_empty() || !l.body_albedo_bc3.is_empty());
        let (hd_views, hd_bytes, initial_hd_layers, initial_hd_body_layers) = if (features.hd_head || features.human_dna) && has_any_hd {
            let (views, bytes, head_layers, body_layers) = build_hd_arrays_from_bc(d, q, &lib.hd_heads);
            (views, bytes, head_layers, body_layers)
        } else {
            let (views, bytes) = build_hd_arrays(d, q, &[]);
            (views, bytes, 0u32, 0u32)
        };
        tex_bytes += hd_bytes;
        let inset = if features.inset_shadows && features.hd_head && features.live_pose && initial_hd_layers > 0
            && splits_map.values().any(|m| m.measured_head && m.portrait)
        {
            inset::Shadow::new(d, shadow_view_bgl)
        } else {
            None
        };
        features.inset_shadows = inset.is_some();
        if features.inset_shadows {
            tex_bytes += inset::DEPTH_BYTES + 80; // Depth16 and shadow-view uniform
        }

        // Both the simulated strand buffer and its history are allocated at
        // the fixed renderer budget. Keep the proxy on a smaller adapter.
        if features.strand_hair && !crate::people_strands::supported(d.limits()) {
            eprintln!("strand-hair: adapter limits require hair proxies");
            features.strand_hair = false;
        }
        // The ordered stream is consumed only by the resolved fringe.
        let limits = d.limits();
        features.strand_depth_order &= features.strand_hair && features.hair_hq && !debug_ids && sample_count == 1
            && lib.strand_grooms.iter().any(|g| g.kind == eo_agents::EOHAIR_KIND_SCALP && g.flags & 2 != 0 && g.verts_per_strand == 16)
            && limits.max_compute_invocations_per_workgroup >= 256 && limits.max_compute_workgroup_size_x >= 256
            && limits.max_compute_workgroup_storage_size >= 5120;
        let samp_clamp = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hero-samp-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: crate::facade::aniso_clamp(8),
            ..Default::default()
        });
        let samp_repeat = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hero-samp-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: crate::facade::aniso_clamp(8),
            ..Default::default()
        });

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let tex_arr = |b| entry(b, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false });
        let tex_2d = |b| entry(b, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false });

        // 1. Compute Morph + Skinning Pipeline (`people_skin_morph.wgsl`)
        let cs = wgpu::ShaderStages::COMPUTE;
        let morph_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-morph-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, sbuf(true)),
                entry(2, cs, sbuf(true)),
                entry(3, cs, sbuf(true)),
                entry(4, cs, sbuf(true)),
                entry(5, cs, sbuf(true)),
                entry(6, cs, sbuf(true)),
                entry(7, cs, sbuf(true)),
                entry(8, cs, sbuf(true)),
                entry(9, cs, sbuf(true)),
                entry(10, cs, sbuf(false)),
            ],
        });
        let morph_bg = Self::make_morph_bg(
            d,
            &morph_bgl,
            &dispatch_buf,
            base_vbuf,
            &extra_buf,
            &morph_headers_buf,
            &morph_deltas_buf,
            &instances_buf,
            &morph_weights_buf,
            &live_bones_buf,
            base_bones,
            &jobs_buf,
            &skinned_vb,
        );

        // 1b. Per-Hero Hoisted Street Ground-Bounce Compute Pipeline (`people_hero_ground_bounce.wgsl`, 1 workgroup)
        let gb_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-ground-bounce-bgl"),
            entries: &[entry(0, cs, ubuf), entry(1, cs, sbuf(true)), entry(2, cs, sbuf(false))],
        });
        let gb_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-ground-bounce-bg"),
            layout: &gb_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dispatch_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instances_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ground_bounce_buf.as_entire_binding() },
            ],
        });

        // 2. Shared Group 0 layout for Hero Skin / Eye / Hair / Strand draw pipelines
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let bounce = bounce_light::built().then(|| bounce_light::BounceLight::new(d));
        let draw_entries = draw_layout_entries(inset.is_some(), bounce.is_some());
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-draw-bgl"),
            entries: &draw_entries,
        });

        // Dedicated Metal GPU 3D Strand Hair renderer (`None` when `--strand-hair` is off -> 0 bytes).
        let strands = features.strand_hair.then(|| {
            let s = crate::people_strands::PeopleStrandsGpu::new(
                d,
                q,
                features,
                &draw_bgl,
                look.main_bind_group_layout(),
                &skinned_vb,
                base_ibuf,
                &instances_buf,
                sample_count,
                debug_ids,
                lib.meta.metahuman_actor.is_some() && sample_count == 1 && !debug_ids,
                lib.meta.metahuman_actor.as_ref().is_some_and(|cast| {
                    // Only the nearest measured scalp is scheduled. Keep the same
                    // pool across a cast unless it shares the pass with other grooms.
                    cast.models.len() == lib.strand_grooms.len()
                        && cast.models.iter().all(|&id| cast.portrait_mesh_for(id).is_some())
                        && lib.strand_grooms.iter().all(|g| g.kind == eo_agents::EOHAIR_KIND_SCALP && g.flags & 2 != 0)
                }),
            );
            if !lib.strand_grooms.is_empty() {
                s.upload_hero_grooms(d, q, &lib.strand_grooms);
            }
            s
        });
        let probe_cube_standin = make_standin_probe_cube(d, q);
        let probe_sh_standin = empty("hero-probe-sh-standin", 160, U::STORAGE | U::COPY_DST);
        let dom_views = if let Some(s) = &strands {
            (s.dom_depth_view.clone(), s.dom_slab_view.clone(), s.dom_u_buf.clone())
        } else {
            let dd = make_standin_depth_2d(d, "hero-strands-dom-depth-standin");
            let ds = make_standin_2d(d, q, "hero-strands-dom-slab-standin", [0, 0, 0, 0]);
            let du = empty("hero-strands-dom-u-standin", std::mem::size_of::<crate::people_strands::HeroStrandDomUniform>() as u64, U::UNIFORM | U::COPY_DST);
            (dd, ds, du)
        };

        let draw_bg = Self::make_draw_bg(
            d,
            &draw_bgl,
            &frame_buf,
            &instances_buf,
            base_materials,
            &atlas_views,
            &hd_views,
            &detail_views,
            &samp_clamp,
            &samp_repeat,
            &morph_weights_buf,
            &probe_cube_standin,
            &probe_sh_standin,
            &dom_views.0,
            &dom_views.1,
            &dom_views.2,
            &ground_bounce_buf,
            inset.as_ref(),
            bounce.as_ref(),
        );
        // 6. Dedicated Jimenez 2-Pass Separable SSS Pipelines (`people_hero_ssss.wgsl`, only when `sss` on)
        let (ssss_h_bgl, ssss_v_bgl) = if features.sss {
            let tex_nf = |b, vis| entry(b, vis, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false });
            let h_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hero-ssss-h-bgl"),
                entries: &[
                    entry(0, cs, ubuf),
                    tex_nf(1, cs),
                    tex_nf(2, cs),
                    entry(3, cs, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
                ],
            });
            let v_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hero-ssss-v-bgl"),
                entries: &[entry(0, vf, ubuf), tex_nf(1, fs), tex_nf(2, fs), tex_nf(3, fs)],
            });
            (Some(h_bgl), Some(v_bgl))
        } else {
            (None, None)
        };

        // 7. Dedicated Single-Sample Hero Dynamic Velocity Pipeline (`people_hero_velocity.wgsl`, ~405 KiB VRAM;
        // skipped on MSAA / debug_ids and never built on `medium` since `PeopleHeroGpu` itself is `None`).
        let velocity = (sample_count == 1 && !debug_ids).then(|| {
            let params_buf = empty("hero-vel-params", std::mem::size_of::<HeroVelParams>() as u64, U::UNIFORM | U::COPY_DST);
            let prev_instances_buf = empty("hero-prev-instances", (HERO_MAX_INSTANCES * std::mem::size_of::<HeroPrevInstance>()) as u64, U::STORAGE | U::COPY_DST);
            let prev_morph_weights_buf = empty("hero-prev-morph-weights", (HERO_MAX_INSTANCES * HERO_MORPH_WEIGHTS * 4) as u64, U::STORAGE | U::COPY_DST);
            let prev_live_bones_buf = empty("hero-prev-live-bones", (HERO_MAX_INSTANCES * HERO_MAX_JOINTS * 48) as u64, U::STORAGE | U::COPY_DST);
            let vs = wgpu::ShaderStages::VERTEX;
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hero-vel-bgl"),
                entries: &[
                    entry(0, vs, ubuf),
                    entry(1, vs, sbuf(true)),
                    entry(2, vs, sbuf(true)),
                    entry(3, vs, sbuf(true)),
                    entry(4, vs, sbuf(true)),
                    entry(5, vs, sbuf(true)),
                    entry(6, vs, sbuf(true)),
                    entry(7, vs, sbuf(true)),
                    entry(8, vs, sbuf(true)),
                    entry(9, vs, sbuf(true)),
                ],
            });
            let bg = Self::make_vel_bg(
                d,
                &bgl,
                &params_buf,
                base_vbuf,
                &extra_buf,
                &morph_headers_buf,
                &morph_deltas_buf,
                &jobs_buf,
                base_bones,
                &prev_instances_buf,
                &prev_morph_weights_buf,
                &prev_live_bones_buf,
            );
            HeroVelocityGpu {
                bgl,
                bg: Mutex::new(bg),
                params_buf,
                prev_instances_buf,
                prev_morph_weights_buf,
                prev_live_bones_buf,
                state: Mutex::new(PrevHeroState::default()),
            }
        });

        // The pipelines, made from the hero WGSL in force: here and, in the resident lab, again
        // (`lab_pipes_build`) over the same layouts.
        let make_pipes = {
            let (device, look_bgl, shadow_view_bgl) = (d.clone(), look.main_bind_group_layout().clone(), shadow_view_bgl.clone());
            let (morph_bgl, gb_bgl, draw_bgl) = (morph_bgl.clone(), gb_bgl.clone(), draw_bgl.clone());
            let (ssss_h_bgl, ssss_v_bgl) = (ssss_h_bgl.clone(), ssss_v_bgl.clone());
            let vel_bgl = velocity.as_ref().map(|v| v.bgl.clone());
            move || -> HeroPipes {
            let d = &device;
            let sources = hero_shader_sources(features, debug_ids);
            let morph_mod = crate::pipeline_threads::module(d, Some("people_skin_morph.wgsl"), &sources.morph);
            let morph_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hero-morph-layout"),
                bind_group_layouts: &[Some(&morph_bgl)],
                immediate_size: 0,
            });
            let morph_pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hero-skin-morph"),
                layout: Some(&morph_layout),
                module: &morph_mod,
                entry_point: Some("hero_skin_morph"),
                compilation_options: Default::default(),
                cache: None,
            });
            let gb_mod = crate::pipeline_threads::module(d, Some("people_hero_ground_bounce.wgsl"), &sources.ground_bounce);
            let gb_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hero-ground-bounce-layout"),
                bind_group_layouts: &[Some(&gb_bgl), Some(&look_bgl)],
                immediate_size: 0,
            });
            let gb_pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hero-ground-bounce"),
                layout: Some(&gb_layout),
                module: &gb_mod,
                entry_point: Some("hero_ground_bounce_cs"),
                compilation_options: Default::default(),
                cache: None,
            });
            let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hero-draw-layout"),
                bind_group_layouts: &[Some(&draw_bgl), Some(&look_bgl)],
                immediate_size: 0,
            });

            let vbuf_layout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<HeroSkinnedVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &Self::VERT_ATTRS,
            };
            let make_render_pipe = |label: &str, module: &wgpu::ShaderModule, vs: &str, fs_name: &str, blend: Option<wgpu::BlendState>, depth_write: bool, depth_cmp: wgpu::CompareFunction, a2c: bool| {
                let entry_fs = if debug_ids { format!("{fs_name}_ids") } else { fs_name.to_string() };
                let color = wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                };
                let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() };
                let targets_ids = [Some(color.clone()), Some(ids)];
                let targets = [Some(color)];
                d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&draw_layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers: &[Some(vbuf_layout.clone())],
                    },
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(depth_write),
                        depth_compare: Some(depth_cmp),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: a2c && sample_count > 1,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module,
                        entry_point: Some(&entry_fs),
                        compilation_options: Default::default(),
                        targets: if debug_ids { &targets_ids } else { &targets },
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };

            // 3. Dedicated Live-Pose Shadow Caster Pipeline (rides inside cascade 0 `agents-casters`,
            // eliminating baked-vs-live pose self-shadowing blotches on slopes & turned heads!)
            let shadow_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("people_hero_shadow.wgsl"),
                source: wgpu::ShaderSource::Wgsl(
                    "struct HeroShadowView { view_proj: mat4x4<f32>, copy_step: vec4<f32> };
    @group(0) @binding(0) var<uniform> sv: HeroShadowView;
    @vertex fn hero_shadow_vs(@location(0) world_thick: vec4<f32>) -> @builtin(position) vec4<f32> {
        return sv.view_proj * vec4<f32>(world_thick.xyz, 1.0);
    }\n"
                    .into(),
                ),
            });
            let shadow_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hero-shadow-layout"),
                bind_group_layouts: &[Some(&shadow_view_bgl)],
                immediate_size: 0,
            });
            let make_shadow = |label: &str, bias: wgpu::DepthBiasState| {
                d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&shadow_layout),
                    vertex: wgpu::VertexState {
                        module: &shadow_mod,
                        entry_point: Some("hero_shadow_vs"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<HeroSkinnedVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 }],
                        })],
                    },
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: crate::look::SHADOW_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: Default::default(),
                        bias,
                    }),
                    multisample: Default::default(),
                    fragment: None,
                    multiview_mask: None,
                    cache: None,
                })
            };
            let shadow_pipe = make_shadow("hero-shadow", Default::default());
            let shadow_pipe_sloped = make_shadow(
                "hero-shadow (slope bias)",
                wgpu::DepthBiasState { constant: 1, slope_scale: crate::look::SLOPE_BIAS_SCALE, clamp: crate::look::SLOPE_BIAS_CLAMP },
            );

            // 4. Dedicated Skin Pipeline (`people_hero_skin.wgsl`) + SSSS Mask Pipeline
            let skin_mod = crate::pipeline_threads::module(d, Some("people_hero_skin.wgsl"), &sources.skin);
            let skin_pipe = make_render_pipe("hero-skin", &skin_mod, "hero_skin_vs", "hero_skin_fs", None, true, wgpu::CompareFunction::Greater, false);
            let sss_mask_pipe = features.sss.then(|| {
                d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("hero-sss-mask"),
                    layout: Some(&draw_layout),
                    vertex: wgpu::VertexState {
                        module: &skin_mod,
                        entry_point: Some("hero_skin_vs"),
                        compilation_options: Default::default(),
                        buffers: &[Some(vbuf_layout.clone())],
                    },
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
                    fragment: Some(wgpu::FragmentState {
                        module: &skin_mod,
                        entry_point: Some("hero_sss_mask_fs"),
                        compilation_options: Default::default(),
                        targets: &[
                            Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                            Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                        ],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            });

            // 4. Dedicated Photoreal Eye Pipelines (`people_hero_eye.wgsl`, only if `eyes` or `hero_cast` on)
            let (eye_opaque_pipe, eye_cornea_pipe, eye_cornea_post_pipe) = if features.eyes || features.hero_cast {
                let eye_mod = crate::pipeline_threads::module(d, Some("people_hero_eye.wgsl"), &sources.eye);
                let opaque = make_render_pipe("hero-eye-opaque", &eye_mod, "hero_eye_vs", "hero_eye_fs", None, true, wgpu::CompareFunction::Greater, false);
                let cornea = make_render_pipe(
                    "hero-eye-cornea",
                    &eye_mod,
                    "hero_eye_vs",
                    "hero_eye_fs",
                    Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    false,
                    wgpu::CompareFunction::GreaterEqual,
                    false,
                );
                let cornea_post = (features.sss && sample_count == 1).then(|| {
                    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("hero-eye-cornea-post"),
                        layout: Some(&draw_layout),
                        vertex: wgpu::VertexState {
                            module: &eye_mod,
                            entry_point: Some("hero_eye_vs"),
                            compilation_options: Default::default(),
                            buffers: &[Some(vbuf_layout.clone())],
                        },
                        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: DEPTH_FORMAT,
                            depth_write_enabled: Some(false),
                            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                            stencil: Default::default(),
                            bias: Default::default(),
                        }),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &eye_mod,
                            entry_point: Some("hero_eye_fs"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    })
                });
                (Some(opaque), Some(cornea), cornea_post)
            } else {
                (None, None, None)
            };

            // 5. Dedicated Marschner Hair Pipelines (`people_hero_hair.wgsl`, 2-pass opaque core + smooth ALPHA_BLENDING fringe).
            // When `features.sss && sample_count == 1`, `hair_fringe_post_pipe` draws smooth translucent wisps/lashes
            // right AFTER `ssss_v_fs` directly over finished SSSS+spec skin (zero opaque IGN speckles & zero SSSS bleed!).
            let (hair_core_pipe, hair_fringe_pipe, hair_fringe_post_pipe) = if features.hair_pipelines() {
                let hair_mod = crate::pipeline_threads::module(d, Some("people_hero_hair.wgsl"), &sources.hair);
                let core = make_render_pipe("hero-hair-core", &hair_mod, "hero_hair_vs", "hero_hair_core_fs", None, true, wgpu::CompareFunction::Greater, false);
                let fringe = make_render_pipe(
                    "hero-hair-fringe",
                    &hair_mod,
                    "hero_hair_vs",
                    "hero_hair_fringe_fs",
                    Some(wgpu::BlendState::ALPHA_BLENDING),
                    false,
                    wgpu::CompareFunction::GreaterEqual,
                    false,
                );
                let fringe_post = (features.sss && sample_count == 1).then(|| {
                    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("hero-hair-fringe-post"),
                        layout: Some(&draw_layout),
                        vertex: wgpu::VertexState {
                            module: &hair_mod,
                            entry_point: Some("hero_hair_vs"),
                            compilation_options: Default::default(),
                            buffers: &[Some(vbuf_layout.clone())],
                        },
                        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: DEPTH_FORMAT,
                            depth_write_enabled: Some(false),
                            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                            stencil: Default::default(),
                            bias: Default::default(),
                        }),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &hair_mod,
                            entry_point: Some("hero_hair_fringe_fs"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    })
                });
                (Some(core), Some(fringe), fringe_post)
            } else {
                (None, None, None)
            };

            // 5b. Dedicated Standalone 6-Shell Volumetric Fur / Peach-Fuzz / Stubble / Fuzzy Wool Pipelines
            // (`people_hero_fur.wgsl`, only compiled when `--people-fur` is ON; composited post-SSSS on 1x TAA!)
            let (fur_pipe, fur_post_pipe) = if features.fur {
                let fur_mod = crate::pipeline_threads::module(d, Some("people_hero_fur.wgsl"), &sources.fur);
                let pipe = make_render_pipe(
                    "hero-fur-shells",
                    &fur_mod,
                    "hero_fur_vs",
                    "hero_fur_fs",
                    Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    false,
                    wgpu::CompareFunction::GreaterEqual,
                    false,
                );
                let post = (features.sss && sample_count == 1).then(|| {
                    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("hero-fur-shells-post"),
                        layout: Some(&draw_layout),
                        vertex: wgpu::VertexState {
                            module: &fur_mod,
                            entry_point: Some("hero_fur_vs"),
                            compilation_options: Default::default(),
                            buffers: &[Some(vbuf_layout.clone())],
                        },
                        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: DEPTH_FORMAT,
                            depth_write_enabled: Some(false),
                            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                            stencil: Default::default(),
                            bias: Default::default(),
                        }),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &fur_mod,
                            entry_point: Some("hero_fur_fs"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    })
                });
                (Some(pipe), post)
            } else {
                (None, None)
            };

            let (ssss_h_pipe, ssss_v_pipe) = match (&ssss_h_bgl, &ssss_v_bgl) {
                (Some(h_bgl), Some(v_bgl)) => {
                    let h_mod = crate::pipeline_threads::module(d, Some("people_hero_ssss.wgsl (H)"), &sources.ssss_h);
                    let v_mod = crate::pipeline_threads::module(d, Some("people_hero_ssss.wgsl (V)"), &sources.ssss_v);
                    let h_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-ssss-h-layout"), bind_group_layouts: &[Some(&h_bgl)], immediate_size: 0 });
                    let v_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-ssss-v-layout"), bind_group_layouts: &[Some(&v_bgl)], immediate_size: 0 });
                    let h_pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("hero-ssss-h"),
                        layout: Some(&h_layout),
                        module: &h_mod,
                        entry_point: Some("ssss_h_cs"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                    let v_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("hero-ssss-v"),
                        layout: Some(&v_layout),
                        vertex: wgpu::VertexState { module: &v_mod, entry_point: Some("ssss_v_vs"), compilation_options: Default::default(), buffers: &[] },
                        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                        depth_stencil: None,
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &v_mod,
                            entry_point: Some("ssss_v_fs"),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    });
                    (Some(h_pipe), Some(v_pipe))
                }
                _ => (None, None),
            };
            let vel_pipe = vel_bgl.as_ref().map(|vel_bgl| {
                let vel_mod = crate::pipeline_threads::module(d, Some("people_hero_velocity.wgsl"), &sources.velocity);
                let vel_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("hero-vel-layout"),
                    bind_group_layouts: &[Some(vel_bgl), Some(&look_bgl)],
                    immediate_size: 0,
                });
                let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("hero-velocity"),
                    layout: Some(&vel_layout),
                    vertex: wgpu::VertexState {
                        module: &vel_mod,
                        entry_point: Some("hero_vel_vs"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<HeroSkinnedVertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &Self::VEL_VERT_ATTRS,
                        })],
                    },
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: wgpu::DepthBiasState { constant: 4, slope_scale: 1.0, clamp: 0.0 },
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &vel_mod,
                        entry_point: Some("hero_vel_fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: crate::sky::vel_format(),
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                pipe
            });
            HeroPipes {
                light_field_receivers: [
                    sources.light_field_receivers,
                    sources.light_field_receivers && eye_opaque_pipe.is_some(),
                ],
                morph_pipe,
                gb_pipe,
                shadow_pipe,
                shadow_pipe_sloped,
                skin_pipe,
                sss_mask_pipe,
                eye_opaque_pipe,
                eye_cornea_pipe,
                eye_cornea_post_pipe,
                hair_core_pipe,
                hair_fringe_pipe,
                hair_fringe_post_pipe,
                fur_pipe,
                fur_post_pipe,
                ssss_h_pipe,
                ssss_v_pipe,
                vel_pipe,
            }
            }
        };
        let pipes = make_pipes();
        let sf = crate::look::shader_features();
        let lab_pipes: Option<LabHeroBuild> = crate::lab::enabled().then(|| (sf, Box::new(make_pipes) as _));

        let strand_bytes = strands.as_ref().map_or(0, |s| s.bytes());
        let vel_bytes = velocity.as_ref().map_or(0, |v| {
            v.params_buf.size() + v.prev_instances_buf.size() + v.prev_morph_weights_buf.size() + v.prev_live_bones_buf.size()
        });
        let buf_bytes = [&hero_ibuf, &extra_buf, &morph_headers_buf, &morph_deltas_buf, &dispatch_buf, &instances_buf, &morph_weights_buf, &live_bones_buf, &jobs_buf, &skinned_vb, &frame_buf, &ssss_params_buf, &ground_bounce_buf]
            .iter()
            .map(|b| b.size())
            .sum::<u64>()
            + vel_bytes;

        Ok(Self {
            features,
            sample_count,
            debug_ids,
            device: d.clone(),
            queue: q.clone(),
            base_vbuf: base_vbuf.clone(),
            base_bones: base_bones.clone(),
            base_materials: base_materials.clone(),
            atlas_views,
            hero_ibuf: Mutex::new(hero_ibuf),
            splits_by_base: Mutex::new(splits_map),
            extra_buf: Mutex::new(extra_buf),
            morph_headers_buf: Mutex::new(morph_headers_buf),
            morph_deltas_buf: Mutex::new(morph_deltas_buf),
            extra_first: AtomicU32::new(extra_first),
            morph_headers_len: AtomicU32::new(initial_mh_len),
            hd_layer_count: AtomicU32::new(initial_hd_layers),
            hd_body_layer_count: AtomicU32::new(initial_hd_body_layers),
            dispatch_buf,
            instances_buf,
            morph_weights_buf,
            live_bones_buf,
            jobs_buf,
            skinned_vb,
            frame_buf,
            ssss_params_buf,
            ground_bounce_buf,
            bounce,
            detail_views,
            hd_views: Mutex::new(hd_views),
            probe_binding: Mutex::new((probe_cube_standin, probe_sh_standin)),
            dom_views,
            inset,
            strands,
            samp_clamp,
            samp_repeat,
            morph_bgl,
            morph_bg: Mutex::new(morph_bg),
            draw_bgl,
            draw_bg: Mutex::new(draw_bg),
            pipes,
            lab_pipes,
            gb_bg,
            ssss_h_bgl,
            ssss_v_bgl,
            ssss_targets: Mutex::new(None),
            velocity,
            active_draws: Mutex::new(Vec::new()),
            portrait_passes: AtomicU32::new(0),
            skin_sample: Default::default(),
            last_instances: Mutex::new(Vec::new()),
            last_dst_bases: Mutex::new(Vec::new()),
            pending_strands: Mutex::new(Vec::new()),
            last_time_sec: Mutex::new(None),
            cam_eye: Mutex::new(Vec3::ZERO),
            portrait_view: Mutex::default(),
            cam_planes: Mutex::new(None),
            draw_radius_m: Mutex::new(HERO_DRAW_RADIUS_M),
            max_draw_slots: AtomicU32::new(HERO_MAX_INSTANCES as u32),
            selection: std::sync::atomic::AtomicU64::new(0),
            active_verts: AtomicU32::new(0),
            active_heroes: AtomicU32::new(0),
            frame_counter: AtomicU32::new(0),
            claimed_agents: Mutex::new(Vec::new()),
            bytes: buf_bytes + tex_bytes + strand_bytes,
        })
    }

    /// Installed phase/depth-aware late receiver shader paths, in [skin, opaque eyes] order.
    /// Lab pipeline swaps carry this metadata with the pipelines. Actual previous-surface
    /// support is a per-fragment runtime decision.
    pub fn light_field_receivers_ready(&self) -> [bool; 2] {
        self.pipes.light_field_receivers
    }

    /// (the resident lab) The pipelines built again from the hero WGSL in force, over the
    /// layouts they were made with (None outside the lab).
    pub(crate) fn lab_pipes_build(&self) -> Option<HeroPipes> {
        let (sf, build) = self.lab_pipes.as_ref()?;
        Some(crate::look::with_shader_features(*sf, build))
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_pipes_swap(&mut self, p: HeroPipes) -> HeroPipes {
        std::mem::replace(&mut self.pipes, p)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_morph_bg(
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dispatch_buf: &wgpu::Buffer,
        base_vbuf: &wgpu::Buffer,
        extra_buf: &wgpu::Buffer,
        morph_headers_buf: &wgpu::Buffer,
        morph_deltas_buf: &wgpu::Buffer,
        instances_buf: &wgpu::Buffer,
        morph_weights_buf: &wgpu::Buffer,
        live_bones_buf: &wgpu::Buffer,
        base_bones: &wgpu::Buffer,
        jobs_buf: &wgpu::Buffer,
        skinned_vb: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-morph-bg"),
            layout,
            entries: &[
                bge(0, dispatch_buf),
                bge(1, base_vbuf),
                bge(2, extra_buf),
                bge(3, morph_headers_buf),
                bge(4, morph_deltas_buf),
                bge(5, instances_buf),
                bge(6, morph_weights_buf),
                bge(7, live_bones_buf),
                bge(8, base_bones),
                bge(9, jobs_buf),
                bge(10, skinned_vb),
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_vel_bg(
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params_buf: &wgpu::Buffer,
        base_vbuf: &wgpu::Buffer,
        extra_buf: &wgpu::Buffer,
        morph_headers_buf: &wgpu::Buffer,
        morph_deltas_buf: &wgpu::Buffer,
        jobs_buf: &wgpu::Buffer,
        base_bones: &wgpu::Buffer,
        prev_instances_buf: &wgpu::Buffer,
        prev_morph_weights_buf: &wgpu::Buffer,
        prev_live_bones_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-vel-bg"),
            layout,
            entries: &[
                bge(0, params_buf),
                bge(1, base_vbuf),
                bge(2, extra_buf),
                bge(3, morph_headers_buf),
                bge(4, morph_deltas_buf),
                bge(5, jobs_buf),
                bge(6, base_bones),
                bge(7, prev_instances_buf),
                bge(8, prev_morph_weights_buf),
                bge(9, prev_live_bones_buf),
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_draw_bg(
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frame_buf: &wgpu::Buffer,
        instances_buf: &wgpu::Buffer,
        materials_buf: &wgpu::Buffer,
        atlas_views: &[wgpu::TextureView; 3],
        hd_views: &[wgpu::TextureView; 8],
        detail_views: &[wgpu::TextureView; 7],
        samp_clamp: &wgpu::Sampler,
        samp_repeat: &wgpu::Sampler,
        morph_weights_buf: &wgpu::Buffer,
        probe_cube_view: &wgpu::TextureView,
        probe_sh_buf: &wgpu::Buffer,
        dom_depth_view: &wgpu::TextureView,
        dom_slab_view: &wgpu::TextureView,
        dom_u_buf: &wgpu::Buffer,
        ground_bounce_buf: &wgpu::Buffer,
        inset: Option<&inset::Shadow>,
        bounce: Option<&bounce_light::BounceLight>,
    ) -> wgpu::BindGroup {
        let entries = {
            let mut bindings = vec![
                wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instances_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: materials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&atlas_views[0]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&atlas_views[1]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&atlas_views[2]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&hd_views[0]) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&hd_views[1]) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&hd_views[2]) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&hd_views[3]) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&detail_views[0]) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&detail_views[1]) },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&detail_views[2]) },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&detail_views[3]) },
                wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&detail_views[4]) },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(samp_clamp) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::Sampler(samp_repeat) },
                wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&hd_views[4]) },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&hd_views[5]) },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&detail_views[5]) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(&detail_views[6]) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::TextureView(&hd_views[6]) },
                wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(&hd_views[7]) },
                wgpu::BindGroupEntry { binding: 23, resource: morph_weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 24, resource: wgpu::BindingResource::TextureView(probe_cube_view) },
                wgpu::BindGroupEntry { binding: 25, resource: probe_sh_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 26, resource: wgpu::BindingResource::TextureView(dom_depth_view) },
                wgpu::BindGroupEntry { binding: 27, resource: wgpu::BindingResource::TextureView(dom_slab_view) },
                wgpu::BindGroupEntry { binding: 28, resource: dom_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 29, resource: ground_bounce_buf.as_entire_binding() },
            ];
            if let Some(light) = bounce {
                bindings.push(wgpu::BindGroupEntry { binding: bounce_light::BINDING, resource: light.buffer.as_entire_binding() });
            }
            if let Some(shadow) = inset {
                bindings.extend(shadow.bindings());
            }
            bindings
        };
        d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hero-draw-bg"), layout, entries: &entries })
    }

    fn rebuild_draw_bg(&self) {
        let hd = self.hd_views.lock().unwrap();
        let pb = self.probe_binding.lock().unwrap();
        let bg = Self::make_draw_bg(
            &self.device,
            &self.draw_bgl,
            &self.frame_buf,
            &self.instances_buf,
            &self.base_materials,
            &self.atlas_views,
            &hd,
            &self.detail_views,
            &self.samp_clamp,
            &self.samp_repeat,
            &self.morph_weights_buf,
            &pb.0,
            &pb.1,
            &self.dom_views.0,
            &self.dom_views.1,
            &self.dom_views.2,
            &self.ground_bounce_buf,
            self.inset.as_ref(),
            self.bounce.as_ref(),
        );
        *self.draw_bg.lock().unwrap() = bg;
    }

    /// Bind the live local 64x64 SF street reflection cubemap + SH9 bounce buffer (`--hero-probe`).
    pub fn bind_hero_probe(&self, cube_view: wgpu::TextureView, sh_buf: wgpu::Buffer) {
        *self.probe_binding.lock().unwrap() = (cube_view, sh_buf);
        self.rebuild_draw_bg();
    }

    /// Upload `.eohair` strand grooms directly from `StrandGroomInput` records (`--strand-hair`).
    pub fn upload_strand_grooms(&self, grooms: &[crate::people_strands::StrandGroomInput]) {
        if let Some(s) = &self.strands {
            s.upload_grooms(&self.device, &self.queue, grooms);
        }
    }

    /// Upload cooked `eo_agents::HeroStrandGroom` records (`--strand-hair`).
    pub fn upload_hero_strand_grooms(&self, grooms: &[eo_agents::HeroStrandGroom]) {
        if let Some(s) = &self.strands {
            s.upload_hero_grooms(&self.device, &self.queue, grooms);
        }
    }

    pub fn strands(&self) -> Option<&crate::people_strands::PeopleStrandsGpu> {
        self.strands.as_ref()
    }

    /// Distance from `cam_eye` to the nearest active hero's eye plane (metres), for `--portrait-dof`.
    pub fn nearest_hero_eye_dist(&self, cam_eye: Vec3) -> Option<f32> {
        let insts = self.last_instances.lock().unwrap();
        let mut best = f32::INFINITY;
        for inst in insts.iter() {
            let scale = inst.pos_scale[3].max(0.25);
            let eye_pos = Vec3::new(inst.pos_scale[0], inst.pos_scale[1] + 1.60 * scale, inst.pos_scale[2]);
            let d = eye_pos.distance(cam_eye);
            if d.is_finite() && d < best {
                best = d;
            }
        }
        (best.is_finite() && best <= 8.0).then_some(best)
    }

    /// World-space anchor point at eye height of the nearest active hero within close-up eye range (`--hero-probe`).
    pub fn hero_probe_anchor(&self, cam_eye: Vec3) -> Option<Vec3> {
        let insts = self.last_instances.lock().unwrap();
        let mut best: Option<(f32, Vec3)> = None;
        for inst in insts.iter() {
            let scale = inst.pos_scale[3].max(0.25);
            let p = Vec3::new(inst.pos_scale[0], inst.pos_scale[1] + 1.55 * scale, inst.pos_scale[2]);
            let d = p.distance(cam_eye);
            if d.is_finite() && d <= HERO_PROBE_MAX_DIST_M && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, p));
            }
        }
        best.map(|(_, p)| p)
    }

    /// Configure the runtime hero draw radius and maximum visible hero slot cap.
    pub fn set_draw_budget(&self, radius_m: f32, max_slots: usize) {
        *self.draw_radius_m.lock().unwrap() = radius_m.clamp(4.0, HERO_DRAW_RADIUS_M);
        self.max_draw_slots.store(max_slots.clamp(1, HERO_MAX_INSTANCES) as u32, Ordering::Relaxed);
    }

    /// Attach static hero data (`HeroVertexExtra`, sparse fp16 morph buffers, and 1K/2K HD head arrays)
    /// cooked by `eo-agents`. Rebuilds mesh sub-range splits using explicit roles & cornea flags.
    pub fn attach_static_data(&self, queue: &wgpu::Queue, lib: &Library, data: HeroStaticData<'_>) {
        use wgpu::BufferUsages as U;
        let d = &self.device;
        let init = |label: &str, bytes: &[u8]| {
            let contents = if bytes.is_empty() { &[0u8; 16][..] } else { bytes };
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: U::STORAGE })
        };

        let (split_indices, splits_map) = build_mesh_splits(lib, data.hero_extra, self.features);
        let (first, attributes) = person_attributes(data.hero_extra, &splits_map, self.features.people_portrait);
        let extra_b = init("hero-extra", bytemuck::cast_slice(attributes));
        let mh_b = init("hero-morph-headers", bytemuck::cast_slice(data.morph_headers));
        let md_b = init("hero-morph-deltas", bytemuck::cast_slice(data.morph_deltas));
        self.extra_first.store(first, Ordering::Relaxed);
        self.morph_headers_len.store(data.morph_headers.len() as u32, Ordering::Relaxed);

        let new_ibuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hero-indices"),
            contents: bytemuck::cast_slice(&split_indices),
            usage: U::INDEX,
        });
        *self.hero_ibuf.lock().unwrap() = new_ibuf;
        *self.splits_by_base.lock().unwrap() = splits_map;

        let morph_bg = Self::make_morph_bg(
            d,
            &self.morph_bgl,
            &self.dispatch_buf,
            &self.base_vbuf,
            &extra_b,
            &mh_b,
            &md_b,
            &self.instances_buf,
            &self.morph_weights_buf,
            &self.live_bones_buf,
            &self.base_bones,
            &self.jobs_buf,
            &self.skinned_vb,
        );
        if let Some(vel) = &self.velocity {
            let vel_bg = Self::make_vel_bg(
                d,
                &vel.bgl,
                &vel.params_buf,
                &self.base_vbuf,
                &extra_b,
                &mh_b,
                &md_b,
                &self.jobs_buf,
                &self.base_bones,
                &vel.prev_instances_buf,
                &vel.prev_morph_weights_buf,
                &vel.prev_live_bones_buf,
            );
            *vel.bg.lock().unwrap() = vel_bg;
        }
        *self.extra_buf.lock().unwrap() = extra_b;
        *self.morph_headers_buf.lock().unwrap() = mh_b;
        *self.morph_deltas_buf.lock().unwrap() = md_b;
        *self.morph_bg.lock().unwrap() = morph_bg;

        if !data.hd_layers.is_empty() && self.features.hd_head {
            let (hd_views, _hd_bytes) = build_hd_arrays(d, queue, data.hd_layers);
            self.hd_layer_count.store(data.hd_layers.len() as u32, Ordering::Relaxed);
            self.hd_body_layer_count.store(0, Ordering::Relaxed);
            *self.hd_views.lock().unwrap() = hd_views;
            self.rebuild_draw_bg();
        }
    }

    pub fn features(&self) -> HeroPeopleFeatures {
        self.features
    }

    /// Compact pose uploads, independent of visibility or a successful depth test.
    pub fn wardrobe_upload(&self) -> Option<serde_json::Value> {
        if !self.features.people_wardrobe { return None; }
        let draws = self.active_draws.lock().unwrap().clone();
        let instances = self.last_instances.lock().unwrap();
        Some(wardrobe::report(&draws, &instances))
    }

    pub fn active_count(&self) -> u32 {
        self.active_heroes.load(Ordering::Relaxed)
    }

    /// Inspect only the accepted upload, after budget and mesh filtering. Strand
    /// jobs use the compacted slot, while rig_info[0] addresses the pose palette.
    pub fn uploaded_mesh(&self, base_vertex: u32) -> Option<(u32, HeroInstanceData)> {
        self.last_instances.lock().unwrap().iter().copied().enumerate()
            .find(|(_, inst)| inst.mesh_slice[0] == base_vertex)
            .map(|(slot, inst)| (slot as u32, inst))
    }

    /// Diagnostics address the registered model. Resolve the live tier before
    /// checking its actual compact slot, and keep exact-base lookup for GPU work.
    pub fn uploaded_portrait(&self, model: u32, base: u32) -> Option<(u32, HeroInstanceData)> {
        let source = *self.splits_by_base.lock().unwrap().get(&base)?;
        if !source.portrait || source.model != model || source.lod != 0 { return None; }
        let (slot, inst) = self.uploaded_mesh(base)
            .or_else(|| self.uploaded_mesh(source.near_base?))?;
        let draws = self.active_draws.lock().unwrap();
        let d = draws.get(slot as usize)?;
        (d.split.model == model && d.split.portrait && d.split.base_vertex == inst.mesh_slice[0]
            && d.split.vert_count == inst.mesh_slice[1] && d.dst_base as u32 == inst.mesh_slice[2]
            && (d.split.lod == 0 || d.split.reduced)).then_some((slot, inst))
    }

    /// Only vertices actually written by this frame's skin dispatch. An
    /// upload alone can survive a held frame, a disabled pass or a cut.
    pub(crate) fn traced_portrait(&self, model: u32, base: u32) -> Option<HeroInstanceData> {
        if self.portrait_passes.load(Ordering::Relaxed) & Self::MORPH == 0 {
            return None;
        }
        let (slot, inst) = self.uploaded_mesh(base)?;
        let draws = self.active_draws.lock().unwrap();
        let d = draws.get(slot as usize)?;
        (d.complete_pose && d.split.model == model && (d.split.lod == 0 || d.split.reduced)
            && d.split.base_vertex == base && d.split.vert_count == inst.mesh_slice[1]
            && d.dst_base as u32 == inst.mesh_slice[2] && d.split.skin_count > 0
            && inst.mesh_slice[2].checked_add(inst.mesh_slice[1])? <= self.active_verts.load(Ordering::Relaxed))
            .then_some(inst)
    }

    const PREPARED: u32 = 1;
    const MORPH: u32 = 2;
    const OPAQUE: u32 = 4;
    const SCALP: u32 = 8;
    const SKIN_MASK: u32 = 16;

    /// One row per accepted portrait, including repeated instances of a
    /// single model. Frustum tests are conservative and encoded passes
    /// describe commands, never depth-test results or visible pixels.
    pub fn portrait_draws(&self) -> serde_json::Value {
        use serde_json::{Value, json};
        let passes = self.portrait_passes.load(Ordering::Relaxed);
        let draws = self.active_draws.lock().unwrap().clone();
        let instances = self.last_instances.lock().unwrap().clone();
        let eye = *self.cam_eye.lock().unwrap();
        let planes = *self.cam_planes.lock().unwrap();
        let inset_base = self.inset.as_ref().and_then(inset::Shadow::caster_destination);
        let strands = self.strands.as_ref().filter(|_| passes & Self::PREPARED != 0);
        let measured = strands.and_then(|s| s.measured_slot());
        let jobs = strands.map(|s| s.active_job_strands()).unwrap_or_default();
        let lip_tint = self.portrait_view.lock().unwrap().uploaded_lip_tint;
        let mut rows = Vec::new();
        for (slot, (d, inst)) in draws.iter().zip(instances).enumerate() {
            if !d.split.portrait {
                continue;
            }
            let slot = slot as u32;
            let feet = Vec3::from_slice(&inst.pos_scale);
            let body = planes.as_ref().map(|p| {
                eo_agents::pose_pool::hero_view_distance(eye, Some(p), feet, d.scale, f32::INFINITY).is_some()
            });
            let head = d.inset_center.zip(planes.as_ref()).map(|_| d.visible_head(planes.as_ref()).is_some());
            let scheduled: u32 = jobs.iter().filter(|(id, _)| *id == slot).map(|(_, n)| *n).sum();
            let opaque = passes & Self::OPAQUE != 0;
            let inset = inset_base == Some(d.dst_base);
            let mask_indices = if passes & Self::SKIN_MASK != 0 && Self::diffuses_skin(d, eye) {
                d.split.sss_spans.iter().map(|[start, end]| end - start).sum::<u32>()
            } else {
                0
            };
            let pose = self.velocity.as_ref().filter(|_| d.complete_pose)
                .and_then(|v| v.state.lock().unwrap().portrait_pose(slot as usize, &inst));
            let pose_status = if !d.complete_pose { "incomplete_pose" }
                else if self.velocity.is_none() { "velocity_mirror_unavailable" }
                else if pose.is_none() { "pose_mismatch" }
                else { "complete" };
            rows.push(json!({
                "agent_index": inst.mesh_slice[3], "model": d.split.model, "lod": d.split.lod,
                "slot": slot, "pose_slot": inst.rig_info[0], "joints": inst.rig_info[1],
                "reduced_live_mesh": d.split.reduced, "speech_rig": d.split.speech_rig && self.features.morphs,
                "mesh_slice": inst.mesh_slice, "position_scale": inst.pos_scale,
                "body_in_frustum": body, "head_in_frustum": head,
                "lip_tint": if d.split.measured_head { f32::from(lip_tint) / 255. } else { 0. },
                "head_world_m": d.inset_center.map(|c| c.to_array()),
                "head_distance_m": d.inset_center.map(|c| c.distance(eye)),
                "inset_selected": inset, "scheduled_strands": scheduled,
                "complete_pose": d.complete_pose, "pose_status": pose_status, "pose_upload": pose,
                "encoded": {
                    "morph_skin": passes & Self::MORPH != 0,
                    "skin_cloth_indices": if opaque { d.split.skin_count } else { 0 },
                    "sss_mask_indices": mask_indices,
                    "opaque_eye_indices": if opaque && self.pipes.eye_opaque_pipe.is_some() { d.split.eye_opaque_count } else { 0 },
                    "inset_shadow": inset && passes & Self::MORPH != 0,
                    "measured_scalp": measured == Some(slot) && passes & Self::SCALP != 0,
                },
            }));
        }
        Value::Array(rows)
    }

    /// Mesh actually selected for the current key-light inset, if any.
    pub fn inset_caster_base(&self) -> Option<u32> {
        self.inset.as_ref().and_then(inset::Shadow::caster_base)
    }

    /// Allocated `(head_layers, body_layers)` counts in the HD BC texture arrays.
    pub fn hd_layer_counts(&self) -> (u32, u32) {
        (
            self.hd_layer_count.load(Ordering::Relaxed),
            self.hd_body_layer_count.load(Ordering::Relaxed),
        )
    }

    /// Dynamic morphed+skinned vertex buffer (for tests and GPU readback).
    pub fn skinned_vertex_buffer(&self) -> &wgpu::Buffer {
        &self.skinned_vb
    }

    /// Indices in `ag_agents` currently claimed by `PeopleHeroGpu` this frame.
    pub fn claimed_agent_indices(&self) -> Vec<u32> {
        self.claimed_agents.lock().unwrap().clone()
    }

    // Keep target allocation, scissor and mask in agreement. A far
    // portrait must not enlarge the blur for somebody nearer the camera.
    fn diffuses_skin(d: &ActiveHeroDraw, cam_eye: Vec3) -> bool {
        let reach = if d.split.reduced { 2.2 } else { HERO_SSS_REACH_M };
        d.split.skin_count > 0 && d.world_pos.distance_squared(cam_eye) <= reach * reach
    }

    fn needs_ssss_blur_locked(&self, draws: &[ActiveHeroDraw], cam_eye: Vec3) -> bool {
        self.features.sss && draws.iter().any(|d| Self::diffuses_skin(d, cam_eye))
    }

    /// Whether the SSSS mask pass needs the scene depth buffer retained after `city_pass`.
    pub fn reads_depth(&self, depth: &wgpu::TextureView) -> bool {
        if !self.features.sss || depth.texture().sample_count() != self.sample_count {
            return false;
        }
        let draws = self.active_draws.lock().unwrap();
        let cam_eye = *self.cam_eye.lock().unwrap();
        self.needs_ssss_blur_locked(&draws, cam_eye)
    }

    /// A capture can upload its frozen poses before the first draw. Share
    /// that view with the normal visibility test without stepping wind,
    /// velocity history, frame counters or any GPU buffers.
    pub fn set_selection_camera(&self, cam: &Camera) {
        self.set_portrait_view(cam, None);
    }

    /// Only the game supplies the scoped pigment. Reusing a frozen pose or
    /// updating the camera for a shadow view must keep the latest edit.
    pub fn set_portrait_view(&self, cam: &Camera, lip_tint: Option<f32>) {
        *self.cam_eye.lock().unwrap() = cam.eye;
        if self.features.people_portrait {
            let mut view = self.portrait_view.lock().unwrap();
            if let Some(tint) = lip_tint {
                view.lip_tint = (tint.clamp(0., 1.) * 255.).round() as u8;
            }
            view.eye = cam.eye;
            view.focal_heights = 0.5 / (0.5 * cam.fov_y_deg.to_radians()).tan().max(1e-3);
        }
        *self.cam_planes.lock().unwrap() = Some(crate::camera::frustum_planes(cam.view_proj()));
    }

    /// Which of `instances` the hero draws (bit i: the i-th): up to `max_draw_slots` closest
    /// people within `draw_radius_m` of the drawn eye and in its view (a sphere round the body).
    /// The others stay the crowd's, as they are without the hero: a camera high over the street
    /// or looking away draws no hero, no subsurface pass and no hero probe.
    pub fn hero_selection(&self, instances: &[HeroInstanceData]) -> u64 {
        let eye = *self.cam_eye.lock().unwrap();
        let planes = *self.cam_planes.lock().unwrap();
        let radius = *self.draw_radius_m.lock().unwrap();
        let max_slots = (self.max_draw_slots.load(Ordering::Relaxed) as usize).clamp(1, HERO_MAX_INSTANCES.min(64));
        Self::select(instances, eye, planes.as_ref(), radius, max_slots)
    }

    fn select(instances: &[HeroInstanceData], eye: Vec3, planes: Option<&[glam::Vec4; 6]>, radius: f32, max_slots: usize) -> u64 {
        let mut cands: Vec<(f32, usize)> = Vec::new();
        for (i, inst) in instances.iter().take(HERO_MAX_INSTANCES.min(64)).enumerate() {
            let feet = Vec3::from_slice(&inst.pos_scale);
            // (`--struck-joints`) someone struck comes first, and from farther.
            let struck = inst.rig_info[3] & eo_agents::HERO_FLAG_STRUCK != 0;
            let radius = if struck { radius.max(eo_agents::pose_pool::STRUCK_RADIUS_M) } else { radius };
            if let Some(d) = eo_agents::pose_pool::hero_view_distance(eye, planes, feet, inst.pos_scale[3], radius) {
                cands.push((if struck { d - radius } else { d }, i));
            }
        }
        if cands.len() > max_slots {
            cands.sort_by(|a, b| a.0.total_cmp(&b.0));
            cands.truncate(max_slots);
        }
        let mut bits = 0u64;
        for (_, i) in cands {
            bits |= 1 << i;
        }
        bits
    }

    /// Whether the drawn camera now shows another set of `instances` than the hero drew.
    pub fn selection_changed(&self, instances: &[HeroInstanceData]) -> bool {
        let shown = self.hero_selection(instances);
        if shown != self.selection.load(Ordering::Relaxed) { return true; }
        if !self.features.people_portrait { return false; }
        let splits = self.splits_by_base.lock().unwrap();
        let view = self.portrait_view.lock().unwrap();
        view.lip_tint != view.uploaded_lip_tint || view.choose(&splits, instances, shown) != view.reduced
    }

    /// Upload this frame's hero instances, 67-weight morph vectors, and 64-slot live bones
    /// (of those the drawn camera shows, `hero_selection`).
    pub fn upload_frame(&self, queue: &wgpu::Queue, frame: HeroFrameUpload<'_>) -> usize {
        self.upload_crowd_frame(queue, frame, &[])
    }

    pub(super) fn upload_crowd_frame(&self, queue: &wgpu::Queue, frame: HeroFrameUpload<'_>, crowd: &[eo_agents::GpuAgent]) -> usize {
        self.portrait_passes.store(0, Ordering::Relaxed);
        let shown = self.hero_selection(frame.instances);
        // The shader indexes expressions by compact draw slot. Bone palettes
        // retain their original rig_info.x index even across visibility cuts.
        let mut weights = Vec::with_capacity(shown.count_ones() as usize * HERO_MORPH_WEIGHTS);
        self.selection.store(shown, Ordering::Relaxed);
        let splits = self.splits_by_base.lock().unwrap();
        let (reduced, tint) = if self.features.people_portrait {
            let mut view = self.portrait_view.lock().unwrap();
            view.update(&splits, frame, crowd, shown);
            (view.reduced, view.uploaded_lip_tint)
        } else { (0, 0) };
        let mut instances: Vec<HeroInstanceData> = Vec::with_capacity(frame.instances.len().min(HERO_MAX_INSTANCES));
        let mut jobs: Vec<HeroJob> = Vec::with_capacity(frame.instances.len().min(HERO_MAX_INSTANCES));
        let mut draws: Vec<ActiveHeroDraw> = Vec::with_capacity(frame.instances.len().min(HERO_MAX_INSTANCES));
        let mut claimed: Vec<u32> = Vec::with_capacity(frame.instances.len().min(HERO_MAX_INSTANCES));

        let mut strand_slots = [None; HERO_MAX_INSTANCES];
        let mut cursor = 0u32;
        for (i, &raw) in frame.instances.iter().take(HERO_MAX_INSTANCES).enumerate() {
            if shown & (1 << i) == 0 {
                continue;
            }
            let Some(&split) = splits.get(&raw.mesh_slice[0]) else { continue };
            if !self.features.can_claim(&split) {
                continue;
            }
            let mut vcount = if raw.mesh_slice[1] > 0 { raw.mesh_slice[1].min(split.vert_count) } else { split.vert_count };
            // A fitted or paired generated range addresses the full mesh. A partial skin
            // job would read the following slot or data from an earlier pose.
            if (split.portrait || split.generated_near.is_some()) && vcount != split.vert_count {
                continue;
            }
            let split = if reduced & (1u64 << i) != 0 {
                portrait::near_split(&splits, split).map_or(split, |near| {
                    vcount = near.vert_count;
                    near
                })
            } else { split };
            if vcount == 0 || cursor + vcount > HERO_VERTEX_POOL_CAP {
                continue;
            }
            let slot = instances.len() as u32;
            // The measured scalp's triangle references are valid only on the source.
            if !split.reduced && split.base_vertex == raw.mesh_slice[0] {
                strand_slots[i] = Some(slot);
            }
            let offset = i * HERO_MORPH_WEIGHTS;
            if let Some(row) = frame.morph_weights.get(offset..offset + HERO_MORPH_WEIGHTS) {
                weights.extend_from_slice(row);
            } else {
                weights.resize(weights.len() + HERO_MORPH_WEIGHTS, 0.0);
            }
            let mut inst = raw;
            self.features.apply_actor_controls(&split, &mut inst, &mut weights[slot as usize * HERO_MORPH_WEIGHTS..]);
            let mut profile = if split.lid_fit[1] > 0.0 { HERO_JOB_CLOSEUP } else { 0 };
            let matched_head = split.paired_head(&inst);
            if self.features.people_portrait && (split.near_base.is_some() || split.reduced || matched_head) {
                profile = HERO_JOB_PORTRAIT;
            }
            if split.reduced {
                profile |= HERO_JOB_REDUCED;
            }
            inst.mesh_slice[0] = split.base_vertex;
            inst.mesh_slice[1] = vcount;
            inst.mesh_slice[2] = cursor;
            let mut gpu = inst;
            // Only a measured portrait head has the two material regions.
            let lip_tint = if split.measured_head && profile & HERO_JOB_PORTRAIT != 0 { tint } else { 0 };
            gpu.rig_info[1] = (inst.rig_info[1] & !HERO_GPU_FLAGS) | profile | (u32::from(lip_tint) << 16);
            instances.push(gpu);
            let outfit = wardrobe::outfit(&split, &raw, crowd);
            let clearance = if profile & HERO_JOB_PORTRAIT != 0 && split.long_locks {
                HERO_JOB_LOCK_CLEARANCE
            } else {
                0
            };
            jobs.push(HeroJob {
                hero_slot: slot,
                src_base: split.base_vertex,
                dst_base: cursor,
                vert_count: vcount,
                baked_skel: split.baked_skel,
                baked_joints: split.baked_joints,
                baked_frame: 0,
                // Bits 8..12 identify a 1K resident tile plus one. Zero
                // preserves full UV precision for ordinary layers.
                pad: u32::from(split.generated_wardrobe && outfit != 0) | clearance | profile | (split.head_tile.map_or(0, |i| i + 1) << 8),
                head_origin: split.head_origin,
                lid_fit: if self.features.morphs && self.features.eyes { split.lid_fit } else { [0.; 4] },
            });
            let inset_center = if (self.inset.is_some() || self.strands.is_some()) && split.measured_head && split.portrait
                && (inst.rig_info[2] & 0xffff) < self.hd_layer_count.load(Ordering::Relaxed)
            {
                inset::head_center(&inst, frame.live_bones, split.head_origin)
            } else {
                None
            };
            let pose = inst.rig_info[0] as usize;
            let complete_pose = split.portrait && pose < HERO_MAX_INSTANCES
                && inst.rig_info[1] as usize == eo_agents::pose_pool::LIVE_POSE_JOINTS
                && frame.live_bones.len() >= (pose * HERO_MAX_JOINTS + eo_agents::pose_pool::LIVE_POSE_JOINTS) * 3
                && (inst.rig_info[3] & HERO_IFLAG_MORPHS == 0 || frame.morph_weights.len() >= offset + HERO_MORPH_WEIGHTS);
            draws.push(ActiveHeroDraw {
                outfit,
                complete_pose,
                inset_center,
                dst_base: cursor as i32,
                world_pos: Vec3::new(inst.pos_scale[0], inst.pos_scale[1] + 1.0, inst.pos_scale[2]),
                scale: inst.pos_scale[3].max(0.25),
                cloth_kind: ((inst.rig_info[3] >> HERO_CLOTH_KIND_SHIFT) & 3) as u8,
                is_dna: (inst.rig_info[3] & HERO_IFLAG_HUMAN_DNA) != 0,
                split,
            });
            if raw.mesh_slice[3] != HERO_NO_INDEX {
                claimed.push(raw.mesh_slice[3]);
            }
            cursor += vcount;
        }

        let n = instances.len();
        let mh_len = self.morph_headers_len.load(Ordering::Relaxed);
        let extra_first = self.extra_first.load(Ordering::Relaxed);
        if n > 0 {
            queue.write_buffer(&self.instances_buf, 0, bytemuck::cast_slice(&instances));
            if self.features.people_portrait || instances.iter().any(|i| i.rig_info[1] & HERO_JOB_CLOSEUP != 0) {
                for inst in &mut instances {
                    inst.rig_info[1] &= !HERO_GPU_FLAGS;
                }
            }
            if self.features.people_wardrobe {
                // Compact slots, including undyed ones, are rewritten together.
                // Per-camera updates touch only the fixed frame prefix.
                let table = wardrobe::table(&draws);
                queue.write_buffer(&self.frame_buf, std::mem::size_of::<HeroFrame>() as u64,
                    bytemuck::cast_slice(&table[..n]));
            }
            queue.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&jobs));
            queue.write_buffer(&self.morph_weights_buf, 0, bytemuck::cast_slice(&weights));
            if !frame.live_bones.is_empty() {
                let cap = HERO_MAX_INSTANCES * HERO_MAX_JOINTS * 3;
                let blen = frame.live_bones.len().min(cap);
                queue.write_buffer(&self.live_bones_buf, 0, bytemuck::cast_slice(&frame.live_bones[..blen]));
            }
            let disp = HeroMorphDispatch {
                counts: [n as u32, cursor, mh_len, extra_first],
                baked: [
                    self.hd_body_layer_count.load(Ordering::Relaxed),
                    self.hd_layer_count.load(Ordering::Relaxed),
                    HERO_MAX_JOINTS as u32,
                    self.features.to_bits(),
                ],
                wind_time: [0.0; 4],
            };
            queue.write_buffer(&self.dispatch_buf, 0, bytemuck::bytes_of(&disp));
        }

        if let Some(vel) = &self.velocity {
            let mut state = vel.state.lock().unwrap();
            if n > 0 {
                let portraits = draws.iter().filter(|d| d.split.portrait).map(|d| d.split.base_vertex);
                // Velocity reposes the current vertices with last frame's live
                // palette. Only the paired generated tiers may share history.
                let prev_insts = match_hero_prev_instances_by_base(
                    &instances, &state.cur_instances, state.cur_wind_time[3], portraits,
                    |base| {
                        if !self.features.people_portrait { return base; }
                        splits.get(&base).and_then(|s| s.generated_source).unwrap_or(base)
                    },
                );
                queue.write_buffer(&vel.prev_instances_buf, 0, bytemuck::cast_slice(&prev_insts));
                if !state.cur_live_bones.is_empty() {
                    queue.write_buffer(&vel.prev_live_bones_buf, 0, bytemuck::cast_slice(&state.cur_live_bones));
                }
                if !state.cur_morph_weights.is_empty() {
                    queue.write_buffer(&vel.prev_morph_weights_buf, 0, bytemuck::cast_slice(&state.cur_morph_weights));
                }
                state.prev_wind_time = state.cur_wind_time;
                state.cur_instances.clear();
                state.cur_instances.extend_from_slice(&instances);
                if !frame.live_bones.is_empty() {
                    let cap = HERO_MAX_INSTANCES * HERO_MAX_JOINTS * 3;
                    let blen = frame.live_bones.len().min(cap);
                    if state.cur_live_bones.len() < blen {
                        state.cur_live_bones.resize(blen, [0.0; 4]);
                    }
                    state.cur_live_bones[..blen].copy_from_slice(&frame.live_bones[..blen]);
                }
                state.cur_morph_weights = weights;
                state.uploaded_this_frame = true;
                state.prev_synced_to_cur = false;
                let counts = [n as u32, cursor, mh_len, extra_first];
                queue.write_buffer(&vel.params_buf, 64, bytemuck::bytes_of(&counts));
                queue.write_buffer(&vel.params_buf, 80, bytemuck::bytes_of(&state.prev_wind_time));
            } else {
                state.cur_instances.clear();
                state.uploaded_this_frame = true;
                state.prev_synced_to_cur = true;
                let counts = [0u32, 0, mh_len, extra_first];
                queue.write_buffer(&vel.params_buf, 64, bytemuck::bytes_of(&counts));
            }
        }

        let dst_bases: Vec<u32> = jobs.iter().map(|j| j.dst_base).collect();
        *self.last_instances.lock().unwrap() = instances;
        *self.last_dst_bases.lock().unwrap() = dst_bases;
        if self.strands.is_some() {
            let mut pending = crate::people_strands::compact_jobs(frame.strand_instances, &strand_slots);
            if self.features.people_portrait {
                for strand in &mut pending {
                    let flags = jobs[strand.hero_slot as usize].pad;
                    strand.flags = (strand.flags & !HERO_JOB_PORTRAIT) | (flags & HERO_JOB_PORTRAIT);
                }
            }
            *self.pending_strands.lock().unwrap() = pending;
        }
        if let Some(shadow) = &self.inset {
            shadow.update(queue, &draws, None);
        }
        *self.active_draws.lock().unwrap() = draws;
        *self.claimed_agents.lock().unwrap() = claimed;
        self.active_verts.store(cursor, Ordering::Relaxed);
        self.active_heroes.store(n as u32, Ordering::Relaxed);
        n
    }

    pub(super) fn retire_simulation(&self, queue: &wgpu::Queue) {
        // Publish no claims or jobs and invalidate the previous instance
        // match even for a replacement portrait in exactly the same slot.
        self.upload_frame(queue, HeroFrameUpload::default());
        if let Some(strands) = &self.strands {
            strands.retire_simulation();
        }
    }

    /// Update per-frame camera/time uniforms (kept for direct standalone tests without LookGpu).
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, seconds: f64) {
        self.update_inner(queue, cam, Vec3::new(0.35, 0.85, 0.35), [0.0; 3], 1080, [0.; 2], seconds);
    }

    /// Update per-frame camera, wind, cloth-sway clock, and 3D strand sim/DOM uniforms (`AgentsGpu::update`).
    pub fn update_with_look(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, seconds: f64, temporal: [f32; 2]) {
        if let Some(shadow) = &self.inset {
            shadow.update(queue, &self.active_draws.lock().unwrap(), Some((cam, look)));
        }
        let wx = look.sky.weather();
        let wind_xy_gust = [wx.wind[0] as f32, wx.wind[1] as f32, (wx.severity as f32).clamp(0.0, 1.0)];
        let light = look.frame();
        let key_dir = if self.strands.is_some() && self.active_draws.lock().unwrap().iter().any(|d| d.split.portrait) {
            Vec3::from(light.key_dir.map(|v| v as f32))
        } else {
            let s = light.model.sun;
            Vec3::new(s.x as f32, s.y as f32, s.z as f32).normalize_or(Vec3::new(0.35, 0.85, 0.35))
        };
        self.update_inner(queue, cam, key_dir, wind_xy_gust, look.out_size().1, temporal, seconds);
    }

    /// The frame count and clock from the start (the lab's matched pictures).
    pub fn restart_frames(&self) {
        self.frame_counter.store(0, Ordering::Relaxed);
        *self.last_time_sec.lock().unwrap() = None;
    }

    fn update_inner(&self, queue: &wgpu::Queue, cam: &Camera, key_dir: Vec3, wind_xy_gust: [f32; 3], height: u32, temporal: [f32; 2], seconds: f64) {
        self.portrait_passes.store(0, Ordering::Relaxed);
        self.set_selection_camera(cam);
        let fidx = self.frame_counter.fetch_add(1, Ordering::Relaxed);
        let t_mod = seconds.rem_euclid(3600.0) as f32;
        let dt_sec = {
            let mut last = self.last_time_sec.lock().unwrap();
            let dt = last.map_or(1.0 / 60.0, |p| ((seconds - p) as f32).clamp(0.001, 0.05));
            *last = Some(seconds);
            dt
        };
        let hf = HeroFrame {
            view_proj: cam.view_proj().to_cols_array_2d(),
            cam_pos: cam.eye.extend(1.0).to_array(),
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 0.0],
            ambient_sky: [0.0; 4],
            ambient_ground: [0.0; 4],
            misc: [fidx as f32, t_mod, self.sample_count as f32, 1.0],
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&hf));
        let wind_time = [wind_xy_gust[0], 0.0, wind_xy_gust[1], t_mod];
        if self.active_verts.load(Ordering::Relaxed) > 0 {
            queue.write_buffer(&self.dispatch_buf, 32, bytemuck::bytes_of(&wind_time));
        }
        if let Some(vel) = &self.velocity {
            let mut state = vel.state.lock().unwrap();
            if !state.uploaded_this_frame {
                // Held-frame parity (`upload_keeping_heroes`): promote `cur -> prev` once so static/held
                // heroes emit 0 object motion instead of replaying the previous frame's displacement.
                if !state.prev_synced_to_cur && !state.cur_instances.is_empty() {
                    let prev_insts = identity_hero_prev_instances(&state.cur_instances, state.cur_wind_time[3]);
                    queue.write_buffer(&vel.prev_instances_buf, 0, bytemuck::cast_slice(&prev_insts));
                    if !state.cur_live_bones.is_empty() {
                        queue.write_buffer(&vel.prev_live_bones_buf, 0, bytemuck::cast_slice(&state.cur_live_bones));
                    }
                    if !state.cur_morph_weights.is_empty() {
                        queue.write_buffer(&vel.prev_morph_weights_buf, 0, bytemuck::cast_slice(&state.cur_morph_weights));
                    }
                    state.prev_synced_to_cur = true;
                }
                state.prev_wind_time = state.cur_wind_time;
            }
            let vp = HeroVelParams {
                view_proj: hf.view_proj,
                counts: [
                    self.active_heroes.load(Ordering::Relaxed),
                    self.active_verts.load(Ordering::Relaxed),
                    self.morph_headers_len.load(Ordering::Relaxed),
                    self.extra_first.load(Ordering::Relaxed),
                ],
                prev_wind_time: state.prev_wind_time,
            };
            queue.write_buffer(&vel.params_buf, 0, bytemuck::bytes_of(&vp));
            state.cur_wind_time = wind_time;
            state.uploaded_this_frame = false;
        }
        if let Some(strands) = &self.strands {
            let insts = self.last_instances.lock().unwrap();
            let bases = self.last_dst_bases.lock().unwrap();
            let sinsts = self.pending_strands.lock().unwrap();
            let mut heads = [None; HERO_MAX_INSTANCES];
            // The resolved hair overlay uses native single-sample depth.
            // MSAA and ID passes retain the complete original proxy.
            if self.sample_count == 1 && !self.debug_ids && self.features.hair_hq {
                // A body can overlap the camera while the head is fully
                // behind it. Recheck on camera updates even on held poses.
                let planes = *self.cam_planes.lock().unwrap();
                for (head, d) in heads.iter_mut().zip(self.active_draws.lock().unwrap().iter()) {
                    *head = d.visible_head(planes.as_ref());
                }
            }
            strands.prepare_frame(queue, cam, key_dir, wind_xy_gust, t_mod, dt_sec, height, temporal, &insts, &bases, &sinsts, &heads);
        }
        // Camera, skin and velocity state are shared by strand and proxy grooms.
        self.portrait_passes.store(Self::PREPARED, Ordering::Relaxed);
    }

    /// Stage 1: GPU compute morph + skinning pass (`people_skin_morph.wgsl`), optionally
    /// fused with the per-hero hoisted 6-tap street ground-bounce pass (1 workgroup, <= 64
    /// threads), followed by GPU 3D strand hair skinning/sway & 256x256 DOM pass (`--strand-hair`).
    pub fn encode_morph(&self, enc: &mut wgpu::CommandEncoder) {
        self.encode_morph_and_ground_bounce(enc, None);
    }

    pub fn encode_morph_and_ground_bounce(&self, enc: &mut wgpu::CommandEncoder, look: Option<&LookGpu>) {
        let verts = self.active_verts.load(Ordering::Relaxed);
        let heroes = self.active_heroes.load(Ordering::Relaxed);
        if verts == 0 && (look.is_none() || heroes == 0) {
            return;
        }
        // (`--hero-bounce-light`) no last frame's light: where the cache pass does not run, the rig
        if let Some(light) = &self.bounce {
            enc.clear_buffer(&light.buffer, 0, None);
        }
        let bg = self.morph_bg.lock().unwrap();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("people-hero-morph"),
                timestamp_writes: None,
            });
            if verts > 0 {
                pass.set_pipeline(&self.pipes.morph_pipe);
                pass.set_bind_group(0, &*bg, &[]);
                pass.dispatch_workgroups(verts.div_ceil(64), 1, 1);
            }
            if let Some(look) = look {
                if heroes > 0 {
                    pass.set_pipeline(&self.pipes.gb_pipe);
                    pass.set_bind_group(0, &self.gb_bg, &[]);
                    look.bind_main_compute(&mut pass);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
        }
        if verts > 0 {
            if let Some(strands) = &self.strands {
                strands.encode_sim_and_dom(enc);
            }
            if let Some(shadow) = self.inset.as_ref().filter(|_| !crate::lab::leaves_out(crate::lab::part::HERO_INSET)) {
                shadow.encode(self, enc);
            }
            self.portrait_passes.fetch_or(Self::MORPH, Ordering::Relaxed);
        }
    }

    /// (`--hero-bounce-light`) read the radiance cache round the near people: after the cache's
    /// own update, before they are drawn.
    pub(crate) fn encode_bounce_light(
        &self, enc: &mut wgpu::CommandEncoder, scene: &crate::rt_scene::RtScene, cache: &crate::radiance_cache::RadianceCache,
        lookup: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) {
        if let Some(light) = self.bounce.as_ref().filter(|_| cache.lumen_radiance_cache_active()) {
            let people = self.active_heroes.load(Ordering::Relaxed);
            light.encode(&self.device, enc, (scene.bind_group_layout(), scene.bind_group()), cache.sample_bind_group_layout(), cache.sample_bind_group(), &self.dispatch_buf, &self.instances_buf, people, lookup);
        }
    }

    /// (`--hero-bounce-light`) the last count of the floor's share among the near people, 0..1.
    pub fn bounce_floor_share(&self) -> Option<f32> {
        self.bounce.as_ref().and_then(bounce_light::BounceLight::share)
    }

    /// Stage 1b (inside cascade 0 `agents-casters` pass): cast exact live morphed+skinned
    /// hero shadows so shadows on sidewalks and faces match the live pose & slope foot-IK 1:1.
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, shadow_view_bg: &wgpu::BindGroup, sloped: bool, view: usize) {
        let draws = self.active_draws.lock().unwrap();
        if draws.is_empty() {
            return;
        }
        let ibuf = self.hero_ibuf.lock().unwrap();
        pass.set_pipeline(if sloped { &self.pipes.shadow_pipe_sloped } else { &self.pipes.shadow_pipe });
        pass.set_bind_group(0, shadow_view_bg, &[(view * 256) as u32]);
        pass.set_vertex_buffer(0, self.skinned_vb.slice(..));
        pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
        // Cast solid live-posed head/body shadows (`skin_count` only).
        // Skip alpha-tested `hair_count` cards in this vertex-only (`fragment: None`) shadow pass
        // so transparent hair/eyelash/temple-tuft card margins never cast opaque rectangular dark
        // slashes onto temples, eyes, or layered ponytails!
        for d in draws.iter() {
            if d.split.skin_count > 0 {
                pass.draw_indexed(d.split.skin_first..d.split.skin_first + d.split.skin_count, d.dst_base, 0..1);
            }
        }
    }

    fn fur_shells_for(d: &ActiveHeroDraw, dist_sq: f32) -> u32 {
        // The measured skin preset has no fur shells or procedural fabric overlay.
        if d.split.portrait { return 0; }
        let wool_knit = d.cloth_kind == 1 || (!d.is_dna && d.cloth_kind == 3);
        if wool_knit {
            if dist_sq <= 4.2 * 4.2 {
                6
            } else if dist_sq <= 7.5 * 7.5 {
                3
            } else {
                0
            }
        } else if dist_sq <= 4.5 * 4.5 {
            6
        } else {
            0
        }
    }

    fn compute_ssss_screen_rect(
        draws: &[ActiveHeroDraw],
        cam_eye: Vec3,
        vp: Option<glam::Mat4>,
        aw: u32,
        ah: u32,
    ) -> Option<(u32, u32, u32, u32)> {
        let Some(vp) = vp else {
            return Some((0, 0, aw, ah));
        };
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any = false;
        let fw = aw as f32;
        let fh = ah as f32;
        for d in draws.iter() {
            if !Self::diffuses_skin(d, cam_eye) {
                continue;
            }
            any = true;
            let s = d.scale.max(0.25);
            let xs = [d.world_pos.x - 0.95 * s, d.world_pos.x + 0.95 * s];
            let ys = [d.world_pos.y - 1.15 * s, d.world_pos.y + 1.05 * s];
            let zs = [d.world_pos.z - 0.95 * s, d.world_pos.z + 0.95 * s];
            for &x in &xs {
                for &y in &ys {
                    for &z in &zs {
                        let clip = vp * glam::Vec4::new(x, y, z, 1.0);
                        if clip.w <= 0.05 {
                            return Some((0, 0, aw, ah));
                        }
                        let inv_w = 1.0 / clip.w;
                        let sx = (clip.x * inv_w * 0.5 + 0.5) * fw;
                        let sy = (0.5 - clip.y * inv_w * 0.5) * fh;
                        min_x = min_x.min(sx);
                        min_y = min_y.min(sy);
                        max_x = max_x.max(sx);
                        max_y = max_y.max(sy);
                    }
                }
            }
        }
        if !any || !min_x.is_finite() || !max_x.is_finite() {
            return None;
        }
        let rx0 = ((min_x - 32.0).floor().max(0.0) as u32) & !7u32;
        let ry0 = ((min_y - 32.0).floor().max(0.0) as u32) & !7u32;
        let rx1 = ((max_x + 32.0).ceil().min(fw).max(0.0) as u32).min(aw);
        let ry1 = ((max_y + 32.0).ceil().min(fh).max(0.0) as u32).min(ah);
        (rx0 < rx1 && ry0 < ry1).then_some((rx0, ry0, rx1, ry1))
    }

    /// Stage 2 (inside `city_pass`, right after crowd `draw_opaque`): draws LOD0 Hero
    /// Skin/Body, Opaque Eyes, Separate Cornea Shells, and 2-Pass Marschner Hair (Core + Fringe).
    pub fn draw_opaque(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        let draws = self.active_draws.lock().unwrap();
        if draws.is_empty() {
            return;
        }
        let cam_eye = *self.cam_eye.lock().unwrap();
        let post_after_ssss = self.sample_count == 1 && self.pipes.sss_mask_pipe.is_some() && self.needs_ssss_blur_locked(&draws, cam_eye);
        let cornea_max_sq = HERO_EYE_CORNEA_MAX_DIST_M * HERO_EYE_CORNEA_MAX_DIST_M;
        let fringe_max_sq = HERO_HAIR_FRINGE_MAX_DIST_M * HERO_HAIR_FRINGE_MAX_DIST_M;
        let micro_max_sq = HERO_HAIR_MICRO_MAX_DIST_M * HERO_HAIR_MICRO_MAX_DIST_M;

        let draw_bg = self.draw_bg.lock().unwrap();
        let ibuf = self.hero_ibuf.lock().unwrap();
        pass.set_bind_group(0, &*draw_bg, &[]);
        look.bind_main(pass);
        pass.set_vertex_buffer(0, self.skinned_vb.slice(..));
        pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);

        // 1. Hero Skin / Face / Lips / Teeth / Cloth
        pass.set_pipeline(&self.pipes.skin_pipe);
        for d in draws.iter() {
            if d.split.skin_count > 0 {
                pass.draw_indexed(d.split.skin_first..d.split.skin_first + d.split.skin_count, d.dst_base, 0..1);
            }
        }

        // 2. Photoreal Anatomical Eyes (Opaque Iris/Sclera -> Alpha-Blended Wet Cornea Shell <= 8 m)
        if let Some(eye_op) = &self.pipes.eye_opaque_pipe {
            let mut bound = false;
            for d in draws.iter() {
                if d.split.eye_opaque_count > 0 {
                    if !bound {
                        pass.set_pipeline(eye_op);
                        bound = true;
                    }
                    pass.draw_indexed(d.split.eye_opaque_first..d.split.eye_opaque_first + d.split.eye_opaque_count, d.dst_base, 0..1);
                }
            }
        }
        if !(post_after_ssss && self.pipes.eye_cornea_post_pipe.is_some())
            && let Some(eye_co) = &self.pipes.eye_cornea_pipe
        {
            let mut bound = false;
            for d in draws.iter() {
                if d.split.eye_cornea_count > 0 && d.world_pos.distance_squared(cam_eye) <= cornea_max_sq {
                    if !bound {
                        pass.set_pipeline(eye_co);
                        bound = true;
                    }
                    pass.draw_indexed(d.split.eye_cornea_first..d.split.eye_cornea_first + d.split.eye_cornea_count, d.dst_base, 0..1);
                }
            }
        }

        // 3. Physically-Based Marschner Hair: Pass 1 Opaque Core draws `hair_card` ONLY
        //    (scalp cards & micro-groom whiskers/brows/lashes/flyaways live in fringe only!).
        if let Some(hair_core) = &self.pipes.hair_core_pipe {
            let mut bound = false;
            for d in draws.iter() {
                if d.split.hair_card_count > 0 {
                    if !bound {
                        pass.set_pipeline(hair_core);
                        bound = true;
                    }
                    pass.draw_indexed(d.split.hair_card_first..d.split.hair_card_first + d.split.hair_card_count, d.dst_base, 0..1);
                }
            }
        }
        // 3b. True Metal GPU 3D Strand Hair Core Depth+Color Pass (`--strand-hair`)
        if let Some(strands) = &self.strands {
            strands.draw_core(pass, &*draw_bg, look, self.debug_ids);
            // Re-bind hero vertex/index buffers if subsequent card/fur passes follow
            pass.set_bind_group(0, &*draw_bg, &[]);
            pass.set_vertex_buffer(0, self.skinned_vb.slice(..));
            pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
        }
        if !(post_after_ssss && self.pipes.fur_post_pipe.is_some())
            && let Some(fur_pipe) = &self.pipes.fur_pipe
        {
            let mut bound = false;
            for d in draws.iter() {
                let shells = Self::fur_shells_for(d, d.world_pos.distance_squared(cam_eye));
                if d.split.skin_count > 0 && shells > 0 {
                    if !bound {
                        pass.set_pipeline(fur_pipe);
                        bound = true;
                    }
                    pass.draw_indexed(d.split.skin_first..d.split.skin_first + d.split.skin_count, d.dst_base, 0..shells);
                }
            }
        }
        if !(post_after_ssss && self.pipes.hair_fringe_post_pipe.is_some())
            && let Some(hair_fringe) = &self.pipes.hair_fringe_pipe
        {
            let mut bound = false;
            for d in draws.iter() {
                let d2 = d.world_pos.distance_squared(cam_eye);
                let draw_card = d.split.hair_card_count > 0 && (d2 <= fringe_max_sq || self.features.strand_hair);
                let draw_scalp = d.split.hair_scalp_count > 0 && d2 <= fringe_max_sq;
                let draw_micro = d.split.hair_micro_count > 0 && d2 <= micro_max_sq;
                if draw_card || draw_scalp || draw_micro {
                    if !bound {
                        pass.set_pipeline(hair_fringe);
                        bound = true;
                    }
                    if draw_card {
                        pass.draw_indexed(d.split.hair_card_first..d.split.hair_card_first + d.split.hair_card_count, d.dst_base, 0..1);
                    }
                    if draw_scalp {
                        pass.draw_indexed(d.split.hair_scalp_first..d.split.hair_scalp_first + d.split.hair_scalp_count, d.dst_base, 0..1);
                    }
                    if draw_micro {
                        pass.draw_indexed(d.split.hair_micro_first..d.split.hair_micro_first + d.split.hair_micro_count, d.dst_base, 0..1);
                    }
                }
            }
        }
        if !(post_after_ssss && self.pipes.hair_fringe_post_pipe.is_some())
            && let Some(strands) = &self.strands
        {
            strands.draw_fringe(pass, &*draw_bg, look, self.debug_ids);
        }
        self.portrait_passes.fetch_or(Self::OPAQUE, Ordering::Relaxed);
    }

    pub(crate) fn has_resolved_scalp(&self) -> bool {
        self.strands.as_ref().is_some_and(|s| s.measured_slot().is_some())
    }

    /// (`--strand-record-early`) Records the scalp's fragments against the opaque scene in
    /// `depth`, for `draw_resolved_scalp` later in this frame.
    pub(crate) fn record_resolved_scalp(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, depth: &wgpu::TextureView) {
        if let Some(strands) = self.strands.as_ref().filter(|_| !crate::lab::leaves_out(crate::lab::part::HAIR_SCALP)) {
            strands.record_stacks(enc, &self.frame_buf, look, depth);
        }
    }

    /// Native-resolution, depth-tested coverage over the composited sky.
    /// The colour target is separate from temporal history. Depth remains
    /// read-only, so strands blend without occluding one another.
    pub(crate) fn draw_resolved_scalp(
        &self, enc: &mut wgpu::CommandEncoder, look: &LookGpu,
        color: &wgpu::TextureView, depth: &wgpu::TextureView,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
        receipt: Option<&mut crate::city_probe::scalp::Record>,
    ) {
        let Some(strands) = &self.strands else { return };
        if receipt.is_none() && crate::lab::leaves_out(crate::lab::part::HAIR_SCALP) {
            return;
        }
        if receipt.is_none()
            && strands.draw_stacks(enc, &self.draw_bg.lock().unwrap(), &self.frame_buf, look, color, depth, timestamp_writes.clone())
        {
            self.portrait_passes.fetch_or(Self::SCALP, Ordering::Relaxed);
            return;
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("measured scalp coverage"),
            timestamp_writes,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth, depth_ops: None, stencil_ops: None,
            }),
            ..Default::default()
        });
        let private = receipt.as_ref().is_some_and(|r| r.private);
        strands.draw_resolved(&mut pass, &self.draw_bg.lock().unwrap(), look, receipt);
        if !private {
            self.portrait_passes.fetch_or(Self::SCALP, Ordering::Relaxed);
        }
    }

    /// Inside the `sky-velocity` pass (`Rg16Float`, read-only city depth): emit exact screen-space
    /// `(cur_uv - prev_uv)` motion vectors for active LOD0 hero solid/depth-writing ranges
    /// (`skin`, `eye_opaque`, and solid `hair_card`; skips alpha-blended fringe/cornea/micro-groom
    /// and hidden Unified DNA hair-card proxies `< 14.5 m` when `--strand-hair` is active).
    pub fn draw_velocity(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        let Some(vel) = &self.velocity else { return };
        let draws = self.active_draws.lock().unwrap();
        if draws.is_empty() {
            return;
        }
        let cam_eye = *self.cam_eye.lock().unwrap();
        let vel_bg = vel.bg.lock().unwrap();
        let ibuf = self.hero_ibuf.lock().unwrap();
        let Some(vel_pipe) = &self.pipes.vel_pipe else { return };
        pass.set_pipeline(vel_pipe);
        pass.set_bind_group(0, &*vel_bg, &[]);
        look.bind_main(pass);
        pass.set_vertex_buffer(0, self.skinned_vb.slice(..));
        pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
        let dna_card_min_sq = 14.5_f32 * 14.5_f32;
        let measured = self.strands.as_ref().and_then(|s| s.measured_slot());
        for (slot, d) in draws.iter().enumerate() {
            if d.split.skin_count > 0 {
                pass.draw_indexed(d.split.skin_first..d.split.skin_first + d.split.skin_count, d.dst_base, 0..1);
            }
            if self.pipes.eye_opaque_pipe.is_some() && d.split.eye_opaque_count > 0 {
                pass.draw_indexed(d.split.eye_opaque_first..d.split.eye_opaque_first + d.split.eye_opaque_count, d.dst_base, 0..1);
            }
            if self.pipes.hair_core_pipe.is_some()
                && d.split.hair_card_count > 0
                && (self.features.people_portrait || measured != Some(slot as u32))
                && !(d.is_dna && self.features.strand_hair && d.world_pos.distance_squared(cam_eye) < dna_card_min_sq)
            {
                pass.draw_indexed(d.split.hair_card_first..d.split.hair_card_first + d.split.hair_card_count, d.dst_base, 0..1);
            }
        }
    }

    /// The subsurface pass's mask, specular and temporary targets at `hdr`'s size (made once, and
    /// again on a resize).
    fn ensure_ssss_targets(&self, w: u32, h: u32) {
        let Some(v_bgl) = &self.ssss_v_bgl else { return };
        let mut t_guard = self.ssss_targets.lock().unwrap();
        // Lazily create or resize SSSS mask, unblurred specular MRT & temp targets to match `hdr`.
        let rebuild = t_guard.as_ref().is_none_or(|t| t.size != (w, h) || t.sample_count != self.sample_count);
        if rebuild {
            let d = &self.device;
            let make_rt = |label: &str, samples: u32, usage: wgpu::TextureUsages| {
                d.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage,
                    view_formats: &[],
                })
            };
            let mask_tex = make_rt("hero-sss-mask-tex", 1, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
            let mask_view = mask_tex.create_view(&Default::default());
            let mask_msaa_view = (self.sample_count > 1).then(|| make_rt("hero-sss-mask-msaa", self.sample_count, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default()));
            let spec_tex = make_rt("hero-sss-spec-tex", 1, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
            let spec_view = spec_tex.create_view(&Default::default());
            let spec_msaa_view = (self.sample_count > 1).then(|| make_rt("hero-sss-spec-msaa", self.sample_count, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default()));
            let temp_tex = make_rt("hero-sss-temp-tex", 1, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING);
            let temp_view = temp_tex.create_view(&Default::default());
            let v_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hero-ssss-v-bg"),
                layout: v_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.ssss_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&temp_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&mask_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&spec_view) },
                ],
            });
            *t_guard = Some(SsssTargets {
                size: (w, h),
                sample_count: self.sample_count,
                mask_tex,
                mask_view,
                mask_msaa_view,
                spec_tex,
                spec_view,
                spec_msaa_view,
                temp_tex,
                temp_view,
                h_bg_hdr_ptr: None,
                h_bg: None,
                v_bg,
            });
        }
    }

    /// Stage 3 (after `city_pass`, before AO/bloom/post): Jimenez 2-Pass Separable
    /// Subsurface Scattering (`hero-sss-mask` -> tile-culled `ssss_h_cs` -> `ssss_v_fs` into `hdr`).
    pub fn encode_ssss(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView) {
        let ht = hdr.texture();
        self.encode_ssss_active(enc, look, hdr, depth, (ht.width(), ht.height()));
    }

    /// DRS-aware variant: keeps internal SSSS targets allocated at `hdr`'s full dimensions (zero
    /// reallocation) while restricting viewport, scissor, `SsssParams.screen`, and compute dispatch
    /// to `(0..active_size.0, 0..active_size.1)`.
    pub fn encode_ssss_active(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, active_size: (u32, u32)) {
        if !self.features.sss || crate::lab::leaves_out(crate::lab::part::HERO_SSS) {
            return;
        }
        let (Some(mask_pipe), Some(h_bgl), Some(_), Some(h_pipe), Some(v_pipe)) =
            (&self.pipes.sss_mask_pipe, &self.ssss_h_bgl, &self.ssss_v_bgl, &self.pipes.ssss_h_pipe, &self.pipes.ssss_v_pipe)
        else {
            return;
        };
        if hdr.texture().sample_count() != 1 || depth.texture().sample_count() != self.sample_count {
            return;
        }
        let w = hdr.texture().width();
        let h = hdr.texture().height();
        if w == 0 || h == 0 {
            return;
        }
        let aw = active_size.0.clamp(1, w);
        let ah = active_size.1.clamp(1, h);
        // The targets are made on the first frame, hero or not: made when the first hero came
        // into view, they hitched that frame.
        self.ensure_ssss_targets(w, h);
        let draws = self.active_draws.lock().unwrap();
        if draws.is_empty() {
            return;
        }
        let cam_eye = *self.cam_eye.lock().unwrap();
        let blur = self.needs_ssss_blur_locked(&draws, cam_eye);

        // When no hero is within `HERO_SSS_REACH_M`, cornea/fringe/fur already rendered inline
        // inside `city_pass` (`draw_opaque`), so skip both SSSS and `fur-and-fringe-post` completely!
        if !blur {
            return;
        }

        let cam_vp = look.current_camera().map(|(vp, ..)| vp);
        if let Some((rx0, ry0, rx1, ry1)) = Self::compute_ssss_screen_rect(&draws, cam_eye, cam_vp, aw, ah) {
            // Compute yaw/pitch-invariant projection focal length in pixels from active camera
            // (row 0 / row 1 upper-3x3 norms of `P * V` equal `|P[0][0]|` and `|P[1][1]|`).
            let (focal_x, focal_y) = if let Some(vp) = cam_vp {
                let fx = glam::Vec3::new(vp.x_axis.x, vp.y_axis.x, vp.z_axis.x).length().max(0.2) * (aw as f32) * 0.5;
                let fy = glam::Vec3::new(vp.x_axis.y, vp.y_axis.y, vp.z_axis.y).length().max(0.2) * (ah as f32) * 0.5;
                (fx, fy)
            } else {
                let fy = (ah as f32) * 0.866_025_4;
                (fy, fy)
            };
            let params = SsssParams {
                screen: [aw as f32, ah as f32, 1.0 / aw as f32, 1.0 / ah as f32],
                proj: [focal_x, focal_y, 0.0044, 16.0],
                bilateral: [0.009, 5.5, 0.25, 1.0],
                rect: [rx0 as f32, ry0 as f32, rx1 as f32, ry1 as f32],
            };
            self.queue.write_buffer(&self.ssss_params_buf, 0, bytemuck::bytes_of(&params));

            let mut t_guard = self.ssss_targets.lock().unwrap();
            let Some(targets) = t_guard.as_mut() else { return };
            let hdr_tex = hdr.texture();
            if targets.h_bg_hdr_ptr.as_ref() != Some(hdr_tex) {
                let h_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hero-ssss-h-bg"),
                    layout: h_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.ssss_params_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hdr) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&targets.mask_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.temp_view) },
                    ],
                });
                targets.h_bg_hdr_ptr = Some(hdr_tex.clone());
                targets.h_bg = Some(h_bg);
            }

            let rw = rx1 - rx0;
            let rh = ry1 - ry0;

            // Pass 0 (2-RT MRT): Render skin mask (strength, z_view, oct_n) + unblurred 2-octave pore specular + peach-fuzz
            // STRICTLY for heroes within `HERO_SSS_REACH_M`, scissored to their screen bounding rect.
            {
                let draw_bg = self.draw_bg.lock().unwrap();
                let ibuf = self.hero_ibuf.lock().unwrap();
                let (mask_att_view, mask_att_resolve) = match &targets.mask_msaa_view {
                    Some(msaa) => (msaa, Some(&targets.mask_view)),
                    None => (&targets.mask_view, None),
                };
                let (spec_att_view, spec_att_resolve) = match &targets.spec_msaa_view {
                    Some(msaa) => (msaa, Some(&targets.spec_view)),
                    None => (&targets.spec_view, None),
                };
                let sample = self.skin_sample.get()
                    .and_then(|pending| pending.lock().unwrap().take())
                    .filter(|sample| sample.matches(&draws, self.portrait_passes.load(Ordering::Relaxed)));
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(crate::small_tiles::label("people-hero-sss-mask")),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: mask_att_view,
                            depth_slice: None,
                            resolve_target: mask_att_resolve,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: spec_att_view,
                            depth_slice: None,
                            resolve_target: spec_att_resolve,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: sample.as_ref().map(PortraitSkinSample::query),
                    multiview_mask: None,
                });
                if (aw, ah) != (w, h) {
                    pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                }
                pass.set_scissor_rect(rx0, ry0, rw, rh);
                pass.set_pipeline(mask_pipe);
                pass.set_bind_group(0, &*draw_bg, &[]);
                look.bind_main(&mut pass);
                pass.set_vertex_buffer(0, self.skinned_vb.slice(..));
                pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                for (slot, d) in draws.iter().enumerate() {
                    if Self::diffuses_skin(d, cam_eye) {
                        let measured = sample.as_ref().is_some_and(|s| s.begin(slot, &mut pass));
                        for [start, end] in d.split.sss_spans {
                            if start < end {
                                pass.draw_indexed(start..end, d.dst_base, 0..1);
                            }
                        }
                        if measured { pass.end_occlusion_query(); }
                    }
                }
            }

            self.portrait_passes.fetch_or(Self::SKIN_MASK, Ordering::Relaxed);

            // Pass 1: Tile-culled Horizontal Bilateral SSSS Compute (`hdr` -> `sss_temp`), bounded to hero screen rect.
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("people-hero-ssss-h"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(h_pipe);
                pass.set_bind_group(0, targets.h_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
            }

            // Pass 2: Vertical Bilateral SSSS Render Pass directly back into `hdr` (bounded quad + scissor).
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("people-hero-ssss-v"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: hdr,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if (aw, ah) != (w, h) {
                    pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                }
                pass.set_scissor_rect(rx0, ry0, rw, rh);
                pass.set_pipeline(v_pipe);
                pass.set_bind_group(0, &targets.v_bg, &[]);
                pass.draw(0..6, 0..1);
            }
        }

        // Pass 3 (1x TAA + SSSS): Composite CPU-gated volumetric peach-fuzz/wool, 3D wet tear meniscus / cornea
        // (`<= 8 m`), and smooth alpha-blended hair fringe / scalp cards (`<= 12 m`) / 3D micro-groom (`<= 7.2 m`)
        // directly over finished SSSS+spec skin (depth-tested GreaterEqual, no depth write).
        let cornea_max_sq = HERO_EYE_CORNEA_MAX_DIST_M * HERO_EYE_CORNEA_MAX_DIST_M;
        let fringe_max_sq = HERO_HAIR_FRINGE_MAX_DIST_M * HERO_HAIR_FRINGE_MAX_DIST_M;
        let micro_max_sq = HERO_HAIR_MICRO_MAX_DIST_M * HERO_HAIR_MICRO_MAX_DIST_M;

        let draw_fur = self.pipes.fur_post_pipe.is_some()
            && draws.iter().any(|d| d.split.skin_count > 0 && Self::fur_shells_for(d, d.world_pos.distance_squared(cam_eye)) > 0);
        let draw_cornea = self.pipes.eye_cornea_post_pipe.is_some()
            && draws.iter().any(|d| d.split.eye_cornea_count > 0 && d.world_pos.distance_squared(cam_eye) <= cornea_max_sq);
        let draw_fringe = self.pipes.hair_fringe_post_pipe.is_some()
            && draws.iter().any(|d| {
                let d2 = d.world_pos.distance_squared(cam_eye);
                (d.split.hair_card_count > 0 && (d2 <= fringe_max_sq || self.features.strand_hair))
                    || (d.split.hair_scalp_count > 0 && d2 <= fringe_max_sq)
                    || (d.split.hair_micro_count > 0 && d2 <= micro_max_sq)
            });
        let draw_strands = self.strands.as_ref().is_some_and(|s| s.has_active_strands());
        if draw_fur || draw_cornea || draw_fringe || draw_strands {
            let draw_bg = self.draw_bg.lock().unwrap();
            let ibuf = self.hero_ibuf.lock().unwrap();
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(crate::small_tiles::label("people-hero-fur-and-fringe-post")),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if (aw, ah) != (w, h) {
                pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, aw, ah);
            }
            pass.set_bind_group(0, &*draw_bg, &[]);
            look.bind_main(&mut pass);
            pass.set_vertex_buffer(0, self.skinned_vb.slice(..));
            pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
            if draw_fur && let Some(fur_post) = &self.pipes.fur_post_pipe {
                pass.set_pipeline(fur_post);
                for d in draws.iter() {
                    let shells = Self::fur_shells_for(d, d.world_pos.distance_squared(cam_eye));
                    if d.split.skin_count > 0 && shells > 0 {
                        pass.draw_indexed(d.split.skin_first..d.split.skin_first + d.split.skin_count, d.dst_base, 0..shells);
                    }
                }
            }
            if draw_cornea && let Some(cornea_post) = &self.pipes.eye_cornea_post_pipe {
                pass.set_pipeline(cornea_post);
                for d in draws.iter() {
                    if d.split.eye_cornea_count > 0 && d.world_pos.distance_squared(cam_eye) <= cornea_max_sq {
                        pass.draw_indexed(d.split.eye_cornea_first..d.split.eye_cornea_first + d.split.eye_cornea_count, d.dst_base, 0..1);
                    }
                }
            }
            if draw_fringe && let Some(fringe_post) = &self.pipes.hair_fringe_post_pipe {
                pass.set_pipeline(fringe_post);
                for d in draws.iter() {
                    let d2 = d.world_pos.distance_squared(cam_eye);
                    if d.split.hair_card_count > 0 && (d2 <= fringe_max_sq || self.features.strand_hair) {
                        pass.draw_indexed(d.split.hair_card_first..d.split.hair_card_first + d.split.hair_card_count, d.dst_base, 0..1);
                    }
                    if d.split.hair_scalp_count > 0 && d2 <= fringe_max_sq {
                        pass.draw_indexed(d.split.hair_scalp_first..d.split.hair_scalp_first + d.split.hair_scalp_count, d.dst_base, 0..1);
                    }
                    if d.split.hair_micro_count > 0 && d2 <= micro_max_sq {
                        pass.draw_indexed(d.split.hair_micro_first..d.split.hair_micro_first + d.split.hair_micro_count, d.dst_base, 0..1);
                    }
                }
            }
            if draw_strands && let Some(strands) = &self.strands {
                strands.draw_fringe(&mut pass, &*draw_bg, look, false);
            }
        }
    }
}

#[cfg(test)]
mod portrait_tests {
    use super::*;

    #[test]
    fn portrait_evidence_follows_the_uploaded_bones_and_compacted_weights() {
        use eo_agents::pose_pool::{J_L_HAND, LIVE_POSE_JOINTS};
        let mut inst = HeroInstanceData::default();
        inst.rig_info = [2, LIVE_POSE_JOINTS as u32, 0, HERO_IFLAG_MORPHS];
        let mut state = PrevHeroState {
            cur_instances: vec![HeroInstanceData::default(), inst],
            cur_live_bones: vec![[0.0; 4]; (2 * HERO_MAX_JOINTS + LIVE_POSE_JOINTS) * 3],
            cur_morph_weights: vec![0.0; 2 * HERO_MORPH_WEIGHTS],
            ..Default::default()
        };
        let start = 2 * HERO_MAX_JOINTS * 3;
        for rows in state.cur_live_bones[start..].chunks_exact_mut(3) {
            for i in 0..3 {
                rows[i][i] = 1.0;
            }
        }
        let a = state.portrait_pose(1, &inst).unwrap();
        state.cur_live_bones[0][0] = 1.;
        assert_eq!(a, state.portrait_pose(1, &inst).unwrap());
        let hand = start + J_L_HAND * 3;
        state.cur_live_bones[hand] = [0., -1., 0., 0.];
        state.cur_live_bones[hand + 1] = [1., 0., 0., 0.];
        let walking = state.portrait_pose(1, &inst).unwrap();
        assert_eq!(walking["hand_relative"][0][0][1], -1.0);
        assert_eq!(walking["hand_skin_rows"][0], serde_json::json!(&state.cur_live_bones[hand..hand+3]));
        let right = start + eo_agents::pose_pool::J_R_HAND * 3;
        assert_eq!(walking["hand_skin_rows"][1], serde_json::json!(&state.cur_live_bones[right..right+3]));
        state.cur_live_bones[hand][1] = 1.0;
        state.cur_live_bones[hand + 1][0] = -1.0;
        let reverse = state.portrait_pose(1, &inst).unwrap();
        assert_ne!(walking["hand_relative"], reverse["hand_relative"]);
        assert_ne!(walking["hand_skin_rows"], reverse["hand_skin_rows"]);
        state.cur_live_bones[hand][1] = -1.0;
        state.cur_live_bones[hand + 1][0] = 1.0;
        assert_ne!(walking["bone_sha256"], a["bone_sha256"]);
        assert_eq!(walking["morph_sha256"], a["morph_sha256"]);
        // An unrelated visible citizen and the row padding cannot animate this face.
        state.cur_morph_weights[17] = 0.4;
        state.cur_morph_weights[HERO_MORPH_WEIGHTS + eo_agents::HERO_MORPH_COUNT] = 0.6;
        assert_eq!(state.portrait_pose(1, &inst).unwrap(), walking);
        state.cur_morph_weights[HERO_MORPH_WEIGHTS + 17] = 0.5;
        let blink = state.portrait_pose(1, &inst).unwrap();
        assert_ne!(walking["morph_sha256"], blink["morph_sha256"]);
        assert_eq!(walking["bone_sha256"], blink["bone_sha256"]);
        assert_eq!(walking["foot_relative"], blink["foot_relative"]);

        use eo_agents::morphs::{AK_EYE_BLINK_L, AK_EYE_BLINK_R};
        state.cur_morph_weights[AK_EYE_BLINK_L] = 1.0;
        state.cur_morph_weights[HERO_MORPH_WEIGHTS + AK_EYE_BLINK_L] = 0.25;
        state.cur_morph_weights[HERO_MORPH_WEIGHTS + AK_EYE_BLINK_R] = 0.75;
        let lids = state.portrait_pose(1, &inst).unwrap();
        assert_eq!(lids["blink_lr"], serde_json::json!([0.25, 0.75]));
        assert_ne!(lids["morph_sha256"], blink["morph_sha256"]);
        let mut disabled = inst;
        disabled.rig_info[3] &= !HERO_IFLAG_MORPHS;
        state.cur_instances[1] = disabled;
        let off = state.portrait_pose(1, &disabled).unwrap();
        assert!(off["morph_sha256"].is_null() && off["blink_lr"].is_null());
        state.cur_instances[1] = inst;

        for rows in state.cur_live_bones[start..].chunks_exact_mut(3) {
            let x = rows[0];
            rows[0] = rows[1].map(|v| -v);
            rows[1] = x;
            rows[1][3] += 12.;
            rows[0][3] -= 4.;
        }
        let rebased = state.portrait_pose(1, &inst).unwrap();
        assert_eq!(walking["hand_relative"], rebased["hand_relative"]);
        assert_eq!(walking["foot_relative"], rebased["foot_relative"]);
        assert_ne!(walking["bone_sha256"], rebased["bone_sha256"]);

        let mut other = inst;
        other.mesh_slice[3] = 7;
        assert!(state.portrait_pose(1, &other).is_none());
        assert!(state.portrait_pose(2, &inst).is_none());
        state.cur_morph_weights[HERO_MORPH_WEIGHTS + 17] = f32::NAN;
        assert!(state.portrait_pose(1, &inst).is_none());
        state.cur_morph_weights[HERO_MORPH_WEIGHTS + 17] = 0.0;
        state.cur_live_bones[hand][0] = f32::NAN;
        assert!(state.portrait_pose(1, &inst).is_none());
        state.cur_live_bones[hand][0] = 0.;
        state.cur_live_bones.pop();
        assert!(state.portrait_pose(1, &inst).is_none());
    }

    /// (`--struck-joints`) Someone whom a car knocked down is drawn from their live pose before
    /// anyone nearer; with nobody struck the nearest few are, as before.
    #[test]
    fn a_struck_person_is_drawn_live_before_anyone_nearer() {
        let at = |z: f32, struck: bool| HeroInstanceData {
            pos_scale: [0.0, 0.0, z, 1.0],
            rig_info: [0, 0, 0, if struck { eo_agents::HERO_FLAG_STRUCK } else { 0 }],
            ..Default::default()
        };
        let eye = Vec3::new(0.0, 1.6, 0.0);
        let pick = |people: &[HeroInstanceData]| PeopleHeroGpu::select(people, eye, None, 16.0, 2);
        assert_eq!(pick(&[at(9.0, false), at(3.0, false), at(5.0, false), at(20.0, false)]), 0b0110);
        assert_eq!(pick(&[at(9.0, true), at(3.0, false), at(5.0, false), at(20.0, false)]), 0b0011);
        assert_eq!(pick(&[at(9.0, true), at(3.0, false), at(5.0, false), at(30.0, true)]), 0b1001);
        assert_eq!(pick(&[at(9.0, false), at(60.0, true)]), 0b01, "not from any distance");
    }

    #[test]
    fn portrait_never_claims_a_partial_head_in_live_pose_only_mode() {
        let pose = HeroPeopleFeatures { live_pose: true, ..HeroPeopleFeatures::NONE };
        let actor = MeshSplit { portrait: true, ..Default::default() };
        assert!(!pose.can_claim(&actor));
        let draw = ActiveHeroDraw { split: actor, ..Default::default() };
        assert_eq!(PeopleHeroGpu::fur_shells_for(&draw, 1.), 0);
        assert!(PeopleHeroGpu::fur_shells_for(&ActiveHeroDraw::default(), 1.) > 0);
        assert!(pose.can_claim(&MeshSplit::default()));
        assert!(HeroPeopleFeatures { hd_head: true, ..pose }.can_claim(&actor));
        assert!(HeroPeopleFeatures { hero_cast: true, ..pose }.can_claim(&actor));
        assert!(HeroPeopleFeatures { hair_hq: true, ..pose }.can_claim(&actor));
        assert!(!HeroPeopleFeatures { live_pose: false, ..HeroPeopleFeatures::ALL }.can_claim(&actor));
    }

    #[test]
    fn portrait_attributes_keep_mesh_indices_when_trimming_unrelated_models() {
        let extra: Vec<_> = (0..30)
            .map(|i| HeroVertexExtra { attrs: [i, 0, 0, 0], ..Default::default() })
            .collect();
        let splits = [(5, 3), (12, 7), (15, 2), (25, 0)]
            .map(|(base_vertex, vert_count)| {
                (base_vertex, MeshSplit { base_vertex, vert_count, ..Default::default() })
            })
            .into_iter()
            .collect::<HashMap<_, _>>();
        let (first, body) = person_attributes(&extra, &splits, true);
        assert_eq!((first, body.len()), (5, 14));
        for len in [0, 3, 5, 7, 10, 16, 30] {
            for enabled in [false, true] {
                let src = &extra[..len];
                let (base, packed) = person_attributes(src, &splits, enabled);
                assert_eq!(base == HERO_NO_INDEX, packed.is_empty());
                for split in splits.values() {
                    for i in split.base_vertex..split.base_vertex + split.vert_count {
                        let mapped = i.checked_sub(base).and_then(|j| packed.get(j as usize));
                        assert_eq!(mapped.map(|v| v.attrs), src.get(i as usize).map(|v| v.attrs));
                    }
                }
            }
        }
        assert_eq!(person_attributes(&extra, &HashMap::new(), true).0, HERO_NO_INDEX);
    }

    #[test]
    fn portrait_sss_spans_keep_mixed_surfaces_and_ambiguous_body_pages() {
        let mut lib = Library::default();
        lib.materials.push(eo_agents::AgentMaterial {
            flags: eo_agents::M_ATLAS | (HERO_ROLE_CLOTH << HERO_M_ROLE_SHIFT),
            ..Default::default()
        });
        // A nonzero vertex base and index offset mimic a compacted slot.
        lib.vertices.push(Default::default());
        lib.hero_extra.push(Default::default());
        for (role, attrs) in [
            (HERO_ROLE_TEETH, 0x58),
            (HERO_ROLE_CLOTH, 0x11),
            (HERO_ROLE_FACE_SKIN, 0x58),
            (HERO_ROLE_GEAR, 0),
            (HERO_ROLE_BODY_SKIN, 0x52),
            (HERO_ROLE_CLOTH, 0x59),
            (HERO_ROLE_CLOTH, 0x09),
        ] {
            for _ in 0..3 {
                lib.vertices.push(eo_agents::AgentVertex {
                    tag: eo_agents::tag_with_role(0, 0, role),
                    ..Default::default()
                });
                lib.hero_extra.push(HeroVertexExtra { attrs: [0, 0, 0, attrs], ..Default::default() });
            }
        }
        let skin: Vec<u32> = (0..21).collect();
        let spans = |lib: &Library| portrait_sss_spans(lib, &lib.hero_extra, 1, 9, &skin);
        assert_eq!(spans(&lib), [[12, 15], [21, 24]]);
        // Without a collection material the body alpha can promote cloth.
        lib.materials[0].flags = eo_agents::M_ATLAS;
        assert_eq!(spans(&lib), [[12, 15], [21, 27]]);
        // The last corner of a shoe can still carry a lip or unknown tag.
        lib.hero_extra[21].attrs[3] = 0x13;
        assert_eq!(spans(&lib), [[12, 15], [21, 30]]);
        lib.hero_extra[21].attrs[3] = 0;
        lib.vertices[21].tag = 0;
        assert_eq!(spans(&lib), [[12, 15], [21, 30]]);
        // A missing extension still uses the vertex tag. An all-teeth
        // range and an unclassified range must have opposite outcomes.
        assert_eq!(portrait_sss_spans(&lib, &[], 1, 9, &skin[..3]), [[9, 9], [0, 0]]);
        assert_eq!(portrait_sss_spans(&lib, &[], 1, 9, &skin[18..]), [[9, 12], [0, 0]]);
    }

    #[test]
    fn portrait_controls_apply_only_to_the_loaded_mesh() {
        let off = HeroPeopleFeatures { morphs: false, ..HeroPeopleFeatures::ALL };
        let actor = MeshSplit { portrait: true, ..Default::default() };
        let mut inst = HeroInstanceData::default();
        inst.rig_info = [0, 55, 0, HERO_IFLAG_MORPHS | HERO_IFLAG_HD_HEAD];
        inst.eye_target[3] = 1.;
        inst.physiology = [0.1, 0.3, 0.5, 0.6];
        let mut row = [0.5; HERO_MORPH_WEIGHTS];
        off.apply_actor_controls(&MeshSplit::default(), &mut inst, &mut row);
        HeroPeopleFeatures::ALL.apply_actor_controls(&actor, &mut inst, &mut row);
        assert_eq!(row, [0.5; HERO_MORPH_WEIGHTS]);
        assert_eq!(inst.eye_target[3], 1.);
        off.apply_actor_controls(&actor, &mut inst, &mut row);
        assert_eq!(row, [0.; HERO_MORPH_WEIGHTS]);
        assert_eq!(inst.eye_target[3], 0.);
        assert_eq!(inst.physiology, [0.1, 0.3, 0., 0.]);
        assert_eq!(inst.rig_info, [0, 55, 0, HERO_IFLAG_HD_HEAD]);
        let mut prev = inst;
        prev.mesh_slice = [227, 100, 0, 17];
        inst.mesh_slice = [227, 100, 0, 3];
        let matched = |base| match_hero_prev_instances(&[inst], &[prev], 1., base)[0].prev_rig[3];
        assert_eq!(matched(None), 0);
        assert_eq!(matched(Some(227)), 1);
        assert_eq!(matched(Some(999)), 0);
    }

    #[test]
    fn portrait_paired_lids_follow_a_smile_only_where_the_rig_needs_it() {
        use eo_agents::morphs::{AK_EYE_BLINK_L, AK_EYE_BLINK_R, AK_EYE_WIDE_L, AK_MOUTH_SMILE_L};
        let actor = MeshSplit { portrait: true, speech_rig: true, head_tile: Some(0), ..Default::default() };
        let pose = |layers, blink, wide| {
            let mut inst = HeroInstanceData::default();
            inst.rig_info[2] = layers;
            inst.eye_target[3] = blink;
            let mut row = [0.; HERO_MORPH_WEIGHTS];
            row[AK_MOUTH_SMILE_L] = 0.8;
            row[AK_EYE_BLINK_L] = blink;
            row[AK_EYE_WIDE_L] = wide;
            HeroPeopleFeatures::ALL.apply_actor_controls(&actor, &mut inst, &mut row);
            assert_eq!(row[AK_EYE_BLINK_R], 0.);
            assert_eq!(inst.eye_target[3], row[AK_EYE_BLINK_L]);
            row[AK_EYE_BLINK_L]
        };
        let paired = 0x0001_0002;
        assert!((0.05..0.15).contains(&pose(paired, 0., 0.)));
        assert_eq!(pose(paired, 0., 1.), 0.);
        assert_eq!(pose(paired, 0.26, 0.), 0.26);
        assert_eq!(pose(paired, 1., 0.), 1.);
        assert_eq!(pose(2, 0., 0.), 0.);
        assert_eq!(pose(u32::MAX, 0., 0.), 0.);
    }

    #[test]
    fn portrait_velocity_follows_each_registered_mesh_across_a_feed_reorder() {
        let instance = |base, slot| HeroInstanceData {
            mesh_slice: [base, 58, 0, slot],
            ..Default::default()
        };
        let previous = [instance(707, 0), instance(811, 1), instance(929, 2)];
        let current = [instance(811, 0), instance(929, 1), instance(707, 2)];
        let matched = match_hero_prev_instances(&current, &previous, 1., [707, 811]);
        assert_eq!(matched[0].prev_rig[1], 1);
        assert_eq!(matched[2].prev_rig[1], 0);
        assert_eq!(matched.iter().map(|m| m.prev_rig[3]).collect::<Vec<_>>(), [1, 0, 1]);
    }

    #[test]
    fn pack_hero_realism_preserves_existing_flags_and_roundtrips_channels() {
        let mut inst = HeroInstanceData::default();
        let base_flags = HERO_IFLAG_MORPHS
            | HERO_IFLAG_HD_HEAD
            | HERO_IFLAG_IS_MALE
            | (3u32 << HERO_CLOTH_KIND_SHIFT)
            | (2u32 << HERO_AGE_SHIFT)
            | HERO_IFLAG_HUMAN_DNA
            | (0xa5u32 << HERO_IFLAG_MELANIN_SHIFT);
        inst.rig_info[3] = base_flags;
        inst.hair_dynamics = [0.1, -0.05, 0.02, 0.4];

        pack_hero_realism(&mut inst, 0.8, true, Some(0.15));
        assert_eq!(
            inst.rig_info[3] & !(HERO_IFLAG_SWEAT_MASK | HERO_IFLAG_SHELTERED | HERO_IFLAG_EXPLICIT_WETNESS),
            base_flags,
            "existing HeroInstanceData flag bits and melanin must remain untouched"
        );
        let q_sweat = (inst.rig_info[3] >> HERO_IFLAG_SWEAT_SHIFT) & 0xf;
        assert_eq!(q_sweat, 12);
        assert_ne!(inst.rig_info[3] & HERO_IFLAG_SHELTERED, 0);
        assert_ne!(inst.rig_info[3] & HERO_IFLAG_EXPLICIT_WETNESS, 0);
        assert!((inst.hair_dynamics[3] - 0.15).abs() < 1e-6);
        assert_eq!(&inst.hair_dynamics[..3], &[0.1, -0.05, 0.02]);

        // Clearing shelter & explicit wetness keeps hair_dynamics[3] untouched when rain_wetness is None.
        pack_hero_realism(&mut inst, 0.0, false, None);
        assert_eq!((inst.rig_info[3] >> HERO_IFLAG_SWEAT_SHIFT) & 0xf, 0);
        assert_eq!(inst.rig_info[3] & (HERO_IFLAG_SHELTERED | HERO_IFLAG_EXPLICIT_WETNESS), 0);
        assert_eq!(inst.rig_info[3], base_flags);
    }

    #[test]
    fn pack_hero_realism_ext_and_mouth_open_roundtrip_and_preserve_layout() {
        assert_eq!(std::mem::size_of::<HeroInstanceData>(), 128);
        let mut inst = HeroInstanceData::default();
        let base_flags = HERO_IFLAG_MORPHS | HERO_IFLAG_HUMAN_DNA | (0x90u32 << HERO_IFLAG_MELANIN_SHIFT);
        inst.rig_info[3] = base_flags;

        // Adrenaline fear pallor (< 0) packs cleanly into physiology[0] without touching flags/melanin.
        pack_hero_realism_ext(&mut inst, -0.85, 0.4, false, Some(0.65));
        assert!((inst.physiology[0] - (-0.85)).abs() < 1e-6);
        assert_eq!(
            inst.rig_info[3] & !(HERO_IFLAG_SWEAT_MASK | HERO_IFLAG_SHELTERED | HERO_IFLAG_EXPLICIT_WETNESS),
            base_flags
        );
        assert!((inst.hair_dynamics[3] - 0.65).abs() < 1e-6);

        // Anger/brawl flush (> 0) clamps safely to [-1.0, 1.0].
        pack_hero_realism_ext(&mut inst, 1.5, 1.0, true, None);
        assert!((inst.physiology[0] - 1.0).abs() < 1e-6);
        pack_hero_realism_ext(&mut inst, -1.8, 0.0, false, None);
        assert!((inst.physiology[0] - (-1.0)).abs() < 1e-6);

        // Dynamic mouth-open helper updates AK_JAW_OPEN (index 39) without touching neighbors or OOB panicking.
        let mut weights = vec![0.0f32; 2 * HERO_MORPH_WEIGHTS];
        weights[HERO_MORPH_WEIGHTS + eo_agents::morphs::AK_JAW_OPEN] = 0.25;
        pack_hero_mouth_open(&mut weights, 1, 0.78);
        assert!((weights[HERO_MORPH_WEIGHTS + eo_agents::morphs::AK_JAW_OPEN] - 0.78).abs() < 1e-6);
        assert_eq!(weights[eo_agents::morphs::AK_JAW_OPEN], 0.0);
        // Does not lower an already-wider jaw opening from live lip-sync.
        pack_hero_mouth_open(&mut weights, 1, 0.30);
        assert!((weights[HERO_MORPH_WEIGHTS + eo_agents::morphs::AK_JAW_OPEN] - 0.78).abs() < 1e-6);
        // Out-of-bounds slot is a safe no-op.
        pack_hero_mouth_open(&mut weights, 99, 0.9);
    }

    #[test]
    fn hero_shaders_validate_and_translate_with_npc_realism_off_and_on() {
        use std::collections::HashMap;
        use wgpu::naga;
        crate::agents::with_npc_realism_test_lock(|| {
            assert!(!npc_realism(), "npc_realism must default to false for exact off-parity");
            let off_consts = HeroPeopleFeatures::ALL.wgsl_consts();
            assert!(off_consts.contains("const HF_NPC_REALISM: bool = false;"));
            let on_consts = with_npc_realism(true, || HeroPeopleFeatures::ALL.wgsl_consts());
            assert!(on_consts.contains("const HF_NPC_REALISM: bool = true;"));

            // Live lab toggle (`--toggle npc_realism=true` / `false`) drives hero WGSL identically.
            {
                struct ClearLab;
                impl Drop for ClearLab {
                    fn drop(&mut self) {
                        crate::lab::set_toggles(None);
                    }
                }
                let _clear = ClearLab;
                crate::lab::set_toggles(Some(HashMap::from([("npc_realism".to_string(), "true".to_string())])));
                let lab_on = hero_shader_sources(HeroPeopleFeatures::ALL, false);
                assert!(lab_on.skin.contains("const HF_NPC_REALISM: bool = true;"));
                assert!(lab_on.eye.contains("const HF_NPC_REALISM: bool = true;"));
                assert!(lab_on.hair.contains("const HF_NPC_REALISM: bool = true;"));
                with_npc_realism(true, || {
                    crate::lab::set_toggles(Some(HashMap::from([("npc_realism".to_string(), "false".to_string())])));
                    let lab_off = hero_shader_sources(HeroPeopleFeatures::ALL, false);
                    assert!(lab_off.skin.contains("const HF_NPC_REALISM: bool = false;"));
                    assert!(lab_off.eye.contains("const HF_NPC_REALISM: bool = false;"));
                    assert!(lab_off.hair.contains("const HF_NPC_REALISM: bool = false;"));
                });
            }

            for on in [false, true] {
                with_npc_realism(on, || {
                    for &features in &[HeroPeopleFeatures::NONE, HeroPeopleFeatures::ALL] {
                        for &debug_ids in &[false, true] {
                            let srcs = hero_shader_sources(features, debug_ids);
                            assert!(srcs.skin.contains(&format!("const HF_NPC_REALISM: bool = {on};")));
                            assert!(srcs.eye.contains(&format!("const HF_NPC_REALISM: bool = {on};")));
                            assert!(srcs.hair.contains(&format!("const HF_NPC_REALISM: bool = {on};")));
                            for (label, src) in [
                                ("skin", &srcs.skin),
                                ("eye", &srcs.eye),
                                ("hair", &srcs.hair),
                                ("ssss_h", &srcs.ssss_h),
                                ("ssss_v", &srcs.ssss_v),
                            ] {
                                let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
                                    panic!("hero {label} npc_realism={on} debug={debug_ids}: {}", e.emit_to_string(src))
                                });
                                let info = naga::valid::Validator::new(
                                    naga::valid::ValidationFlags::all(),
                                    naga::valid::Capabilities::all(),
                                )
                                .validate(&module)
                                .unwrap_or_else(|e| panic!("hero {label} npc_realism={on} debug={debug_ids}: {e:?}"));
                                #[cfg(target_os = "macos")]
                                {
                                    let msl_opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                                    let pipe_opts = naga::back::msl::PipelineOptions::default();
                                    naga::back::msl::write_string(&module, &info, &msl_opts, &pipe_opts)
                                        .unwrap_or_else(|e| panic!("MSL {label} npc_realism={on}: {e:?}"));
                                }
                                let _ = info;
                            }
                        }
                    }
                });
            }
            assert!(!npc_realism(), "with_npc_realism must restore default false");
        });
    }

    #[test]
    fn metahuman_eye_surfaces_follow_the_opaque_or_optical_pass() {
        let Some(dir) = std::env::var_os("EO_METAHUMAN_PORTRAIT_PACK") else {
            eprintln!("skipping optional local MetaHuman portrait");
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut base = Library::load_opts(
            &root,
            Some(&eo_assets::default_cache_dir()),
            &eo_agents::library::PeopleSource::Off,
            eo_agents::library::CookOptions {
                generate_outfits: true,
                vehicle_poses: true,
                human_body: eo_agents::humans::BodyStyle::Fitted,
                ..Default::default()
            },
        ).unwrap();
        base.generator = Some(eo_agents::wardrobe::Generator::new(42));
        let lib = base.with_metahuman_actor(std::path::Path::new(&dir)).unwrap();
        let cast = lib.meta.metahuman_actor.as_ref().unwrap();
        let mut checked = 0;
        let (hd, optics) = build_mesh_splits(&lib, &lib.hero_extra, HeroPeopleFeatures::ALL);
        for on in [
            HeroPeopleFeatures { eyes: false, ..HeroPeopleFeatures::ALL },
            HeroPeopleFeatures { hd_head: false, ..HeroPeopleFeatures::ALL },
            HeroPeopleFeatures { live_pose: true, ..HeroPeopleFeatures::NONE },
        ] {
            let (flat, atlas) = build_mesh_splits(&lib, &lib.hero_extra, on);
            for &model in &cast.models {
                let id = lib.models[model as usize].meshes[0];
                let shell = cast.eye_overlay(id);
                if shell.is_empty() { continue; }
                let base = lib.meshes[id as usize].base_vertex as u32;
                let a = optics[&base];
                let b = atlas[&base];
                assert!(a.portrait && b.portrait && HeroPeopleFeatures::ALL.can_claim(&a));
                assert_eq!(on.can_claim(&b), on.hair_hq || on.hero_cast || on.hd_head);
                let range = |start: u32, count: u32| start as usize..(start + count) as usize;
                assert_eq!(&hd[range(a.eye_cornea_first, a.eye_cornea_count)], shell);
                let globe = &hd[range(a.eye_opaque_first, a.eye_opaque_count)];
                assert!(!globe.is_empty() && globe.iter().all(|&i| matches!(lib.hero_extra[(base+i) as usize].attrs[3], 0x54 | 0x55)));
                assert_eq!(b.eye_cornea_count + b.eye_opaque_count, 0);
                let mut fallback = flat[range(b.skin_first, b.skin_count)].to_vec();
                let mut expected = hd[range(a.skin_first, a.skin_count)].to_vec();
                expected.extend_from_slice(globe);
                fallback.sort_unstable();
                expected.sort_unstable();
                assert_eq!(fallback.len(), expected.len());
                assert!(fallback == expected, "missing globe or unexpected overlay in atlas draw");
                checked += 1;
            }
        }
        assert_eq!(checked, cast.models.len() * 3, "missing optical overlays in portrait");
    }
}

#[cfg(test)]
mod velocity_tests {
    use super::*;

    #[test]
    fn hero_velocity_shader_validates_and_matches_struct_layouts() {
        use wgpu::naga;
        assert_eq!(std::mem::size_of::<HeroPrevInstance>(), 64);
        assert_eq!(std::mem::size_of::<HeroVelParams>(), 96);
        assert_eq!(std::mem::size_of::<HeroJob>(), 64);

        let src = hero_velocity_shader_source();
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("people_hero_velocity.wgsl parse: {}", e.emit_to_string(&src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("people_hero_velocity.wgsl validate: {e:?}"));

        for (name, want_size) in [
            ("HeroVelParams", std::mem::size_of::<HeroVelParams>()),
            ("HeroPrevInstance", std::mem::size_of::<HeroPrevInstance>()),
            ("HeroJob", std::mem::size_of::<HeroJob>()),
            ("RawAgentVertex", std::mem::size_of::<eo_agents::AgentVertex>()),
            ("HeroVertexExtra", std::mem::size_of::<HeroVertexExtra>()),
            ("HeroMorphHeader", std::mem::size_of::<HeroMorphHeader>()),
            ("HeroMorphDelta", std::mem::size_of::<HeroMorphDelta>()),
        ] {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing WGSL struct {name}"));
            let naga::TypeInner::Struct { span, .. } = ty.inner else { panic!("{name} is not a struct") };
            assert_eq!(span as usize, want_size, "WGSL struct {name} span mismatch");
        }

        #[cfg(target_os = "macos")]
        {
            let msl_opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            let pipe_opts = naga::back::msl::PipelineOptions::default();
            let (msl, _) = naga::back::msl::write_string(&module, &info, &msl_opts, &pipe_opts)
                .expect("people_hero_velocity.wgsl must translate cleanly to MSL");
            assert!(msl.contains("hero_vel_vs") && msl.contains("hero_vel_fs"));
        }
        let _ = info;
    }

    #[test]
    fn match_hero_prev_instances_handles_reorders_teleports_spawns_and_held_frames() {
        let mk = |pos: [f32; 3], base_v: u32, agent_idx: u32, live_slot: u32, hd_layer: u32, flags: u32| HeroInstanceData {
            pos_scale: [pos[0], pos[1], pos[2], 1.0],
            rot: [0.0, 0.0, 0.0, 1.0],
            mesh_slice: [base_v, 48, 0, agent_idx],
            rig_info: [live_slot, 2, hd_layer, flags],
            physiology: [0.0; 4],
            eye_target: [0.0; 4],
            hair_dynamics: [0.1, 0.0, -0.05, 0.0],
            hair_tint: [0.0; 4],
        };

        // Frame 0: no prior instances -> every hero invalid (`valid == 0`, zero spawn smear).
        let h0_f0 = mk([1.0, 0.0, -4.0], 100, 10, 0, 1, HERO_IFLAG_MORPHS);
        let h1_f0 = mk([-2.0, 0.0, -4.0], 100, 20, 1, 2, HERO_IFLAG_MORPHS);
        let s0_f0 = mk([4.0, 0.0, -5.0], 200, HERO_NO_INDEX, 2, 7, HERO_IFLAG_HUMAN_DNA);
        let prev0 = match_hero_prev_instances(&[h0_f0, h1_f0, s0_f0], &[], 1.0, None);
        assert!(prev0.iter().all(|p| p.prev_rig[3] == 0 && p.prev_rig[0] == HERO_NO_INDEX));

        // Frame 1:
        // - h1 and h0 swap compacted slot order (testing prev_morph_slot tracking!)
        // - h0 moves +0.3 m (within 6 m -> valid)
        // - h1 teleports +8.0 m (> 6 m -> invalid, zero teleport smear!)
        // - s0 moves +0.2 m (standalone fallback by mesh_slice[0] + rig_info[2] -> valid)
        // - h_new spawns with unseen agent_idx=30 (invalid -> zero spawn smear)
        let h1_f1 = mk([-2.0, 0.0, -12.5], 100, 20, 4, 2, HERO_IFLAG_MORPHS);
        let h0_f1 = mk([1.3, 0.0, -4.0], 100, 10, 5, 1, HERO_IFLAG_MORPHS);
        let s0_f1 = mk([4.2, 0.0, -5.0], 200, HERO_NO_INDEX, 6, 7, HERO_IFLAG_HUMAN_DNA);
        let h_new = mk([1.5, 0.0, -4.0], 100, 30, 7, 1, HERO_IFLAG_MORPHS);
        let prev1 = match_hero_prev_instances(&[h1_f1, h0_f1, s0_f1, h_new], &[h0_f0, h1_f0, s0_f0], 2.5, None);
        assert_eq!(prev1[0].prev_rig[3], 0, "teleported hero > 6 m must reset valid=0");
        assert_eq!(prev1[1].prev_rig[3], 1, "reordered moving hero must match");
        assert_eq!(prev1[1].pos_scale, h0_f0.pos_scale);
        assert_eq!(prev1[1].prev_rig[0], 0, "prev_live_slot from Frame 0");
        assert_eq!(prev1[1].prev_rig[1], 0, "prev_morph_slot = Frame 0 compacted slot 0");
        assert_eq!(prev1[1].prev_dyn[3], 2.5);
        assert_eq!(prev1[2].prev_rig[3], 1, "standalone hero must match by mesh+hd_layer");
        assert_eq!(prev1[2].pos_scale, s0_f0.pos_scale);
        assert_eq!(prev1[2].prev_rig[0], 2);
        assert_eq!(prev1[2].prev_rig[1], 2);
        assert_eq!(prev1[3].prev_rig[3], 0, "newly spawned hero must not match claimed prev");

        // Held-frame identity promotion (`upload_keeping_heroes`).
        let held = identity_hero_prev_instances(&[h0_f1, s0_f1], 3.0);
        assert_eq!(held.len(), 2);
        assert_eq!(held[0].pos_scale, h0_f1.pos_scale);
        assert_eq!(held[0].prev_rig, [5, 0, HERO_IFLAG_MORPHS, 1]);
        assert_eq!(held[1].pos_scale, s0_f1.pos_scale);
        assert_eq!(held[1].prev_rig, [6, 1, HERO_IFLAG_HUMAN_DNA, 1]);
    }

    #[test]
    fn hero_velocity_gpu_emits_exact_motion_vectors_and_guards_spawn_and_held_frames() {
        use crate::look::{LookOptions, ShaderFeatures, with_shader_features};
        use crate::scene::{GpuObject, ObjectKind, Vertex};
        use crate::{GpuContext, GpuOptions, Renderer, Targets, read_mapped};
        use eo_agents::people::Atlas;
        use eo_agents::{AgentMaterial, AgentVertex, CLASS_PERSON, CLASS_VEHICLE, GpuMesh, GpuModel, M_ATLAS, NO_MESH};

        let opts = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP hero velocity GPU test: {e}");
                return;
            }
            Err(e) => panic!("GPU context: {e}"),
        };

        const W: u32 = 160;
        const H: u32 = 120;

        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let sf = ShaderFeatures { taa_polish: true, motion_vectors: true, ..ShaderFeatures::NONE };
        with_shader_features(sf, || {
            with_hero_features(
                HeroPeopleFeatures {
                    morphs: true,
                    eyes: true,
                    hair_hq: true,
                    live_pose: true,
                    ..HeroPeopleFeatures::NONE
                },
                || {
                    // Build minimal terrain slab + synthetic hero library (1 vehicle + 1 hero with morphed face quad).
                    let mut verts = Vec::new();
                    let mut idx = Vec::new();
                    let mut objs = Vec::new();
                    for i in 0..8 {
                        let p = [
                            if i & 1 != 0 { 40.0 } else { -40.0 },
                            if i & 2 != 0 { 0.0 } else { -1.0 },
                            if i & 4 != 0 { 40.0 } else { -40.0 },
                        ];
                        verts.push(Vertex { pos: p, normal: 0, color: 0xff80_8080 });
                    }
                    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
                        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
                    }
                    objs.push(GpuObject::new(ObjectKind::Terrain, [-40.0, -1.0, -40.0], [40.0, 0.0, 40.0], 0, 36, 0));

                    let mut lib = Library::default();
                    let mut atlas = Atlas { res: 4, ..Default::default() };
                    for k in 0..3 {
                        atlas.maps[k] = [200u8, 150, 130, 255].repeat(16);
                    }
                    lib.atlases.push(atlas);
                    lib.meta.atlas_res = 4;
                    lib.meta.clip_frames = [1, 1, 1, 1];
                    lib.meta.clip_base = [0, 1, 2, 3];
                    lib.materials.push(AgentMaterial { base: [0.3, 0.4, 0.7, 1.0], flags: eo_agents::M_PAINT, ..Default::default() });
                    lib.materials.push(AgentMaterial { base: [0.78, 0.56, 0.46, 1.0], layer: 0, flags: M_ATLAS, ..Default::default() });
                    for _ in 0..8 {
                        lib.bones.push([1.0, 0.0, 0.0, 0.0]);
                        lib.bones.push([0.0, 1.0, 0.0, 0.0]);
                        lib.bones.push([0.0, 0.0, 1.0, 0.0]);
                    }
                    // Mesh 0: tiny vehicle quad
                    for p in [[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, 1.0, 0.0], [-0.5, 1.0, 0.0]] {
                        lib.vertices.push(AgentVertex { pos: p, normal: [0, 0, 127, 0], tag: 0, ..Default::default() });
                    }
                    lib.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
                    lib.meshes.push(GpuMesh { first_index: 0, index_count: 6, glass_first: 6, glass_count: 0, base_vertex: 0, pad: [0; 3] });
                    lib.models.push(GpuModel { meshes: [0; 4], radius: 1.5, class: CLASS_VEHICLE, ..Default::default() });

                    // Mesh 1: Hero face skin quad (4 verts, skinned to joint 0, morph shape 5 = +0.10 y)
                    let hero_base = lib.vertices.len() as u32;
                    let hero_first = lib.indices.len() as u32;
                    let mut extras = vec![HeroVertexExtra::default(); lib.vertices.len()];
                    let mut mh = Vec::new();
                    let mut md = Vec::new();
                    let corners = [
                        ([-0.35, 1.25, 0.0], [0u16, 65535]),
                        ([0.35, 1.25, 0.0], [65535, 65535]),
                        ([0.35, 1.95, 0.0], [65535, 0]),
                        ([-0.35, 1.95, 0.0], [0, 0]),
                    ];
                    for (p, uv) in corners {
                        let id = mh.len() as u32;
                        let off = md.len() as u32;
                        md.push(make_morph_delta(5, [0.0, 0.10, 0.0], [0.0, 0.0, 0.0]));
                        mh.push(HeroMorphHeader { delta_offset: off, delta_count: 1 });
                        lib.vertices.push(AgentVertex {
                            pos: p,
                            normal: [0, 0, 127, 0],
                            uv,
                            joints: [0, 0, 0, 0],
                            weights: [255, 0, 0, 0],
                            tag: 1 | (HERO_ROLE_FACE_SKIN << HERO_ROLE_SHIFT),
                        });
                        extras.push(HeroVertexExtra {
                            tangent: [127, 0, 0, 127],
                            attrs: [120, 128, 200, HERO_ROLE_FACE_SKIN as u8],
                            hd_uv: uv,
                            morph_vertex: id,
                        });
                    }
                    lib.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
                    lib.meshes.push(GpuMesh {
                        first_index: hero_first,
                        index_count: 6,
                        glass_first: lib.indices.len() as u32,
                        glass_count: 0,
                        base_vertex: hero_base as i32,
                        pad: [0, 2, 0],
                    });
                    lib.models.push(GpuModel {
                        meshes: [1, 1, 1, NO_MESH],
                        center: [0.0, 1.6, 0.0],
                        radius: 1.0,
                        class: CLASS_PERSON,
                        skeleton: 0,
                        joints: 2,
                        ..Default::default()
                    });
                    lib.meta.people_models = vec![1];
                    lib.hero_extra = extras;
                    lib.morph_headers = mh;
                    lib.morph_deltas = md;

                    let mut r = Renderer::from_parts(&ctx, &verts, &idx, &objs, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                    let mut lopts = LookOptions::default();
                    lopts.sky.taa = true;
                    lopts.sky.taa_polish = true;
                    lopts.sky.motion_vectors = true;
                    r.look.set_options(&ctx.device, lopts);
                    r.attach_agents(&ctx, &lib).unwrap();
                    let ag = r.agents.get().unwrap();
                    assert!(ag.hero().is_some());

                    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let ov = out.create_view(&Default::default());
                    let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);

                    // Dedicated COPY_SRC Rg16Float velocity probe rendered with the exact same depth & LookGpu.
                    let vel_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("hero-vel-test-tex"),
                        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: crate::sky::vel_format(),
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let vel_view = vel_tex.create_view(&Default::default());
                    let row = (W * 4).div_ceil(256) * 256;
                    let vel_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("hero-vel-readback"),
                        size: (row * H) as u64,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });

                    let f16_to_f32 = |h: u16| -> f32 {
                        let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
                        let e = ((h >> 10) & 31) as i32;
                        let m = (h & 1023) as f32;
                        s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
                    };

                    let cam = Camera::new(Vec3::new(0.0, 1.6, 0.0), 0.0, 0.0, W as f32 / H as f32);
                    let unjittered_vp = cam.view_proj();
                    let project_uv = |p: Vec3| -> [f32; 2] {
                        let c = unjittered_vp * p.extend(1.0);
                        [c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5]
                    };

                    let step_and_read_vel = |r: &Renderer, ag: &crate::agents::AgentsGpu| -> Vec<[f32; 2]> {
                        r.update(&ctx.queue, &cam);
                        let mut enc = ctx.device.create_command_encoder(&Default::default());
                        r.encode(&mut enc, &ov, None, &targets.depth, None);
                        {
                            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("hero-vel-test-pass"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: &vel_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color {
                                            r: crate::sky::VEL_NONE,
                                            g: crate::sky::VEL_NONE,
                                            b: 0.0,
                                            a: 0.0,
                                        }),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                    view: &targets.depth,
                                    depth_ops: None,
                                    stencil_ops: None,
                                }),
                                timestamp_writes: None,
                                occlusion_query_set: None,
                                multiview_mask: None,
                            });
                            ag.draw_velocity(&mut pass, &r.look);
                        }
                        enc.copy_texture_to_buffer(
                            vel_tex.as_image_copy(),
                            wgpu::TexelCopyBufferInfo {
                                buffer: &vel_buf,
                                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) },
                            },
                            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                        );
                        ctx.queue.submit([enc.finish()]);
                        let raw = read_mapped(&ctx, &vel_buf).unwrap();
                        let mut out_v = Vec::with_capacity((W * H) as usize);
                        for y in 0..H as usize {
                            for x in 0..W as usize {
                                let o = y * row as usize + x * 4;
                                out_v.push([
                                    f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]])),
                                    f16_to_f32(u16::from_le_bytes([raw[o + 2], raw[o + 3]])),
                                ]);
                            }
                        }
                        out_v
                    };

                    let sample_at = |vel: &[[f32; 2]], p: Vec3| -> [f32; 2] {
                        let uv = project_uv(p);
                        let px = ((uv[0] * W as f32).floor() as u32).min(W - 1);
                        let py = ((uv[1] * H as f32).floor() as u32).min(H - 1);
                        vel[(py * W + px) as usize]
                    };

                    let make_bones = |tx0: f32, tx1: f32| -> Vec<[f32; 4]> {
                        let mut bones = vec![[0.0f32; 4]; 2 * HERO_MAX_JOINTS * 3];
                        for slot in 0..2usize {
                            let tx = if slot == 0 { tx0 } else { tx1 };
                            for j in 0..HERO_MAX_JOINTS {
                                let at = (slot * HERO_MAX_JOINTS + j) * 3;
                                bones[at] = [1.0, 0.0, 0.0, if j == 0 { tx } else { 0.0 }];
                                bones[at + 1] = [0.0, 1.0, 0.0, 0.0];
                                bones[at + 2] = [0.0, 0.0, 1.0, 0.0];
                            }
                        }
                        bones
                    };

                    let mk_inst = |pos: [f32; 3], agent_idx: u32, live_slot: u32| HeroInstanceData {
                        pos_scale: [pos[0], pos[1], pos[2], 1.0],
                        rot: [0.0, 0.0, 0.0, 1.0],
                        mesh_slice: [hero_base, 4, 0, agent_idx],
                        rig_info: [live_slot, 2, HERO_NO_INDEX, HERO_IFLAG_MORPHS],
                        physiology: [0.0; 4],
                        eye_target: [pos[0], 1.6, 0.0, 0.0],
                        hair_dynamics: [0.0; 4],
                        hair_tint: [0.0; 4],
                    };

                    // Before frame 0 the capture can aim away from the
                    // origin and turn in place. Neither view advances time.
                    let hero = ag.hero().unwrap();
                    let eye = Vec3::new(1200., 1.6, -800.);
                    let forward = Camera::new(eye, 0., 0., cam.aspect);
                    let reverse = Camera::new(eye, std::f32::consts::PI, 0., cam.aspect);
                    let pair = [
                        mk_inst([eye.x, 0., eye.z - 4.], 10, 0),
                        mk_inst([eye.x, 0., eye.z + 4.], 20, 1),
                    ];
                    let before = hero.frame_counter.load(Ordering::Relaxed);
                    hero.set_selection_camera(&forward);
                    assert_eq!(hero.hero_selection(&pair), 0b01);
                    hero.set_selection_camera(&reverse);
                    assert_eq!(hero.hero_selection(&pair), 0b10);
                    hero.set_selection_camera(&cam);
                    assert_eq!(hero.hero_selection(&pair), 0);
                    assert_eq!(hero.frame_counter.load(Ordering::Relaxed), before);

                    // Frame 0 (spawn): two heroes side-by-side (`dst_base = 0` and `dst_base = 4`).
                    let h0_f0 = mk_inst([-0.9, 0.0, -3.5], 10, 0);
                    let h1_f0 = mk_inst([0.9, 0.0, -3.5], 20, 1);
                    let w_f0 = vec![0.0f32; 2 * HERO_MORPH_WEIGHTS];
                    let b_f0 = make_bones(0.0, 0.0);
                    assert_eq!(
                        ag.upload_heroes(&ctx.queue, HeroFrameUpload { instances: &[h0_f0, h1_f0], morph_weights: &w_f0, live_bones: &b_f0, strand_instances: &[] }),
                        2
                    );
                    let v0 = step_and_read_vel(&r, ag);
                    let p0_f0 = Vec3::new(-0.9, 1.6, -3.5);
                    let p1_f0 = Vec3::new(0.9, 1.6, -3.5);
                    let s0 = sample_at(&v0, p0_f0);
                    let s1 = sample_at(&v0, p1_f0);
                    assert!(s0[0].abs() < 1e-3 && s0[1].abs() < 1e-3, "Frame 0 hero 0 must emit 0 spawn velocity, got {s0:?}");
                    assert!(s1[0].abs() < 1e-3 && s1[1].abs() < 1e-3, "Frame 0 hero 1 must emit 0 spawn velocity, got {s1:?}");
                    // Background sky pixel at top-left corner stays untouched at VEL_NONE.
                    assert!(v0[0][0] > 60_000.0, "background must remain VEL_NONE, got {:?}", v0[0]);

                    // Reselect a held upload and return to its original
                    // view before checking the exact next-frame motion.
                    hero.set_selection_camera(&reverse);
                    assert!(hero.selection_changed(&[h0_f0, h1_f0]));
                    hero.set_selection_camera(&cam);
                    assert!(!hero.selection_changed(&[h0_f0, h1_f0]));

                    // Frame 1: reorder heroes (`h1` now at slot 0 `dst_base=0`, `h0` at slot 1 `dst_base=4`!),
                    // move `h0` by +0.25 X + bone +0.10 X + morph shape 5 (+0.10 Y); move `h1` by -0.20 X.
                    let h1_f1 = mk_inst([0.70, 0.0, -3.5], 20, 0);
                    let h0_f1 = mk_inst([-0.65, 0.0, -3.5], 10, 1);
                    // A missing mesh ahead of both visible actors must not
                    // shift their expression weights or velocity histories.
                    let mut skipped = mk_inst([0.0, 0.0, -3.5], 30, 0);
                    skipped.mesh_slice[0] = HERO_NO_INDEX;
                    let mut w_f1 = vec![0.0f32; 3 * HERO_MORPH_WEIGHTS];
                    w_f1[2 * HERO_MORPH_WEIGHTS + 5] = 1.0; // visible slot 1 (h0) morph shape 5 = +0.10 Y
                    let b_f1 = make_bones(0.0, 0.10); // slot 1 (h0) joint 0 = +0.10 X
                    assert_eq!(
                        ag.upload_heroes(&ctx.queue, HeroFrameUpload { instances: &[skipped, h1_f1, h0_f1], morph_weights: &w_f1, live_bones: &b_f1, strand_instances: &[] }),
                        2
                    );
                    let v1 = step_and_read_vel(&r, ag);
                    let p0_f1 = Vec3::new(-0.65 + 0.10, 1.6 + 0.10, -3.5);
                    let p1_f1 = Vec3::new(0.70, 1.6, -3.5);
                    let uv0_prev = project_uv(p0_f0);
                    let uv0_cur = project_uv(p0_f1);
                    let want0 = [uv0_cur[0] - uv0_prev[0], uv0_cur[1] - uv0_prev[1]];
                    let uv1_prev = project_uv(p1_f0);
                    let uv1_cur = project_uv(p1_f1);
                    let want1 = [uv1_cur[0] - uv1_prev[0], uv1_cur[1] - uv1_prev[1]];
                    let got0 = sample_at(&v1, p0_f1);
                    let got1 = sample_at(&v1, p1_f1);
                    assert!(
                        (got0[0] - want0[0]).abs() < 2e-3 && (got0[1] - want0[1]).abs() < 2e-3,
                        "Hero 0 (non-zero dst_base + rigid + bone + morph) MV mismatch: got {got0:?}, want {want0:?}"
                    );
                    assert!(
                        (got1[0] - want1[0]).abs() < 2e-3 && (got1[1] - want1[1]).abs() < 2e-3,
                        "Hero 1 (reordered slot 0) MV mismatch: got {got1:?}, want {want1:?}"
                    );
                    // Sign check: +X world -> +u (> 0), +Y world -> -v (< 0); -X world -> -u (< 0).
                    assert!(got0[0] > 0.02 && got0[1] < -0.01, "expected +u/-v on hero 0, got {got0:?}");
                    assert!(got1[0] < -0.01, "expected -u on hero 1, got {got1:?}");

                    // Frame 2 (held frame: `upload_heroes` NOT called, simulating `upload_keeping_heroes`):
                    // Both heroes MUST emit (0, 0) instead of replaying Frame 1's velocity!
                    let v2 = step_and_read_vel(&r, ag);
                    let held0 = sample_at(&v2, p0_f1);
                    let held1 = sample_at(&v2, p1_f1);
                    assert!(
                        held0[0].abs() < 1e-3 && held0[1].abs() < 1e-3,
                        "Held frame hero 0 must emit 0 velocity, got {held0:?}"
                    );
                    assert!(
                        held1[0].abs() < 1e-3 && held1[1].abs() < 1e-3,
                        "Held frame hero 1 must emit 0 velocity, got {held1:?}"
                    );

                    // Frame 3 (teleport > 6 m guard): move hero 0 by +7.0 m in -Z -> valid=0 -> 0 velocity!
                    let h0_tele = mk_inst([-0.65, 0.0, -10.5], 10, 0);
                    assert_eq!(
                        ag.upload_heroes(&ctx.queue, HeroFrameUpload { instances: &[h0_tele], morph_weights: &w_f0, live_bones: &b_f0, strand_instances: &[] }),
                        1
                    );
                    let v3 = step_and_read_vel(&r, ag);
                    let tele = sample_at(&v3, Vec3::new(-0.65, 1.6, -10.5));
                    assert!(
                        tele[0].abs() < 1e-3 && tele[1].abs() < 1e-3,
                        "Teleported hero (> 6 m) must emit 0 velocity, got {tele:?}"
                    );

                    // Same camera, mesh and ID within 6 m. No intervening
                    // draw of an empty scene to clear the old velocity.
                    ag.retire_simulation(&ctx.queue);
                    let nearby = mk_inst([0.65, 0.0, -10.5], 10, 0);
                    assert_eq!(
                        ag.upload_heroes(&ctx.queue, HeroFrameUpload { instances: &[nearby], morph_weights: &w_f0, live_bones: &b_f0, strand_instances: &[] }),
                        1
                    );
                    let replacement = step_and_read_vel(&r, ag);
                    let fresh = sample_at(&replacement, Vec3::new(0.65, 1.6, -10.5));
                    assert!(fresh[0].abs() < 1e-3 && fresh[1].abs() < 1e-3, "replacement motion {fresh:?}");

                    // A blank velocity attachment would also read zero. Move
                    // the new owner once and require the actual rigid vector.
                    let moved = mk_inst([0.35, 0.0, -10.5], 10, 0);
                    assert_eq!(
                        ag.upload_heroes(&ctx.queue, HeroFrameUpload { instances: &[moved], morph_weights: &w_f0, live_bones: &b_f0, strand_instances: &[] }),
                        1
                    );
                    let point = Vec3::new(0.35, 1.6, -10.5);
                    let expected = project_uv(point)[0] - project_uv(Vec3::new(0.65, 1.6, -10.5))[0];
                    let motion = sample_at(&step_and_read_vel(&r, ag), point);
                    assert!(expected.abs() > 0.005 && (motion[0] - expected).abs() < 2e-3, "new owner {motion:?}, expected {expected}");
                },
            );
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("Hero velocity GPU validation error: {e}");
        }
    }
}
