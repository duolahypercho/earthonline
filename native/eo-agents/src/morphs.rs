//! 67-channel facial morph targets (15 speech visemes + 52 ARKit blendshapes)
//! extracted from Rocketbox GLBs (and Hero Close-Up Cast GLBs), plus the
//! procedural per-NPC `FacialController` (blinks, micro-saccades, binocular
//! vergence, syllable viseme lip-sync, FACS emotion expressions, pupil
//! dilation, and physiological flush).

use crate::packed_glb::Glb;
use crate::{HERO_MORPH_COUNT, HERO_MORPH_WEIGHTS, HeroMorphDelta, HeroMorphHeader};
use anyhow::Result;
use glam::{Mat3, Quat, Vec3};

// ------------------------------------------------------------------ Canonical 67 morph indices

pub const VI_SIL: usize = 0;
pub const VI_PP: usize = 1;
pub const VI_FF: usize = 2;
pub const VI_TH: usize = 3;
pub const VI_DD: usize = 4;
pub const VI_KK: usize = 5;
pub const VI_CH: usize = 6;
pub const VI_SS: usize = 7;
pub const VI_NN: usize = 8;
pub const VI_RR: usize = 9;
pub const VI_AA: usize = 10;
pub const VI_E: usize = 11;
pub const VI_I: usize = 12;
pub const VI_O: usize = 13;
pub const VI_U: usize = 14;

pub const AK_BROW_DOWN_L: usize = 15;
pub const AK_BROW_DOWN_R: usize = 16;
pub const AK_BROW_INNER_UP: usize = 17;
pub const AK_BROW_OUTER_UP_L: usize = 18;
pub const AK_BROW_OUTER_UP_R: usize = 19;
pub const AK_CHEEK_PUFF: usize = 20;
pub const AK_CHEEK_SQUINT_L: usize = 21;
pub const AK_CHEEK_SQUINT_R: usize = 22;
pub const AK_EYE_BLINK_L: usize = 23;
pub const AK_EYE_BLINK_R: usize = 24;
pub const AK_EYE_LOOK_DOWN_L: usize = 25;
pub const AK_EYE_LOOK_DOWN_R: usize = 26;
pub const AK_EYE_LOOK_IN_L: usize = 27;
pub const AK_EYE_LOOK_IN_R: usize = 28;
pub const AK_EYE_LOOK_OUT_L: usize = 29;
pub const AK_EYE_LOOK_OUT_R: usize = 30;
pub const AK_EYE_LOOK_UP_L: usize = 31;
pub const AK_EYE_LOOK_UP_R: usize = 32;
pub const AK_EYE_SQUINT_L: usize = 33;
pub const AK_EYE_SQUINT_R: usize = 34;
pub const AK_EYE_WIDE_L: usize = 35;
pub const AK_EYE_WIDE_R: usize = 36;
pub const AK_JAW_FORWARD: usize = 37;
pub const AK_JAW_LEFT: usize = 38;
pub const AK_JAW_OPEN: usize = 39;
pub const AK_JAW_RIGHT: usize = 40;
pub const AK_MOUTH_CLOSE: usize = 41;
pub const AK_MOUTH_DIMPLE_L: usize = 42;
pub const AK_MOUTH_DIMPLE_R: usize = 43;
pub const AK_MOUTH_FROWN_L: usize = 44;
pub const AK_MOUTH_FROWN_R: usize = 45;
pub const AK_MOUTH_FUNNEL: usize = 46;
pub const AK_MOUTH_LEFT: usize = 47;
pub const AK_MOUTH_LOWER_DOWN_L: usize = 48;
pub const AK_MOUTH_LOWER_DOWN_R: usize = 49;
pub const AK_MOUTH_PRESS_L: usize = 50;
pub const AK_MOUTH_PRESS_R: usize = 51;
pub const AK_MOUTH_PUCKER: usize = 52;
pub const AK_MOUTH_RIGHT: usize = 53;
pub const AK_MOUTH_ROLL_LOWER: usize = 54;
pub const AK_MOUTH_ROLL_UPPER: usize = 55;
pub const AK_MOUTH_SHRUG_LOWER: usize = 56;
pub const AK_MOUTH_SHRUG_UPPER: usize = 57;
pub const AK_MOUTH_SMILE_L: usize = 58;
pub const AK_MOUTH_SMILE_R: usize = 59;
pub const AK_MOUTH_STRETCH_L: usize = 60;
pub const AK_MOUTH_STRETCH_R: usize = 61;
pub const AK_MOUTH_UPPER_UP_L: usize = 62;
pub const AK_MOUTH_UPPER_UP_R: usize = 63;
pub const AK_NOSE_SNEER_L: usize = 64;
pub const AK_NOSE_SNEER_R: usize = 65;
pub const AK_TONGUE_OUT: usize = 66;

/// Canonical 67 morph names in Rocketbox GLB order (`AA_VI_*` then `AK_*`).
pub const CORE_MORPH_NAMES: [&str; HERO_MORPH_COUNT] = [
    "AA_VI_00_Sil",
    "AA_VI_01_PP",
    "AA_VI_02_FF",
    "AA_VI_03_TH",
    "AA_VI_04_DD",
    "AA_VI_05_KK",
    "AA_VI_06_CH",
    "AA_VI_07_SS",
    "AA_VI_08_nn",
    "AA_VI_09_RR",
    "AA_VI_10_aa",
    "AA_VI_11_E",
    "AA_VI_12_I",
    "AA_VI_13_O",
    "AA_VI_14_U",
    "AK_01_BrowDownLeft",
    "AK_02_BrowDownRight",
    "AK_03_BrowInnerUp",
    "AK_04_BrowOuterUpLeft",
    "AK_05_BrowOuterUpRight",
    "AK_06_CheekPuff",
    "AK_07_CheekSquintLeft",
    "AK_08_CheekSquintRight",
    "AK_09_EyeBlinkLeft",
    "AK_10_EyeBlinkRight",
    "AK_11_EyeLookDownLeft",
    "AK_12_EyeLookDownRight",
    "AK_13_EyeLookInLeft",
    "AK_14_EyeLookInRight",
    "AK_15_EyeLookOutLeft",
    "AK_16_EyeLookOutRight",
    "AK_17_EyeLookUpLeft",
    "AK_18_EyeLookUpRight",
    "AK_19_EyeSquintLeft",
    "AK_20_EyeSquintRight",
    "AK_21_EyeWideLeft",
    "AK_22_EyeWideRight",
    "AK_23_JawForward",
    "AK_24_JawLeft",
    "AK_25_JawOpen",
    "AK_26_JawRight",
    "AK_27_MouthClose",
    "AK_28_MouthDimpleLeft",
    "AK_29_MouthDimpleRight",
    "AK_30_MouthFrownLeft",
    "AK_31_MouthFrownRight",
    "AK_32_MouthFunnel",
    "AK_33_MouthLeft",
    "AK_34_MouthLowerDownLeft",
    "AK_35_MouthLowerDownRight",
    "AK_36_MouthPressLeft",
    "AK_37_MouthPressRight",
    "AK_38_MouthPucker",
    "AK_39_MouthRight",
    "AK_40_MouthRollLower",
    "AK_41_MouthRollUpper",
    "AK_42_MouthShrugLower",
    "AK_43_MouthShrugUpper",
    "AK_44_MouthSmileLeft",
    "AK_45_MouthSmileRight",
    "AK_46_MouthStretchLeft",
    "AK_47_MouthStretchRight",
    "AK_48_MouthUpperUpLeft",
    "AK_49_MouthUpperUpRight",
    "AK_50_NoseSneerLeft",
    "AK_51_NoseSneerRight",
    "AK_52_TongueOut",
];

/// Map a GLB target name (Rocketbox `AK_01_BrowDownLeft` / `AA_VI_10_aa`,
/// or standard camelCase ARKit `browDownLeft` / `jawOpen`) to its canonical `0..67` index.
pub fn canonical_morph_index(name: &str) -> Option<usize> {
    if let Some(i) = CORE_MORPH_NAMES.iter().position(|&c| c == name) {
        return Some(i);
    }
    let low = name.to_ascii_lowercase();
    for (i, &canon) in CORE_MORPH_NAMES.iter().enumerate() {
        let suffix = canon.rsplit('_').next().unwrap_or(canon);
        if low == canon.to_ascii_lowercase() || low == suffix.to_ascii_lowercase() {
            return Some(i);
        }
    }
    None
}

// ------------------------------------------------------------------ IEEE-754 fp16 packing

/// Convert IEEE-754 binary32 (`f32`) to binary16 (`u16`), clamping to finite fp16 range.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    let clamped = value.clamp(-65504.0, 65504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7bff; // max finite half
    }
    if exp < -14 {
        // Subnormal or underflow to signed zero.
        let shift = -14 - exp;
        if shift > 10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (13 + shift);
        return sign | (m as u16);
    }
    let h_exp = ((exp + 15) as u16) << 10;
    // Round to nearest even.
    let round_bit = (mant >> 12) & 1;
    let sticky = (mant & 0xfff) != 0;
    let mut h_mant = (mant >> 13) as u16;
    if round_bit != 0 && (sticky || (h_mant & 1) != 0) {
        h_mant += 1;
    }
    sign | (h_exp + h_mant)
}

/// Convert IEEE-754 binary16 (`u16`) back to binary32 (`f32`) (matches WGSL `unpack2x16float`).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return 0.0;
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// A blink uses only the diagonal sample of its own lid and lashes.
pub(crate) fn is_blink_corrective(key: u32) -> bool {
    matches!(key, 0x9717 | 0x9818)
}

/// EOH2 reserves bit 15 for paired expression residuals. Equal control IDs
/// use 4w(1-w) for the half-strength sample. Distinct IDs use their product.
/// Reject non-canonical order and high bits before reducing the key to u16.
pub(crate) fn is_corrective(key: u32) -> bool {
    let control = |slot| matches!(slot, 39 | 48 | 49 | 58 | 59 | 62 | 63);
    let a = (key >> 8) & 0x7f;
    let b = key & 0xff;
    is_blink_corrective(key)
        || ((0x8000..=0xffff).contains(&key) && a <= b && control(a) && control(b))
}

/// Pack one sparse morph delta into the 16-byte GPU record matching `people_skin_morph.wgsl`.
#[inline]
pub fn pack_morph_delta(shape: u16, dp: Vec3, dn: Vec3) -> HeroMorphDelta {
    debug_assert!((shape as usize) < HERO_MORPH_COUNT || is_corrective(shape.into()));
    let dx = f32_to_f16(dp.x) as u32;
    let dy = f32_to_f16(dp.y) as u32;
    let dz = f32_to_f16(dp.z) as u32;
    let dnx = f32_to_f16(dn.x) as u32;
    let dny = f32_to_f16(dn.y) as u32;
    let dnz = f32_to_f16(dn.z) as u32;
    HeroMorphDelta {
        shape_and_dx: (shape as u32) | (dx << 16),
        dy_dz: dy | (dz << 16),
        dnx_dny: dnx | (dny << 16),
        dnz_pad: dnz,
    }
}

/// Unpack one `HeroMorphDelta` back to `(shape_idx, dp, dn)`.
#[inline]
pub fn unpack_morph_delta(d: HeroMorphDelta) -> (u16, Vec3, Vec3) {
    let shape = (d.shape_and_dx & 0xffff) as u16;
    let dx = f16_to_f32((d.shape_and_dx >> 16) as u16);
    let dy = f16_to_f32((d.dy_dz & 0xffff) as u16);
    let dz = f16_to_f32((d.dy_dz >> 16) as u16);
    let dnx = f16_to_f32((d.dnx_dny & 0xffff) as u16);
    let dny = f16_to_f32((d.dnx_dny >> 16) as u16);
    let dnz = f16_to_f32((d.dnz_pad & 0xffff) as u16);
    (shape, Vec3::new(dx, dy, dz), Vec3::new(dnx, dny, dnz))
}

// ------------------------------------------------------------------ GLB sparse morph extraction

/// Minimum position displacement (metres) kept in the sparse morph table (0.15 mm).
const MORPH_POS_EPS: f32 = 1.5e-4;
/// Minimum normal delta kept in the sparse morph table.
const MORPH_NRM_EPS: f32 = 0.015;

/// Extracted sparse morph payload for one mesh tier (before appending to `Library`).
#[derive(Clone, Debug, Default)]
pub struct CookedMorphs {
    /// Per-vertex index into `headers` (`u32::MAX` if vertex has zero active deltas).
    pub vertex_header: Vec<u32>,
    pub headers: Vec<HeroMorphHeader>,
    pub deltas: Vec<HeroMorphDelta>,
}

/// Extract the core 67 ARKit + viseme morph targets from one glTF primitive of `g`,
/// transforming position deltas into cooked space and computing geometric normal deltas.
///
/// `base_positions` and `base_normals` are the primitive's vertices in cooked space;
/// `prim_indices` are local triangle indices (`0..base_positions.len()`).
pub fn extract_primitive_morphs(
    g: &Glb,
    mesh_json: &serde_json::Value,
    prim_json: &serde_json::Value,
    face: Quat,
    dequant_linear: Mat3,
    base_positions: &[Vec3],
    prim_indices: &[u32],
    out_per_vertex: &mut [Vec<HeroMorphDelta>],
) -> Result<()> {
    let nv = base_positions.len();
    if nv == 0 || out_per_vertex.len() != nv {
        return Ok(());
    }
    let Some(targets) = prim_json.get("targets").and_then(|t| t.as_array()) else {
        return Ok(());
    };
    if targets.is_empty() {
        return Ok(());
    }
    let target_names: Vec<&str> = mesh_json
        .get("extras")
        .and_then(|e| e.get("targetNames"))
        .and_then(|a| a.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    // Map GLB target index -> canonical 0..67 shape index.
    let mut mapped: Vec<(usize, u16)> = Vec::new();
    let mut seen_canon = [false; HERO_MORPH_COUNT];
    for (ti, name) in target_names.iter().enumerate() {
        if ti >= targets.len() {
            break;
        }
        if let Some(canon) = canonical_morph_index(name) {
            if !seen_canon[canon] {
                seen_canon[canon] = true;
                mapped.push((ti, canon as u16));
            }
        }
    }
    // Fallback if a GLB has exactly 67 unnamed targets in canonical order.
    if mapped.is_empty() && targets.len() == HERO_MORPH_COUNT {
        for i in 0..HERO_MORPH_COUNT {
            mapped.push((i, i as u16));
        }
    }
    if mapped.is_empty() {
        return Ok(());
    }

    let accessors = g.json.get("accessors").and_then(|a| a.as_array());
    // Precompute base smooth vertex normals for geometric normal-delta evaluation.
    let base_smooth = compute_smooth_normals(base_positions, prim_indices);
    let mut morphed_pos = vec![Vec3::ZERO; nv];
    let mut touched = vec![false; nv];

    for (ti, shape_idx) in mapped {
        let Some(pos_acc) = targets[ti].get("POSITION").and_then(|x| x.as_u64()).map(|x| x as usize) else {
            continue;
        };
        // Fast skip when glTF accessor min/max prove all deltas are identically zero.
        if let Some(acc) = accessors.and_then(|a| a.get(pos_acc)) {
            let zero_bound = |k: &str| {
                acc.get(k)
                    .and_then(|v| v.as_array())
                    .is_some_and(|a| a.iter().all(|x| x.as_f64().unwrap_or(1.0).abs() == 0.0))
            };
            if zero_bound("min") && zero_bound("max") {
                continue;
            }
        }
        let raw_dp = g.floats(pos_acc)?;
        if raw_dp.len() != nv {
            continue;
        }
        let raw_dn = targets[ti]
            .get("NORMAL")
            .and_then(|x| x.as_u64())
            .map(|x| g.floats(x as usize))
            .transpose()?
            .filter(|v| v.len() == nv);

        let mut any_active = false;
        let mut dps = vec![Vec3::ZERO; nv];
        for i in 0..nv {
            let d = Vec3::new(raw_dp[i][0], raw_dp[i][1], raw_dp[i][2]);
            let dp = face * (dequant_linear * d);
            if dp.length_squared() > MORPH_POS_EPS * MORPH_POS_EPS {
                dps[i] = dp;
                morphed_pos[i] = base_positions[i] + dp;
                touched[i] = true;
                any_active = true;
            } else {
                morphed_pos[i] = base_positions[i];
                touched[i] = false;
            }
        }
        if !any_active {
            continue;
        }

        // Compute geometric normal deltas on triangles touching any morphed vertex.
        let mut morphed_nrm = vec![Vec3::ZERO; nv];
        let mut tri_affected = vec![false; nv];
        if raw_dn.is_none() {
            for t in prim_indices.chunks_exact(3) {
                let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
                if a >= nv || b >= nv || c >= nv {
                    continue;
                }
                if !(touched[a] || touched[b] || touched[c]) {
                    continue;
                }
                let n = (morphed_pos[b] - morphed_pos[a]).cross(morphed_pos[c] - morphed_pos[a]);
                morphed_nrm[a] += n;
                morphed_nrm[b] += n;
                morphed_nrm[c] += n;
                tri_affected[a] = true;
                tri_affected[b] = true;
                tri_affected[c] = true;
            }
        }

        let normal_mat = dequant_linear.inverse().transpose();
        for i in 0..nv {
            let dp = dps[i];
            let dn = if let Some(ref rdn) = raw_dn {
                face * (normal_mat * Vec3::new(rdn[i][0], rdn[i][1], rdn[i][2]))
            } else if tri_affected[i] && morphed_nrm[i].length_squared() > 1e-12 {
                let mn = morphed_nrm[i].normalize();
                mn - base_smooth[i]
            } else {
                Vec3::ZERO
            };
            if dp.length_squared() > MORPH_POS_EPS * MORPH_POS_EPS || dn.length_squared() > MORPH_NRM_EPS * MORPH_NRM_EPS {
                out_per_vertex[i].push(pack_morph_delta(shape_idx, dp, dn));
            }
        }
    }
    Ok(())
}

/// Flatten per-vertex delta lists into compact GPU `HeroMorphHeader` + `HeroMorphDelta` buffers.
pub fn finalize_morphs(per_vertex: Vec<Vec<HeroMorphDelta>>) -> CookedMorphs {
    let mut vertex_header = vec![u32::MAX; per_vertex.len()];
    let mut headers = Vec::new();
    let mut deltas = Vec::new();
    for (vi, list) in per_vertex.into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let header_idx = headers.len() as u32;
        let offset = deltas.len() as u32;
        let count = list.len() as u32;
        deltas.extend(list);
        headers.push(HeroMorphHeader { delta_offset: offset, delta_count: count });
        vertex_header[vi] = header_idx;
    }
    CookedMorphs { vertex_header, headers, deltas }
}

fn compute_smooth_normals(pos: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let nv = pos.len();
    let mut acc = vec![Vec3::ZERO; nv];
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a >= nv || b >= nv || c >= nv {
            continue;
        }
        let n = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
        acc[a] += n;
        acc[b] += n;
        acc[c] += n;
    }
    acc.into_iter().map(|v| v.normalize_or(Vec3::Z)).collect()
}

// ------------------------------------------------------------------ Procedural FacialController

/// Per-frame facial/eye input for one near-field NPC.
#[derive(Clone, Copy, Debug)]
pub struct FacialInput {
    pub citizen_id: u64,
    pub time: f64,
    pub dt: f32,
    /// Continuous emotion: valence [-1..1], arousal/anger/stress [0..1].
    pub valence: f32,
    pub arousal: f32,
    pub anger: f32,
    pub stress: f32,
    /// Explicit expression drives from `eo_sim::output::ExpressionIntent`.
    pub smile: f32,
    pub sneer: f32,
    pub surprise: f32,
    pub sadness: f32,
    /// Speaking energy [0..1] (>0 activates syllable viseme oscillator).
    pub speaking: f32,
    pub shouting: bool,
    pub laughing: bool,
    pub flush_drive: f32,
    pub stare_lock: bool,
    /// Attention look-at target transformed into head-local space (+Z forward, +Y up, +X left).
    /// `None` looks forward along +Z with natural micro-saccades.
    pub look_target_local: Option<Vec3>,
    /// Scene luminance exposure value (EV100: ~14 bright sun, ~9 overcast, ~2 night streetlamp).
    pub ev100: f32,
    /// Cold/foggy atmosphere factor [0..1] (mild vascular pallor when calm).
    pub cold_fog: f32,
    /// Current head-on-neck yaw angle (radians, +yaw = looking left) driving SCM neck-tendon coupling.
    pub head_yaw_rad: f32,
    /// Ground locomotion speed (m/s) modulating respiratory nostril micro-flare.
    pub walking_speed: f32,
    /// (`--npc-live-motion`) Continuous exertion `[0, 1]` from unified breathing/locomotion layer.
    pub exertion: f32,
    /// (`--npc-live-motion`) Guarded muscle tension `[0, 1]` driving brow knit & jaw clench.
    pub tension: f32,
    /// (`--npc-live-motion`) Acute startle recoil `[0, 1]` driving eye-widening & gasp jaw part.
    pub startle: f32,
    /// (`--npc-live-motion`) Synchronized respiration inhale phase `[0, 1]` for nostril flare & jaw part.
    pub breath_inhale: f32,
}

impl Default for FacialInput {
    fn default() -> Self {
        Self {
            citizen_id: 0,
            time: 0.0,
            dt: 1.0 / 60.0,
            valence: 0.0,
            arousal: 0.0,
            anger: 0.0,
            stress: 0.0,
            smile: 0.0,
            sneer: 0.0,
            surprise: 0.0,
            sadness: 0.0,
            speaking: 0.0,
            shouting: false,
            laughing: false,
            flush_drive: 0.0,
            stare_lock: false,
            look_target_local: None,
            ev100: 13.0,
            cold_fog: 0.0,
            head_yaw_rad: 0.0,
            walking_speed: 0.0,
            exertion: 0.0,
            tension: 0.0,
            startle: 0.0,
            breath_inhale: 0.0,
        }
    }
}

impl FacialInput {
    /// Construct directly from `eo_sim::output::NpcRichState`.
    pub fn from_rich(
        rich: &eo_sim::output::NpcRichState,
        time: f64,
        dt: f32,
        look_target_local: Option<Vec3>,
        ev100: f32,
        cold_fog: f32,
    ) -> Self {
        use eo_sim::output::SocialState;
        let shouting = rich.social_state == SocialState::ArgueTalk
            || (rich.expression.speaking > 0.65 && rich.anger > 0.55);
        let laughing = rich.social_state == SocialState::Laugh;
        let speaking = if laughing {
            rich.expression.speaking.max(0.65)
        } else if rich.social_state == SocialState::ChatTalk || rich.social_state == SocialState::ArgueTalk {
            rich.expression.speaking.max(0.55)
        } else {
            rich.expression.speaking
        };
        let smile = if laughing {
            rich.expression.smile.max(0.85)
        } else if rich.social_state == SocialState::Greeting {
            rich.expression.smile.max(0.6)
        } else {
            rich.expression.smile
        };
        let anger = rich.anger.max(rich.expression.anger);
        let live_on = crate::npc_live_motion::enabled();
        Self {
            citizen_id: u64::from(rich.citizen_id),
            time,
            dt,
            valence: rich.valence,
            arousal: rich.arousal,
            anger,
            stress: rich.stress,
            smile,
            sneer: rich.expression.sneer,
            surprise: rich.expression.surprise,
            sadness: rich.expression.sadness,
            speaking,
            shouting,
            laughing,
            flush_drive: rich.expression.flush,
            stare_lock: rich.expression.stare_lock || rich.social_state == SocialState::Glare,
            look_target_local,
            ev100,
            cold_fog,
            head_yaw_rad: 0.0,
            walking_speed: 0.0,
            exertion: if live_on { rich.behavior.exertion.clamp(0.0, 1.0) } else { 0.0 },
            tension: if live_on { rich.behavior.tension.clamp(0.0, 1.0) } else { 0.0 },
            startle: if live_on { rich.behavior.startle.clamp(0.0, 1.0) } else { 0.0 },
            breath_inhale: 0.0,
        }
    }
}

/// Output of `FacialController::step`: 67 morph weights (plus slot 67 = signed SCM neck tension),
/// eye rotations, corneal-bulge eyelid tracking, jaw bone angle, pupil dilation, flush, and wrinkles.
#[derive(Clone, Copy, Debug)]
pub struct FacialOutput {
    pub weights: [f32; HERO_MORPH_WEIGHTS],
    /// Left eye `[yaw, pitch]` radians in head-local space (+yaw left, +pitch up).
    pub eye_left_yaw_pitch: [f32; 2],
    /// Right eye `[yaw, pitch]` radians in head-local space (+yaw left, +pitch up).
    pub eye_right_yaw_pitch: [f32; 2],
    /// Corneal-bulge eyelid tracking `[upper_lid_l, upper_lid_r, lower_lid_l, lower_lid_r]`.
    /// Upper lid in `[-0.38..1.0]` (`<0` lifted on upward gaze, `>0` drooped/blinked),
    /// lower lid in `[-0.15..0.55]` (`>0` elevated/compressed by corneal bulge & squint).
    pub eyelid_cornea_track: [f32; 4],
    /// Signed contralateral sternocleidomastoid (SCM) neck-tendon tension `[-1.0..+1.0]`
    /// (`>0` head turned left -> right SCM taut; `<0` head turned right -> left SCM taut).
    pub scm_neck_tension: f32,
    /// Rigid jaw pitch angle (radians, positive opens jaw) for `Bip01 MJaw`.
    pub jaw_open_rad: f32,
    /// Blink factor `[0..1]`.
    pub blink: f32,
    /// Pupil dilation `[0..1]` (maps physically to iris opening radius).
    pub pupil_dilation: f32,
    /// Physiological hemoglobin flush `[-0.5..1.0]` (>0 warm flush, <0 cold pallor).
    pub flush: f32,
    /// `[brow_furrow, smile_crows_feet, nose_sneer, forehead_raise]`.
    pub wrinkles: [f32; 4],
    /// Deterministic iris color palette index `0..=4` (brown, hazel, blue, green, dark brown).
    pub eye_color_idx: u32,
}

impl Default for FacialOutput {
    fn default() -> Self {
        Self {
            weights: [0.0; HERO_MORPH_WEIGHTS],
            eye_left_yaw_pitch: [0.0; 2],
            eye_right_yaw_pitch: [0.0; 2],
            eyelid_cornea_track: [0.0; 4],
            scm_neck_tension: 0.0,
            jaw_open_rad: 0.0,
            blink: 0.0,
            pupil_dilation: 0.32,
            flush: 0.0,
            wrinkles: [0.0; 4],
            eye_color_idx: 0,
        }
    }
}

/// Stateful per-NPC procedural facial & eye controller.
#[derive(Clone, Debug)]
pub struct FacialController {
    smoothed: [f32; HERO_MORPH_WEIGHTS],
    eye_left: [f32; 2],
    eye_right: [f32; 2],
    pupil: f32,
    flush: f32,
    scm_tension: f32,
    initialized: bool,
}

impl Default for FacialController {
    fn default() -> Self {
        Self {
            smoothed: [0.0; HERO_MORPH_WEIGHTS],
            eye_left: [0.0; 2],
            eye_right: [0.0; 2],
            pupil: 0.32,
            flush: 0.0,
            scm_tension: 0.0,
            initialized: false,
        }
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
fn hash_unit(seed: u64, salt: u64) -> f32 {
    let h = hash_u64(seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    ((h >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Deterministic natural iris color index `0..=3` matching `iris-atlas.png` 2x2 grid
/// (0=brown, 1=hazel, 2=blue, 3=green).
pub fn citizen_eye_color(citizen_id: u64) -> u32 {
    let r = hash_unit(citizen_id, 0xE7E1);
    if r < 0.56 {
        0 // brown
    } else if r < 0.76 {
        1 // hazel
    } else if r < 0.90 {
        2 // blue
    } else {
        3 // green
    }
}

/// Syllable viseme palette cycled deterministically during speech.
const SPEECH_PHONEMES: [usize; 12] = [
    VI_AA, VI_NN, VI_E, VI_SS, VI_O, VI_DD, VI_I, VI_PP, VI_RR, VI_U, VI_FF, VI_CH,
];

impl FacialController {
    pub fn step(&mut self, inp: &FacialInput) -> FacialOutput {
        let mut target = [0.0f32; HERO_MORPH_WEIGHTS];
        let seed = inp.citizen_id;
        let t = inp.time;
        let dt = inp.dt.clamp(1e-4, 0.25);

        // 1. Natural asymmetric blink cadence (~15-20 blinks/min = 3.0-4.8 s cycle, suppressed on angry glare),
        //    including 4-12 ms left/right inter-eye onset asymmetry and occasional 32-46% partial micro-blinks.
        let eval_blink_curve = |b_t: f32, amp: f32| -> f32 {
            let v = if (0.0..0.065).contains(&b_t) {
                let u = b_t / 0.065;
                u * u * (3.0 - 2.0 * u)
            } else if (0.065..0.09).contains(&b_t) {
                1.0
            } else if (0.09..0.175).contains(&b_t) {
                let u = 1.0 - (b_t - 0.09) / 0.085;
                u * u * (3.0 - 2.0 * u)
            } else {
                0.0
            };
            (v * amp).clamp(0.0, 1.0)
        };
        let (blink_l, blink_r) = if inp.stare_lock || inp.anger > 0.72 {
            (0.0f32, 0.0f32)
        } else {
            let period = 3.1 + hash_unit(seed, 11) as f64 * 1.8;
            let phase_t = t + hash_unit(seed, 12) as f64 * period;
            let cycle = (phase_t / period).floor() as u64;
            let local = (phase_t - cycle as f64 * period) as f32;
            let jitter = hash_unit(seed, 100 + cycle) * (period as f32 * 0.45);
            let b_t = local - jitter;
            // Subtle 4-12 ms left/right onset offset (human eyelids are never bit-locked).
            let eye_lag = (hash_unit(seed, 150 + cycle) - 0.5) * 0.022;
            // ~24% of cycles insert a fast secondary partial micro-blink flutter 0.9-1.6 s later.
            let micro_amp = if hash_unit(seed, 170 + cycle) < 0.24 {
                0.32 + hash_unit(seed, 180 + cycle) * 0.14
            } else {
                0.0
            };
            let micro_dt = b_t - (0.95 + hash_unit(seed, 190 + cycle) * 0.65);
            let bl = eval_blink_curve(b_t, 1.0).max(eval_blink_curve(micro_dt * 1.35, micro_amp));
            let br = eval_blink_curve(b_t - eye_lag, 1.0)
                .max(eval_blink_curve((micro_dt - eye_lag * 1.1) * 1.35, micro_amp * 0.94));
            (bl, br)
        };

        // 2. Binocular eye gaze (vergence onto look_target_local) + 2-3.5 Hz micro-saccades.
        //    Soft-saturate comfortable horizontal eye-in-head deflection (`<= +/- 0.175 rad` = `+/- 10 deg`,
        //    with extra horizontal turn carried naturally by `LivePosePool` head/neck yaw) so side-glances
        //    never press irises hard into the corners or expose oversized white lateral sclera wedges.
        const MAX_EYE_YAW_RAD: f32 = 0.175;
        let saccade_hz = 2.1 + hash_unit(seed, 21) as f64 * 1.4;
        let sac_idx = (t * saccade_hz).floor() as u64;
        let sac_yaw = (hash_unit(seed, 200 + sac_idx) - 0.5) * 0.040; // +/- 1.15 deg
        let sac_pitch = (hash_unit(seed, 300 + sac_idx) - 0.5) * 0.028; // +/- 0.8 deg
        let ipd_half = 0.032f32; // half interpupillary distance (64 mm adult mean)
        let (want_l, want_r) = if let Some(tgt) = inp.look_target_local {
            let aim = |eye_x: f32| -> [f32; 2] {
                let d = Vec3::new(tgt.x - eye_x, tgt.y, tgt.z.max(0.18));
                let raw_yaw = d.x.atan2(d.z) + sac_yaw;
                let yaw = (MAX_EYE_YAW_RAD * (raw_yaw / MAX_EYE_YAW_RAD).tanh()).clamp(-MAX_EYE_YAW_RAD, MAX_EYE_YAW_RAD);
                let pitch = (d.y.atan2(d.x.hypot(d.z)) + sac_pitch).clamp(-0.15, 0.14);
                [yaw, pitch]
            };
            (aim(ipd_half), aim(-ipd_half))
        } else {
            ([sac_yaw, sac_pitch], [sac_yaw, sac_pitch])
        };

        // Smooth eye rotation rapidly (saccades take ~35 ms).
        let eye_alpha = if self.initialized { 1.0 - (-dt / 0.035).exp() } else { 1.0 };
        for k in 0..2 {
            self.eye_left[k] += (want_l[k] - self.eye_left[k]) * eye_alpha;
            self.eye_right[k] += (want_r[k] - self.eye_right[k]) * eye_alpha;
        }

        // 2b. Eyelid-to-gaze corneal bulge tracking: upper & lower eyelids physically follow
        //     per-eye pitch & lateral corneal protrusion WITHOUT driving `AK_EYE_LOOK_*`
        //     (rigid spherical `Bip01 LEye`/`REye` bones drive eyeball rotation directly so
        //     leaving `AK_EYE_LOOK_* == 0.0` prevents double-rotation shear).
        let look_down_l = (-self.eye_left[1] / 0.15).clamp(0.0, 1.0);
        let look_down_r = (-self.eye_right[1] / 0.15).clamp(0.0, 1.0);
        let look_up_l = (self.eye_left[1] / 0.14).clamp(0.0, 1.0);
        let look_up_r = (self.eye_right[1] / 0.14).clamp(0.0, 1.0);
        // Lateral corneal bulge: when eyeball abducts/adducts, the protruding corneal dome
        // gently presses against the lateral/medial lower eyelid margin & subtle upper contour.
        let bulge_lat_l = (self.eye_left[0].abs() / MAX_EYE_YAW_RAD).clamp(0.0, 1.0);
        let bulge_lat_r = (self.eye_right[0].abs() / MAX_EYE_YAW_RAD).clamp(0.0, 1.0);
        let nasal_press_l = ((-self.eye_left[0]) / MAX_EYE_YAW_RAD).clamp(0.0, 1.0);
        let nasal_press_r = ((self.eye_right[0]) / MAX_EYE_YAW_RAD).clamp(0.0, 1.0);
        // Natural relaxed upper-eyelid resting drape (`0.075..0.100`) on neutral/horizontal gaze
        // so eyes look calm and human rather than startled/wide-eyed; fades smoothly to 0.0 on
        // upward gaze, surprise, intense anger, or explicit `stare_lock`.
        let surprise_f = inp.surprise.clamp(0.0, 1.0);
        let rest_lid_base = if inp.stare_lock || inp.anger > 0.72 {
            0.0
        } else {
            let calm = (1.0 - surprise_f * 1.4).clamp(0.0, 1.0)
                * (1.0 - ((inp.anger - 0.35).max(0.0) / 0.37).clamp(0.0, 1.0));
            (0.075 + hash_unit(seed, 47) * 0.025) * calm
        };
        let rest_lid_l = (rest_lid_base * (1.0 - look_up_l * 0.85)).max(0.0);
        let rest_lid_r = (rest_lid_base * (1.0 - look_up_r * 0.85)).max(0.0);
        let lat_lid_droop = if inp.stare_lock || inp.anger > 0.72 { 0.0 } else { 0.035 };
        let upper_lid_l = (blink_l.max(rest_lid_l + look_down_l * 0.26 + bulge_lat_l * lat_lid_droop) - look_up_l * 0.36).clamp(-0.38, 1.0);
        let upper_lid_r = (blink_r.max(rest_lid_r + look_down_r * 0.26 + bulge_lat_r * lat_lid_droop) - look_up_r * 0.36).clamp(-0.38, 1.0);
        let lower_lid_l = (look_up_l * 0.11 + nasal_press_l * 0.10 + bulge_lat_l * 0.04 - look_down_l * 0.08).clamp(-0.15, 0.55);
        let lower_lid_r = (look_up_r * 0.11 + nasal_press_r * 0.10 + bulge_lat_r * 0.04 - look_down_r * 0.08).clamp(-0.15, 0.55);
        let eyelid_cornea_track = [upper_lid_l, upper_lid_r, lower_lid_l, lower_lid_r];

        target[AK_EYE_BLINK_L] = blink_l.max(rest_lid_l + look_down_l * 0.26 + bulge_lat_l * lat_lid_droop).clamp(0.0, 1.0);
        target[AK_EYE_BLINK_R] = blink_r.max(rest_lid_r + look_down_r * 0.26 + bulge_lat_r * lat_lid_droop).clamp(0.0, 1.0);
        if lower_lid_l > 0.0 {
            target[AK_EYE_SQUINT_L] = target[AK_EYE_SQUINT_L].max(lower_lid_l);
        }
        if lower_lid_r > 0.0 {
            target[AK_EYE_SQUINT_R] = target[AK_EYE_SQUINT_R].max(lower_lid_r);
        }

        // 3. Emotional FACS blendshapes.
        let anger = inp.anger.clamp(0.0, 1.0);
        let smile = inp.smile.max(inp.valence.max(0.0) * 0.65).clamp(0.0, 1.0);
        let sneer = inp.sneer.max((anger - 0.35).max(0.0) * 0.85).clamp(0.0, 1.0);
        let sadness = inp.sadness.max((-inp.valence - anger * 0.5).max(0.0) * 0.7).clamp(0.0, 1.0);
        let surprise = inp.surprise.clamp(0.0, 1.0);
        // Subtle natural asymmetry per citizen (real human faces are never 100% symmetric).
        let asym = (hash_unit(seed, 31) - 0.5) * 0.14;

        // Anger: brow furrow, nose sneer, upper lip raise, frown, lip press, eye squint.
        if anger > 0.01 {
            target[AK_BROW_DOWN_L] = (anger * (0.95 + asym)).clamp(0.0, 1.0);
            target[AK_BROW_DOWN_R] = (anger * (0.95 - asym)).clamp(0.0, 1.0);
            target[AK_NOSE_SNEER_L] = (sneer * 0.75).clamp(0.0, 1.0);
            target[AK_NOSE_SNEER_R] = (sneer * 0.65).clamp(0.0, 1.0);
            target[AK_EYE_SQUINT_L] = (anger * 0.55).clamp(0.0, 1.0);
            target[AK_EYE_SQUINT_R] = (anger * 0.55).clamp(0.0, 1.0);
            target[AK_MOUTH_FROWN_L] = (anger * 0.70).clamp(0.0, 1.0);
            target[AK_MOUTH_FROWN_R] = (anger * 0.70).clamp(0.0, 1.0);
            target[AK_MOUTH_UPPER_UP_L] = (sneer * 0.50).clamp(0.0, 1.0);
            target[AK_MOUTH_UPPER_UP_R] = (sneer * 0.42).clamp(0.0, 1.0);
            if !inp.shouting && inp.speaking < 0.15 {
                target[AK_MOUTH_PRESS_L] = (anger * 0.55).clamp(0.0, 1.0);
                target[AK_MOUTH_PRESS_R] = (anger * 0.55).clamp(0.0, 1.0);
            }
        }

        // Smile / Friendly / Laugh (Duchenne smile engages orbicularis oculi cheek squint!).
        if smile > 0.01 {
            target[AK_MOUTH_SMILE_L] = (smile * (0.92 + asym * 0.5)).clamp(0.0, 1.0);
            target[AK_MOUTH_SMILE_R] = (smile * (0.92 - asym * 0.5)).clamp(0.0, 1.0);
            target[AK_CHEEK_SQUINT_L] = (smile * 0.65).clamp(0.0, 1.0);
            target[AK_CHEEK_SQUINT_R] = (smile * 0.65).clamp(0.0, 1.0);
            target[AK_MOUTH_DIMPLE_L] = (smile * 0.35).clamp(0.0, 1.0);
            target[AK_MOUTH_DIMPLE_R] = (smile * 0.35).clamp(0.0, 1.0);
            target[AK_BROW_OUTER_UP_L] = (target[AK_BROW_OUTER_UP_L] + smile * 0.18).min(1.0);
            target[AK_BROW_OUTER_UP_R] = (target[AK_BROW_OUTER_UP_R] + smile * 0.18).min(1.0);
        }

        // Sadness / Stress.
        if sadness > 0.01 || inp.stress > 0.25 {
            let s = sadness.max((inp.stress - 0.25).max(0.0) * 0.6);
            target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + s * 0.72).min(1.0);
            target[AK_MOUTH_FROWN_L] = (target[AK_MOUTH_FROWN_L] + s * 0.45).min(1.0);
            target[AK_MOUTH_FROWN_R] = (target[AK_MOUTH_FROWN_R] + s * 0.45).min(1.0);
            target[AK_MOUTH_SHRUG_LOWER] = (s * 0.35).min(1.0);
        }

        // Surprise / Alert / Bystander glance.
        if surprise > 0.01 {
            target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + surprise * 0.80).min(1.0);
            target[AK_BROW_OUTER_UP_L] = (target[AK_BROW_OUTER_UP_L] + surprise * 0.75).min(1.0);
            target[AK_BROW_OUTER_UP_R] = (target[AK_BROW_OUTER_UP_R] + surprise * 0.75).min(1.0);
            target[AK_EYE_WIDE_L] = (surprise * 0.72).min(1.0);
            target[AK_EYE_WIDE_R] = (surprise * 0.72).min(1.0);
            target[AK_JAW_OPEN] = (target[AK_JAW_OPEN] + surprise * 0.28).min(1.0);
        }
        if look_up_l > 0.12 || look_up_r > 0.12 {
            target[AK_EYE_WIDE_L] = target[AK_EYE_WIDE_L].max(look_up_l * 0.38);
            target[AK_EYE_WIDE_R] = target[AK_EYE_WIDE_R].max(look_up_r * 0.38);
            // Subtle frontalis brow lift couples naturally with upward gaze.
            let avg_up = 0.5 * (look_up_l + look_up_r);
            target[AK_BROW_OUTER_UP_L] = (target[AK_BROW_OUTER_UP_L] + look_up_l * 0.12).min(1.0);
            target[AK_BROW_OUTER_UP_R] = (target[AK_BROW_OUTER_UP_R] + look_up_r * 0.12).min(1.0);
            target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + avg_up * 0.09).min(1.0);
        }

        // 3b. Subtle involuntary facial micro-twitches (respiratory nostril flare + asymmetric
        //     brow micro-adjustments + idle lip/mouth-corner settle) so close-up faces stay
        //     organically alive in 30 fps motion without ever looking robotic or twitchy.
        let resp_hz = 0.24 + hash_unit(seed, 61) as f64 * 0.08 + (inp.walking_speed.clamp(0.0, 2.5) as f64) * 0.03;
        let resp_phase = (t * resp_hz * std::f64::consts::TAU + hash_unit(seed, 62) as f64 * 6.283) as f32;
        let inhale = (0.5 + 0.5 * resp_phase.sin()).powf(1.6);
        let nostril_amp = 0.018 + (inp.arousal.max(inp.walking_speed * 0.35)).clamp(0.0, 1.0) * 0.026;
        target[AK_NOSE_SNEER_L] = (target[AK_NOSE_SNEER_L] + inhale * nostril_amp * (1.0 + asym * 0.6)).min(1.0);
        target[AK_NOSE_SNEER_R] = (target[AK_NOSE_SNEER_R] + inhale * nostril_amp * (1.0 - asym * 0.6)).min(1.0);

        // Occasional asymmetric brow micro-adjustment (every ~4.8-8.2 s, 0.42 s smooth bell).
        let brow_period = 4.8 + hash_unit(seed, 71) as f64 * 3.4;
        let brow_t = t + hash_unit(seed, 72) as f64 * brow_period;
        let brow_cyc = (brow_t / brow_period).floor() as u64;
        let brow_loc = (brow_t - brow_cyc as f64 * brow_period) as f32;
        let brow_start = hash_unit(seed, 700 + brow_cyc) * (brow_period as f32 * 0.55);
        let brow_u = (brow_loc - brow_start) / 0.42;
        if (0.0..1.0).contains(&brow_u) {
            let env = (brow_u * std::f32::consts::PI).sin();
            let env2 = env * env;
            let amp = 0.025 + hash_unit(seed, 720 + brow_cyc) * 0.042;
            let side = hash_unit(seed, 740 + brow_cyc);
            if side < 0.42 {
                target[AK_BROW_OUTER_UP_L] = (target[AK_BROW_OUTER_UP_L] + env2 * amp).min(1.0);
                target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + env2 * amp * 0.45).min(1.0);
            } else if side < 0.84 {
                target[AK_BROW_OUTER_UP_R] = (target[AK_BROW_OUTER_UP_R] + env2 * amp).min(1.0);
                target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + env2 * amp * 0.45).min(1.0);
            } else {
                target[AK_BROW_DOWN_L] = (target[AK_BROW_DOWN_L] + env2 * amp * 0.7).min(1.0);
                target[AK_BROW_DOWN_R] = (target[AK_BROW_DOWN_R] + env2 * amp * 0.45).min(1.0);
            }
        }

        // Subtle idle lip-press / mouth-corner micro-settle (skipped during speech/laughing).
        if inp.speaking < 0.08 && !inp.laughing && !inp.shouting {
            let lip_period = 5.6 + hash_unit(seed, 81) as f64 * 4.4;
            let lip_t = t + hash_unit(seed, 82) as f64 * lip_period;
            let lip_cyc = (lip_t / lip_period).floor() as u64;
            let lip_loc = (lip_t - lip_cyc as f64 * lip_period) as f32;
            let lip_start = hash_unit(seed, 800 + lip_cyc) * (lip_period as f32 * 0.55);
            let lip_u = (lip_loc - lip_start) / 0.48;
            if (0.0..1.0).contains(&lip_u) {
                let env = (lip_u * std::f32::consts::PI).sin();
                let env2 = env * env;
                let amp = 0.020 + hash_unit(seed, 820 + lip_cyc) * 0.038;
                let left_bias = 0.65 + 0.70 * hash_unit(seed, 840 + lip_cyc);
                target[AK_MOUTH_PRESS_L] = (target[AK_MOUTH_PRESS_L] + env2 * amp * left_bias).min(1.0);
                target[AK_MOUTH_PRESS_R] = (target[AK_MOUTH_PRESS_R] + env2 * amp * (2.0 - left_bias)).min(1.0);
                if hash_unit(seed, 860 + lip_cyc) < 0.5 {
                    target[AK_MOUTH_DIMPLE_L] = (target[AK_MOUTH_DIMPLE_L] + env2 * amp * 0.65).min(1.0);
                } else {
                    target[AK_MOUTH_DIMPLE_R] = (target[AK_MOUTH_DIMPLE_R] + env2 * amp * 0.65).min(1.0);
                }
            }
        }

        // 3c. (`--npc-live-motion`) Exertion/respiration jaw part & nostril flare, guarded brow/jaw
        //     tension, and acute startle eye-widening. Zero effect when `--npc-live-motion` is off.
        let mut live_pupil_boost = 0.0f32;
        if crate::npc_live_motion::enabled() {
            let ex = inp.exertion.clamp(0.0, 1.0);
            let ten = inp.tension.clamp(0.0, 1.0);
            let st = inp.startle.clamp(0.0, 1.0);
            let inh = if inp.breath_inhale > 0.0 {
                inp.breath_inhale.clamp(0.0, 1.0)
            } else {
                inhale
            };
            if ex > 0.02 {
                let jaw_breath = ex * (0.04 + 0.09 * inh);
                let flare = ex * (0.04 + 0.10 * inh);
                target[AK_JAW_OPEN] = (target[AK_JAW_OPEN] + jaw_breath).min(0.90);
                target[AK_NOSE_SNEER_L] = (target[AK_NOSE_SNEER_L] + flare * (1.0 + asym * 0.5)).min(1.0);
                target[AK_NOSE_SNEER_R] = (target[AK_NOSE_SNEER_R] + flare * (1.0 - asym * 0.5)).min(1.0);
                target[AK_MOUTH_LOWER_DOWN_L] = (target[AK_MOUTH_LOWER_DOWN_L] + ex * 0.06 * inh).min(1.0);
                target[AK_MOUTH_LOWER_DOWN_R] = (target[AK_MOUTH_LOWER_DOWN_R] + ex * 0.06 * inh).min(1.0);
            }
            if ten > 0.02 {
                target[AK_BROW_DOWN_L] = (target[AK_BROW_DOWN_L] + ten * (0.34 + asym * 0.25)).min(1.0);
                target[AK_BROW_DOWN_R] = (target[AK_BROW_DOWN_R] + ten * (0.34 - asym * 0.25)).min(1.0);
                target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + ten * 0.16).min(1.0);
                target[AK_EYE_SQUINT_L] = (target[AK_EYE_SQUINT_L] + ten * 0.20).min(1.0);
                target[AK_EYE_SQUINT_R] = (target[AK_EYE_SQUINT_R] + ten * 0.20).min(1.0);
                if !inp.shouting && inp.speaking < 0.12 {
                    target[AK_MOUTH_PRESS_L] = (target[AK_MOUTH_PRESS_L] + ten * 0.26).min(1.0);
                    target[AK_MOUTH_PRESS_R] = (target[AK_MOUTH_PRESS_R] + ten * 0.26).min(1.0);
                }
            }
            if st > 0.02 {
                // Acute startle widens eyes, lifts brows, parts jaw in a brief gasp, and lifts resting lid drape.
                target[AK_EYE_WIDE_L] = (target[AK_EYE_WIDE_L] + st * 0.68).min(1.0);
                target[AK_EYE_WIDE_R] = (target[AK_EYE_WIDE_R] + st * 0.68).min(1.0);
                target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + st * 0.56).min(1.0);
                target[AK_BROW_OUTER_UP_L] = (target[AK_BROW_OUTER_UP_L] + st * 0.50).min(1.0);
                target[AK_BROW_OUTER_UP_R] = (target[AK_BROW_OUTER_UP_R] + st * 0.50).min(1.0);
                target[AK_JAW_OPEN] = (target[AK_JAW_OPEN] + st * 0.24).min(0.92);
                let drape_cut = (1.0 - st * 1.4).clamp(0.0, 1.0);
                target[AK_EYE_BLINK_L] = blink_l.max(target[AK_EYE_BLINK_L] * drape_cut);
                target[AK_EYE_BLINK_R] = blink_r.max(target[AK_EYE_BLINK_R] * drape_cut);
                live_pupil_boost = st * 0.10;
            }
        }

        // 4. Procedural syllable viseme oscillator (speech, shouting, laughing).
        let speak = inp.speaking.clamp(0.0, 1.0);
        if inp.laughing {
            let laugh_osc = 0.5 + 0.5 * (t as f32 * 22.0 + hash_unit(seed, 41) * 6.28).sin();
            target[AK_JAW_OPEN] = (target[AK_JAW_OPEN] + 0.30 + 0.35 * laugh_osc).min(0.85);
            target[VI_AA] = 0.45 * laugh_osc;
            target[AK_CHEEK_SQUINT_L] = (target[AK_CHEEK_SQUINT_L] + 0.25).min(1.0);
            target[AK_CHEEK_SQUINT_R] = (target[AK_CHEEK_SQUINT_R] + 0.25).min(1.0);
        } else if speak > 0.04 {
            let rate = if inp.shouting { 5.4 } else { 4.2 };
            let syl_t = t * rate + hash_unit(seed, 51) as f64 * 17.0;
            let syl_idx = syl_t.floor() as u64;
            let frac = (syl_t - syl_idx as f64) as f32;
            // Natural syllable pause every ~5-7 syllables for breathing.
            let pause = hash_unit(seed, 500 + syl_idx / 6) < 0.18 && (syl_idx % 6) == 5;
            if !pause {
                let env = (frac * std::f32::consts::PI).sin().powf(0.75) * speak;
                let p0 = SPEECH_PHONEMES[(hash_u64(seed ^ syl_idx.wrapping_mul(31)) as usize) % SPEECH_PHONEMES.len()];
                let p1 = SPEECH_PHONEMES[(hash_u64(seed ^ (syl_idx + 1).wrapping_mul(31)) as usize) % SPEECH_PHONEMES.len()];
                let blend = (frac * frac * (3.0 - 2.0 * frac)).clamp(0.0, 1.0);
                // Conversation parts the lips a few millimetres: at the shout's lip shapes and 0.42 of
                // the jaw, a talking face 5-8 m away showed a gaping black mouth.
                let lips = if inp.shouting { 1.0 } else { 0.5 };
                target[p0] = (env * lips * (1.0 - blend * 0.65)).clamp(0.0, 1.0);
                target[p1] = (env * lips * blend * 0.65).clamp(0.0, 1.0);
                let jaw_amp = if inp.shouting { 0.82 } else { 0.22 };
                target[AK_JAW_OPEN] = target[AK_JAW_OPEN].max((env * jaw_amp).clamp(0.0, 0.95));
                if inp.shouting {
                    target[AK_MOUTH_LOWER_DOWN_L] = (env * 0.65).min(1.0);
                    target[AK_MOUTH_LOWER_DOWN_R] = (env * 0.65).min(1.0);
                    target[AK_MOUTH_FUNNEL] = (env * 0.32).min(1.0);
                }
            }
        }

        // Temporal smoothing: fast for blinks & visemes (45 ms), organic for emotion (140 ms).
        let fast_a = if self.initialized { 1.0 - (-dt / 0.045).exp() } else { 1.0 };
        let slow_a = if self.initialized { 1.0 - (-dt / 0.14).exp() } else { 1.0 };
        for i in 0..HERO_MORPH_COUNT {
            let is_fast = i < 15
                || matches!(
                    i,
                    AK_EYE_BLINK_L
                        | AK_EYE_BLINK_R
                        | AK_JAW_OPEN
                        | AK_EYE_LOOK_DOWN_L
                        | AK_EYE_LOOK_DOWN_R
                        | AK_EYE_LOOK_UP_L
                        | AK_EYE_LOOK_UP_R
                        | AK_EYE_LOOK_IN_L
                        | AK_EYE_LOOK_IN_R
                        | AK_EYE_LOOK_OUT_L
                        | AK_EYE_LOOK_OUT_R
                );
            let a = if is_fast { fast_a } else { slow_a };
            self.smoothed[i] = (self.smoothed[i] + (target[i] - self.smoothed[i]) * a).clamp(0.0, 1.0);
        }
        // 4b. Sternocleidomastoid (SCM) contralateral neck-tendon tension coupled to head yaw.
        //     Stored in `weights[67]` (the unused 68th float of `HERO_MORPH_WEIGHTS`) for GPU skin relief.
        let want_scm = (inp.head_yaw_rad / 0.75).clamp(-1.0, 1.0);
        let scm_a = if self.initialized { 1.0 - (-dt / 0.09).exp() } else { 1.0 };
        self.scm_tension += (want_scm - self.scm_tension) * scm_a;
        self.smoothed[HERO_MORPH_COUNT] = self.scm_tension;

        // 5. Pupil dilation (physical light reflex from EV100 + sympathetic arousal boost).
        // EV100 ~14.5 (noon sun) -> 0.22; EV100 ~2.0 (night streetlamp) -> 0.58.
        let dark_t = ((14.5 - inp.ev100) / 12.5).clamp(0.0, 1.0);
        let want_pupil = (0.20 + dark_t * 0.38 + (inp.arousal.max(anger)) * 0.12 + live_pupil_boost).clamp(0.18, 0.72);
        let pupil_a = if self.initialized { 1.0 - (-dt / 0.25).exp() } else { 1.0 };
        self.pupil += (want_pupil - self.pupil) * pupil_a;

        // 6. Physiological hemoglobin flush (slow vascular response ~1.2 s).
        let want_flush = (inp.flush_drive.max(anger * 0.75 + inp.arousal * 0.20) - inp.cold_fog * 0.25).clamp(-0.30, 1.0);
        let flush_a = if self.initialized { 1.0 - (-dt / 1.0).exp() } else { 1.0 };
        self.flush += (want_flush - self.flush) * flush_a;

        self.initialized = true;

        let brow_furrow = 0.5 * (self.smoothed[AK_BROW_DOWN_L] + self.smoothed[AK_BROW_DOWN_R]);
        let smile_crows = (0.5 * (self.smoothed[AK_MOUTH_SMILE_L] + self.smoothed[AK_MOUTH_SMILE_R]))
            .max(0.5 * (self.smoothed[AK_CHEEK_SQUINT_L] + self.smoothed[AK_CHEEK_SQUINT_R]));
        let nose_sneer = 0.5 * (self.smoothed[AK_NOSE_SNEER_L] + self.smoothed[AK_NOSE_SNEER_R]);
        let forehead_raise = self.smoothed[AK_BROW_INNER_UP]
            .max(0.5 * (self.smoothed[AK_BROW_OUTER_UP_L] + self.smoothed[AK_BROW_OUTER_UP_R]));

        // Subtle rigid jaw bone assist complements the morph targets (clamped <= 14 deg).
        let jaw_open_rad = self.smoothed[AK_JAW_OPEN] * 0.22;

        FacialOutput {
            weights: self.smoothed,
            eye_left_yaw_pitch: self.eye_left,
            eye_right_yaw_pitch: self.eye_right,
            eyelid_cornea_track,
            scm_neck_tension: self.scm_tension,
            jaw_open_rad,
            blink: self.smoothed[AK_EYE_BLINK_L].max(self.smoothed[AK_EYE_BLINK_R]),
            pupil_dilation: self.pupil,
            flush: self.flush,
            wrinkles: [brow_furrow, smile_crows, nose_sneer, forehead_raise],
            eye_color_idx: citizen_eye_color(seed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip_and_delta_packing() {
        for &v in &[0.0f32, -0.0, 0.0005, -0.0326, 0.125, -0.875, 1.0, -1.0, 12.5] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 0.002 + 1e-4, "v={v} -> 0x{h:04x} -> {back}");
        }
        let dp = Vec3::new(-0.012, -0.034, 0.008);
        let dn = Vec3::new(0.15, -0.22, 0.05);
        let packed = pack_morph_delta(AK_JAW_OPEN as u16, dp, dn);
        let (shape, up, un) = unpack_morph_delta(packed);
        assert_eq!(shape, AK_JAW_OPEN as u16);
        assert!((up - dp).length() < 5e-4, "{up} vs {dp}");
        assert!((un - dn).length() < 2e-3, "{un} vs {dn}");
    }

    #[test]
    fn canonical_names_cover_all_67() {
        for (i, &n) in CORE_MORPH_NAMES.iter().enumerate() {
            assert_eq!(canonical_morph_index(n), Some(i));
        }
        assert_eq!(canonical_morph_index("browDownLeft"), Some(AK_BROW_DOWN_L));
        assert_eq!(canonical_morph_index("jawOpen"), Some(AK_JAW_OPEN));
        assert_eq!(canonical_morph_index("mouthSmileRight"), Some(AK_MOUTH_SMILE_R));
    }

    #[test]
    fn facial_controller_drives_anger_smile_speech_pupil_and_vergence() {
        let mut fc = FacialController::default();
        // Hostile shouting glare at night with close target at 1.2 m ahead.
        let out_angry = fc.step(&FacialInput {
            citizen_id: 42,
            time: 1.0,
            dt: 0.016,
            valence: -0.9,
            arousal: 0.9,
            anger: 0.95,
            speaking: 0.9,
            shouting: true,
            stare_lock: true,
            look_target_local: Some(Vec3::new(0.0, 0.0, 1.2)),
            ev100: 2.0,
            ..Default::default()
        });
        assert!(out_angry.weights[AK_BROW_DOWN_L] > 0.7, "angry brow furrow");
        assert!(out_angry.weights[AK_NOSE_SNEER_L] > 0.3, "angry nose sneer");
        assert!(out_angry.weights[AK_JAW_OPEN] > 0.25, "shouting jaw open");
        assert_eq!(out_angry.blink, 0.0, "angry stare suppresses blink");
        assert!(out_angry.flush > 0.5, "angry hemoglobin flush {}", out_angry.flush);
        assert!(out_angry.pupil_dilation > 0.55, "night+arousal dilates pupil {}", out_angry.pupil_dilation);
        // Binocular vergence: left eye (+X) turns right (-yaw), right eye (-X) turns left (+yaw).
        assert!(
            out_angry.eye_left_yaw_pitch[0] < out_angry.eye_right_yaw_pitch[0],
            "binocular vergence on close target: L={} R={}",
            out_angry.eye_left_yaw_pitch[0],
            out_angry.eye_right_yaw_pitch[0]
        );

        // Friendly daylight smile.
        let mut fc_happy = FacialController::default();
        let out_happy = fc_happy.step(&FacialInput {
            citizen_id: 7,
            time: 2.0,
            dt: 0.016,
            valence: 0.85,
            smile: 0.9,
            ev100: 14.5,
            ..Default::default()
        });
        assert!(out_happy.weights[AK_MOUTH_SMILE_L] > 0.7);
        assert!(out_happy.weights[AK_CHEEK_SQUINT_L] > 0.5, "Duchenne cheek squint");
        assert!(out_happy.pupil_dilation < 0.28, "bright sun constricts pupil {}", out_happy.pupil_dilation);
        assert!(out_happy.wrinkles[1] > 0.5, "smile crow's feet wrinkle");

        // Regression for #101: extreme 70-deg off-axis gaze clamps cleanly within Rocketbox's painted
        // sclera (<= 0.22 rad) and NEVER drives AK_EYE_LOOK_* morphs on top of Bip01 LEye/REye bones!
        let mut fc_side = FacialController::default();
        let out_side = fc_side.step(&FacialInput {
            citizen_id: 99,
            time: 0.5,
            dt: 0.016,
            look_target_local: Some(Vec3::new(1.5, -0.8, 0.5)),
            ..Default::default()
        });
        assert!(out_side.eye_left_yaw_pitch[0].abs() <= 0.1751, "left eye yaw clamped: {}", out_side.eye_left_yaw_pitch[0]);
        assert!(out_side.eye_right_yaw_pitch[0].abs() <= 0.1751, "right eye yaw clamped: {}", out_side.eye_right_yaw_pitch[0]);
        assert!(out_side.eye_left_yaw_pitch[1].abs() <= 0.1501, "left eye pitch clamped: {}", out_side.eye_left_yaw_pitch[1]);
        for idx in [
            AK_EYE_LOOK_DOWN_L,
            AK_EYE_LOOK_DOWN_R,
            AK_EYE_LOOK_UP_L,
            AK_EYE_LOOK_UP_R,
            AK_EYE_LOOK_IN_L,
            AK_EYE_LOOK_IN_R,
            AK_EYE_LOOK_OUT_L,
            AK_EYE_LOOK_OUT_R,
        ] {
            assert_eq!(out_side.weights[idx], 0.0, "AK_EYE_LOOK_* morph {idx} must stay 0.0 to avoid double-rotation");
        }
    }

    #[test]
    fn corneal_eyelid_tracking_bounds_and_gaze_coupling() {
        // Looking downward droops upper lids smoothly within anatomical bounds.
        let mut fc_down = FacialController::default();
        let down = fc_down.step(&FacialInput {
            citizen_id: 101,
            time: 0.2,
            dt: 0.016,
            stare_lock: true,
            look_target_local: Some(Vec3::new(0.0, -0.45, 1.0)),
            ..Default::default()
        });
        assert!(down.eyelid_cornea_track[0] > 0.18 && down.eyelid_cornea_track[0] <= 0.40, "down gaze upper lid L: {:?}", down.eyelid_cornea_track);
        assert!(down.eyelid_cornea_track[1] > 0.18 && down.eyelid_cornea_track[1] <= 0.40, "down gaze upper lid R: {:?}", down.eyelid_cornea_track);
        assert!(down.weights[AK_EYE_BLINK_L] > 0.18 && down.weights[AK_EYE_BLINK_R] > 0.18);

        // Looking upward lifts upper lids (negative upper_lid track + AK_EYE_WIDE) and gently couples brows.
        let mut fc_up = FacialController::default();
        let up = fc_up.step(&FacialInput {
            citizen_id: 101,
            time: 0.2,
            dt: 0.016,
            stare_lock: true,
            look_target_local: Some(Vec3::new(0.0, 0.55, 1.0)),
            ..Default::default()
        });
        assert!(up.eyelid_cornea_track[0] < -0.15 && up.eyelid_cornea_track[0] >= -0.38, "up gaze upper lid L: {:?}", up.eyelid_cornea_track);
        assert!(up.weights[AK_EYE_WIDE_L] > 0.20 && up.weights[AK_EYE_WIDE_R] > 0.20);
        assert!(up.weights[AK_BROW_OUTER_UP_L] > 0.05, "upward gaze frontalis brow lift");

        // Lateral gaze creates asymmetric corneal bulge tension on lower lids without violating bounds.
        let mut fc_lat = FacialController::default();
        let lat = fc_lat.step(&FacialInput {
            citizen_id: 101,
            time: 0.2,
            dt: 0.016,
            stare_lock: true,
            look_target_local: Some(Vec3::new(0.9, 0.0, 1.0)),
            ..Default::default()
        });
        assert!(lat.eyelid_cornea_track[2] >= -0.15 && lat.eyelid_cornea_track[2] <= 0.55);
        assert!(lat.eyelid_cornea_track[3] >= -0.15 && lat.eyelid_cornea_track[3] <= 0.55);
        assert!(
            lat.eyelid_cornea_track[3] > lat.eyelid_cornea_track[2] + 0.03,
            "looking left presses right nasal cornea bulge more than left: {:?}",
            lat.eyelid_cornea_track
        );

        // Neutral horizontal/side gaze keeps a soft natural resting upper-eyelid drape (~0.07..0.14)
        // so eyes look calm rather than startled; genuine surprise lifts it back to 0.0.
        let mut fc_calm = FacialController::default();
        let calm = fc_calm.step(&FacialInput {
            citizen_id: 202,
            time: 0.05,
            dt: 0.016,
            look_target_local: Some(Vec3::new(0.4, 0.0, 1.0)),
            ..Default::default()
        });
        assert!(
            (0.06..=0.15).contains(&calm.weights[AK_EYE_BLINK_L])
                && (0.06..=0.15).contains(&calm.weights[AK_EYE_BLINK_R]),
            "neutral side gaze should keep relaxed resting lid drape: L={} R={}",
            calm.weights[AK_EYE_BLINK_L],
            calm.weights[AK_EYE_BLINK_R]
        );
        let mut fc_surp = FacialController::default();
        let surp = fc_surp.step(&FacialInput {
            citizen_id: 202,
            time: 0.05,
            dt: 0.016,
            surprise: 0.85,
            look_target_local: Some(Vec3::new(0.0, 0.0, 1.0)),
            ..Default::default()
        });
        assert!(
            surp.weights[AK_EYE_BLINK_L] < 0.05 && surp.weights[AK_EYE_WIDE_L] > 0.50,
            "genuine surprise must lift resting drape: blink={} wide={}",
            surp.weights[AK_EYE_BLINK_L],
            surp.weights[AK_EYE_WIDE_L]
        );
    }

    #[test]
    fn asymmetric_micro_blinks_twitches_and_scm_neck_coupling() {
        let mut fc = FacialController::default();
        let mut max_blink_asym = 0.0f32;
        let mut max_nostril = 0.0f32;
        let mut max_brow_micro = 0.0f32;
        let mut max_lip_micro = 0.0f32;
        for step in 0..900 {
            let t = step as f64 * (1.0 / 60.0);
            let yaw = if step < 450 { 0.55 } else { -0.60 };
            let out = fc.step(&FacialInput {
                citizen_id: 777,
                time: t,
                dt: 1.0 / 60.0,
                head_yaw_rad: yaw,
                walking_speed: 1.2,
                ..Default::default()
            });
            max_blink_asym = max_blink_asym.max((out.weights[AK_EYE_BLINK_L] - out.weights[AK_EYE_BLINK_R]).abs());
            max_nostril = max_nostril.max(out.weights[AK_NOSE_SNEER_L].max(out.weights[AK_NOSE_SNEER_R]));
            max_brow_micro = max_brow_micro.max(out.weights[AK_BROW_OUTER_UP_L].max(out.weights[AK_BROW_OUTER_UP_R]));
            max_lip_micro = max_lip_micro.max(out.weights[AK_MOUTH_PRESS_L].max(out.weights[AK_MOUTH_PRESS_R]));
            if step == 440 {
                assert!(out.scm_neck_tension > 0.65 && out.scm_neck_tension <= 1.0, "left head yaw -> +SCM: {}", out.scm_neck_tension);
                assert!((out.weights[HERO_MORPH_COUNT] - out.scm_neck_tension).abs() < 1e-5);
            }
            if step == 890 {
                assert!(out.scm_neck_tension < -0.70 && out.scm_neck_tension >= -1.0, "right head yaw -> -SCM: {}", out.scm_neck_tension);
                assert!((out.weights[HERO_MORPH_COUNT] - out.scm_neck_tension).abs() < 1e-5);
            }
        }
        assert!(max_blink_asym > 0.005, "inter-eye asymmetric blink onset observed: {max_blink_asym}");
        assert!(max_nostril > 0.02 && max_nostril < 0.12, "subtle respiratory nostril flare: {max_nostril}");
        assert!(max_brow_micro > 0.015 && max_brow_micro < 0.15, "subtle brow micro-twitch: {max_brow_micro}");
        assert!(max_lip_micro > 0.010 && max_lip_micro < 0.12, "subtle lip micro-settle: {max_lip_micro}");
    }
}
