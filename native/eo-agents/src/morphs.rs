//! 67-channel facial morph targets (15 speech visemes + 52 ARKit blendshapes)
//! on the shared facial rig and live `FacialController` (blinks, micro-saccades, binocular
//! vergence, syllable viseme lip-sync, FACS emotion expressions, pupil
//! dilation, and physiological flush).

mod articulation;
pub use articulation::{articulate_portrait, couple_expression, couple_portrait_expression};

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

/// Canonical 67 morph names in source channel order (`AA_VI_*` then `AK_*`).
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

/// Map a GLB target name (`AK_01_BrowDownLeft` / `AA_VI_10_aa`,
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
        || crate::library::metahuman::expressions::PAIR_KEYS.contains(&(key as usize))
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

// ------------------------------------------------------------------ Audio-Synchronized Speech Viseme Input & Timeline

/// Decoupled per-frame speech viseme & prosody payload consumed by `FacialController`
/// and `npc_live_motion` for lip-sync and speech-synchronized conversational gestures.
///
/// Matches `eo-audio`'s live voice viseme output while staying independent of `eo-audio`
/// so `eo-agents` can consume live audio frames OR fall back cleanly to deterministic
/// text/phoneme timelines when audio isn't attached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechVisemeInput {
    /// Target weights for the 15 canonical visemes (`VI_SIL..=VI_U`), each in `[0, 1]`.
    pub visemes: [f32; 15],
    /// Vocal-energy-coupled jaw opening drive `[0, 1]`.
    pub jaw_open: f32,
    /// Rounded lip protrusion drive `[0, 1]` (`VI_O`, `VI_U`, `VI_RR`).
    pub lip_round: f32,
    /// Instantaneous vocal RMS / syllable energy `[0, 1]`.
    pub vocal_energy: f32,
    /// Prosodic vocal stress beat `[0, 1]` peaking on accented syllables (drives brow/cheek & hand beats).
    pub stress_beat: f32,
    /// True while an utterance is actively voiced/playing.
    pub is_speaking: bool,
    /// Emotional anger intensity `[0, 1]` carried with the speech frame.
    pub emotion_anger: f32,
    /// Emotional valence `[-1, 1]` carried with the speech frame.
    pub emotion_valence: f32,
    /// Emotional surprise intensity `[0, 1]` carried with the speech frame.
    pub emotion_surprise: f32,
}

impl Default for SpeechVisemeInput {
    fn default() -> Self {
        let mut visemes = [0.0f32; 15];
        visemes[VI_SIL] = 1.0;
        Self {
            visemes,
            jaw_open: 0.0,
            lip_round: 0.0,
            vocal_energy: 0.0,
            stress_beat: 0.0,
            is_speaking: false,
            emotion_anger: 0.0,
            emotion_valence: 0.0,
            emotion_surprise: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct VisemeSpan {
    start_s: f32,
    end_s: f32,
    viseme: usize,
    jaw: f32,
    round: f32,
    energy: f32,
    stress: f32,
    anticipation_s: f32,
    decay_s: f32,
}

/// Deterministic English text/phoneme-to-viseme timeline with realistic 40–70 ms
/// anticipatory co-articulation, smooth carryover decay, crisp bilabial `VI_PP`
/// closures, and prosodic syllable stress beats.
#[derive(Clone, Debug, Default)]
pub struct SpeechVisemeTimeline {
    spans: Vec<VisemeSpan>,
    duration_s: f32,
    emotion_anger: f32,
    emotion_valence: f32,
    emotion_surprise: f32,
}

impl SpeechVisemeTimeline {
    /// Compile spoken English `text` into a co-articulated 15-viseme timeline.
    /// `speaking_rate` scales cadence (`1.0` = natural ~4.2 syllables/s, clamped `0.55..1.8`).
    pub fn from_text(
        text: &str,
        speaking_rate: f32,
        emotion_anger: f32,
        emotion_valence: f32,
        emotion_surprise: f32,
    ) -> Self {
        let rate = if speaking_rate.is_finite() {
            speaking_rate.clamp(0.55, 1.8)
        } else {
            1.0
        };
        let inv_rate = 1.0 / rate;
        let anger = emotion_anger.clamp(0.0, 1.0);
        let valence = emotion_valence.clamp(-1.0, 1.0);
        let surprise = emotion_surprise.clamp(0.0, 1.0);

        let mut spans: Vec<VisemeSpan> = Vec::new();
        let mut cursor = 0.0f32;
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut word_idx = 0usize;
        let mut vowel_in_word = 0usize;
        let mut word_start_span = 0usize;
        let mut last_viseme: Option<usize> = None;

        while i < len {
            let b0 = bytes[i];
            // UTF-8 em-dash (`—` = 0xE2 0x80 0x94) or en-dash (`–` = 0xE2 0x80 0x93)
            if b0 == 0xE2 && i + 2 < len && bytes[i + 1] == 0x80 && (bytes[i + 2] == 0x93 || bytes[i + 2] == 0x94) {
                cursor += 0.13 * inv_rate;
                i += 3;
                word_idx += 1;
                vowel_in_word = 0;
                word_start_span = spans.len();
                last_viseme = None;
                continue;
            }
            let c0 = (b0 as char).to_ascii_lowercase();
            let c1 = if i + 1 < len {
                Some((bytes[i + 1] as char).to_ascii_lowercase())
            } else {
                None
            };
            let c2 = if i + 2 < len {
                Some((bytes[i + 2] as char).to_ascii_lowercase())
            } else {
                None
            };

            if c0.is_ascii_whitespace() {
                cursor += 0.028 * inv_rate;
                i += 1;
                word_idx += 1;
                vowel_in_word = 0;
                word_start_span = spans.len();
                last_viseme = None;
                continue;
            }
            if matches!(c0, ',' | ';' | ':' | '-') {
                cursor += 0.135 * inv_rate;
                i += 1;
                vowel_in_word = 0;
                word_start_span = spans.len();
                last_viseme = None;
                continue;
            }
            if matches!(c0, '!' | '?' | '.') {
                if matches!(c0, '!' | '?') {
                    // Boost prosodic stress on the accented syllable of the punctuated word.
                    for sp in spans[word_start_span..].iter_mut() {
                        if matches!(sp.viseme, VI_AA | VI_E | VI_I | VI_O | VI_U) {
                            sp.stress = (sp.stress + 0.30).min(1.0);
                            sp.energy = (sp.energy + 0.16).min(1.0);
                        }
                    }
                }
                cursor += 0.175 * inv_rate;
                i += 1;
                vowel_in_word = 0;
                word_start_span = spans.len();
                last_viseme = None;
                continue;
            }
            if !c0.is_ascii_alphabetic() {
                i += 1;
                continue;
            }

            let is_caps = b0.is_ascii_uppercase() && i > 0 && bytes[i - 1].is_ascii_uppercase();
            // Match multi-letter English digraphs/trigraphs first, then single graphemes.
            // Tuple: (advance, viseme, dur_s, jaw, round, energy, anticipation_s, decay_s, is_vowel)
            let (adv, viseme, dur, jaw, round, energy, antic, decay, is_vowel) = match (c0, c1, c2) {
                ('t', Some('c'), Some('h')) => (3, VI_CH, 0.082, 0.16, 0.25, 0.72, 0.048, 0.056, false),
                ('d', Some('g'), Some('e')) => (3, VI_CH, 0.082, 0.18, 0.24, 0.74, 0.048, 0.056, false),
                ('t', Some('h'), _) => (2, VI_TH, 0.074, 0.15, 0.0, 0.68, 0.046, 0.054, false),
                ('c', Some('h'), _) | ('s', Some('h'), _) => (2, VI_CH, 0.082, 0.16, 0.32, 0.75, 0.050, 0.058, false),
                ('p', Some('h'), _) => (2, VI_FF, 0.078, 0.08, 0.0, 0.76, 0.052, 0.056, false),
                ('w', Some('h'), _) => (2, VI_U, 0.076, 0.16, 0.90, 0.74, 0.060, 0.060, false),
                ('w', Some('r'), _) => (2, VI_RR, 0.074, 0.20, 0.48, 0.72, 0.055, 0.058, false),
                ('n', Some('g'), _) | ('n', Some('k'), _) => (2, VI_NN, 0.072, 0.16, 0.0, 0.70, 0.046, 0.055, false),
                ('c', Some('k'), _) | ('q', Some('u'), _) => (2, VI_KK, 0.070, 0.18, 0.12, 0.74, 0.046, 0.052, false),
                ('o', Some('o'), _) | ('e', Some('w'), _) => (2, VI_U, 0.118, 0.24, 0.96, 0.88, 0.064, 0.066, true),
                ('o', Some('a'), _) | ('o', Some('w'), _) | ('a', Some('w'), _) | ('a', Some('u'), _) => {
                    (2, VI_O, 0.122, 0.48, 0.88, 0.92, 0.062, 0.066, true)
                }
                ('o', Some('u'), _) => (2, VI_O, 0.118, 0.44, 0.86, 0.90, 0.062, 0.066, true),
                ('e', Some('e'), _) | ('e', Some('a'), _) | ('i', Some('e'), _) => {
                    (2, VI_I, 0.108, 0.26, 0.0, 0.86, 0.052, 0.062, true)
                }
                ('a', Some('i'), _) | ('a', Some('y'), _) | ('e', Some('i'), _) | ('e', Some('y'), _) => {
                    (2, VI_E, 0.112, 0.36, 0.02, 0.88, 0.054, 0.064, true)
                }
                ('p', _, _) | ('b', _, _) | ('m', _, _) => (1, VI_PP, 0.072, 0.0, 0.0, 0.74, 0.055, 0.036, false),
                ('f', _, _) | ('v', _, _) => (1, VI_FF, 0.078, 0.08, 0.0, 0.76, 0.052, 0.054, false),
                ('t', _, _) | ('d', _, _) => (1, VI_DD, 0.060, 0.14, 0.0, 0.68, 0.044, 0.050, false),
                ('k', _, _) | ('g', _, _) | ('c', _, _) | ('q', _, _) | ('x', _, _) => {
                    (1, VI_KK, 0.066, 0.18, 0.0, 0.72, 0.045, 0.052, false)
                }
                ('j', _, _) => (1, VI_CH, 0.076, 0.18, 0.28, 0.76, 0.048, 0.055, false),
                ('s', _, _) | ('z', _, _) => (1, VI_SS, 0.078, 0.10, 0.0, 0.72, 0.046, 0.054, false),
                ('n', _, _) | ('l', _, _) => (1, VI_NN, 0.064, 0.16, 0.0, 0.68, 0.045, 0.052, false),
                ('r', _, _) => (1, VI_RR, 0.072, 0.22, 0.45, 0.74, 0.055, 0.058, false),
                ('w', _, _) => (1, VI_U, 0.074, 0.18, 0.88, 0.76, 0.060, 0.060, false),
                ('a', _, _) => (1, VI_AA, 0.112, 0.64, 0.04, 0.94, 0.058, 0.066, true),
                ('e', _, _) => (1, VI_E, 0.094, 0.34, 0.02, 0.84, 0.052, 0.062, true),
                ('i', _, _) | ('y', _, _) => (1, VI_I, 0.092, 0.26, 0.0, 0.84, 0.050, 0.060, true),
                ('o', _, _) => (1, VI_O, 0.114, 0.46, 0.86, 0.92, 0.062, 0.066, true),
                ('u', _, _) => (1, VI_U, 0.104, 0.24, 0.94, 0.88, 0.064, 0.066, true),
                ('h', _, _) => (1, VI_AA, 0.052, 0.26, 0.0, 0.48, 0.042, 0.046, false),
                _ => (1, VI_SIL, 0.040, 0.0, 0.0, 0.0, 0.040, 0.040, false),
            };
            i += adv;

            // Merge doubled consonants (e.g. "coffee", "butter") into a single slightly longer articulation.
            if last_viseme == Some(viseme) && !is_vowel {
                if let Some(prev) = spans.last_mut() {
                    prev.end_s += dur * 0.35 * inv_rate;
                    cursor = prev.end_s;
                }
                continue;
            }
            last_viseme = Some(viseme);

            let seg_dur = dur * inv_rate;
            let stress = if is_vowel {
                let primary = vowel_in_word == 0;
                vowel_in_word += 1;
                let cadence_boost = if word_idx % 2 == 0 { 0.18 } else { 0.04 };
                let base = if primary { 0.58 + cadence_boost } else { 0.26 };
                (base + if is_caps { 0.25 } else { 0.0 } + anger * 0.16 + surprise * 0.14).clamp(0.0, 1.0)
            } else if viseme == VI_PP {
                0.30
            } else {
                0.15
            };
            let energy_eff = (energy * (0.82 + 0.18 * anger + 0.12 * surprise)).clamp(0.0, 1.0);
            spans.push(VisemeSpan {
                start_s: cursor,
                end_s: cursor + seg_dur,
                viseme,
                jaw,
                round,
                energy: energy_eff,
                stress,
                anticipation_s: (antic * inv_rate).clamp(0.040, 0.070),
                decay_s: (decay * inv_rate).clamp(0.032, 0.080),
            });
            cursor += seg_dur;
        }

        Self {
            spans,
            duration_s: cursor,
            emotion_anger: anger,
            emotion_valence: valence,
            emotion_surprise: surprise,
        }
    }

    /// Total utterance duration in seconds.
    #[inline]
    pub fn duration_s(&self) -> f32 {
        self.duration_s
    }

    /// Returns true once `elapsed_s` has passed the final carryover decay tail.
    #[inline]
    pub fn is_finished(&self, elapsed_s: f32) -> bool {
        !elapsed_s.is_finite() || self.spans.is_empty() || elapsed_s > self.duration_s + 0.08
    }

    /// Evaluate the co-articulated `SpeechVisemeInput` at `elapsed_s` seconds into the utterance.
    /// Includes 40–70 ms anticipatory lead-in, smooth carryover decay, and crisp bilabial `VI_PP` closure.
    pub fn sample(&self, elapsed_s: f32) -> SpeechVisemeInput {
        if !elapsed_s.is_finite() || self.spans.is_empty() || elapsed_s < -0.075 || elapsed_s > self.duration_s + 0.085 {
            return SpeechVisemeInput {
                emotion_anger: self.emotion_anger,
                emotion_valence: self.emotion_valence,
                emotion_surprise: self.emotion_surprise,
                ..Default::default()
            };
        }

        let mut vis = [0.0f32; 15];
        let mut jaw_num = 0.0f32;
        let mut round_num = 0.0f32;
        let mut w_sum = 0.0f32;
        let mut energy_max = 0.0f32;
        let mut stress_max = 0.0f32;
        let mut any_active = false;

        for sp in &self.spans {
            let lead_start = sp.start_s - sp.anticipation_s;
            let tail_end = sp.end_s + sp.decay_s;
            if elapsed_s < lead_start || elapsed_s > tail_end {
                continue;
            }
            let w = if elapsed_s < sp.start_s {
                // 40–70 ms anticipatory co-articulation ramp into onset (0 -> 0.72).
                let u = ((elapsed_s - lead_start) / sp.anticipation_s.max(1e-4)).clamp(0.0, 1.0);
                0.72 * 0.5 * (1.0 - (u * std::f32::consts::PI).cos())
            } else if elapsed_s <= sp.end_s {
                // Core articulation hold peaking at 1.0 near center.
                let dur = (sp.end_s - sp.start_s).max(1e-4);
                let u = ((elapsed_s - sp.start_s) / dur).clamp(0.0, 1.0);
                0.72 + 0.28 * (u * std::f32::consts::PI).sin()
            } else {
                // Smooth carryover decay tail (0.72 -> 0).
                let u = ((elapsed_s - sp.end_s) / sp.decay_s.max(1e-4)).clamp(0.0, 1.0);
                0.72 * 0.5 * (1.0 + (u * std::f32::consts::PI).cos())
            };
            if w <= 1e-4 {
                continue;
            }
            any_active = true;
            vis[sp.viseme] = vis[sp.viseme].max(w);
            jaw_num += sp.jaw * w;
            round_num += sp.round * w;
            w_sum += w;
            energy_max = energy_max.max(sp.energy * w);
            stress_max = stress_max.max(sp.stress * w);
        }

        // Crisp bilabial `VI_PP` closure: when lips press together for P/B/M, suppress overlapping
        // vowel jaw carryover so bilabial stops visibly seal the mouth!
        let pp = vis[VI_PP];
        let mut jaw_open = if w_sum > 1e-4 { (jaw_num / w_sum).clamp(0.0, 1.0) } else { 0.0 };
        let mut lip_round = if w_sum > 1e-4 { (round_num / w_sum).clamp(0.0, 1.0) } else { 0.0 };
        if pp > 0.12 {
            let seal = ((pp - 0.12) / 0.88).clamp(0.0, 1.0);
            jaw_open *= 1.0 - 0.92 * seal;
            lip_round *= 1.0 - 0.72 * seal;
            for v_idx in [VI_AA, VI_E, VI_I, VI_O, VI_U] {
                vis[v_idx] *= 1.0 - 0.82 * seal;
            }
        }

        let max_voiced = vis[1..].iter().copied().fold(0.0f32, f32::max);
        vis[VI_SIL] = (1.0 - max_voiced).clamp(0.0, 1.0);

        SpeechVisemeInput {
            visemes: vis,
            jaw_open: jaw_open.clamp(0.0, 1.0),
            lip_round: lip_round.clamp(0.0, 1.0),
            vocal_energy: energy_max.clamp(0.0, 1.0),
            stress_beat: stress_max.clamp(0.0, 1.0),
            is_speaking: any_active && (elapsed_s <= self.duration_s + 0.06),
            emotion_anger: self.emotion_anger,
            emotion_valence: self.emotion_valence,
            emotion_surprise: self.emotion_surprise,
        }
    }

    /// Sample the full timeline at 60 Hz for offline visualization, audio sync, or tests.
    pub fn sample_60hz(&self) -> Vec<SpeechVisemeInput> {
        let total = ((self.duration_s + 0.08) * 60.0).ceil().max(1.0) as usize;
        (0..total).map(|i| self.sample(i as f32 / 60.0)).collect()
    }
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
    /// (`--npc-live-motion` / `--npc-voice`) Optional audio-synchronized or timeline-sampled
    /// 15-viseme + prosody frame driving co-articulated lip-sync and stress-peak ARKit coupling.
    pub speech_viseme: Option<SpeechVisemeInput>,
    /// (`--npc-live-motion`) True when engaged in an active face-to-face conversation (speaker or listener).
    pub in_conversation: bool,
    /// (`--npc-live-motion`) True when actively listening to a partner speak.
    pub is_listening: bool,
    /// (`--npc-live-motion`) Optional head yaw angular speed (rad/s) for natural turn-onset blinking.
    pub head_turn_rate_rad_s: f32,
    /// (`--npc-live-motion`) Acute fear / robbery terror drive `[0, 1]` driving terrified wide eyes
    /// (`AK_EYE_WIDE_L/R`), raised inner brow (`AK_BROW_INNER_UP`), lip stretch (`AK_MOUTH_STRETCH_L/R`),
    /// adrenaline jaw tremble, and fear pallor.
    pub fear_terror: f32,
    /// (`--npc-live-motion`) Acute physical shove / stumble impact pain drive `[0, 1]` driving
    /// wincing eye squint (`AK_EYE_SQUINT_L/R`), furrowed brow, nose sneer, and impact jaw grimace.
    pub shove_pain: f32,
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
            speech_viseme: None,
            in_conversation: false,
            is_listening: false,
            head_turn_rate_rad_s: 0.0,
            fear_terror: 0.0,
            shove_pain: 0.0,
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
        let is_listening = live_on && matches!(rich.social_state, SocialState::ChatListen | SocialState::ArgueListen);
        let in_conversation = live_on
            && matches!(
                rich.social_state,
                SocialState::ChatTalk
                    | SocialState::ChatListen
                    | SocialState::ArgueTalk
                    | SocialState::ArgueListen
                    | SocialState::Laugh
                    | SocialState::Greeting
            );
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
            speech_viseme: None,
            in_conversation,
            is_listening,
            head_turn_rate_rad_s: 0.0,
            fear_terror: if live_on && rich.behavior.fear_terror.is_finite() {
                rich.behavior.fear_terror.clamp(0.0, 1.0)
            } else {
                0.0
            },
            shove_pain: if live_on && rich.behavior.shove_pain.is_finite() {
                rich.behavior.shove_pain.clamp(0.0, 1.0)
            } else {
                0.0
            },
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
    /// Additive micro-saccade + cognitive gaze-aversion offset `[yaw, pitch]` radians
    /// (zero when `--npc-live-motion` is off and no `speech_viseme` is active).
    pub gaze_offset_yaw_pitch: [f32; 2],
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
    /// Oral-cavity ambient occlusion drive `[0, 1]` derived from `AK_JAW_OPEN` and open speech
    /// visemes (suppressed by bilabial closure), consumed by `eo-render` to deepen mouth interior AO.
    pub mouth_open_ao: f32,
}

impl Default for FacialOutput {
    fn default() -> Self {
        Self {
            weights: [0.0; HERO_MORPH_WEIGHTS],
            eye_left_yaw_pitch: [0.0; 2],
            eye_right_yaw_pitch: [0.0; 2],
            gaze_offset_yaw_pitch: [0.0; 2],
            eyelid_cornea_track: [0.0; 4],
            scm_neck_tension: 0.0,
            jaw_open_rad: 0.0,
            blink: 0.0,
            pupil_dilation: 0.32,
            flush: 0.0,
            wrinkles: [0.0; 4],
            mouth_open_ao: 0.0,
        }
    }
}

/// Stateful per-NPC procedural facial & eye controller.
#[derive(Clone, Debug)]
pub struct FacialController {
    smoothed: [f32; HERO_MORPH_WEIGHTS],
    resting: f32,
    eye_left: [f32; 2],
    eye_right: [f32; 2],
    pupil: f32,
    flush: f32,
    scm_tension: f32,
    viseme_env: [f32; 15],
    gaze_offset: [f32; 2],
    prev_head_yaw: f32,
    was_speaking: bool,
    event_blink_timer: f32,
    last_event_blink_t: f64,
    initialized: bool,
}

impl Default for FacialController {
    fn default() -> Self {
        let mut viseme_env = [0.0f32; 15];
        viseme_env[VI_SIL] = 1.0;
        Self {
            smoothed: [0.0; HERO_MORPH_WEIGHTS],
            resting: 0.0,
            eye_left: [0.0; 2],
            eye_right: [0.0; 2],
            pupil: 0.32,
            flush: 0.0,
            scm_tension: 0.0,
            viseme_env,
            gaze_offset: [0.0; 2],
            prev_head_yaw: 0.0,
            was_speaking: false,
            event_blink_timer: -1.0,
            last_event_blink_t: -10.0,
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

/// Syllable viseme palette cycled deterministically during speech.
const SPEECH_PHONEMES: [usize; 12] = [
    VI_AA, VI_NN, VI_E, VI_SS, VI_O, VI_DD, VI_I, VI_PP, VI_RR, VI_U, VI_FF, VI_CH,
];

/// Deterministic fallback co-articulated speech viseme synthesis when `--npc-live-motion`
/// is active without an attached `eo-audio` stream.
fn synthesize_fallback_speech_viseme(
    seed: u64,
    t: f64,
    speak: f32,
    shouting: bool,
    anger: f32,
    valence: f32,
    surprise: f32,
) -> SpeechVisemeInput {
    let rate = if shouting { 5.2 } else { 4.1 };
    let syl_t = t * rate + hash_unit(seed, 51) as f64 * 17.0;
    let syl_idx = syl_t.floor() as u64;
    let frac = (syl_t - syl_idx as f64) as f32;
    let pause = hash_unit(seed, 500 + syl_idx / 6) < 0.16 && (syl_idx % 6) == 5;
    if pause {
        return SpeechVisemeInput {
            is_speaking: false,
            emotion_anger: anger,
            emotion_valence: valence,
            emotion_surprise: surprise,
            ..Default::default()
        };
    }

    let p0 = SPEECH_PHONEMES[(hash_u64(seed ^ syl_idx.wrapping_mul(31)) as usize) % SPEECH_PHONEMES.len()];
    let p1 = SPEECH_PHONEMES[(hash_u64(seed ^ (syl_idx + 1).wrapping_mul(31)) as usize) % SPEECH_PHONEMES.len()];
    // Anticipate the upcoming viseme across the final ~55 ms of the syllable (frac >= 0.72).
    let antic = ((frac - 0.72) / 0.28).clamp(0.0, 1.0);
    let antic_w = 0.5 - 0.5 * (antic * std::f32::consts::PI).cos();
    let core_env = (frac * std::f32::consts::PI).sin().powf(0.70) * speak;

    let mut vis = [0.0f32; 15];
    vis[p0] = (core_env * (1.0 - antic_w * 0.55)).clamp(0.0, 1.0);
    vis[p1] = vis[p1].max((speak * antic_w * 0.78).clamp(0.0, 1.0));

    let jaw_of = |v: usize| -> f32 {
        match v {
            VI_PP => 0.0,
            VI_FF | VI_SS => 0.10,
            VI_AA => 0.64,
            VI_O => 0.46,
            VI_E => 0.34,
            VI_I | VI_U => 0.24,
            _ => 0.18,
        }
    };
    let round_of = |v: usize| -> f32 {
        match v {
            VI_U => 0.94,
            VI_O => 0.86,
            VI_RR => 0.44,
            VI_CH => 0.26,
            _ => 0.0,
        }
    };
    let w0 = vis[p0];
    let w1 = vis[p1];
    let w_sum = (w0 + w1).max(1e-4);
    let mut jaw_open = (jaw_of(p0) * w0 + jaw_of(p1) * w1) / w_sum;
    let mut lip_round = (round_of(p0) * w0 + round_of(p1) * w1) / w_sum;
    if vis[VI_PP] > 0.15 {
        let seal = ((vis[VI_PP] - 0.15) / 0.85).clamp(0.0, 1.0);
        jaw_open *= 1.0 - 0.90 * seal;
        lip_round *= 1.0 - 0.70 * seal;
    }
    let is_stressed_syl = hash_unit(seed, 540 + syl_idx) > 0.52;
    let stress_beat = if is_stressed_syl {
        (core_env * (0.72 + 0.28 * anger.max(surprise))).clamp(0.0, 1.0)
    } else {
        (core_env * 0.24).clamp(0.0, 1.0)
    };
    let max_v = vis[1..].iter().copied().fold(0.0f32, f32::max);
    vis[VI_SIL] = (1.0 - max_v).clamp(0.0, 1.0);

    SpeechVisemeInput {
        visemes: vis,
        jaw_open: jaw_open.clamp(0.0, 1.0),
        lip_round: lip_round.clamp(0.0, 1.0),
        vocal_energy: core_env.clamp(0.0, 1.0),
        stress_beat,
        is_speaking: true,
        emotion_anger: anger,
        emotion_valence: valence,
        emotion_surprise: surprise,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum FacialRig {
    Crowd,
    LiveLids,
    Portrait,
    Resident { key: u64, strength: f32 },
}

impl FacialController {
    pub fn step(&mut self, inp: &FacialInput) -> FacialOutput {
        self.evaluate(inp, FacialRig::Crowd)
    }

    pub(crate) fn step_live_lids(&mut self, inp: &FacialInput) -> FacialOutput {
        self.evaluate(inp, FacialRig::LiveLids)
    }

    pub(crate) fn step_portrait(&mut self, inp: &FacialInput) -> FacialOutput {
        self.evaluate(inp, FacialRig::Portrait)
    }

    pub(crate) fn step_resident(
        &mut self,
        inp: &FacialInput,
        key: u64,
        strength: f32,
    ) -> FacialOutput {
        self.evaluate(inp, FacialRig::Resident { key, strength })
    }

    fn evaluate(&mut self, inp: &FacialInput, rig: FacialRig) -> FacialOutput {
        let portrait = matches!(rig, FacialRig::Portrait | FacialRig::Resident { .. });
        let mut target = [0.0f32; HERO_MORPH_WEIGHTS];
        let seed = inp.citizen_id;
        let t = inp.time;
        let dt = inp.dt.clamp(1e-4, 0.25);
        let live_on = crate::npc_live_motion::enabled();
        let has_viseme_in = inp.speech_viseme.is_some();
        let living_face = live_on || has_viseme_in;
        let fear_terror = if inp.fear_terror.is_finite() {
            inp.fear_terror.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let shove_pain = if inp.shove_pain.is_finite() {
            inp.shove_pain.clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Effective emotional state (incorporating optional SpeechVisemeInput emotions when present).
        let (eff_anger_in, eff_valence_in, eff_surprise_in) = if let Some(sv) = inp.speech_viseme {
            let a = inp.anger.max(sv.emotion_anger.clamp(0.0, 1.0));
            let v = if inp.valence.abs() > 1e-3 {
                inp.valence
            } else {
                sv.emotion_valence.clamp(-1.0, 1.0)
            };
            let s = inp.surprise.max(sv.emotion_surprise.clamp(0.0, 1.0));
            (a, v, s)
        } else {
            (inp.anger, inp.valence, inp.surprise)
        };

        let active_speaking_now = inp
            .speech_viseme
            .is_some_and(|sv| sv.is_speaking && sv.vocal_energy > 0.06)
            || inp.speaking > 0.08;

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
        let (mut blink_l, mut blink_r) = if inp.stare_lock || eff_anger_in > 0.72 {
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

        // 1b. Living conversation blink realism: natural blink triggered on utterance onset or
        //     brisk head-turn saccades (respecting a 1.15 s refractory cooldown; suppressed on glare/startle).
        let head_turn_vel = if inp.head_turn_rate_rad_s.abs() > 0.01 {
            inp.head_turn_rate_rad_s.abs()
        } else if self.initialized {
            ((inp.head_yaw_rad - self.prev_head_yaw) / dt).abs()
        } else {
            0.0
        };
        if living_face && !inp.stare_lock && eff_anger_in <= 0.72 && inp.startle < 0.30 {
            let utterance_onset = self.initialized && !self.was_speaking && active_speaking_now;
            let brisk_head_turn = self.initialized && head_turn_vel > 1.35;
            if (utterance_onset || brisk_head_turn) && (t - self.last_event_blink_t) > 1.15 {
                self.event_blink_timer = 0.0;
                self.last_event_blink_t = t;
            }
            if self.event_blink_timer >= 0.0 {
                let ev_bl = eval_blink_curve(self.event_blink_timer, 0.96);
                let ev_br = eval_blink_curve(self.event_blink_timer - 0.006, 0.95);
                blink_l = blink_l.max(ev_bl);
                blink_r = blink_r.max(ev_br);
                self.event_blink_timer += dt;
                if self.event_blink_timer > 0.19 {
                    self.event_blink_timer = -1.0;
                }
            }
        } else {
            self.event_blink_timer = -1.0;
        }
        self.prev_head_yaw = inp.head_yaw_rad;
        self.was_speaking = active_speaking_now;

        // 2. Binocular eye gaze (vergence onto look_target_local) + micro-saccades +
        //    (when living_face) conversational eye-contact hold & cognitive gaze aversion.
        const MAX_EYE_YAW_RAD: f32 = 0.175;
        let (sac_yaw, sac_pitch, gaze_off_want) = if inp.stare_lock {
            (0., 0., [0., 0.])
        } else if living_face {
            // Natural fixational micro-saccades every 0.4–1.2 s (mean ~0.78 s).
            let avg_fix_s = 0.62 + hash_unit(seed, 901) as f64 * 0.42;
            let fix_idx = (t / avg_fix_s).floor() as u64;
            let fix_local = (t - fix_idx as f64 * avg_fix_s) as f32;
            let hold_frac = 0.40 + hash_unit(seed, 905 + fix_idx) * 0.60;
            let eff_idx = if fix_local > (avg_fix_s as f32) * hold_frac {
                fix_idx.wrapping_add(1)
            } else {
                fix_idx
            };
            let in_conv = inp.in_conversation || active_speaking_now || inp.is_listening;
            // During conversations, micro-saccades scan partner's face triangle (left eye, right eye, mouth).
            let (base_sac_y, base_sac_p) = if in_conv && !inp.stare_lock {
                match (hash_u64(seed ^ eff_idx.wrapping_mul(131)) % 5) as u8 {
                    0 | 1 => (0.018, 0.004),  // partner left eye
                    2 | 3 => (-0.018, 0.004), // partner right eye
                    _ => (0.002, -0.014),     // mouth / bridge check
                }
            } else {
                (
                    (hash_unit(seed, 200 + eff_idx) - 0.5) * 0.036,
                    (hash_unit(seed, 300 + eff_idx) - 0.5) * 0.024,
                )
            };

            // Conversational eye-contact hold (2.2–4.0 s) + brief 0.35 s cognitive gaze-aversion
            // saccade when formulating/speaking (suppressed on startle or stare_lock).
            let mut aver_yaw = 0.0f32;
            let mut aver_pitch = 0.0f32;
            if in_conv && !inp.stare_lock && inp.startle < 0.25 && eff_anger_in < 0.72 {
                let hold_s = 2.2 + hash_unit(seed, 912) as f64 * 1.8; // 2.2..4.0 s eye contact hold
                let aver_dur = if active_speaking_now { 0.35f32 } else { 0.24f32 };
                let cycle_s = hold_s + aver_dur as f64;
                let phase_t = t + hash_unit(seed, 913) as f64 * (hold_s * 0.45);
                let cyc = (phase_t / cycle_s).floor() as u64;
                let loc = (phase_t - cyc as f64 * cycle_s) as f32;
                let aver_t = loc - hold_s as f32;
                if aver_t > 0.0 && aver_t < aver_dur {
                    // Smooth 55 ms ramp in/out across the 0.35 s aversion window.
                    let ramp = 0.055f32;
                    let env = if aver_t < ramp {
                        let u = aver_t / ramp;
                        u * u * (3.0 - 2.0 * u)
                    } else if aver_t > aver_dur - ramp {
                        let u = (aver_dur - aver_t) / ramp;
                        u * u * (3.0 - 2.0 * u)
                    } else {
                        1.0
                    };
                    let dir_sign = if hash_unit(seed, 920 + cyc) < 0.5 { 1.0f32 } else { -1.0 };
                    let mag = if active_speaking_now {
                        0.115 + hash_unit(seed, 930 + cyc) * 0.042 // ~6.6..9.0 deg cognitive glance
                    } else {
                        0.048 + hash_unit(seed, 930 + cyc) * 0.025 // subtle listener break
                    };
                    let vert = if active_speaking_now {
                        (hash_unit(seed, 940 + cyc) - 0.32) * 0.085
                    } else {
                        -0.025
                    };
                    aver_yaw = dir_sign * mag * env;
                    aver_pitch = vert * env;
                }
            }
            let sy = (base_sac_y + aver_yaw).clamp(-MAX_EYE_YAW_RAD, MAX_EYE_YAW_RAD);
            let sp = (base_sac_p + aver_pitch).clamp(-0.14, 0.13);
            (sy, sp, [sy, sp])
        } else {
            let saccade_hz = 2.1 + hash_unit(seed, 21) as f64 * 1.4;
            let sac_idx = (t * saccade_hz).floor() as u64;
            let sy = (hash_unit(seed, 200 + sac_idx) - 0.5) * 0.040; // +/- 1.15 deg
            let sp = (hash_unit(seed, 300 + sac_idx) - 0.5) * 0.028; // +/- 0.8 deg
            (sy, sp, [0.0, 0.0])
        };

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
            self.gaze_offset[k] = if living_face {
                self.gaze_offset[k] + (gaze_off_want[k] - self.gaze_offset[k]) * eye_alpha
            } else {
                0.0
            };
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
        let surprise_f = eff_surprise_in.clamp(0.0, 1.0);
        // A quiet live portrait needs a little upper lid travel along the
        // measured closure curve. Keep the authored rest on diagnostic,
        // conversational and expression controls, and on compact residents.
        let quiet_portrait = matches!(rig, FacialRig::Portrait) && live_on
            && !active_speaking_now && !inp.in_conversation && !inp.is_listening
            && !inp.shouting && !inp.laughing && inp.startle < 0.02
            && fear_terror < 0.02 && shove_pain < 0.02 && inp.smile < 0.02
            && eff_valence_in.abs() < 0.02 && eff_anger_in < 0.02;
        let rest_lid_base = if (portrait && !quiet_portrait) || inp.stare_lock || eff_anger_in > 0.72 {
            0.0
        } else {
            let calm = (1.0 - surprise_f * 1.4).clamp(0.0, 1.0)
                * (1.0 - ((eff_anger_in - 0.35).max(0.0) / 0.37).clamp(0.0, 1.0));
            (0.075 + hash_unit(seed, 47) * 0.025) * calm
        };
        let rest_lid_l = (rest_lid_base * (1.0 - look_up_l * 0.85)).max(0.0);
        let rest_lid_r = (rest_lid_base * (1.0 - look_up_r * 0.85)).max(0.0);
        let lat_lid_droop = if inp.stare_lock || eff_anger_in > 0.72 { 0.0 } else { 0.035 };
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
        let anger = eff_anger_in.clamp(0.0, 1.0);
        let smile = inp.smile.max(eff_valence_in.max(0.0) * 0.65).clamp(0.0, 1.0);
        let sneer = inp.sneer.max((anger - 0.35).max(0.0) * 0.85).clamp(0.0, 1.0);
        let sadness = inp.sadness.max((-eff_valence_in - anger * 0.5).max(0.0) * 0.7).clamp(0.0, 1.0);
        let surprise = eff_surprise_in.clamp(0.0, 1.0);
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

        // 3d. Living conversation asymmetric micro-smirk & contemplative brow knit (opt-in).
        if living_face && (inp.in_conversation || active_speaking_now || inp.is_listening) {
            let smirk_left = hash_unit(seed, 951) < 0.5;
            if (eff_valence_in > 0.10 || smile > 0.14) && anger < 0.28 {
                let pulse = 0.65 + 0.35 * ((t * 0.42 + hash_unit(seed, 952) as f64 * 6.28).sin() as f32);
                let smirk = (eff_valence_in.max(smile) * 0.14 * pulse).clamp(0.0, 0.16);
                if smirk_left {
                    target[AK_MOUTH_SMILE_L] = (target[AK_MOUTH_SMILE_L] + smirk).min(1.0);
                    target[AK_MOUTH_DIMPLE_L] = (target[AK_MOUTH_DIMPLE_L] + smirk * 0.75).min(1.0);
                    target[AK_MOUTH_SMILE_R] = (target[AK_MOUTH_SMILE_R] + smirk * 0.28).min(1.0);
                } else {
                    target[AK_MOUTH_SMILE_R] = (target[AK_MOUTH_SMILE_R] + smirk).min(1.0);
                    target[AK_MOUTH_DIMPLE_R] = (target[AK_MOUTH_DIMPLE_R] + smirk * 0.75).min(1.0);
                    target[AK_MOUTH_SMILE_L] = (target[AK_MOUTH_SMILE_L] + smirk * 0.28).min(1.0);
                }
            }
            if inp.tension > 0.12 || eff_valence_in < -0.06 || (inp.is_listening && inp.startle < 0.15) {
                let knit = (inp.tension * 0.16 + (-eff_valence_in).max(0.0) * 0.14 + if inp.is_listening { 0.06 } else { 0.0 })
                    .clamp(0.0, 0.24);
                let l_bias = if smirk_left { 1.18 } else { 0.82 };
                let r_bias = 2.0 - l_bias;
                target[AK_BROW_DOWN_L] = (target[AK_BROW_DOWN_L] + knit * l_bias).min(1.0);
                target[AK_BROW_DOWN_R] = (target[AK_BROW_DOWN_R] + knit * r_bias).min(1.0);
                target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + knit * 0.45).min(1.0);
            }
        }

        // 3e. Acute robbery fear / terror & physical shove-impact pain micro-expressions.
        //     Strictly zero effect when both drives are 0.0 (bit-exact baseline off-parity).
        let mut fear_pupil_boost = 0.0f32;
        if fear_terror > 0.01 {
            // Physiological 11.2..13.8 Hz adrenaline lip & jaw micro-tremor.
            let f_trem = 11.2 + hash_unit(seed, 971) * 2.6;
            let trem_wave = ((t as f32) * f_trem * std::f32::consts::TAU + hash_unit(seed, 972) * 6.283).sin();
            let lip_trem = fear_terror * (0.045 + 0.045 * trem_wave);
            let jaw_trem = fear_terror * (0.19 + 0.060 * (0.5 + 0.5 * trem_wave));

            target[AK_EYE_WIDE_L] = (target[AK_EYE_WIDE_L] + fear_terror * 0.86).min(1.0);
            target[AK_EYE_WIDE_R] = (target[AK_EYE_WIDE_R] + fear_terror * 0.86).min(1.0);
            target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + fear_terror * 0.88).min(1.0);
            target[AK_BROW_OUTER_UP_L] = (target[AK_BROW_OUTER_UP_L] + fear_terror * 0.34).min(1.0);
            target[AK_BROW_OUTER_UP_R] = (target[AK_BROW_OUTER_UP_R] + fear_terror * 0.34).min(1.0);
            target[AK_MOUTH_STRETCH_L] = (target[AK_MOUTH_STRETCH_L] + fear_terror * (0.74 + asym * 0.25) + lip_trem).clamp(0.0, 1.0);
            target[AK_MOUTH_STRETCH_R] = (target[AK_MOUTH_STRETCH_R] + fear_terror * (0.74 - asym * 0.25) + lip_trem).clamp(0.0, 1.0);
            target[AK_MOUTH_FROWN_L] = (target[AK_MOUTH_FROWN_L] + fear_terror * 0.34).min(1.0);
            target[AK_MOUTH_FROWN_R] = (target[AK_MOUTH_FROWN_R] + fear_terror * 0.34).min(1.0);
            target[AK_MOUTH_LOWER_DOWN_L] = (target[AK_MOUTH_LOWER_DOWN_L] + fear_terror * 0.22 + lip_trem * 0.8).clamp(0.0, 1.0);
            target[AK_MOUTH_LOWER_DOWN_R] = (target[AK_MOUTH_LOWER_DOWN_R] + fear_terror * 0.22 + lip_trem * 0.8).clamp(0.0, 1.0);
            target[AK_JAW_OPEN] = (target[AK_JAW_OPEN] + jaw_trem).min(0.92);
            let fear_drape_cut = (1.0 - fear_terror * 1.6).clamp(0.0, 1.0);
            target[AK_EYE_BLINK_L] = blink_l.max(target[AK_EYE_BLINK_L] * fear_drape_cut);
            target[AK_EYE_BLINK_R] = blink_r.max(target[AK_EYE_BLINK_R] * fear_drape_cut);
            fear_pupil_boost = fear_terror * 0.14;
        }
        if shove_pain > 0.01 {
            // Wincing eye squint, furrowed brow, nose scrunch, and impact jaw grimace.
            target[AK_EYE_SQUINT_L] = (target[AK_EYE_SQUINT_L] + shove_pain * (0.84 + asym * 0.25)).clamp(0.0, 1.0);
            target[AK_EYE_SQUINT_R] = (target[AK_EYE_SQUINT_R] + shove_pain * (0.84 - asym * 0.25)).clamp(0.0, 1.0);
            target[AK_CHEEK_SQUINT_L] = (target[AK_CHEEK_SQUINT_L] + shove_pain * 0.60).min(1.0);
            target[AK_CHEEK_SQUINT_R] = (target[AK_CHEEK_SQUINT_R] + shove_pain * 0.60).min(1.0);
            target[AK_EYE_BLINK_L] = target[AK_EYE_BLINK_L].max((shove_pain * 0.42).clamp(0.0, 0.72));
            target[AK_EYE_BLINK_R] = target[AK_EYE_BLINK_R].max((shove_pain * 0.42).clamp(0.0, 0.72));
            target[AK_BROW_DOWN_L] = (target[AK_BROW_DOWN_L] + shove_pain * 0.78).min(1.0);
            target[AK_BROW_DOWN_R] = (target[AK_BROW_DOWN_R] + shove_pain * 0.78).min(1.0);
            target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + shove_pain * 0.34).min(1.0);
            target[AK_NOSE_SNEER_L] = (target[AK_NOSE_SNEER_L] + shove_pain * 0.56).min(1.0);
            target[AK_NOSE_SNEER_R] = (target[AK_NOSE_SNEER_R] + shove_pain * 0.56).min(1.0);
            target[AK_MOUTH_STRETCH_L] = (target[AK_MOUTH_STRETCH_L] + shove_pain * 0.56).min(1.0);
            target[AK_MOUTH_STRETCH_R] = (target[AK_MOUTH_STRETCH_R] + shove_pain * 0.56).min(1.0);
            target[AK_MOUTH_UPPER_UP_L] = (target[AK_MOUTH_UPPER_UP_L] + shove_pain * 0.44).min(1.0);
            target[AK_MOUTH_UPPER_UP_R] = (target[AK_MOUTH_UPPER_UP_R] + shove_pain * 0.44).min(1.0);
            target[AK_MOUTH_FROWN_L] = (target[AK_MOUTH_FROWN_L] + shove_pain * 0.45).min(1.0);
            target[AK_MOUTH_FROWN_R] = (target[AK_MOUTH_FROWN_R] + shove_pain * 0.45).min(1.0);
            target[AK_JAW_OPEN] = (target[AK_JAW_OPEN] + shove_pain * 0.34).min(0.92);
        }

        // 4. Co-articulated 15-viseme lip-sync (audio-synced or fallback) + legacy oscillator when off.
        let speak = inp.speaking.clamp(0.0, 1.0);
        if inp.laughing {
            let laugh_osc = 0.5 + 0.5 * (t as f32 * 22.0 + hash_unit(seed, 41) * 6.28).sin();
            target[AK_JAW_OPEN] = (target[AK_JAW_OPEN] + 0.30 + 0.35 * laugh_osc).min(0.85);
            target[VI_AA] = 0.45 * laugh_osc;
            target[AK_CHEEK_SQUINT_L] = (target[AK_CHEEK_SQUINT_L] + 0.25).min(1.0);
            target[AK_CHEEK_SQUINT_R] = (target[AK_CHEEK_SQUINT_R] + 0.25).min(1.0);
            if portrait {
                // Let the expression filter ease the laugh in and out. The jaw
                // can oscillate with each breath while the cheeks stay raised.
                for i in 0..2 {
                    let strength = smile * (1.0 - target[AK_EYE_WIDE_L + i]);
                    target[AK_EYE_SQUINT_L + i] = target[AK_EYE_SQUINT_L + i].max(0.53 * strength);
                    target[AK_NOSE_SNEER_L + i] = target[AK_NOSE_SNEER_L + i].max(0.19 * strength);
                    target[AK_MOUTH_UPPER_UP_L + i] = target[AK_MOUTH_UPPER_UP_L + i].max(0.13 * strength);
                }
            }
        } else if living_face {
            let raw_sv = if let Some(sv) = inp.speech_viseme {
                sv
            } else if speak > 0.04 {
                synthesize_fallback_speech_viseme(seed, t, speak, inp.shouting, anger, eff_valence_in, surprise)
            } else {
                SpeechVisemeInput::default()
            };

            // Asymmetric co-articulation envelope (fast 28 ms onset for crisp consonants/bilabials,
            // smooth 58 ms carryover decay for natural vowel release).
            let atk_a = if self.initialized { 1.0 - (-dt / 0.028).exp() } else { 1.0 };
            let dec_a = if self.initialized { 1.0 - (-dt / 0.058).exp() } else { 1.0 };
            for k in 0..15 {
                let want = if raw_sv.is_speaking {
                    raw_sv.visemes[k].clamp(0.0, 1.0)
                } else if k == VI_SIL {
                    1.0
                } else {
                    0.0
                };
                let a = if want >= self.viseme_env[k] { atk_a } else { dec_a };
                self.viseme_env[k] = (self.viseme_env[k] + (want - self.viseme_env[k]) * a).clamp(0.0, 1.0);
            }

            let voiced_peak = self.viseme_env[1..].iter().copied().fold(0.0f32, f32::max);
            if raw_sv.is_speaking || voiced_peak > 0.015 {
                let pp = self.viseme_env[VI_PP];
                let ff = self.viseme_env[VI_FF];
                let vaa = self.viseme_env[VI_AA];
                let ve = self.viseme_env[VI_E];
                let vi = self.viseme_env[VI_I];
                let vo = self.viseme_env[VI_O];
                let vu = self.viseme_env[VI_U];
                let vs = self.viseme_env[VI_SS];
                let vr = self.viseme_env[VI_RR];

                // Bilabial VI_PP crisply suppresses overlapping vowel carryover so lips visibly seal.
                let pp_seal = ((pp - 0.12) / 0.88).clamp(0.0, 1.0);
                for k in 1..15 {
                    let mut w = self.viseme_env[k];
                    if matches!(k, VI_AA | VI_E | VI_I | VI_O | VI_U) {
                        w *= 1.0 - 0.80 * pp_seal;
                    }
                    target[k] = w.clamp(0.0, 1.0);
                }
                let active_max = target[1..15].iter().copied().fold(0.0f32, f32::max);
                target[VI_SIL] = (1.0 - active_max).clamp(0.0, 1.0);

                let energy = if raw_sv.is_speaking {
                    raw_sv.vocal_energy.clamp(0.0, 1.0).max(voiced_peak * 0.65)
                } else {
                    voiced_peak * 0.55
                };
                let shout_scale = if inp.shouting { 1.18 } else { 0.82 };
                let raw_jaw = raw_sv
                    .jaw_open
                    .clamp(0.0, 1.0)
                    .max(vaa * 0.62 + vo * 0.44 + ve * 0.30 + vi * 0.22 + vu * 0.20);
                let jaw_eff = (raw_jaw * (0.45 + 0.55 * energy) * shout_scale * (1.0 - 0.90 * pp_seal)).clamp(0.0, 0.88);
                target[AK_JAW_OPEN] = target[AK_JAW_OPEN].max(jaw_eff);
                if pp_seal > 0.02 {
                    target[AK_JAW_OPEN] *= 1.0 - 0.85 * pp_seal;
                    target[AK_MOUTH_CLOSE] = target[AK_MOUTH_CLOSE].max((pp_seal * 0.88).clamp(0.0, 1.0));
                    target[AK_MOUTH_PRESS_L] = target[AK_MOUTH_PRESS_L].max((pp_seal * 0.56).clamp(0.0, 1.0));
                    target[AK_MOUTH_PRESS_R] = target[AK_MOUTH_PRESS_R].max((pp_seal * 0.56).clamp(0.0, 1.0));
                }

                // Labiodental VI_FF tucks lower lip lightly against upper teeth.
                if ff > 0.04 {
                    target[AK_MOUTH_ROLL_LOWER] = target[AK_MOUTH_ROLL_LOWER].max((ff * 0.58).clamp(0.0, 1.0));
                    target[AK_MOUTH_UPPER_UP_L] = target[AK_MOUTH_UPPER_UP_L].max((ff * 0.24).clamp(0.0, 1.0));
                    target[AK_MOUTH_UPPER_UP_R] = target[AK_MOUTH_UPPER_UP_R].max((ff * 0.24).clamp(0.0, 1.0));
                }

                // Rounded vowels (VI_O / VI_U / VI_RR + lip_round) drive mouthFunnel & mouthPucker.
                let lip_round = raw_sv
                    .lip_round
                    .clamp(0.0, 1.0)
                    .max(vo * 0.86 + vu * 0.96 + vr * 0.40)
                    * (1.0 - 0.72 * pp_seal);
                if lip_round > 0.02 {
                    target[AK_MOUTH_FUNNEL] = target[AK_MOUTH_FUNNEL].max((lip_round * 0.74 + vo * 0.26).clamp(0.0, 0.92));
                    target[AK_MOUTH_PUCKER] = target[AK_MOUTH_PUCKER].max((lip_round * 0.62 + vu * 0.36).clamp(0.0, 0.92));
                }

                // Spread vowels/sibilants (VI_E / VI_I / VI_SS) lightly widen mouth corners.
                let spread = ((ve * 0.30 + vi * 0.38 + vs * 0.22) * (1.0 - 0.70 * pp_seal)).clamp(0.0, 0.48);
                if spread > 0.02 {
                    target[AK_MOUTH_STRETCH_L] = target[AK_MOUTH_STRETCH_L].max(spread);
                    target[AK_MOUTH_STRETCH_R] = target[AK_MOUTH_STRETCH_R].max(spread);
                }

                // Open vowels gently depress lower lip.
                let lower_dn = ((vaa * 0.34 + vo * 0.20) * energy * (1.0 - 0.85 * pp_seal)).clamp(0.0, 0.65);
                if lower_dn > 0.02 {
                    target[AK_MOUTH_LOWER_DOWN_L] = target[AK_MOUTH_LOWER_DOWN_L].max(lower_dn);
                    target[AK_MOUTH_LOWER_DOWN_R] = target[AK_MOUTH_LOWER_DOWN_R].max(lower_dn);
                }

                // Vocal stress peak upper-face coupling (browInnerUp, browOuterUp, cheekSquint —
                // or browDown + noseSneer when angry!).
                let stress = (raw_sv.stress_beat.clamp(0.0, 1.0) * energy).clamp(0.0, 1.0);
                if stress > 0.03 {
                    let lift_gate = (1.0 - anger * 0.70).clamp(0.15, 1.0);
                    let brow_in = stress * (0.28 + 0.14 * surprise) * lift_gate;
                    let brow_out = stress * 0.24 * lift_gate;
                    target[AK_BROW_INNER_UP] = (target[AK_BROW_INNER_UP] + brow_in).min(1.0);
                    target[AK_BROW_OUTER_UP_L] = (target[AK_BROW_OUTER_UP_L] + brow_out * (1.0 + asym * 0.45)).min(1.0);
                    target[AK_BROW_OUTER_UP_R] = (target[AK_BROW_OUTER_UP_R] + brow_out * (1.0 - asym * 0.45)).min(1.0);

                    let cheek_boost = stress * (0.18 + 0.18 * eff_valence_in.max(0.0));
                    target[AK_CHEEK_SQUINT_L] = (target[AK_CHEEK_SQUINT_L] + cheek_boost).min(1.0);
                    target[AK_CHEEK_SQUINT_R] = (target[AK_CHEEK_SQUINT_R] + cheek_boost).min(1.0);

                    if anger > 0.30 {
                        let ang_s = stress * anger;
                        target[AK_BROW_DOWN_L] = (target[AK_BROW_DOWN_L] + ang_s * 0.24).min(1.0);
                        target[AK_BROW_DOWN_R] = (target[AK_BROW_DOWN_R] + ang_s * 0.24).min(1.0);
                        target[AK_NOSE_SNEER_L] = (target[AK_NOSE_SNEER_L] + ang_s * 0.14).min(1.0);
                        target[AK_NOSE_SNEER_R] = (target[AK_NOSE_SNEER_R] + ang_s * 0.14).min(1.0);
                    }
                }
            } else {
                target[VI_SIL] = 1.0;
            }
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
                )
                || (living_face
                    && matches!(
                        i,
                        AK_MOUTH_CLOSE
                            | AK_MOUTH_FUNNEL
                            | AK_MOUTH_PUCKER
                            | AK_MOUTH_PRESS_L
                            | AK_MOUTH_PRESS_R
                            | AK_MOUTH_ROLL_LOWER
                            | AK_MOUTH_LOWER_DOWN_L
                            | AK_MOUTH_LOWER_DOWN_R
                            | AK_MOUTH_STRETCH_L
                            | AK_MOUTH_STRETCH_R
                    ))
                || ((fear_terror > 0.01 || shove_pain > 0.01)
                    && matches!(
                        i,
                        AK_EYE_WIDE_L
                            | AK_EYE_WIDE_R
                            | AK_EYE_SQUINT_L
                            | AK_EYE_SQUINT_R
                            | AK_BROW_INNER_UP
                            | AK_BROW_DOWN_L
                            | AK_BROW_DOWN_R
                            | AK_MOUTH_STRETCH_L
                            | AK_MOUTH_STRETCH_R
                            | AK_MOUTH_LOWER_DOWN_L
                            | AK_MOUTH_LOWER_DOWN_R
                    ));
            let mut a = if is_fast { fast_a } else { slow_a };
            let delta = target[i] - self.smoothed[i];
            if rig != FacialRig::Crowd && self.initialized {
                if portrait && i == AK_JAW_OPEN {
                    // A social event can switch off during a wide vowel.
                    // Limit the fitted jaw's travel to five ranges per
                    // second, keeping the rapid tongue and lip response.
                    a = a.min((5.0 * dt) / delta.abs().max(1e-4));
                } else if matches!(i, AK_EYE_BLINK_L | AK_EYE_BLINK_R) {
                    // The blink curve already eases to a 25 ms closure.
                    // A second 45 ms filter would never let the lids meet.
                    let blink = if i == AK_EYE_BLINK_L { blink_l } else { blink_r };
                    if blink > 0. || self.smoothed[i] > 0.4 {
                        a = if delta > 0. { 1. } else { 1. - (-dt / 0.018).exp() };
                    }
                }
            }
            self.smoothed[i] = (self.smoothed[i] + delta * a).clamp(0.0, 1.0);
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
        let want_pupil = (0.20 + dark_t * 0.38 + (inp.arousal.max(anger)) * 0.12 + live_pupil_boost + fear_pupil_boost).clamp(0.18, 0.72);
        let pupil_a = if self.initialized { 1.0 - (-dt / 0.25).exp() } else { 1.0 };
        self.pupil += (want_pupil - self.pupil) * pupil_a;

        // 6. Physiological hemoglobin flush (slow vascular response ~1.2 s; fear drives adrenaline pallor).
        let want_flush = if fear_terror > 0.01 {
            (inp.flush_drive.max(anger * 0.75 + inp.arousal * 0.20) - inp.cold_fog * 0.25 - fear_terror * 0.34).clamp(-0.45, 1.0)
        } else {
            (inp.flush_drive.max(anger * 0.75 + inp.arousal * 0.20) - inp.cold_fog * 0.25).clamp(-0.30, 1.0)
        };
        let flush_a = if self.initialized { 1.0 - (-dt / 1.0).exp() } else { 1.0 };
        self.flush += (want_flush - self.flush) * flush_a;

        self.initialized = true;

        let mut weights = self.smoothed;
        // Keep the resting contribution separate from the authored smile.
        // Bilabial contact can then suppress only the former.
        if let FacialRig::Resident { key, strength } = rig {
            let expression = smile.max(anger).max(sadness).max(surprise).max(sneer)
                .max(inp.startle).max(inp.tension).max(fear_terror).max(shove_pain);
            let quiet = !inp.stare_lock && !inp.laughing && !inp.shouting
                && !inp.in_conversation && !inp.is_listening
                && !active_speaking_now && !has_viseme_in;
            let rest = if quiet { (1. - 8. * expression).clamp(0., 1.) } else { 0. };
            self.resting += (rest - self.resting) * slow_a;
            let tone = strength * self.resting;
            if tone > 0. {
                // The compact heads lack outer brow and isolated squint shapes.
                let brow = 0.19 * hash_unit(key, 0xB2E3) * tone;
                let lids = (0.026 + 0.11 * hash_unit(key, 0xB2E4)) * tone;
                let contact = weights[VI_PP].max(weights[AK_MOUTH_CLOSE]);
                let lift = hash_unit(key, 0xB2E1);
                let side = hash_unit(key, 0xB2E2) - 0.5;
                let corners = 0.12 * lift * lift * tone * (1. - 2. * contact).max(0.);
                weights[AK_BROW_INNER_UP] = weights[AK_BROW_INNER_UP].max(brow);
                for (i, sign) in [1., -1.].into_iter().enumerate() {
                    let corner = corners * (1. + 0.60 * sign * side);
                    weights[AK_MOUTH_SMILE_L + i] = weights[AK_MOUTH_SMILE_L + i].max(corner);
                    let blink = &mut weights[AK_EYE_BLINK_L + i];
                    *blink += (1. - *blink) * lids;
                }
            }
        } else {
            self.resting = 0.;
        }

        let brow_furrow = 0.5 * (weights[AK_BROW_DOWN_L] + weights[AK_BROW_DOWN_R]);
        let smile_crows = (0.5 * (weights[AK_MOUTH_SMILE_L] + weights[AK_MOUTH_SMILE_R]))
            .max(0.5 * (weights[AK_CHEEK_SQUINT_L] + weights[AK_CHEEK_SQUINT_R]));
        let nose_sneer = 0.5 * (weights[AK_NOSE_SNEER_L] + weights[AK_NOSE_SNEER_R]);
        let forehead_raise = weights[AK_BROW_INNER_UP]
            .max(0.5 * (weights[AK_BROW_OUTER_UP_L] + weights[AK_BROW_OUTER_UP_R]));

        // Subtle rigid jaw bone assist complements the morph targets (clamped <= 14 deg).
        let jaw_open_rad = self.smoothed[AK_JAW_OPEN] * 0.22;

        // Oral-cavity ambient occlusion drive `[0, 1]` derived from jaw opening + open visemes,
        // attenuated cleanly when bilabial closure (`VI_PP` / `AK_MOUTH_CLOSE`) seals the lips.
        // Stays strictly `0.0` when `--npc-live-motion` is off and no opt-in viseme/fear/pain drive is active.
        let mouth_open_ao = if living_face || fear_terror > 0.01 || shove_pain > 0.01 {
            let open_vis = (self.smoothed[VI_AA] * 0.90
                + self.smoothed[VI_O] * 0.72
                + self.smoothed[VI_E] * 0.48
                + self.smoothed[VI_U] * 0.42
                + self.smoothed[VI_I] * 0.30)
                .clamp(0.0, 1.0);
            let lip_part = (self.smoothed[AK_JAW_OPEN] * 0.95)
                .max(open_vis * 0.82)
                .max(0.5 * (self.smoothed[AK_MOUTH_LOWER_DOWN_L] + self.smoothed[AK_MOUTH_LOWER_DOWN_R]) * 0.55);
            let close_suppress = (1.0 - self.smoothed[AK_MOUTH_CLOSE] * 0.90 - self.smoothed[VI_PP] * 0.65).clamp(0.0, 1.0);
            (lip_part * close_suppress).clamp(0.0, 1.0)
        } else {
            0.0
        };

        FacialOutput {
            weights,
            eye_left_yaw_pitch: self.eye_left,
            eye_right_yaw_pitch: self.eye_right,
            gaze_offset_yaw_pitch: self.gaze_offset,
            eyelid_cornea_track,
            scm_neck_tension: self.scm_tension,
            jaw_open_rad,
            blink: weights[AK_EYE_BLINK_L].max(weights[AK_EYE_BLINK_R]),
            pupil_dilation: self.pupil,
            flush: self.flush,
            wrinkles: [brow_furrow, smile_crows, nose_sneer, forehead_raise],
            mouth_open_ao,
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
    fn live_lids_preserve_bilateral_closure_without_changing_speech_or_gaze() {
        for id in [49, 46, 6, 310] {
            for fps in [30, 60, 120] {
                let mut crowd = FacialController::default();
                let mut live_lids = FacialController::default();
                let mut closed = false;
                for frame in 0..fps * 12 {
                    let input = FacialInput {
                        citizen_id: id,
                        time: frame as f64 / fps as f64,
                        dt: 1.0 / fps as f32,
                        look_target_local: Some(Vec3::new(0.13, -0.09, 1.12)),
                        ..Default::default()
                    };
                    let base = crowd.step(&input);
                    let live = live_lids.step_live_lids(&input);
                    assert_eq!(base.eye_left_yaw_pitch, live.eye_left_yaw_pitch);
                    assert_eq!(base.eye_right_yaw_pitch, live.eye_right_yaw_pitch);
                    assert_eq!(base.pupil_dilation, live.pupil_dilation);
                    assert_eq!(base.jaw_open_rad, live.jaw_open_rad);
                    for i in 0..HERO_MORPH_WEIGHTS {
                        if i != AK_EYE_BLINK_L && i != AK_EYE_BLINK_R {
                            assert_eq!(base.weights[i], live.weights[i]);
                        }
                    }
                    closed |= live.weights[AK_EYE_BLINK_L].min(live.weights[AK_EYE_BLINK_R]) > 0.95;
                }
                assert!(closed, "both lids must meet at {fps} Hz for {id}");
            }
        }
    }

    #[test]
    fn a_locked_stare_preserves_binocular_vergence_without_inventing_a_glance() {
        let mut controller = FacialController::default();
        for tick in 0..180 {
            let f = controller.step_portrait(&FacialInput {
                citizen_id: 42,
                time: tick as f64 / 60.,
                dt: 1. / 60.,
                stare_lock: true,
                look_target_local: Some(Vec3::new(0., 0., 1.2)),
                ..Default::default()
            });
            assert_eq!(f.gaze_offset_yaw_pitch, [0.; 2]);
            assert!(f.eye_left_yaw_pitch[0] < 0. && f.eye_right_yaw_pitch[0] > 0.);
            assert_eq!(f.eye_left_yaw_pitch[1], 0.);
            assert_eq!(f.eye_right_yaw_pitch[1], 0.);
            assert_eq!(f.blink, 0.);
        }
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

        // Regression for #101: extreme 70-deg off-axis gaze clamps cleanly within the painted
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

    #[test]
    fn speech_viseme_timeline_coarticulation_and_bilabial_closure() {
        // Contains VI_PP ("mama", "pay"), VI_AA ("mama"), VI_FF ("fog", "coffee"), VI_O ("fog", "oh"), VI_U ("too").
        let tl = SpeechVisemeTimeline::from_text("Oh mama, pay for coffee too!", 1.0, 0.0, 0.35, 0.15);
        assert!(tl.duration_s() > 1.2 && tl.duration_s() < 4.5, "duration={:.2}s", tl.duration_s());

        // 40–70 ms anticipatory co-articulation before t = 0.0 begins shaping the opening "Oh" (VI_O)!
        let pre = tl.sample(-0.030);
        assert!(pre.visemes[VI_O] > 0.15 && pre.lip_round > 0.15, "anticipation before t=0: {pre:?}");

        let frames = tl.sample_60hz();
        let mut max_pp = 0.0f32;
        let mut min_jaw_at_pp = 1.0f32;
        let mut max_aa = 0.0f32;
        let mut max_jaw_at_aa = 0.0f32;
        let mut max_o = 0.0f32;
        let mut max_ff = 0.0f32;
        let mut max_u = 0.0f32;
        let mut max_round = 0.0f32;
        let mut max_stress = 0.0f32;
        for f in &frames {
            max_pp = max_pp.max(f.visemes[VI_PP]);
            if f.visemes[VI_PP] > 0.75 {
                min_jaw_at_pp = min_jaw_at_pp.min(f.jaw_open);
            }
            max_aa = max_aa.max(f.visemes[VI_AA]);
            if f.visemes[VI_AA] > 0.75 {
                max_jaw_at_aa = max_jaw_at_aa.max(f.jaw_open);
            }
            max_o = max_o.max(f.visemes[VI_O]);
            max_ff = max_ff.max(f.visemes[VI_FF]);
            max_u = max_u.max(f.visemes[VI_U]);
            max_round = max_round.max(f.lip_round);
            max_stress = max_stress.max(f.stress_beat);
        }
        assert!(max_pp > 0.85, "bilabial VI_PP peak: {max_pp}");
        assert!(min_jaw_at_pp < 0.12, "crisp bilabial VI_PP closure must close jaw: {min_jaw_at_pp}");
        assert!(max_aa > 0.85 && max_jaw_at_aa > 0.45, "open VI_AA peak={max_aa} jaw={max_jaw_at_aa}");
        assert!(max_o > 0.85 && max_u > 0.80 && max_round > 0.75, "rounded O/U: o={max_o} u={max_u} r={max_round}");
        assert!(max_ff > 0.85, "labiodental VI_FF peak: {max_ff}");
        assert!(max_stress > 0.75, "prosodic stress beat peak: {max_stress}");

        // After utterance completes, timeline returns cleanly to VI_SIL.
        let tail = tl.sample(tl.duration_s() + 0.25);
        assert!(!tail.is_speaking && tail.visemes[VI_SIL] > 0.99 && tail.jaw_open == 0.0);
    }

    #[test]
    fn facial_controller_audio_viseme_arkit_coupling_and_conversation_eyes() {
        let tl = SpeechVisemeTimeline::from_text("Wait—did you pay for coffee before the fog?!", 1.0, 0.0, 0.35, 0.25);
        let mut fc = FacialController::default();
        let dt = 1.0f32 / 60.0;

        let mut peak_mouth_close = 0.0f32;
        let mut peak_jaw_open = 0.0f32;
        let mut peak_funnel = 0.0f32;
        let mut peak_pucker = 0.0f32;
        let mut peak_roll_lower = 0.0f32;
        let mut peak_brow_in = 0.0f32;
        let mut peak_brow_out = 0.0f32;
        let mut peak_cheek_sq = 0.0f32;
        let mut onset_blink_seen = false;
        let mut aversion_yaw_max = 0.0f32;
        let mut eye_contact_hold_frames = 0usize;

        // 0.30 s silence, then full utterance, then 3.5 s sustained speaking to span eye-contact hold + 0.35 s aversion!
        for step in 0..360 {
            let t = step as f64 * dt as f64;
            let sv = if step < 18 {
                SpeechVisemeInput::default()
            } else {
                let ut = ((step - 18) as f32 * dt) % (tl.duration_s() + 0.05);
                tl.sample(ut)
            };
            let out = fc.step(&FacialInput {
                citizen_id: 4040,
                time: t,
                dt,
                valence: 0.30,
                look_target_local: Some(Vec3::new(0.0, 0.0, 1.3)),
                speech_viseme: Some(sv),
                in_conversation: true,
                ..Default::default()
            });
            if (18..36).contains(&step) && out.blink > 0.45 {
                onset_blink_seen = true;
            }
            peak_mouth_close = peak_mouth_close.max(out.weights[AK_MOUTH_CLOSE]);
            peak_jaw_open = peak_jaw_open.max(out.weights[AK_JAW_OPEN]);
            peak_funnel = peak_funnel.max(out.weights[AK_MOUTH_FUNNEL]);
            peak_pucker = peak_pucker.max(out.weights[AK_MOUTH_PUCKER]);
            peak_roll_lower = peak_roll_lower.max(out.weights[AK_MOUTH_ROLL_LOWER]);
            peak_brow_in = peak_brow_in.max(out.weights[AK_BROW_INNER_UP]);
            peak_brow_out = peak_brow_out.max(out.weights[AK_BROW_OUTER_UP_L].max(out.weights[AK_BROW_OUTER_UP_R]));
            peak_cheek_sq = peak_cheek_sq.max(out.weights[AK_CHEEK_SQUINT_L].max(out.weights[AK_CHEEK_SQUINT_R]));

            let off_yaw = out.gaze_offset_yaw_pitch[0].abs();
            aversion_yaw_max = aversion_yaw_max.max(off_yaw);
            if step >= 18 && off_yaw < 0.035 {
                eye_contact_hold_frames += 1;
            }
            assert!(out.eye_left_yaw_pitch[0].abs() <= 0.176);
            assert!(out.eye_right_yaw_pitch[0].abs() <= 0.176);
        }

        assert!(peak_mouth_close > 0.45, "bilabial VI_PP drives AK_MOUTH_CLOSE: {peak_mouth_close}");
        assert!(peak_jaw_open > 0.30, "open vowels drive AK_JAW_OPEN: {peak_jaw_open}");
        assert!(peak_funnel > 0.45 && peak_pucker > 0.40, "rounded vowels drive funnel={peak_funnel} pucker={peak_pucker}");
        assert!(peak_roll_lower > 0.25, "labiodental VI_FF drives AK_MOUTH_ROLL_LOWER: {peak_roll_lower}");
        assert!(peak_brow_in > 0.20 && peak_brow_out > 0.18, "stress peaks drive brows: in={peak_brow_in} out={peak_brow_out}");
        assert!(peak_cheek_sq > 0.22, "stress + warm speech drives cheek squint: {peak_cheek_sq}");
        assert!(onset_blink_seen, "utterance onset should trigger natural blink");
        assert!(aversion_yaw_max > 0.085, "cognitive gaze aversion saccade expected during 6s speech: {aversion_yaw_max:.3} rad");
        assert!(eye_contact_hold_frames > 120, "majority of conversation holds partner eye contact: {eye_contact_hold_frames} frames");
    }

    #[test]
    fn fear_terror_shove_pain_and_mouth_open_ao() {
        // 1. Acute robbery fear/terror drives wide eyes, raised inner brow, trembling lip stretch, jaw tremor & pallor.
        let mut fc_fear = FacialController::default();
        let mut jaw_min = f32::MAX;
        let mut jaw_max = f32::MIN;
        let mut stretch_min = f32::MAX;
        let mut stretch_max = f32::MIN;
        let mut last_fear = FacialOutput::default();
        for step in 0..90 {
            let t = step as f64 / 60.0;
            let out = fc_fear.step(&FacialInput {
                citizen_id: 5001,
                time: t,
                dt: 1.0 / 60.0,
                fear_terror: 0.92,
                ev100: 13.0,
                ..Default::default()
            });
            if step >= 20 {
                jaw_min = jaw_min.min(out.weights[AK_JAW_OPEN]);
                jaw_max = jaw_max.max(out.weights[AK_JAW_OPEN]);
                stretch_min = stretch_min.min(out.weights[AK_MOUTH_STRETCH_L]);
                stretch_max = stretch_max.max(out.weights[AK_MOUTH_STRETCH_L]);
            }
            last_fear = out;
        }
        assert!(last_fear.weights[AK_EYE_WIDE_L] > 0.72 && last_fear.weights[AK_EYE_WIDE_R] > 0.72, "terrified wide eyes");
        assert!(last_fear.weights[AK_BROW_INNER_UP] > 0.72, "terrified raised inner brow");
        assert!(last_fear.weights[AK_MOUTH_STRETCH_L] > 0.60 && last_fear.weights[AK_MOUTH_STRETCH_R] > 0.60, "fear lip stretch");
        assert!(jaw_max - jaw_min > 0.015, "adrenaline jaw tremor span: {:.4}", jaw_max - jaw_min);
        assert!(stretch_max - stretch_min > 0.020, "adrenaline lip stretch tremor span: {:.4}", stretch_max - stretch_min);
        assert!(last_fear.flush < -0.15, "fear adrenaline pallor: {:.3}", last_fear.flush);
        assert!(last_fear.mouth_open_ao > 0.15, "parted trembling mouth drives mild oral AO: {:.3}", last_fear.mouth_open_ao);

        // 2. Shove impact pain drives wincing squint, brow furrow, nose sneer, and impact jaw grimace.
        let mut fc_pain = FacialController::default();
        let out_pain = fc_pain.step(&FacialInput {
            citizen_id: 5002,
            time: 0.5,
            dt: 1.0 / 60.0,
            shove_pain: 0.90,
            ..Default::default()
        });
        assert!(out_pain.weights[AK_EYE_SQUINT_L] > 0.65 && out_pain.weights[AK_EYE_SQUINT_R] > 0.65, "shove wincing squint");
        assert!(out_pain.weights[AK_BROW_DOWN_L] > 0.60 && out_pain.weights[AK_NOSE_SNEER_L] > 0.45, "shove pain furrow/sneer");
        assert!(out_pain.weights[AK_MOUTH_STRETCH_L] > 0.45 && out_pain.weights[AK_JAW_OPEN] > 0.25, "shove grimace");

        // 3. mouth_open_ao tracks open shouting/vowels cleanly and suppresses on bilabial closure / silence.
        let mut fc_ao = FacialController::default();
        let silent = fc_ao.step(&FacialInput { citizen_id: 5003, time: 0.1, dt: 1.0 / 60.0, ..Default::default() });
        assert!(silent.mouth_open_ao < 0.01, "closed silent mouth has ~0 AO: {}", silent.mouth_open_ao);

        let mut sv_pp = SpeechVisemeInput { is_speaking: true, vocal_energy: 0.85, ..Default::default() };
        sv_pp.visemes[VI_SIL] = 0.0;
        sv_pp.visemes[VI_PP] = 0.95;
        let mut fc_pp = FacialController::default();
        let pp_out = fc_pp.step(&FacialInput {
            citizen_id: 5004,
            time: 0.1,
            dt: 1.0 / 60.0,
            speech_viseme: Some(sv_pp),
            ..Default::default()
        });
        assert!(pp_out.mouth_open_ao < 0.08, "bilabial VI_PP closure suppresses oral AO: {}", pp_out.mouth_open_ao);

        let mut sv_aa = SpeechVisemeInput {
            is_speaking: true,
            vocal_energy: 0.95,
            jaw_open: 0.78,
            ..Default::default()
        };
        sv_aa.visemes[VI_SIL] = 0.0;
        sv_aa.visemes[VI_AA] = 0.95;
        let mut fc_aa = FacialController::default();
        let aa_out = fc_aa.step(&FacialInput {
            citizen_id: 5005,
            time: 0.1,
            dt: 1.0 / 60.0,
            shouting: true,
            speech_viseme: Some(sv_aa),
            ..Default::default()
        });
        assert!(aa_out.mouth_open_ao > 0.65, "wide shouting VI_AA drives deep oral AO: {}", aa_out.mouth_open_ao);
    }
}
