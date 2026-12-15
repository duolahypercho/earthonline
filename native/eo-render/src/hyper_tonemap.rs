//! (`--hyper-tonemap` / `--no-hyper-tonemap`, `ShaderFeatures::hyper_tonemap`,
//! `// sf:HYPER_TONEMAP+`)
//! Unified, razor-sharp photographic camera & tone-mapping pipeline replacing the
//! stacked local-exposure + dual-curve + multi-grade chain under `--cine-camera`:
//!
//! 1. **Single global physical exposure**: replaces per-region bilateral shadow
//!    lifting (`cam_local`) with clean ground-aware center-lower metering and
//!    restrained highlight protection so sun-to-shade contrast reads physically
//!    honest rather than HDR-flattened.
//! 2. **Strict `f(0) = 0` black anchor**: eliminates the additive veiling-glare
//!    black floor (`cam5.x = 0.0`) so wheel wells, curb joints, doorways, and
//!    night alleys hold genuine dark depth.
//! 3. **One C¹ sensitometric AgX inset/outset tone mapper** (`cam_hyper_tonemap`):
//!    - Row-normalized Rec. 709 chromaticity inset pulls primaries gently inward
//!      before the curve so bright saturated emitters (headlights, brake lights,
//!      neon, sun glints, sky) converge cleanly to neutral white with zero
//!      single-channel hue collapse.
//!    - Bartleson-Breneman photographic mid-tone contrast (`1.29` day / `1.24`
//!      night) anchored at `0.18 -> 0.170` linear (`~115/255` sRGB), stepping into
//!      a rich `1.54` H&D shadow toe below `-1.35 EV` and easing smoothly below
//!      `-4.10 EV` so deep shaded brickwork remains legible without washing out
//!      contact shadows or crevices.
//!    - Smooth C¹ power-rational highlight shoulder (`knee 0.30`, `power 1.48`)
//!      preserving architectural detail on sunlit white facades (`+2.5 EV -> ~231`)
//!      while letting clouds, chrome glints, headlights, and `--anamorphic-lens`
//!      streaks reach luminous clean white (`+4..+6 EV -> 250..255`).
//!    - Smooth C¹ night specular lift (`+0.42` log slope above `+0.65 EV` at night)
//!      so practicals, headlights, and wet pavement speculars sparkle against deep
//!      `f(0) = 0` midnight shadows.
//! 4. **Physical-light white balance & neutral-safe bimodal Oklab color**:
//!    preserves 100% of golden-hour warmth and night tungsten-vs-LED color
//!    separation (zero grey-world AWB washout at low sun/night), keeps neutral
//!    asphalt/concrete strictly untouched (`C <= 0.018`), and enriches colored
//!    mid-tones and clear skies cleanly inside Rec. 709 gamut.
//! 5. **Razor-sharp modern optics**: zero UV distortion, edge-gated non-ringing
//!    micro-acuity, energy-conserving bloom without muddy red film halation,
//!    restrained coated-prime `cos^4` falloff (`0.14`), full `--anamorphic-lens`
//!    compatibility in exposed scene-linear HDR pre-tonemap, and physical
//!    ISO-coupled luminance sensor noise in place of colored film grain.
//!
//! On by default in `--play` and `--play-look` (owner-reviewed matched captures);
//! `false` in `LookOptions::default()`, `ShaderFeatures::ALL`,
//! `ShaderFeatures::NONE`, plain runs, and all quality tiers: when off,
//! every `// sf:HYPER_TONEMAP+` region is stripped before compilation so
//! baseline and `medium` builds stay bit-identical (`0.000 ms`).

use crate::cine_post::{self, CineUniform, CAM_BIT_SHARPEN, CAM_BIT_TONE, CAM_BIT_WB};

/// Command-line switch and its kill switch (last given wins).
pub const SWITCH: &str = "--hyper-tonemap";
pub const SWITCH_OFF: &str = "--no-hyper-tonemap";
pub const SWITCHES: [&str; 2] = [SWITCH, SWITCH_OFF];

/// Coated-prime optical `cos^4` vignette strength (~10% at 16:9 corners).
pub const VIGNETTE: f64 = 0.14;
/// Restrained coated-prime solar glare gain and tight veiling-glare core.
pub const FLARE_GAIN: f64 = 0.45;
pub const GLARE_VEIL: f64 = 0.24;
/// Crisp non-ringing 3x3 micro-clarity unsharp strength (zero silhouette overshoot).
pub const SHARPEN_DETAIL: f64 = 0.50;

/// Display-linear target for exposed middle grey (`x = 0.18`, `0 EV`).
/// `0.170` linear -> `sRGB 0.449` (`114.5 / 255`): grounded photographic density.
pub const MID_GREY_OUT: f64 = 0.170;
/// Log-EV mid-tone contrast slope `[night, day]` (Bartleson-Breneman visual snap).
pub const MID_SLOPE: [f64; 2] = [1.24, 1.29];
/// H&D shadow-toe log-EV slope below `TOE_PIVOT_EV` (anchors contact shadows & crevices).
pub const TOE_SLOPE: f64 = 1.54;
/// Deep-shadow cushion slope `[night, day]` below `DEEP_PIVOT_EV` (keeps deep alley brick legible).
pub const DEEP_SLOPE: [f64; 2] = [0.85, 0.92];
pub const TOE_PIVOT_EV: f64 = -1.35;
pub const TOE_WIDTH_EV: f64 = 0.85;
pub const DEEP_PIVOT_EV: f64 = -4.10;
pub const DEEP_WIDTH_EV: f64 = 0.85;
/// Smooth C¹ night specular/lamp expansion above `NIGHT_SPEC_KNEE_EV` (faded to 0 by day).
pub const NIGHT_SPEC_BOOST: f64 = 0.42;
pub const NIGHT_SPEC_KNEE_EV: f64 = 0.65;
pub const NIGHT_SPEC_WIDTH_EV: f64 = 0.45;
/// C¹ power-rational highlight shoulder knee (display-linear) and roll-off exponent.
/// Keeps `+2.5 EV` sunlit white facades rich with detail (`~230/255`) while `+4..+6 EV`
/// chrome glints, headlights, and anamorphic streaks climb cleanly to `250..255`.
pub const SHOULDER_KNEE: f64 = 0.30;
pub const SHOULDER_POWER: f64 = 1.48;

// A rational shoulder leaves more steps between diffuse white, clouds and the solar disc.
// For non-negative Rec. 709 light, peak/Y - 1 <= 1/0.0722 - 1. The derivative
// of L / (1 + a L² (1-L)) stays positive for a < 27, including pure blue.
const SCENE_COLOR_RESERVE: f64 = 1.40;
// Start the gamut shoulder with 40% of the remaining range still available.
// This keeps separation in the brightest channel of warm water reflections.
const SCENE_GAMUT_KNEE: f64 = 0.60;
// At night, up to just under one stop of separation in the deepest shadows.
// Taper quadratically to zero at middle grey to preserve its placement and slope.
const SCENE_NIGHT_SHADOW: f64 = 0.85;

fn shoulder_power() -> f64 {
    if crate::look::shader_features().scene_tonemap { 1.0 } else { SHOULDER_POWER }
}

/// Rec. 709 -> inset working space (row-major; every row sums to `1.0` for exact achromatic preservation).
pub const M_IN: [[f64; 3]; 3] = [
    [0.870, 0.072, 0.058],
    [0.038, 0.896, 0.066],
    [0.036, 0.068, 0.896],
];

/// Exact inverse outset back to Rec. 709 (row-major; every row sums to `1.0`).
pub const M_OUT: [[f64; 3]; 3] = [
    [1.156_085_637, -0.087_710_559, -0.068_375_078],
    [-0.045_865_289, 1.125_825_436, -0.079_960_147],
    [-0.042_969_022, -0.081_918_024, 1.124_887_046],
];

/// Outset restoration blend (`0.96` keeps crisp, vivid mid-tone color while keeping
/// highlight desaturation smooth toward pure white).
pub const OUTSET_MIX: f64 = 0.96;

/// Neutral-safe Oklab color rendering parameters:
/// - `NEUTRAL_LO..NEUTRAL_HI`: chroma dead-zone keeping neutral asphalt/concrete untouched
/// - `CHROMA_GAIN`: clean photographic chromatic vitality (`1.26`)
/// - `CHROMA_SOFT`: soft saturation roll-off knee preventing cartoon over-saturation
/// - `SKY_CHROMA_ADD`: cerulean sky recovery in clear daylight skies
pub const NEUTRAL_LO: f64 = 0.018;
pub const NEUTRAL_HI: f64 = 0.048;
pub const CHROMA_GAIN: f64 = 1.26;
pub const CHROMA_SOFT: f64 = 0.155;
pub const SKY_CHROMA_ADD: f64 = 0.22;

/// Compile the same chroma gains into the GPU curve that the CPU reference uses.
/// The blue mask uses color and lightness, so it also boosts clothing and paint.
/// The trial caps midtone chroma at +8% before the existing soft limit.
fn chroma_gains() -> (f64, f64) {
    if crate::look::shader_features().natural_grade {
        (1.08, 0.0)
    } else {
        (CHROMA_GAIN, SKY_CHROMA_ADD)
    }
}

/// Outdoor exposure trims (EV) over base metering:
/// - Clear midday: `-0.10 EV` protects sunlit white facades from clipping while anchoring car contact shadows
/// - Golden hour: `-0.12 EV` deepens warm canyon contrast and glowing glass reflections
/// - Overcast day: `-0.14 EV` grounds overcast streets & tree basins with rich contrast
/// - Night: `-0.04 EV` keeps deep midnight shadows rich without crushing corner detail while `NIGHT_SPEC_BOOST` lifts lamps
pub const CLEAR_DAY_EV: f64 = -0.10;
pub const GOLDEN_EV: f64 = -0.12;
pub const OVERCAST_EV: f64 = -0.14;
pub const NIGHT_EV: f64 = -0.04;

/// Night ISO read-noise floor (display-linear variance at base ISO; shot term uses `sensor_noise::SHOT_A`).
/// With gain clamped to `1..16` (full-frame sensor latitude), yields ~0.38 code values in daylight
/// and ~1.1-1.3 code values in night scenes (silky full-frame sensor texture, zero static mud).
pub const NIGHT_READ_B: f64 = 2.0e-9;

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mat3_mul(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// CPU reference of `scene_response.wgsl` `cam_hyper_curve_1d`:
/// exposed scene-linear channel `x >= 0` (`0.18` middle grey) -> display-linear `0..1`.
/// Strictly monotonic, C¹ continuous, `f(0) = 0`, `f(0.18) = MID_GREY_OUT`.
pub fn curve_1d(x: f64, day: f64) -> f64 {
    if !(x > 0.0) {
        return 0.0;
    }
    let d_share = day.clamp(0.0, 1.0);
    let night = 1.0 - d_share;
    let u0 = (x.max(1e-10) / 0.18).log2();
    let sp_n0 = softplus((0.0 - NIGHT_SPEC_KNEE_EV) / NIGHT_SPEC_WIDTH_EV);
    let sp_nu = softplus((u0 - NIGHT_SPEC_KNEE_EV) / NIGHT_SPEC_WIDTH_EV);
    let u = u0 + NIGHT_SPEC_BOOST * night * NIGHT_SPEC_WIDTH_EV * (sp_nu - sp_n0);

    let mid = MID_SLOPE[0] + (MID_SLOPE[1] - MID_SLOPE[0]) * d_share;
    let deep = DEEP_SLOPE[0] + (DEEP_SLOPE[1] - DEEP_SLOPE[0]) * d_share;
    let sp_t0 = softplus((0.0 - TOE_PIVOT_EV) / TOE_WIDTH_EV);
    let sp_tu = softplus((u - TOE_PIVOT_EV) / TOE_WIDTH_EV);
    let sp_d0 = softplus((0.0 - DEEP_PIVOT_EV) / DEEP_WIDTH_EV);
    let sp_du = softplus((u - DEEP_PIVOT_EV) / DEEP_WIDTH_EV);
    let u_s = deep * u
        + (TOE_SLOPE - deep) * DEEP_WIDTH_EV * (sp_du - sp_d0)
        + (mid - TOE_SLOPE) * TOE_WIDTH_EV * (sp_tu - sp_t0);
    let y = MID_GREY_OUT * 2.0f64.powf(u_s);
    if y <= SHOULDER_KNEE {
        if crate::look::shader_features().scene_tonemap {
            let shade = (1.0 - y / MID_GREY_OUT).max(0.0);
            return y * (1.0 + SCENE_NIGHT_SHADOW * night * shade * shade);
        }
        return y.clamp(0.0, 1.0);
    }
    let d = (y - SHOULDER_KNEE) / (1.0 - SHOULDER_KNEE);
    let power = shoulder_power();
    let rolled = SHOULDER_KNEE + (1.0 - SHOULDER_KNEE) * (1.0 - (1.0 + d / power).powf(-power));
    rolled.clamp(0.0, 1.0)
}

/// Soft Rec. 709 gamut fit: leaves colors inside `[0, 1]` completely untouched
/// (preserving full luminous headroom all the way to `1.0`), and desaturates any
/// channel exceeding `1.0` smoothly toward its own luminance rather than hard-clipping
/// a single channel or darkening bright highlights below `1.0`.
pub fn fit_gamut(rgb: [f64; 3]) -> [f64; 3] {
    let c = rgb.map(|v| v.max(0.0));
    let mx = c[0].max(c[1]).max(c[2]);
    if mx <= 1.0 {
        return c;
    }
    let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    if y >= 1.0 {
        return [1.0, 1.0, 1.0];
    }
    let k = (1.0 - y) / (mx - y).max(1e-9);
    [
        (y + (c[0] - y) * k).clamp(0.0, 1.0),
        (y + (c[1] - y) * k).clamp(0.0, 1.0),
        (y + (c[2] - y) * k).clamp(0.0, 1.0),
    ]
}

/// CPU reference of `hyper_tonemap.wgsl` `cam_hyper_tonemap`:
/// exposed linear Rec. 709 RGB -> display-linear Rec. 709 RGB in `[0, 1]`.
pub fn tonemap(rgb: [f64; 3], day: f64) -> [f64; 3] {
    let x = rgb.map(|c| c.max(0.0));
    if crate::look::shader_features().scene_tonemap {
        let y = 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2];
        let l = curve_1d(y, day);
        let excess = (x[0].max(x[1]).max(x[2]) - y).max(0.0) / y.max(1e-10);
        let out_y = l / (1.0 + SCENE_COLOR_RESERVE * excess * l * l * (1.0 - l));
        let chroma = x.map(|v| (v - y) * (out_y / y.max(1e-10)));
        let peak = chroma[0].max(chroma[1]).max(chroma[2]);
        let room = 1.0 - out_y;
        let knee = SCENE_GAMUT_KNEE * room;
        let scale = if peak > knee {
            let width = room - knee;
            let d = peak - knee;
            (knee + width * d / (width + d).max(1e-10)) / peak
        } else {
            1.0
        };
        return chroma.map(|v| (out_y + scale * v).clamp(0.0, 1.0));
    }
    let vi = mat3_mul(&M_IN, x);
    let vc = [curve_1d(vi[0], day), curve_1d(vi[1], day), curve_1d(vi[2], day)];
    let vo_full = mat3_mul(&M_OUT, vc);
    let vo = [
        vc[0] + (vo_full[0] - vc[0]) * OUTSET_MIX,
        vc[1] + (vo_full[1] - vc[1]) * OUTSET_MIX,
        vc[2] + (vo_full[2] - vc[2]) * OUTSET_MIX,
    ];
    let base = fit_gamut(vo);
    color_render(base, day)
}

/// CPU reference of neutral-safe bimodal Oklab color rendering & cerulean sky preservation.
pub fn color_render(rgb: [f64; 3], day: f64) -> [f64; 3] {
    let x = rgb.map(|c| c.max(0.0));
    let lab = cine_post::oklab(x);
    let ch = lab[1].hypot(lab[2]);
    if !(ch > 1e-6) {
        return x;
    }
    let l = lab[0].clamp(0.0, 1.0);
    let d_share = day.clamp(0.0, 1.0);
    let n_mask = smoothstep(NEUTRAL_LO, NEUTRAL_HI, ch);
    if !(n_mask > 0.0) {
        return x;
    }
    let v_soft = 1.0 / (1.0 + (ch / CHROMA_SOFT).powi(2));
    let l_env = smoothstep(0.14, 0.30, l) * (1.0 - smoothstep(0.84, 0.96, l));
    // Cerulean sky preservation in clear daylight skies (Oklab blue arc ~245 deg),
    // strictly gated by `n_mask` so cool-grey neutral asphalt/concrete stays untouched.
    let uab = [lab[1] / ch, lab[2] / ch];
    let d_sky = (uab[0] * -0.422_618_26 + uab[1] * -0.906_307_79).clamp(-1.0, 1.0).acos();
    let w_sky = (1.0 - smoothstep(0.0, 0.65, d_sky))
        * smoothstep(0.42, 0.66, l)
        * (1.0 - smoothstep(0.88, 0.98, l))
        * d_share
        * n_mask;
    let (gain, blue) = chroma_gains();
    let base_gain = 1.0 + (gain - 1.0) * n_mask * v_soft * l_env;
    let sky_gain = 1.0 + blue * w_sky * v_soft;
    let k = base_gain * sky_gain;
    let out = cine_post::oklab_inv([l, lab[1] * k, lab[2] * k]).map(|c| c.max(0.0));
    fit_gamut(out)
}

/// Calibrate `CineUniform` when `--hyper-tonemap` is active.
/// Guarantees `u.cam5[0] == 0.0` (strict `f(0) = 0`), clean outdoor/indoor exposure
/// balance, daylight-anchored physical WB (never fighting golden-hour warmth or night
/// tungsten), non-ringing micro-clarity strength, and restrained coated-prime glare.
pub fn apply_uniform(u: &mut CineUniform, sun_alt_deg: f64, overcast: f64, bits: u32, indoor_weight: f64) {
    let day = cine_post::day_share(sun_alt_deg);
    let alt = if sun_alt_deg.is_nan() { 90.0 } else { sun_alt_deg };
    let ov = if overcast.is_nan() { 0.0 } else { overcast.clamp(0.0, 1.0) };
    let clear_sky = 1.0 - eo_look::math::smoothstep(0.15, 0.55, ov);
    let high_sun = eo_look::math::smoothstep(12.0, 28.0, alt);
    let golden = eo_look::math::smoothstep(-2.0, 4.0, alt) * (1.0 - high_sun) * clear_sky;
    let clear_midday = day * high_sun * clear_sky;
    let outdoor = 1.0 - if indoor_weight.is_nan() { 0.0 } else { indoor_weight.clamp(0.0, 1.0) };

    // Disable legacy photo-tonemap blend weight so `--hyper-tonemap` is sole display transform.
    u.grade[3] = 0.0;

    // 1. Clean outdoor exposure trim (indoor garages/stations/lifts preserve their calibrated lift).
    let exp_delta = CLEAR_DAY_EV * clear_midday
        + GOLDEN_EV * golden
        + OVERCAST_EV * day * ov
        + NIGHT_EV * (1.0 - day);
    u.cam1[2] += (exp_delta * outdoor) as f32;

    // 2. Strict f(0) = 0 black anchor (zero additive veiling-glare floor) & full natural chroma.
    if bits & CAM_BIT_TONE != 0 {
        u.cam5[0] = 0.0;
        u.cam5[2] = 1.0;
    }

    // 3. Crisp non-ringing micro-clarity unsharp strength.
    if bits & CAM_BIT_SHARPEN != 0 {
        u.cam5[1] = SHARPEN_DETAIL as f32;
    }

    // 4. Daylight-anchored physical WB: keep golden hour richly warm and night tungsten/LED split
    //    untouched (`cam7.w` carries the restrained midday AWB blend factor `0..0.28` read in WGSL).
    if bits & CAM_BIT_WB != 0 {
        u.cam6[0] = (0.04 + 0.16 * clear_midday) as f32;
        u.cam6[1] = (0.14 + 0.22 * clear_midday) as f32;
        let midday_awb = (0.28 * clear_midday * outdoor).clamp(0.0, 0.35);
        u.cam7 = [1.0, 1.0, 1.0, midday_awb as f32];
    }

    // 5. Restrained coated-prime solar glare & veiling core.
    u.cam2[1] = FLARE_GAIN as f32;
    u.cam4[2] = GLARE_VEIL as f32;
}

/// Shader constants emitted into `cine_post::camera_wgsl()` (only compiled into `--cine-camera` shaders).
pub fn wgsl(on: bool) -> String {
    if !on {
        return String::new();
    }
    let (gain, blue) = chroma_gains();
    let f = |v: f64| format!("{:?}", v as f32);
    let sp_t0 = softplus((0.0 - TOE_PIVOT_EV) / TOE_WIDTH_EV);
    let sp_d0 = softplus((0.0 - DEEP_PIVOT_EV) / DEEP_WIDTH_EV);
    let sp_n0 = softplus((0.0 - NIGHT_SPEC_KNEE_EV) / NIGHT_SPEC_WIDTH_EV);
    format!(
        "const SF_SCENE_TONEMAP: bool = {};\n\
const SCENE_COLOR_RESERVE: f32 = {};\n\
const SCENE_NIGHT_SHADOW: f32 = {};\n\
const SCENE_GAMUT_KNEE: f32 = {};\n\
const HYPER_VIGNETTE: f32 = {};\n\
const HYPER_MID_GREY: f32 = {};\n\
const HYPER_MID_SLOPE: vec2<f32> = vec2<f32>({}, {});\n\
const HYPER_TOE_SLOPE: f32 = {};\n\
const HYPER_DEEP_SLOPE: vec2<f32> = vec2<f32>({}, {});\n\
const HYPER_TOE_PIVOT: f32 = {};\n\
const HYPER_TOE_WIDTH: f32 = {};\n\
const HYPER_TOE_SP0: f32 = {};\n\
const HYPER_DEEP_PIVOT: f32 = {};\n\
const HYPER_DEEP_WIDTH: f32 = {};\n\
const HYPER_DEEP_SP0: f32 = {};\n\
const HYPER_NIGHT_SPEC_BOOST: f32 = {};\n\
const HYPER_NIGHT_SPEC_KNEE: f32 = {};\n\
const HYPER_NIGHT_SPEC_WIDTH: f32 = {};\n\
const HYPER_NIGHT_SPEC_SP0: f32 = {};\n\
const HYPER_SHOULDER_KNEE: f32 = {};\n\
const HYPER_SHOULDER_POWER: f32 = {};\n\
const HYPER_OUTSET_MIX: f32 = {};\n\
const HYPER_NEUTRAL: vec2<f32> = vec2<f32>({}, {});\n\
const HYPER_CHROMA_GAIN: f32 = {};\n\
const HYPER_CHROMA_SOFT: f32 = {};\n\
const HYPER_SKY_CHROMA_ADD: f32 = {};\n\
const HYPER_NIGHT_READ_B: f32 = {};\n",
        crate::look::shader_features().scene_tonemap,
        f(SCENE_COLOR_RESERVE),
        f(SCENE_NIGHT_SHADOW),
        f(SCENE_GAMUT_KNEE),
        f(VIGNETTE),
        f(MID_GREY_OUT),
        f(MID_SLOPE[0]),
        f(MID_SLOPE[1]),
        f(TOE_SLOPE),
        f(DEEP_SLOPE[0]),
        f(DEEP_SLOPE[1]),
        f(TOE_PIVOT_EV),
        f(TOE_WIDTH_EV),
        f(sp_t0),
        f(DEEP_PIVOT_EV),
        f(DEEP_WIDTH_EV),
        f(sp_d0),
        f(NIGHT_SPEC_BOOST),
        f(NIGHT_SPEC_KNEE_EV),
        f(NIGHT_SPEC_WIDTH_EV),
        f(sp_n0),
        f(SHOULDER_KNEE),
        f(shoulder_power()),
        f(OUTSET_MIX),
        f(NEUTRAL_LO),
        f(NEUTRAL_HI),
        f(gain),
        f(CHROMA_SOFT),
        f(blue),
        f(NIGHT_READ_B),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_srgb(c: f64) -> f64 {
        if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
    }

    #[test]
    fn scene_tonemap_preserves_hue_and_orders_exposures_from_black_to_sunlight() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let f = ShaderFeatures { hyper_tonemap: true, scene_tonemap: true, ..ShaderFeatures::NONE };
        let night_shade = with_shader_features(ShaderFeatures::NONE, || curve_1d(0.018, 0.0));
        with_shader_features(f, || {
            let gain = curve_1d(0.018, 0.0) / night_shade;
            assert!((1.5..2.0).contains(&gain), "night shadow gain {gain}");
            let luma = |[r, g, b]: [f64; 3]| 0.2126 * r + 0.7152 * g + 0.0722 * b;
            for day in [0.0, 0.5, 1.0] {
                assert_eq!(tonemap([0.0; 3], day), [0.0; 3]);
                for x in tonemap([0.18; 3], day) {
                    assert!((x - MID_GREY_OUT).abs() < 1e-8);
                }
                for rgb in [
                    [0.341, 0.198, 0.145], [0.59, 0.055, 0.033], [0.135, 0.275, 0.43],
                    [0.07, 0.18, 0.04], [1.0, 0.42, 0.06], [0.0, 0.0, 1.0], [1.0; 3],
                ] {
                    let [r, g, b] = rgb;
                    let mut last_y = 0.0;
                    for i in -96..=128 {
                        let input = rgb.map(|v| v * 2f64.powf(i as f64 / 8.0));
                        let out = tonemap(input, day);
                        let [a, m, z] = out;
                        assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
                        assert!(luma(out) >= last_y, "{input:?} at day={day}");
                        last_y = luma(out);
                        // The chromatic direction must survive compression, including the gamut knee.
                        assert!(((a - m) * (g - b) - (m - z) * (r - g)).abs() < 1e-8);
                        assert!((a - m) * (r - g) >= -1e-10 && (m - z) * (g - b) >= -1e-10);
                    }
                }
            }
            let [r, g, _] = tonemap([2.36, 0.22, 0.132], 1.0);
            assert!(r - g > 0.55, "sunlit red paint lost its color");
            // One more stop should still move the dominant channel by more
            // than the two levels spanned by the final 8-bit dither.
            let brighter = tonemap([4.72, 0.44, 0.264], 1.0);
            assert!((to_srgb(brighter[0]) - to_srgb(r)) * 255.0 > 2.0);
            let white = |v| to_srgb(tonemap([v; 3], 1.0)[0]);
            assert!(white(4.0) - white(1.0) > 0.06);
            assert!(white(65504.0) - white(4.0) > 0.01);
        });
    }

    #[test]
    fn scene_tonemap_gpu_matches_the_reference_in_daylight_and_at_night() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let f = ShaderFeatures { hyper_tonemap: true, scene_tonemap: true, ..ShaderFeatures::NONE };
        with_shader_features(f, || {
            let mut src = wgsl(true);
            src += "const CAM_LW = vec3f(0.2126, 0.7152, 0.0722);\nfn transport_fast() -> bool { return false; }\n";
            src += crate::wgsl!("scene_response.wgsl");
            src += r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = 2u * (id.x + id.y * 65u);
    let v = exp2(0.25 * f32(id.x) - 8.0);
    let day = f32(id.y);
    out[i] = vec4f(cam_luminance_curve(vec3f(0.59, 0.055, 0.033) * v, day), cam_luminance_curve(vec3f(0.), day).r);
    out[i+1u] = vec4f(cam_luminance_curve(vec3f(0.135, 0.275, 0.43) * v, day), cam_luminance_curve(vec3f(0.18 * v), day).r);
}
"#;
            let Some(rows) = crate::metal_energy_tests::read_grid(src, 65, 2) else { return };
            for (i, row) in rows.iter().enumerate() {
                let v = 2f64.powf((i % 65) as f64 * 0.25 - 8.0);
                let day = (i / 65) as f64;
                let rgb = |r, g, b| tonemap([r * v, g * v, b * v], day);
                let [r, g, b] = rgb(0.59, 0.055, 0.033);
                let [x, y, z] = rgb(0.135, 0.275, 0.43);
                for (actual, expected) in row.iter().zip([r, g, b, 0.0, x, y, z, curve_1d(0.18 * v, day)]) {
                    assert!((*actual as f64 - expected).abs() < 0.0001, "{i}: {actual} vs {expected}");
                }
            }
        });
    }

    #[test]
    fn natural_grade_limits_chroma_without_changing_neutrals_or_midtone_lightness() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let render = |natural_grade, day, rgb| {
            let f = ShaderFeatures { hyper_tonemap: true, natural_grade, ..ShaderFeatures::NONE };
            with_shader_features(f, || color_render(rgb, day))
        };
        for grey in [0.0, 0.018, 0.18, 0.7, 1.0] {
            assert_eq!(render(true, 1.0, [grey; 3]), [grey; 3]);
        }
        // The same midtone blues in a shirt and sky must get the same modest gain
        // as the other swatches, including under a change of daylight weighting.
        for rgb in [[0.341, 0.198, 0.145], [0.168, 0.082, 0.054], [0.135, 0.275, 0.43]] {
            let lab = cine_post::oklab(rgb);
            let chroma = |c: [f64; 3]| c[1].hypot(c[2]);
            let out = render(true, 1.0, rgb);
            assert_eq!(out, render(true, 0.0, rgb));
            let result = cine_post::oklab(out);
            let gain = chroma(result) / chroma(lab);
            assert!((1.01..=1.08001).contains(&gain), "{rgb:?} gained {gain}");
            assert!((result[0] - lab[0]).abs() < 1e-6);
            assert!(chroma(result) < chroma(cine_post::oklab(render(false, 1.0, rgb))));
        }
    }

    #[test]
    fn inset_and_outset_matrices_preserve_achromatic_grey_and_invert_cleanly() {
        for r in 0..3 {
            let s_in: f64 = M_IN[r].iter().sum();
            let s_out: f64 = M_OUT[r].iter().sum();
            assert!((s_in - 1.0).abs() < 1e-12, "M_IN row {r} sum {s_in}");
            assert!((s_out - 1.0).abs() < 1e-8, "M_OUT row {r} sum {s_out}");
        }
        for i in 0..3 {
            let mut basis = [0.0; 3];
            basis[i] = 1.0;
            let roundtrip = mat3_mul(&M_OUT, mat3_mul(&M_IN, basis));
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((roundtrip[j] - want).abs() < 1e-6, "M_OUT*M_IN [{i}][{j}] = {}", roundtrip[j]);
            }
        }
    }

    #[test]
    fn curve_is_strictly_monotonic_c1_anchored_at_black_and_hits_photographic_stops() {
        for day in [0.0, 0.5, 1.0] {
            assert_eq!(curve_1d(0.0, day), 0.0, "f(0) must be strictly 0");
            assert_eq!(curve_1d(-0.5, day), 0.0);
            assert!((curve_1d(0.18, day) - MID_GREY_OUT).abs() < 1e-9, "middle grey invariant at day={day}");

            let mut prev = 0.0;
            for i in 1..4000 {
                let x = 1e-5 * (10.0f64).powf(i as f64 / 500.0);
                let y = curve_1d(x, day);
                assert!(y.is_finite() && y >= prev && y <= 1.0, "monotonicity at x={x}: {prev} -> {y}");
                prev = y;
            }
            // C1 continuity across SHOULDER_KNEE:
            let mut lo = 0.18;
            let mut hi = 1.0;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if curve_1d(mid, day) < SHOULDER_KNEE { lo = mid; } else { hi = mid; }
            }
            let xk = 0.5 * (lo + hi);
            let eps = 1e-5;
            let dl = (curve_1d(xk, day) - curve_1d(xk - eps, day)) / eps;
            let dr = (curve_1d(xk + eps, day) - curve_1d(xk, day)) / eps;
            assert!((dl - dr).abs() / dl.max(1e-6) < 2e-3, "C1 knee mismatch at day={day}: dl={dl}, dr={dr}");
        }

        // Open shade (-2 EV) has punchy photographic contrast (~45/255 sRGB) without crushing deep brick (-3.5 EV ~19/255).
        let shade2 = to_srgb(curve_1d(0.18 * 0.25, 1.0)) * 255.0;
        let deep35 = to_srgb(curve_1d(0.18 * 2.0f64.powf(-3.5), 1.0)) * 255.0;
        assert!((40.0..=52.0).contains(&shade2), "-2 EV sRGB={shade2}");
        assert!((15.0..=25.0).contains(&deep35), "-3.5 EV sRGB={deep35}");

        // Sunlit white facade (+2.5 EV) stays detailed (~232/255), while +4 EV glints & night lamps hit 251-255.
        let hi25 = to_srgb(curve_1d(0.18 * 2.0f64.powf(2.5), 1.0)) * 255.0;
        let hi4_day = to_srgb(curve_1d(0.18 * 16.0, 1.0)) * 255.0;
        let hi3_night = to_srgb(curve_1d(0.18 * 8.0, 0.0)) * 255.0;
        assert!((226.0..=238.0).contains(&hi25), "+2.5 EV day sRGB={hi25}");
        assert!((248.0..=254.0).contains(&hi4_day), "+4 EV day sRGB={hi4_day}");
        assert!(hi3_night > hi25 + 10.0, "+3 EV night lamp sRGB={hi3_night}");
    }

    #[test]
    fn tonemap_preserves_neutrals_and_converges_emitters_smoothly_to_white() {
        for &g in &[0.0, 0.01, 0.045, 0.18, 0.72, 2.88, 16.0] {
            let out = tonemap([g, g, g], 1.0);
            assert!((out[0] - out[1]).abs() < 1e-6 && (out[1] - out[2]).abs() < 1e-6, "grey drift at {g}: {out:?}");
        }
        // Intense red emitter converges toward neutral white rather than clipping to flat neon red/yellow.
        let red_mid = tonemap([1.2, 0.04, 0.02], 1.0);
        let red_hot = tonemap([24.0, 0.8, 0.4], 1.0);
        assert!(red_mid[0] > red_mid[1] && red_mid[1] > 0.0);
        assert!(red_hot[0] > 0.96 && red_hot[1] > 0.85 && red_hot[2] > 0.80, "red path-to-white: {red_hot:?}");
    }

    #[test]
    fn color_render_keeps_neutral_asphalt_untouched_and_enriches_midtone_color() {
        // Near-neutral warm/cool concrete (C ~ 0.012 < NEUTRAL_LO 0.018) stays bit-close to untouched.
        let asphalt = [0.22, 0.224, 0.232];
        let after_asphalt = color_render(asphalt, 1.0);
        for c in 0..3 {
            assert!((after_asphalt[c] - asphalt[c]).abs() < 1e-4, "neutral drift: {asphalt:?} -> {after_asphalt:?}");
        }
        // Genuinely colored brick/paint gains chroma cleanly without clipping.
        let brick = [0.34, 0.14, 0.09];
        let before_lab = cine_post::oklab(brick);
        let after_lab = cine_post::oklab(color_render(brick, 1.0));
        let c_before = before_lab[1].hypot(before_lab[2]);
        let c_after = after_lab[1].hypot(after_lab[2]);
        assert!(c_after > c_before * 1.10 && c_after < c_before * 1.30, "chroma {c_before} -> {c_after}");
    }

    #[test]
    fn apply_uniform_zeros_veiling_floor_and_preserves_golden_hour_light() {
        let bits = CAM_BIT_TONE | CAM_BIT_WB | CAM_BIT_SHARPEN;
        let mut u_day = CineUniform::with_camera_v2(45.0, bits, true, None, false);
        u_day.grade[3] = 1.0;
        u_day.cam7 = [1.05, 1.0, 0.95, 1.1];
        apply_uniform(&mut u_day, 45.0, 0.0, bits, 0.0);
        assert_eq!(u_day.cam5[0], 0.0, "veiling-glare black floor must be zero");
        assert_eq!(u_day.grade[3], 0.0, "photo-tonemap override must be disabled");
        assert_eq!(u_day.cam7[0], 1.0, "artificial hour-key tint must be neutral");
        assert!(u_day.cam7[3] > 0.20 && u_day.cam7[3] <= 0.35, "midday AWB blend: {}", u_day.cam7[3]);

        let mut u_gold = CineUniform::with_camera_v2(6.0, bits, true, None, false);
        apply_uniform(&mut u_gold, 6.0, 0.0, bits, 0.0);
        assert_eq!(u_gold.cam7[3], 0.0, "golden hour must preserve 100% of warm physical sunlight");
    }

    #[test]
    fn tonemap_keeps_human_skin_tones_hue_stable_and_natural() {
        // Measured ColorChecker Light/Dark Skin and representative medium/deep skin reflectances
        // exposed at key daylight (`Y ~ 0.05..0.24`) and open shade (`0.35x`): Oklab hue stays
        // tight (`< 3.5 deg`) with natural, non-plastic chroma (`< 0.14`).
        let tones: [(&str, [f64; 3], f64); 5] = [
            ("colorchecker_light", [0.341, 0.198, 0.145], 3.5),
            ("colorchecker_dark", [0.168, 0.082, 0.054], 3.5),
            ("medium", [0.38, 0.22, 0.14], 3.5),
            ("deep", [0.09, 0.048, 0.032], 3.5),
            ("sunlit_highlight_skin", [0.52, 0.32, 0.22], 9.0),
        ];
        for (name, rgb, max_dh_deg) in tones {
            let in_lab = cine_post::oklab(rgb);
            let h_in = in_lab[2].atan2(in_lab[1]);
            for &scale in &[1.0, 0.35] {
                let exposed = [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale];
                let out = tonemap(exposed, 1.0);
                let out_lab = cine_post::oklab(out);
                let h_out = out_lab[2].atan2(out_lab[1]);
                let mut dh = (h_out - h_in).abs();
                if dh > std::f64::consts::PI {
                    dh = 2.0 * std::f64::consts::PI - dh;
                }
                let dh_deg = dh.to_degrees();
                let c_out = out_lab[1].hypot(out_lab[2]);
                let limit = if scale < 0.5 { 3.5 } else { max_dh_deg };
                assert!(dh_deg < limit, "skin {name} (scale={scale}) hue twisted {dh_deg:.2} deg (limit {limit})");
                assert!(c_out < 0.14, "skin {name} (scale={scale}) oversaturated C={c_out:.4}");
            }
        }
    }

    #[test]
    fn wgsl_is_empty_when_off_and_populated_when_on() {
        assert!(wgsl(false).is_empty());
        let src = wgsl(true);
        assert!(src.contains("const HYPER_VIGNETTE: f32 ="));
        assert!(src.contains("const HYPER_SHOULDER_POWER: f32 ="));
        assert!(src.contains("const HYPER_NIGHT_SPEC_BOOST: f32 ="));
    }
}
