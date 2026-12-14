//! (`--anamorphic-lens` / `--no-anamorphic-lens`, `CAM_BIT_ANAMORPHIC`, `SF_CAM_ANAMORPHIC`)
//! Physically grounded anamorphic cylindrical-element lens optics executed strictly
//! post-TAA and pre-AgX tonemap in scene-linear exposed HDR (`look_cine_camera.wgsl` +
//! `look_cine_anamorphic.wgsl`), with zero additional render passes or render targets:
//!
//! 1. **Point-source horizontal diffraction streaks** (`cam_anamorphic_stars`): reads the
//!    meter's bright point-source list (`cam_stars`, shared with `--lens-flare`) to draw
//!    restrained horizontal streaks from headlamps, streetlamps, signal lenses, and sharp
//!    specular glints with wavelength-dependent dispersion and subtle coated cyan-silver
//!    tail tinting that preserves the source's true linear chromaticity at the core.
//! 2. **High-luminance specular & practical horizontal streak** (`cam_anamorphic_bloom`):
//!    8 dense overlapping symmetric horizontal bilinear pairs on the post-TAA HDR `bloom_tex`
//!    (steps `<= 4.5 px` at 1080p, strictly inside compact half-res bloom core FWHM to prevent
//!    ghost beading on twin-globe lamps/taillights) gated above `ANAM_BLOOM_KNEE`.
//! 3. **Solar cylindrical streak & 2:1 elliptical ghosts** (`cam_anamorphic_sun`): gated
//!    strictly by the visible solar disc energy (`cam_state.sun_e`, zero when occluded).
//! 4. **Cylindrical lateral dispersion** in `cam_lens`: subtle horizontal-dominant edge
//!    dispersion (`1.28x` X, `0.78x` Y) matching a 1.33x-2x front anamorphic element.
//!
//! Compiled out completely when `--no-anamorphic-lens` is passed or on default `medium`
//! (`SF_CAM_ANAMORPHIC = false`, `0.000 ms` overhead).

/// Command-line switch and its kill switch (last given wins).
pub const SWITCH: &str = "--anamorphic-lens";
pub const SWITCH_OFF: &str = "--no-anamorphic-lens";
pub const SWITCHES: [&str; 2] = [SWITCH, SWITCH_OFF];

/// Horizontal point-source diffraction streak intensity scale (exposed linear units).
/// Restrained so `cam_anamorphic_stars` blends softly with the organic `cam_anamorphic_bloom`
/// streak rather than drawing a hard synthetic wire across small distant lamps.
pub const ANAM_STAR_GAIN: f64 = 0.42;
/// Horizontal point-source streak length multiplier over `cam_stars` radial spike length.
pub const ANAM_STAR_LEN_SCALE: f64 = 1.55;
/// Clamp range `[min_px, max_px]` (at 1080p) for point-source horizontal streaks.
pub const ANAM_STAR_LEN_PX: [f64; 2] = [24.0, 165.0];
/// Point-source streak core vertical half-width `[base_px, spread_per_px]` at 1080p:
/// feathered optical ribbon (`2.05 px` core fanning smoothly outward) rather than a 1 px wire.
pub const ANAM_STAR_WIDTH: [f64; 2] = [2.05, 0.014];
/// Point-source streak horizontal falloff `[r0_px, power]` (`(r0 / (r0 + r))^power`).
pub const ANAM_STAR_FALLOFF: [f64; 2] = [22.0, 1.55];
/// Secondary soft cylindrical veil lobe `[width_scale, weight]` wrapping the core ribbon
/// for velvety real-glass optical falloff.
pub const ANAM_STAR_VEIL: [f64; 2] = [2.30, 0.14];
/// Wavelength stretch `[R, G, B]` along horizontal cylindrical diffraction axis.
pub const ANAM_DISPERSION: [f64; 3] = [1.06, 1.00, 0.92];
/// Subtle multi-coated anamorphic glass outer-tail tint (blended modestly at streak tails).
pub const ANAM_COAT_TINT: [f64; 3] = [0.58, 0.82, 1.00];
/// Maximum blend toward `ANAM_COAT_TINT` along outer tails of a neutral/cool point source.
pub const ANAM_COAT_MIX: f64 = 0.34;

/// Continuous HDR bloom horizontal streak threshold `[knee_lo, knee_hi]` in exposed linear
/// bloom-pyramid luminance (`bloom_tex * e_exp`, where `cam_bloom_part` passes ~0.0018 of
/// sunlit walls/skies and ~0.03..0.065 of warmly floodlit architectural stone vs ~0.10..0.55
/// of intense practicals, neon, headlights, and chrome glints).
/// Keeps flat sunlit concrete, asphalt, skies, and Ferry Building stone floodlights free of washout.
pub const ANAM_BLOOM_KNEE: [f64; 2] = [0.068, 0.23];
/// Continuous HDR bloom horizontal streak gain (exposed linear units; carries the primary
/// organic area-proportional cylindrical glow around bright streetlamps, neon, and headlights).
pub const ANAM_BLOOM_GAIN: f64 = 0.56;
/// Dense overlapping symmetric horizontal tap offsets (px at 1080p) into the half-res HDR bloom
/// texture (`steps <= 4.5 px`, strictly inside compact lamp core FWHM so near twin-globe lamps,
/// headlights, taillights, and chrome glints form a silky continuous streak with zero ghost beading).
pub const ANAM_BLOOM_TAPS_A: [f64; 4] = [2.5, 5.5, 9.0, 13.0];
pub const ANAM_BLOOM_TAPS_B: [f64; 4] = [17.5, 22.0, 26.5, 31.0];
/// Normalized Gaussian-exponential weights for the 8 symmetric horizontal pairs (sum to 0.500 per
/// side = 1.000 total across left + right).
pub const ANAM_BLOOM_WEIGHTS_A: [f64; 4] = [0.147, 0.113, 0.083, 0.059];
pub const ANAM_BLOOM_WEIGHTS_B: [f64; 4] = [0.040, 0.027, 0.018, 0.013];

/// Solar horizontal cylindrical streak gain (scaled by `cam_state.sun_e` and `cine.cam2.y`).
pub const ANAM_SUN_GAIN: f64 = 0.22;
/// Solar horizontal streak reach (px at 1080p) and vertical half-width (px at 1080p).
pub const ANAM_SUN_LEN_PX: f64 = 420.0;
pub const ANAM_SUN_WIDTH_PX: f64 = 4.2;
/// Cylindrical lateral chromatic dispersion anisotropy `[x_scale, y_scale]` in `cam_lens`.
pub const ANAM_CA_ANISO: [f64; 2] = [1.28, 0.78];
/// Upper cap on added scene-linear anamorphic energy per pixel (prevents highlight blowout
/// on Ferry Building night floodlights, illuminated clock dials, and clustered streetlamps).
pub const ANAM_MAX_ADD: f64 = 1.15;

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU reference of a single point source's horizontal anamorphic streak at pixel offset `(dx, dy)`
/// (at 1080p scale) for a source with core intensity `intensity`, spike length `spike_len_px`, and
/// unit-luminance linear colour `src_rgb`.
pub fn star_streak_rgb(dx: f64, dy: f64, intensity: f64, spike_len_px: f64, src_rgb: [f64; 3]) -> [f64; 3] {
    if !(intensity > 0.0) || !(spike_len_px > 0.0) {
        return [0.0; 3];
    }
    let len = (spike_len_px * ANAM_STAR_LEN_SCALE).clamp(ANAM_STAR_LEN_PX[0], ANAM_STAR_LEN_PX[1]);
    let along = dx.abs();
    let across = dy.abs();
    if along > len || across > 18.0 {
        return [0.0; 3];
    }
    let w = ANAM_STAR_WIDTH[0] + ANAM_STAR_WIDTH[1] * along;
    let w_veil = w * ANAM_STAR_VEIL[0];
    let vw = ANAM_STAR_VEIL[1];
    let v_prof = (1.0 - vw) * (-(across * across) / (w * w)).exp() / w
        + vw * (-(across * across) / (w_veil * w_veil)).exp() / w_veil;
    let taper = 1.0 - smoothstep(0.32, 1.0, along / len);
    let tail_t = smoothstep(0.08, 0.65, along / len);
    let r0 = ANAM_STAR_FALLOFF[0];
    let p = ANAM_STAR_FALLOFF[1];
    // Preserve warm/saturated source hues (e.g. red brake lights, amber sodium lamps) while adding
    // a restrained coated-lens cyan tint along outer tails of neutral/bright sources.
    let mx = src_rgb[0].max(src_rgb[1]).max(src_rgb[2]).max(1e-6);
    let mn = src_rgb[0].min(src_rgb[1]).min(src_rgb[2]).max(0.0);
    let sat = (mx - mn) / mx;
    let coat_w = ANAM_COAT_MIX * tail_t * (1.0 - 0.55 * sat);
    let mut out = [0.0; 3];
    for c in 0..3 {
        let rc = along / ANAM_DISPERSION[c];
        let fall = (r0 / (r0 + rc)).powf(p) / ANAM_DISPERSION[c];
        let tint = src_rgb[c] + (ANAM_COAT_TINT[c] - src_rgb[c]) * coat_w;
        let raw = (tint * intensity * ANAM_STAR_GAIN * v_prof * fall * taper).max(0.0);
        out[c] = (raw / (1.0 + raw / ANAM_MAX_ADD)).clamp(0.0, ANAM_MAX_ADD);
    }
    out
}

/// CPU reference of the continuous HDR bloom excess gate for an exposed linear luminance `y_exp`.
pub fn bloom_excess_gate(y_exp: f64) -> f64 {
    if !(y_exp > ANAM_BLOOM_KNEE[0]) {
        return 0.0;
    }
    smoothstep(ANAM_BLOOM_KNEE[0], ANAM_BLOOM_KNEE[1], y_exp)
}

/// WGSL constants and compile-time guard emitted into `cine_post::later_wgsl`.
pub fn wgsl(on: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    format!(
        "// (`--anamorphic-lens`) cylindrical anamorphic lens optics (anamorphic.rs)\n\
const SF_CAM_ANAMORPHIC: bool = {on};\n\
const ANAM_STAR_GAIN: f32 = {};\n\
const ANAM_STAR_LEN_SCALE: f32 = {};\n\
const ANAM_STAR_LEN_PX: vec2<f32> = vec2<f32>({}, {});\n\
const ANAM_STAR_WIDTH: vec2<f32> = vec2<f32>({}, {});\n\
const ANAM_STAR_FALLOFF: vec2<f32> = vec2<f32>({}, {});\n\
const ANAM_STAR_VEIL: vec2<f32> = vec2<f32>({}, {});\n\
const ANAM_DISPERSION: vec3<f32> = vec3<f32>({}, {}, {});\n\
const ANAM_COAT_TINT: vec3<f32> = vec3<f32>({}, {}, {});\n\
const ANAM_COAT_MIX: f32 = {};\n\
const ANAM_BLOOM_KNEE: vec2<f32> = vec2<f32>({}, {});\n\
const ANAM_BLOOM_GAIN: f32 = {};\n\
const ANAM_BLOOM_TAPS_A: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_BLOOM_TAPS_B: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_BLOOM_WEIGHTS_A: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_BLOOM_WEIGHTS_B: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_SUN_GAIN: f32 = {};\n\
const ANAM_SUN_LEN_PX: f32 = {};\n\
const ANAM_SUN_WIDTH_PX: f32 = {};\n\
const ANAM_CA_ANISO: vec2<f32> = vec2<f32>({}, {});\n\
const ANAM_MAX_ADD: f32 = {};\n",
        f(ANAM_STAR_GAIN),
        f(ANAM_STAR_LEN_SCALE),
        f(ANAM_STAR_LEN_PX[0]),
        f(ANAM_STAR_LEN_PX[1]),
        f(ANAM_STAR_WIDTH[0]),
        f(ANAM_STAR_WIDTH[1]),
        f(ANAM_STAR_FALLOFF[0]),
        f(ANAM_STAR_FALLOFF[1]),
        f(ANAM_STAR_VEIL[0]),
        f(ANAM_STAR_VEIL[1]),
        f(ANAM_DISPERSION[0]),
        f(ANAM_DISPERSION[1]),
        f(ANAM_DISPERSION[2]),
        f(ANAM_COAT_TINT[0]),
        f(ANAM_COAT_TINT[1]),
        f(ANAM_COAT_TINT[2]),
        f(ANAM_COAT_MIX),
        f(ANAM_BLOOM_KNEE[0]),
        f(ANAM_BLOOM_KNEE[1]),
        f(ANAM_BLOOM_GAIN),
        f(ANAM_BLOOM_TAPS_A[0]),
        f(ANAM_BLOOM_TAPS_A[1]),
        f(ANAM_BLOOM_TAPS_A[2]),
        f(ANAM_BLOOM_TAPS_A[3]),
        f(ANAM_BLOOM_TAPS_B[0]),
        f(ANAM_BLOOM_TAPS_B[1]),
        f(ANAM_BLOOM_TAPS_B[2]),
        f(ANAM_BLOOM_TAPS_B[3]),
        f(ANAM_BLOOM_WEIGHTS_A[0]),
        f(ANAM_BLOOM_WEIGHTS_A[1]),
        f(ANAM_BLOOM_WEIGHTS_A[2]),
        f(ANAM_BLOOM_WEIGHTS_A[3]),
        f(ANAM_BLOOM_WEIGHTS_B[0]),
        f(ANAM_BLOOM_WEIGHTS_B[1]),
        f(ANAM_BLOOM_WEIGHTS_B[2]),
        f(ANAM_BLOOM_WEIGHTS_B[3]),
        f(ANAM_SUN_GAIN),
        f(ANAM_SUN_LEN_PX),
        f(ANAM_SUN_WIDTH_PX),
        f(ANAM_CA_ANISO[0]),
        f(ANAM_CA_ANISO[1]),
        f(ANAM_MAX_ADD),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_gate_is_strictly_zero_on_sunlit_midtones_and_walls() {
        for y in [0.0, 0.0018, 0.005, 0.015, 0.04, 0.055] {
            assert_eq!(bloom_excess_gate(y), 0.0, "bloom_y={y} must not trigger horizontal streak");
        }
        assert!(bloom_excess_gate(0.13) > 0.25 && bloom_excess_gate(0.13) < 0.75);
        assert_eq!(bloom_excess_gate(0.30), 1.0);
    }

    #[test]
    fn star_streak_is_horizontal_bounded_monotonic_and_finite() {
        let white = [1.0, 1.0, 1.0];
        let c0 = star_streak_rgb(0.0, 0.0, 1.2, 60.0, white);
        let c20 = star_streak_rgb(20.0, 0.0, 1.2, 60.0, white);
        let c60 = star_streak_rgb(60.0, 0.0, 1.2, 60.0, white);
        let v_off = star_streak_rgb(0.0, 6.0, 1.2, 60.0, white);
        let far = star_streak_rgb(260.0, 0.0, 1.2, 60.0, white);
        assert!(c0[1] > c20[1] && c20[1] > c60[1] && c60[1] > 0.0, "monotonic horizontal decay");
        assert!(c20[1] > v_off[1] * 10.0, "anamorphic streak must stay tightly horizontal");
        assert_eq!(far, [0.0; 3], "streak must taper to exact zero beyond reach");
        // Outer tail shifts subtly toward coated cyan-blue on neutral sources while staying restrained.
        assert!(c60[2] > c60[0] * 1.05, "outer tail carries subtle coated cool tint: {c60:?}");
        // Warm red source retains warm dominance even at tail.
        let red = star_streak_rgb(40.0, 0.0, 1.2, 60.0, [2.4, 0.35, 0.15]);
        assert!(red[0] > red[2] * 2.0, "red brake/neon source must keep warm hue: {red:?}");
        for v in c0.iter().chain(&c20).chain(&c60).chain(&red) {
            assert!(v.is_finite() && *v >= 0.0 && *v <= ANAM_MAX_ADD);
        }
    }

    #[test]
    fn bloom_taps_overlap_continuously_and_sum_to_unit_weight() {
        let taps: Vec<f64> = ANAM_BLOOM_TAPS_A.into_iter().chain(ANAM_BLOOM_TAPS_B).collect();
        let wts: Vec<f64> = ANAM_BLOOM_WEIGHTS_A.into_iter().chain(ANAM_BLOOM_WEIGHTS_B).collect();
        assert!(taps[0] <= 3.0, "innermost tap blends seamlessly from compact lamp core");
        for w in taps.windows(2) {
            let gap = w[1] - w[0];
            assert!(gap > 0.0 && gap <= 4.5, "adjacent bloom taps must stay <= 4.5 px to prevent ghost beading (gap={gap})");
        }
        for w in wts.windows(2) {
            assert!(w[0] > w[1] && w[1] > 0.0, "bloom tap weights must strictly decay");
        }
        let sum_both = 2.0 * wts.iter().sum::<f64>();
        assert!((sum_both - 1.0).abs() < 1e-9, "symmetric weights must sum to 1.0, got {sum_both}");
    }

    #[test]
    fn wgsl_toggle_emits_compile_time_guard() {
        assert!(wgsl(false).contains("const SF_CAM_ANAMORPHIC: bool = false;"));
        assert!(wgsl(true).contains("const SF_CAM_ANAMORPHIC: bool = true;"));
    }
}
