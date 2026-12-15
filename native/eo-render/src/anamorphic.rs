//! (`--anamorphic-lens` / `--no-anamorphic-lens`, `CAM_BIT_ANAMORPHIC`, `SF_CAM_ANAMORPHIC`)
//! Physically grounded anamorphic cylindrical-element lens optics executed strictly
//! post-TAA and pre-AgX tonemap in scene-linear exposed HDR (`look_cine_camera.wgsl` +
//! `look_cine_anamorphic.wgsl`), with zero additional render passes or render targets:
//!
//! 1. **Peak-aware point-source extraction & horizontal diffraction streaks**
//!    (`cine_camera.wgsl` + `cam_anamorphic_stars`): tracks both block mean and local peak
//!    pixel luminance (`ANAM_DETECT_PEAK`, `ANAM_PIXEL_PEAK`, `ANAM_CONTRAST_MIN`) so crisp
//!    high-contrast headlamps, ruby brake lights, underpass soffit luminaires, streetlamps,
//!    and daylight/golden-hour chrome/windshield glints enter `cam_stars` cleanly while flat
//!    sunlit concrete, asphalt, and skies stay strictly at zero. Draws silky horizontal
//!    cylindrical streaks with wavelength-dependent dispersion, refined coated blue-cyan
//!    outer-tail tinting (preserving ruby/amber source chroma), and subtle veiling/ghosting
//!    on intense emitters.
//! 2. **2-band continuous HDR bloom horizontal streak** (`cam_anamorphic_bloom`):
//!    8 dense overlapping core pairs (`2.5..26 px` at 1080p) plus 4 smoothly filtered wide
//!    tail pairs reaching `~115 px` on the post-TAA HDR `bloom_tex`, gated cleanly at
//!    `ANAM_BLOOM_KNEE` so sunlit walls/skies remain exact zero while emitters & wet reflections
//!    sweep smoothly across the frame with zero ghost beading.
//! 3. **Solar cylindrical streak & 2:1 elliptical ghosts** (`cam_anamorphic_sun`): gated
//!    strictly by the visible solar disc energy (`cam_state.sun_e`, zero when occluded).
//! 4. **Cylindrical lateral dispersion & 1.65:1 vertical oval bokeh** in `cam_lens`,
//!    `cam_dof`, and `dof.wgsl`.
//!
//! Compiled out completely when `--no-anamorphic-lens` is passed or on default `medium`
//! (`SF_CAM_ANAMORPHIC = false`, `0.000 ms` overhead).

/// Command-line switch and its kill switch (last given wins).
pub const SWITCH: &str = "--anamorphic-lens";
pub const SWITCH_OFF: &str = "--no-anamorphic-lens";
pub const SWITCHES: [&str; 2] = [SWITCH, SWITCH_OFF];

/// Peak-aware point-source extraction thresholds in `cine_camera.wgsl` (exposed linear units;
/// active only when `SF_CAM_ANAMORPHIC` is true so `--no-anamorphic-lens` stays bit-identical):
/// - `ANAM_DETECT_PEAK`: minimum of the 4x4 cell's max 2x2 tap (optical red-aware luma) to refine.
/// - `ANAM_PIXEL_PEAK`: minimum single-pixel peak inside the 4x4 block.
/// - `ANAM_CONTRAST_MIN`: minimum `peak / max(surround, 0.35)` contrast ratio so flat sunlit
///   concrete walls, asphalt, and open skies never trigger while compact glints & lamps do.
/// - `ANAM_SPIKE_MIN_PX`: lower radial-spike length floor (`fc >= ~11` vs legacy `40.7`) so
///   real car headlamps, brake lights, underpass luminaires, and specular glints pass cleanly.
pub const ANAM_DETECT_PEAK: f64 = 2.15;
pub const ANAM_PIXEL_PEAK: f64 = 3.15;
pub const ANAM_CONTRAST_MIN: f64 = 2.85;
pub const ANAM_SPIKE_MIN_PX: f64 = 3.8;

/// Horizontal point-source diffraction streak intensity scale (exposed linear units).
/// Horizontal point-source diffraction streak intensity scale (exposed linear units).
pub const ANAM_STAR_GAIN: f64 = 0.96;
/// Horizontal point-source streak length multiplier over `cam_stars` radial spike length.
pub const ANAM_STAR_LEN_SCALE: f64 = 2.95;
/// Clamp range `[min_px, max_px]` (at 1080p) for point-source horizontal streaks.
pub const ANAM_STAR_LEN_PX: [f64; 2] = [56.0, 300.0];
/// Point-source streak core vertical half-width `[base_px, spread_per_px]` at 1080p.
pub const ANAM_STAR_WIDTH: [f64; 2] = [1.10, 0.0036];
/// Point-source streak horizontal falloff `[r0_px, power]` (`(r0 / (r0 + r))^power`).
pub const ANAM_STAR_FALLOFF: [f64; 2] = [24.0, 1.50];
/// Secondary soft cylindrical veil lobe `[width_scale, weight]` wrapping the core ribbon
/// for velvety real-glass optical falloff.
pub const ANAM_STAR_VEIL: [f64; 2] = [2.30, 0.14];
/// Wavelength stretch `[R, G, B]` along horizontal cylindrical diffraction axis.
pub const ANAM_DISPERSION: [f64; 3] = [1.08, 1.00, 0.90];
/// Refined multi-coated anamorphic glass outer-tail tint (blended modestly at streak tails).
pub const ANAM_COAT_TINT: [f64; 3] = [0.44, 0.78, 1.00];
/// Maximum blend toward `ANAM_COAT_TINT` along outer tails of a neutral/cool point source.
pub const ANAM_COAT_MIX: f64 = 0.50;

/// Continuous HDR bloom horizontal streak threshold `[knee_lo, knee_hi]` in exposed linear
/// bloom-pyramid luminance (`bloom_tex * e_exp`, where post-Karis `cam_bloom_part` passes
/// ~0.0018..0.012 on sunlit concrete/walls/skies vs ~0.018..0.45 on real practicals, brake
/// lights, headlights, tunnel luminaires, wet reflections, and specular glints).
/// Keeps flat sunlit concrete, asphalt, and skies at exact zero.
pub const ANAM_BLOOM_KNEE: [f64; 2] = [0.014, 0.072];
/// Continuous HDR bloom horizontal streak gain (exposed linear units).
pub const ANAM_BLOOM_GAIN: f64 = 1.12;
/// Band 1: 8 dense overlapping symmetric horizontal core tap offsets (px at 1080p) into the
/// half-res HDR bloom texture (`steps <= 4.0 px`, strictly inside compact lamp core FWHM for
/// a silky zero-beading inner core).
pub const ANAM_BLOOM_TAPS_A: [f64; 4] = [2.5, 5.0, 8.0, 11.5];
pub const ANAM_BLOOM_TAPS_B: [f64; 4] = [15.0, 18.5, 22.0, 26.0];
/// Band 2: 4 wide smoothly-filtered symmetric horizontal tail tap centres (px at 1080p);
/// each samples a paired horizontal micro-box `(tap - span, tap + span)` extending continuously
/// to `120.5 px` at 1080p with zero ghost beading.
pub const ANAM_BLOOM_TAPS_C: [f64; 4] = [36.0, 53.0, 76.0, 106.0];
pub const ANAM_BLOOM_SPANS_C: [f64; 4] = [5.5, 8.0, 11.0, 14.5];
/// Normalized Gaussian-exponential weights for the 12 symmetric horizontal pairs (sum to 0.500
/// per side = 1.000 total across left + right, strictly decaying).
pub const ANAM_BLOOM_WEIGHTS_A: [f64; 4] = [0.104, 0.086, 0.070, 0.056];
pub const ANAM_BLOOM_WEIGHTS_B: [f64; 4] = [0.044, 0.034, 0.026, 0.021];
pub const ANAM_BLOOM_WEIGHTS_C: [f64; 4] = [0.020, 0.016, 0.013, 0.010];

/// Solar horizontal cylindrical streak gain (scaled by `cam_state.sun_e` and `cine.cam2.y`).
pub const ANAM_SUN_GAIN: f64 = 0.24;
/// Solar horizontal streak reach (px at 1080p) and vertical half-width (px at 1080p).
pub const ANAM_SUN_LEN_PX: f64 = 440.0;
pub const ANAM_SUN_WIDTH_PX: f64 = 4.0;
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
    if along > len || across > 22.0 {
        return [0.0; 3];
    }
    let w = ANAM_STAR_WIDTH[0] + ANAM_STAR_WIDTH[1] * along;
    let w_veil = w * ANAM_STAR_VEIL[0];
    let vw = ANAM_STAR_VEIL[1];
    let v_prof = (1.0 - vw) * (-(across * across) / (w * w)).exp() / w
        + vw * (-(across * across) / (w_veil * w_veil)).exp() / w_veil;
    let taper = 1.0 - smoothstep(0.30, 1.0, along / len);
    let tail_t = smoothstep(0.06, 0.58, along / len);
    let r0 = ANAM_STAR_FALLOFF[0];
    let p = ANAM_STAR_FALLOFF[1];
    // Preserve warm/saturated source hues (e.g. red brake lights, amber sodium lamps) while adding
    // a refined coated-lens cyan-cobalt tint along outer tails of neutral/bright sources.
    let mx = src_rgb[0].max(src_rgb[1]).max(src_rgb[2]).max(1e-6);
    let mn = src_rgb[0].min(src_rgb[1]).min(src_rgb[2]).max(0.0);
    let sat = (mx - mn) / mx;
    let coat_w = ANAM_COAT_MIX * tail_t * (1.0 - 0.72 * sat);
    let amp = intensity.powf(0.72) * ANAM_STAR_GAIN;
    let mut out = [0.0; 3];
    for c in 0..3 {
        let rc = along / ANAM_DISPERSION[c];
        let fall = (r0 / (r0 + rc)).powf(p) / ANAM_DISPERSION[c];
        let tint = src_rgb[c] + (ANAM_COAT_TINT[c] - src_rgb[c]) * coat_w;
        let raw = (tint * amp * v_prof * fall * taper).max(0.0);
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

/// WGSL constants and compile-time guard emitted into `cine_post::camera_wgsl`.
pub fn wgsl(on: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    format!(
        "// (`--anamorphic-lens`) cylindrical anamorphic lens optics (anamorphic.rs)\n\
const SF_CAM_ANAMORPHIC: bool = {on};\n\
const ANAM_DETECT_PEAK: f32 = {};\n\
const ANAM_PIXEL_PEAK: f32 = {};\n\
const ANAM_CONTRAST_MIN: f32 = {};\n\
const ANAM_SPIKE_MIN_PX: f32 = {};\n\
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
const ANAM_BLOOM_TAPS_C: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_BLOOM_SPANS_C: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_BLOOM_WEIGHTS_A: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_BLOOM_WEIGHTS_B: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_BLOOM_WEIGHTS_C: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const ANAM_SUN_GAIN: f32 = {};\n\
const ANAM_SUN_LEN_PX: f32 = {};\n\
const ANAM_SUN_WIDTH_PX: f32 = {};\n\
const ANAM_CA_ANISO: vec2<f32> = vec2<f32>({}, {});\n\
const ANAM_MAX_ADD: f32 = {};\n",
        f(ANAM_DETECT_PEAK),
        f(ANAM_PIXEL_PEAK),
        f(ANAM_CONTRAST_MIN),
        f(ANAM_SPIKE_MIN_PX),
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
        f(ANAM_BLOOM_TAPS_C[0]),
        f(ANAM_BLOOM_TAPS_C[1]),
        f(ANAM_BLOOM_TAPS_C[2]),
        f(ANAM_BLOOM_TAPS_C[3]),
        f(ANAM_BLOOM_SPANS_C[0]),
        f(ANAM_BLOOM_SPANS_C[1]),
        f(ANAM_BLOOM_SPANS_C[2]),
        f(ANAM_BLOOM_SPANS_C[3]),
        f(ANAM_BLOOM_WEIGHTS_A[0]),
        f(ANAM_BLOOM_WEIGHTS_A[1]),
        f(ANAM_BLOOM_WEIGHTS_A[2]),
        f(ANAM_BLOOM_WEIGHTS_A[3]),
        f(ANAM_BLOOM_WEIGHTS_B[0]),
        f(ANAM_BLOOM_WEIGHTS_B[1]),
        f(ANAM_BLOOM_WEIGHTS_B[2]),
        f(ANAM_BLOOM_WEIGHTS_B[3]),
        f(ANAM_BLOOM_WEIGHTS_C[0]),
        f(ANAM_BLOOM_WEIGHTS_C[1]),
        f(ANAM_BLOOM_WEIGHTS_C[2]),
        f(ANAM_BLOOM_WEIGHTS_C[3]),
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
        for y in [0.0, 0.0018, 0.005, 0.010, 0.012, 0.014] {
            assert_eq!(bloom_excess_gate(y), 0.0, "bloom_y={y} must not trigger horizontal streak");
        }
        assert!(bloom_excess_gate(0.05) > 0.25 && bloom_excess_gate(0.05) < 0.75);
        assert_eq!(bloom_excess_gate(0.10), 1.0);
    }

    #[test]
    fn star_streak_is_horizontal_bounded_monotonic_and_finite() {
        let white = [1.0, 1.0, 1.0];
        let c0 = star_streak_rgb(0.0, 0.0, 1.2, 60.0, white);
        let c20 = star_streak_rgb(20.0, 0.0, 1.2, 60.0, white);
        let c80 = star_streak_rgb(80.0, 0.0, 1.2, 60.0, white);
        let v_off = star_streak_rgb(0.0, 6.0, 1.2, 60.0, white);
        let far = star_streak_rgb(280.0, 0.0, 1.2, 60.0, white);
        assert!(c0[1] > c20[1] && c20[1] > c80[1] && c80[1] > 0.0, "monotonic horizontal decay");
        assert!(c20[1] > v_off[1] * 8.0, "anamorphic streak must stay tightly horizontal");
        assert_eq!(far, [0.0; 3], "streak must taper to exact zero beyond reach");
        // Outer tail shifts subtly toward coated cyan-blue on neutral sources while staying restrained.
        assert!(c80[2] > c80[0] * 1.15, "outer tail carries refined coated cool tint: {c80:?}");
        // Warm red source retains warm dominance even at tail.
        let red = star_streak_rgb(50.0, 0.0, 1.2, 60.0, [2.4, 0.35, 0.15]);
        assert!(red[0] > red[2] * 2.0, "red brake/neon source must keep warm hue: {red:?}");
        for v in c0.iter().chain(&c20).chain(&c80).chain(&red) {
            assert!(v.is_finite() && *v >= 0.0 && *v <= ANAM_MAX_ADD);
        }
    }

    #[test]
    fn bloom_taps_overlap_continuously_and_sum_to_unit_weight() {
        let core_taps: Vec<f64> = ANAM_BLOOM_TAPS_A.into_iter().chain(ANAM_BLOOM_TAPS_B).collect();
        let wts: Vec<f64> = ANAM_BLOOM_WEIGHTS_A
            .into_iter()
            .chain(ANAM_BLOOM_WEIGHTS_B)
            .chain(ANAM_BLOOM_WEIGHTS_C)
            .collect();
        assert!(core_taps[0] <= 3.0, "innermost tap blends seamlessly from compact lamp core");
        for w in core_taps.windows(2) {
            let gap = w[1] - w[0];
            assert!(gap > 0.0 && gap <= 4.0, "adjacent core bloom taps must stay <= 4.0 px to prevent ghost beading (gap={gap})");
        }
        // Wide tail paired taps reach > 100 px with smooth overlapping envelopes.
        let mut prev_hi = *core_taps.last().unwrap();
        for (tap, span) in ANAM_BLOOM_TAPS_C.into_iter().zip(ANAM_BLOOM_SPANS_C) {
            assert!(tap - span > prev_hi && (tap - span) - prev_hi <= 6.0, "tail band must bridge smoothly from {prev_hi} to {}", tap - span);
            prev_hi = tap + span;
        }
        assert!(prev_hi >= 100.0 && prev_hi <= 125.0, "wide tail reach must land in 100..125 px, got {prev_hi}");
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
        assert!(wgsl(true).contains("const ANAM_DETECT_PEAK: f32 ="));
        assert!(wgsl(true).contains("const ANAM_BLOOM_TAPS_C: vec4<f32> ="));
    }
}
