//! (`--adapt-glare` / `--no-adapt-glare`, `CAM_BIT_ADAPT_GLARE`, `SF_CAM_ADAPT_GLARE`)
//! Physically grounded transient dark-to-light eye-adaptation glare executed strictly
//! post-TAA and pre-tonemap in exposed scene-linear HDR (`hyper_tonemap.wgsl` and
//! `look_cine_camera.wgsl`, driven by `cine_camera.wgsl` `cam_adapt` + `look_cine_adapt_glare.wgsl`).
//!
//! When the eye is adapted to darkness (night street, dim alley, shaded doorway, garage,
//! or transit tunnel) and suddenly encounters a bright light source (streetlamp, oncoming
//! headlights, neon signage, or daylight emerging from a tunnel/shade), the dilated pupil
//! produces a brief dazzling optical burst:
//!
//! 1. **Velvety tear-meniscus horizontal streak** (`cam_adapt_glare_stars` + `cam_adapt_glare_bloom`):
//!    organic multi-lobe horizontal glare ribbon with chromatic dispersion and gentle outer
//!    silvery-cyan tinting that preserves saturated amber/red lamp hues.
//! 2. **Shimmering 6+12-ray ciliary corona starburst** (`cam_adapt_glare_stars` + `cam_adapt_glare_sun`):
//!    micro-scintillating ocular diffraction needles around point sources and visible sun
//!    that spike rapidly (~0.08–0.12 s) and settle earlier than the silky horizontal streak.
//! 3. **Localized dazzle bloom halo & tunnel-exit bloom veil** (`cam_adapt_glare_bloom`):
//!    strictly proportional to exposed scene bloom (`f(0) = 0`, zero milky black-floor lift).
//! 4. **Smooth physiological decay to exact zero**: over ~0.6–1.6 s as the eye adapts to
//!    the new luminance, both burst and veil smoothly decay to `0.000`, leaving crisp steady
//!    vision with zero permanent lines or haze. Re-arms cleanly after returning to darkness.
//!
//! Automatically ON in `--play` and `--play-look` (`--no-adapt-glare` kill switch);
//! compiled out completely when off (`SF_CAM_ADAPT_GLARE = false`, `0.000 ms` overhead).

/// Command-line switch and its kill switch (last given wins).
pub const SWITCH: &str = "--adapt-glare";
pub const SWITCH_OFF: &str = "--no-adapt-glare";
pub const SWITCHES: [&str; 2] = [SWITCH, SWITCH_OFF];

/// 99.98% frame peak luminance quantile (~25 4x4 blocks at 1080p) so isolated headlights
/// or storefront signs register even when smaller than 0.1% (`CAM_TOP_SHARE`).
pub const GLARE_PEAK_SHARE: f64 = 0.9998;
/// Fast physiological onset attack rate (1/s): reaches ~83% by 0.08 s and ~93% by 0.12 s.
pub const GLARE_ATTACK_RATE: f64 = 22.0;
/// Smooth physiological decay rate (1/s) for the dazzling burst (visual envelope settles to 0 by ~1.4-1.5 s).
pub const GLARE_DECAY_RATE: f64 = 3.4;
/// Slightly slower decay rate (1/s) for global tunnel/doorway exit bloom veil.
pub const GLARE_VEIL_DECAY_RATE: f64 = 2.4;
/// Adaptation baseline rates (1/s): light adaptation (up) and dark re-arming (down).
pub const GLARE_ADAPT_UP_RATE: f64 = 2.6;
pub const GLARE_ADAPT_DOWN_RATE: f64 = 0.95;
pub const GLARE_PEAK_UP_RATE: f64 = 3.6;
pub const GLARE_PEAK_DOWN_RATE: f64 = 1.15;
/// Organic shimmer phase angular speed (rad/s) during active dazzle.
pub const GLARE_SHIMMER_SPEED: f64 = 11.0;

/// Daytime pupil openness EV window `[dark_ev, bright_ev]` in scene-linear log2 units
/// (`-4.4..-2.3`: 0.0 in sunlit/overcast daylight, 0.7..1.0 in deep shade/doorway/tunnel).
pub const GLARE_PUPIL_DAY_EV: [f64; 2] = [-4.4, -2.3];
/// Minimum nocturnal dilated pupil factor (mesopic/scotopic night floor).
pub const GLARE_PUPIL_NIGHT_MIN: f64 = 0.85;
/// Global mean luminance jump deadband `[lo_ev, hi_ev]` for doorway/tunnel exits.
pub const GLARE_GLOBAL_JUMP_EV: [f64; 2] = [0.85, 3.2];
/// Local peak/emitter jump deadband `[lo_ev, hi_ev]` for streetlamps, headlights, and neon.
pub const GLARE_PEAK_JUMP_EV: [f64; 2] = [1.15, 3.8];
/// Exposed-EV gate above middle grey `[lo_ev, hi_ev]` requiring genuinely over-white emitters.
pub const GLARE_BRIGHT_GATE_EV: [f64; 2] = [1.2, 3.2];
/// Visual output envelope threshold `[lo, hi]` (`smoothstep` forces exact 0.0 once settled).
pub const GLARE_ENV_GATE: [f64; 2] = [0.025, 0.95];

/// Point-source tear-meniscus horizontal streak gain (exposed linear units at full burst).
pub const GLARE_STAR_STREAK_GAIN: f64 = 1.15;
/// Point-source shimmering 6+12-ray ciliary corona starburst gain (exposed linear units).
pub const GLARE_STAR_CORONA_GAIN: f64 = 0.95;
/// Horizontal streak length multiplier and `[min_px, max_px]` clamp at 1080p.
pub const GLARE_STAR_LEN_SCALE: f64 = 2.4;
pub const GLARE_STAR_LEN_PX: [f64; 2] = [38.0, 260.0];
/// Ciliary corona radius multiplier and `[min_px, max_px]` clamp at 1080p.
pub const GLARE_CORONA_RAD_SCALE: f64 = 1.35;
pub const GLARE_CORONA_RAD_PX: [f64; 2] = [28.0, 115.0];
/// Tear-meniscus streak core vertical half-width `[base_px, spread_per_px]` at 1080p.
pub const GLARE_STAR_WIDTH: [f64; 2] = [1.85, 0.016];
/// Horizontal streak falloff `[r0_px, power]`.
pub const GLARE_STAR_FALLOFF: [f64; 2] = [28.0, 1.38];
/// Secondary soft tear-film veil `[width_scale, weight]` wrapping the core streak.
pub const GLARE_STAR_VEIL: [f64; 2] = [3.10, 0.26];
/// Prismatic RGB radial/horizontal stretch `[R, G, B]`.
pub const GLARE_DISPERSION: [f64; 3] = [1.07, 1.00, 0.91];
/// Subtle ocular silvery-cyan outer-tail tint (preserving warm/red emitter hues).
pub const GLARE_TINT: [f64; 3] = [0.68, 0.88, 1.00];
pub const GLARE_TINT_MIX: f64 = 0.30;

/// Continuous HDR bloom threshold `[knee_lo, knee_hi]` in exposed bloom-pyramid luminance.
pub const GLARE_BLOOM_KNEE: [f64; 2] = [0.055, 0.19];
/// Continuous HDR horizontal bloom streak gain (exposed linear units at full burst).
pub const GLARE_BLOOM_GAIN: f64 = 1.05;
/// Localized dazzle bloom halo gain around over-white emitters.
pub const GLARE_HALO_GAIN: f64 = 0.85;
/// Global tunnel/doorway-exit bloom-weighted veil gain (`f(0) = 0`, strictly bloom-proportional).
pub const GLARE_VEIL_GAIN: f64 = 0.42;
/// 6 symmetric horizontal bilinear tap offsets (px at 1080p) into half-res HDR `bloom_tex`.
pub const GLARE_BLOOM_TAPS_A: [f64; 4] = [3.0, 7.5, 13.5, 21.0];
pub const GLARE_BLOOM_TAPS_B: [f64; 2] = [30.0, 41.0];
/// Smooth normalized weights per side (sum to 0.500 per side = 1.000 across left + right).
pub const GLARE_BLOOM_WEIGHTS_A: [f64; 4] = [0.160, 0.125, 0.090, 0.060];
pub const GLARE_BLOOM_WEIGHTS_B: [f64; 2] = [0.040, 0.025];

/// Solar disc dazzle burst gain & reach (px at 1080p).
pub const GLARE_SUN_GAIN: f64 = 0.72;
pub const GLARE_SUN_LEN_PX: f64 = 460.0;
pub const GLARE_SUN_CORONA_PX: f64 = 145.0;
/// Smooth C1 soft-shoulder cap on total added scene-linear glare energy (rolls cleanly into AgX).
pub const GLARE_MAX_ADD: f64 = 2.60;

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU reference state matching the 5 appended `CamState` fields in `cine_camera.wgsl`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GlareState {
    pub adapt_ev: f64,
    pub peak_ev: f64,
    pub burst: f64,
    pub phase: f64,
    pub veil: f64,
}

impl GlareState {
    /// Visual burst envelope `eff_b` matching `look_cine_adapt_glare.wgsl` (`0.0` once settled).
    pub fn eff_burst(self) -> f64 {
        smoothstep(GLARE_ENV_GATE[0], GLARE_ENV_GATE[1], self.burst)
    }

    /// Visual tunnel-exit veil envelope `eff_v` matching `look_cine_adapt_glare.wgsl`.
    pub fn eff_veil(self) -> f64 {
        smoothstep(GLARE_ENV_GATE[0], GLARE_ENV_GATE[1], self.veil)
    }
}

/// Advance the CPU reference adaptation-glare state by `dt` seconds.
///
/// Mirrors `cine_camera.wgsl` `cam_adapt` bit-for-bit in logic:
/// - `mean_scene`: exposure-invariant scene log2 mean luminance (`st.mean - ev_hour`)
/// - `peak_scene`: exposure-invariant scene log2 peak/emitter luminance
/// - `exposed_ev`: `st.ev` (`log2(look.key.w * st.gain)`)
/// - `sun_y`: solar elevation sine (`look.sun.y`)
/// - `cut`: true on frame 0 or camera teleport (`> 25 m`), snapping baselines with zero burst
pub fn step_state(
    prev: GlareState,
    mean_scene: f64,
    peak_scene: f64,
    exposed_ev: f64,
    sun_y: f64,
    dt: f64,
    cut: bool,
) -> GlareState {
    if cut || !prev.adapt_ev.is_finite() || !prev.peak_ev.is_finite() {
        return GlareState {
            adapt_ev: mean_scene,
            peak_ev: peak_scene,
            burst: 0.0,
            phase: 0.0,
            veil: 0.0,
        };
    }
    let dt = dt.clamp(1.0 / 240.0, 0.25);
    let alt_deg = sun_y.clamp(-1.0, 1.0).asin().to_degrees();
    let day = smoothstep(-9.0, 2.0, alt_deg);
    let day_pupil = 1.0 - smoothstep(GLARE_PUPIL_DAY_EV[0], GLARE_PUPIL_DAY_EV[1], prev.adapt_ev);
    let pupil_open = day_pupil.max(GLARE_PUPIL_NIGHT_MIN * (1.0 - day)).clamp(0.0, 1.0);

    let drv_global = smoothstep(
        GLARE_GLOBAL_JUMP_EV[0],
        GLARE_GLOBAL_JUMP_EV[1],
        (mean_scene - prev.adapt_ev).max(0.0),
    );
    let drv_peak = smoothstep(
        GLARE_PEAK_JUMP_EV[0],
        GLARE_PEAK_JUMP_EV[1],
        (peak_scene - prev.peak_ev).max(0.0),
    );
    let bright_gate = smoothstep(
        GLARE_BRIGHT_GATE_EV[0],
        GLARE_BRIGHT_GATE_EV[1],
        peak_scene + exposed_ev - 0.18_f64.log2(),
    );
    let drive = (drv_global.max(drv_peak) * pupil_open * bright_gate).clamp(0.0, 1.0);
    let veil_drive = (drv_global * pupil_open * bright_gate).clamp(0.0, 1.0);

    let b_rate = if drive > prev.burst { GLARE_ATTACK_RATE } else { GLARE_DECAY_RATE };
    let mut burst = prev.burst + (drive - prev.burst) * (1.0 - (-dt * b_rate).exp());
    if drive < 0.002 && burst < 0.004 {
        burst = 0.0;
    }

    let v_rate = if veil_drive > prev.veil { GLARE_ATTACK_RATE * 0.65 } else { GLARE_VEIL_DECAY_RATE };
    let mut veil = prev.veil + (veil_drive - prev.veil) * (1.0 - (-dt * v_rate).exp());
    if veil_drive < 0.002 && veil < 0.004 {
        veil = 0.0;
    }

    let a_rate = if mean_scene > prev.adapt_ev { GLARE_ADAPT_UP_RATE } else { GLARE_ADAPT_DOWN_RATE };
    let adapt_ev = prev.adapt_ev + (mean_scene - prev.adapt_ev) * (1.0 - (-dt * a_rate).exp());

    let p_rate = if peak_scene > prev.peak_ev { GLARE_PEAK_UP_RATE } else { GLARE_PEAK_DOWN_RATE };
    let peak_ev = prev.peak_ev + (peak_scene - prev.peak_ev) * (1.0 - (-dt * p_rate).exp());

    let phase = if burst > 0.0 {
        (prev.phase + dt * GLARE_SHIMMER_SPEED) % (std::f64::consts::TAU * 10.0)
    } else {
        0.0
    };

    GlareState {
        adapt_ev,
        peak_ev,
        burst: burst.clamp(0.0, 1.0),
        phase,
        veil: veil.clamp(0.0, 1.0),
    }
}

/// CPU reference of a single point source's transient glare (horizontal streak + 6+12 ciliary
/// corona starburst) at pixel offset `(dx, dy)` (1080p scale) for burst envelope `eff_b` in `[0, 1]`.
pub fn star_glare_rgb(
    dx: f64,
    dy: f64,
    intensity: f64,
    spike_len_px: f64,
    src_rgb: [f64; 3],
    eff_b: f64,
    phase: f64,
    seed: f64,
    anamorphic_on: bool,
) -> [f64; 3] {
    if !(eff_b > 0.0) || !(intensity > 0.0) || !(spike_len_px > 0.0) {
        return [0.0; 3];
    }
    let burst_streak = eff_b.max(1e-6).powf(1.15);
    let burst_star = eff_b.max(1e-6).powf(1.45);
    let along = dx.abs();
    let across = dy.abs();
    let r = (dx * dx + dy * dy).sqrt();
    let len = (spike_len_px * GLARE_STAR_LEN_SCALE)
        .clamp(GLARE_STAR_LEN_PX[0], GLARE_STAR_LEN_PX[1])
        * (0.35 + 0.65 * burst_streak);
    let star_rad = (spike_len_px * GLARE_CORONA_RAD_SCALE)
        .clamp(GLARE_CORONA_RAD_PX[0], GLARE_CORONA_RAD_PX[1])
        * (0.30 + 0.70 * burst_star);

    let mx = src_rgb[0].max(src_rgb[1]).max(src_rgb[2]).max(1e-6);
    let mn = src_rgb[0].min(src_rgb[1]).min(src_rgb[2]).max(0.0);
    let sat = (mx - mn) / mx;
    let blink_mod = (phase * 2.3 + seed).sin() * (phase * 3.7 + seed * 0.6).sin();
    let anam_k = if anamorphic_on { 0.70 } else { 1.0 };

    let mut acc = [0.0; 3];
    // 1. Velvety tear-meniscus horizontal streak
    if along <= len && across <= 28.0 {
        let w = GLARE_STAR_WIDTH[0] + GLARE_STAR_WIDTH[1] * along;
        let w_veil = w * GLARE_STAR_VEIL[0];
        let vw = GLARE_STAR_VEIL[1];
        let v_prof = (1.0 - vw) * (-(across * across) / (w * w)).exp() / w
            + vw * (-(across * across) / (w_veil * w_veil)).exp() / w_veil;
        let taper = 1.0 - smoothstep(0.30, 1.0, along / len.max(1.0));
        let tail_t = smoothstep(0.10, 0.68, along / len.max(1.0));
        let tint_w = GLARE_TINT_MIX * tail_t * (1.0 - 0.55 * sat);
        let shimmer = 0.84 + 0.16 * blink_mod;
        for c in 0..3 {
            let rc = along / GLARE_DISPERSION[c];
            let fall = (GLARE_STAR_FALLOFF[0] / (GLARE_STAR_FALLOFF[0] + rc)).powf(GLARE_STAR_FALLOFF[1])
                / GLARE_DISPERSION[c];
            let col = src_rgb[c] + (GLARE_TINT[c] - src_rgb[c]) * tint_w;
            acc[c] += (col * fall * intensity * GLARE_STAR_STREAK_GAIN * anam_k * burst_streak * v_prof * taper * shimmer).max(0.0);
        }
    }
    // 2. Shimmering 6+12-ray ciliary corona starburst
    if r <= star_rad {
        let ang = dy.atan2(dx);
        let c6 = (3.0 * (ang + seed * 0.11)).cos().abs();
        let c6_2 = c6 * c6;
        let c6_4 = c6_2 * c6_2;
        let c6_8 = c6_4 * c6_4;
        let c6_18 = c6_8 * c6_8 * c6_2;
        let c12 = (6.0 * (ang + 0.261_799_4 + seed * 0.17)).cos().abs();
        let c12_2 = c12 * c12;
        let c12_4 = c12_2 * c12_2;
        let c12_8 = c12_4 * c12_4;
        let c12_16 = c12_8 * c12_8;
        let c12_28 = c12_16 * c12_8 * c12_4;
        let scint = 0.72 + 0.28 * (ang * 24.0 + r * 0.14 - phase * 3.1 + seed).sin();
        let twinkle = 0.80 + 0.20 * blink_mod;
        let ray_prof = (0.72 * c6_18 + 0.42 * c12_28) * scint * twinkle + 0.22 * (-r / 9.5).exp();
        let r_taper = 1.0 - smoothstep(0.28, 1.0, r / star_rad.max(1.0));
        let disp = [1.08, 1.00, 0.90];
        for c in 0..3 {
            let rp = r / disp[c];
            let r_fall = (1.0 / (1.0 + rp / 12.0)) * (1.0 / (1.0 + rp / 26.0));
            acc[c] += (src_rgb[c] * r_fall * intensity * GLARE_STAR_CORONA_GAIN * burst_star * ray_prof * r_taper).max(0.0);
        }
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        let v = acc[c].max(0.0);
        out[c] = (v / (1.0 + v / GLARE_MAX_ADD)).clamp(0.0, GLARE_MAX_ADD);
    }
    out
}

/// WGSL constants and compile-time guard emitted into `cine_post::later_wgsl`.
pub fn wgsl(on: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    format!(
        "// (`--adapt-glare`) transient dark-to-light eye-adaptation glare (adapt_glare.rs)\n\
const SF_CAM_ADAPT_GLARE: bool = {on};\n\
const GLARE_PEAK_SHARE: f32 = {};\n\
const GLARE_ATTACK_RATE: f32 = {};\n\
const GLARE_DECAY_RATE: f32 = {};\n\
const GLARE_VEIL_DECAY_RATE: f32 = {};\n\
const GLARE_ADAPT_UP_RATE: f32 = {};\n\
const GLARE_ADAPT_DOWN_RATE: f32 = {};\n\
const GLARE_PEAK_UP_RATE: f32 = {};\n\
const GLARE_PEAK_DOWN_RATE: f32 = {};\n\
const GLARE_SHIMMER_SPEED: f32 = {};\n\
const GLARE_PUPIL_DAY_EV: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_PUPIL_NIGHT_MIN: f32 = {};\n\
const GLARE_GLOBAL_JUMP_EV: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_PEAK_JUMP_EV: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_BRIGHT_GATE_EV: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_ENV_GATE: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_STAR_STREAK_GAIN: f32 = {};\n\
const GLARE_STAR_CORONA_GAIN: f32 = {};\n\
const GLARE_STAR_LEN_SCALE: f32 = {};\n\
const GLARE_STAR_LEN_PX: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_CORONA_RAD_SCALE: f32 = {};\n\
const GLARE_CORONA_RAD_PX: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_STAR_WIDTH: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_STAR_FALLOFF: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_STAR_VEIL: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_DISPERSION: vec3<f32> = vec3<f32>({}, {}, {});\n\
const GLARE_TINT: vec3<f32> = vec3<f32>({}, {}, {});\n\
const GLARE_TINT_MIX: f32 = {};\n\
const GLARE_BLOOM_KNEE: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_BLOOM_GAIN: f32 = {};\n\
const GLARE_HALO_GAIN: f32 = {};\n\
const GLARE_VEIL_GAIN: f32 = {};\n\
const GLARE_BLOOM_TAPS_A: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const GLARE_BLOOM_TAPS_B: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_BLOOM_WEIGHTS_A: vec4<f32> = vec4<f32>({}, {}, {}, {});\n\
const GLARE_BLOOM_WEIGHTS_B: vec2<f32> = vec2<f32>({}, {});\n\
const GLARE_SUN_GAIN: f32 = {};\n\
const GLARE_SUN_LEN_PX: f32 = {};\n\
const GLARE_SUN_CORONA_PX: f32 = {};\n\
const GLARE_MAX_ADD: f32 = {};\n",
        f(GLARE_PEAK_SHARE),
        f(GLARE_ATTACK_RATE),
        f(GLARE_DECAY_RATE),
        f(GLARE_VEIL_DECAY_RATE),
        f(GLARE_ADAPT_UP_RATE),
        f(GLARE_ADAPT_DOWN_RATE),
        f(GLARE_PEAK_UP_RATE),
        f(GLARE_PEAK_DOWN_RATE),
        f(GLARE_SHIMMER_SPEED),
        f(GLARE_PUPIL_DAY_EV[0]),
        f(GLARE_PUPIL_DAY_EV[1]),
        f(GLARE_PUPIL_NIGHT_MIN),
        f(GLARE_GLOBAL_JUMP_EV[0]),
        f(GLARE_GLOBAL_JUMP_EV[1]),
        f(GLARE_PEAK_JUMP_EV[0]),
        f(GLARE_PEAK_JUMP_EV[1]),
        f(GLARE_BRIGHT_GATE_EV[0]),
        f(GLARE_BRIGHT_GATE_EV[1]),
        f(GLARE_ENV_GATE[0]),
        f(GLARE_ENV_GATE[1]),
        f(GLARE_STAR_STREAK_GAIN),
        f(GLARE_STAR_CORONA_GAIN),
        f(GLARE_STAR_LEN_SCALE),
        f(GLARE_STAR_LEN_PX[0]),
        f(GLARE_STAR_LEN_PX[1]),
        f(GLARE_CORONA_RAD_SCALE),
        f(GLARE_CORONA_RAD_PX[0]),
        f(GLARE_CORONA_RAD_PX[1]),
        f(GLARE_STAR_WIDTH[0]),
        f(GLARE_STAR_WIDTH[1]),
        f(GLARE_STAR_FALLOFF[0]),
        f(GLARE_STAR_FALLOFF[1]),
        f(GLARE_STAR_VEIL[0]),
        f(GLARE_STAR_VEIL[1]),
        f(GLARE_DISPERSION[0]),
        f(GLARE_DISPERSION[1]),
        f(GLARE_DISPERSION[2]),
        f(GLARE_TINT[0]),
        f(GLARE_TINT[1]),
        f(GLARE_TINT[2]),
        f(GLARE_TINT_MIX),
        f(GLARE_BLOOM_KNEE[0]),
        f(GLARE_BLOOM_KNEE[1]),
        f(GLARE_BLOOM_GAIN),
        f(GLARE_HALO_GAIN),
        f(GLARE_VEIL_GAIN),
        f(GLARE_BLOOM_TAPS_A[0]),
        f(GLARE_BLOOM_TAPS_A[1]),
        f(GLARE_BLOOM_TAPS_A[2]),
        f(GLARE_BLOOM_TAPS_A[3]),
        f(GLARE_BLOOM_TAPS_B[0]),
        f(GLARE_BLOOM_TAPS_B[1]),
        f(GLARE_BLOOM_WEIGHTS_A[0]),
        f(GLARE_BLOOM_WEIGHTS_A[1]),
        f(GLARE_BLOOM_WEIGHTS_A[2]),
        f(GLARE_BLOOM_WEIGHTS_A[3]),
        f(GLARE_BLOOM_WEIGHTS_B[0]),
        f(GLARE_BLOOM_WEIGHTS_B[1]),
        f(GLARE_SUN_GAIN),
        f(GLARE_SUN_LEN_PX),
        f(GLARE_SUN_CORONA_PX),
        f(GLARE_MAX_ADD),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_to_bright_night_lamp_spikes_fast_and_decays_to_exact_zero() {
        let dt = 1.0 / 60.0;
        let night_sun_y = -0.5;
        let exposed_ev = 4.0;
        // Start cut-snapped looking at dark alley wall.
        let mut s = step_state(GlareState::default(), -6.2, -5.2, exposed_ev, night_sun_y, dt, true);
        assert_eq!(s.burst, 0.0);
        assert_eq!(s.eff_burst(), 0.0);
        // Settle 30 frames in darkness: remains exact zero.
        for _ in 0..30 {
            s = step_state(s, -6.2, -5.2, exposed_ev, night_sun_y, dt, false);
        }
        assert_eq!(s.burst, 0.0, "steady darkness never triggers glare");
        // Snap gaze onto bright streetlamp (+6.2 EV peak jump, slight mean lift).
        let mut peak_012 = 0.0_f64;
        let mut mid_040 = 0.0_f64;
        let mut settled_150 = 0.0_f64;
        for f in 1..=120 {
            s = step_state(s, -5.4, 1.0, exposed_ev, night_sun_y, dt, false);
            let t = f as f64 * dt;
            if (t - 0.10).abs() < 0.025 {
                peak_012 = peak_012.max(s.burst);
            }
            if f == 24 {
                mid_040 = s.burst;
            }
            if f == 90 {
                settled_150 = s.eff_burst();
            }
        }
        assert!(peak_012 >= 0.75, "onset must spike rapidly by 0.08-0.12 s (got {peak_012:.3})");
        assert!(mid_040 >= 0.25 && mid_040 <= 0.72, "mid-decay at 0.40 s must be smoothly decaying (got {mid_040:.3})");
        assert_eq!(settled_150, 0.0, "visual envelope must settle to exact 0.0 by 1.50 s (burst={:.4})", s.burst);
        assert_eq!(s.burst, 0.0, "raw burst snaps cleanly to 0.0 by 2.0 s");
        assert_eq!(s.veil, 0.0, "isolated night lamp does not lift global tunnel veil");

        // Returning to darkness for 1.8 s re-arms cleanly for the next light source.
        for _ in 0..110 {
            s = step_state(s, -6.2, -5.2, exposed_ev, night_sun_y, dt, false);
        }
        for _ in 0..6 {
            s = step_state(s, -5.4, 1.0, exposed_ev, night_sun_y, dt, false);
        }
        assert!(s.burst >= 0.70, "glare must re-arm after returning to darkness (got {:.3})", s.burst);
    }

    #[test]
    fn daylight_steady_state_never_false_triggers_and_tunnel_exit_triggers_veil() {
        let dt = 1.0 / 60.0;
        let noon_sun_y = 0.75;
        // Bright sunlit street baseline (-1.4 EV): pupil is constricted (pupil_open == 0).
        let mut day = step_state(GlareState::default(), -1.4, 0.2, -1.0, noon_sun_y, dt, true);
        for _ in 0..30 {
            day = step_state(day, -1.2, 4.5, -1.0, noon_sun_y, dt, false);
        }
        assert_eq!(day.burst, 0.0, "constricted daylight pupil must never false-trigger");
        assert_eq!(day.veil, 0.0);

        // Deep tunnel bore (-6.0 EV) -> midday sunlight exit (-1.0 EV mean, +2.5 EV peak): triggers both burst and veil.
        let mut tun = step_state(GlareState::default(), -6.0, -4.8, 3.0, noon_sun_y, dt, true);
        let mut max_burst = 0.0_f64;
        let mut max_veil = 0.0_f64;
        for f in 1..=105 {
            tun = step_state(tun, -1.0, 2.5, 0.5, noon_sun_y, dt, false);
            max_burst = max_burst.max(tun.burst);
            max_veil = max_veil.max(tun.veil);
            if f == 95 {
                assert!(tun.eff_burst() < 0.02, "tunnel-exit glare settles by ~1.6 s (eff_b={:.4})", tun.eff_burst());
            }
        }
        assert!(max_burst >= 0.80, "tunnel exit triggers strong burst (got {max_burst:.3})");
        assert!(max_veil >= 0.50, "tunnel exit triggers transient bloom veil (got {max_veil:.3})");
    }

    #[test]
    fn optics_preserve_black_floor_hue_bounds_and_unit_bloom_weights() {
        assert_eq!(star_glare_rgb(0.0, 0.0, 0.0, 60.0, [1.0; 3], 1.0, 0.0, 0.0, false), [0.0; 3], "f(0) = 0");
        assert_eq!(star_glare_rgb(0.0, 0.0, 1.5, 60.0, [1.0; 3], 0.0, 0.0, 0.0, false), [0.0; 3], "zero burst -> exact 0");
        let core = star_glare_rgb(0.0, 0.0, 1.5, 60.0, [1.0; 3], 1.0, 0.5, 0.2, false);
        let streak = star_glare_rgb(45.0, 0.0, 1.5, 60.0, [1.0; 3], 1.0, 0.5, 0.2, false);
        let red = star_glare_rgb(45.0, 0.0, 1.5, 60.0, [2.4, 0.35, 0.15], 1.0, 0.5, 0.2, false);
        let far = star_glare_rgb(400.0, 0.0, 1.5, 60.0, [1.0; 3], 1.0, 0.5, 0.2, false);
        assert!(core[1] > streak[1] && streak[1] > 0.0);
        assert!(red[0] > red[2] * 2.0, "saturated warm source keeps warm hue: {red:?}");
        assert_eq!(far, [0.0; 3], "tapers to exact zero beyond reach");
        for v in core.iter().chain(&streak).chain(&red) {
            assert!(v.is_finite() && *v >= 0.0 && *v <= GLARE_MAX_ADD);
        }
        let side_sum: f64 = GLARE_BLOOM_WEIGHTS_A.iter().chain(&GLARE_BLOOM_WEIGHTS_B).sum();
        assert!((side_sum - 0.5).abs() < 1e-6, "symmetric pair weights sum to 1.0 total (side={side_sum})");
        assert!(wgsl(false).contains("const SF_CAM_ADAPT_GLARE: bool = false;"));
        assert!(wgsl(true).contains("const SF_CAM_ADAPT_GLARE: bool = true;"));
    }
}
