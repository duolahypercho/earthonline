// the atmosphere tables' compute passes (appended after
// sky_common.wgsl + sky_atmo.wgsl). Binding 0 the sky uniform, 1 the table
// written, 2-3 the transmittance and multiple-scattering tables read, 4 a
// clamped linear sampler; one bind group per pass.

@group(0) @binding(0) var<uniform> skyu: Sky;
@group(0) @binding(1) var at_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var at_trans: texture_2d<f32>;
@group(0) @binding(3) var at_ms: texture_2d<f32>;
@group(0) @binding(4) var at_lin: sampler;
// the aerial-perspective volume's two tables (its pass only; the others bind 1 x 1 x 1 placeholders)
@group(0) @binding(5) var at_ap_in: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var at_ap_tr: texture_storage_3d<rgba16float, write>;

// the medium at a height (km): the aerosol's scattering, absorption, scale height
// and spectral factor from the uniform (`atmo_m`, `atmo_s`: eo-look `atmosphere`, the
// clear coastal air with the physical daylight, else the standard aerosol x the haze).
// The coastal aerosol scatters and absorbs more of the blue than the red (the
// Angstrom factor): grey aerosol over a reddened sun mixed with the Rayleigh blue
// into an olive-khaki low sky at golden hour.
/// (`--cloud-sculpt`) Carried in `skyu.cirrus.z` (`3.0` or `4.0` when on, `<= 2.0` when off).
fn at_cloud_sculpt_on() -> bool {
    return skyu.cirrus.z > 2.5;
}

/// (`--cloud-sculpt`) Clean coastal-air weight (`0..1`): full on physical coastal daylight and
/// sunset (`atmo_m.x >= 0.042`), zero on legacy/storm/night tables (`atmo_m.x <= 0.012`),
/// depending strictly on `skyu.atmo_m` (part of `sky.rs`'s `atmo_medium` LUT rebuild key).
fn at_cs_clean_w() -> f32 {
    return select(0.0, smoothstep(0.012, 0.042, skyu.atmo_m.x), at_cloud_sculpt_on());
}

/// (`--cloud-sculpt`) Homogeneous broadband CIE coastal sky calibration applied identically to
/// `at_view_main` and `at_ap_main` so sky dome, `cl_sky_light()`, Bay reflections, and horizon
/// aerial perspective stay 1:1 unified:
///  * Midday & afternoon: compensates 3-band `[680, 550, 440]` nm + `at_spectral(0.8)`
///    desaturation and clean-aerosol luminance drop for luminous California coastal cerulean-azure
///    tapering smoothly to crisp pale cyan-ivory at the horizon.
///  * Golden hour & sunset: purifies upper/off-sun dome into clean velvety cobalt/twilight-indigo
///    (eliminating olive-brown wash) and cleans the low sunward band into warm golden-apricot/coral.
fn at_cs_grade(c_in: vec3<f32>, dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let cw = at_cs_clean_w();
    if (cw <= 0.001) {
        return c_in;
    }
    var c = c_in;
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let el = max(dir.y, 0.0);
    let cth = clamp(dot(dir, sun), -1.0, 1.0);
    // Positive low-sun golden-hour envelope (`sun_alt ~ 5..15 deg`, strictly `lo < hi` smoothsteps
    // for Apple Metal compliance; full on `02`, strictly `0` on midday `01`/`04`/`05`, `03`, and sunset `08`).
    let gold_w = smoothstep(0.04, 0.11, sun.y) * (1.0 - smoothstep(0.20, 0.27, sun.y)) * cw;

    // (1) Daytime luminous coastal cerulean-azure & pale cyan-ivory horizon.
    let day_w = smoothstep(0.08, 0.42, sun.y) * cw;
    if (day_w > 0.001) {
        let el_up = smoothstep(0.02, 0.34, el);
        let blue_w = smoothstep(1.04, 1.80, c.b / max(c.r, 1e-6));
        let gain_col = mix(vec3<f32>(0.93, 1.02, 1.06), vec3<f32>(0.70, 1.04, 1.18), el_up);
        let c_cer = c * mix(vec3<f32>(1.0), gain_col, blue_w);
        let l0 = dot(c, lw);
        let l1 = max(dot(c_cer, lw), 1e-9);
        let sun_hold = 1.0 - gold_w * smoothstep(0.66, 0.94, cth);
        let lum_lift = mix(1.0, mix(1.08, 1.28, el_up), sun_hold);
        let c_day = c_cer * ((l0 * lum_lift) / l1);
        c = mix(c, c_day, day_w);
    }

    // (2) Positive low-sun golden hour (`02`): confine warm golden glow tightly within ~12-18 deg
    // of the sun and along the low horizon, restrain the broad khaki-beige Mie glare skirt below
    // filmic shoulder whitening, and recover crisp cool coastal sky blue by 20-30 deg off-sun.
    if (gold_w > 0.001) {
        let l0 = dot(c, lw);
        let g_ex = max(c.g - max(c.r, c.b) * 0.94, 0.0);
        let c_clean = max(c + vec3<f32>(0.24, -0.34, 0.12) * (g_ex * gold_w), vec3<f32>(0.0));
        let off_sun_g = 1.0 - smoothstep(0.895, 0.978, cth);
        let el_g = smoothstep(0.05, 0.20, el);
        let de_beige = 1.0 - smoothstep(1.20, 2.55, c_clean.b / max(c_clean.r, 1e-6));
        let blue_rec = gold_w * off_sun_g * el_g * de_beige;
        let c_blue = c_clean * mix(vec3<f32>(1.0), vec3<f32>(0.54, 0.90, 1.48), blue_rec);
        let core_warm = gold_w * smoothstep(0.92, 0.985, cth) * (1.0 - smoothstep(0.02, 0.24, el));
        let c_gold = c_blue * mix(vec3<f32>(1.0), vec3<f32>(1.04, 0.97, 0.90), core_warm);
        let l1 = max(dot(c_gold, lw), 1e-9);
        let glare_mask = smoothstep(0.68, 0.95, cth);
        let glare_cut = mix(1.0, mix(0.78, 0.58, smoothstep(0.02, 0.14, el)), glare_mask * gold_w);
        c = c_gold * ((l0 * glare_cut) / l1);
    }

    // (3) Sunset & twilight purification: velvety cobalt/indigo upper dome + clean warm
    // golden-apricot / coral horizon band with narrowed horizontal spread over distant hills.
    let low_sun_w = smoothstep(0.24, 0.04, sun.y) * smoothstep(-0.14, -0.01, sun.y) * cw;
    let twi_gate = 1.0 - smoothstep(0.05, 0.12, sun.y);
    if (low_sun_w * twi_gate > 0.001) {
        let c_pre_twi = c;
        let l0 = dot(c, lw);
        let twi_up = smoothstep(0.06, 0.30, el);
        let away_sun = smoothstep(0.96, 0.72, cth);
        let cobalt_w = low_sun_w * clamp(max(twi_up * (0.45 + 0.55 * away_sun), away_sun * smoothstep(0.02, 0.14, el)), 0.0, 1.0);
        let c_cob = c * mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.90, 1.26), cobalt_w);
        let hor_sun = low_sun_w * smoothstep(0.22, 0.01, abs(dir.y)) * smoothstep(0.66, 0.96, cth);
        let c_pur = c_cob * mix(vec3<f32>(1.0), vec3<f32>(1.06, 0.94, 0.95), hor_sun);
        let l1 = max(dot(c_pur, lw), 1e-9);
        let twi_lift = 1.0 + 0.14 * cobalt_w * smoothstep(0.14, 0.01, sun.y);
        let twi_wing = smoothstep(0.08, 0.01, sun.y) * smoothstep(-0.04, 0.005, sun.y)
            * smoothstep(0.14, 0.0, abs(dir.y))
            * smoothstep(0.985, 0.90, cth) * smoothstep(0.55, 0.88, cth);
        let wing_cut = mix(1.0, 0.84, twi_wing * cw);
        c = mix(c_pre_twi, c_pur * ((l0 * twi_lift * wing_cut) / l1), twi_gate);
    }

    return max(c, vec3<f32>(0.0));
}

fn at_medium(h: f32) -> AtMedium {
    let cw = at_cs_clean_w();
    if (cw > 0.001) {
        // (`--cloud-sculpt`) Clean Pacific maritime coastal air (AOD_550 ~ 0.020, marine boundary
        // layer ~0.72 km, coastal Chappuis ozone ~360 DU): keeps midday sky crisp cerulean-azure,
        // golden-hour off-sun sky clean coastal blue, and twilight upper sky velvety cobalt-indigo.
        let m = vec4<f32>(
            skyu.atmo_m.x * mix(1.0, 0.34, cw),
            skyu.atmo_m.y * mix(1.0, 0.38, cw),
            skyu.atmo_m.z * mix(1.0, 0.72, cw),
            skyu.atmo_m.w,
        );
        let oz = vec4<f32>(
            skyu.atmo_o.rgb * mix(vec3<f32>(1.0), vec3<f32>(1.36, 1.26, 1.0), cw),
            skyu.atmo_o.w,
        );
        return at_medium_of(h, m, skyu.atmo_s, skyu.atmo_r, oz);
    }
    return at_medium_of(h, skyu.atmo_m, skyu.atmo_s, skyu.atmo_r, skyu.atmo_o);
}


fn at_transmittance(r: f32, mu: f32) -> vec3<f32> {
    if (at_ground_hit(r, mu)) {
        return vec3<f32>(0.0);
    }
    return textureSampleLevel(at_trans, at_lin, at_trans_uv(r, mu), 0.0).rgb;
}

fn at_multi(r: f32, mu_s: f32) -> vec3<f32> {
    let uv = vec2<f32>(mu_s * 0.5 + 0.5, (r - AT_R) / (AT_TOP - AT_R));
    return textureSampleLevel(at_ms, at_lin, uv, 0.0).rgb;
}

// ---- (`--spectral-sky`, atmo_g.w bit 32) 12-band spectral physics (380..710 nm) ----
// Matches `eo-look::atmosphere::SPECTRAL_*` 1:1. Packed into 3 x vec4 SIMD lanes:
//   b0 = [380, 410, 440, 470] nm, b1 = [500, 530, 560, 590] nm, b2 = [620, 650, 680, 710] nm.
fn at_spectral_sky_on(atmo_g_w: f32) -> bool {
    return (u32(max(atmo_g_w, 0.0) + 0.5) & 32u) != 0u;
}

fn at_horizon_dip(r_km: f32) -> f32 {
    return -acos(clamp(AT_R / max(r_km, AT_R), 0.0, 1.0));
}

fn at_view_dir_r(uv: vec2<f32>, sun: vec3<f32>, el_h: f32) -> vec3<f32> {
    let s = (uv.y - 0.5) * 2.0;
    let span = select(0.5 * AT_PI + el_h, 0.5 * AT_PI - el_h, uv.y >= 0.5);
    let el = el_h + sign(s) * s * s * span;
    let a = (uv.x - 0.5) * 2.0 * AT_PI + atan2(sun.z, sun.x);
    return vec3<f32>(cos(el) * cos(a), sin(el), cos(el) * sin(a));
}

const AT_SP_NM0: vec4<f32> = vec4<f32>(380.0, 410.0, 440.0, 470.0);
const AT_SP_NM1: vec4<f32> = vec4<f32>(500.0, 530.0, 560.0, 590.0);
const AT_SP_NM2: vec4<f32> = vec4<f32>(620.0, 650.0, 680.0, 710.0);

const AT_SP_RAY0: vec4<f32> = vec4<f32>(0.052607, 0.038359, 0.028647, 0.021837);
const AT_SP_RAY1: vec4<f32> = vec4<f32>(0.016943, 0.013351, 0.010665, 0.008624);
const AT_SP_RAY2: vec4<f32> = vec4<f32>(0.007050, 0.005820, 0.004848, 0.004070);

const AT_SP_O3_0: vec4<f32> = vec4<f32>(0.000000, 0.000002, 0.000078, 0.000244);
const AT_SP_O3_1: vec4<f32> = vec4<f32>(0.000709, 0.001392, 0.002128, 0.002445);
const AT_SP_O3_2: vec4<f32> = vec4<f32>(0.002246, 0.001354, 0.000709, 0.000387);

const AT_SP_WR0: vec4<f32> = vec4<f32>(0.000245, 0.008359, 0.055350, -0.038291);
const AT_SP_WR1: vec4<f32> = vec4<f32>(-0.160364, -0.209275, 0.100007, 0.530167);
const AT_SP_WR2: vec4<f32> = vec4<f32>(0.514363, 0.169546, 0.026758, 0.003135);

const AT_SP_WG0: vec4<f32> = vec4<f32>(-0.000240, -0.008440, -0.063714, 0.010344);
const AT_SP_WG1: vec4<f32> = vec4<f32>(0.183848, 0.434755, 0.376818, 0.120353);
const AT_SP_WG2: vec4<f32> = vec4<f32>(-0.030823, -0.019201, -0.003307, -0.000393);

const AT_SP_WB0: vec4<f32> = vec4<f32>(0.001782, 0.063369, 0.567189, 0.426374);
const AT_SP_WB1: vec4<f32> = vec4<f32>(0.070660, -0.038603, -0.051349, -0.028860);
const AT_SP_WB2: vec4<f32> = vec4<f32>(-0.008644, -0.001666, -0.000226, -0.000026);

struct AtSpec3 {
    b0: vec4<f32>,
    b1: vec4<f32>,
    b2: vec4<f32>,
};

struct AtSpParams {
    m_scat: f32,
    m_ext: f32,
    h_m: f32,
    h_r: f32,
    oz_scale: f32,
    ms0: vec4<f32>,
    ms1: vec4<f32>,
    ms2: vec4<f32>,
};

fn at_sp_clean_w() -> f32 {
    // Clean Pacific maritime coastal air on clear/fair daylight & twilight (`atmo_m.x ~ 0.04..0.09`,
    // `atmo3.x == 0`), untouched on foggy/hazy/rainy/stormy weather (`atmo_m.x > 0.10` or `atmo3.x > 0.5`)
    // and legacy low-aerosol tables (`atmo_m.x < 0.015`). Strictly ascending `smoothstep` for Metal.
    let clear_air = smoothstep(0.015, 0.042, skyu.atmo_m.x)
        * (1.0 - smoothstep(0.095, 0.135, skyu.atmo_m.x))
        * (1.0 - clamp(skyu.atmo3.x, 0.0, 1.0));
    return max(at_cs_clean_w(), clear_air);
}

fn at_sp_params() -> AtSpParams {
    let clean_w = at_sp_clean_w();
    var m_scat = skyu.atmo_m.x;
    var m_abs = skyu.atmo_m.y;
    var h_m = max(skyu.atmo_m.z, 0.05);
    var oz_scale = clamp(skyu.atmo_o.g / 0.001881, 0.4, 2.2);
    if (clean_w > 0.001) {
        // Clean Pacific maritime coastal air (AOD_550 ~ 0.009, shallow marine layer ~0.72 km)
        // and California coastal spring Chappuis ozone peak (~440 DU): prevents bleached midday
        // horizon haze and wide golden-hour Mie glare while sharpening Belt of Venus & blue hour.
        // (`--natural-twilight`, `natural.x`) a real evening keeps its haze: more of the
        // weather's aerosol and less extra ozone, so the low sky greys as it does in photos.
        let nat = skyu.natural.x;
        m_scat = m_scat * mix(1.0, mix(0.15, skyu.lamps.y, nat), clean_w);
        m_abs = m_abs * mix(1.0, mix(0.16, skyu.lamps.y, nat), clean_w);
        h_m = max(h_m * mix(1.0, mix(0.66, 0.9, nat), clean_w), 0.05);
        oz_scale = oz_scale * mix(1.0, mix(1.48, 1.12, nat), clean_w);
    }
    let sp_b = max(skyu.atmo_s.b, 0.1);
    let sp_r = max(skyu.atmo_s.r, 0.1);
    let alpha = clamp(log(sp_b / sp_r) / log(680.0 / 440.0), 0.0, 2.5);
    var p: AtSpParams;
    p.m_scat = m_scat;
    p.m_ext = m_scat + m_abs;
    p.h_m = h_m;
    p.h_r = max(skyu.atmo_r.w, 0.5);
    p.oz_scale = oz_scale;
    p.ms0 = pow(AT_SP_NM0 / 550.0, vec4<f32>(-alpha));
    p.ms1 = pow(AT_SP_NM1 / 550.0, vec4<f32>(-alpha));
    p.ms2 = pow(AT_SP_NM2 / 550.0, vec4<f32>(-alpha));
    return p;
}

fn at_sp_to_rgb(s: AtSpec3) -> vec3<f32> {
    let r = dot(s.b0, AT_SP_WR0) + dot(s.b1, AT_SP_WR1) + dot(s.b2, AT_SP_WR2);
    let g = dot(s.b0, AT_SP_WG0) + dot(s.b1, AT_SP_WG1) + dot(s.b2, AT_SP_WG2);
    let b = dot(s.b0, AT_SP_WB0) + dot(s.b1, AT_SP_WB1) + dot(s.b2, AT_SP_WB2);
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

/// (`--spectral-sky`) Homogeneous degree-1 AgX display-inset recovery & coastal sky response,
/// applied identically to `at_view_main` and `at_ap_main` on clear/fair air (`at_sp_clean_w()`)
/// so sky dome, aerial perspective, `cl_sky_light()`, and Bay water reflections stay 1:1 unified.
/// Strictly ascending `smoothstep(lo, hi, x)` everywhere for Apple Metal MSL compliance.
fn at_sp_agx_grade(c_in: vec3<f32>, dir: vec3<f32>, sun: vec3<f32>, el_h: f32) -> vec3<f32> {
    let cw = at_sp_clean_w();
    if (cw <= 0.001) {
        return c_in;
    }
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let l0 = dot(c_in, lw);
    if (l0 <= 1e-12) {
        return c_in;
    }
    let el = max(asin(clamp(dir.y, -1.0, 1.0)) - el_h, 0.0);
    let cth = clamp(dot(dir, sun), -1.0, 1.0);
    let sun_y = sun.y;

    let day_w = smoothstep(0.08, 0.35, sun_y);
    let strat_w = smoothstep(3500.0, 9500.0, skyu.eye.y);
    let day_ground = day_w * (1.0 - strat_w);
    let sunset_w = smoothstep(-0.04, 0.010, sun_y) * (1.0 - smoothstep(0.045, 0.115, sun_y));
    let twi_w = (1.0 - smoothstep(-0.02, 0.03, sun_y)) * smoothstep(-0.18, -0.04, sun_y);
    let blue_hr_w = (1.0 - smoothstep(-0.072, -0.045, sun_y)) * smoothstep(-0.18, -0.085, sun_y);

    // 1) Luminance-preserving inverse-AgX inset chroma recovery: full strength for sunset,
    // twilight, Belt of Venus, blue hour, and 12 km stratosphere (`strat_w`), kept natural (`1.04`)
    // in ground-level clear daylight so coastal air never clips red to neon cyan.
    let boost_base = 1.44 + 0.06 * day_w + 0.10 * sunset_w + 0.14 * twi_w;
    // (`--natural-twilight`) the low sun's chroma close to the tables' own
    let nat = skyu.natural.x;
    let boost = mix(mix(boost_base, 1.04, day_ground), 1.08, nat);
    let c_exp = max(vec3<f32>(l0) + (c_in - vec3<f32>(l0)) * boost, vec3<f32>(0.015 * l0));
    var c = c_exp * (l0 / max(dot(c_exp, lw), 1e-12));

    // 2a) Stratospheric limb (`eye.y > 3.5 km`, `06-stratosphere-limb`): preserve electric NASA cyan-cobalt.
    let day_strat = day_w * strat_w;
    if (day_strat > 0.001) {
        let el_up = smoothstep(0.02, 0.32, el);
        let blue_dom = smoothstep(1.05, 1.85, c.b / max(c.r, 1e-6));
        let g_day = mix(vec3<f32>(0.84, 1.00, 1.14), vec3<f32>(0.50, 1.00, 1.28), el_up);
        let cd0 = c * mix(vec3<f32>(1.0), g_day, blue_dom);
        let hor_hold = mix(0.74, 1.12, smoothstep(0.01, 0.28, el));
        let cd = cd0 * ((l0 * hor_hold) / max(dot(cd0, lw), 1e-12));
        c = mix(c, cd, day_strat);
    }

    // 2b) Ground-level San Francisco coastal daylight (`day_ground`): natural bright airy
    // blue-white marine air (calibrated to unedited SF street, Ferry Bldg, Golden Gate, and
    // Bay Bridge photos: luminous silver-blue-white horizon S~0.12..0.24, pale white-blue
    // solar hemisphere S~0.14..0.26, soft airy mid-sky S~0.32..0.46 / V~0.88..0.97, and true
    // royal sky blue Hue~207..211 deg high overhead away from the sun).
    if (day_ground > 0.001) {
        let l_pre = max(dot(c, lw), 1e-12);
        // Clean California sky-blue hue balance (~206-210 deg: avoids both cyan-teal and purple-slate).
        let c_hue = c * vec3<f32>(0.93, 1.02, 1.09);
        let c_bal = c_hue * (l_pre / max(dot(c_hue, lw), 1e-12));
        // Physical Pacific marine boundary-layer Mie scatter: strongest near the horizon and
        // across the forward-scattering solar hemisphere, clearing smoothly high off-sun.
        let hor_mie = exp(-el / 0.155);
        let sun_cos = max(cth, 0.0);
        let sun_mie = pow(sun_cos, 2.0) * 0.65 + pow(sun_cos, 6.0) * 0.35;
        // (`--true-sky-level`, `natural.z`) none of the lift; the whitening stays nearly whole, or the
        // darker sky reads too deep a blue
        let real = skyu.natural.z;
        let desat_w = clamp(0.20 + 0.50 * hor_mie + 0.42 * sun_mie, 0.0, 0.85) * (1.0 - 0.1 * real);
        let air_white = vec3<f32>(l_pre) * vec3<f32>(0.975, 0.996, 1.028);
        let cd0 = mix(c_bal, air_white, desat_w);
        // Luminous airy daytime sky brightness (V ~ 0.82..0.94 under AgX + street exposure,
        // matching real unedited Ferry Bldg, Market & Kearny, and Golden Gate daylight photos).
        let day_lift = mix(1.62, 1.78, smoothstep(0.02, 0.38, el)) * (1.0 + 0.14 * sun_mie);
        let cd = cd0 * ((l_pre * mix(day_lift, 1.0, real)) / max(dot(cd0, lw), 1e-12));
        c = mix(c, cd, day_ground);
    }
    // (`--true-sky-level`) the glow round a sun that is up rolled off beyond its own surround
    // (about 35 degrees down to 8), so a whole side of the sky does not burn.
    let glow_w = smoothstep(0.55, 0.82, cth) * (1.0 - smoothstep(0.985, 0.998, cth)) * smoothstep(-0.02, 0.12, sun_y);
    c = c * (1.0 - 0.4 * skyu.natural.z * glow_w);

    // 3) Sunset fiery tangerine-coral horizon + clean cobalt-indigo upper twilight (03).
    if (sunset_w > 0.001) {
        let l_pre = max(dot(c, lw), 1e-12);
        let hor_sun = (1.0 - smoothstep(0.02, 0.22, el)) * smoothstep(0.45, 0.96, cth);
        let mid_band = smoothstep(0.02, 0.10, el) * (1.0 - smoothstep(0.14, 0.32, el));
        let up_off = smoothstep(0.08, 0.32, el) * (1.0 - smoothstep(0.65, 0.96, cth));
        let cs0 = c
            * mix(vec3<f32>(1.0), vec3<f32>(1.42, 0.72, 0.32), hor_sun)
            * mix(vec3<f32>(1.0), vec3<f32>(1.04, 0.90, 1.08), mid_band)
            * mix(vec3<f32>(1.0), vec3<f32>(0.70, 0.88, 1.34), up_off);
        let sun_hold = mix(1.0, 0.78, hor_sun * (1.0 - smoothstep(0.04, 0.15, el)));
        let cs = cs0 * ((l_pre * sun_hold) / max(dot(cs0, lw), 1e-12));
        c = mix(c, cs, sunset_w * (1.0 - 0.88 * nat));
    }

    // 4) Deep Blue Hour Chappuis coastal sapphire (07, sun < -3.5 deg), softening western ember.
    if (blue_hr_w > 0.001) {
        let l_pre = max(dot(c, lw), 1e-12);
        let ember_w = (1.0 - smoothstep(0.015, 0.11, el)) * smoothstep(0.62, 0.94, cth);
        let not_afterglow = 1.0 - ember_w;
        let cb0 = c * mix(vec3<f32>(1.0), vec3<f32>(0.24, 0.98, 1.52), not_afterglow);
        let ember_hold = mix(1.0, 0.36, ember_w);
        let cb = cb0 * ((l_pre * ember_hold) / max(dot(cb0, lw), 1e-12));
        c = mix(c, cb, blue_hr_w * (1.0 - 0.7 * nat));
    }

    // (`--natural-twilight`) evening haze greys the whole low sky: photographed sunset horizons
    // read saturation 0.05..0.12, the tables with their grades 0.3..0.6.
    c = mix(c, vec3<f32>(dot(c, lw)), 0.3 * nat * sunset_w * (1.0 - twi_w));
    // (`--natural-twilight`, `natural.w`) through twilight only the red and magenta band is
    // calmed (red over green), and the upper sky is kept blue: the ozone's share of the
    // evening, which photographs keep through the blue hour.
    // (after sunset not towards the sun: the evening there is orange)
    let eve = skyu.natural.w * max(sunset_w, twi_w) * (1.0 - twi_w * smoothstep(-0.1, 0.8, cth));
    if (eve > 0.0) {
        let warm = smoothstep(0.02, 0.30, (c.r - c.g) / max(max(c.r, c.b), 1e-9));
        // toward a soft rose at the same light, not toward grey: a greyed orange reads brown,
        // and photographs show pink to violet over the earth's shadow
        let rose = vec3<f32>(1.16, 0.88, 1.08);
        c = mix(c, rose * (dot(c, lw) / dot(rose, lw)), 0.45 * eve * warm);
        let blue = c * vec3<f32>(0.72, 0.94, 1.14);
        let up = skyu.natural.w * twi_w * smoothstep(0.08, 0.35, el);
        c = mix(c, blue * (dot(c, lw) / max(dot(blue, lw), 1e-12)), up);
    }

    return max(at_dusk_cool(mix(c_in, c, cw), cth, sun_y), vec3<f32>(0.0));
}

// (`--true-sunset`, `more2.w`) from the sun 4 deg up only the sky toward it is warm: the earth's
// shadow, the zenith and the sides are blue to grey with at most a soft pink. Red over 1.15 of
// green or 1.1 of blue is bent back away from the sun, luminance kept. The city's walls take
// this sky's light, so it is also what keeps them from glowing salmon.
fn at_dusk_cool(c: vec3<f32>, cth: f32, sun_y: f32) -> vec3<f32> {
    let w = skyu.more2.w * (1.0 - smoothstep(0.0, 0.07, sun_y)) * (1.0 - smoothstep(-0.2, 0.85, cth));
    let cap = min(1.15 * c.g, 1.1 * c.b);
    if (!(w > 0.0) || !(c.r > cap)) {
        return c;
    }
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let held = vec3<f32>(mix(c.r, cap + 0.15 * (c.r - cap), w), c.g, c.b);
    return held * (dot(c, lw) / max(dot(held, lw), 1e-12));
}

/// Smooth refracted solar-disc limb visibility (`0..1`, strictly ascending smoothstep for Metal).
fn at_sp_limb_vis(pr: f32, mus: f32) -> f32 {
    let mu_h = -sqrt(max(1.0 - (AT_R * AT_R) / (pr * pr), 0.0));
    return smoothstep(mu_h - 0.014, mu_h + 0.005, mus);
}

/// Fine-particle stratospheric Junge sulfate aerosol phase (~0.15 um droplets: gentle forward
/// scattering `g = 0.55` + subtle `-0.35` backscatter, without coarse sea-spray diffraction spike).
fn at_sp_junge_phase(cth: f32) -> f32 {
    let gf = 0.55;
    let gf2 = gf * gf;
    let pf = (1.0 - gf2) / (4.0 * AT_PI * pow(max(1.0 + gf2 - 2.0 * gf * cth, 1e-4), 1.5));
    let gb = -0.35;
    let gb2 = gb * gb;
    let pb = (1.0 - gb2) / (4.0 * AT_PI * pow(max(1.0 + gb2 - 2.0 * gb * cth, 1e-4), 1.5));
    return 0.85 * pf + 0.15 * pb;
}

/// 2-lobe Mie phase for marine boundary-layer aerosol.
fn at_sp_mie_phase(cth: f32, cw: f32) -> f32 {
    let pf = select(at_mie_phase(cth), mix(at_mie_phase(cth), at_mie_phase_cs(cth), cw), cw > 0.001);
    let gb = -0.38;
    let gb2 = gb * gb;
    let pb = (1.0 - gb2) / (4.0 * AT_PI * pow(max(1.0 + gb2 - 2.0 * gb * cth, 1e-4), 1.5));
    return mix(pf, pb, 0.14);
}

/// Evaluate exact 12-band solar transmittance at `(pr, mus)` from `@binding(2) at_trans`
/// (which holds `(M_R, M_M, M_O3)` airmasses when `--spectral-sky` is active).
fn at_sp_sun_trans(pr: f32, mus: f32, p: AtSpParams) -> AtSpec3 {
    let limb = at_sp_limb_vis(pr, mus);
    var out: AtSpec3;
    if (limb <= 0.0) {
        out.b0 = vec4<f32>(0.0);
        out.b1 = vec4<f32>(0.0);
        out.b2 = vec4<f32>(0.0);
        return out;
    }
    let mu_h = -sqrt(max(1.0 - (AT_R * AT_R) / (pr * pr), 0.0));
    let mu_c = max(mus, mu_h + 1e-4);
    let am = textureSampleLevel(at_trans, at_lin, at_trans_uv(pr, mu_c), 0.0).rgb;
    let tau0 = AT_SP_RAY0 * am.x + p.m_ext * p.ms0 * am.y + (AT_SP_O3_0 * p.oz_scale) * am.z;
    let tau1 = AT_SP_RAY1 * am.x + p.m_ext * p.ms1 * am.y + (AT_SP_O3_1 * p.oz_scale) * am.z;
    let tau2 = AT_SP_RAY2 * am.x + p.m_ext * p.ms2 * am.y + (AT_SP_O3_2 * p.oz_scale) * am.z;
    out.b0 = exp(-tau0) * limb;
    out.b1 = exp(-tau1) * limb;
    out.b2 = exp(-tau2) * limb;
    return out;
}

/// Twilight-concentrated solar-zenith mapping `u in [0, 1] -> mu_s in [-1, 1]` placing 18 of 32
/// texels across `[-15 deg, +15 deg]` so civil/nautical twilight has < 0.9 deg angular spacing.
fn at_sp_u_to_mus(u: f32) -> f32 {
    let s = 2.0 * u - 1.0;
    return 0.25 * s + 0.75 * s * s * s;
}

/// Exact Newton inverse of `at_sp_u_to_mus` (strictly monotone `f'(s) >= 0.25`; < 1e-7 in 6 steps).
fn at_sp_mus_to_u(mus: f32) -> f32 {
    let m = clamp(mus, -1.0, 1.0);
    var s = m;
    for (var k = 0; k < 6; k = k + 1) {
        s = s - (0.25 * s + 0.75 * s * s * s - m) / (0.25 + 2.25 * s * s);
    }
    return clamp(0.5 * s + 0.5, 0.0, 1.0);
}

/// Sample 12-band coupled multi-scattering from `@binding(3) at_ms` (`96 x 32` packed
/// 3 x 32-wide spectral bands with twilight-concentrated `mu_s`, quadratic altitude spacing,
/// and half-texel clamp to guarantee zero cross-band bleed).
fn at_sp_multi(pr: f32, mus: f32) -> AtSpec3 {
    let u_in = at_sp_mus_to_u(mus);
    let v_in = sqrt(clamp((pr - AT_R) / (AT_TOP - AT_R), 0.0, 1.0));
    let u_local = (0.5 + u_in * 31.0) / 32.0;
    let v_band = (0.5 + v_in * 31.0) / 32.0;
    var out: AtSpec3;
    out.b0 = textureSampleLevel(at_ms, at_lin, vec2<f32>((0.0 + u_local) / 3.0, v_band), 0.0);
    out.b1 = textureSampleLevel(at_ms, at_lin, vec2<f32>((1.0 + u_local) / 3.0, v_band), 0.0);
    out.b2 = textureSampleLevel(at_ms, at_lin, vec2<f32>((2.0 + u_local) / 3.0, v_band), 0.0);
    return out;
}

/// (`--spectral-sky`) 256 x 64 column optical airmass table: `(M_rayleigh, M_mie, M_ozone, 1.0)`
/// in km of sea-level equivalent optical path along the Bruneton `(r, mu)` chord to `AT_TOP`.
@compute @workgroup_size(8, 8)
fn at_airmass_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_out);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n);
    let hh = sqrt(AT_TOP * AT_TOP - AT_R * AT_R);
    let rho = hh * uv.y;
    let r = sqrt(rho * rho + AT_R * AT_R);
    let d_min = AT_TOP - r;
    let d_max = rho + hh;
    let d = d_min + uv.x * (d_max - d_min);
    var mu = 1.0;
    if (d > 0.0) {
        mu = clamp((hh * hh - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
    }
    let len = max(at_sphere(r, mu, AT_TOP), 0.0);
    let p = at_sp_params();
    let steps = 64;
    let dt = len / f32(steps);
    var mr = 0.0;
    var mm = 0.0;
    var mo = 0.0;
    for (var i = 0; i < steps; i = i + 1) {
        let t = (f32(i) + 0.5) * dt;
        let h = max(sqrt(r * r + t * t + 2.0 * r * mu * t) - AT_R, 0.0);
        mr = mr + exp(-h / p.h_r) * dt;
        mm = mm + exp(-h / p.h_m) * dt;
        mo = mo + max(0.0, 1.0 - abs(h - 25.0) / 15.0) * dt;
    }
    textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(mr, mm, mo, 1.0));
}

/// (`--spectral-sky`) One coupled spherical multi-scattering iteration over the 64-dir Fibonacci
/// sphere with twilight-concentrated `mu_s`, quadratic altitude spacing, and quadratic ray steps:
///  * `use_prev == false` (`at_ms_spec_main`): exact 2nd-order transfer `L_2` from sunlit air.
///  * `use_prev == true` (`at_ms_spec_bounce_main`): integrates `L_1 + psi_prev` to propagate
///    overhead sunlit stratospheric Rayleigh/Chappuis skylight down into Earth's shadow (3rd..5th
///    orders), yielding natural powder-steel Earth shadow and rose-pink Belt of Venus without hacks.
fn at_ms_spec_step(gid: vec3<u32>, use_prev: bool) {
    let dim = textureDimensions(at_out);
    let w_band = dim.x / 3u;
    if (gid.x >= w_band || gid.y >= dim.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(w_band), f32(dim.y));
    let mu_s = at_sp_u_to_mus(uv.x);
    let r = AT_R + max(uv.y * uv.y * (AT_TOP - AT_R), 0.05);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_s * mu_s, 0.0)), mu_s, 0.0);
    let p = at_sp_params();
    let use_ground = (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 1u) != 0u;
    let g_rgb = select(vec3<f32>(0.12, 0.13, 0.14), skyu.atmo_g.rgb, use_ground);
    let g_alb0 = vec4<f32>(g_rgb.b);
    let g_alb1 = vec4<f32>(g_rgb.g);
    let g_alb2 = vec4<f32>(g_rgb.r);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    let nd = 64;
    let iso = 1.0 / (4.0 * AT_PI);
    for (var k = 0; k < nd; k = k + 1) {
        let z = 1.0 - (f32(k) + 0.5) * 2.0 / f32(nd);
        let rr = sqrt(max(1.0 - z * z, 0.0));
        let ph = f32(k) * 2.39996323;
        let dir = vec3<f32>(rr * cos(ph), z, rr * sin(ph));
        let mu = dir.y;
        var len = at_sphere(r, mu, AT_TOP);
        let g = at_sphere(r, mu, AT_R);
        if (g > 0.0) {
            len = g;
        }
        len = max(len, 0.0);
        let steps = 16;
        var tr0 = vec4<f32>(1.0);
        var tr1 = vec4<f32>(1.0);
        var tr2 = vec4<f32>(1.0);
        var t_prev = 0.0;
        for (var i = 0; i < steps; i = i + 1) {
            let sn = f32(i + 1) / f32(steps);
            let tn = len * sn * sn;
            let dt = tn - t_prev;
            let t = t_prev + 0.5 * dt;
            t_prev = tn;
            let pos = vec3<f32>(0.0, r, 0.0) + dir * t;
            let pr = length(pos);
            let h = max(pr - AT_R, 0.0);
            let mu1 = dot(pos / pr, sun);
            let dr = exp(-h / p.h_r);
            let dm = exp(-h / p.h_m);
            let hj = (h - 19.0) / 5.5;
            let mj = 0.00065 * exp(-0.5 * hj * hj);
            let doz = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
            let sc0 = AT_SP_RAY0 * dr + (p.m_scat * dm + mj) * p.ms0;
            let sc1 = AT_SP_RAY1 * dr + (p.m_scat * dm + mj) * p.ms1;
            let sc2 = AT_SP_RAY2 * dr + (p.m_scat * dm + mj) * p.ms2;
            let ex0 = AT_SP_RAY0 * dr + (p.m_ext * dm + mj * 1.05) * p.ms0 + (AT_SP_O3_0 * p.oz_scale) * doz;
            let ex1 = AT_SP_RAY1 * dr + (p.m_ext * dm + mj * 1.05) * p.ms1 + (AT_SP_O3_1 * p.oz_scale) * doz;
            let ex2 = AT_SP_RAY2 * dr + (p.m_ext * dm + mj * 1.05) * p.ms2 + (AT_SP_O3_2 * p.oz_scale) * doz;
            let ts = at_sp_sun_trans(pr, mu1, p);
            var src0 = ts.b0 * iso;
            var src1 = ts.b1 * iso;
            var src2 = ts.b2 * iso;
            if (use_prev) {
                let prev = at_sp_multi(pr, mu1);
                src0 = src0 + prev.b0;
                src1 = src1 + prev.b1;
                src2 = src2 + prev.b2;
            }
            let st0 = exp(-ex0 * dt);
            let st1 = exp(-ex1 * dt);
            let st2 = exp(-ex2 * dt);
            let ki0 = (vec4<f32>(1.0) - st0) / max(ex0, vec4<f32>(1e-7));
            let ki1 = (vec4<f32>(1.0) - st1) / max(ex1, vec4<f32>(1e-7));
            let ki2 = (vec4<f32>(1.0) - st2) / max(ex2, vec4<f32>(1e-7));
            acc0 = acc0 + tr0 * sc0 * src0 * ki0;
            acc1 = acc1 + tr1 * sc1 * src1 * ki1;
            acc2 = acc2 + tr2 * sc2 * src2 * ki2;
            tr0 = tr0 * st0;
            tr1 = tr1 * st1;
            tr2 = tr2 * st2;
        }
        if (g > 0.0) {
            let pg = vec3<f32>(0.0, r, 0.0) + dir * len;
            let rg = length(pg);
            let mu_g = dot(pg / rg, sun);
            let tg = at_sp_sun_trans(rg + 1e-3, mu_g, p);
            let ndl = max(mu_g, 0.0) / AT_PI;
            acc0 = acc0 + tr0 * tg.b0 * g_alb0 * ndl;
            acc1 = acc1 + tr1 * tg.b1 * g_alb1 * ndl;
            acc2 = acc2 + tr2 * tg.b2 * g_alb2 * ndl;
        }
    }
    let inv_nd = 1.0 / f32(nd);
    let wb = i32(w_band);
    let y = i32(gid.y);
    textureStore(at_out, vec2<i32>(i32(gid.x), y), acc0 * inv_nd);
    textureStore(at_out, vec2<i32>(i32(gid.x) + wb, y), acc1 * inv_nd);
    textureStore(at_out, vec2<i32>(i32(gid.x) + wb * 2, y), acc2 * inv_nd);
}

@compute @workgroup_size(8, 8)
fn at_ms_spec_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    at_ms_spec_step(gid, false);
}

@compute @workgroup_size(8, 8)
fn at_ms_spec_bounce_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    at_ms_spec_step(gid, true);
}

@compute @workgroup_size(8, 8)
fn at_trans_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_out);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n);
    if (at_spectral_sky_on(skyu.atmo_g.w)) {
        // (`--spectral-sky`) Read precomputed `(M_R, M_M, M_O3)` airmass from `@binding(2)` and
        // integrate exact 12-band CIE transmittance to linear sRGB for clouds, water, and direct sun.
        let p = at_sp_params();
        let am = textureSampleLevel(at_trans, at_lin, uv, 0.0).rgb;
        var sp: AtSpec3;
        sp.b0 = exp(-(AT_SP_RAY0 * am.x + p.m_ext * p.ms0 * am.y + (AT_SP_O3_0 * p.oz_scale) * am.z));
        sp.b1 = exp(-(AT_SP_RAY1 * am.x + p.m_ext * p.ms1 * am.y + (AT_SP_O3_1 * p.oz_scale) * am.z));
        sp.b2 = exp(-(AT_SP_RAY2 * am.x + p.m_ext * p.ms2 * am.y + (AT_SP_O3_2 * p.oz_scale) * am.z));
        textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(at_sp_to_rgb(sp), 1.0));
        return;
    }
    let hh = sqrt(AT_TOP * AT_TOP - AT_R * AT_R);
    let rho = hh * uv.y;
    let r = sqrt(rho * rho + AT_R * AT_R);
    let d_min = AT_TOP - r;
    let d_max = rho + hh;
    let d = d_min + uv.x * (d_max - d_min);
    var mu = 1.0;
    if (d > 0.0) {
        mu = clamp((hh * hh - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
    }
    let len = max(at_sphere(r, mu, AT_TOP), 0.0);
    let steps = 40;
    var tau = vec3<f32>(0.0);
    let dt = len / f32(steps);
    for (var i = 0; i < steps; i = i + 1) {
        let t = (f32(i) + 0.5) * dt;
        let h = sqrt(r * r + t * t + 2.0 * r * mu * t) - AT_R;
        tau = tau + at_medium(h).ext * dt;
    }
    textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(exp(-tau), 1.0));
}

/// The multiple-scattering transfer (Hillaire 2020, section 5.5): the second
/// order over 64 directions, isotropic, and its geometric series 1 / (1 - f_ms).
@compute @workgroup_size(8, 8)
fn at_ms_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_out);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n);
    let mu_s = uv.x * 2.0 - 1.0;
    let r = AT_R + max(uv.y, 0.002) * (AT_TOP - AT_R);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_s * mu_s, 0.0)), mu_s, 0.0);
    var l2 = vec3<f32>(0.0);
    var fms = vec3<f32>(0.0);
    let nd = 64;
    for (var k = 0; k < nd; k = k + 1) {
        // A Fibonacci sphere.
        let z = 1.0 - (f32(k) + 0.5) * 2.0 / f32(nd);
        let rr = sqrt(max(1.0 - z * z, 0.0));
        let ph = f32(k) * 2.39996323;
        let dir = vec3<f32>(rr * cos(ph), z, rr * sin(ph));
        let mu = dir.y;
        var len = at_sphere(r, mu, AT_TOP);
        let g = at_sphere(r, mu, AT_R);
        if (g > 0.0) {
            len = g;
        }
        len = max(len, 0.0);
        let steps = 20;
        let dt = len / f32(steps);
        var trans = vec3<f32>(1.0);
        for (var i = 0; i < steps; i = i + 1) {
            let t = (f32(i) + 0.5) * dt;
            let p = vec3<f32>(0.0, r, 0.0) + dir * t;
            let pr = length(p);
            let m = at_medium(pr - AT_R);
            let up = p / pr;
            let ts = at_transmittance(pr, dot(up, sun));
            let st = exp(-m.ext * dt);
            let k_int = (vec3<f32>(1.0) - st) / max(m.ext, vec3<f32>(1e-7));
            l2 = l2 + trans * m.scat * ts * (1.0 / (4.0 * AT_PI)) * k_int;
            fms = fms + trans * m.scat * k_int;
            trans = trans * st;
        }
        // (`--sky-ground-light`, `atmo_g`) a direction that meets the ground gathers the
        // sunlight the ground reflects there (Lambertian), as Hillaire's table does (eo-look
        // `Tables::integrate_ms`, the same term).
        if (g > 0.0 && (u32(skyu.atmo_g.w + 0.5) & 1u) != 0u) {
            let pg = vec3<f32>(0.0, r, 0.0) + dir * len;
            let rg = length(pg);
            let mu_g = dot(pg / rg, sun);
            let tg = at_transmittance(rg + 1e-3, mu_g);
            l2 = l2 + trans * tg * max(mu_g, 0.0) * skyu.atmo_g.rgb * (1.0 / AT_PI);
        }
    }
    l2 = l2 / f32(nd);
    fms = fms / f32(nd);
    let psi = l2 / max(vec3<f32>(1.0) - fms, vec3<f32>(1e-3));
    textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(psi, 1.0));
}

/// the aerial-perspective volume (Hillaire 2020, section 5.4, here by
/// direction about the sun as the sky-view table, not by screen position, so
/// it holds for every pass that knows a direction and a distance): along each
/// of the table's directions from the eye, the light scattered in (single
/// scattering with the planet's shadow plus the multiple-scattering transfer,
/// per unit solar illuminance) and the transmittance over the distance to the
/// end of each slice, slice k ending at reach x ((k + 1) / n)^2. Four steps a slice.
@compute @workgroup_size(8, 8)
fn at_ap_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_ap_in);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n.xy);
    let sun = skyu.atmo.xyz;
    let r0 = AT_R + max(skyu.eye.y, 1.0) * 0.001;
    let spec_on = at_spectral_sky_on(skyu.atmo_g.w);
    let dir = select(at_view_dir(uv, sun), at_view_dir_r(uv, sun, at_horizon_dip(r0)), spec_on);
    let cth = dot(dir, sun);
    let p_ray = at_rayleigh_phase(cth);
    let cw = at_cs_clean_w();
    let p_mie = select(at_mie_phase(cth), mix(at_mie_phase(cth), at_mie_phase_cs(cth), cw), cw > 0.001);
    let reach = skyu.atmo_s.w;
    if (spec_on) {
        let p = at_sp_params();
        let p_mie_sp = at_sp_mie_phase(cth, at_sp_clean_w());
        var fit_g = 1.0;
        if (at_fit_on()) {
            fit_g = at_fit_gain(r0, dir, sun, at_view_march_spectral(r0, dir, sun));
        }
        var lum0 = vec4<f32>(0.0);
        var lum1 = vec4<f32>(0.0);
        var lum2 = vec4<f32>(0.0);
        var tr0 = vec4<f32>(1.0);
        var tr1 = vec4<f32>(1.0);
        var tr2 = vec4<f32>(1.0);
        var t_prev = 0.0;
        let ns = 4;
        for (var k = 0u; k < n.z; k = k + 1u) {
            let s = f32(k + 1u) / f32(n.z);
            let t_end = reach * s * s;
            let seg = (t_end - t_prev) / f32(ns);
            for (var i = 0; i < ns; i = i + 1) {
                let t = t_prev + (f32(i) + 0.5) * seg;
                let pos = vec3<f32>(0.0, r0, 0.0) + dir * t;
                let pr = length(pos);
                let h = max(pr - AT_R, 0.0);
                let mus = dot(pos / pr, sun);
                let dr = exp(-h / p.h_r);
                let dm = exp(-h / p.h_m);
                let doz = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
                let r0_s = AT_SP_RAY0 * dr;
                let r1_s = AT_SP_RAY1 * dr;
                let r2_s = AT_SP_RAY2 * dr;
                let m0_s = (p.m_scat * dm) * p.ms0;
                let m1_s = (p.m_scat * dm) * p.ms1;
                let m2_s = (p.m_scat * dm) * p.ms2;
                let ex0 = r0_s + (p.m_ext * dm) * p.ms0 + (AT_SP_O3_0 * p.oz_scale) * doz;
                let ex1 = r1_s + (p.m_ext * dm) * p.ms1 + (AT_SP_O3_1 * p.oz_scale) * doz;
                let ex2 = r2_s + (p.m_ext * dm) * p.ms2 + (AT_SP_O3_2 * p.oz_scale) * doz;
                let ts = at_sp_sun_trans(pr, mus, p);
                let ms = at_sp_multi(pr, mus);
                let sc0 = (r0_s * p_ray + m0_s * p_mie_sp) * ts.b0 + (r0_s + m0_s) * ms.b0;
                let sc1 = (r1_s * p_ray + m1_s * p_mie_sp) * ts.b1 + (r1_s + m1_s) * ms.b1;
                let sc2 = (r2_s * p_ray + m2_s * p_mie_sp) * ts.b2 + (r2_s + m2_s) * ms.b2;
                let st0 = exp(-ex0 * seg);
                let st1 = exp(-ex1 * seg);
                let st2 = exp(-ex2 * seg);
                let ki0 = (vec4<f32>(1.0) - st0) / max(ex0, vec4<f32>(1e-7));
                let ki1 = (vec4<f32>(1.0) - st1) / max(ex1, vec4<f32>(1e-7));
                let ki2 = (vec4<f32>(1.0) - st2) / max(ex2, vec4<f32>(1e-7));
                lum0 = lum0 + tr0 * sc0 * ki0;
                lum1 = lum1 + tr1 * sc1 * ki1;
                lum2 = lum2 + tr2 * sc2 * ki2;
                tr0 = tr0 * st0;
                tr1 = tr1 * st1;
                tr2 = tr2 * st2;
            }
            t_prev = t_end;
            let out_lum = at_sp_agx_grade(at_sp_to_rgb(AtSpec3(lum0, lum1, lum2)) * fit_g, dir, sun, at_horizon_dip(r0));
            let out_tr = at_sp_to_rgb(AtSpec3(tr0, tr1, tr2));
            textureStore(at_ap_in, vec3<u32>(gid.xy, k), vec4<f32>(out_lum, 1.0));
            textureStore(at_ap_tr, vec3<u32>(gid.xy, k), vec4<f32>(out_tr, 1.0));
        }
        return;
    }
    // (`--sky-fit`) the in-scattered light takes the sky's own gain in its direction, so far
    // ground fades into the fitted sky (the full march's gain on every slice: a stand-in).
    var fit_g = 1.0;
    if (at_fit_on()) {
        fit_g = at_fit_gain(r0, dir, sun, at_view_march(r0, dir, sun));
    }
    var lum = vec3<f32>(0.0);
    var trans = vec3<f32>(1.0);
    var t_prev = 0.0;
    let sub = 4;
    for (var k = 0u; k < n.z; k = k + 1u) {
        let fk = (f32(k) + 1.0) / f32(n.z);
        let t_end = reach * fk * fk;
        let seg = (t_end - t_prev) / f32(sub);
        for (var j = 0; j < sub; j = j + 1) {
            let t = t_prev + (f32(j) + 0.5) * seg;
            let p = vec3<f32>(0.0, r0, 0.0) + dir * t;
            let pr = length(p);
            let m = at_medium(pr - AT_R);
            let up = p / pr;
            let mus = dot(up, sun);
            let ts = at_transmittance(pr, mus);
            let single = (m.ray * p_ray + m.mie * p_mie) * ts;
            let multi = m.scat * at_multi(pr, mus);
            let st = exp(-m.ext * seg);
            let k_int = (vec3<f32>(1.0) - st) / max(m.ext, vec3<f32>(1e-7));
            lum = lum + trans * (single + multi) * k_int;
            trans = trans * st;
        }
        t_prev = t_end;
        var out_lum = lum * fit_g;
        if (cw > 0.001) {
            out_lum = at_cs_grade(out_lum, dir, sun);
        }
        textureStore(at_ap_in, vec3<u32>(gid.xy, k), vec4<f32>(out_lum, 1.0));
        textureStore(at_ap_tr, vec3<u32>(gid.xy, k), vec4<f32>(trans, 1.0));
    }
}

/// The sky seen from the eye (Hillaire 2020, section 5.3): single scattering
/// with the planet's shadow plus the multiple-scattering transfer, 32 steps, from
/// radius `r` along `dir` (eo-look `Tables::sky_radiance_raw`).
fn at_view_march(r: f32, dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let mu = dir.y;
    var len = at_sphere(r, mu, AT_TOP);
    let g = at_sphere(r, mu, AT_R);
    if (g > 0.0) {
        len = g;
    }
    len = min(max(len, 0.0), 1200.0);
    let steps = 32;
    var lum = vec3<f32>(0.0);
    var trans = vec3<f32>(1.0);
    let cth = dot(dir, sun);
    let p_ray = at_rayleigh_phase(cth);
    let cw = at_cs_clean_w();
    let p_mie = select(at_mie_phase(cth), mix(at_mie_phase(cth), at_mie_phase_cs(cth), cw), cw > 0.001);
    var t_prev = 0.0;
    for (var i = 0; i < steps; i = i + 1) {
        // Denser near the eye.
        let f = (f32(i) + 0.5) / f32(steps);
        let t = len * f * f;
        let fn1 = (f32(i) + 1.0) / f32(steps);
        let t_next = len * fn1 * fn1;
        let dt = t_next - t_prev;
        t_prev = t_next;
        let p = vec3<f32>(0.0, r, 0.0) + dir * t;
        let pr = length(p);
        let m = at_medium(pr - AT_R);
        let up = p / pr;
        let mus = dot(up, sun);
        let ts = at_transmittance(pr, mus);
        let single = (m.ray * p_ray + m.mie * p_mie) * ts;
        let multi = m.scat * at_multi(pr, mus);
        let st = exp(-m.ext * dt);
        let k_int = (vec3<f32>(1.0) - st) / max(m.ext, vec3<f32>(1e-7));
        lum = lum + trans * (single + multi) * k_int;
        trans = trans * st;
    }
    return lum;
}

/// (`--sky-fit`, `atmo_g.w` bit 2) the clear sky's distribution held inside the CIE clear skies.
fn at_fit_on() -> bool {
    return (u32(skyu.atmo_g.w + 0.5) & 2u) != 0u;
}

/// (`--sky-fit`) the CIE clear-sky gain along `dir` (`at_cie_clear_gain`) for the march
/// `raw` along it, against the zenith's march (eo-look `Tables::fitted`), x the level.
fn at_fit_gain(r: f32, dir: vec3<f32>, sun: vec3<f32>, raw: vec3<f32>) -> f32 {
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    var l = dot(raw, lw);
    if (dir.y < 0.0) {
        let h = vec3<f32>(dir.x, 0.0, dir.z) / max(length(dir.xz), 1e-6);
        l = dot(at_view_march(r, h, sun), lw);
    }
    let z = dot(at_view_march(r, vec3<f32>(0.0, 1.0, 0.0), sun), lw);
    return at_cie_clear_gain(l / max(z, 1e-30), dir, sun) * at_fit_level();
}

/// (`--sky-fit`) the level that keeps the fitted dome's horizontal illuminance (eo-look
/// `Tables::fit_norm`, sky.rs `sky_fit_level`): `atmo_g.w`'s fraction, 0.2 x (level - 0.5).
fn at_fit_level() -> f32 {
    return 0.5 + 5.0 * fract(skyu.atmo_g.w);
}

/// (`--spectral-sky`) 12-band spherical sky-view raymarch with 48 quadratic steps,
/// refracted solar-disc limb visibility (resolving Earth's shadow & Belt of Venus directly
/// from Chappuis ozone + Rayleigh optics), and planetary surface reflection below the limb.
fn at_view_march_spectral(r: f32, dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let mu = dir.y;
    var len = at_sphere(r, mu, AT_TOP);
    let g = at_sphere(r, mu, AT_R);
    if (g > 0.0) {
        len = g;
    }
    len = min(max(len, 0.0), 1200.0);
    let p = at_sp_params();
    let cth = dot(dir, sun);
    let p_ray = at_rayleigh_phase(cth);
    let p_mie = at_sp_mie_phase(cth, at_sp_clean_w());
    let p_junge = at_sp_junge_phase(cth);
    let steps = 48;
    var lum0 = vec4<f32>(0.0);
    var lum1 = vec4<f32>(0.0);
    var lum2 = vec4<f32>(0.0);
    var tr0 = vec4<f32>(1.0);
    var tr1 = vec4<f32>(1.0);
    var tr2 = vec4<f32>(1.0);
    var t_prev = 0.0;
    for (var i = 0; i < steps; i = i + 1) {
        let s_next = f32(i + 1) / f32(steps);
        let t_next = len * s_next * s_next;
        let dt = t_next - t_prev;
        let t = t_prev + 0.5 * dt;
        t_prev = t_next;
        let pos = vec3<f32>(0.0, r, 0.0) + dir * t;
        let pr = length(pos);
        let h = max(pr - AT_R, 0.0);
        let mus = dot(pos / pr, sun);
        let dr = exp(-h / p.h_r);
        let dm = exp(-h / p.h_m);
        // Permanent stratospheric Junge sulfate aerosol layer (peak ~19 km, sigma ~5.5 km, tau ~0.008):
        // fine ~0.15 um particles use `p_junge` (no coarse sea-spray forward diffraction spike at deep twilight).
        let hj = (h - 19.0) / 5.5;
        let mj = 0.00065 * exp(-0.5 * hj * hj);
        let doz = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
        let r0_s = AT_SP_RAY0 * dr;
        let r1_s = AT_SP_RAY1 * dr;
        let r2_s = AT_SP_RAY2 * dr;
        let m0_bl = (p.m_scat * dm) * p.ms0;
        let m1_bl = (p.m_scat * dm) * p.ms1;
        let m2_bl = (p.m_scat * dm) * p.ms2;
        let m0_jg = mj * p.ms0;
        let m1_jg = mj * p.ms1;
        let m2_jg = mj * p.ms2;
        let ex0 = r0_s + (p.m_ext * dm + mj * 1.05) * p.ms0 + (AT_SP_O3_0 * p.oz_scale) * doz;
        let ex1 = r1_s + (p.m_ext * dm + mj * 1.05) * p.ms1 + (AT_SP_O3_1 * p.oz_scale) * doz;
        let ex2 = r2_s + (p.m_ext * dm + mj * 1.05) * p.ms2 + (AT_SP_O3_2 * p.oz_scale) * doz;
        let ts = at_sp_sun_trans(pr, mus, p);
        let ms = at_sp_multi(pr, mus);
        let sc0 = (r0_s * p_ray + m0_bl * p_mie + m0_jg * p_junge) * ts.b0 + (r0_s + m0_bl + m0_jg) * ms.b0;
        let sc1 = (r1_s * p_ray + m1_bl * p_mie + m1_jg * p_junge) * ts.b1 + (r1_s + m1_bl + m1_jg) * ms.b1;
        let sc2 = (r2_s * p_ray + m2_bl * p_mie + m2_jg * p_junge) * ts.b2 + (r2_s + m2_bl + m2_jg) * ms.b2;
        let st0 = exp(-ex0 * dt);
        let st1 = exp(-ex1 * dt);
        let st2 = exp(-ex2 * dt);
        let ki0 = (vec4<f32>(1.0) - st0) / max(ex0, vec4<f32>(1e-7));
        let ki1 = (vec4<f32>(1.0) - st1) / max(ex1, vec4<f32>(1e-7));
        let ki2 = (vec4<f32>(1.0) - st2) / max(ex2, vec4<f32>(1e-7));
        lum0 = lum0 + tr0 * sc0 * ki0;
        lum1 = lum1 + tr1 * sc1 * ki1;
        lum2 = lum2 + tr2 * sc2 * ki2;
        tr0 = tr0 * st0;
        tr1 = tr1 * st1;
        tr2 = tr2 * st2;
    }
    // Downward high-altitude ray intersecting Earth's curved sphere: add sunlit planetary surface bounce.
    if (g > 0.0) {
        let pg = vec3<f32>(0.0, r, 0.0) + dir * len;
        let rg = length(pg);
        let mu_g = dot(pg / rg, sun);
        let tg = at_sp_sun_trans(rg + 1e-3, mu_g, p);
        let mg = at_sp_multi(rg + 1e-3, mu_g);
        let use_ground = (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 1u) != 0u;
        let g_rgb = select(vec3<f32>(0.08, 0.11, 0.14), skyu.atmo_g.rgb, use_ground);
        let ndl = max(mu_g, 0.0) / AT_PI;
        lum0 = lum0 + tr0 * (tg.b0 * ndl + mg.b0 * 0.25) * vec4<f32>(g_rgb.b);
        lum1 = lum1 + tr1 * (tg.b1 * ndl + mg.b1 * 0.25) * vec4<f32>(g_rgb.g);
        lum2 = lum2 + tr2 * (tg.b2 * ndl + mg.b2 * 0.25) * vec4<f32>(g_rgb.r);
    }
    return at_sp_to_rgb(AtSpec3(lum0, lum1, lum2));
}

// (`--natural-twilight`, `lamps.z`) Opposite a sun just under the horizon: the earth's shadow, a
// dark blue-grey band whose top stands about as high as the sun is down; over it the belt of Venus,
// rose, soft edged; above that the tables' own deep blue (Wikipedia "Belt of Venus": the pink glow
// to some 10-20 degrees, the shadow's wedge under it; antisolar hills and sky in Twin Peaks sunset
// photographs). The two colours and their shares of the light are set by eye (inferred). The curve
// is in elevation alone, with no test of the texel's colour, so it has no edge.
const AT_BELT_TOP: f32 = 0.30;
// the elevation whose sky light the two bands are measured against
const AT_BELT_REF: f32 = 0.19;
fn at_twilight_belt(lum: vec3<f32>, r: f32, dir: vec3<f32>, sun: vec3<f32>, el_h: f32) -> vec3<f32> {
    let w = skyu.lamps.z * (1.0 - smoothstep(-0.02, 0.025, sun.y)) * smoothstep(-0.14, -0.08, sun.y);
    let el = max(asin(clamp(dir.y, -1.0, 1.0)) - el_h, 0.0);
    let flat_len = length(dir.xz);
    if (!(w > 0.0) || el >= AT_BELT_TOP || flat_len < 1e-4) {
        return lum;
    }
    let h = dir.xz / flat_len;
    let anti = -dot(h, sun.xz / max(length(sun.xz), 1e-4));
    let away = smoothstep(-0.55, 0.35, anti);
    if (away <= 0.0) {
        return lum;
    }
    let top_el = el_h + AT_BELT_REF;
    let top_dir = vec3<f32>(h.x * cos(top_el), sin(top_el), h.y * cos(top_el));
    var top = at_view_march_spectral(r, top_dir, sun);
    if (at_fit_on()) {
        top = top * at_fit_gain(r, top_dir, sun, top);
    }
    top = at_sp_agx_grade(top, top_dir, sun, el_h);
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let l_top = dot(top, lw);
    // the shadow's top, by the sun's depression (radians); the belt's middle over it
    let edge = max(-asin(clamp(sun.y, -1.0, 1.0)), 0.0) + 0.018;
    let shadow_c = vec3<f32>(0.76, 0.98, 1.60);
    // (`--true-sunset`) the belt is a soft, narrow pink: at (1.55, 0.84, 1.12) over 17 deg it
    // stood salmon round half the sky and lit every wall with it
    let soft = skyu.more2.w;
    let rose_c = mix(vec3<f32>(1.55, 0.84, 1.12), vec3<f32>(1.12, 0.96, 1.10), soft);
    let shadow = shadow_c * (0.55 * l_top / dot(shadow_c, lw));
    let rose = rose_c * (1.02 * l_top / dot(rose_c, lw));
    // (eased over some 6 degrees each: at 2.5 the rose stood on the blue with a ruled edge)
    var c = mix(shadow, rose, smoothstep(edge - 0.035, edge + 0.075, el));
    c = mix(c, lum, smoothstep(edge + 0.04, min(edge + mix(0.19, 0.12, soft), AT_BELT_TOP), el));
    // strongest opposite the sun, fading to the tables' own towards the sides
    let strength = mix(0.55, 1.0, smoothstep(-0.1, 0.9, anti));
    return mix(lum, c, w * away * strength);
}

@compute @workgroup_size(8, 8)
fn at_view_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_out);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n);
    let sun = skyu.atmo.xyz;
    let r = AT_R + max(skyu.eye.y, 1.0) * 0.001;
    if (at_spectral_sky_on(skyu.atmo_g.w)) {
        let el_h = at_horizon_dip(r);
        let dir = at_view_dir_r(uv, sun, el_h);
        var lum = at_view_march_spectral(r, dir, sun);
        if (at_fit_on()) {
            lum = lum * at_fit_gain(r, dir, sun, lum);
        }
        lum = at_sp_agx_grade(lum, dir, sun, el_h);
        lum = at_twilight_belt(lum, r, dir, sun, el_h);
        textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(lum, 1.0));
        return;
    }
    let dir = at_view_dir(uv, sun);
    var lum = at_view_march(r, dir, sun);
    if (at_fit_on()) {
        lum = lum * at_fit_gain(r, dir, sun, lum);
    }
    if (at_cloud_sculpt_on()) {
        lum = at_cs_grade(lum, dir, sun);
    }
    textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(lum, 1.0));
}
