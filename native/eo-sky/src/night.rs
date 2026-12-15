//! Night and exposure: the practical clock (environment-ibl.js
//! `nightPracticalProfile`), the night exposure solve (sky-atmosphere.js:
//! unlit ground of albedo 0.18 at display 16/255), the weather's effect on
//! the day exposure curve (`EXPOSURE_CURVE` over `sceneIlluminance` with the
//! weather's dome brightness and beam), the exposure's adaptation filter
//! (renderer.js: one pole, 0.8 s brightening, 0.3 s darkening) and the
//! photometric scale street lamps are drawn at.

use crate::photometry::NIGHT_UNLIT_GROUND_LUX;
use crate::weather::WeatherState;
use eo_look::math::{luminance, smoothstep};
use eo_look::{LookFrame, sh_eval, tone};
use std::sync::OnceLock;

/// `lampsOn = 1 - smoothstep(-3, 8, sun altitude)`.
pub fn lamps_on(sun_alt_deg: f64) -> f64 {
    1.0 - smoothstep(-3.0, 8.0, sun_alt_deg)
}

// ---- the lamp photocell (`--no-lamp-photocell` keeps `lamps_on`) ----
//
// Street lamps switch on a photocontrol that reads the horizontal
// illuminance, not the sun's altitude: ANSI C136.10 practice (as utility
// specifications cite it, e.g. Riverside Public Utilities spec. 1-6.3) turns
// a lamp on at 1.5 fc (16 lx) +- 0.5 fc and off at no more than 1.5 x its
// turn-on level. Across a city's lamps the calibration spreads over that
// tolerance, so the share of lamps lit is the share of photocells whose
// level the light has crossed: on through the evening as the light falls
// past 21.5 .. 10.8 lx, off through the morning as it rises past 16 .. 32 lx.
// The clear sky's light through twilight falls log-linearly from sunset to
// the end of civil twilight (AMS Glossary of Meteorology, "civil twilight":
// ~585-410 lx at sunset to ~3.5-2 lx at the sun's centre 6 deg under the
// horizon; the geometric means are taken), scaled by the weather's light.

pub const FOOTCANDLE_LX: f64 = 10.7639;
/// ANSI C136.10 turn-on: 1.5 fc +- 0.5 fc.
pub const PHOTOCELL_ON_FC: [f64; 2] = [1.0, 2.0];
/// ANSI C136.10: turn-off at most 1.5 x turn-on.
pub const PHOTOCELL_OFF_OVER_ON: f64 = 1.5;
/// Horizontal illuminance of a clear sky at sunset and at the end of civil twilight (lx).
pub const SUNSET_LUX: f64 = 490.0;
pub const CIVIL_TWILIGHT_END_LUX: f64 = 2.65;

/// The clear sky's horizontal illuminance (lx) about the horizon, log-linear in
/// the sun's altitude through the two AMS anchors (and on either side of them).
pub fn twilight_lux(sun_alt_deg: f64) -> f64 {
    SUNSET_LUX * (CIVIL_TWILIGHT_END_LUX / SUNSET_LUX).powf(-sun_alt_deg / 6.0)
}

/// The share of street lamps lit for a horizontal illuminance (lx): evening
/// (the light falling, the turn-on levels) or morning (rising, the turn-off levels).
pub fn photocell_share(lux: f64, morning: bool) -> f64 {
    let k = if morning { PHOTOCELL_OFF_OVER_ON } else { 1.0 };
    let (lo, hi) = (PHOTOCELL_ON_FC[0] * FOOTCANDLE_LX * k, PHOTOCELL_ON_FC[1] * FOOTCANDLE_LX * k);
    ((hi - lux) / (hi - lo)).clamp(0.0, 1.0)
}

/// The photocell's lamp share for a frame: the twilight light at the sun's
/// altitude under the weather's light (`weather_light_ratio`), the morning
/// by the sun's hour angle (before solar noon).
pub fn lamps_on_photocell(f: &LookFrame, w: &WeatherState) -> f64 {
    let sun = &f.model.sun;
    let lux = twilight_lux(sun.altitude_deg) * weather_light_ratio(f, w);
    photocell_share(lux, sun.hour_angle_deg < 0.0)
}

/// `dusk = 1 - smoothstep(2, 16, sun altitude)` (windows and interiors).
pub fn dusk(sun_alt_deg: f64) -> f64 {
    1.0 - smoothstep(2.0, 16.0, sun_alt_deg)
}

/// `nightness = 1 - smoothstep(-6, 2, sun altitude)` (the night exposure's blend).
pub fn nightness(sun_alt_deg: f64) -> f64 {
    1.0 - smoothstep(-6.0, 2.0, sun_alt_deg)
}

/// Vehicle lamps (vehicle-presentation.js): night factor 1 at -3 deg to 0 at
/// +6 deg; lamps lit above 0.35, or by the weather floors (drizzle 0.55,
/// rain 0.7, storm 0.8, fog 0.7).
pub fn vehicle_lamps(sun_alt_deg: f64, w: &WeatherState) -> f64 {
    let night = 1.0 - smoothstep(-3.0, 6.0, sun_alt_deg);
    let floor = match w.kind {
        crate::weather::Kind::Drizzle => 0.55,
        crate::weather::Kind::LightRain => 0.6,
        crate::weather::Kind::SunRain => 0.4,
        crate::weather::Kind::Rain => 0.7,
        crate::weather::Kind::HeavyRain => 0.78,
        crate::weather::Kind::Storm => 0.8,
        crate::weather::Kind::Fog => 0.7,
        crate::weather::Kind::Snow => 0.65,
        _ => 0.0,
    };
    let f = night.max(floor);
    if f > 0.35 { f } else { 0.0 }
}

/// The share of the vehicle lamps' night factor over which they come on under
/// `--smooth-time` (`vehicle_lamps_smooth`): 0.15 below the 0.35 threshold,
/// about 1.1 deg of sun altitude, four to five clock minutes at San
/// Francisco's latitude. Drivers do not all switch on at one instant; the
/// street's lamps come on over a few minutes of dusk.
pub const VEHICLE_LAMPS_RAMP: f64 = 0.15;

/// `vehicle_lamps` without its step: the lamps ramp from 0 to the 0.35 they
/// came on at over `VEHICLE_LAMPS_RAMP` of the night factor below it, and
/// follow `vehicle_lamps` above it (`--smooth-time`).
pub fn vehicle_lamps_smooth(sun_alt_deg: f64, w: &WeatherState) -> f64 {
    let on = vehicle_lamps(sun_alt_deg, w);
    if on > 0.0 {
        return on;
    }
    // under the threshold (every weather floor is 0 or over it): the night factor alone.
    let night = 1.0 - smoothstep(-3.0, 6.0, sun_alt_deg);
    0.35 * smoothstep(0.35 - VEHICLE_LAMPS_RAMP, 0.35, night)
}

/// The ground's unlit fill irradiance (units) on an upward surface: the
/// hemisphere's sky lobe, the ambient, the environment's diffuse at the
/// sidewalk class, and the key on the horizontal.
pub fn ground_fill(f: &LookFrame, env_class: f64) -> f64 {
    let sh = sh_eval(&f.env_sh, [0.0, 1.0, 0.0]);
    let env = f.rig.environment_intensity * env_class;
    let fill = [0, 1, 2].map(|i| f.hemi_sky[i] + f.ambient[i] + sh[i] * env);
    luminance(fill)
}

pub fn key_on_ground(f: &LookFrame) -> f64 {
    luminance(f.key) * f.key_dir[1].max(0.0)
}

/// The sidewalk's envMapIntensity class (street-surface-v2 `sidewalk` 0.55).
pub const SIDEWALK_ENV: f64 = 0.55;

/// Units of irradiance per lux for street lamps: the full-night unlit
/// ground fill (the darkest clear hour's rig) stands for
/// `NIGHT_UNLIT_GROUND_LUX`. Constant over the day, so lamps read weaker
/// against the brighter fill of dusk, as they do.
pub fn lamp_units_per_lux() -> f64 {
    static S: OnceLock<f64> = OnceLock::new();
    *S.get_or_init(|| {
        let f = LookFrame::new(1.0);
        ground_fill(&f, SIDEWALK_ENV) / NIGHT_UNLIT_GROUND_LUX
    })
}

/// sRGB display (0..1) of a grey of linear radiance `v` at `exposure`, the
/// delivered transform (eo-look `tone::display`).
pub fn display_grey(v: f64, exposure: f64) -> f64 {
    // the display transform the frame is drawn with (`tone::set_filmic`)
    tone::display_active([v, v, v], exposure, [0.5, 0.5])[1]
}

/// the display (0-255) of unlit ground of albedo 0.18 at full night: 8,
/// not the browser game's 16 (a departure the owner approved on 2026-11-17: "Yes,
/// darker nights"). Unlit ground under a city sky is lit by that sky and a little
/// spill, so its radiance is about albedo x the sky's (0.18 x): with the night sky
/// over the city drawn at ~26/255 (linear ~0.010), the ground belongs near linear
/// ~0.002, 8/255. At 16 the unlit ground and walls showed 3-6 x the sky above
/// them, a day-for-night look; the lamp pools and windows now carry the scene.
pub const NIGHT_UNLIT_DISPLAY_255: f64 = 8.0;

/// `--night-lift` (on unless `--no-night-lift`, read once): the night solved
/// a stop brighter, as night photographs of the city and the reference
/// frames show it, after the owner found the darker night's city light
/// unreal (2026-11-22): unlit ground of albedo 0.18 at display 14 (the
/// darker night's 8; the JS 16), the brightest at which an 18 % card under a
/// street lamp's pool stays within photographic middle grey +-1 EV
/// (photometric.rs `night_lamps_against_rp8`, 159 of its 161). The fill, the
/// lamps and their lux scale are as before: everything is one exposure step.
pub const NIGHT_LIFT_UNLIT_DISPLAY_255: f64 = 14.0;
/// (`--night-lift`, `--look cinematic`) the cinematic night's unlit ground at 7 (its 3.5 doubled).
pub const CINE_NIGHT_LIFT_UNLIT_DISPLAY_255: f64 = 7.0;

pub fn night_lift() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == "--no-night-lift"))
}

/// The unlit display target the night solve uses: `NIGHT_LIFT_UNLIT_DISPLAY_255`
/// under `--night-lift`, else `NIGHT_UNLIT_DISPLAY_255`.
pub fn unlit_display_255() -> f64 {
    if night_lift() { NIGHT_LIFT_UNLIT_DISPLAY_255 } else { NIGHT_UNLIT_DISPLAY_255 }
}

/// The cinematic night's unlit target: `CINE_NIGHT_LIFT_UNLIT_DISPLAY_255` under
/// `--night-lift`, else `CINE_NIGHT_UNLIT_DISPLAY_255`.
pub fn cine_unlit_display_255() -> f64 {
    if night_lift() { CINE_NIGHT_LIFT_UNLIT_DISPLAY_255 } else { CINE_NIGHT_UNLIT_DISPLAY_255 }
}

/// The night solve: the exposure in [0.3, 5.2] that shows unlit ground of
/// albedo 0.18 at display `NIGHT_UNLIT_DISPLAY_255` (sky-atmosphere.js solves for 16, 32 bisections). This
/// port solves against the delivered display transform (three's ACES with
/// the /0.6 and the grade), where the JS solves on the Narkowicz fit without
/// it: the card lands at 16 in the frame actually shown.
pub fn night_exposure(f: &LookFrame, extra_ground_units: f64) -> f64 {
    let e = ground_fill(f, SIDEWALK_ENV) + key_on_ground(f) + extra_ground_units;
    let radiance = 0.18 * e / std::f64::consts::PI;
    let target = unlit_display_255() / 255.0;
    let (mut lo, mut hi) = (0.3, 5.2); // from 0.3 (0.9)
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if display_grey(radiance, mid) < target { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

fn reference_illuminance() -> f64 {
    static R: OnceLock<f64> = OnceLock::new();
    *R.get_or_init(|| {
        let m = eo_look::sky::SkyModel::new(eo_look::rig::EXPOSURE_REFERENCE_HOUR);
        eo_look::rig::scene_illuminance(&m, eo_look::rig::rig_at(eo_look::rig::EXPOSURE_REFERENCE_HOUR).light_rig_sun_scale)
    })
}

/// The mean direct-beam factor of a weather's deck (environment-ibl.js
/// `directBeamCloudTransmittance`: open = 1 - o + o T; a continuous deck
/// keeps holes = (1 - o) clamp((0.80 - o) / 0.35) and lets T through the rest).
pub fn mean_beam(w: &WeatherState) -> f64 {
    let p = &w.profile;
    let o = p.overcast;
    let open = 1.0 - o + o * p.beam;
    let holes = (1.0 - o) * ((0.80 - o) / 0.35).clamp(0.0, 1.0);
    let cont = holes + (1.0 - holes) * p.beam;
    open + (cont - open) * p.continuous
}

/// (`--deck-sun` / `--no-deck-sun`) Minimum vertical cloud optical depth of a
/// continuous stratus/altostratus overcast deck (dimensionless).
///
/// Cited: Stephens (1978), "Radiation Profiles in Extended Water Clouds. II:
/// Parameterization Schemes", J. Atmos. Sci. 35(11), 2123-2132, Table 1
/// (thin altostratus / stratus I lower bound tau = 5; thicker marine stratus II
/// and nimbostratus reach tau = 15-30). Consistent with Kasten & Czeplak (1980),
/// "Solar and terrestrial radiation dependent on the amount and type of cloud",
/// Solar Energy 24(2), 177-189 (at complete overcast N = 8/8 oktas, diffuse
/// fraction D/G = 0.3 + 0.7 N^2 = 1.0 and global transmittance G/G_0 = 0.25 is
/// carried by the diffuse sky dome), and CIE S 011/E:2003 / ISO 15469:2004
/// Standard Overcast Sky (Sky Type 1: no direct shadow-casting solar disc).
pub const OVERCAST_MIN_OPTICAL_DEPTH: f64 = 5.0;

/// WMO No. 306 (Manual on Codes) cloud-amount boundary between broken sky
/// (BKN: 5-7/8, upper open-gap threshold 6/8 = 0.75) and overcast (OVC: >= 7/8 = 0.875).
pub const OVERCAST_DECK_BKN: f64 = 0.75;
pub const OVERCAST_DECK_OVC: f64 = 0.875;

/// (`--deck-sun`) Physical direct-beam solar transmittance under a continuous
/// overcast deck via Beer-Lambert attenuation `exp(-tau / sin(alpha))`.
///
/// - For fair, clear, marine, and sun-rain skies (`overcast <= 0.75`, i.e. <= 6/8
///   oktas BKN), returns `mean_beam(w)` unchanged so broken clouds keep sunlit gaps.
/// - Across `0.75..0.875` (6/8 BKN to 7/8 OVC; or `0.75..0.80` when `continuous`
///   precipitation deck is active), smoothly attenuates the direct solar beam to
///   `exp(-tau / max(sin(alpha), sin(2 deg)))`, where `tau >= OVERCAST_MIN_OPTICAL_DEPTH`
///   scales monotonically with the profile's nominal deck optical thickness
///   `ln(1 / beam) / ln(1 / OVERCAST.beam)`.
/// - Leaves diffuse sky light (`hemi_sky`, `env_sh`, `ambient`) untouched so soft
///   directional CIE overcast sky illumination is preserved without hard sun shadows.
pub fn deck_mean_beam(w: &WeatherState, sun_alt_deg: f64) -> f64 {
    let base = mean_beam(w);
    let p = &w.profile;
    let ovc_w = smoothstep(OVERCAST_DECK_BKN, OVERCAST_DECK_OVC, p.overcast);
    let cont_w = p.continuous * smoothstep(OVERCAST_DECK_BKN, 0.80, p.overcast);
    let deck_w = ovc_w.max(cont_w).clamp(0.0, 1.0);
    if deck_w <= 0.0 {
        return base;
    }
    let ref_ln = -crate::weather::OVERCAST.beam.ln();
    let prof_ln = -p.beam.clamp(1e-3, 0.99).ln();
    let tau = OVERCAST_MIN_OPTICAL_DEPTH * (prof_ln / ref_ln).max(1.0);
    let sin_alt = sun_alt_deg.to_radians().sin().max(2.0_f64.to_radians().sin());
    let t_bl = (-tau / sin_alt).exp().min(base);
    base + (t_bl - base) * deck_w
}

/// How much of a weather's darkening the exposure makes up: the JS curve
/// makes up 0.2 of the time of day's (EXPOSURE_ADAPTATION, an evening stays
/// darker); a light meter makes up all of it (ISO 2720). 0.6: an overcast
/// noon shows an 18 % card at about middle grey, a rainy one about 1.2 EV
/// under it (darker than clear, as the JS profiles intend, but not the 2+ EV
/// that 0.2 leaves at a 10 klx rainy noon). A documented departure from the
/// JS, which applies its 0.2 to both.
pub const WEATHER_COMPENSATION: f64 = 0.6;

/// The day exposure (`recommendedExposure`) under a weather: the JS curve
/// for the hour's clear sky, x (clear / weather illuminance)^0.5. The
/// weather's illuminance: its sky model's sky term (dome brightness
/// included) and the sun x the deck's mean beam.
/// The weather's illuminance over the clear sky's at the frame's hour (the JS's
/// `sceneIlluminance` with the deck's dome brightness and mean beam): 1 when clear.
pub fn weather_light_ratio(f: &LookFrame, w: &WeatherState) -> f64 {
    let m = &f.model;
    let total = eo_look::rig::scene_illuminance(m, f.rig.light_rig_sun_scale);
    let sky = luminance(m.sky_irradiance());
    let e = sky + (total - sky).max(0.0) * mean_beam(w);
    let clear = eo_look::sky::SkyModel::new(f.hour);
    let e_clear = eo_look::rig::scene_illuminance(&clear, f.rig.light_rig_sun_scale);
    (e / e_clear.max(1e-9)).clamp(1e-3, 1.0)
}

pub fn day_exposure(f: &LookFrame, w: &WeatherState) -> f64 {
    let m = &f.model;
    let total = eo_look::rig::scene_illuminance(m, f.rig.light_rig_sun_scale);
    let sky = luminance(m.sky_irradiance());
    let sun = (total - sky).max(0.0);
    let e = sky + sun * mean_beam(w);
    let clear = eo_look::sky::SkyModel::new(f.hour);
    let e_clear = eo_look::rig::scene_illuminance(&clear, f.rig.light_rig_sun_scale);
    let raw = eo_look::rig::EXPOSURE_ANCHOR * (reference_illuminance() / e_clear.max(1e-9)).powf(eo_look::rig::EXPOSURE_ADAPTATION);
    let base = raw.clamp(eo_look::rig::EXPOSURE_MIN, eo_look::rig::EXPOSURE_MAX);
    base * (e_clear / e.max(1e-9)).max(1.0).powf(WEATHER_COMPENSATION)
}

/// The exposure target: the day curve blended into the night solve by
/// nightness (sky-atmosphere.js `mix(dayCurve, solved, nightness)`).
/// the share of the night solve in the exposure: 1 - smoothstep(-9, -3, sun
/// altitude), not the JS `nightness` (1 - smoothstep(-6, 2)): the exposure follows the day
/// curve into civil twilight (a camera does not open up until the sky has dimmed), so the
/// blue hour comes out darker than golden hour (it was ~1 stop brighter: 2.5 against 1.3)
/// with the twilight sky the brightest area. Owner-approved darker dusk, 2026-11-17.
pub fn exposure_nightness(sun_alt_deg: f64) -> f64 {
    1.0 - smoothstep(-9.0, -3.0, sun_alt_deg)
}

pub fn target_exposure(f: &LookFrame, w: &WeatherState) -> f64 {
    let n = exposure_nightness(f.model.sun.altitude_deg);
    let day = day_exposure(f, w);
    if n <= 0.0 {
        return day;
    }
    let solved = night_exposure(f, 0.0);
    day + (solved - day) * n
}

// ---------------------------------------------------------------------------
// The cinematic look's night (`--look cinematic`, stage L1; eo-look
// `cinematic::grade`). Nothing above changes: these are used only by the
// cinematic path (eo-render look.rs `LookGpu::frame`).

/// (`--look cinematic`) the display (0-255) of unlit ground of albedo 0.18 at
/// full night: 3.5 (the default's 8, `NIGHT_UNLIT_DISPLAY_255`). A
/// `CINEMATIC_DEVIATIONS` row: deep blacks so the lamp pools, windows and signs
/// carry the frame (the plan's night target), solved through the cinematic
/// display (its tone curve and the night key's grade).
pub const CINE_NIGHT_UNLIT_DISPLAY_255: f64 = 3.5;
/// (`--look cinematic`) the share of the night fill's colour removed at full
/// night: 0.3 (the default's `frame::NIGHT_FILL_DESATURATION`, 0.6). A
/// `CINEMATIC_DEVIATIONS` row: the unlit street keeps a cool tint.
pub const CINE_NIGHT_FILL_DESATURATION: f64 = 0.3;

/// sRGB display (0..1) of a grey of linear radiance `v` at `exposure` through
/// the cinematic display at full night (the night key's grade, the frame's
/// centre).
pub fn cinematic_display_grey(v: f64, exposure: f64) -> f64 {
    use eo_look::cinematic::grade;
    let w = grade::key_weights(-90.0, 0.0, 0.0);
    grade::cinematic_display([v, v, v], exposure, &w, [0.5, 0.5])[1]
}

/// (`--look cinematic`) the night solve: `night_exposure` against the
/// cinematic display and its unlit target (`cine_unlit_display_255`), in [0.05, 5.2].
pub fn cinematic_night_exposure(f: &LookFrame, extra_ground_units: f64) -> f64 {
    cinematic_night_exposure_to(f, extra_ground_units, cine_unlit_display_255())
}

/// (`--look cinematic`) `cinematic_night_exposure` solved for unlit ground at
/// `display_255` (0-255) whatever `--night-lift` says: a solve at a named
/// target (`CINE_NIGHT_UNLIT_DISPLAY_255`, `CINE_NIGHT_LIFT_UNLIT_DISPLAY_255`).
pub fn cinematic_night_exposure_to(f: &LookFrame, extra_ground_units: f64, display_255: f64) -> f64 {
    let e = ground_fill(f, SIDEWALK_ENV) + key_on_ground(f) + extra_ground_units;
    let radiance = 0.18 * e / std::f64::consts::PI;
    let target = display_255 / 255.0;
    let (mut lo, mut hi) = (0.05, 5.2);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if cinematic_display_grey(radiance, mid) < target { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// (`--look cinematic`) `target_exposure` with the cinematic night solve.
pub fn cinematic_target_exposure(f: &LookFrame, w: &WeatherState) -> f64 {
    let n = exposure_nightness(f.model.sun.altitude_deg);
    let day = day_exposure(f, w);
    if n <= 0.0 {
        return day;
    }
    let solved = cinematic_night_exposure(f, 0.0);
    day + (solved - day) * n
}

/// (`--look cinematic`) what `cinematic_target_exposure` adds to
/// `target_exposure`: the night solve's share moved from the default solve to
/// the cinematic one (0 by day). Added to a target that may carry other
/// day-side changes of the look, it moves only the night's part.
pub fn cinematic_night_shift(f: &LookFrame) -> f64 {
    let n = exposure_nightness(f.model.sun.altitude_deg);
    if n <= 0.0 {
        return 0.0;
    }
    (cinematic_night_exposure(f, 0.0) - night_exposure(f, 0.0)) * n
}

/// (`--look cinematic`) gives the night fill back the colour the frame's
/// `NIGHT_FILL_DESATURATION` took beyond `CINE_NIGHT_FILL_DESATURATION`
/// (`nightness`: the terms' own; luminance kept, so the night solve's ground
/// fill is unchanged). Call on a frame `frame::apply` has built.
pub fn cinematic_night_fill(f: &mut LookFrame, nightness: f64) {
    let nd = crate::frame::NIGHT_FILL_DESATURATION * nightness;
    let nc = CINE_NIGHT_FILL_DESATURATION * nightness;
    if nd <= 0.0 || nd >= 1.0 {
        return;
    }
    // apply took c -> l + (c - l)(1 - nd); this makes it l + (c - l)(1 - nc).
    let k = (1.0 - nc) / (1.0 - nd);
    let back = |c: [f64; 3]| {
        let l = luminance(c);
        c.map(|v| (l + (v - l) * k).max(0.0))
    };
    f.hemi_sky = back(f.hemi_sky);
    f.hemi_ground = back(f.hemi_ground);
    f.ambient = back(f.ambient);
}

/// renderer.js exposure adaptation: a one-pole filter, tau 0.8 s while the
/// exposure rises (the scene got darker), 0.3 s while it falls; snaps on a
/// clock jump of a quarter hour or more.
#[derive(Clone, Copy, Debug, Default)]
pub struct Adaptation {
    pub current: Option<f64>,
    pub last_hour: Option<f64>,
}

pub const ADAPT_TAU_RISE_S: f64 = 0.8;
pub const ADAPT_TAU_FALL_S: f64 = 0.3;
/// (`--auto-exposure-v2`) asymmetric adaptation time constants (seconds) and EV hysteresis deadband.
pub const ADAPT_V2_TAU_FALL_S: f64 = 0.3;
pub const ADAPT_V2_TAU_RISE_S: f64 = 0.9;
pub const ADAPT_V2_DEADBAND_EV: f64 = 0.03;

impl Adaptation {
    pub fn step(&mut self, target: f64, hour: f64, dt: f64) -> f64 {
        let jumped = self.last_hour.is_none_or(|h| (h - hour).abs() >= 0.25);
        self.last_hour = Some(hour);
        let cur = match self.current {
            Some(c) if !jumped => {
                let tau = if target > c { ADAPT_TAU_RISE_S } else { ADAPT_TAU_FALL_S };
                let next = c + (target - c) * (1.0 - (-dt.max(0.0) / tau).exp());
                if (next - target).abs() < 1e-4 { target } else { next }
            }
            _ => target,
        };
        self.current = Some(cur);
        cur
    }

    /// (`--auto-exposure-v2`) Asymmetric log2-EV adaptation (`tau_fall = 0.3s` bright-ward,
    /// `tau_rise = 0.9s` dark-ward) with `0.03 EV` hysteresis deadband to prevent micro-pumping.
    /// Snaps on `cut`, uninitialized state, or extreme jumps (>= 12 EV).
    pub fn step_v2(&mut self, target: f64, hour: f64, dt: f64, cut: bool) -> f64 {
        self.last_hour = Some(hour);
        let cur = match self.current {
            Some(c) if !cut && c > 0.0 && target > 0.0 => {
                let diff_ev = (target / c).log2();
                if !diff_ev.is_finite() || diff_ev.abs() >= 12.0 {
                    target
                } else if diff_ev.abs() <= ADAPT_V2_DEADBAND_EV {
                    c
                } else {
                    let eff = diff_ev - diff_ev.signum() * ADAPT_V2_DEADBAND_EV;
                    let tau = if diff_ev > 0.0 { ADAPT_V2_TAU_RISE_S } else { ADAPT_V2_TAU_FALL_S };
                    let next_ev = c.log2() + eff * (1.0 - (-dt.max(0.0) / tau).exp());
                    next_ev.exp2()
                }
            }
            _ => target,
        };
        self.current = Some(cur);
        cur
    }

    /// `step` without the snaps (`--smooth-time`): neither a clock jump nor a
    /// turn of the camera resets the exposure. Within `ADAPT_FAST_STOPS` of the
    /// target the filter is `step`'s (0.8 s up, 0.3 s down); further off (a
    /// turn into or away from a low sun, a change of hour) it converges with
    /// `ADAPT_TAU_FAST_S`, still a little each frame. Only `cut` (a camera
    /// cut: the first frame, a teleport) snaps to the target.
    pub fn step_smooth(&mut self, target: f64, hour: f64, dt: f64, cut: bool) -> f64 {
        self.last_hour = Some(hour);
        let cur = match self.current {
            Some(c) if !cut && c > 0.0 && target > 0.0 => {
                let off = (target / c).log2().abs();
                let tau = if off > ADAPT_FAST_STOPS {
                    ADAPT_TAU_FAST_S
                } else if target > c {
                    ADAPT_TAU_RISE_S
                } else {
                    ADAPT_TAU_FALL_S
                };
                let next = c + (target - c) * (1.0 - (-dt.max(0.0) / tau).exp());
                if (next - target).abs() < 1e-4 { target } else { next }
            }
            _ => target,
        };
        self.current = Some(cur);
        cur
    }
}

/// `--smooth-time`: past this many stops from its target the exposure converges
/// with `ADAPT_TAU_FAST_S` (where `step` would have snapped on a turn or a
/// clock jump), and with the slow filter within it.
pub const ADAPT_FAST_STOPS: f64 = 0.5;
/// The time constant of that convergence: 95 % of the way in 0.6 s, at most
/// 8 % of the gap in a 60 Hz frame (a camera's auto exposure settles a cut in
/// roughly half a second; nothing steps).
pub const ADAPT_TAU_FAST_S: f64 = 0.2;

/// the camera meter. The exposure curve above is a function of the hour
/// and the weather only, so a view into a low sun (or toward the noon sun)
/// keeps the exposure made for the ground and most of the frame clips to
/// white. A reflected-light meter (ISO 2720, K = 12.5) holds a frame's mean
/// luminance near middle grey; a camera pointed at a low sun therefore comes
/// down by one to two stops, keeps the sky's colour and lets the ground go
/// dark (the disc and its aureole still clip). Here the frame's mean is
/// estimated from the drawn dome along the view's sample directions (each
/// held to `METER_CEILING` cards, so a direction near the sun counts as a
/// clipped highlight, not as the sun), the ground below the horizon counting
/// as a sunlit 18 % card; the exposure only ever comes down, by
/// (`METER_KEY` card / mean)^`METER_GAIN`, at most to `METER_FLOOR` (1.5
/// EV), and not at night (the night solve meters the unlit street). `dirs`:
/// (direction, weight). Pure.
pub const METER_KEY: f64 = 2.0;
pub const METER_GAIN: f64 = 0.75;
pub const METER_FLOOR: f64 = 0.35;
pub const METER_CEILING: f64 = 40.0;

pub fn meter(f: &LookFrame, w: &WeatherState, dirs: &[([f64; 3], f64)]) -> f64 {
    let card = 0.18 * (key_on_ground(f) * mean_beam(w) + ground_fill(f, SIDEWALK_ENV)) / std::f64::consts::PI;
    meter_with(f, dirs, card, &|d| luminance(f.model.dome(d)))
}

/// `meter` for a card of luminance `card` (look units) and the sky's luminance
/// along a direction as the frame draws it (`sky`): the physical daylight's
/// sky and card (eo-look `phys`) when it lights the frame.
pub fn meter_with(f: &LookFrame, dirs: &[([f64; 3], f64)], card: f64, sky: &dyn Fn([f64; 3]) -> f64) -> f64 {
    let n = nightness(f.model.sun.altitude_deg);
    if n >= 1.0 || dirs.is_empty() {
        return 1.0;
    }
    if card <= 0.0 {
        return 1.0;
    }
    let (mut sum, mut wsum) = (0.0, 0.0);
    for (d, wt) in dirs {
        let v = if d[1] > 0.0 { sky(*d).min(card * METER_CEILING) } else { card };
        sum += v * wt;
        wsum += wt;
    }
    let mean = sum / wsum.max(1e-9);
    let c = (METER_KEY * card / mean.max(1e-9)).powf(METER_GAIN).clamp(METER_FLOOR, 1.0);
    1.0 + (c - 1.0) * (1.0 - n)
}

/// The most the meter opens up for a camera inside a room (eo-render
/// `deck_rooms`: a landmark deck's room), 2.3 EV. A reflected-light
/// meter pointed into a room lit through its windows opens up until the
/// room's surfaces read toward middle grey and the windows go bright (an
/// office's 500 lx against a clear sky's 20 klx of diffuse light outside is
/// over 5 EV); held to 2.3 EV (INFERRED: the windows keep some of their
/// view, as a bracketed interior with a view is exposed, instead of
/// clipping to white).
pub const METER_ROOM_MAX: f64 = 5.0;

/// `meter` for a camera inside a room: a direction whose third member is
/// `Some(k)` meets the room's own surfaces, not the sky or the open ground,
/// and counts as an 18 % card in k of the open ground's fill (k: the room's
/// mean sky visibility, eo-landmarks access_sky.rs, its sun share
/// included); a direction with None leaves through an opening and counts as
/// `meter` counts it. The exposure may also rise, up to 1 plus the room's
/// weighted share of the directions times (`METER_ROOM_MAX` - 1), so a
/// view out of a window that shows a strip of sill keeps the open view's
/// exposure; with no room direction this is `meter`. Pure.
///
/// This corrects the dome-estimate meter only (`--no-scene-meter`): the
/// scene meter reads the drawn frame, the room's own surfaces in it.
pub fn meter_room(f: &LookFrame, w: &WeatherState, dirs: &[([f64; 3], f64, Option<f64>)]) -> f64 {
    let card = 0.18 * (key_on_ground(f) * mean_beam(w) + ground_fill(f, SIDEWALK_ENV)) / std::f64::consts::PI;
    let room_card = 0.18 * ground_fill(f, SIDEWALK_ENV) / std::f64::consts::PI;
    meter_room_with(f, dirs, card, room_card, &|d| luminance(f.model.dome(d)))
}

/// `meter_room` for a card of luminance `card`, the room's card `room_card`
/// (the open ground's fill without the sun's beam, before the room's sky
/// visibility) and the sky as the frame draws it (`sky`), as `meter_with`
/// is `meter`'s: the physical daylight's sky and card where it lights the
/// frame. With no room direction this is `meter_with`, bit for bit.
pub fn meter_room_with(f: &LookFrame, dirs: &[([f64; 3], f64, Option<f64>)], card: f64, room_card: f64, sky: &dyn Fn([f64; 3]) -> f64) -> f64 {
    if dirs.iter().all(|d| d.2.is_none()) {
        let open: Vec<([f64; 3], f64)> = dirs.iter().map(|d| (d.0, d.1)).collect();
        return meter_with(f, &open, card, sky);
    }
    let n = nightness(f.model.sun.altitude_deg);
    if n >= 1.0 {
        return 1.0;
    }
    if card <= 0.0 {
        return 1.0;
    }
    let (mut sum, mut wsum, mut wroom) = (0.0, 0.0, 0.0);
    for (d, wt, k) in dirs {
        let v = match k {
            Some(k) => {
                wroom += wt;
                room_card.max(0.0) * k.clamp(0.0, 1.0)
            }
            None if d[1] > 0.0 => sky(*d).min(card * METER_CEILING),
            None => card,
        };
        sum += v * wt;
        wsum += wt;
    }
    let mean = sum / wsum.max(1e-9);
    let ceiling = 1.0 + (METER_ROOM_MAX - 1.0) * (wroom / wsum.max(1e-9));
    let c = (METER_KEY * card / mean.max(1e-9)).powf(METER_GAIN).clamp(METER_FLOOR, ceiling);
    1.0 + (c - 1.0) * (1.0 - n)
}

/// The illuminance on a horizontal surface (look units, luminance) the frame
/// lights it with: the key x the weather's mean beam, the hemisphere's sky
/// lobe, the ambient and the diffuse environment, the environment at the
/// sidewalk class where the rig lights the frame and at its own intensity
/// where the physical daylight does (`phys_weight`, eo-look `phys`).
pub fn horizontal_illuminance(f: &LookFrame, w: &WeatherState, phys_weight: f64) -> f64 {
    let sh = sh_eval(&f.env_sh, [0.0, 1.0, 0.0]);
    let env = f.rig.environment_intensity * SIDEWALK_ENV;
    let env = env + (1.0 - env) * phys_weight.clamp(0.0, 1.0);
    let fill = [0, 1, 2].map(|i| f.hemi_sky[i] + f.ambient[i] + sh[i] * env);
    key_on_ground(f) * mean_beam(w) + luminance(fill)
}

/// How far over the incident meter's middle grey the day is rendered (EV):
/// an incident reading (ISO 2720) renders a card of reflectance pi K / C =
/// 0.157 at middle grey, where an sRGB camera's picture of a sunlit scene
/// (evaluative metering, its rendering curve) puts a sunlit 18 % card near L*
/// 60 (sRGB ~150), about 0.85 EV over it; the same offset keeps the frame's
/// day brightness near where the browser game's exposure curve had it at noon.
pub const EV100_COMPENSATION: f64 = 0.85;

/// `EV100_COMPENSATION` under the camera look (eo-look `tone::camera`,
/// `--no-camera-look` keeps 0.85): 0. The camera look carries the ISO 12232
/// SOS placement itself (the meter's grey at scene 0.18 and the SOS point at
/// 0.2215 shown at sRGB 118), so an incident reading renders a sunlit 18 %
/// card at sRGB ~114, as a correctly rated stills camera does; any further
/// offset is the scene meter's (a frame of dark water and deep sky opens up,
/// one of sand and sunlit cloud closes down), not a fixed bias.
pub const CAMERA_EV100_COMPENSATION: f64 = 0.0;

/// The incident offset in force (the camera look's or the filmic transform's).
pub fn ev100_compensation() -> f64 {
    if tone::camera::camera_look_on() { CAMERA_EV100_COMPENSATION } else { EV100_COMPENSATION }
}

/// The day exposure an incident-light meter gives (`--no-ev100`: the JS curve,
/// `day_exposure`): EV100 = log2(E S / C) of the horizontal illuminance `e_h`
/// (look units, lux through eo-look `phys::lux_per_unit`), the metered middle
/// grey at scene 0.18 + `EV100_COMPENSATION`. Returns (EV100, exposure).
pub fn ev100_day_exposure(e_h: f64) -> (f64, f64) {
    let ev = eo_look::phys::ev100_incident(e_h * eo_look::phys::lux_per_unit());
    (ev, eo_look::phys::exposure_at_ev100(ev, ev100_compensation()))
}

/// `target_exposure` with the day term from the incident meter, by `weight`
/// (eo-look `phys::weight`: the sun up), blended in log exposure into the JS
/// curve as the sun sets; the night solve takes over as before.
pub fn target_exposure_ev100(f: &LookFrame, w: &WeatherState, e_h: f64, weight: f64) -> f64 {
    let n = exposure_nightness(f.model.sun.altitude_deg);
    let js = day_exposure(f, w);
    // the meter reads the hour's clear-sky light; a weather's darkening is made up
    // `WEATHER_COMPENSATION` of the way, as `day_exposure` does (a rainy noon stays darker
    // than a clear one): the frame's illuminance over the weather's share of the clear's.
    let k = weather_light_ratio(f, w);
    let day_ev = ev100_day_exposure(e_h / k).1 * (1.0 / k).max(1.0).powf(WEATHER_COMPENSATION);
    let day = eo_look::math::geo_mix(js, day_ev, weight.clamp(0.0, 1.0));
    if n <= 0.0 {
        return day;
    }
    let solved = night_exposure(f, 0.0);
    day + (solved - day) * n
}

// ---- the scene meter (`--no-scene-meter` keeps `meter` above) ----
//
// A reflected-light meter on the drawn frame (ISO 2720:1974, K = 12.5): the
// GPU (eo-render look_meter.wgsl) bins the HDR frame's luminance, sampled at
// a quarter of its resolution, by stops about the incident meter's grey (the
// prior: `target_exposure_ev100`'s scene 0.18), each sample weighted by a
// centre-weighted averaging pattern. The exposure then puts the frame's
// weighted mean luminance at the meter's grey (an averaging reflected meter
// renders the mean at middle grey), within `SCENE_METER_RANGE_EV` of the
// incident prior, and comes down further only to keep the top
// `SCENE_METER_HIGHLIGHT_SHARE` of the frame under the display's shoulder
// (a camera's highlight-weighted evaluative metering). By night the night
// solve keeps the exposure (blended out by `nightness`, as `meter` is).

/// Histogram bins, their width (1/8 stop) and the lowest bin's lower edge,
/// in stops about the prior grey. Samples above the top bin (+5 stops, 32
/// cards: the sun's disc and its glints, as `METER_CEILING` holds them) count
/// in the top bin, as a clipped highlight and not as the sun.
pub const SCENE_METER_BINS: usize = 128;
pub const SCENE_METER_BINS_PER_EV: f64 = 8.0;
pub const SCENE_METER_LO_EV: f64 = -11.0;

/// The reflected meter may move the exposure this far from the incident
/// prior (stops). A scene of mean reflectance rho reads log2(0.157 / rho)
/// stops off an incident meter (ISO 2720: pi K / C = 0.157); the broadband
/// albedos of sunlit natural surfaces run from open water at a high sun
/// (0.03-0.10) to old and fresh snow (0.40-0.95) (Oke, "Boundary Layer
/// Climates", 2nd ed., 1987, table 1.1), so a frame's mean of ~0.04-0.6
/// reads about +2 to -2 stops off the incident meter.
pub const SCENE_METER_RANGE_EV: f64 = 2.0;

/// The share of the weighted frame held under the shoulder (the top 2 %:
/// lit cloud, foam, sunlit white walls; the sun's disc and glints above it
/// are let clip).
pub const SCENE_METER_HIGHLIGHT_SHARE: f64 = 0.02;

/// One reading: the weighted histogram and the prior grey it was binned about.
#[derive(Clone, Debug)]
pub struct SceneMeterReading {
    pub hist: Vec<u32>,
    /// the prior exposure the histogram's stops are about (grey = 0.18 x 0.6 / prior).
    pub prior: f64,
    /// the renderer's frame the histogram was taken from.
    pub frame: u32,
}

/// The display's shoulder as a scene value at the meter's convention (0.18 =
/// the metered grey): where the neutral tone curve's log-log slope falls to
/// half of its slope at middle grey (the display transform in force).
pub fn display_shoulder() -> f64 {
    let curve = |x: f64| luminance(tone::display_active([x, x, x], 0.6, [0.5, 0.5]).map(eo_look::math::srgb_to_linear)).max(1e-9);
    let slope = |x: f64| (curve(x * 1.05).ln() - curve(x / 1.05).ln()) / (2.0 * 1.05f64.ln());
    let s0 = slope(0.18);
    let mut x = 0.18;
    while x < 1e3 && slope(x) > 0.5 * s0 {
        x *= 1.02;
    }
    x
}

/// The exposure factor over the prior a reading asks for (1 with nothing
/// binned), before the night blend. `shoulder`: `display_shoulder()`.
///
/// With the colour track's metering (eo-look `features::colour().meter_highlights`,
/// `--no-meter-highlights` keeps the hold) the meter is an averaging
/// reflected-light meter alone: the frame's mean luminance at the meter's
/// grey, within `SCENE_METER_RANGE_EV` of the incident prior. ISO 2720
/// supplies the calibration constant (K = 12.5), not the averaging: a
/// whole-frame average is one meter type among those the standard covers,
/// chosen here because it has no free parameter. The highlight hold
/// (`SCENE_METER_HIGHLIGHT_SHARE` under the shoulder) had no published basis.
/// Measured on the acceptance views, the hold never bound (the top 2 % sat
/// about one stop over grey by day, three stops at Baker's sunset, all under
/// the shoulder), so removing it changes no capture beyond the noise floor.
pub fn scene_meter_factor(hist: &[u32], shoulder: f64) -> f64 {
    scene_meter_factor_with(hist, shoulder, !eo_look::features::colour().meter_highlights)
}

/// Whether the scene meter's pass should average the whole frame rather
/// than weight its centre (the meter uniform's `grey.y`, look_meter.wgsl):
/// the centre-weighted pattern (4x at the centre, a Gaussian of 0.25 frame
/// heights) had no published basis. Nothing reads this yet: the uniform is
/// written by eo-render look/scene_meter.rs (another track's file; the
/// hand-off writes `grey.y` from it), so the centre weighting is still live
/// whatever `--no-meter-highlights` says.
pub fn meter_averaging() -> bool {
    eo_look::features::colour().meter_highlights
}

/// `scene_meter_factor` with the highlight hold on or off.
pub fn scene_meter_factor_with(hist: &[u32], shoulder: f64, highlight_hold: bool) -> f64 {
    let total: f64 = hist.iter().map(|&w| w as f64).sum();
    if total <= 0.0 {
        return 1.0;
    }
    let centre = |b: usize| SCENE_METER_LO_EV + (b as f64 + 0.5) / SCENE_METER_BINS_PER_EV;
    // the weighted mean luminance over the prior grey
    let mean: f64 = hist.iter().enumerate().map(|(b, &w)| w as f64 * centre(b).exp2()).sum::<f64>() / total;
    let range = SCENE_METER_RANGE_EV.exp2();
    let mut k = (1.0 / mean.max(1e-9)).clamp(1.0 / range, range);
    if !highlight_hold {
        return k;
    }
    // the highlight hold: the level the top share starts at, under the shoulder
    let mut acc = 0.0;
    let mut top = centre(hist.len() - 1);
    for b in (0..hist.len()).rev() {
        acc += hist[b] as f64;
        if acc >= SCENE_METER_HIGHLIGHT_SHARE * total {
            top = centre(b);
            break;
        }
    }
    let cap = shoulder / (0.18 * top.exp2());
    if k > cap {
        k = cap.max(1.0 / range);
    }
    k
}

/// `scene_meter_factor` blended out by night (the night solve keeps the exposure).
pub fn scene_meter(sun_alt_deg: f64, hist: &[u32], shoulder: f64) -> f64 {
    let n = nightness(sun_alt_deg);
    if n >= 1.0 {
        return 1.0;
    }
    scene_meter_factor(hist, shoulder).powf(1.0 - n)
}

/// (`--auto-exposure-v2`) percentile trim window: drop bottom 10 % and top 5 % bins.
pub const SCENE_METER_V2_LO_SHARE: f64 = 0.10;
pub const SCENE_METER_V2_HI_SHARE: f64 = 0.95;
/// (`--auto-exposure-v2`) smooth EV clamp limit `[-2.5, +2.5]` stops about incident prior.
pub const SCENE_METER_V2_RANGE_EV: f64 = 2.5;
/// (`--auto-exposure-v2`) gentle atmospheric under-key (EV) inside tunnel bores so interior walls
/// stay rich and sunlit exit portals preserve highlight detail.
pub const SCENE_METER_V2_BORE_KEY_EV: f64 = -0.35;

fn soft_clamp_ev(ev: f64, limit: f64) -> f64 {
    let knee = limit * 0.8;
    let a = ev.abs();
    if a <= knee {
        ev
    } else {
        let room = (limit - knee).max(1e-6);
        ev.signum() * (knee + room * ((a - knee) / room).tanh())
    }
}

fn soft_clamp_asym_ev(ev: f64, lo_ev: f64, hi_ev: f64) -> f64 {
    if ev >= 0.0 {
        let lim = hi_ev.max(0.0);
        if lim <= 1e-6 { 0.0 } else { soft_clamp_ev(ev, lim) }
    } else {
        let lim = (-lo_ev).max(0.0);
        if lim <= 1e-6 { 0.0 } else { -soft_clamp_ev(-ev, lim) }
    }
}

fn scene_meter_mean_ev_v2(hist: &[u32]) -> Option<f64> {
    let total: f64 = hist.iter().map(|&w| w as f64).sum();
    if total <= 0.0 {
        return None;
    }
    let lo = SCENE_METER_V2_LO_SHARE * total;
    let hi = SCENE_METER_V2_HI_SHARE * total;
    let centre = |b: usize| SCENE_METER_LO_EV + (b as f64 + 0.5) / SCENE_METER_BINS_PER_EV;
    let mut acc = 0.0;
    let mut ev_sum = 0.0;
    let mut w_sum = 0.0;
    for (b, &w_u32) in hist.iter().enumerate() {
        let w = w_u32 as f64;
        if w <= 0.0 {
            continue;
        }
        let next = acc + w;
        let in_win = (next.min(hi) - acc.max(lo)).max(0.0);
        if in_win > 0.0 {
            ev_sum += in_win * centre(b);
            w_sum += in_win;
        }
        acc = next;
    }
    if w_sum > 0.0 { Some(ev_sum / w_sum) } else { None }
}

/// (`--auto-exposure-v2`) Percentile-trimmed log-average meter over `[10%, 95%]`
/// of weighted histogram mass (drops bottom 10 % shadow voids and top 5 % sun glints/sky),
/// smoothly clamped to `[-2.5, +2.5]` EV about the incident prior.
pub fn scene_meter_factor_v2(hist: &[u32]) -> f64 {
    let Some(mean_ev) = scene_meter_mean_ev_v2(hist) else {
        return 1.0;
    };
    soft_clamp_ev(-mean_ev, SCENE_METER_V2_RANGE_EV).exp2()
}

/// (`--auto-exposure-v2`) `scene_meter_factor_v2` blended out by night.
pub fn scene_meter_v2(sun_alt_deg: f64, hist: &[u32]) -> f64 {
    let n = nightness(sun_alt_deg);
    if n >= 1.0 {
        return 1.0;
    }
    scene_meter_factor_v2(hist).powf(1.0 - n)
}

/// (`--auto-exposure-v2`) Histogram-driven exposure factor inside a tunnel bore.
///
/// Expands the positive/negative EV clamp bounds smoothly with `bore_t` (`0..1` over
/// `BORE_ADAPT_M`) up to the open-loop bore gain `bore_full_ev` while preserving full
/// stop-down headroom when bright threshold walls or a sunlit exit portal fill the view.
/// At `bore_t == 0` this equals `scene_meter_v2(sun_alt_deg, hist)`.
pub fn scene_meter_bore_v2(sun_alt_deg: f64, hist: &[u32], bore_t: f64, bore_full_ev: f64) -> f64 {
    let t = bore_t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return scene_meter_v2(sun_alt_deg, hist);
    }
    let Some(mean_ev) = scene_meter_mean_ev_v2(hist) else {
        return 1.0;
    };
    let n = nightness(sun_alt_deg);
    let active = 1.0 - n * (1.0 - t);
    if active <= 0.0 {
        return 1.0;
    }
    let hi_ev = SCENE_METER_V2_RANGE_EV + (bore_full_ev.max(SCENE_METER_V2_RANGE_EV) - SCENE_METER_V2_RANGE_EV) * t;
    let lo_ev = -(SCENE_METER_V2_RANGE_EV + ((-bore_full_ev).max(SCENE_METER_V2_RANGE_EV) - SCENE_METER_V2_RANGE_EV) * t);
    let target_ev = -mean_ev + SCENE_METER_V2_BORE_KEY_EV * t;
    (soft_clamp_asym_ev(target_ev, lo_ev, hi_ev) * active).exp2()
}

/// Dispatch `scene_meter_v2` when `v2` is true, else legacy `scene_meter`.
pub fn scene_meter_with_v2(sun_alt_deg: f64, hist: &[u32], shoulder: f64, v2: bool) -> f64 {
    if v2 { scene_meter_v2(sun_alt_deg, hist) } else { scene_meter(sun_alt_deg, hist, shoulder) }
}

#[cfg(test)]
mod scene_meter_tests {
    use super::*;

    fn hist_of(samples: &[(f64, u32)]) -> Vec<u32> {
        let mut h = vec![0u32; SCENE_METER_BINS];
        for &(ev, w) in samples {
            let b = ((ev - SCENE_METER_LO_EV) * SCENE_METER_BINS_PER_EV).floor().clamp(0.0, (SCENE_METER_BINS - 1) as f64) as usize;
            h[b] += w;
        }
        h
    }

    #[test]
    fn a_grey_card_frame_keeps_the_prior() {
        let k = scene_meter_factor_with(&hist_of(&[(0.0, 1000)]), 2.0, true);
        assert!((k.log2()).abs() < 0.1, "{k}");
    }

    #[test]
    fn dark_water_opens_up_and_sand_closes_down_within_the_range() {
        // a frame of open water, 2.5 stops under the card: the meter opens up, to the bound
        let k = scene_meter_factor_with(&hist_of(&[(-2.5, 1000)]), 100.0, true);
        assert!((k.log2() - SCENE_METER_RANGE_EV).abs() < 0.05, "{k}");
        // a frame of bright sand 1.5 stops over the card: down by about 1.5
        let k = scene_meter_factor_with(&hist_of(&[(1.5, 1000)]), 100.0, true);
        assert!((k.log2() + 1.5).abs() < 0.1, "{k}");
    }

    #[test]
    fn the_highlights_hold_the_exposure_under_the_shoulder() {
        // a dark frame with 5 % lit cloud 2 stops over the card: the mean asks to open up,
        // the cloud keeps it where the cloud sits at the shoulder
        let h = hist_of(&[(-2.0, 950), (2.0, 50)]);
        let shoulder = 0.18 * 4.0 * 1.5;
        let k = scene_meter_factor_with(&h, shoulder, true);
        assert!((k - 1.5).abs() < 0.1, "{k}");
    }

    #[test]
    fn the_averaging_meter_puts_the_mean_at_grey_whatever_the_highlights() {
        // the same frame: the mean (0.95 x 2^-2 + 0.05 x 2^2 = 0.4375 of the grey) asks for
        // log2(1 / 0.4375) = 1.19 stops, and the lit cloud does not hold it back
        let h = hist_of(&[(-2.0, 950), (2.0, 50)]);
        let k = scene_meter_factor_with(&h, 0.18 * 4.0 * 1.5, false);
        assert!((k.log2() - 1.19).abs() < 0.08, "{}", k.log2());
    }

    #[test]
    fn night_leaves_the_exposure_to_the_night_solve() {
        assert_eq!(scene_meter(-10.0, &hist_of(&[(-3.0, 100)]), 2.0), 1.0);
        assert_eq!(scene_meter_v2(-10.0, &hist_of(&[(-3.0, 100)])), 1.0);
    }

    #[test]
    fn auto_exposure_v2_trims_glints_and_voids_with_smooth_ev_clamps() {
        // 8 % deep black void (-8 EV), 88 % neutral grey (0 EV), 4 % bright sun glint (+4.5 EV):
        // trimming bottom 10 % and top 5 % leaves pure 0 EV -> exposure factor stays near 1.0!
        let h = hist_of(&[(-8.0, 80), (0.0, 880), (4.5, 40)]);
        let k_v2 = scene_meter_factor_v2(&h);
        assert!(k_v2.log2().abs() < 0.12, "trimmed log-average ignores outliers: {} EV", k_v2.log2());
        // Legacy arithmetic mean would have been pulled heavily dark by the 4 % +4.5 EV glint.
        let k_old = scene_meter_factor_with(&h, 100.0, false);
        assert!(k_old.log2() < -0.7, "legacy arithmetic mean drops on glint: {} EV", k_old.log2());

        // Smooth [-2.5, +2.5] EV clamps: linear within +-2 EV, C1 saturating inside +-2.5 EV.
        let dark = scene_meter_factor_v2(&hist_of(&[(-6.0, 1000)]));
        let bright = scene_meter_factor_v2(&hist_of(&[(4.5, 1000)]));
        assert!(dark.log2() > 2.2 && dark.log2() <= SCENE_METER_V2_RANGE_EV, "dark clamp: {}", dark.log2());
        assert!(bright.log2() < -2.2 && bright.log2() >= -SCENE_METER_V2_RANGE_EV, "bright clamp: {}", bright.log2());
        let mid_lift = scene_meter_factor_v2(&hist_of(&[(-1.5, 1000)]));
        assert!((mid_lift.log2() - 1.5).abs() < 0.1, "mid lift linear: {}", mid_lift.log2());
    }

    #[test]
    fn auto_exposure_v2_adaptation_is_asymmetric_with_deadband() {
        // Within 0.03 EV deadband: holds steady with zero micro-pumping.
        let mut a = Adaptation::default();
        let e0 = a.step_v2(1.0, 12.0, 1.0 / 60.0, true);
        assert_eq!(e0, 1.0);
        let tiny_up = a.step_v2(2f64.powf(0.02), 12.0, 0.5, false);
        assert_eq!(tiny_up, 1.0, "inside +0.03 EV deadband must hold steady");
        let tiny_dn = a.step_v2(2f64.powf(-0.025), 12.0, 0.5, false);
        assert_eq!(tiny_dn, 1.0, "inside -0.03 EV deadband must hold steady");

        // Asymmetric rates over 0.3 s: falling (bright-ward, tau=0.3s) covers much more EV than rising (dark-ward, tau=0.9s).
        let mut fall = Adaptation::default();
        fall.step_v2(1.0, 12.0, 0.016, true);
        let after_fall = fall.step_v2(0.25, 12.0, 0.3, false); // -2 EV target
        let mut rise = Adaptation::default();
        rise.step_v2(1.0, 12.0, 0.016, true);
        let after_rise = rise.step_v2(4.0, 12.0, 0.3, false); // +2 EV target
        assert!(after_fall.log2().abs() > after_rise.log2().abs() * 1.8, "fall ({}) must be faster than rise ({})", after_fall.log2(), after_rise.log2());
        // Camera cut snaps immediately.
        let snapped = rise.step_v2(0.5, 12.0, 0.016, true);
        assert_eq!(snapped, 0.5);
    }

    #[test]
    fn auto_exposure_v2_bore_stops_down_on_portal_and_lifts_in_dark_bore() {
        // At portal entry (bore_t == 0): matches outdoor scene_meter_v2 exactly.
        let h_mid = hist_of(&[(-1.2, 1000)]);
        assert_eq!(scene_meter_bore_v2(45.0, &h_mid, 0.0, 5.5), scene_meter_v2(45.0, &h_mid));

        // Sunlit tunnel portal view (bright threshold walls + sunlit exit portal, mean ~ -1.2 EV):
        // stops far down from open-loop +5.5 EV boost so walls stay detailed & portal doesn't blow out.
        let portal = scene_meter_bore_v2(45.0, &hist_of(&[(-2.0, 500), (-0.4, 420), (2.5, 80)]), 1.0, 5.5);
        assert!(portal.log2() > 0.2 && portal.log2() < 2.0, "portal view must not blow out: {} EV", portal.log2());

        // Bright glare at portal (mean +1.5 EV): preserves stop-down headroom below 1.0.
        let glare = scene_meter_bore_v2(45.0, &hist_of(&[(1.5, 1000)]), 1.0, 5.5);
        assert!(glare.log2() < -1.2 && glare.log2() >= -SCENE_METER_V2_RANGE_EV, "portal glare stop-down: {} EV", glare.log2());

        // Deep dark tunnel bore (mean -7.0 EV, no daylight): lifts past +2.5 EV up toward bore_full_ev (+5.5 EV).
        let deep = scene_meter_bore_v2(45.0, &hist_of(&[(-7.0, 1000)]), 1.0, 5.5);
        assert!(deep.log2() > 4.2 && deep.log2() <= 5.5, "deep bore must lift cleanly up to bore_full_ev: {} EV", deep.log2());

        // Night lit tunnel bore (roadway +2.0 EV brighter than unlit night street): stops down smoothly.
        let night_bore = scene_meter_bore_v2(-20.0, &hist_of(&[(2.0, 1000)]), 1.0, -2.0);
        assert!(night_bore.log2() < -1.5 && night_bore.log2() >= -SCENE_METER_V2_RANGE_EV, "night lit bore stop-down: {} EV", night_bore.log2());
    }
}

#[cfg(test)]
mod photocell_tests {
    use super::*;

    #[test]
    fn the_twilight_light_passes_the_ams_anchors() {
        assert!((twilight_lux(0.0) - SUNSET_LUX).abs() < 1e-9);
        assert!((twilight_lux(-6.0) - CIVIL_TWILIGHT_END_LUX).abs() < 1e-9);
    }

    #[test]
    fn lamps_are_off_at_a_low_sun_and_on_by_the_end_of_civil_twilight() {
        // the sun 3 deg up (the Baker Beach photograph): no lamp lit
        assert_eq!(photocell_share(twilight_lux(3.0), false), 0.0);
        // the old ramp had 43 % lit there
        assert!(lamps_on(3.0) > 0.4);
        // all lit by -5 deg in the evening, still some lit at -3.5 deg in the morning
        assert_eq!(photocell_share(twilight_lux(-5.0), false), 1.0);
        let e = photocell_share(twilight_lux(-4.0), false);
        assert!(e > 0.2 && e < 0.9, "{e}");
        // hysteresis: at the same light more lamps are lit in the morning than in the evening
        let l = twilight_lux(-3.6);
        assert!(photocell_share(l, true) > photocell_share(l, false));
    }

    #[test]
    fn a_darker_weather_lights_the_lamps_earlier() {
        let clear = crate::weather::preset(crate::Kind::Clear);
        let rain = crate::weather::preset(crate::Kind::Rain);
        // find the hour the sun stands ~2 deg down in the evening
        let mut h = 18.0;
        while LookFrame::new(h).model.sun.altitude_deg > -2.0 {
            h += 0.01;
        }
        let f = LookFrame::new(h);
        assert!(lamps_on_photocell(&f, &rain) >= lamps_on_photocell(&f, &clear));
    }
}

// ---------------------------------------------------------------------------
// (`--night-light`, the night-light track; off by default in every tier and in
// the play look) Night practicals: the unlit fill at the city's own skyglow and
// spill, the lamps' pools, glare and low beams shaped in the shaders
// (eo-render `ShaderFeatures::night_light`, `SF_NIGHT_LIGHT`, `// sf:NIGHT_LIGHT+`).
//
// The fill. Under `--night-photometry` the rig's unlit fill stands for
// `night_photometry::NIGHT_UNLIT_PHYSICAL_LUX` (0.8 lux) at full night, chosen
// to carry, besides the sky's glow, the street canyon's inter-reflection of the
// lamps (RP-8's minimum between poles). That light now has its own records: each
// lamp's pool is a bounce light (`--lamp-bounce`, `lamp_bounce.rs`: walls, kerbs
// and car sides near a pool take it, the gaps between poles do not) and the
// cobra pools themselves overlap to RP-8's minimum on the road. Kept in a
// fill that reaches every face alike, it lit a white wall far from any lamp and
// every roof of the city as one blue-grey (card 6, view 6). With the switch the
// fill stands for what no light record carries: the sky's glow and the spill of
// windows, porches and signs the gather leaves out (`NIGHT_LIGHT_UNLIT_LUX`).
// The lamps keep their lux (`lamp_units_per_lux` reads the rig unscaled) and the
// exposure keeps its meter on the lit street (`night_photometry::meter_exposure`),
// so only the unlit city moves: down by `night_light_fill_scale`.

/// `--night-light` (`--no-night-light`): the last of the two on the command
/// line wins; off without either, unless the play look set it
/// (`set_night_light`). Read once.
pub fn night_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    match NIGHT_LIGHT_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *ON.get_or_init(|| night_light_from(&std::env::args().collect::<Vec<_>>())),
    }
}

/// (`set_night_light`) 0 while unset, 1 off, 2 on.
static NIGHT_LIGHT_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The play look's `--night-light` (on unless `--no-night-light` is last of
/// the two), set before the world loads; it wins over the command line's own
/// reading (eo-app `PlayGlobals::apply`).
pub fn set_night_light(on: bool) {
    NIGHT_LIGHT_SET.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// `night_light` over an argument list.
pub fn night_light_from(args: &[String]) -> bool {
    let mut on = false;
    for a in args {
        match a.as_str() {
            "--night-light" => on = true,
            "--no-night-light" => on = false,
            _ => {}
        }
    }
    on
}

/// (`--night-light`) The horizontal illuminance (lux, at the lamps' scale) the
/// rig's unlit fill stands for at full night: the glow of a Bortle 8-9 city sky,
/// 0.03-0.05 lux on the horizontal (Kyba et al. 2015, Sci. Rep. 5:8409), and the
/// spill of the windows, porch lights and signs the light gather does not carry
/// and the far lamps' light past the clusters on surfaces other than the
/// street (INFERRED: ~0.35 lux, half of RP-8's local-road minimum between poles,
/// 0.67 lux, as a lit block's stray light). The moon, when it is up, keys the
/// scene on top of it (`moon.rs`, 0.267 lux full at the zenith).
pub const NIGHT_LIGHT_UNLIT_LUX: f64 = 0.4;

/// (`--night-light`) The night fill's scale at a frame's `nightness` (the JS
/// night blend): `NIGHT_LIGHT_UNLIT_LUX` over the 0.8 lux the fill stands for
/// under `--night-photometry`, reached geometrically through dusk (1 by day).
pub fn night_light_fill_scale(nightness: f64) -> f64 {
    let n = nightness.clamp(0.0, 1.0);
    if n <= 0.0 {
        return 1.0;
    }
    (NIGHT_LIGHT_UNLIT_LUX / crate::night_photometry::NIGHT_UNLIT_PHYSICAL_LUX).powf(n)
}

/// (`--night-light`) Scales a frame's night fill (the hemisphere's sky and
/// ground lobes, the ambient and the environment's diffuse) by
/// `night_light_fill_scale`; the key (sun or moon) and the rim untouched.
/// Nothing by day or without the switch (`on`).
pub fn apply_night_light_fill(f: &mut LookFrame, nightness: f64, on: bool) {
    if !on {
        return;
    }
    let s = night_light_fill_scale(nightness);
    if s >= 1.0 {
        return;
    }
    f.hemi_sky = f.hemi_sky.map(|v| v * s);
    f.hemi_ground = f.hemi_ground.map(|v| v * s);
    f.ambient = f.ambient.map(|v| v * s);
    f.rig.environment_intensity *= s;
}

#[cfg(test)]
mod night_light_tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_asked_and_the_last_word_wins() {
        let a = |v: &[&str]| night_light_from(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && !a(&["--play-look"]));
        assert!(a(&["--night-light"]) && !a(&["--night-light", "--no-night-light"]) && a(&["--no-night-light", "--night-light"]));
        assert!(!night_light(), "the test binary's own arguments carry no switch");
    }

    #[test]
    fn the_fill_falls_to_the_unlit_lux_at_night_and_stays_by_day() {
        assert_eq!(night_light_fill_scale(0.0), 1.0);
        let full = night_light_fill_scale(1.0);
        assert!((full - NIGHT_LIGHT_UNLIT_LUX / crate::night_photometry::NIGHT_UNLIT_PHYSICAL_LUX).abs() < 1e-12);
        assert!(full < 1.0 && full > 0.25, "about a stop under the photometric night's fill: {full}");
        let mut last = 1.0;
        for i in 0..=20 {
            let s = night_light_fill_scale(i as f64 / 20.0);
            assert!(s <= last + 1e-12);
            last = s;
        }
        // a day frame is untouched, and the switch off leaves every frame as it was
        let day = LookFrame::new(12.0);
        let mut f = day;
        apply_night_light_fill(&mut f, 0.0, true);
        assert_eq!(f.hemi_sky, day.hemi_sky);
        let night = LookFrame::new(22.0);
        let mut g = night;
        apply_night_light_fill(&mut g, 1.0, false);
        assert_eq!(g.hemi_sky, night.hemi_sky);
        apply_night_light_fill(&mut g, 1.0, true);
        assert!(luminance(g.hemi_sky) < luminance(night.hemi_sky) && g.key == night.key);
    }

    #[test]
    fn deck_mean_beam_attenuates_overcast_and_preserves_broken_skies() {
        use crate::weather::{Kind, preset};
        // Fair / clear / marine / sun-rain skies (overcast <= 0.75) are bit-identical to mean_beam.
        for kind in [Kind::Clear, Kind::Marine, Kind::SunRain] {
            let w = preset(kind);
            for alt in [10.0, 30.0, 65.0] {
                assert_eq!(
                    deck_mean_beam(&w, alt),
                    mean_beam(&w),
                    "{kind:?} at {alt} deg must be unchanged"
                );
            }
        }
        // Overcast follows Beer-Lambert exp(-5.0 / sin(alt)): < 1% direct beam at noon,
        // monotonically decreasing at lower solar elevations.
        let ovc = preset(Kind::Overcast);
        let ovc_65 = deck_mean_beam(&ovc, 65.0);
        let ovc_45 = deck_mean_beam(&ovc, 45.0);
        let ovc_30 = deck_mean_beam(&ovc, 30.0);
        assert!(ovc_65 < 0.006 && ovc_65 > 0.002, "overcast noon Beer-Lambert beam: {ovc_65}");
        assert!(ovc_45 < ovc_65 && ovc_30 < ovc_45, "longer slant path attenuates more");
        assert!(ovc_65 < mean_beam(&ovc) * 0.05, "eliminates hard overcast direct sun");

        // All continuous overcast / precipitation decks attenuate below 1% and monotonically with thickness.
        let mut prev = 1.0;
        for kind in [Kind::Overcast, Kind::LightRain, Kind::Drizzle, Kind::Rain, Kind::HeavyRain, Kind::Storm] {
            let b = deck_mean_beam(&preset(kind), 65.0);
            assert!(b < 0.01 && b <= prev + 1e-12, "{kind:?} beam {b} vs prev {prev}");
            prev = b;
        }
        assert!(deck_mean_beam(&preset(Kind::Fog), 65.0) < 0.01);
    }
}
