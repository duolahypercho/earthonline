//! Weather as shared world state: the JS game's severity schedule and ground
//! water, ported, keyed on a world seed and the world clock so that every
//! client and the server derive the same weather without exchanging it.
//!
//! Sources (all under src/simulation/physics/weather/ unless named):
//! * `weather-schedule.js`: the severity chain clear 0 - fog 1 - drizzle 2 -
//!   heavy drizzle 3 - storm 4 (`WEATHER_RUNGS`: dwell ranges, next-rung
//!   weights), 30-75 s transitions with a smoothstep on the severity,
//!   `rateForSeverity` (0.5 mm/h drizzle, 1 mm/h heavy drizzle, 22 mm/h
//!   storm), `filmForSeverity` (fog 0.01 mm, Gallaway's exponent 0.59), the
//!   renderer bucket rule (`bucketForPhysical`), the mean wind anchors and the
//!   +-35 % gust;
//! * `weather-accumulation.js`: the ground film (rain in, 0.6 mm drain
//!   threshold with a 40 s time constant, fog condensation toward 0.01 mm over
//!   60 s, evaporation 0.25 mm per game hour of 120 s outside rain and fog),
//!   puddles (capacity 1.2 mm, 1800 s decay);
//! * src/citygen/main.js: `wetness = 1 - exp(-film / 0.08 mm)`;
//! * src/render/environment-ibl.js: the per-bucket look profiles (overcast,
//!   isotropy, brightness, beam transmission, desaturation, tint, urban glow,
//!   shadow scale), the cloud decks (`CLOUD_DECKS`), the visibility grade and
//!   the haze density; src/render/passes/lamp-haze.js: the lamp air-light gain.
//!
//! Departure from the JS (documented): the JS starts each client's schedule
//! at that client's own boot tick, so two players see different weather. Here
//! the schedule's clock is the shared world clock (`world_s`, seconds since
//! the world's epoch), which is what an online world needs; the arithmetic is
//! the JS's.

use crate::hash::hash01;

/// The renderer-facing kinds (`WEATHER_KINDS` in environment-ibl.js, without
/// snow, which the schedule never produces).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Clear,
    Fog,
    Overcast,
    Drizzle,
    /// Light steady rain (`--weather light-rain` / `little-rain`): ~1.8 mm/h,
    /// gentle breeze, damp streets and shallow gutter puddles.
    LightRain,
    /// Sunshower (`--weather sun-rain` / `sunshower`): ~3.5 mm/h falling under
    /// broken sunlit cumulus (`beam` 0.74, `continuous` 0.0) with bright sunlit
    /// rain streaks, glistening puddles and a faint antisolar rainbow under `--weather-fx`.
    SunRain,
    Rain,
    /// Torrential downpour (`--weather heavy-rain` / `big-rain` / `downpour`):
    /// ~16 mm/h, brisk 8.2 m/s wind, deeply pooled puddles, no lightning.
    HeavyRain,
    Storm,
    /// A street an hour after rain (`--weather damp`, cinematic look plan
    /// stage L3; not in the JS and never produced by the schedule): the
    /// ground film and puddles left behind, no rain falling, a clearing deck.
    Damp,
    /// San Francisco coastal marine layer (`--weather marine` / `marine-layer`):
    /// bright sunlit downtown and Bay skies paired with a low Pacific advection
    /// fog bank (`top ~130-240 m`) pouring through the Golden Gate Strait over
    /// Ocean Beach, Crissy Field, and Marin Headlands.
    Marine,
    /// Explicit winter snowfall preset (`--weather snow` / `snowfall`; never
    /// produced by the natural SF weather schedule): crisp cool winter overcast
    /// with gentle swirling 3D snowflakes (`SKY_SNOW`) and damp pavement.
    Snow,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Clear => "clear",
            Kind::Fog => "fog",
            Kind::Overcast => "overcast",
            Kind::Drizzle => "drizzle",
            Kind::LightRain => "light-rain",
            Kind::SunRain => "sun-rain",
            Kind::Rain => "rain",
            Kind::HeavyRain => "heavy-rain",
            Kind::Storm => "storm",
            Kind::Damp => "damp",
            Kind::Marine => "marine",
            Kind::Snow => "snow",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "clear" => Kind::Clear,
            "fog" => Kind::Fog,
            "overcast" => Kind::Overcast,
            "drizzle" => Kind::Drizzle,
            "light-rain" | "little-rain" => Kind::LightRain,
            "sun-rain" | "sunshower" => Kind::SunRain,
            "rain" | "medium-rain" => Kind::Rain,
            "heavy-rain" | "big-rain" | "downpour" => Kind::HeavyRain,
            "storm" => Kind::Storm,
            "damp" => Kind::Damp,
            "marine" | "marine-layer" => Kind::Marine,
            "snow" | "snowfall" => Kind::Snow,
            _ => return None,
        })
    }
}

/// One bucket's look (environment-ibl.js `WEATHER_PROFILES`, `CLOUD_DECKS`,
/// the visibility grade, `HAZE_DENSITY`, lamp-haze.js `weatherGain`), plus
/// this port's marine-layer density (see `marine_fog`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    pub overcast: f64,
    pub isotropy: f64,
    /// Dome energy relative to clear.
    pub brightness: f64,
    /// Direct-beam transmission through the deck where it covers the sun.
    pub beam: f64,
    /// 1 for the continuous decks (drizzle, rain, storm).
    pub continuous: f64,
    pub desaturation: f64,
    pub tint: [f64; 3],
    pub urban_glow: f64,
    pub shadow_scale: f64,
    /// Cloud decks: coverage of the sky, opacity of a covered low / high pixel.
    pub deck_coverage: f64,
    pub deck_low: f64,
    pub deck_high: f64,
    /// Visibility grade: scale on the fog's near and far distances.
    pub vis_near: f64,
    pub vis_far: f64,
    pub haze: f64,
    pub lamp_haze: f64,
    /// Marine-layer extinction inside the bank (1/m), 0 when there is none.
    pub marine: f64,
    /// The bucket's air (`weatherProfile`): turbidity, Mie coefficient, Mie g.
    pub atmos: [f64; 3],
}

/// The JS per-bucket air (environment-ibl.js): clear 2.4 / .005 / .8, fog
/// 9.5 / .021 / .72, overcast 4.0 / .009 / .74, drizzle 6.0 / .013 / .78, rain
/// 7.5 / .016 / .76, storm 9.0 / .02 / .7.
pub fn atmos(kind: Kind) -> [f64; 3] {
    match kind {
        Kind::Clear => [2.4, 0.005, 0.8],
        Kind::Fog => [9.5, 0.021, 0.72],
        Kind::Overcast => [4.0, 0.009, 0.74],
        Kind::Drizzle => [6.0, 0.013, 0.78],
        Kind::LightRain => [5.4, 0.0115, 0.78],
        Kind::SunRain => [3.6, 0.0085, 0.79],
        Kind::Rain => [7.5, 0.016, 0.76],
        Kind::HeavyRain => [8.4, 0.0185, 0.73],
        Kind::Storm => [9.0, 0.02, 0.7],
        // (`--weather damp`) air washed by the rain but still humid: between
        // clear and overcast (INFERRED, no JS bucket).
        Kind::Damp => DAMP_ATMOS,
        // (`--weather marine`) clean coastal air with mild maritime aerosol above the bank.
        Kind::Marine => MARINE_ATMOS,
        // (`--weather snow`) crisp winter snowfall air with moderate ice-crystal haze.
        Kind::Snow => SNOW_ATMOS,
    }
}

/// The weather's atmosphere profile for eo-look's sky model: the shipped
/// look's clear air (coastal-heat turbidity 3.2, Rayleigh 1.2, Mie 0.0065)
/// moved by the bucket's departure from clear air, and the bucket's
/// overcast, isotropy, desaturation, brightness, tint and urban glow.
pub fn sky_profile(p: &Profile) -> eo_look::sky::Profile {
    let base = eo_look::sky::Profile::clear_with_look(&eo_look::look::LOOK);
    let c = atmos(Kind::Clear);
    eo_look::sky::Profile {
        turbidity: base.turbidity + (p.atmos[0] - c[0]),
        mie_coefficient: base.mie_coefficient + (p.atmos[1] - c[1]),
        mie_directional_g: base.mie_directional_g + (p.atmos[2] - c[2]),
        overcast: p.overcast,
        isotropy: p.isotropy,
        desaturation: p.desaturation,
        brightness: p.brightness,
        tint: p.tint,
        urban_glow: p.urban_glow,
        ..base
    }
}

const fn p(
    overcast: f64,
    isotropy: f64,
    brightness: f64,
    beam: f64,
    continuous: f64,
    desaturation: f64,
    tint: [f64; 3],
    urban_glow: f64,
    shadow_scale: f64,
    deck: [f64; 3],
    vis: [f64; 2],
    haze: f64,
    lamp_haze: f64,
    marine: f64,
    atmos: [f64; 3],
) -> Profile {
    Profile {
        overcast,
        isotropy,
        brightness,
        beam,
        continuous,
        desaturation,
        tint,
        urban_glow,
        shadow_scale,
        deck_coverage: deck[0],
        deck_low: deck[1],
        deck_high: deck[2],
        vis_near: vis[0],
        vis_far: vis[1],
        haze,
        lamp_haze,
        marine,
        atmos,
    }
}

/// Marine-layer extinction in fog: Koschmieder, sigma = 3.912 / V, at a
/// meteorological visibility V = 900 m (WMO: fog is visibility under 1 km;
/// the JS fog bucket's visibility grade .40/.55 puts its far fog at about
/// 900-1400 m).
pub const MARINE_FOG_SIGMA: f64 = 3.912 / 900.0;

pub const CLEAR: Profile = p(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, [1.0, 1.0, 1.0], 0.6, 1.0, [0.14, 0.97, 0.04], [1.0, 1.18], 0.10, 1.0, 0.0, [2.4, 0.005, 0.8]);
pub const FOG: Profile = p(0.9, 0.7, 0.62, 0.25, 0.0, 0.7, [0.98, 1.0, 1.02], 0.85, 1.0, [0.92, 0.98, 0.35], [0.40, 0.55], 0.52, 2.0, MARINE_FOG_SIGMA, [9.5, 0.021, 0.72]);
pub const OVERCAST: Profile = p(0.92, 0.9, 0.84, 0.18, 0.0, 0.78, [0.99, 1.0, 1.015], 0.9, 1.0, [0.88, 0.2, 0.90], [1.0, 1.18], 0.20, 1.15, 0.0, [4.0, 0.009, 0.74]);
pub const DRIZZLE: Profile = p(0.85, 0.35, 0.38, 0.12, 1.0, 0.82, [0.99, 1.0, 1.02], 1.0, 1.0, [0.85, 0.97, 0.42], [0.50, 0.66], 0.34, 1.6, MARINE_FOG_SIGMA * 0.35, [6.0, 0.013, 0.78]);
pub const LIGHT_RAIN: Profile = p(0.80, 0.40, 0.48, 0.16, 1.0, 0.72, [0.99, 1.0, 1.015], 1.0, 0.92, [0.84, 0.96, 0.44], [0.62, 0.78], 0.30, 1.45, MARINE_FOG_SIGMA * 0.25, [5.4, 0.0115, 0.78]);
pub const SUN_RAIN: Profile = p(0.32, 0.22, 0.88, 0.74, 0.0, 0.20, [1.02, 1.00, 0.96], 0.75, 0.92, [0.56, 0.95, 0.38], [0.76, 0.94], 0.24, 1.25, 0.0, [3.6, 0.0085, 0.79]);
pub const RAIN: Profile = p(0.95, 0.5, 0.26, 0.07, 1.0, 0.86, [0.985, 1.0, 1.02], 1.1, 0.8, [0.95, 0.98, 0.5], [0.42, 0.56], 0.40, 1.4, MARINE_FOG_SIGMA * 0.2, [7.5, 0.016, 0.76]);
pub const HEAVY_RAIN: Profile = p(0.98, 0.58, 0.18, 0.04, 1.0, 0.88, [0.97, 1.0, 1.02], 1.15, 0.65, [0.97, 0.99, 0.56], [0.36, 0.49], 0.46, 1.32, MARINE_FOG_SIGMA * 0.18, [8.4, 0.0185, 0.73]);
pub const STORM: Profile = p(1.0, 0.65, 0.13, 0.03, 1.0, 0.8, [0.95, 1.0, 0.965], 1.2, 0.55, [0.98, 0.99, 0.6], [0.32, 0.45], 0.50, 1.25, MARINE_FOG_SIGMA * 0.15, [9.0, 0.02, 0.7]);

/// (`--weather damp`, stage L3) The bucket's air: turbidity, Mie, Mie g.
pub const DAMP_ATMOS: [f64; 3] = [3.2, 0.008, 0.78];
/// (`--weather damp`, stage L3) The overcast left after rain, thinning: a
/// low deck (coverage 0.9, lit from below by the city at night more faintly
/// than overcast's: urban glow 0.55), a high sheet thinner than overcast's, a little mist
/// (visibility 0.8 / 0.95 of clear's, lamp haze between overcast's and
/// drizzle's), no continuous deck and no marine layer. INFERRED from the JS
/// buckets around it (OVERCAST, DRIZZLE); no JS profile exists.
pub const DAMP: Profile = p(0.8, 0.7, 0.8, 0.4, 0.0, 0.55, [0.99, 1.0, 1.01], 0.55, 1.0, [0.9, 0.7, 0.6], [0.8, 0.95], 0.22, 1.3, 0.0, DAMP_ATMOS);

/// (`--weather marine`) Clear coastal air over downtown and the Bay with slightly elevated maritime aerosol.
pub const MARINE_ATMOS: [f64; 3] = [2.9, 0.007, 0.79];
/// (`--weather marine`) San Francisco coastal marine-layer advection preset:
/// bright sunny sky above (`overcast 0.08`, `beam 0.96`, `vis 1.0/1.18` so
/// `veil_on` stays off over downtown/Bay) paired with a dense coastal Pacific /
/// Golden Gate fog bank (`marine = 0.92 * MARINE_FOG_SIGMA`) shaped spatially
/// by the 2D Golden Gate advection field.
pub const MARINE: Profile = p(
    0.08,
    0.12,
    0.98,
    0.96,
    0.0,
    0.06,
    [1.0, 1.0, 1.0],
    0.72,
    1.0,
    [0.16, 0.97, 0.06],
    [1.0, 1.18],
    0.16,
    1.55,
    MARINE_FOG_SIGMA * 0.92,
    MARINE_ATMOS,
);

/// (`--weather snow`) Explicit winter snowfall atmosphere (turbidity, Mie, Mie g).
pub const SNOW_ATMOS: [f64; 3] = [5.2, 0.011, 0.74];
/// (`--weather snow`) Explicit winter snowfall preset (never produced by the natural SF schedule):
/// crisp cool overcast sky, soft visibility falloff, and gentle lamp-lit snow haze.
pub const SNOW: Profile = p(
    0.86,
    0.72,
    0.72,
    0.16,
    1.0,
    0.76,
    [0.97, 0.99, 1.03],
    0.95,
    0.85,
    [0.88, 0.94, 0.45],
    [0.54, 0.70],
    0.34,
    1.45,
    0.0,
    SNOW_ATMOS,
);

pub fn profile(kind: Kind) -> Profile {
    match kind {
        Kind::Damp => DAMP,
        Kind::Marine => MARINE,
        Kind::Snow => SNOW,
        Kind::Clear => CLEAR,
        Kind::Fog => FOG,
        Kind::Overcast => OVERCAST,
        Kind::Drizzle => DRIZZLE,
        Kind::LightRain => LIGHT_RAIN,
        Kind::SunRain => SUN_RAIN,
        Kind::Rain => RAIN,
        Kind::HeavyRain => HEAVY_RAIN,
        Kind::Storm => STORM,
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Two profiles blended (environment-ibl.js `blendWeatherProfiles`: linear,
/// the beam transmission in log space).
pub fn blend(a: &Profile, b: &Profile, t: f64) -> Profile {
    let t = t.clamp(0.0, 1.0);
    let l = |x: f64, y: f64| lerp(x, y, t);
    Profile {
        overcast: l(a.overcast, b.overcast),
        isotropy: l(a.isotropy, b.isotropy),
        brightness: l(a.brightness, b.brightness),
        beam: (a.beam.max(1e-6).ln() * (1.0 - t) + b.beam.max(1e-6).ln() * t).exp(),
        continuous: l(a.continuous, b.continuous),
        desaturation: l(a.desaturation, b.desaturation),
        tint: [l(a.tint[0], b.tint[0]), l(a.tint[1], b.tint[1]), l(a.tint[2], b.tint[2])],
        urban_glow: l(a.urban_glow, b.urban_glow),
        shadow_scale: l(a.shadow_scale, b.shadow_scale),
        deck_coverage: l(a.deck_coverage, b.deck_coverage),
        deck_low: l(a.deck_low, b.deck_low),
        deck_high: l(a.deck_high, b.deck_high),
        vis_near: l(a.vis_near, b.vis_near),
        vis_far: l(a.vis_far, b.vis_far),
        haze: l(a.haze, b.haze),
        lamp_haze: l(a.lamp_haze, b.lamp_haze),
        marine: l(a.marine, b.marine),
        atmos: [l(a.atmos[0], b.atmos[0]), l(a.atmos[1], b.atmos[1]), l(a.atmos[2], b.atmos[2])],
    }
}

// ---- the schedule (weather-schedule.js) ---------------------------------

struct Rung {
    severity: f64,
    dwell: [f64; 2],
    next: &'static [(usize, f64)],
}

const RUNGS: [Rung; 5] = [
    Rung { severity: 0.0, dwell: [300.0, 960.0], next: &[(1, 1.0)] },
    Rung { severity: 1.0, dwell: [150.0, 480.0], next: &[(0, 0.7), (2, 0.3)] },
    Rung { severity: 2.0, dwell: [90.0, 300.0], next: &[(1, 0.78), (3, 0.22)] },
    Rung { severity: 3.0, dwell: [60.0, 150.0], next: &[(2, 0.85), (4, 0.15)] },
    Rung { severity: 4.0, dwell: [60.0, 180.0], next: &[(3, 1.0)] },
];
const TRANSITION_S: [f64; 2] = [30.0, 75.0];
const SALT_DWELL: u32 = 1;
const SALT_NEXT: u32 = 2;
const SALT_TRANSITION: u32 = 3;
const SALT_GUST_A: u32 = 4;
const SALT_GUST_B: u32 = 5;
const SALT_MIST: u32 = 6;
const GUST_SPREAD: f64 = 0.35;
const GUST_PERIOD_A_S: f64 = 11.3;
const GUST_PERIOD_B_S: f64 = 29.7;
pub const STORM_ONSET_RATE_MM_H: f64 = 10.0;
const WET_ONSET_SEVERITY: f64 = 0.5;
const FOG_FILM_MM: f64 = 0.01;
const DRIZZLE_FILM_MM: f64 = 0.0508;
const DRIZZLE_RATE_MM_H: f64 = 0.5;
const HEAVY_DRIZZLE_RATE_MM_H: f64 = 1.0;
const STORM_RATE_MM_H: f64 = 22.0;
const FILM_RATE_EXPONENT: f64 = 0.59;
const WIND_X: [f64; 5] = [0.0, 0.5, 2.0, 4.4, 11.5];
const WIND_Z: [f64; 5] = [0.0, 0.2, 0.5, 1.1, 4.2];

fn smooth01(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

fn anchor_lerp(v: &[f64; 5], s: f64) -> f64 {
    let low = (s.floor() as usize).min(3);
    lerp(v[low], v[low + 1], s - low as f64)
}

// ---- the mist's spells ----------------------------------------------------

/// The hours by how far one saw, statute miles, in the 382 dry hours with mist (BR) reported at San
/// Francisco airport (KSFO) from 2020-12-01 to 2025-12-01 (43,798 hourly METARs, Iowa
/// Environmental Mesonet).
const MIST_HOURS: [(f64, u32); 15] = [(0.5, 2), (0.75, 11), (1.0, 16), (1.25, 8), (1.5, 15), (1.75, 5), (2.0, 32), (2.5, 27), (3.0, 59), (4.0, 77), (5.0, 56), (6.0, 69), (8.0, 1), (9.0, 2), (10.0, 2)];

/// The thickest the mist is drawn (miles): the records' thickest tenth. Thicker hours would need the
/// sun dimmed by the mist overhead, which is not drawn.
const MIST_THICKEST_MI: f64 = 1.5;

/// A spell of mist lasts what a spell of the schedule's fog does on average, and turns into the next
/// as the weather does (the middles of those ranges).
const MIST_SPELL_S: f64 = (RUNGS[1].dwell[0] + RUNGS[1].dwell[1]) / 2.0;
const MIST_CHANGE_S: f64 = (TRANSITION_S[0] + TRANSITION_S[1]) / 2.0;

/// The visual range (km) a share `q` (0 to 1, thickest first) of those hours saw no farther than,
/// none thicker than the thickest tenth.
pub fn mist_range_of(q: f64) -> f64 {
    let hours: u32 = MIST_HOURS.iter().map(|h| h.1).sum();
    let at = ((q.clamp(0.0, 1.0) * f64::from(hours)) as u32).min(hours - 1);
    let mut before = 0;
    let found = MIST_HOURS.iter().find(|h| {
        before += h.1;
        at < before
    });
    found.map_or(MIST_HOURS[MIST_HOURS.len() - 1].0, |h| h.0).max(MIST_THICKEST_MI) * 1.609_344
}

/// The visual range (km) of mist weather at `world_s` for a world `seed`: each spell draws one from
/// the records, the first their median (a world starts typical). Pure, and the same for every client.
pub fn mist_spell_range_km(seed: u32, world_s: f64) -> f64 {
    let t = world_s.max(0.0);
    let spell = (t / MIST_SPELL_S).floor();
    let drawn = |i: f64| mist_range_of(if i < 1.0 { 0.5 } else { hash01(seed, i as u32, SALT_MIST) });
    let now = drawn(spell);
    if spell < 1.0 {
        return now;
    }
    let p = smooth01((t - spell * MIST_SPELL_S) / MIST_CHANGE_S);
    // by equal factors: the haze's amount then turns about as evenly
    (drawn(spell - 1.0).ln() * (1.0 - p) + now.ln() * p).exp()
}

/// `rateForSeverity`, mm/h.
pub fn rate_for_severity(s: f64) -> f64 {
    let s = s.clamp(0.0, 4.0);
    if s <= 1.0 {
        return 0.0;
    }
    if s > 3.0 {
        return HEAVY_DRIZZLE_RATE_MM_H + (s.min(4.0) - 3.0) * (STORM_RATE_MM_H - HEAVY_DRIZZLE_RATE_MM_H);
    }
    let above = s - 1.0;
    let r = if above <= 1.0 { above * DRIZZLE_RATE_MM_H } else { DRIZZLE_RATE_MM_H + (above - 1.0) * (HEAVY_DRIZZLE_RATE_MM_H - DRIZZLE_RATE_MM_H) };
    if r < 1e-6 { 0.0 } else { r }
}

/// `filmForSeverity`, mm (the schedule's authored anchor film).
pub fn film_for_severity(s: f64) -> f64 {
    if s < WET_ONSET_SEVERITY {
        return 0.0;
    }
    if s <= 1.0 {
        return FOG_FILM_MM;
    }
    let rate = rate_for_severity(s);
    FOG_FILM_MM + (DRIZZLE_FILM_MM - FOG_FILM_MM) * (rate / DRIZZLE_RATE_MM_H).powf(FILM_RATE_EXPONENT)
}

/// `bucketForPhysical`.
pub fn bucket(film_mm: f64, rate_mm_h: f64) -> Kind {
    if rate_mm_h >= STORM_ONSET_RATE_MM_H {
        Kind::Storm
    } else if rate_mm_h > HEAVY_DRIZZLE_RATE_MM_H {
        Kind::Rain
    } else if rate_mm_h > 0.0 {
        Kind::Drizzle
    } else if film_mm > 0.0 {
        Kind::Fog
    } else {
        Kind::Clear
    }
}

#[derive(Clone, Copy, Debug)]
struct Front {
    index: u32,
    rung: usize,
    next: usize,
    dwell: f64,
    transition: f64,
}

fn front_plan(seed: u32, index: u32, rung: usize) -> Front {
    let r = &RUNGS[rung];
    let dwell = lerp(r.dwell[0], r.dwell[1], hash01(seed, index, SALT_DWELL));
    let total: f64 = r.next.iter().map(|o| o.1).sum();
    let mut cursor = hash01(seed, index, SALT_NEXT) * total;
    let mut next = r.next[r.next.len() - 1].0;
    for o in r.next {
        cursor -= o.1;
        if cursor <= 0.0 {
            next = o.0;
            break;
        }
    }
    let transition = lerp(TRANSITION_S[0], TRANSITION_S[1], hash01(seed, index, SALT_TRANSITION));
    Front { index, rung, next, dwell, transition }
}

/// One sample of the schedule (`sampleAtTick` at `elapsed` seconds).
#[derive(Clone, Copy, Debug)]
pub struct ScheduleSample {
    pub severity: f64,
    pub front: u32,
    pub progress: f64,
    pub gust_factor: f64,
}

/// The schedule as a pure function of (seed, start rung, seconds since the
/// world's epoch). Fronts are walked from the epoch, as the JS walks them
/// from its base tick; a cursor caches the walk for monotonic queries.
#[derive(Clone, Debug)]
pub struct Schedule {
    pub seed: u32,
    pub start_rung: usize,
    cursor: Front,
    cursor_start: f64,
    /// `sustained_integral` at `cursor_start`: the fronts before the cursor's,
    /// summed from the epoch in order (so the same on every machine).
    cursor_integral: [f64; 3],
    gust_phase: [f64; 2],
}

/// What the schedule's sustained terms are at a severity: the mean wind
/// (m/s, x and z: `wind_for` without the gust) and the severity's excess
/// over the heavy-drizzle rung (`max(s - 3, 0)`, which scales the storm's
/// cloud drift, clouds.rs `raw_decks`). Each is linear in the severity
/// between whole rungs.
fn sustained(s: f64) -> [f64; 3] {
    let s = s.clamp(0.0, 4.0);
    [anchor_lerp(&WIND_X, s), anchor_lerp(&WIND_Z, s), (s - 3.0).max(0.0)]
}

/// The integral of `sustained` over the first `into` seconds of a front:
/// exact, since a front moves between neighbouring rungs (where `sustained`
/// is linear in the severity) along a smoothstep, whose integral is
/// `p^3 - p^4 / 2` (so 1/2 over the whole transition).
fn front_integral(f: &Front, into: f64) -> [f64; 3] {
    let a = sustained(RUNGS[f.rung].severity);
    let b = sustained(RUNGS[f.next].severity);
    let into = into.max(0.0);
    if into <= f.dwell {
        return a.map(|v| v * into);
    }
    let p = ((into - f.dwell) / f.transition).min(1.0);
    let sp = p * p * p - 0.5 * p * p * p * p;
    [0, 1, 2].map(|i| a[i] * f.dwell + f.transition * (a[i] * p + (b[i] - a[i]) * sp))
}

impl Schedule {
    pub fn new(seed: u32, start_rung: usize) -> Self {
        let start_rung = start_rung.min(4);
        let tau = std::f64::consts::TAU;
        Self {
            seed,
            start_rung,
            cursor: front_plan(seed, 0, start_rung),
            cursor_start: 0.0,
            cursor_integral: [0.0; 3],
            gust_phase: [hash01(seed, 0, SALT_GUST_A) * tau, hash01(seed, 0, SALT_GUST_B) * tau],
        }
    }

    /// The cursor on the front in force at `t` (walked from the epoch, or on from
    /// where it stands for a later `t`).
    fn seek(&mut self, t: f64) {
        if t < self.cursor_start {
            self.cursor = front_plan(self.seed, 0, self.start_rung);
            self.cursor_start = 0.0;
            self.cursor_integral = [0.0; 3];
        }
        let mut guard = 0;
        while t >= self.cursor_start + self.cursor.dwell + self.cursor.transition && guard < 10_000_000 {
            let whole = front_integral(&self.cursor, self.cursor.dwell + self.cursor.transition);
            for (acc, v) in self.cursor_integral.iter_mut().zip(whole) {
                *acc += v;
            }
            self.cursor_start += self.cursor.dwell + self.cursor.transition;
            self.cursor = front_plan(self.seed, self.cursor.index + 1, self.cursor.next);
            guard += 1;
        }
    }

    /// The integral from the epoch to `elapsed` of the schedule's sustained
    /// terms (`sustained`): the mean wind's path (m, x and z) and the
    /// severity's excess over the heavy-drizzle rung (s). Exact and
    /// continuous in the clock; its derivative is the sustained wind. A deck
    /// drifting with the weather's wind is where this integral puts it, not
    /// at the wind in force times the clock (eo-sky clouds
    /// `schedule_low_offset`).
    pub fn sustained_integral(&mut self, elapsed: f64) -> [f64; 3] {
        let t = elapsed.max(0.0);
        self.seek(t);
        let part = front_integral(&self.cursor, t - self.cursor_start);
        [0, 1, 2].map(|i| self.cursor_integral[i] + part[i])
    }

    pub fn sample(&mut self, elapsed: f64) -> ScheduleSample {
        let t = elapsed.max(0.0);
        self.seek(t);
        let into = t - self.cursor_start;
        let from = RUNGS[self.cursor.rung].severity;
        let to = RUNGS[self.cursor.next].severity;
        let settled = into < self.cursor.dwell;
        let progress = if settled { 0.0 } else { ((into - self.cursor.dwell) / self.cursor.transition).min(1.0) };
        let severity = if settled { from } else { lerp(from, to, smooth01(progress)) };
        let tau = std::f64::consts::TAU;
        let a = (t / GUST_PERIOD_A_S * tau + self.gust_phase[0]).sin();
        let b = (t / GUST_PERIOD_B_S * tau + self.gust_phase[1]).sin();
        ScheduleSample { severity, front: self.cursor.index, progress, gust_factor: 1.0 + GUST_SPREAD / 2.0 * (a + b) }
    }
}

// ---- ground water (weather-accumulation.js) ------------------------------

/// One game hour in real seconds (the accumulator's clock).
const GAME_HOUR_S: f64 = 120.0;
const DRAIN_THRESHOLD_MM: f64 = 0.6;
const DRAIN_TAU_S: f64 = 40.0;
const CONDENSE_TAU_S: f64 = 60.0;
const EVAPORATION_MM_PER_GAME_HOUR: f64 = 0.25;
const PUDDLE_CAPACITY_MM: f64 = 1.2;
const PUDDLE_TAU_S: f64 = 1800.0;
/// `wetness = 1 - exp(-film / 0.08)` (src/citygen/main.js).
const WETNESS_FILM_MM: f64 = 0.08;

fn saturation_vapour_hpa(k: f64) -> f64 {
    let c = k - 273.15;
    6.1094 * (17.625 * c / (c + 243.04)).exp()
}

const AIR_K: [f64; 5] = [288.15, 285.15, 284.15, 283.15, 283.65];

/// How far the dew point lies under the air, K, at the same anchors: the means of the hourly
/// records of San Francisco airport (KSFO, Iowa State University's ASOS archive, 2019 to 2024)
/// for clear hours, for fog, and for rain of under 0.75, 0.75 to 7.6 and over 7.6 mm/h.
const DEW_DEPRESSION_K: [f64; 5] = [5.7, 0.8, 3.0, 2.2, 1.9];

/// The outdoor air of a state: its temperature, deg C, and its vapour pressure, hPa. One mean per
/// kind of weather, as the ground's evaporation takes it: no hour, season or region yet.
pub fn outdoor_air(w: &WeatherState) -> [f64; 2] {
    // estimate: falling snow, which San Francisco's records do not have: air at the melting point, near saturation
    let (k, depression) = match w.kind {
        Kind::Snow => (273.15, 0.7),
        _ => (anchor_lerp(&AIR_K, w.severity.clamp(0.0, 4.0)), anchor_lerp(&DEW_DEPRESSION_K, w.severity.clamp(0.0, 4.0))),
    };
    [k - 273.15, saturation_vapour_hpa(k - depression)]
}

/// Ground water state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ground {
    pub film_mm: f64,
    pub puddle_mm: f64,
}

/// Fill toward the long-rain preset as rainfall supplies the basin capacity.
pub fn preset_pool(target: f64, rate_mm_h: f64, elapsed_s: f64) -> f64 {
    if rate_mm_h <= 0.0 || target <= 0.0 {
        return target;
    }
    let supplied = rate_mm_h * elapsed_s.max(0.0) / 3600.0;
    target * -(-supplied / (target * PUDDLE_CAPACITY_MM)).exp_m1()
}

#[test]
fn preset_pool_grows_with_rain_and_respects_capacity() {
    assert_eq!(preset_pool(0.6, 6., 0.), 0.);
    let early = preset_pool(0.6, 6., 60.);
    assert!(early > 0. && early < preset_pool(0.6, 6., 120.));
    assert!(early < preset_pool(0.6, 16., 60.));
    assert!(preset_pool(0.6, 6., 1e9) <= 0.6);
    assert_eq!(preset_pool(0.4, 0., 60.), 0.4);
}

impl Ground {
    /// One step of `dt` seconds at a severity.
    pub fn step(&mut self, severity: f64, wind: f64, dt: f64) {
        let rate = rate_for_severity(severity);
        let fog = severity >= WET_ONSET_SEVERITY && rate <= 0.0;
        self.film_mm += rate / 3600.0 * dt;
        if fog && self.film_mm < FOG_FILM_MM {
            self.film_mm += (FOG_FILM_MM - self.film_mm) * (1.0 - (-dt / CONDENSE_TAU_S).exp());
        }
        let excess = (self.film_mm - DRAIN_THRESHOLD_MM).max(0.0);
        let drained = excess * (1.0 - (-dt / DRAIN_TAU_S).exp());
        self.film_mm -= drained;
        let fill = (self.puddle_mm / PUDDLE_CAPACITY_MM).clamp(0.0, 1.0);
        self.puddle_mm += drained * (1.0 - fill);
        self.puddle_mm *= (-dt / PUDDLE_TAU_S).exp();
        if rate <= 0.0 && !fog {
            let es = saturation_vapour_hpa(anchor_lerp(&AIR_K, severity.clamp(0.0, 4.0))) / saturation_vapour_hpa(288.15);
            let evap = EVAPORATION_MM_PER_GAME_HOUR / GAME_HOUR_S * es * (1.0 + 0.1 * wind) * dt;
            let taper = (self.film_mm / 0.02).clamp(0.0, 1.0);
            self.film_mm = (self.film_mm - evap * taper.max(0.25)).max(0.0);
            self.puddle_mm = (self.puddle_mm - evap * 0.5).max(0.0);
            if self.film_mm < 0.005 {
                self.film_mm = 0.0;
            }
        }
    }
    pub fn wetness(&self) -> f64 {
        1.0 - (-self.film_mm / WETNESS_FILM_MM).exp()
    }
    pub fn puddle_fill(&self) -> f64 {
        (self.puddle_mm / PUDDLE_CAPACITY_MM).clamp(0.0, 1.0)
    }
}

/// (`--weather damp`, stage L3) The ground film an hour after rain (mm): a
/// thin continuous film, wetness 1 - exp(-0.11 / 0.08) = 0.75 (the brief's
/// 0.08-0.12 mm; the JS evaporation would have dried it sooner, so this is
/// a preset, not the schedule's state).
pub const DAMP_FILM_MM: f64 = 0.11;
/// (`--weather damp`) The puddles' fill: the gutters and low spots still
/// standing, the crown drained.
pub const DAMP_PUDDLE_FILL: f64 = 0.45;

/// What the renderer reads: the weather at one instant.
#[derive(Clone, Copy, Debug)]
pub struct WeatherState {
    pub severity: f64,
    pub kind: Kind,
    pub profile: Profile,
    pub rain_mm_h: f64,
    pub wetness: f64,
    pub puddle_fill: f64,
    /// Wind toward which the air moves, m/s (x east, z south).
    pub wind: [f64; 2],
    pub gust: f64,
    /// 0..1 lightning flash and its distance (m), storm only.
    pub flash: f64,
    pub flash_distance_m: f64,
    /// The game day of the world clock, `floor(world_s / 86400)` (0 for a
    /// preset without a clock): a clear day's sky is drawn per game day
    /// (clouds.rs `drawn_state`).
    pub day: u32,
    /// The world clock the state was taken at (s; 0 for a preset without a
    /// clock): a clear day's sky changes to the next game day's over the end
    /// of the world clock's day (clouds.rs `sky_mix`).
    pub clock_s: f64,
}

/// The game day of a world clock (s).
pub fn game_day(world_s: f64) -> u32 {
    (world_s.max(0.0) / 86400.0).floor().min(u32::MAX as f64) as u32
}

/// The visual profile along the severity axis: the rung buckets clear, fog,
/// drizzle, rain (heavy drizzle draws the JS 'rain' bucket's look once its rate
/// passes 1 mm/h), storm, blended between neighbours.
pub fn profile_for_severity(s: f64) -> Profile {
    let rungs = [CLEAR, FOG, DRIZZLE, RAIN, STORM];
    let s = s.clamp(0.0, 4.0);
    let i = (s.floor() as usize).min(3);
    blend(&rungs[i], &rungs[i + 1], s - i as f64)
}

fn wind_for(s: f64, gust: f64) -> [f64; 2] {
    let s = s.clamp(0.0, 4.0);
    [anchor_lerp(&WIND_X, s) * gust, anchor_lerp(&WIND_Z, s) * gust]
}

/// The storm's lightning (weather-dynamics.js): one 6 s slot holds a strike
/// with probability 0.4 x activity; flash = power x (0.35 + 0.65 min(1,
/// 1500 / d)) x (1 - since / 0.3)^2 for 0.3 s.
pub fn lightning(seed: u32, world_s: f64, rate_mm_h: f64) -> (f64, f64) {
    if rate_mm_h < STORM_ONSET_RATE_MM_H {
        return (0.0, 0.0);
    }
    let activity = (0.4 + 0.6 * (rate_mm_h - 10.0) / 12.0).clamp(0.4, 1.0);
    let slot = (world_s / 6.0).floor();
    let mut best = (0.0, 0.0);
    for k in [slot - 1.0, slot] {
        if k < 0.0 {
            continue;
        }
        let i = k as u32;
        if hash01(seed, i, 41) >= 0.4 * activity {
            continue;
        }
        let at = (k + 0.05 + 0.9 * hash01(seed, i, 42)) * 6.0;
        let since = world_s - at;
        if !(0.0..0.3).contains(&since) {
            continue;
        }
        let d = lerp(400.0, 6000.0, hash01(seed, i, 43));
        let power = 0.6 + 0.4 * hash01(seed, i, 44);
        let f = (power * (0.35 + 0.65 * (1500.0 / d).min(1.0)) * (1.0 - since / 0.3).powi(2)).min(1.0);
        if f > best.0 {
            best = (f, d);
        }
    }
    best
}

/// Seconds of history the ground water is integrated over (3 x the slowest
/// time constant that matters on screen, the 40 s drain and minutes of
/// evaporation; puddles keep a longer memory but their 1800 s decay is
/// bounded by the 1.2 mm capacity).
pub const GROUND_WINDOW_S: f64 = 3600.0;

/// The ground water at `world_s` for a world `seed`: the film and puddles
/// integrated in 1 s steps over the `GROUND_WINDOW_S` before it (the
/// expensive part of `state_at`, a few thousand steps). Pure.
pub fn ground_at(seed: u32, world_s: f64) -> Ground {
    let mut sch = Schedule::new(seed, 0);
    let mut g = Ground::default();
    let start = (world_s - GROUND_WINDOW_S).max(0.0);
    let mut t = start.floor();
    while t < world_s {
        let dt = (world_s - t).min(1.0);
        let s = sch.sample(t);
        let w = wind_for(s.severity, 1.0);
        g.step(s.severity, w[0].hypot(w[1]), dt);
        t += dt;
    }
    g
}

/// The scheduled weather at `world_s` (seconds since the world's epoch) for
/// a world `seed`. Pure: the same inputs give the same state everywhere.
pub fn state_at(seed: u32, world_s: f64) -> WeatherState {
    let g = ground_at(seed, world_s);
    state_from(seed, world_s, Schedule::new(seed, 0).sample(world_s), g)
}

/// The state at `world_s` from the schedule's sample there and the ground water.
fn state_from(seed: u32, world_s: f64, s: ScheduleSample, g: Ground) -> WeatherState {
    let rate = rate_for_severity(s.severity);
    let (flash, flash_d) = lightning(seed, world_s, rate);
    let film = g.film_mm;
    WeatherState {
        severity: s.severity,
        kind: bucket(film, rate),
        profile: profile_for_severity(s.severity),
        rain_mm_h: rate,
        wetness: 1.0 - (-film / WETNESS_FILM_MM).exp(),
        puddle_fill: g.puddle_fill(),
        wind: wind_for(s.severity, s.gust_factor),
        gust: s.gust_factor,
        flash,
        flash_distance_m: flash_d,
        day: game_day(world_s),
        clock_s: world_s,
    }
}

/// The scheduled weather continuous in the world clock (eo-render's, unless
/// `--no-continuous-weather`, which takes `state_at` at the whole second as
/// before: every term then held for a second and stepped, the gust by up to
/// a tenth of the wind at once).
///
/// The schedule's own terms are taken at the instant: the severity (and with
/// it the profile, the rain rate and the mean wind), the gust and the
/// lightning; each is a few arithmetic operations. The ground water (film and
/// puddles), whose integration over `GROUND_WINDOW_S` is the expensive part,
/// is integrated to the whole seconds either side of the clock (`ground_at`)
/// and taken linearly between them: one new integration per world second while
/// the clock runs forward, as `state_at` once a second costs.
///
/// A pure function of (seed, world_s): the struct only caches the schedule's
/// walk and the two integrations, so every machine derives the same state from
/// the same clock whatever it asked before. At a whole second it is
/// `state_at`'s state exactly.
#[derive(Clone, Debug)]
pub struct ContinuousSchedule {
    pub seed: u32,
    /// The walk for the instant's queries.
    sch: Schedule,
    /// The walk for `whole_second` (a second walk, so the two never send each
    /// other back to the epoch across a front's start).
    sch_tick: Schedule,
    /// (second, the ground at it, the ground a second later).
    ground: Option<(f64, Ground, Ground)>,
}

impl ContinuousSchedule {
    pub fn new(seed: u32) -> Self {
        Self { seed, sch: Schedule::new(seed, 0), sch_tick: Schedule::new(seed, 0), ground: None }
    }

    /// The ground water at the whole seconds either side of `world_s`.
    fn grounds(&mut self, world_s: f64) -> (f64, Ground, Ground) {
        let sec = world_s.floor();
        let g = match self.ground {
            Some(g) if g.0 == sec => g,
            // the clock moved on a second: the later integration is kept
            Some((s, _, next)) if s + 1.0 == sec => (sec, next, ground_at(self.seed, sec + 1.0)),
            _ => (sec, ground_at(self.seed, sec), ground_at(self.seed, sec + 1.0)),
        };
        self.ground = Some(g);
        g
    }

    /// The weather at `world_s`.
    pub fn state(&mut self, world_s: f64) -> WeatherState {
        let (sec, g0, g1) = self.grounds(world_s);
        let f = world_s - sec;
        let g = Ground { film_mm: lerp(g0.film_mm, g1.film_mm, f), puddle_mm: lerp(g0.puddle_mm, g1.puddle_mm, f) };
        let s = self.sch.sample(world_s);
        state_from(self.seed, world_s, s, g)
    }

    /// The weather at the whole second of `world_s` (`state_at(seed,
    /// floor(world_s))`, from the cached integration): what eo-net and
    /// eo-server sample for the road and the player's physics.
    pub fn whole_second(&mut self, world_s: f64) -> WeatherState {
        let (sec, g0, _) = self.grounds(world_s);
        let s = self.sch_tick.sample(sec);
        state_from(self.seed, sec, s, g0)
    }

    /// `Schedule::sustained_integral` at `world_s`.
    pub fn sustained_integral(&mut self, world_s: f64) -> [f64; 3] {
        self.sch.sustained_integral(world_s)
    }
}

/// A settled preset (`--weather <kind>`; environment-physics-state.js
/// `WEATHER_PRESETS`: drizzle 0.5 mm/h, rain 6 mm/h with a 0.19 mm film,
/// storm 22 mm/h with 0.4 mm and wind (11.5, 4.2); fog its 0.01 mm film).
/// Puddles stand as after a long rain (fill 0.6) in rain and storm.
/// `damp` (stage L3): no rain, the film `DAMP_FILM_MM` and puddles
/// `DAMP_PUDDLE_FILL` of a street an hour after rain, a light breeze.
pub fn preset(kind: Kind) -> WeatherState {
    let (rate, film, puddle, wind, severity): (f64, f64, f64, [f64; 2], f64) = match kind {
        Kind::Clear => (0.0, 0.0, 0.0, [0.0, 0.0], 0.0),
        Kind::Overcast => (0.0, 0.0, 0.0, [1.0, 0.4], 0.5),
        Kind::Fog => (0.0, 0.01, 0.0, [0.5, 0.2], 1.0),
        Kind::Drizzle => (0.5, 0.0508, 0.1, [2.0, 0.5], 2.0),
        Kind::LightRain => (1.8, 0.095, 0.25, [2.8, 0.7], 2.4),
        Kind::SunRain => (3.5, 0.14, 0.42, [3.4, 0.9], 2.7),
        Kind::Rain => (6.0, 0.19, 0.6, [4.4, 1.1], 3.2),
        Kind::HeavyRain => (16.0, 0.34, 0.85, [7.8, 2.5], 3.7),
        Kind::Storm => (22.0, 0.4, 0.9, [11.5, 4.2], 4.0),
        Kind::Damp => (0.0, DAMP_FILM_MM, DAMP_PUDDLE_FILL, [1.2, 0.5], 0.5),
        Kind::Marine => (0.0, 0.002, 0.0, [3.2, 0.6], 0.15),
        Kind::Snow => (4.5, 0.03, 0.0, [2.2, 0.8], 2.2),
    };
    WeatherState {
        severity,
        kind,
        profile: profile(kind),
        rain_mm_h: rate,
        wetness: 1.0 - (-film / WETNESS_FILM_MM).exp(),
        puddle_fill: puddle,
        wind,
        gust: 1.0,
        flash: 0.0,
        flash_distance_m: 0.0,
        day: 0,
        clock_s: 0.0,
    }
}

/// A preset on the game day of a world clock (`preset` is day 0). The
/// renderer's preset weather should come from this so a clear day's sky is
/// drawn afresh each game day (eo-render sky.rs `weather_of`: a hand-off).
pub fn preset_at(kind: Kind, world_s: f64) -> WeatherState {
    WeatherState { day: game_day(world_s), clock_s: world_s, ..preset(kind) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mist's spells are the records' spread: the median at a world's start, the thickest tenth
    /// no thicker than 2.4 km, one smooth turn from a spell to the next.
    #[test]
    fn the_mist_takes_each_spell_from_the_records() {
        assert_eq!(MIST_HOURS.iter().map(|h| h.1).sum::<u32>(), 382);
        for (q, miles) in [(0.0, 1.5), (0.09, 1.5), (0.1, 1.5), (0.25, 2.5), (0.5, 4.0), (0.75, 5.0), (0.95, 6.0), (1.0, 10.0)] {
            assert!((mist_range_of(q) / 1.609_344 - miles).abs() < 1e-9, "{q}: {} {miles}", mist_range_of(q) / 1.609_344);
        }
        let seed = crate::hash::schedule_seed("sf-world", 0);
        let median = 4.0 * 1.609_344;
        assert!((mist_spell_range_km(seed, 0.0) - median).abs() < 1e-9 && (mist_spell_range_km(seed, MIST_SPELL_S - 1.0) - median).abs() < 1e-9);
        // over many spells the thick, the typical and the thin all come, about as often as recorded
        let spells: Vec<f64> = (1..4001).map(|i| mist_spell_range_km(seed, (f64::from(i) + 0.5) * MIST_SPELL_S)).collect();
        let share = |f: &dyn Fn(f64) -> bool| spells.iter().filter(|&&v| f(v)).count() as f64 / spells.len() as f64;
        assert!(spells.iter().all(|&v| v > 2.4 && v < 16.2));
        assert!((share(&|v| v < 2.5) - 0.1361).abs() < 0.03, "{}", share(&|v| v < 2.5));
        assert!((share(&|v| v > 7.9) - 0.3403).abs() < 0.03, "{}", share(&|v| v > 7.9));
        // no jump anywhere, and the same at any clock
        for spell in [1.0, 2.0, 77.0] {
            let at = spell * MIST_SPELL_S;
            assert!((mist_spell_range_km(seed, at - 1e-3) - mist_spell_range_km(seed, at + 1e-3)).abs() < 1e-3);
            let mut last = mist_spell_range_km(seed, at);
            for i in 1..=600 {
                let v = mist_spell_range_km(seed, at + f64::from(i) * 0.1);
                assert!((v / last).ln().abs() < 0.02, "{spell} {i}");
                last = v;
            }
        }
        assert!(mist_spell_range_km(seed, 1.8e9).is_finite() && mist_spell_range_km(seed, -5.0) > 2.4);
    }

    /// The air's relative humidity by weather, against the airport's records it is taken from
    /// (clear 71 %, fog 95 %, light rain 82 %, heavy rain 89 %).
    #[test]
    fn the_outdoor_air_is_damp_in_fog_and_rain() {
        let rh = |k: Kind| {
            let [t, e] = outdoor_air(&preset(k));
            100.0 * e / saturation_vapour_hpa(t + 273.15)
        };
        for (kind, measured) in [(Kind::Clear, 71.0), (Kind::Fog, 95.0), (Kind::Drizzle, 82.0), (Kind::Storm, 89.0)] {
            assert!((rh(kind) - measured).abs() < 3.0, "{}: {:.1} % against {measured} %", kind.name(), rh(kind));
        }
    }

    #[test]
    fn schedule_is_a_pure_function_of_seed_and_clock() {
        let seed = crate::hash::schedule_seed("sf-world", 0);
        for t in [0.0, 100.0, 5000.0, 86400.0 * 3.0] {
            let a = state_at(seed, t);
            let b = state_at(seed, t);
            assert_eq!(a.severity, b.severity);
            assert_eq!(a.wetness, b.wetness);
        }
        // Severity moves only between adjacent rungs, and every rung is visited over a week.
        let mut sch = Schedule::new(seed, 0);
        let mut seen = [false; 5];
        let mut last = 0.0;
        let mut t = 0.0;
        while t < 7.0 * 86400.0 {
            let s = sch.sample(t).severity;
            assert!((s - last).abs() <= 1.0 + 1e-9, "jump {last} -> {s} at {t}");
            seen[s.round() as usize] = true;
            last = s;
            t += 5.0;
        }
        assert!(seen.iter().all(|v| *v), "rungs visited {seen:?}");
    }

    /// The first transition after `from` (s): a span of the clock where the severity moves.
    fn a_transition(seed: u32, from: f64) -> (f64, f64) {
        let mut sch = Schedule::new(seed, 0);
        let mut t = from;
        while sch.sample(t).progress <= 0.0 {
            t += 1.0;
        }
        let start = t - 1.0;
        while sch.sample(t).progress > 0.0 {
            t += 1.0;
        }
        (start, t)
    }

    fn fields(w: &WeatherState) -> Vec<u64> {
        let p = &w.profile;
        let mut v = vec![w.severity, w.rain_mm_h, w.wetness, w.puddle_fill, w.wind[0], w.wind[1], w.gust, w.flash, w.flash_distance_m, w.clock_s, p.overcast, p.brightness, p.beam, p.marine, p.atmos[0]];
        v.extend(p.tint);
        let mut bits: Vec<u64> = v.into_iter().map(f64::to_bits).collect();
        bits.extend([w.kind as u64, w.day as u64]);
        bits
    }

    #[test]
    fn the_continuous_schedule_is_state_at_on_the_whole_seconds_and_pure() {
        let seed = crate::world_seed();
        let (t0, t1) = a_transition(seed, 7000.0);
        let mut whole: Vec<f64> = vec![0.0, 1.0, 100.0, 8100.0, 8101.0, 86400.0 * 3.0 + 7.0];
        whole.extend([t0, (t0 + t1) / 2.0, t1].map(f64::floor));
        let mut c = ContinuousSchedule::new(seed);
        for &t in &whole {
            assert_eq!(fields(&c.state(t)), fields(&state_at(seed, t)), "the state at {t} s is state_at's");
            assert_eq!(fields(&c.whole_second(t + 0.75)), fields(&state_at(seed, t)), "the whole second of {} s", t + 0.75);
        }
        // the same clock gives the same state whatever was asked before (forward, back,
        // across a front's start), and the same as a fresh walk: a pure function
        let mut clocks: Vec<f64> = (0..400).map(|i| t0 - 30.0 + i as f64 * 0.37).collect();
        clocks.extend([8100.25, 5.5, t1 + 0.5, t0 + 0.01, 86400.0 * 2.0 + 0.5, t0 + 0.01]);
        let mut walked = ContinuousSchedule::new(seed);
        for &t in clocks.iter().rev().chain(clocks.iter()) {
            let a = fields(&walked.state(t));
            assert_eq!(a, fields(&ContinuousSchedule::new(seed).state(t)), "the state at {t} s depends on the queries before it");
        }
        let other = crate::hash::schedule_seed("sf-world", 0);
        assert_ne!(fields(&ContinuousSchedule::new(other).state(8100.5)), fields(&ContinuousSchedule::new(seed).state(8100.5)));
    }

    /// The largest change of each term between frames 1/60 s apart, on the frames
    /// that cross a whole second and on the others.
    fn frame_steps(seed: u32, t0: f64, seconds: f64, at: &mut dyn FnMut(f64) -> WeatherState) -> ([f64; 5], [f64; 5]) {
        let terms = |w: &WeatherState| [w.severity, w.gust, w.wind[0], w.wetness, w.puddle_fill];
        let (mut cross, mut inside) = ([0f64; 5], [0f64; 5]);
        let _ = seed;
        let n = (seconds * 60.0) as usize;
        let mut prev = terms(&at(t0));
        for i in 1..=n {
            let (a, b) = (t0 + (i - 1) as f64 / 60.0, t0 + i as f64 / 60.0);
            let now = terms(&at(b));
            let m = if b.floor() != a.floor() { &mut cross } else { &mut inside };
            for k in 0..5 {
                m[k] = m[k].max((now[k] - prev[k]).abs());
            }
            prev = now;
        }
        (cross, inside)
    }

    #[test]
    fn the_continuous_schedule_has_no_step_at_a_whole_second() {
        let seed = crate::world_seed();
        let dt = 1.0 / 60.0;
        // The bounds of each term's change in a frame: the gust's sines' slope
        // (0.175 x 2 pi (1 / 11.3 + 1 / 29.7)), the smoothstep's 1.5 / 30 s over a
        // rung, the wind's 11.5 m/s x the gust's 1.35 at that, and the film's
        // storm rate of 22 mm/h through the wetness's 0.08 mm scale (and a
        // second's lerp of it), each with a tenth to spare.
        let gust_rate = GUST_SPREAD / 2.0 * std::f64::consts::TAU * (1.0 / GUST_PERIOD_A_S + 1.0 / GUST_PERIOD_B_S);
        let sev_rate = 1.5 / TRANSITION_S[0];
        let bound = [sev_rate, gust_rate, 11.5 * (gust_rate + 1.35 * sev_rate), STORM_RATE_MM_H / 3600.0 / WETNESS_FILM_MM + 1e-3, 0.01].map(|r| 1.1 * r * dt);
        // the clip's span (rain, a settled rung, gusting) and a transition
        let (tr0, _) = a_transition(seed, 7000.0);
        for (t0, secs) in [(8100.0, 12.0), (tr0 - 5.0, 40.0)] {
            let mut c = ContinuousSchedule::new(seed);
            let (cross, inside) = frame_steps(seed, t0, secs, &mut |t| c.state(t));
            for k in 0..5 {
                assert!(cross[k] <= bound[k], "term {k} moved {} in a frame across a second from {t0} s (bound {})", cross[k], bound[k]);
                assert!(inside[k] <= bound[k], "term {k} moved {} in a frame from {t0} s (bound {})", inside[k], bound[k]);
            }
            // the stepped weather (`--no-continuous-weather`) moves only across a second, by far more
            let (cross, inside) = frame_steps(seed, t0, secs, &mut |t| state_at(seed, t.floor()));
            assert!(inside.iter().all(|v| *v == 0.0), "held within a second: {inside:?}");
            assert!(cross[1] > 20.0 * bound[1], "the stepped gust jumps {} at a second", cross[1]);
        }
        // across the transition the severity runs continuously from rung to rung
        let mut c = ContinuousSchedule::new(seed);
        let (a, b) = a_transition(seed, 7000.0);
        assert_ne!(c.state(a).severity, c.state(b).severity);
    }

    #[test]
    fn the_sustained_integral_is_the_mean_winds_path() {
        let seed = crate::world_seed();
        let (t0, t1) = a_transition(seed, 7000.0);
        // against a midpoint sum of 0.01 s steps over fronts and transitions
        let end = t1 + 200.0;
        let mut sch = Schedule::new(seed, 0);
        let mut num = [0.0f64; 3];
        let h = 0.01;
        let n = (end / h).round() as usize;
        for i in 0..n {
            let s = sch.sample((i as f64 + 0.5) * h).severity;
            let v = sustained(s);
            for k in 0..3 {
                num[k] += v[k] * h;
            }
        }
        let exact = Schedule::new(seed, 0).sustained_integral(end);
        for k in 0..3 {
            assert!((exact[k] - num[k]).abs() <= 1e-6 * num[k].abs().max(1.0), "term {k}: {} against {}", exact[k], num[k]);
        }
        assert!(exact[0] > 0.0, "the wind has blown east over {end} s");
        // its rate is the sustained wind (the wind over the gust), through a transition too
        let mut sch = Schedule::new(seed, 0);
        for t in [8100.3, t0 + 0.5 * (t1 - t0), t0 + 3.7] {
            let w = state_at(seed, t);
            let e = 1e-3;
            let d = [0, 1].map(|k| (sch.sustained_integral(t + e)[k] - sch.sustained_integral(t - e)[k]) / (2.0 * e));
            for k in 0..2 {
                assert!((d[k] - w.wind[k] / w.gust).abs() < 1e-5, "rate {} against the sustained wind {} at {t}", d[k], w.wind[k] / w.gust);
            }
        }
        // the same whichever way the cursor came
        let mut back = Schedule::new(seed, 0);
        back.sustained_integral(end + 5000.0);
        assert_eq!(back.sustained_integral(t0 + 1.25).map(f64::to_bits), Schedule::new(seed, 0).sustained_integral(t0 + 1.25).map(f64::to_bits));
    }

    #[test]
    fn rates_and_film_follow_the_js() {
        assert_eq!(rate_for_severity(1.0), 0.0);
        assert!((rate_for_severity(2.0) - 0.5).abs() < 1e-12);
        assert!((rate_for_severity(3.0) - 1.0).abs() < 1e-12);
        assert!((rate_for_severity(4.0) - 22.0).abs() < 1e-12);
        assert!((film_for_severity(2.0) - 0.0508).abs() < 1e-12);
        assert_eq!(bucket(0.0, 0.0), Kind::Clear);
        assert_eq!(bucket(0.01, 0.0), Kind::Fog);
        assert_eq!(bucket(0.1, 6.0), Kind::Rain);
        assert_eq!(bucket(0.3, 12.0), Kind::Storm);
    }

    #[test]
    fn rain_wets_the_ground_and_it_dries_after() {
        let mut g = Ground::default();
        for _ in 0..600 {
            g.step(3.5, 3.0, 1.0); // ~11 mm/h for 10 minutes
        }
        assert!(g.wetness() > 0.95, "wetness after 10 min of rain {}", g.wetness());
        assert!(g.puddle_fill() > 0.05);
        for _ in 0..1800 {
            g.step(0.0, 0.0, 1.0);
        }
        assert!(g.wetness() < 0.05, "wetness 30 min after the rain {}", g.wetness());
    }

    #[test]
    fn the_damp_street_is_wet_with_no_rain_and_is_its_own_kind() {
        let d = preset(Kind::Damp);
        assert_eq!(Kind::parse("damp"), Some(Kind::Damp));
        assert_eq!(Kind::Damp.name(), "damp");
        assert_eq!(d.kind, Kind::Damp);
        assert_eq!(d.rain_mm_h, 0.0, "no rain falling (no drops, no ripples)");
        assert_eq!(d.flash, 0.0);
        assert!((0.6..0.8).contains(&d.wetness), "wetness {}", d.wetness);
        assert!((0.3..0.5).contains(&d.puddle_fill), "puddles {}", d.puddle_fill);
        assert_eq!(d.profile.continuous, 0.0, "a breaking deck, no continuous rain deck");
        assert!(d.profile.overcast < OVERCAST.overcast && d.profile.overcast > CLEAR.overcast);
        // drier than the rain preset, wetter than drizzle's
        assert!(d.wetness < preset(Kind::Rain).wetness && d.wetness > preset(Kind::Drizzle).wetness);
        // a pure function: the same every call
        let e = preset(Kind::Damp);
        assert_eq!((d.wetness, d.puddle_fill, d.severity, d.wind), (e.wetness, e.puddle_fill, e.severity, e.wind));
        // the other presets are unchanged by its arrival
        assert_eq!(preset(Kind::Rain).rain_mm_h, 6.0);
        assert_eq!(profile(Kind::Overcast), OVERCAST);
    }

    #[test]
    fn beam_blends_in_log_space() {
        let m = blend(&CLEAR, &RAIN, 0.5);
        assert!((m.beam - (0.07f64).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn rain_spectrum_presets_cover_light_sun_medium_heavy_and_storm() {
        assert_eq!(Kind::parse("little-rain"), Some(Kind::LightRain));
        assert_eq!(Kind::parse("light-rain"), Some(Kind::LightRain));
        assert_eq!(Kind::parse("sun-rain"), Some(Kind::SunRain));
        assert_eq!(Kind::parse("sunshower"), Some(Kind::SunRain));
        assert_eq!(Kind::parse("medium-rain"), Some(Kind::Rain));
        assert_eq!(Kind::parse("heavy-rain"), Some(Kind::HeavyRain));
        assert_eq!(Kind::parse("big-rain"), Some(Kind::HeavyRain));
        assert_eq!(Kind::parse("downpour"), Some(Kind::HeavyRain));

        let dz = preset(Kind::Drizzle);
        let lr = preset(Kind::LightRain);
        let sr = preset(Kind::SunRain);
        let mr = preset(Kind::Rain);
        let hr = preset(Kind::HeavyRain);
        let st = preset(Kind::Storm);
        assert!(dz.rain_mm_h < lr.rain_mm_h && lr.rain_mm_h < sr.rain_mm_h && sr.rain_mm_h < mr.rain_mm_h && mr.rain_mm_h < hr.rain_mm_h && hr.rain_mm_h < st.rain_mm_h);
        assert!(dz.puddle_fill < lr.puddle_fill && lr.puddle_fill < sr.puddle_fill && sr.puddle_fill < mr.puddle_fill && mr.puddle_fill < hr.puddle_fill && hr.puddle_fill < st.puddle_fill);
        // Sunshower keeps direct sun beam shining through broken clouds while raining.
        assert!(sr.profile.beam > 0.6 && sr.profile.continuous == 0.0 && sr.rain_mm_h > 2.0);
        // Heavy rain has torrential rain and strong wind without thunderstorm lightning.
        assert!(hr.rain_mm_h >= 15.0 && hr.flash == 0.0 && hr.wind[0].hypot(hr.wind[1]) > mr.wind[0].hypot(mr.wind[1]));
    }

    #[test]
    fn marine_preset_pairs_bright_sky_with_coastal_advection_bank() {
        let m = preset(Kind::Marine);
        assert_eq!(Kind::parse("marine"), Some(Kind::Marine));
        assert_eq!(Kind::parse("marine-layer"), Some(Kind::Marine));
        assert_eq!(Kind::Marine.name(), "marine");
        assert_eq!(m.kind, Kind::Marine);
        assert_eq!(m.rain_mm_h, 0.0);
        assert_eq!(m.puddle_fill, 0.0);
        assert!(m.profile.beam > 0.9 && m.profile.overcast < 0.15, "sunny sky above marine bank: {:?}", m.profile);
        assert!(m.profile.marine > 0.8 * MARINE_FOG_SIGMA && m.profile.marine <= MARINE_FOG_SIGMA, "coastal fog sigma {}", m.profile.marine);
        assert!(m.wind[0] > 2.0, "onshore breeze from Pacific: {:?}", m.wind);
        // Existing presets remain unchanged.
        assert_eq!(profile(Kind::Clear), CLEAR);
        assert_eq!(profile(Kind::Fog), FOG);
    }

    #[test]
    fn snow_preset_is_explicit_only_and_never_scheduled() {
        let s = preset(Kind::Snow);
        assert_eq!(Kind::parse("snow"), Some(Kind::Snow));
        assert_eq!(Kind::parse("snowfall"), Some(Kind::Snow));
        assert_eq!(Kind::Snow.name(), "snow");
        assert_eq!(s.kind, Kind::Snow);
        assert!(s.rain_mm_h > 0.0, "snow carries snowfall rate: {}", s.rain_mm_h);
        assert_eq!(s.puddle_fill, 0.0, "snow does not pond liquid puddles");
        assert_eq!(s.flash, 0.0, "no thunderstorm flash in snow preset");
        assert!(s.profile.overcast > 0.5 && s.profile.beam < 0.3);
        let mut cs = ContinuousSchedule::new(42);
        for step in 0..400 {
            let state = cs.state((step as f64) * 3600.0);
            assert_ne!(state.kind, Kind::Snow, "natural SF schedule must never emit Kind::Snow");
        }
    }
}
