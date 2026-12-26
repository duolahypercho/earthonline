//! City-wide sky and night-light rules matched to photographs, all off unless asked for.
//!
//! `--natural-twilight`: with the sun low the spectral sky tables
//! (sky_atmo_luts.wgsl `at_sp_agx_grade`) boosted chroma by about 1.5 and
//! painted a tangerine horizon and a sapphire blue hour, over air with 85 % of
//! its aerosol taken out. Twin Peaks photographs at sunset and dusk
//! (2016-08-28, 2006-10-27, Wikimedia Commons) show a pale peach to pink
//! horizon over blue-grey haze. The switch keeps more of the weather's own
//! aerosol and fades those grades out, and follows the sun's height: all of it
//! from 1 to 5 degrees up (the sunset), none once the sun is 2 degrees down,
//! where the first version turned the blue hour grey (the film's 11-ferry sky
//! fell from saturation 0.81 to 0.41; its photograph is deep blue). Through
//! twilight it only calms the red and magenta texels and keeps the upper sky
//! blue. It acts with the sun under about 17 degrees; midday is unchanged.
//!
//! `--fog-billows`: the marine layer's top (sky_volume.wgsl `vol_main`) was an
//! almost flat sheet. The switch raises it in rounded cells of about 800, 400,
//! 200 and 60 m that roll with the clock, shades each by its neighbour toward
//! the sun, and marches it with more steps.
//!
//! `--true-sky-level`: the spectral tables lift the day sky to 1.6 - 1.8 times
//! their own radiance and whiten it, so a sky stood 1.3 - 1.9 times as bright
//! as a sunlit wall where photographs of San Francisco streets (2011 - 2026,
//! Wikimedia Commons) read about 0.7, and large parts of it clipped. The
//! switch takes the lift out, halves the whitening and rolls the glow round
//! the sun off, so only the sun's own surround burns.
//!
//! `--lamp-white-balance`: the street lamps are drawn as a dark-adapted eye
//! sees them (adaptation 0.66), and lamp-lit paving came out at blue over red
//! 0.02 where night photographs read 0.5 - 0.6. A camera balances further
//! toward the lamps: the switch divides the lamp light by a share
//! (`LAMP_WHITE_SHARE`) of the dominant 3000 K lamp's remaining tint, each
//! lamp keeping its luminance, so 2700 K, 4000 K and sodium stay apart.
//!
//! `--dusk-contrast`: from sunset to full night the frame read as one grey.
//! Measured on the film's dusk frames (sun 1.7 degrees down), by the display's
//! rank in each frame's recorded luminance: pale towers stood as bright as the
//! sky beside them (a wall under a sky cannot pass about 0.3 of it), the rig's
//! fill was 0.53 of its sunset level where the twilight light (`twilight_lux`)
//! is 0.23, and the meter lifted the canyon frame by 2.0 EV and the skyline by
//! 1.1 EV. Lit windows stood 2 - 3 times the sky, about as real offices do, and
//! clipped only through that lift. The switch holds the rig's fill to the
//! twilight's fall (`fill_factor`) and the meter's lift to `DUSK_LIFT_EV`.
//!
//! `--low-sun-balance`: under a low sun everything read yellow. Measured on the
//! film's linear frames (`.scene.pfm`): the white house front of 05-ladies
//! reads green over red 0.70, blue over red 0.39 before the grade and 0.80,
//! 0.45 on screen, where the white house fronts of an evening photograph read
//! 0.85 - 0.93 and 0.62 - 0.79. The sun's colour at 16 degrees up (about
//! 4400 K) is in the usual range for direct sunlight (from memory, no table
//! checked); the camera's white balance took only 0.15 of a
//! warm cast out by day, and the tone curve then raises what is left (the
//! mid-tone paving of 08-embarcadero: 0.38 in the scene, 0.23 on screen). The
//! switch takes `LOW_SUN_WARM_DEGREE` of the cast under a low sun.
//!
//! `--station-rider-light`: the riders waiting in a station drew near-black.
//! They took the carriage riders' fixed key, scaled by `ag_rail_exposure`
//! (0.42 over the outdoor exposure, floor 0.16), while the platform they stand
//! on is lit by the station's interior volume. With the switch a waiting rider
//! inside a volume is lit as anyone else standing there (agents_draw.wgsl);
//! carriage riders, and any outside a volume, are as before.
//!
//! `--lamp-pool-gaps`: the cobra heads' pools overlapped into one sheet
//! (worked on a row of 8.5 m heads 28 m apart: 3.3 to 1 brightest to darkest
//! along the road, where cut-off heads show about 6 to 10). The switch cuts the
//! pool off faster away from the nadir (cos^1.5: 7.9 to 1), the nadir kept.
//!
//! `--real-low-beam`: each headlamp's peak was 20,000 cd, the top of a real
//! low beam's 10,000 - 20,000; the switch takes `REAL_LOW_BEAM_CD`. The lab's
//! toggle `low_beam_cd` is the candela itself, so 0 shows what the headlamps
//! light and what they do not.
//!
//! Strengths reach the shaders in `Sky::natural` (x the sunset part, y billows, z
//! sky level, w the twilight switch whatever the hour) and `Sky::lamp_wb` (the lamps' channel gains), and the lab sets them
//! with the toggles `natural_twilight`, `fog_billows`, `true_sky_level`,
//! `lamp_white`, `dusk_contrast`, `low_sun_balance`, `station_rider_light` and `lamp_pool_gaps`
//! (percent; `Sky::extra` x and y).

use std::sync::OnceLock;

/// `[on, off]` of the two switches.
pub const TWILIGHT: [&str; 2] = ["--natural-twilight", "--no-natural-twilight"];
/// See `TWILIGHT`.
pub const BILLOWS: [&str; 2] = ["--fog-billows", "--no-fog-billows"];

/// See `TWILIGHT`.
pub const SKY_LEVEL: [&str; 2] = ["--true-sky-level", "--no-true-sky-level"];
/// See `TWILIGHT`.
pub const LAMP_WHITE: [&str; 2] = ["--lamp-white-balance", "--no-lamp-white-balance"];
/// The share of the 3000 K lamp's remaining tint the switch balances out.
pub const LAMP_WHITE_SHARE: f64 = 0.8;

/// See `TWILIGHT`.
pub const DUSK: [&str; 2] = ["--dusk-contrast", "--no-dusk-contrast"];
/// The rig's fill (sky lobe and ambient, look units) at sunset in clear weather.
pub const FILL_SUNSET: f64 = 0.31;
/// The least the twilight's fall takes the fill down to: the city's own glow.
pub const FILL_FLOOR: f64 = 0.035;
/// The most the meter lifts the frame over the hour's exposure at dusk (EV).
pub const DUSK_LIFT_EV: f64 = 0.25;

/// See `TWILIGHT`.
pub const LOW_BALANCE: [&str; 2] = ["--low-sun-balance", "--no-low-sun-balance"];
/// The share of a warm cast the camera balances out under a low sun, and the
/// most it may move a channel then (log2, `cine_post::CAM_WB_LIMIT`'s axis).
pub const LOW_SUN_WARM_DEGREE: f64 = 0.65;
pub const LOW_SUN_WB_LIMIT: f64 = 0.7;

/// See `TWILIGHT`.
pub const RIDER_LIGHT: [&str; 2] = ["--station-rider-light", "--no-station-rider-light"];
/// See `TWILIGHT`.
pub const POOL_GAPS: [&str; 2] = ["--lamp-pool-gaps", "--no-lamp-pool-gaps"];
/// See `TWILIGHT`.
pub const LOW_BEAM: [&str; 2] = ["--real-low-beam", "--no-real-low-beam"];
/// A headlamp's low-beam peak with `--real-low-beam` (cd).
pub const REAL_LOW_BEAM_CD: f64 = 12_000.0;

pub fn accepts(arg: &str) -> bool {
    [TWILIGHT, BILLOWS, SKY_LEVEL, LAMP_WHITE, DUSK, LOW_BALANCE, RIDER_LIGHT, POOL_GAPS, LOW_BEAM].iter().any(|p| p.contains(&arg))
}

/// Whether the last form of `pair` in `args` is its on form.
fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>, pair: [&str; 2]) -> bool {
    args.filter(|a| pair.contains(&a.as_ref())).last().is_some_and(|a| a.as_ref() == pair[0])
}

/// `--natural-twilight` on the command line (off).
pub fn twilight_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), TWILIGHT))
}

/// `--fog-billows` on the command line (off).
pub fn billows_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), BILLOWS))
}

/// `--true-sky-level` on the command line (off).
pub fn sky_level_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), SKY_LEVEL))
}

/// `--lamp-white-balance` on the command line (off).
pub fn lamp_white_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LAMP_WHITE))
}

/// `--dusk-contrast` on the command line (off).
pub fn dusk_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), DUSK))
}

/// `--dusk-contrast`'s strength (0 off).
pub fn dusk_strength() -> f64 {
    strength("dusk_contrast", dusk_on()).min(1.0) as f64
}

/// How much of the dusk rule the sun's altitude takes: all of it from sunset to
/// 6 degrees under, none above 2 degrees up or in full night (9 degrees under).
pub fn dusk_weight(sun_alt_deg: f64) -> f64 {
    let s = |e0: f64, e1: f64| {
        let t = ((sun_alt_deg - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    s(-9.0, -6.0) * (1.0 - s(0.0, 2.0))
}

/// The factor on the rig's fill, whose sky lobe and ambient are `fill` now.
pub fn fill_factor(sun_alt_deg: f64, fill: f64, strength: f64) -> f64 {
    let w = strength * dusk_weight(sun_alt_deg);
    if w <= 0.0 || fill <= 0.0 {
        return 1.0;
    }
    let fall = eo_sky::night::twilight_lux(sun_alt_deg.min(0.0)) / eo_sky::night::twilight_lux(0.0);
    let target = (FILL_SUNSET * fall).max(FILL_FLOOR);
    1.0 - w * (1.0 - (target / fill).min(1.0))
}

/// The meter's lift limit (EV) from `limit`.
pub fn meter_lift(limit: f64, sun_alt_deg: f64, strength: f64) -> f64 {
    let w = strength * dusk_weight(sun_alt_deg);
    if w <= 0.0 {
        return limit;
    }
    limit + (limit.min(DUSK_LIFT_EV) - limit) * w
}

/// `--low-sun-balance` on the command line (off).
pub fn low_balance_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LOW_BALANCE))
}

/// `--low-sun-balance`'s strength (0 off).
pub fn low_balance_strength() -> f64 {
    strength("low_sun_balance", low_balance_on()).min(1.0) as f64
}

/// The warm degree and limit of the white balance from `[degree, limit]`: all
/// of the rule with the sun 3 to 30 degrees up, none under 2 degrees down
/// (dusk keeps its own) or above 50 (`CAM_WB_HIGH_SUN_DEGREE`'s hours).
pub fn warm_balance(now: [f64; 2], sun_alt_deg: f64, strength: f64) -> [f64; 2] {
    let s = |e0: f64, e1: f64| {
        let t = ((sun_alt_deg - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let w = strength * s(-2.0, 3.0) * (1.0 - s(30.0, 50.0));
    if !(w > 0.0) {
        return now;
    }
    [now[0] + (now[0].max(LOW_SUN_WARM_DEGREE) - now[0]) * w, now[1] + (LOW_SUN_WB_LIMIT - now[1]) * w]
}

/// `--station-rider-light` on the command line (off).
pub fn rider_light_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), RIDER_LIGHT))
}

/// `--lamp-pool-gaps` on the command line (off).
pub fn pool_gaps_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), POOL_GAPS))
}

/// `--real-low-beam` on the command line (off).
pub fn low_beam_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LOW_BEAM))
}

/// `Sky::extra` for a frame: x riders lit by their station, y the pool gaps.
pub fn extra() -> [f32; 4] {
    let riders = strength("station_rider_light", rider_light_on()).min(1.0);
    // the water's live strengths (lab toggles `water_streaks`, `road_film`,
    // per cent): z the bay's lamp columns (`--long-reflections`), w the wet
    // asphalt's share of mirroring film between the puddles (`--standing-water`)
    let streaks = if crate::long_reflections::on() { strength("water_streaks", true) } else { 0.0 };
    let film = if crate::pbr_pipeline::standing_water() { crate::lab::toggle_u32("road_film", 60).min(100) as f32 / 100.0 } else { 0.0 };
    [riders, strength("lamp_pool_gaps", pool_gaps_on()).min(1.0), streaks, film]
}

/// A headlamp's low-beam peak this frame (cd), from the built-in `peak`.
pub fn low_beam_cd(peak: f64) -> f64 {
    let asked = if low_beam_on() { REAL_LOW_BEAM_CD } else { peak };
    crate::lab::toggle_u32("low_beam_cd", asked as u32) as f64
}

fn strength(toggle: &str, on: bool) -> f32 {
    crate::lab::toggle_u32(toggle, if on { 100 } else { 0 }).min(200) as f32 / 100.0
}

/// How much of the sunset part of the twilight rule the hour takes, by the sine
/// of the sun's altitude: all of it from 1 to 5 degrees up, none above 17 or
/// once the sun is 2 degrees down.
pub fn low_sun_weight(sun_y: f64) -> f64 {
    let s = |e0: f64, e1: f64| {
        let t = ((sun_y - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // (by the sun's height: the haze and the greying belong to the sunset, and the blue
    // hour keeps its blue: from about 1 degree up, gone by 2 down)
    s(-0.035, 0.0175) * (1.0 - s(0.08, 0.30))
}

/// `Sky::natural` for a frame. x and z are stepped in 64ths, so the sky
/// tables they key are not rebuilt for every small move of the sun.
pub fn uniform(sun_y: f64) -> [f32; 4] {
    let step = |v: f64| ((v * 64.0).round() / 64.0) as f32;
    let all = strength("natural_twilight", twilight_on()).min(1.0) as f64;
    let t = all * low_sun_weight(sun_y);
    let level = strength("true_sky_level", sky_level_on()).min(1.0) as f64;
    [step(t), strength("fog_billows", billows_on()), step(level), step(all)]
}

/// The lamps' channel gains at `k` of the balance (0: none) for a dominant
/// lamp of linear colour `lamp`; w is `k`.
pub fn gains(lamp: [f64; 3], k: f64) -> [f32; 4] {
    if k <= 0.0 {
        return [1.0, 1.0, 1.0, 0.0];
    }
    let g = lamp.map(|c| c.max(1e-3).powf(-k));
    let y = eo_look::math::luminance([lamp[0] * g[0], lamp[1] * g[1], lamp[2] * g[2]]) / eo_look::math::luminance(lamp);
    [(g[0] / y) as f32, (g[1] / y) as f32, (g[2] / y) as f32, k as f32]
}

/// `Sky::lamp_wb` for a frame.
pub fn lamp_gains() -> [f32; 4] {
    let k = strength("lamp_white", lamp_white_on()).min(1.0) as f64 * LAMP_WHITE_SHARE;
    gains(eo_sky::lights::led_street_lamp_color(), k)
}

/// `c` under the lamps' gains at its own luminance (the shaders' `lt_white`).
pub fn balanced(c: [f64; 3], g: [f32; 4]) -> [f64; 3] {
    if g[3] <= 0.0 {
        return c;
    }
    let b = [c[0] * g[0] as f64, c[1] * g[1] as f64, c[2] * g[2] as f64];
    let k = eo_look::math::luminance(c) / eo_look::math::luminance(b).max(1e-9);
    b.map(|v| v * k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_sky_switches_read_the_last_form() {
        let on = |a: &[&str]| requested(a.iter(), TWILIGHT);
        assert!(!on(&[]));
        assert!(on(&["--natural-twilight"]));
        assert!(!on(&["--natural-twilight", "--no-natural-twilight"]));
        assert!(!on(&["--fog-billows"]));
        assert!(accepts("--no-fog-billows") && !accepts("--fog"));
        assert!(accepts("--true-sky-level") && accepts("--no-lamp-white-balance"));
        assert!(accepts("--dusk-contrast") && accepts("--no-low-sun-balance"));
        assert!(accepts("--station-rider-light") && accepts("--lamp-pool-gaps") && accepts("--real-low-beam"));
    }

    #[test]
    fn natural_sky_leaves_the_high_sun_alone_and_is_off_by_default() {
        assert_eq!(low_sun_weight(0.5), 0.0);
        assert_eq!(low_sun_weight(0.03), 1.0);
        // the film's dusk, 1.7 degrees down: almost none of the sunset part
        assert!(low_sun_weight(-0.0295) < 0.05);
        assert_eq!(low_sun_weight(-0.05), 0.0);
        let _toggles = crate::lab::test_toggles();
        assert_eq!(uniform(0.0), [0.0; 4]);
        assert_eq!(extra(), [0.0; 4]);
        assert_eq!(low_beam_cd(20_000.0), 20_000.0);
        assert_eq!(lamp_gains(), [1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn natural_sky_lamp_balance_keeps_each_lamps_light() {
        let led = eo_sky::lights::led_street_lamp_color();
        let g = gains(led, 0.8);
        let y = eo_look::math::luminance;
        for c in [led, eo_sky::cine_lamps::LampTint::Sodium.colour()] {
            let b = balanced(c, g);
            assert!((y(b) - y(c)).abs() < 1e-6, "luminance");
            assert!(b[2] / b[0] > c[2] / c[0], "bluer");
        }
        let (led, na) = (balanced(led, g), balanced(eo_sky::cine_lamps::LampTint::Sodium.colour(), g));
        assert!(na[2] / na[0] < led[2] / led[0], "sodium stays the warmer");
    }

    #[test]
    fn natural_sky_dusk_follows_the_twilight_and_leaves_day_and_night() {
        assert_eq!(fill_factor(10.0, 0.4, 1.0), 1.0);
        assert_eq!(fill_factor(-15.0, 0.09, 1.0), 1.0);
        assert_eq!(fill_factor(-1.69, 0.18, 0.0), 1.0);
        // the film's dusk: the fill 0.18 comes down to 0.31 x 112 / 490 lx
        let k = fill_factor(-1.69, 0.18, 1.0);
        assert!((0.3..0.5).contains(&k), "{k}");
        // never up
        assert_eq!(fill_factor(-4.0, 0.01, 1.0), 1.0);
        assert_eq!(meter_lift(3.0, 30.0, 1.0), 3.0);
        assert_eq!(meter_lift(3.0, -1.69, 1.0), DUSK_LIFT_EV);
        assert_eq!(meter_lift(0.1, -1.69, 1.0), 0.1);
    }

    #[test]
    fn natural_sky_low_sun_balance_leaves_night_and_noon() {
        let now = [0.15, 0.45];
        assert_eq!(warm_balance(now, -6.0, 1.0), now);
        assert_eq!(warm_balance(now, 60.0, 1.0), now);
        assert_eq!(warm_balance(now, 10.0, 0.0), now);
        assert_eq!(warm_balance(now, 10.0, 1.0), [LOW_SUN_WARM_DEGREE, LOW_SUN_WB_LIMIT]);
        assert_eq!(warm_balance([0.8, 0.45], 10.0, 1.0)[0], 0.8);
    }
}
