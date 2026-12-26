//! City-wide sky and night-light rules matched to photographs, all off unless asked for.
//!
//! `--natural-twilight`: with the sun low the spectral sky tables
//! (sky_atmo_luts.wgsl `at_sp_agx_grade`) boosted chroma by about 1.5 and
//! painted a tangerine horizon and a sapphire blue hour, over air with 85 % of
//! its aerosol taken out. Twin Peaks photographs at sunset and dusk
//! (2016-08-28, 2006-10-27, Wikimedia Commons) show a pale peach to pink
//! horizon over blue-grey haze. The switch keeps more of the weather's own
//! aerosol and fades those grades out. It acts only with the sun under about
//! 17 degrees; midday is unchanged.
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
//! Strengths reach the shaders in `Sky::natural` (x twilight, y billows, z sky
//! level) and `Sky::lamp_wb` (the lamps' channel gains), and the lab sets them
//! with the toggles `natural_twilight`, `fog_billows`, `true_sky_level`,
//! `lamp_white` and `dusk_contrast` (percent).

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

pub fn accepts(arg: &str) -> bool {
    [TWILIGHT, BILLOWS, SKY_LEVEL, LAMP_WHITE, DUSK].iter().any(|p| p.contains(&arg))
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

fn strength(toggle: &str, on: bool) -> f32 {
    crate::lab::toggle_u32(toggle, if on { 100 } else { 0 }).min(200) as f32 / 100.0
}

/// How much of the twilight rule the hour takes, by the sine of the sun's
/// altitude: all of it from deep dusk to about 5 degrees up, none above 17.
pub fn low_sun_weight(sun_y: f64) -> f64 {
    let s = |e0: f64, e1: f64| {
        let t = ((sun_y - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    s(-0.22, -0.16) * (1.0 - s(0.08, 0.30))
}

/// `Sky::natural` for a frame. x and z are stepped in 64ths, so the sky
/// tables they key are not rebuilt for every small move of the sun.
pub fn uniform(sun_y: f64) -> [f32; 4] {
    let step = |v: f64| ((v * 64.0).round() / 64.0) as f32;
    let t = strength("natural_twilight", twilight_on()).min(1.0) as f64 * low_sun_weight(sun_y);
    let level = strength("true_sky_level", sky_level_on()).min(1.0) as f64;
    [step(t), strength("fog_billows", billows_on()), step(level), 0.0]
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
        assert!(accepts("--dusk-contrast"));
    }

    #[test]
    fn natural_sky_leaves_the_high_sun_alone_and_is_off_by_default() {
        assert_eq!(low_sun_weight(0.5), 0.0);
        assert_eq!(low_sun_weight(0.0), 1.0);
        assert_eq!(low_sun_weight(-0.4), 0.0);
        let _toggles = crate::lab::test_toggles();
        assert_eq!(uniform(0.0), [0.0; 4]);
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
}
