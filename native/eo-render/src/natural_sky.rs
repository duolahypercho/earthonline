//! Two city-wide sky rules matched to photographs, both off unless asked for.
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
//! Strengths reach the shaders in `Sky::natural` (x twilight, y billows), and
//! the lab sets them with the toggles `natural_twilight` and `fog_billows`
//! (percent).

use std::sync::OnceLock;

/// `[on, off]` of the two switches.
pub const TWILIGHT: [&str; 2] = ["--natural-twilight", "--no-natural-twilight"];
/// See `TWILIGHT`.
pub const BILLOWS: [&str; 2] = ["--fog-billows", "--no-fog-billows"];

pub fn accepts(arg: &str) -> bool {
    TWILIGHT.contains(&arg) || BILLOWS.contains(&arg)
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

/// `Sky::natural` for a frame. x is stepped in 64ths, so the sky tables it
/// keys are not rebuilt for every small move of the sun.
pub fn uniform(sun_y: f64) -> [f32; 4] {
    let t = strength("natural_twilight", twilight_on()).min(1.0) as f64 * low_sun_weight(sun_y);
    [((t * 64.0).round() / 64.0) as f32, strength("fog_billows", billows_on()), 0.0, 0.0]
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
    }

    #[test]
    fn natural_sky_leaves_the_high_sun_alone_and_is_off_by_default() {
        assert_eq!(low_sun_weight(0.5), 0.0);
        assert_eq!(low_sun_weight(0.0), 1.0);
        assert_eq!(low_sun_weight(-0.4), 0.0);
        let _toggles = crate::lab::test_toggles();
        assert_eq!(uniform(0.0), [0.0; 4]);
    }
}
