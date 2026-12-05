//! Real stature: the drawn adults stand at the mean height of US adults of
//! their sex in shoes, so a person beside a 1:1 building (a 2.03 m door, a
//! 2.67 m storey) is as tall against it as a person in the street is.
//!
//! The authored Rocketbox avatars are taller than that (the women 1.72 to
//! 1.77 m, the men 1.80 to 1.87 m, shoes and hair included); each adult is
//! drawn `adult_factor` times its authored size, so its drawn height (shoes
//! and hair included) is the mean stature of its sex plus its shoes
//! (`drawn_height_m`: 1.64 m and 1.78 m). The crowd's own height spread
//! (`NPC_HEIGHT_SHAPE_RANGE`, +-4 %) still applies on top.
//!
//! **Source.** CDC / NCHS, *Anthropometric Reference Data for Children and
//! Adults: United States, August 2021 - August 2023* (Vital and Health
//! Statistics, Series 3, No. 50; tables 4, 8 and 12), as given on the CDC
//! FastStats page "Body Measurements": adults aged 20 and over, mean height
//! 68.9 in (men) and 63.5 in (women).
//! <https://www.cdc.gov/nchs/fastats/body-measurements.htm>,
//! <https://www.cdc.gov/nchs/data/series/sr_03/sr03-050.pdf>
//!
//! `--no-real-stature` draws the avatars at their authored size, as before.

use std::sync::OnceLock;

/// Metres per inch (exact).
const M_PER_IN: f64 = 0.0254;
/// Mean height of men aged 20 and over, inches (CDC / NCHS, above).
pub const MEN_MEAN_HEIGHT_IN: f64 = 68.9;
/// Mean height of women aged 20 and over, inches (CDC / NCHS, above).
pub const WOMEN_MEAN_HEIGHT_IN: f64 = 63.5;
/// The drawn height of a woman in shoes, metres: the barefoot mean above
/// (1.613 m) and about 3 cm of shoe (the owner's figure, 2026-12-03).
pub const WOMEN_DRAWN_M: f64 = 1.64;
/// The drawn height of a man in shoes, metres: the barefoot mean above
/// (1.750 m) and about 3 cm of shoe (the owner's figure, 2026-12-03).
pub const MEN_DRAWN_M: f64 = 1.78;
/// The authored heights `adult_factor` treats as an adult's (outside it, a
/// child or a body that is not a person: drawn as authored).
pub const ADULT_AUTHORED_M: (f64, f64) = (1.4, 2.2);

static REAL: OnceLock<bool> = OnceLock::new();

/// Whether adults are drawn at the mean stature (off with `--no-real-stature`).
pub fn real() -> bool {
    *REAL.get_or_init(|| !std::env::args().any(|a| a == "--no-real-stature"))
}

/// Set the switch before anything reads it (tests, tools).
pub fn set_real(on: bool) {
    let _ = REAL.set(on);
}

/// The mean height of an adult of that sex, metres.
pub fn mean_height_m(female: bool) -> f64 {
    if female { WOMEN_MEAN_HEIGHT_IN * M_PER_IN } else { MEN_MEAN_HEIGHT_IN * M_PER_IN }
}

/// The drawn height of an adult of that sex in shoes, metres (the avatars'
/// authored heights include their shoes).
pub fn drawn_height_m(female: bool) -> f64 {
    if female { WOMEN_DRAWN_M } else { MEN_DRAWN_M }
}

/// The scale that brings an adult authored `authored_m` tall (in shoes) to
/// the drawn height of its sex: 1.0 with `--no-real-stature`, or when
/// `authored_m` is not an adult's.
pub fn adult_factor(authored_m: f64, female: bool) -> f64 {
    if !real() || !(ADULT_AUTHORED_M.0..=ADULT_AUTHORED_M.1).contains(&authored_m) {
        return 1.0;
    }
    drawn_height_m(female) / authored_m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_means_are_the_cdc_figures_in_metres() {
        assert!((mean_height_m(false) - 1.75006).abs() < 1e-5);
        assert!((mean_height_m(true) - 1.6129).abs() < 1e-5);
    }

    #[test]
    fn the_drawn_heights_are_the_means_in_shoes() {
        // about 3 cm of shoe over the barefoot means
        for f in [true, false] {
            let shoes = drawn_height_m(f) - mean_height_m(f);
            assert!((0.025..=0.035).contains(&shoes), "{shoes}");
        }
        assert_eq!((drawn_height_m(true), drawn_height_m(false)), (1.64, 1.78));
    }

    #[test]
    fn an_authored_adult_comes_to_the_mean_and_anything_else_stays() {
        set_real(true);
        // the player's body (female-adult-01, 1.74 m) and a man of 1.82 m
        assert!((1.74 * adult_factor(1.74, true) - 1.64).abs() < 1e-9);
        assert!((1.82 * adult_factor(1.82, false) - 1.78).abs() < 1e-9);
        assert!(adult_factor(1.74, true) < 0.95 && adult_factor(1.82, false) > 0.97);
        assert_eq!(adult_factor(1.1, true), 1.0, "a child is drawn as authored");
        assert_eq!(adult_factor(f64::NAN, false), 1.0);
    }
}
