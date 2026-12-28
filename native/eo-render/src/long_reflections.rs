//! `--long-reflections` (off by default): every lamp over the water throws its
//! broken column, bridge lamps and necklace lights included. Read by
//! `glitter_vs` / `glitter_fs` (sky_fx.wgsl) through `SF_LONG_REFLECTIONS`.
//!
//! `--wind-slopes` (off by default, with the above; the lab's `wind_slopes`
//! toggle): the columns' slope spread follows the wind the scene's own bay sea
//! is drawn with (eo-water `SeaState::bay`), in place of the two hand-set
//! numbers.
//! - At [`LAW_U`] m/s and above: Cox and Munk 1954, J. Opt. Soc. Am. 44, 838,
//!   clean sea, wind U (m/s): mean square slope along the wind 3.16e-3 U,
//!   across it 0.003 + 1.92e-3 U.
//! - At [`CALM_U`] (the sea state's least wind): 0.028 / 0.030, the spread a
//!   near-calm night photograph of the Bay Bridge implies (column 0.75 deg wide
//!   and 11 times as long, eye 5 m, lamps 70 m, 760 m off).
//! - Between: blended by wind speed. INFERRED: no published law found reaches
//!   0.03 near calm (Cox and Munk's offset is 0.055 across the wind with no
//!   wind, their slick-surface fit's 0.055 too; no fetch-limited mean square
//!   slope law with a zero at calm was found).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 4] = ["--long-reflections", "--no-long-reflections", "--wind-slopes", "--no-wind-slopes"];

/// The hand-set spread (rms) along and across the sight line.
pub const SET_SLOPE: [f32; 2] = [0.12, 0.05];
/// The photograph's spread at near calm, along and across the wind.
pub const PHOTO_SLOPE: [f32; 2] = [0.028, 0.030];
/// The wind (m/s) of the photograph's end of the blend, and of the law's.
pub const CALM_U: f32 = 0.5;
pub const LAW_U: f32 = 5.0;

/// Cox and Munk's rms slopes at wind `u`: along the wind, across it.
pub fn cox_munk(u: f32) -> [f32; 2] {
    [(3.16e-3 * u).sqrt(), (0.003 + 1.92e-3 * u).sqrt()]
}

/// The wind's spread at `u` m/s, the air moving toward `dir` (radians from x
/// (east) toward z (south)): rms along the wind, across it, the wind's x and z.
pub fn spread(u: f32, dir: f32) -> [f32; 4] {
    let t = ((u - CALM_U) / (LAW_U - CALM_U)).clamp(0.0, 1.0);
    let law = cox_munk(u.max(LAW_U));
    let mix = |k: usize| PHOTO_SLOPE[k] + (law[k] - PHOTO_SLOPE[k]) * t;
    [mix(0), mix(1), dir.cos(), dir.sin()]
}

/// The rms slopes along and across the sight line `line` (unit, x z) with the
/// wind's `spread`, or the hand-set pair (sky_fx.wgsl `fx_slope`).
pub fn slopes(line: [f32; 2], wind: Option<[f32; 4]>) -> [f32; 2] {
    let Some([u, c, x, z]) = wind else {
        return SET_SLOPE;
    };
    let co = line[0] * x + line[1] * z;
    let si2 = (1.0 - co * co).max(0.0);
    [(u * u * co * co + c * c * si2).sqrt(), (u * u * si2 + c * c * co * co).sqrt()]
}

/// Whether the columns take the wind's spread now.
pub fn wind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let asked = *ON.get_or_init(|| crate::facade::last_switch(&std::env::args().collect::<Vec<_>>(), SWITCHES[2], SWITCHES[3]));
    crate::lab::toggle_u32("wind_slopes", asked as u32) != 0
}

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn from_args(args: &[String]) -> bool {
    crate::facade::last_switch(args, SWITCHES[0], SWITCHES[1])
}

fn cell() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(from_args(&args))
    })
}

/// Whether shaders built from now on have it.
pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_reflections_is_off_unless_asked_and_the_last_word_wins() {
        let line = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(!from_args(&line("eo-app")));
        assert!(from_args(&line("eo-app --long-reflections")));
        assert!(!from_args(&line("eo-app --long-reflections --no-long-reflections")));
        assert!(SWITCHES.iter().all(|s| accepts(s)));
    }

    #[test]
    fn the_winds_spread_runs_from_the_photograph_to_cox_and_munk() {
        let [u, c, ..] = spread(CALM_U, 0.0);
        assert_eq!([u, c], PHOTO_SLOPE);
        for wind in [LAW_U, 9.0] {
            let [u, c, ..] = spread(wind, 0.0);
            let law = cox_munk(wind);
            assert!((u - law[0]).abs() < 1e-6 && (c - law[1]).abs() < 1e-6, "{wind}: {u} {c}");
        }
        // rising with the wind all the way
        let widths: Vec<f32> = (0..20).map(|i| spread(i as f32 * 0.5, 0.0)[1]).collect();
        assert!(widths.windows(2).all(|w| w[1] >= w[0]), "{widths:?}");
        // along the wind the sight line takes the wind's own spread, across it they trade
        let w = spread(5.0, 0.0);
        let (a, b) = (slopes([1.0, 0.0], Some(w)), slopes([0.0, 1.0], Some(w)));
        assert!((a[0] - w[0]).abs() < 1e-6 && (a[1] - w[1]).abs() < 1e-6 && (b[0] - w[1]).abs() < 1e-6, "{a:?} {b:?}");
        assert_eq!(slopes([1.0, 0.0], None), SET_SLOPE);
    }
}
