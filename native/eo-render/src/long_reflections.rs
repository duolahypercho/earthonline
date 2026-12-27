//! `--long-reflections` (off by default): every lamp over the water throws its
//! broken column, bridge lamps and necklace lights included. Read by
//! `glitter_vs` / `glitter_fs` (sky_fx.wgsl) through `SF_LONG_REFLECTIONS`.
//!
//! `--wind-slopes` (off by default, with the above): the columns' slope spread
//! from a published law for the Bay's usual evening wind, in place of the two
//! hand-set numbers. Law: Cox and Munk 1954, J. Opt. Soc. Am. 44, 838, clean
//! sea, wind U (m/s): mean square slope along the wind 3.16e-3 U, across it
//! 0.003 + 1.92e-3 U. Wind: the mean of 18:00-22:00, all months 2022-2024, at
//! NOAA CO-OPS 9414290 (eo-water `data/golden-gate-climate.json`): 3.3 m/s,
//! from the west (258 degrees).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 4] = ["--long-reflections", "--no-long-reflections", "--wind-slopes", "--no-wind-slopes"];

/// The usual evening wind: speed (m/s) and the direction the air moves (x east, z south).
pub const EVENING_WIND: f32 = 3.3;
pub const EVENING_WIND_DIR: [f32; 2] = [0.978, 0.208];
/// The hand-set spread (rms) along and across the sight line.
pub const SET_SLOPE: [f32; 2] = [0.12, 0.05];

/// Cox and Munk's rms slopes at wind `u`: along the wind, across it.
pub fn cox_munk(u: f32) -> [f32; 2] {
    [(3.16e-3 * u).sqrt(), (0.003 + 1.92e-3 * u).sqrt()]
}

/// The rms slopes along and across the sight line `line` (unit, x z).
pub fn slopes(line: [f32; 2], wind: bool) -> [f32; 2] {
    if !wind {
        return SET_SLOPE;
    }
    let [u, c] = cox_munk(EVENING_WIND);
    let co = line[0] * EVENING_WIND_DIR[0] + line[1] * EVENING_WIND_DIR[1];
    let si2 = (1.0 - co * co).max(0.0);
    [(u * u * co * co + c * c * si2).sqrt(), (u * u * si2 + c * c * co * co).sqrt()]
}

/// sky_fx.wgsl with `fx_slope` giving the wind's spread.
pub fn wind_patch(src: &str) -> String {
    let set = "fn fx_slope(line: vec2<f32>) -> vec2<f32> {\n    return FX_STREAK_SLOPE;\n}";
    assert!(src.contains(set), "sky_fx.wgsl changed under --wind-slopes");
    let [u, c] = cox_munk(EVENING_WIND);
    src.replace(
        set,
        &format!(
            "fn fx_slope(line: vec2<f32>) -> vec2<f32> {{\n    let co = dot(line, vec2<f32>({:.3}, {:.3}));\n    let c2 = co * co;\n    let si2 = max(1.0 - c2, 0.0);\n    return sqrt(vec2<f32>({uu:.6} * c2 + {cc:.6} * si2, {uu:.6} * si2 + {cc:.6} * c2));\n}}",
            EVENING_WIND_DIR[0],
            EVENING_WIND_DIR[1],
            uu = u * u,
            cc = c * c,
        ),
    )
}

/// Whether shaders built from now on take the wind's spread.
pub fn wind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::facade::last_switch(&std::env::args().collect::<Vec<_>>(), SWITCHES[2], SWITCHES[3]))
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
    fn the_winds_spread_is_cox_and_munks() {
        let [u, c] = cox_munk(EVENING_WIND);
        assert!((u - 0.102).abs() < 0.001 && (c - 0.097).abs() < 0.001, "{u} {c}");
        // along the wind the sight line takes the wind's own spread, across it they trade
        let a = slopes(EVENING_WIND_DIR, true);
        let b = slopes([-EVENING_WIND_DIR[1], EVENING_WIND_DIR[0]], true);
        assert!((a[0] - u).abs() < 0.002 && (a[1] - c).abs() < 0.002 && (b[0] - c).abs() < 0.002, "{a:?} {b:?}");
        assert_eq!(slopes([1.0, 0.0], false), SET_SLOPE);
    }
}
