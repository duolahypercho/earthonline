//! `--lit-rain` (off by default): a falling drop is lit by the lamps and
//! headlamps near it, as a camera sees rain at night, instead of by one
//! constant lamp tint everywhere. Read by `rain_vs` (sky_fx.wgsl) through
//! `SF_LIT_RAIN`: the nearest ranked frame lights (`lights_rank`), each with
//! its cone and range, scattered forward far more strongly than sideways.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--lit-rain", "--no-lit-rain"];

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

/// Whether shaders built from now on light the rain by the frame's lights.
pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

/// The drops' strength (lab toggle `rain_strength`, per cent; 1 without the
/// switch).
pub fn strength() -> f32 {
    if on() { crate::lab::toggle_u32("rain_strength", 100).min(300) as f32 / 100.0 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lit_rain_is_off_unless_asked_and_the_last_word_wins() {
        let line = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(!from_args(&line("eo-app")));
        assert!(from_args(&line("eo-app --lit-rain")));
        assert!(!from_args(&line("eo-app --lit-rain --no-lit-rain")));
        assert!(SWITCHES.iter().all(|s| accepts(s)));
    }
}
