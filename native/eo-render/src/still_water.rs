//! `--still-water` (off by default): the Palace lagoon is shaded by the same
//! path as every other park lake (park_materials.wgsl `park_littoral`, read
//! through `SF_STILL_WATER`): the shared lake waves, water's own Fresnel and
//! the lake's reflections, not the lagoon's private waves and grazing lobe.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--still-water", "--no-still-water"];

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

/// Whether shaders built from now on treat inland water as still.
pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_water_is_off_unless_asked_and_the_last_word_wins() {
        let line = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(!from_args(&line("eo-app")));
        assert!(from_args(&line("eo-app --still-water")));
        assert!(!from_args(&line("eo-app --still-water --no-still-water")));
        assert!(SWITCHES.iter().all(|s| accepts(s)));
    }
}
