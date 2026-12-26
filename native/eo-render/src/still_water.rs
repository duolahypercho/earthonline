//! `--still-water` (off by default): enclosed inland water reflects like a
//! pond, not like a rippled sea. Read by the park lake shaders through
//! `SF_STILL_WATER` (park_materials.wgsl `park_littoral`, look_light.wgsl
//! `lk_lagoon_fresnel`):
//!
//! - the drawn surface slope (waves plus the live ripple solver) is soft
//!   limited by the basin's openness, so no patch tilts its reflection into
//!   unrelated sky;
//! - no surf foam on a pond;
//! - the Palace lagoon reflects water's own Fresnel share, without the wider
//!   grazing lobe it had.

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
