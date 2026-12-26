//! `--rain-beads` (off by default): water stands in drops on wet car paint.
//! Read by the car fragment shader (agents_draw.wgsl) through `SF_RAIN_BEADS`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--rain-beads", "--no-rain-beads"];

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
    fn rain_beads_is_off_unless_asked_and_the_last_word_wins() {
        let line = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(!from_args(&line("eo-app")));
        assert!(from_args(&line("eo-app --rain-beads")));
        assert!(!from_args(&line("eo-app --rain-beads --no-rain-beads")));
        assert!(SWITCHES.iter().all(|s| accepts(s)));
    }
}
