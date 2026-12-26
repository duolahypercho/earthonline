//! `--long-reflections` (off by default): every lamp over the water throws its
//! broken column, bridge lamps and necklace lights included. Read by
//! `glitter_vs` / `glitter_fs` (sky_fx.wgsl) through `SF_LONG_REFLECTIONS`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--long-reflections", "--no-long-reflections"];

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
}
