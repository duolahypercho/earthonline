//! The bay's surface in normal play, each off by default (water.wgsl reads
//! them through `W_WAVE_REFL`, `W_BAY_SPM` and `W_SEA_PATCHES`):
//!
//! - `--wave-reflections`: a building's image is found by the tilted waves
//!   round the flat mirror's outline, not only inside it, so it breaks into
//!   dashes where the flat mirror left a straight edge.
//! - `--bay-colour`: the water-leaving reflectance of a turbid estuary at
//!   about 20 g/m3 of suspended matter.
//! - `--sea-patches`: gusts and slicks 20 to 200 m across.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 6] = ["--wave-reflections", "--no-wave-reflections", "--bay-colour", "--no-bay-colour", "--sea-patches", "--no-sea-patches"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn from_args(args: &[String]) -> [bool; 3] {
    [0, 2, 4].map(|i| crate::facade::last_switch(args, SWITCHES[i], SWITCHES[i + 1]))
}

fn read() -> [bool; 3] {
    static ON: OnceLock<[bool; 3]> = OnceLock::new();
    *ON.get_or_init(|| from_args(&std::env::args().collect::<Vec<_>>()))
}

/// The water shaders' constants.
pub fn wgsl_constants() -> String {
    let [refl, colour, patches] = read();
    format!("const W_WAVE_REFL: bool = {refl};\nconst W_BAY_SPM: bool = {colour};\nconst W_SEA_PATCHES: bool = {patches};\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bay_switches_are_off_unless_asked_and_apart() {
        let line = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert_eq!(from_args(&line("eo-app")), [false; 3]);
        assert_eq!(from_args(&line("eo-app --bay-colour")), [false, true, false]);
        assert_eq!(from_args(&line("eo-app --wave-reflections --sea-patches --no-sea-patches")), [true, false, false]);
        assert!(SWITCHES.iter().all(|s| accepts(s)));
    }
}
