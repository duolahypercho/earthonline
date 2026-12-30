//! The bay's surface in normal play, each off by default (water.wgsl reads
//! them through `W_WAVE_REFL`, `W_BAY_SPM` and `W_SEA_PATCHES`):
//!
//! - `--wave-reflections`: a building's image is found by the tilted waves
//!   round the flat mirror's outline, not only inside it, so it breaks into
//!   dashes where the flat mirror left a straight edge.
//! - `--bay-colour`: the water-leaving reflectance of a turbid estuary at
//!   about 20 g/m3 of suspended matter.
//! - `--sea-patches`: gusts and slicks 20 to 200 m across.
//! - `--break-peel`: the surf strip's breakers peel along the crest in
//!   sections, with a face, torn foam and self-shade.
//! - `--foam-lace`: within about 20 m, foam breaks into a lace of thin strands
//!   round holes and the water takes centimetre ripples. Carried in the water
//!   uniform (`particles.w`), so the lab's `foam_lace` toggle turns it too.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 10] = ["--wave-reflections", "--no-wave-reflections", "--bay-colour", "--no-bay-colour", "--sea-patches", "--no-sea-patches", "--foam-lace", "--no-foam-lace", "--break-peel", "--no-break-peel"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Values selected by the launch arguments, before live edits.
pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> + '_ {
    SWITCHES.chunks_exact(2).zip(from_args(args)).map(|(p, on)| (&p[0][2..], on))
}

fn from_args(args: &[String]) -> [bool; 5] {
    [0, 2, 4, 6, 8].map(|i| crate::facade::last_switch(args, SWITCHES[i], SWITCHES[i + 1]))
}

/// The water uniform's foam lace switch, this frame (`--foam-lace`, or the
/// lab's `foam_lace` toggle).
pub fn foam_lace() -> f32 {
    crate::lab::toggle_u32("foam_lace", read()[3] as u32).min(1) as f32
}

fn read() -> [bool; 5] {
    static ON: OnceLock<[bool; 5]> = OnceLock::new();
    *ON.get_or_init(|| from_args(&std::env::args().collect::<Vec<_>>()))
}

/// The water shaders' constants.
pub fn wgsl_constants() -> String {
    let [refl, colour, patches, _, peel] = read();
    format!("const W_WAVE_REFL: bool = {refl};\nconst W_BAY_SPM: bool = {colour};\nconst W_SEA_PATCHES: bool = {patches};\nconst W_BREAK_PEEL: bool = {peel};\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bay_switches_are_off_unless_asked_and_apart() {
        let line = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert_eq!(from_args(&line("eo-app")), [false; 5]);
        assert_eq!(from_args(&line("eo-app --bay-colour")), [false, true, false, false, false]);
        assert_eq!(from_args(&line("eo-app --wave-reflections --sea-patches --no-sea-patches")), [true, false, false, false, false]);
        assert_eq!(from_args(&line("eo-app --foam-lace")), [false, false, false, true, false]);
        assert!(SWITCHES.iter().all(|s| accepts(s)));
    }
}
