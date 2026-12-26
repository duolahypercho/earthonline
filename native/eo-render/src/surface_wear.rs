//! Surfaces' age where it shows at arm's and at street length, each behind
//! its own switch, all off unless asked:
//!
//! - `--deck-wear` (draw.wgsl `lm_deck_wear`): a bridge deck as a road in use.
//!   Grey aged asphalt, polished wheel paths, the drip line down each lane,
//!   sealed cracks and paving seams, repair patches, chipped lane paint and a
//!   stained footway. No geometry changes.
//! - `--steel-plates` (landmarks_surface.wgsl `lm_steel_plates`): painted
//!   bridge steel as riveted plates. Staggered seams, one tone per plate,
//!   splice bands with their rivet rows and run-off, and less of the scan's
//!   cloudy mottle.
//! - `--station-wear` (draw.wgsl `st_wear`): a station's concrete without the
//!   scan's repeated blotches, with form panels and tie holes, stains, run-off,
//!   scuffs and gum where each would be, and a trodden platform edge.
//! - `--pave-wear` (cc0.wgsl `pv_wear`): every street footway, ramp, kerb top
//!   and footway plaza as walked on: grey not tan, each slab its own tone,
//!   repairs, stains, gum, dirt in the joints and a polished walking line.

/// The switches, for the parsers and the switch list.
pub const SWITCHES: [&str; 8] = ["--deck-wear", "--no-deck-wear", "--steel-plates", "--no-steel-plates", "--station-wear", "--no-station-wear", "--pave-wear", "--no-pave-wear"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// The last of the two forms on the command line wins; neither: off.
fn chosen<'a>(args: impl Iterator<Item = &'a str>, on: &str, off: &str) -> bool {
    args.fold(false, |v, a| if a == on { true } else if a == off { false } else { v })
}

fn from_command_line(on: &str, off: &str) -> bool {
    let args: Vec<String> = std::env::args().collect();
    chosen(args.iter().map(String::as_str), on, off)
}

pub fn deck_wear() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--deck-wear", "--no-deck-wear"))
}

pub fn steel_plates() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--steel-plates", "--no-steel-plates"))
}

pub fn station_wear() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--station-wear", "--no-station-wear"))
}

pub fn pave_wear() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--pave-wear", "--no-pave-wear"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_wear_is_off_unless_asked_and_the_last_form_wins() {
        let pick = |a: &[&str]| chosen(a.iter().copied(), "--deck-wear", "--no-deck-wear");
        assert!(!pick(&["eo-app", "--play-look"]));
        assert!(pick(&["--deck-wear"]));
        assert!(!pick(&["--deck-wear", "--no-deck-wear"]));
        assert!(pick(&["--no-deck-wear", "--deck-wear"]));
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--deck"));
    }
}
