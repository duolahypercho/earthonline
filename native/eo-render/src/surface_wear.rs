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
//! - `--dry-ground` (scene.rs terrain colours): ground with no lidar return
//!   that stands above the shore is land, not the sea bed's dark green.
//! - `--bridge-chamfers` (eo-landmarks golden_gate.rs, which reads it): the
//!   tower openings' corners clipped clean in place of stacked boxes.
//! - `--road-age` (cc0.wgsl `ra_road`, `ra_paint`): city carriageways in use:
//!   wheel paths, drip and parking oil, sealed cracks, patches, worn paint.
//! - `--zip-barrier` (eo-landmarks bridge_roads.rs, which reads it): the Golden
//!   Gate's movable median as separate hinged units.
//! - `--garage-aprons` (eo-street street_dress.rs, which reads it): a kerb cut
//!   and a marked apron at every house's garage door.
//! - `--kerb-marks` (cc0_decals.rs `kerb_marks`): painted kerb zones, house
//!   numbers on the kerb and sewer vent lids, near the camera.
//! - `--true-roofs` (eo-kit roof_measured.rs, which reads it): every roof its
//!   own measured colour.
//! - `--side-walls` (eo-kit side_walls.rs, which reads it): side and rear faces
//!   in their own plainer finish.
//! - `--far-shore-lights` (far_shore_lights.rs, which reads it): lamps on the far
//!   land outside the city data.
//! - `--paint-weather` (landmarks_surface.wgsl `lm_paint_weather`): painted steel
//!   bleached, patched, streaked and rusting.
//! - `--stucco-age` (cc0.wgsl `sa_stucco`): patching, base dirt, run-off, cracks.
//! - `--palace-tones` (eo-landmarks palace): the dome a dull orange.
//! - `--iron-covers` (cc0.wgsl, mesh_decals.rs): manholes at their real size in
//!   dark worn iron; the centre-line mesh manholes left out.
//! - `--beach-marks` (shore_surface.wgsl `lm_beach_marks`): wet swash band,
//!   drier sand above it, strand lines, patches, footprints and tyre tracks.

/// The switches, for the parsers and the switch list.
pub const SWITCHES: [&str; 36] = ["--deck-wear", "--no-deck-wear", "--steel-plates", "--no-steel-plates", "--station-wear", "--no-station-wear", "--pave-wear", "--no-pave-wear", "--dry-ground", "--no-dry-ground", "--bridge-chamfers", "--no-bridge-chamfers", "--road-age", "--no-road-age", "--zip-barrier", "--no-zip-barrier", "--garage-aprons", "--no-garage-aprons", "--kerb-marks", "--no-kerb-marks", "--true-roofs", "--no-true-roofs", "--side-walls", "--no-side-walls", "--far-shore-lights", "--no-far-shore-lights", "--beach-marks", "--no-beach-marks", "--iron-covers", "--no-iron-covers", "--paint-weather", "--no-paint-weather", "--stucco-age", "--no-stucco-age", "--palace-tones", "--no-palace-tones"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg) || crate::carried_history::accepts(arg)
}

/// Values selected by the launch arguments, before live edits.
pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> + '_ {
    SWITCHES.chunks_exact(2).map(|p| (&p[0][2..], chosen(args.iter().map(String::as_str), p[0], p[1])))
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

/// (`--beach-marks`)
pub fn beach_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--beach-marks", "--no-beach-marks"))
}

/// (`--iron-covers`)
pub fn iron_covers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--iron-covers", "--no-iron-covers"))
}

/// (`--paint-weather`)
pub fn paint_weather() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--paint-weather", "--no-paint-weather"))
}

/// (`--stucco-age`)
pub fn stucco_age() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--stucco-age", "--no-stucco-age"))
}

pub fn station_wear() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--station-wear", "--no-station-wear"))
}

pub fn pave_wear() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--pave-wear", "--no-pave-wear"))
}

pub fn dry_ground() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--dry-ground", "--no-dry-ground"))
}

/// Land this far over the sea is not under water, lidar return or none.
pub const DRY_ABOVE_SEA_M: f64 = 1.5;

/// Whether a terrain point takes the under-water tint: no lidar ground there
/// and, with `dry`, ground no higher than the shore.
pub fn reads_as_water(lidar: bool, dry: bool, ground_y: f64) -> bool {
    !lidar && !(dry && ground_y > eo_water::SEA_LEVEL_Y + DRY_ABOVE_SEA_M)
}

pub fn road_age() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--road-age", "--no-road-age"))
}

pub fn kerb_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| from_command_line("--kerb-marks", "--no-kerb-marks"))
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
        let high = eo_water::SEA_LEVEL_Y + 20.0;
        assert!(reads_as_water(false, false, high), "off: as before");
        assert!(!reads_as_water(false, true, high), "a city block with no return is land");
        assert!(reads_as_water(false, true, eo_water::SEA_LEVEL_Y - 3.0), "the bay stays water");
        assert!(!reads_as_water(true, false, high));
        use crate::cc0_decals::{KERB_BLUE, KERB_GREEN, KERB_WHITE, KERB_YELLOW, kerb_colour_for};
        assert_eq!(kerb_colour_for("theatre", "yes"), Some(KERB_WHITE));
        assert_eq!(kerb_colour_for("", "hotel"), Some(KERB_WHITE));
        assert_eq!(kerb_colour_for("cafe", "yes"), Some(KERB_GREEN));
        assert_eq!(kerb_colour_for("", "retail"), Some(KERB_YELLOW));
        assert_eq!(kerb_colour_for("library", "yes"), Some(KERB_BLUE));
        assert_eq!(kerb_colour_for("", "house"), None);
        const { assert!(crate::cc0_decals::COVER_CLEAR_M >= 3.0) };
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--deck"));
    }
}
