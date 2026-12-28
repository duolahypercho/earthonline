//! (`--people-surface`, off by default, with `--people-variety`) Clothes reflect
//! as cloth does: no dyed cloth under 0.035 linear (a black that reads as a
//! hole in the frame at night) and none over 0.50 (a white that reads as a
//! lamp); in rain, what faces the sky on the crowd darkens and takes a gloss.

pub const SWITCHES: [&str; 2] = ["--people-surface", "--no-people-surface"];
const WET_OFF: &str = "const SF_PEOPLE_WET: bool = false;";
const WET_ON: &str = "const SF_PEOPLE_WET: bool = true;";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    let on = std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == SWITCHES[0]);
    crate::lab::toggle_bool("people_surface", on)
}

/// The agents' draw text with the rain on people turned on or left.
pub(crate) fn draw(source: String, on: bool) -> String {
    if on { source.replacen(WET_OFF, WET_ON, 1) } else { source }
}

const FEET_OFF: &str = "const PK_ROOM_FEET: bool = false;";
const FEET_ON: &str = "const PK_ROOM_FEET: bool = true;";

/// The capsules' text with a room's floor darkened at the feet, or left.
pub(crate) fn contact(source: String, on: bool) -> String {
    if on { source.replacen(FEET_OFF, FEET_ON, 1) } else { source }
}

/// The wardrobe's text with the cloth's range narrowed or left.
pub(crate) fn wardrobe(source: String, on: bool) -> String {
    let source = eo_agents::unique::wardrobe(source); // (`--people-unique`)
    if !on {
        return source;
    }
    source
        .replace("const PEOPLE_CLOTH_DARKEST: f32 = 0.0;", "const PEOPLE_CLOTH_DARKEST: f32 = 0.035;")
        .replace("const PEOPLE_CLOTH_LIGHTEST: f32 = 8.0;", "const PEOPLE_CLOTH_LIGHTEST: f32 = 0.50;")
}

#[cfg(test)]
mod tests {
    #[test]
    fn people_surface_turns_its_constants() {
        let draw = include_str!("agents_draw.wgsl");
        assert_eq!(draw.matches(super::WET_OFF).count(), 1);
        assert_eq!(super::draw(draw.into(), false), draw);
        let feet = include_str!("people_capsules.wgsl");
        assert_eq!(super::contact(feet.into(), false), feet);
        assert!(super::contact(feet.into(), true).contains(super::FEET_ON));
        let cloth = include_str!("wardrobe.wgsl");
        assert_eq!(super::wardrobe(cloth.into(), false), cloth);
        let on = super::wardrobe(cloth.into(), true);
        assert!(on.contains("PEOPLE_CLOTH_DARKEST: f32 = 0.035;") && on.contains("PEOPLE_CLOTH_LIGHTEST: f32 = 0.50;"));
    }
}
