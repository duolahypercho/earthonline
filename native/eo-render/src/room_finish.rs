//! (`--room-finish`, off by default; `--no-room-finish`) A room keeps its own finish. The city's
//! surface shader dresses every wall of a building, and every model, as a facade: a dark granite
//! plinth over the first metre with a joint each 1.2 m, a string course each storey, a coping, soot
//! and rain under the sills, moss on what faces up, leak streaks, rust and bleached timber, panel
//! joints, and worn arrises 10 to 28 cm wide. Indoors that painted the plinth over a menu board
//! 1.16 m high, bands on the plaster, moss on the floor, and polished, noisy edges on every cup.
//!
//! With it, what faces into a room of a building (the interior volumes' boxes, `house_light.rs`)
//! is drawn with its own colour, roughness and relief alone. Outdoors nothing changes.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--room-finish", "--no-room-finish"];

/// `rf_indoors`, for the city's surface shader, after the interior volumes' own code.
pub fn wgsl() -> String {
    format!("\n// sf:INTERIOR_VOLUMES+\n{}\n// sf:end\n", crate::wgsl!("room_finish.wgsl"))
}

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// `--room-finish`, or a live A/B job's `room_finish` (lab.rs).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("room_finish", on)
}

/// `look.lx[21].w` while the interior volumes run (interior_volumes.wgsl `iv_enabled` reads over a
/// half, room_finish.wgsl `rf_on` over one and a half).
pub fn volumes_word(on: bool) -> f32 {
    if on { 2.0 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--room-finish"]) && !a(&["--room-finish", "--no-room-finish"]));
        assert!(volumes_word(false) > 0.5 && volumes_word(false) < 1.5 && volumes_word(true) > 1.5);
    }

    /// Every dressing of the facade asks whether the wall stands in a room, so none is left on one.
    #[test]
    fn no_facade_dressing_is_drawn_in_a_room() {
        let (cc0, draw) = (crate::wgsl!("cc0.wgsl"), crate::wgsl!("draw.wgsl"));
        for (src, gate) in [
            (cc0, "let bldg_ext = (kind == 5u || blender_ext) && !cc0_indoors;"),
            (cc0, "let is_urban_bldg = !cc0_indoors &&"),
            (cc0, "let dc_urban_bldg = !cc0_indoors &&"),
            (draw, "let pbr_bldg_wall = !cc0_wall_hit\n        && !cc0_indoors"),
            (draw, "&& CITY_CLASS != CITY_GLASS\n        && !cc0_indoors"),
            (draw, "// sf:EDGE_ROUND|ORGANIC_WARP+\n    if (!cc0_indoors) {"),
        ] {
            assert_eq!(src.matches(gate).count(), 1, "{gate}");
        }
        let set = draw.find("cc0_indoors = rf_on()").expect("the room is asked for");
        assert!(set < draw.find("let cc0_done =").unwrap(), "before the first surface that reads it");
    }
}
