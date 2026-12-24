//! (`--indoor-meter`, off by default; `--no-indoor-meter`) One camera meter for every interior: a
//! room, a shop, a home, a covered garage or a station. The camera reads what the eye stands in,
//! at any hour: the middle of the frame's own light at middle grey, as a reflected-light meter does
//! (ISO 2720), with the reach to open in a lamp-lit room by day and to stop down in a lit room at
//! night. Outdoors nothing changes, and a garage or a station keeps its own look.
//!
//! Where the eye is comes from what the engine already knows: the interior volumes
//! (`InteriorVolume::meter_share`), the garages' decks and the stations' zones.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--indoor-meter", "--no-indoor-meter"];

/// The shares of the frame's light the meter averages between: a covered deck's.
pub const WINDOW: [f64; 2] = crate::cine_post::CAM_GARAGE_INDOOR_WINDOW;
/// EV against middle grey: none, the average is put there (ISO 2720).
pub const COMP_EV: f64 = 0.0;
/// How far the meter may open over the hour's outdoor exposure, EV: a covered deck's by day, the
/// street's own at night, so a room with its lamps off stays dark.
pub fn lift_ev(sun_alt_deg: f64) -> f64 {
    let night = crate::cine_post::camera_params(-90.0).max_lift_ev;
    night + (crate::cine_post::CAM_GARAGE_INDOOR_LIFT_EV - night) * crate::cine_post::day_share(sun_alt_deg)
}
/// How far it may stop down under the night street's: log2 of the 300 lx EN 12464-1 asks for at a
/// counter over the 9 lx mean of a pedestrian-busy local street (IES RP-8).
pub const CUT_EV: f64 = 5.06;
/// Metres in from an open side over which the meter turns from the street to the room.
/// estimate: a step, so nothing jumps in a doorway.
pub const STEP_M: f32 = 0.5;

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// `--indoor-meter`, or a live A/B job's `indoor_meter` (lab.rs).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("indoor_meter", on)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interior_volumes::*;

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--indoor-meter"]) && !a(&["--indoor-meter", "--no-indoor-meter"]));
    }

    /// A step in from the open front is the room, a closed wall takes nothing from it, and outside,
    /// above and below it is the street.
    #[test]
    fn the_eye_is_in_the_room_a_step_from_its_open_side() {
        let v = InteriorVolume::from_basis([10.0, 20.0], [0.0, 1.0], [1.0, 0.0], [5.0, 7.0], 6.0, 9.7, IV_SEAL_SKY)
            .unwrap()
            .with_portal(1.0, 3.0, IV_PORTAL_FRONT, 2.4);
        // across is +z, in from the front is +x
        let at = |across: f32, inward: f32, y: f32| v.meter_share([10.0 + inward, y, 20.0 + across]);
        assert_eq!(at(2.5, -0.1, 7.6), 0.0);
        assert!((at(2.5, STEP_M / 2.0, 7.6) - 0.5).abs() < 1e-5);
        assert_eq!(at(2.5, 1.0, 7.6), 1.0);
        assert_eq!(at(0.05, 6.9, 7.6), 1.0);
        assert_eq!((at(2.5, 1.0, 5.0), at(2.5, 1.0, 10.0), at(5.1, 1.0, 7.6)), (0.0, 0.0, 0.0));
    }
}
