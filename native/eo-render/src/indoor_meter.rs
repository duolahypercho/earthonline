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
/// (`--indoor-reach`) The darkest average the meter still puts at middle grey in a room by day, cd/m2:
/// where the eye's day vision ends (CIE 191:2010: 0.005 to 5 cd/m2 is mesopic). A room under it looks
/// as dim as it is.
pub const DAY_VISION_CD_M2: f64 = 5.0;
/// (`--indoor-reach`) How far the meter may open in a room over the hour's outdoor exposure, EV: by day
/// until an average of `DAY_VISION_CD_M2` stands at middle grey, at night the street's own (`lift_ev`).
/// `exposure` is the hour's, `cd_per_unit` the renderer's unit in cd/m2. Without it a room had the
/// covered deck's 6.6 EV, which ends near 50 cd/m2 on a clear afternoon.
pub fn reach_ev(sun_alt_deg: f64, exposure: f64, cd_per_unit: f64) -> f64 {
    let night = crate::cine_post::camera_params(-90.0).max_lift_ev;
    let hour_cd_m2 = 0.18 * cd_per_unit / exposure.max(1e-30);
    let day = (hour_cd_m2 / DAY_VISION_CD_M2).log2().max(night);
    night + (day - night) * crate::cine_post::day_share(sun_alt_deg)
}
/// How far it may stop down under the night street's: log2 of the 300 lx EN 12464-1 asks for at a
/// counter over the 9 lx mean of a pedestrian-busy local street (IES RP-8).
pub const CUT_EV: f64 = 5.06;
/// Metres in from an open side over which the meter turns from the street to the room.
/// estimate: a step, so nothing jumps in a doorway.
pub const STEP_M: f32 = 0.5;

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
#[cfg(test)]
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// `--indoor-meter`, or a live A/B job's `indoor_meter` (lab.rs).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]));
    crate::lab::toggle_bool("indoor_meter", on)
}

/// `--indoor-reach` (off by default), with `--indoor-meter`: a room's own limit (`reach_ev`).
pub const REACH_SWITCHES: [&str; 2] = ["--indoor-reach", "--no-indoor-reach"];

fn reach_asked() -> bool {
    crate::room_base::part(crate::rt_gi::process_args(), REACH_SWITCHES[0], REACH_SWITCHES[1])
}

/// `--indoor-reach`, or a live A/B job's `indoor_reach` (lab.rs).
pub fn reach_on() -> bool {
    crate::lab::toggle_bool("indoor_reach", reach_asked())
}

/// The most the display opens (hyper_tonemap.wgsl): 7 EV, just over the covered deck's 6.6.
const DISPLAY_MOST: &str = "clamp(cam_state.gain, 0.015625, 128.0)";

/// (`--indoor-reach`) The display opens as far as the meter may (`cam0.z`, EV): at its own 7 EV a room
/// read at 9.8 was drawn 2.8 stops under. Every other limit is under 7 EV, so only a room's moves it.
pub(crate) fn reach_display(hyper: &mut String) {
    if reach_asked() || crate::lab::enabled() {
        reach_display_in(hyper);
    }
}

fn reach_display_in(hyper: &mut String) {
    assert_eq!(hyper.matches(DISPLAY_MOST).count(), 1, "--indoor-reach: missing or ambiguous `{DISPLAY_MOST}`");
    *hyper = hyper.replacen(DISPLAY_MOST, "clamp(cam_state.gain, 0.015625, max(128.0, exp2(cine.cam0.z)))", 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interior_volumes::*;

    /// By day the limit is a brightness, whatever the hour's exposure; at night it is the street's.
    #[test]
    fn a_room_by_day_is_read_down_to_the_end_of_day_vision() {
        let k = 100_000.0;
        for exposure in [0.3, 0.6, 2.4] {
            let shown = DAY_VISION_CD_M2 / k * exposure * reach_ev(40.0, exposure, k).exp2();
            assert!((shown - 0.18).abs() < 1e-9, "{exposure}: {shown}");
        }
        assert_eq!(reach_ev(-30.0, 0.6, k), lift_ev(-30.0));
        // a brighter exposure than the limit asks for closes nothing
        assert_eq!(reach_ev(40.0, 1e6, k), lift_ev(-90.0));
        // a clear afternoon: over the covered deck's
        assert!(reach_ev(29.5, 0.6093, k) > lift_ev(29.5) + 1.0);
    }

    /// What the meter opens to is what the display draws with: no second limit under it, and the
    /// limits of a deck, a station, a photo and the street stay where the display had its own.
    #[test]
    fn a_rooms_reach_is_not_cut_again_by_the_display() {
        use crate::cine_post::{CAM_GARAGE_INDOOR_LIFT_EV, CAM_PHOTO_METER_LIFT_EV, CAM_STATION_INDOOR_LIFT_EV, camera_params};
        for lift in [CAM_GARAGE_INDOOR_LIFT_EV, CAM_PHOTO_METER_LIFT_EV, CAM_STATION_INDOOR_LIFT_EV, camera_params(-90.0).max_lift_ev, camera_params(90.0).max_lift_ev] {
            assert!(lift.exp2() < 128.0, "{lift}");
        }
        assert!(reach_ev(29.5, 0.6093, 16_121.0).exp2() > 7.0 * 128.0);
        let text = crate::wgsl!("hyper_tonemap.wgsl");
        let mut on = text.to_string();
        reach_display_in(&mut on);
        assert!(on != text && !on.contains(DISPLAY_MOST) && on.contains("max(128.0, exp2(cine.cam0.z))"));
        let mut off = text.to_string();
        reach_display(&mut off);
        assert_eq!(off, text, "neither asked for nor in a lab");
    }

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

    /// Through a door, in and out, a centimetre at a time: what the camera takes for the room (its
    /// share, and the doorway's for the rest) has no step, and an eye that looks out at the street
    /// never takes the room's. For 30 cm outside any door it did, and the picture was eight times
    /// brighter from one frame to the next.
    #[test]
    fn a_door_is_no_step_whichever_way_one_looks() {
        // across is +z, in from the front is +x; the door may be hard by the side wall
        let v = InteriorVolume::from_basis([10.0, 20.0], [0.0, 1.0], [1.0, 0.0], [5.0, 7.0], 6.0, 9.7, IV_SEAL_SKY)
            .unwrap()
            .with_portal(0.0, 5.0, IV_PORTAL_FRONT, 2.4);
        for across in [0.3, 2.5] {
            for (turn, looks_in) in [(0.0f32, true), (0.3, true), (180.0, false), (150.0, false), (100.0, false)] {
                let forward = [turn.to_radians().cos(), 0.0, turn.to_radians().sin()];
                let at = |inward: f32| {
                    let eye = [10.0 + inward, 7.6, 20.0 + across];
                    let share = v.meter_share(eye);
                    (share, v.doorway_weight(eye, forward) * (1.0 - share))
                };
                let mut last = at(-7.0);
                for cm in -699..200 {
                    let now = at(cm as f32 / 100.0);
                    assert!((now.0 - last.0).abs() < 0.05 && (now.1 - last.1).abs() < 0.05, "across {across} turn {turn} at {cm} cm: {last:?} then {now:?}");
                    assert!(looks_in || now.1 == 0.0, "across {across} turn {turn} at {cm} cm: {now:?} looking away");
                    if looks_in && (-200..=0).contains(&cm) {
                        assert!(now.0 + now.1 > 0.95, "across {across} at {cm} cm: {now:?} looking in");
                    }
                    last = now;
                }
            }
        }
    }

    /// An eye at a door looking in takes the doorway's weight; looking away, far off or inside, none.
    #[test]
    fn an_eye_at_a_door_looks_into_the_room() {
        // across is +z, in from the front is +x
        let v = InteriorVolume::from_basis([10.0, 20.0], [0.0, 1.0], [1.0, 0.0], [5.0, 7.0], 6.0, 9.7, IV_SEAL_SKY).unwrap();
        let at = |inward: f32, forward: [f32; 3]| v.doorway_weight([10.0 + inward, 7.6, 22.5], forward);
        assert!(at(-2.0, [1.0, 0.0, 0.0]) > 0.99);
        let half = at(-4.25, [1.0, 0.0, 0.0]);
        assert!(half > 0.3 && half < 0.7, "{half}");
        assert_eq!((at(-7.0, [1.0, 0.0, 0.0]), at(-2.0, [-1.0, 0.0, 0.0]), at(1.0, [1.0, 0.0, 0.0])), (0.0, 0.0, 0.0));
    }
}
