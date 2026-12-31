//! `--car-full` / `--no-car-full` (on with measured play defaults): the car
//! look switches together, the seven of Docs/CAR-MATERIALS-PLAN.md, the dark cabins and the
//! fleet's finish. A switch of its own on the same line wins over the group, wherever it
//! stands, so `--car-full --no-car-decals` is the others.
//! It sets the same process-wide switches as the single ones and nothing else: the masters
//! still need the cars' own materials (`--car-materials`) and the fetched masks, treads and
//! sticker atlas. The renderer reads the line for one more, `--car-sharp-reflections`
//! (eo-render rt_mirror.rs): the dark cabins need the reflections in front of them.

use eo_player::vehicle::settings::{self, Car};
use eo_render::agents;

type Switch = (&'static str, fn(bool), fn() -> bool);

/// Keep the observers beside the switches the group actually sets.
const GROUP: [Switch; 9] = [
    ("car-paint-master", |on| {
        eo_render::agents::set_car_paint_master(on);
        eo_agents::car_paint::set_colour_shares(on);
    }, agents::car_paint_master),
    ("car-glass-master", agents::set_car_glass_master, agents::car_glass_master),
    ("car-day-glass", agents::set_car_day_glass, agents::car_day_glass),
    ("car-fleet-finish", agents::set_car_fleet_finish, agents::car_fleet_finish),
    ("car-lamp-master", eo_render::car_lamp_master::set_car_lamp_master, eo_render::car_lamp_master::car_lamp_master),
    ("car-wheel-master", eo_render::car_wheel_master::set_car_wheel_master, eo_render::car_wheel_master::car_wheel_master),
    ("car-wear", eo_render::car_wear::set_car_wear, eo_render::car_wear::car_wear),
    ("car-damage", eo_player::damage::set_car_damage, eo_player::damage::car_damage),
    ("car-decals", eo_render::car_decals::set_car_decals, eo_render::car_decals::car_decals),
];

/// Other process-wide vehicle switches. These never inherit --car-full.
const SEPARATE: &[Switch] = &[
    ("car-own-drive", settings::set_own_drive, settings::own_drive),
    ("car-tyre-slip", settings::set_tyre_slip, settings::tyre_slip),
    ("crash-drive", settings::set_crash_drive, || settings::of(Car::Sedan).crash_drive),
    ("crash-crumple", settings::set_crash_crumple, || settings::of(Car::Sedan).crash_crumple),
    ("car-body-shape", eo_player::vehicle::set_body_shapes, eo_player::vehicle::body_shapes),
    ("crash-sound", eo_player::impacts::set_crash_sound, eo_player::impacts::crash_sound),
    ("breakaway-props", crate::props::set_breakaway, eo_player::breakaway::breakaway_props),
    ("solid-traffic", eo_player::moving_solids::set_solid_traffic, eo_player::moving_solids::solid_traffic),
    ("car-split", agents::set_car_split, agents::car_split),
    ("car-rt", agents::set_car_rt, agents::car_rt),
    ("car-rt-maps", agents::set_car_rt_maps, agents::car_rt_maps),
    ("car-panels", agents::set_car_panels, agents::car_panels),
    ("car-live-look", eo_render::car_records::set_live_look, eo_render::car_records::live_look),
    ("car-surfaces", eo_render::car_surfaces::set_car_surfaces, eo_render::car_surfaces::car_surfaces),
];

pub(crate) fn switches() -> impl Iterator<Item = Switch> {
    GROUP.into_iter().chain(SEPARATE.iter().copied())
}

pub(crate) fn grouped(name: &str) -> bool {
    name == "car-sharp-reflections" || GROUP.iter().any(|s| s.0 == name)
}

/// The live editor uses the shared vehicle record. Model-specific edits stay
/// on their own records, including a tyre override on just one body.
pub(crate) fn live_settings() -> [(&'static str, &'static str, bool); 4] {
    let shared = settings::of(Car::Sedan);
    [
        ("car-own-drive", "own_drive", shared.own_drive),
        ("car-tyre-slip", "tyre_slip", settings::tyre_slip()),
        ("crash-drive", "crash_drive", shared.crash_drive),
        ("crash-crumple", "crash_crumple", shared.crash_crumple),
    ]
}

/// The group's switches the line `raw` leaves to it (none has its own switch there).
fn left_to_group(raw: &[String]) -> impl Iterator<Item = &'static Switch> + '_ {
    GROUP.iter().filter(|(name, ..)| crate::last_switch_in(raw, name).is_none())
}

/// Sets the group's switches to `on`, but for those with their own switch in `raw`.
pub(crate) fn set(raw: &[String], on: bool) {
    left_to_group(raw).for_each(|(_, f, _)| f(on));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every mode takes it. (The off form: the switches are the process's, and off is how the
    /// tests beside this one find them.)
    #[test]
    fn car_full_parses_in_every_mode() {
        let raw = |line: &[&str]| line.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        crate::census_parse_main(&raw(&["--no-car-full"])).unwrap();
        crate::play::parse_full_for_test(&raw(&["--play", "--no-car-full"])).unwrap();
        crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--no-car-full"])).unwrap();
        assert!(!eo_render::car_wear::car_wear() && !eo_player::damage::car_damage(), "off unless asked");
    }

    #[test]
    fn car_full_leaves_the_switches_given_on_their_own() {
        let names = |line: &[&str]| {
            let raw: Vec<String> = line.iter().map(|s| s.to_string()).collect();
            left_to_group(&raw).map(|(n, ..)| *n).collect::<Vec<_>>()
        };
        assert_eq!(names(&["--play", "--car-full"]).len(), GROUP.len());
        for (own, ..) in GROUP {
            // before or after the group, on or off
            for line in [[format!("--no-{own}"), "--car-full".into()], ["--car-full".into(), format!("--{own}")]] {
                let got = names(&line.each_ref().map(|s| s.as_str()));
                assert!(got.len() == GROUP.len() - 1 && !got.contains(&own), "{line:?}: {got:?}");
            }
        }
    }
}
