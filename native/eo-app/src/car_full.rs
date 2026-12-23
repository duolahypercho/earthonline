//! `--car-full` / `--no-car-full` (off by default, in every tier and the play look): the car
//! look switches together, the seven of Docs/CAR-MATERIALS-PLAN.md, the dark cabins and the
//! fleet's finish. A switch of its own on the same line wins over the group, wherever it
//! stands, so `--car-full --no-car-decals` is the others.
//! It sets the same process-wide switches as the single ones and nothing else: the masters
//! still need the cars' own materials (`--car-materials`) and the fetched masks, treads and
//! sticker atlas. The renderer reads the line for one more, `--car-sharp-reflections`
//! (eo-render rt_mirror.rs): the dark cabins need the reflections in front of them.

/// The group: each switch's name and its setter.
const GROUP: [(&str, fn(bool)); 9] = [
    ("car-paint-master", |on| {
        eo_render::agents::set_car_paint_master(on);
        eo_agents::car_paint::set_colour_shares(on);
    }),
    ("car-glass-master", eo_render::agents::set_car_glass_master),
    ("car-day-glass", eo_render::agents::set_car_day_glass),
    ("car-fleet-finish", eo_render::agents::set_car_fleet_finish),
    ("car-lamp-master", eo_render::car_lamp_master::set_car_lamp_master),
    ("car-wheel-master", eo_render::car_wheel_master::set_car_wheel_master),
    ("car-wear", eo_render::car_wear::set_car_wear),
    ("car-damage", eo_player::damage::set_car_damage),
    ("car-decals", eo_render::car_decals::set_car_decals),
];

/// The group's switches the line `raw` leaves to it (none has its own switch there).
fn left_to_group(raw: &[String]) -> impl Iterator<Item = &'static (&'static str, fn(bool))> + '_ {
    GROUP.iter().filter(|(name, _)| crate::last_switch_in(raw, name).is_none())
}

/// Sets the group's switches to `on`, but for those with their own switch in `raw`.
pub(crate) fn set(raw: &[String], on: bool) {
    left_to_group(raw).for_each(|(_, f)| f(on));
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
            left_to_group(&raw).map(|(n, _)| *n).collect::<Vec<_>>()
        };
        assert_eq!(names(&["--play", "--car-full"]).len(), GROUP.len());
        for (own, _) in GROUP {
            // before or after the group, on or off
            for line in [[format!("--no-{own}"), "--car-full".into()], ["--car-full".into(), format!("--{own}")]] {
                let got = names(&line.each_ref().map(|s| s.as_str()));
                assert!(got.len() == GROUP.len() - 1 && !got.contains(&own), "{line:?}: {got:?}");
            }
        }
    }
}
