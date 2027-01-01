//! Hands the DRIVE switches (eo-data drive_next.rs) to the systems that read them: from the
//! launch line, and while the game runs from the live setting `car/drive.<name>` (1 on, 0 off;
//! unset: as launched).

use eo_assets::material_live::scoped_revision;
use eo_data::drive_next::{self, SWITCHES};
use eo_data::scoped::Here;
use std::sync::Mutex;

const RECORD: &str = "car/drive";

pub(crate) fn setting(sw: &drive_next::Switch) -> (&'static str, String) {
    (RECORD, sw.name.replace('-', "_"))
}

fn push(name: &str, on: bool) {
    drive_next::set(name, on);
    match name {
        "vehicle-check" => eo_agents::vehicle_rig::set_check(on),
        "seated-light" => eo_render::agents::set_seated_light(on),
        "car-openings" => eo_agents::occupants::openings::set_on(on),
        "car-pull-out" => eo_agents::npc_live_motion::pull_out::set_enabled(on),
        "car-sound" => eo_audio::car::set_car_sound(on),
        "car-head-motion" => eo_player::camera::head::set_motion(on),
        "car-windscreen" => eo_render::car_windscreen::set(on),
        "car-mirror-cabin" => eo_render::car_windscreen::set_mirror_cabin(on),
        "car-eye-flow" => eo_player::camera::head::set_flow(on),
        "car-cabin-shadows" => eo_look::shadow::set_cabin_shadows(on),
        "near-shadows" => eo_look::shadow::set_near_shadows(on),
        "car-flake-paint" => eo_render::agents::set_car_paint_master(on),
        // car-hud and car-lights are read where they are drawn (drive_next::on)
        _ => {}
    }
}

/// What each switch was launched as, by the last line parsed.
static LAUNCHED: Mutex<[bool; SWITCHES.len()]> = Mutex::new([false; SWITCHES.len()]);

/// Flake paint shares the layered paint pipeline. Respect an explicit master
/// switch, including when normal play supplies the driving defaults.
pub(crate) fn resolve(raw: &[String], name: &str) -> bool {
    if name == "car-flake-paint" {
        if let Some(on) = crate::last_switch_in(raw, "car-paint-master") {
            return on;
        }
        if let Some(on) = crate::last_switch_in(raw, "car-full") && crate::last_switch_in(raw, name).is_none() {
            return on;
        }
    }
    drive_next::from_args(raw.iter().map(String::as_str), name)
}

pub(crate) fn launch(raw: &[String]) {
    let mut launched = LAUNCHED.lock().unwrap_or_else(|e| e.into_inner());
    for (i, s) in SWITCHES.iter().enumerate() {
        launched[i] = resolve(raw, s.name);
        push(s.name, launched[i]);
    }
}

/// A boarding fixture owns the same lock as a launch. Parsing arguments in
/// another test must not switch doors in the middle of an approach or exit.
#[cfg(test)]
pub(crate) fn test_openings(enabled: bool) -> impl Drop {
    use eo_agents::occupants::openings;

    struct Doors {
        _launch: std::sync::MutexGuard<'static, [bool; SWITCHES.len()]>,
        previous: bool,
    }

    impl Drop for Doors {
        fn drop(&mut self) {
            openings::set_on(self.previous);
        }
    }

    let launch = LAUNCHED.lock().unwrap_or_else(|err| err.into_inner());
    let guard = Doors { _launch: launch, previous: openings::on() };
    openings::set_on(enabled);
    guard
}

/// Once a frame: a changed live setting reaches its system.
pub(crate) fn sync() {
    static SEEN: Mutex<Option<u64>> = Mutex::new(None);
    let revision = scoped_revision();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.replace(revision) == Some(revision) {
        return;
    }
    let launched = *LAUNCHED.lock().unwrap_or_else(|e| e.into_inner());
    let read = crate::scoped_settings::store().and_then(|mut s| {
        s.set_drawn(RECORD);
        let here = Here { ..crate::scoped_settings::in_city(&s) };
        for (i, sw) in SWITCHES.iter().enumerate().filter(|(_, sw)| sw.live) {
            let (record, parameter) = setting(sw);
            let field = format!("{record}.{parameter}");
            let on = s.resolve_number(&field, &here, f64::from(u8::from(launched[i])))? >= 0.5;
            if on != drive_next::on(sw.name) {
                push(sw.name, on);
            }
        }
        Ok(())
    });
    if let Err(e) = read {
        eprintln!("drive switches: {e:#}");
    }
    lamps();
}

/// (`--car-lights`) The lamp switch and stalk set by the live setting `car/lamps`, on every car
/// the player may be driving, when its value changes.
fn lamps() {
    static LAST: Mutex<(Option<u8>, Option<u8>)> = Mutex::new((None, None));
    let read = |s: &eo_assets::material_live::Store, field: &str| {
        let here = Here { ..crate::scoped_settings::in_city(s) };
        s.resolve_number(&format!("car/lamps.{field}"), &here, -1.0).ok().filter(|v| *v >= 0.0).map(|v| v.round() as u8)
    };
    let now = match crate::scoped_settings::store() {
        Ok(mut s) => {
            s.set_drawn("car/lamps");
            (read(&s, "head"), read(&s, "turn"))
        }
        Err(e) => return eprintln!("drive switches: {e:#}"),
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let was = std::mem::replace(&mut *last, now);
    if was != now {
        let (head, turn) = eo_player::car_lights::cleared(was, now);
        (0..CARS_SET).for_each(|car| eo_player::car_lights::set(car, head, turn));
    }
}

/// Far more cars than a player takes in one sitting.
const CARS_SET: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paint_master_and_its_group_keep_their_kill_switches() {
        let paint = |args: &[&str]| resolve(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>(), "car-flake-paint");
        assert!(paint(&["--play"]));
        assert!(!paint(&["--play", "--no-car-paint-master"]));
        assert!(!paint(&["--play", "--no-car-full"]));
        assert!(!paint(&["--play", "--car-full", "--no-car-flake-paint"]));
        assert!(paint(&["--play", "--no-car-full", "--car-paint-master"]));
    }

    #[test]
    fn every_live_switch_has_its_setting_and_it_follows_the_launch_line() {
        let store = crate::scoped_settings::store().unwrap();
        let here = Here { ..crate::scoped_settings::in_city(&store) };
        for sw in SWITCHES.iter().filter(|s| s.live) {
            let field = format!("{RECORD}.{}", sw.name.replace('-', "_"));
            assert_eq!(store.resolve_number(&field, &here, 1.0).unwrap(), 1.0, "{field}");
            assert_eq!(store.resolve_number(&field, &here, 0.0).unwrap(), 0.0, "{field}");
        }
    }
}
