//! Driving features for play, network clients and play-look captures. Explicit
//! feature flags take precedence over defaults and the capture preset.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub const UMBRELLA: &str = "--drive-next";

pub struct Switch {
    /// The flag without its dashes.
    pub name: &'static str,
    /// Whether the running game reads it each frame (live setting `car/drive.<name with _>`).
    pub live: bool,
}

const fn live(name: &'static str) -> Switch {
    Switch { name, live: true }
}

const fn at_launch(name: &'static str) -> Switch {
    Switch { name, live: false }
}

pub const SWITCHES: [Switch; 22] = [
    live("car-wreck-cleanup"), // a wreck out of sight and far off goes
    live("vehicle-check"),
    live("car-hud"),
    live("car-map-header"),
    live("interaction-hints"),
    at_launch("seated-light"),
    at_launch("car-openings"), // the cars are cooked with their parts
    live("car-pull-out"),
    at_launch("car-lights"),
    live("car-sound"),
    live("car-head-motion"),
    live("car-eye-flow"),
    live("car-cabin-shadows"),
    at_launch("hand-over-hand"),
    at_launch("car-windscreen"),
    at_launch("car-mirror-cabin"),
    live("car-tyre-fx"), // rubber on the road, smoke and dust off sliding tyres
    live("history-uncover"), // no old picture of a shoe or a door left on the ground (sky_resolve.wgsl)
    at_launch("newest-cars"), // only cars with a `street` share in their profile drive and park
    at_launch("skin-real"), // skin and hair relief on fitted portraits and residents
    live("near-shadows"), // fine sun shadows on the player and their car (eo-look shadow.rs)
    at_launch("car-flake-paint"), // metallic paint as flakes under the lacquer (agents_car_paint.wgsl), the fleet's colours as they are
];

/// Whether `arg` is one of these flags, or the umbrella.
pub fn is_flag(arg: &str) -> bool {
    arg == UMBRELLA || arg.strip_prefix("--").map(|a| a.strip_prefix("no-").unwrap_or(a)).is_some_and(|a| SWITCHES.iter().any(|s| s.name == a))
}

/// What the line `args` asks of the switch `name`.
pub fn from_args<'a>(args: impl IntoIterator<Item = &'a str>, name: &str) -> bool {
    if !SWITCHES.iter().any(|s| s.name == name) {
        return false;
    }
    let mut own = None;
    let (mut play, mut bench, mut look, mut preset, mut disabled) = (false, false, false, false, false);
    for arg in args {
        match arg {
            UMBRELLA => preset = true,
            "--play" | "--connect" => play = true,
            "--clip" | "--capture-ui" | "--ui-bench" if matches!(name, "car-hud" | "car-map-header" | "interaction-hints") => look = true,
            "--bench" => bench = true,
            "--play-look" => look = true,
            "--no-play-look" | "--no-measured-defaults" => disabled = true,
            _ => {
                if let Some(flag) = arg.strip_prefix("--") {
                    if flag == name {
                        own = Some(true);
                    } else if flag.strip_prefix("no-") == Some(name) {
                        own = Some(false);
                    }
                }
            }
        }
    }
    own.unwrap_or(preset || (!disabled && (look || (play && !bench))))
}

fn states() -> &'static [AtomicBool; SWITCHES.len()] {
    static S: OnceLock<[AtomicBool; SWITCHES.len()]> = OnceLock::new();
    S.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        std::array::from_fn(|i| AtomicBool::new(from_args(args.iter().map(String::as_str), SWITCHES[i].name)))
    })
}

fn state(name: &str) -> Option<&'static AtomicBool> {
    SWITCHES.iter().position(|s| s.name == name).map(|i| &states()[i])
}

/// Whether `name` is on now: the process's line, until [`set`]. False for a name not listed.
pub fn on(name: &str) -> bool {
    state(name).is_some_and(|s| s.load(Ordering::Relaxed))
}

pub fn set(name: &str, on: bool) {
    if let Some(s) = state(name) {
        s.store(on, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driving_map_header_follows_the_driving_hud_in_captures() {
        for mode in ["--clip", "--capture-ui", "--ui-bench", "--play", "--connect"] {
            assert!(from_args([mode], "car-map-header"));
            assert!(from_args([mode], "interaction-hints"));
            assert!(!from_args([mode, "--no-interaction-hints"], "interaction-hints"));
            assert!(!from_args([mode, "--no-car-map-header"], "car-map-header"));
            assert!(from_args([mode, "--no-car-map-header"], "car-hud"));
        }
    }

    #[test]
    fn the_umbrella_turns_all_on_and_a_no_flag_wins() {
        let line = ["eo-app", "--no-car-hud", "--drive-next", "--no-car-sound"];
        for s in &SWITCHES {
            assert_eq!(from_args(line, s.name), !matches!(s.name, "car-hud" | "car-sound"), "{}", s.name);
            for args in [&["--play"][..], &["--connect", "local"], &["--shots", "--play-look"], &["--play", "--bench", "--play-look"]] {
                assert!(from_args(args.iter().copied(), s.name), "{args:?} {}", s.name);
            }
            let off = format!("--no-{}", s.name);
            let on = format!("--{}", s.name);
            assert!(!from_args(["--play", &off], s.name));
            assert!(!from_args(["--play", &on, &off], s.name));
            assert!(from_args(["--play", &off, &on], s.name));
            assert!(!from_args(["--play", "--no-play-look"], s.name));
            assert!(!from_args(["--play", "--no-measured-defaults"], s.name));
            assert!(!from_args(["--play", "--bench"], s.name));
            assert!(!from_args(["--bench"], s.name));
        }
        assert!(from_args(["--no-car-hud", "--car-hud"], "car-hud"), "of the two the last wins");
        assert!(is_flag("--drive-next") && is_flag("--no-seated-light") && !is_flag("--car-damage"));
    }
}
