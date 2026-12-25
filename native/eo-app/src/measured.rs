//! What normal play turns on because it was seen in the running game, timed on against off, and
//! gives the old picture back when it is off (or was approved by the owner with pictures).
//! On 2026-12-24 the owner had the finished windows, plants and cars turned on together.
//!
//! Many crates read the process's own command line, so the list goes there: `main` starts the same
//! program again in place (same process id) with the words that are missing. Every reader then
//! sees what a launch with the whole line sees, and that is what the measurements ran with.
//! A word of its own wins: `--no-<name>` leaves that one out, and those that need it.
//! `--no-measured-defaults` leaves out all of them.

/// Set on the completed line, so that it is completed once.
const DONE: &str = "--measured-defaults";
const OFF: &str = "--no-measured-defaults";

pub fn accepts(s: &str) -> bool {
    s == DONE || s == OFF
}

/// (name, the names it does nothing without)
type Row = (&'static str, &'static [&'static str]);

/// Speedups whose picture is the same, bit for bit or within the rounding of its formats.
const FASTER: &[Row] = &[
    ("hex-weight-skip", &[]),
    ("posed-page-cull", &[]),
    ("sealed-rooms", &[]),
    ("glass-by-material", &[]),
    ("lamp-kinds", &["glass-by-material"]),
    ("lazy-command-buffers", &[]),
    ("keep-residency-set", &[]),
    ("tile-release-steps", &[]),
    ("glass-early-tests", &[]),
    ("cutout-early-tests", &[]),
    ("small-tiles", &[]),
    ("receivers-first", &[]),
    ("indoor-lamp-table", &[]),
    ("frame-order", &[]),
];

/// The windows (their session's hand-over).
const WINDOWS: &[Row] = &[
    ("real-windows", &[]),
    ("glass-detail", &["real-windows"]),
    ("open-windows", &["real-windows"]),
    ("insect-screens", &["open-windows"]),
    ("window-joinery", &["real-windows"]),
    ("pane-weather", &["real-windows"]),
    ("room-people", &["real-windows"]),
    ("window-habits", &["real-windows"]),
    ("tower-glass", &["real-windows"]),
    ("facade-sun", &["tower-glass"]),
    ("reflected-city", &["tower-glass"]),
    ("room-glass", &["real-windows"]),
    ("room-pixels", &["real-windows"]),
    ("furnished-rooms", &["real-windows"]),
    ("indoor-white", &["real-windows"]),
    ("indoor-meter", &[]),
    ("window-view", &["real-windows", "indoor-meter"]),
    ("walk-in-shops", &[]),
    ("cafe-life", &["walk-in-shops"]),
    ("pane-ray-on-line", &["real-windows"]),
];

/// The trees and plants (their session's hand-over).
const PLANTS: &[Row] = &[
    ("tree-forms", &[]),
    ("measured-leaves", &["tree-forms"]),
    ("species-bark", &["tree-forms"]),
    ("leaf-light", &[]),
    ("measured-canopy", &[]),
    ("steady-far-trees", &[]),
    ("plant-pictures", &[]),
    ("caused-weeds", &[]),
    ("planted-areas", &[]),
    ("park-tree-pictures", &[]),
    ("tree-screen-size", &[]),
    ("full-far-crowns", &["tree-forms"]),
    ("tree-shadow-detail", &[]),
    ("far-canopy", &[]),
    ("prop-room-light", &[]),
    ("full-crowns", &["tree-forms"]),
    ("leaf-relief", &[]),
    ("leaves-for-every-tree", &[]),
    ("whole-traced-props", &[]),
    ("one-lawn", &[]),
    ("grown-palms", &[]),
];

/// The cars (their session's hand-over; what folds and how people are struck is on without a word).
const CARS: &[Row] = &[
    ("car-full", &[]),
    ("car-live-look", &["car-full"]),
    ("car-body-shape", &[]),
    ("car-tyre-slip", &[]),
    ("car-own-drive", &[]),
    ("car-lamp-master", &[]),
    ("wheel-blur", &[]),
    ("crash-drive", &[]),
    ("crash-sound", &[]),
    ("solid-traffic", &[]),
    ("breakaway-props", &[]),
    ("dented-car-rays", &[]),
];

fn rows() -> impl Iterator<Item = &'static Row> {
    [FASTER, WINDOWS, PLANTS, CARS].into_iter().flatten()
}

/// The line with the missing words in front, or None where it stays as it is: not normal play
/// (`--play`, or `--play-look` for its captures and benchmarks), turned off, or completed.
fn completed(raw: &[String]) -> Option<Vec<String>> {
    let has = |s: &str| raw.iter().any(|a| a == s);
    let play = has("--play-look") || (has("--play") && !has("--bench"));
    if !play || has("--no-play-look") || has("--connect") || has(DONE) || has(OFF) {
        return None;
    }
    let mut on: Vec<&str> = Vec::new();
    let mut words = vec![DONE.to_string()];
    for (name, needs) in rows() {
        let given = crate::last_switch_in(raw, name);
        let there = |n: &&str| on.contains(n) || crate::last_switch_in(raw, n) == Some(true);
        if given == Some(false) || !needs.iter().all(there) {
            continue;
        }
        on.push(name);
        if given.is_none() {
            words.push(format!("--{name}"));
        }
    }
    words.extend_from_slice(raw);
    Some(words)
}

/// First in `main`: does not return where the line is completed.
#[cfg(unix)]
pub fn start_completed() {
    use std::os::unix::process::CommandExt;
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() && crate::play::local_drive_enabled() {
        raw.push("--play".into()); // (play.rs `startup_args`: a start without words is this play)
    }
    let Some(line) = completed(&raw) else { return };
    let e = match std::env::current_exe() {
        Ok(exe) => std::process::Command::new(exe).args(line).exec(),
        Err(e) => e,
    };
    eprintln!("the measured defaults are off: {e}"); // (the game runs as it was asked)
}

#[cfg(not(unix))]
pub fn start_completed() {}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn measured_defaults_are_words_play_accepts_in_both_forms() {
        for (name, needs) in rows() {
            for word in [format!("--{name}"), format!("--no-{name}")] {
                crate::play::parse_full_for_test(&[line("--play"), vec![word.clone()]].concat()).unwrap_or_else(|e| panic!("{word}: {e:#}"));
            }
            let at = |n: &str| rows().position(|r| r.0 == n);
            assert!(needs.iter().all(|n| at(n) < at(name) && at(n).is_some()), "{name} stands before what it needs");
            assert_eq!(rows().filter(|r| r.0 == *name).count(), 1, "{name} twice");
        }
        crate::play::parse_full_for_test(&completed(&line("--play --quality high")).unwrap()).unwrap();
    }

    #[test]
    fn measured_defaults_complete_a_play_line_once_and_leave_the_players_words() {
        let full = completed(&line("--play")).unwrap();
        assert_eq!(full.len(), rows().count() + 2);
        assert_eq!(full.last().unwrap(), "--play", "the player's words stay last, where they win");
        assert!(completed(&full).is_none(), "completed once");
        for other in ["", "--bench", "--play --bench", "--play --no-play-look", "--play --no-measured-defaults", "--connect local --play"] {
            assert!(completed(&line(other)).is_none(), "{other}");
        }
        assert!(completed(&line("--play --bench --play-look")).is_some(), "the play look's benchmark draws what a player sees");
        let has = |l: &[String], w: &str| l.iter().filter(|a| *a == w).count();
        let l = completed(&line("--play --no-tower-glass --insect-screens")).unwrap();
        assert_eq!((has(&l, "--tower-glass"), has(&l, "--facade-sun"), has(&l, "--insect-screens")), (0, 0, 1));
        let l = completed(&line("--play --no-tower-glass --tower-glass")).unwrap();
        assert_eq!((has(&l, "--tower-glass"), has(&l, "--facade-sun")), (1, 1), "the last word wins");
    }
}
