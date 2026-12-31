//! What normal play turns on because it was seen in the running game, timed on against off, and
//! gives the old picture back when it is off (or was approved by the owner with pictures).
//! On 2026-12-24 the owner had the finished windows, plants, cars, Lumen, haze and light shafts
//! turned on together.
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
    // 27 Dec 2026, the 2026 cars on 35th Avenue: 3.6 ms of 35 on foot, 4.2 of 37.5 at the wheel
    ("agents-depth-first", &[]),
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
    ("coated-aluminium", &[]),
    ("covering-relief", &["window-habits"]),
];

/// The trees and plants (their session's hand-over).
const PLANTS: &[Row] = &[
    ("tree-forms", &[]),
    ("measured-leaves", &["tree-forms"]),
    ("species-bark", &["tree-forms"]),
    ("leaf-light", &[]),
    ("leaf-glint", &["leaf-light"]),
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

/// Surface shading only. Keep water physics, dive colour, the tree display and
/// vegetation comparison switches independent of the normal world.
pub(crate) const WORLD: &[Row] = &[
    ("water-waves", &[]),
    ("wave-optics", &["water-waves"]),
    ("natural-grass", &[]),
    ("tree-tone", &[]),
    ("palm-leaf-albedo", &[]),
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

/// The camera, at every quality. The picture alone sets the exposure outdoors (the owner, 2026-12-25).
/// Seen on against off: fronts are lighter looking up at the open sky or toward a low sun; a view along
/// the street stays the same, also the noon shade at 3rd Street that led to it.
const CAMERA: &[Row] = &[
    ("one-exposure-meter", &[]),
];

/// One light for the whole scene (Lumen): the rays, the light they carry, the haze and the shafts in
/// it, and what makes them cheaper without another picture. Together, as they were measured.
/// (Not here: `--lumen-hit-cache` and `--light-field-link-history`, which trade some of the picture
/// for time, and `--settled-uniforms`, which review did not accept as a default.)
const LIGHT: &[Row] = &[
    ("lumen", &[]),
    ("light-field", &[]),
    ("gi-visibility", &[]),
    ("rt-gi", &[]),
    ("rt-reflect", &[]),
    ("rt-shadows", &[]),
    ("source-lighting", &[]),
    ("lumen-radiance-cache", &["lumen"]),
    ("lumen-radiosity", &["lumen"]),
    ("lumen-reflections", &["lumen"]),
    ("light-by-cause", &[]),
    ("bounce-by-ray", &["lumen"]),
    ("one-light-cache", &["lumen"]),
    ("pane-hit-light", &["source-lighting", "real-windows"]),
    ("pane-leaves", &["pane-hit-light"]),
    ("rt-scene-match", &[]),
    ("water-gi", &[]),
    ("rt-leaf-shadows", &[]),
    ("rt-wind-leaf-shadows", &[]),
    ("light-field-receivers", &["light-field"]),
    ("lumen-motion-refresh", &["lumen"]),
    ("rt-player-lod", &[]),
    ("rt-wardrobe", &[]),
    ("rt-local-lights", &[]),
    ("rt-interior-emitters", &[]),
    ("water-ppr", &[]),
    ("lumen-isolated-gather", &["lumen"]),
    ("light-field-posed-receivers", &["light-field"]),
    ("rt-map-hold", &[]),
    ("light-field-pose-coverage", &["light-field"]),
    ("restir-final-visibility", &[]),
    ("lumen-reflection-hemisphere", &["lumen"]),
    ("rt-people-receivers", &[]),
    ("restir-ordered-proposals", &[]),
    ("restir-split-direct", &[]),
    ("lamp-pick-fresh", &["restir-split-direct"]),
    ("lamp-shadow-history", &["lamp-pick-fresh"]),
    ("lamp-tube-shadows", &["restir-split-direct"]),
    ("hero-light-field-receivers", &[]),
    ("lf-phase-correct", &["light-field"]),
    ("water-reprojection", &[]),
    ("local-ray-structures", &[]),
    ("refit-ray-bodies", &[]),
    ("refit-moved-ray-vertices", &[]),
    ("lumen-probe-cull", &["lumen"]),
    ("lumen-fallback-list", &["lumen"]),
    ("ray-waves", &[]),
    ("rays-in-turn", &[]),
    ("steady-rooms", &[]),
    ("refit-ray-scene", &[]),
    ("lumen-probe-share", &["lumen"]),
    ("lumen-list-once", &["lumen"]),
    ("radiance-motion-moving-only", &["lumen"]),
    ("quiet-probe-faces", &["lumen"]),
    ("scene-light-capture", &[]),
    ("local-light-updates", &[]),
    ("local-shadow-updates", &[]),
    ("probe-direction-jitter", &["lumen"]),
    ("probe-share-rest", &["lumen"]),
    ("hero-station-lamps", &[]),
    ("hero-bounce-light", &[]),
    ("probe-spatial-filter", &["lumen"]),
    ("probe-direction-r2", &["lumen"]),
    ("lamps-stay-on-their-storey", &[]),
    ("probe-handover", &["lumen"]),
    ("rooms-reflect-rooms", &[]),
    ("thin-edges-keep-light", &[]),
    ("probe-even-classes", &["lumen"]),
    ("hero-bounce-even", &[]),
    ("lumen-haze", &["one-light-cache", "bounce-by-ray", "light-field"]),
    ("probe-class-turns", &["lumen"]),
    ("pane-hit-scan", &["pane-hit-light"]),
    ("rays-leave-stand-ins", &[]),
    ("far-shade-by-ray", &[]),
];

/// The engine under it: geometry and shadows in pages, streamed textures, people with strand hair,
/// and the houses' and streets' finished detail.
const ENGINE: &[Row] = &[
    ("photoreal-trees", &[]),
    ("fig-assembly", &[]),
    ("nanite-pages", &[]),
    ("nanite-lod", &[]),
    ("nanite-city", &[]),
    ("pcg-city-infill", &[]),
    ("fig-trace", &[]),
    ("fig-visible-normals", &[]),
    ("metahuman-trace-pose", &[]),
    ("foliage-velocity", &[]),
    ("material-parallax", &[]),
    ("human-generator", &[]),
    ("human-body", &[]),
    ("npc-hero", &[]),
    ("strand-hair", &[]),
    ("strand-depth-order", &[]),
    ("people-eye-chart", &[]),
    ("people-inset-shadows", &[]),
    ("stable-car-shadows", &[]),
    ("virtual-texturing", &[]),
    ("virtual-texturing-city", &[]),
    ("virtual-shadow-maps", &[]),
    ("vsm-compact-receivers", &[]),
    ("vt-split-feedback", &[]),
    ("nanite-foliage", &[]),
    ("nanite-groves", &[]),
    ("grove-trees", &[]),
    ("neutral-sun-key", &[]),
    ("daylight-shoulder", &[]),
    ("shade-exposure", &[]),
    ("detail-layer", &[]),
    ("periodic-road-detail", &[]),
    ("interior-pbr", &[]),
    ("car-finish", &[]),
    ("car-split", &[]),
    ("people-sss", &[]),
    ("grove-ovate", &[]),
    ("npc-life", &[]),
    ("npc-carry-grip", &[]),
    ("foliage-light", &[]),
    ("grove-transmission", &[]),
    ("vt-expanded-sources", &[]),
    ("light-shadow-moving", &[]),
    ("people-wardrobe", &[]),
    ("kit-wall-datum", &[]),
    ("trim-sheets", &[]),
    ("pcg-opening-trim", &[]),
    ("clump-sward", &[]),
    ("light-shadow-lamp-props-capacity", &[]),
    ("vt-visible-feedback", &[]),
    ("city-depth-first", &[]),
    ("strand-core-skip", &[]),
    ("strand-stacks", &[]),
    ("strand-record-early", &[]),
    ("strand-spread", &[]),
    ("merge-caster-passes", &[]),
    ("city-bins", &[]),
    ("car-rt-maps-in-view", &[]),
    ("vt-resolved-table", &[]),
    ("city-counts", &[]),
    ("split-finish", &[]),
    ("icb-draws", &[]),
    ("city-surface-shaders", &[]),
    ("enterable-houses", &[]),
    ("front-fittings", &[]),
    ("wall-condition", &[]),
    ("indoor-finish", &[]),
    ("trim-on-masonry", &[]),
    ("seamless-detail", &[]),
    ("reflect-read-only", &[]),
    ("frontage-walk-tone", &[]),
    ("room-plaster", &[]),
    ("smooth-doors", &[]),
    ("sea-near-fine", &[]),
    ("plan-yard-ground", &[]),
    ("car-rt-maps-sealed", &[]),
    ("plain-front-paths", &[]),
    ("smooth-trim", &[]),
    ("own-detail", &[]),
    ("cluster-models", &[]),
    ("crash-crumple", &[]),
    ("one-joint-pattern", &[]),
    ("shared-kit-room", &[]),
    ("weld-kit-vertices", &[]),
    ("bevel-free-edges", &[]),
    ("fit-front-to-slope", &[]),
    ("drawn-ground-plane", &[]),
    ("one-foot-dirt", &[]),
    ("runs-from-sills", &[]),
];

/// What a tier without ray tracing leaves alone.
const TRACED: [&[Row]; 2] = [LIGHT, ENGINE];

fn rows() -> impl Iterator<Item = &'static Row> {
    [FASTER, WINDOWS, PLANTS, CARS, CAMERA, LIGHT, ENGINE, WORLD].into_iter().flatten()
}

/// `--quality low` and `medium` keep their own light and geometry.
fn small(raw: &[String]) -> bool {
    raw.iter().rposition(|a| a == "--quality").and_then(|i| raw.get(i + 1)).is_some_and(|q| q == "low" || q == "medium")
}

/// The line with the missing words in front, or None where it stays as it is: not normal play
/// (`--play`, or `--play-look` for its captures and benchmarks), turned off, or completed.
pub(crate) fn completed(raw: &[String]) -> Option<Vec<String>> {
    let has = |s: &str| raw.iter().any(|a| a == s);
    let play = has("--play-look") || (has("--play") && !has("--bench"));
    if !play || has("--no-play-look") || has("--connect") || has(DONE) || has(OFF) {
        return None;
    }
    let mut words = vec![DONE.to_string()];
    add_missing(&mut words, raw, rows());
    words.extend_from_slice(raw);
    Some(words)
}

fn add_missing(words: &mut Vec<String>, raw: &[String], rows: impl Iterator<Item = &'static Row>) {
    let mut on: Vec<&str> = Vec::new();
    let small = small(raw);
    for (name, needs) in rows {
        if small && TRACED.iter().any(|t| t.iter().any(|r| r.0 == *name)) {
            continue;
        }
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
}

/// The viewer, UI and network client have their own parsers. They share the
/// surface settings without inheriting play's camera, vehicle or simulation.
/// These switches live in Args, so platforms without exec can use them too.
pub(crate) fn world_args(raw: Vec<String>) -> Vec<String> {
    if raw.iter().any(|a| matches!(a.as_str(), DONE | OFF | "--no-play-look"))
        || (raw.iter().any(|a| a == "--bench") && !raw.iter().any(|a| a == "--play-look"))
    {
        return raw;
    }
    let mut words = Vec::new();
    add_missing(&mut words, &raw, WORLD.iter());
    words.extend(raw);
    words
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
        // Parsing a completed launch mutates process settings such as the live paint switch.
        crate::switch_census::isolated_test("measured::tests::measured_defaults_are_words_play_accepts_in_both_forms", check_play_parser);
    }

    fn check_play_parser() {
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

    /// The words go to every start of play: its captures and benchmarks read them with `main.rs`'s
    /// parser, and none of them may choose where the player starts.
    #[test]
    fn measured_defaults_start_captures_and_leave_the_start_place_alone() {
        crate::switch_census::isolated_test("measured::tests::measured_defaults_start_captures_and_leave_the_start_place_alone", check_capture_parser);
    }

    fn check_capture_parser() {
        for (name, _) in rows() {
            for word in [format!("--{name}"), format!("--no-{name}")] {
                crate::parse_args_from(&[line("--play-look"), vec![word.clone()]].concat()).unwrap_or_else(|e| panic!("{word} with --play-look: {e:#}"));
            }
        }
        for start in ["--play-look", "--play-look --quality high"] {
            crate::parse_args_from(&completed(&line(start)).unwrap()).unwrap_or_else(|e| panic!("{start}: {e:#}"));
        }
        // (`--drive-boat` refuses any other start place)
        for start in ["--play", "--play --drive-boat"] {
            assert!(!crate::play::starts_elsewhere_for_test(&completed(&line(start)).unwrap()), "{start}");
        }
        assert!(crate::play::starts_elsewhere_for_test(&line("--play --embarcadero")));
    }

    #[test]
    fn world_surfaces_inherit_the_same_settings_in_every_launcher() {
        crate::switch_census::isolated_test("measured::tests::world_surfaces_inherit_the_same_settings_in_every_launcher", check_world);
    }

    fn check_world() {
        for start in ["", "--play", "--play-look", "--play --quality low", "--play-look --quality medium",
                      "--bench --play-look", "--ui", "--connect local"] {
            let parse = |flags: &str| {
                let raw = line(&format!("{start} {flags}"));
                let raw = world_args(completed(&raw).unwrap_or(raw));
                match start {
                    "--ui" => crate::ui::parse_args(&raw),
                    "--connect local" => crate::net::parse_args_for_test(&raw),
                    _ if raw.iter().any(|s| s == "--play") => crate::play::parse_args(&raw),
                    _ => crate::parse_args_from(&raw),
                }.unwrap_or_else(|e| panic!("{start} {flags}: {e:#}"))
            };
            let on = parse("");
            assert!(on.look.water_waves && on.look.wave_optics && on.look.natural_grass, "{start}");
            assert_ne!(on.look.nature & eo_render::look::NATURE_TURF, 0, "{start}");
            assert!(on.props2.tree_tone && on.props2.palm_leaf_albedo, "{start}");
            assert!(!on.props2.tree_collection && !on.props2.tree_nursery && !on.props2.street_tree_pack, "{start}");
            let off = parse("--no-water-waves --no-tree-tone --no-natural-grass --no-palm-leaf-albedo");
            assert!(!off.look.water_waves && !off.look.wave_optics && !off.look.natural_grass, "{start}");
            assert!(!off.props2.tree_tone && !off.props2.palm_leaf_albedo, "{start}");
            let partial = parse("--no-wave-optics --no-foliage-light");
            assert!(partial.look.water_waves && !partial.look.wave_optics && !partial.look.natural_grass, "{start}");
            let restored = parse("--no-foliage-light --foliage-light --no-water-waves --water-waves");
            assert!(restored.look.natural_grass && restored.look.wave_optics, "{start}");
            let custom = parse("--no-measured-defaults --no-water-waves --wave-optics");
            assert!(custom.look.wave_optics && !custom.look.water_waves && !custom.look.natural_grass, "{start}");
        }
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
        for q in ["low", "medium"] {
            let l = completed(&line(&format!("--play --quality {q}"))).unwrap();
            assert_eq!(has(&l, "--one-exposure-meter"), 1, "{q}: the exposure is not a matter of the tier");
            assert_eq!((has(&l, "--lumen"), has(&l, "--nanite-city"), has(&l, "--one-lawn")), (0, 0, 1), "{q}");
        }
        let l = completed(&line("--play --quality low --quality high --no-lumen")).unwrap();
        assert_eq!((has(&l, "--lumen"), has(&l, "--bounce-by-ray"), has(&l, "--lumen-haze"), has(&l, "--rt-gi")), (0, 0, 0, 1), "the haze takes its light from Lumen");
    }
}
