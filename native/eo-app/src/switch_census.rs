//! The switch census (plan steps EN12 and QA12): which command-line names
//! eo-app's parsers take, and which the play look turns on.
//!
//! `eo-app --switch-census IN.txt OUT.json` reads one candidate name per line
//! (written by `native/tools/switch_registry.py` from a scan of the sources)
//! and asks each parser about each name without opening a window:
//!
//! - `main`: the capture and bench parser (`parse_args_from`) with the name alone;
//! - `main_play_look`: the same parser with `--play-look` before it (some
//!   names are taken only with the play look);
//! - `play`: play's own parser (`--play`);
//! - `net`: the online parser (`--connect local`);
//! - `ui`: the interface's parser (`--ui`, stored settings not read).
//!
//! A verdict is `accepted`, `unknown` (the parser's "unknown argument"
//! error), or `error` (taken, but it wanted a value or failed a later check;
//! the message is kept). The output also lists the play look's switch pairs
//! and whether each is on when neither form is given.
//!
//! `--switch-report` (off unless given) prints one `switch report:` line at
//! start: the switches given, how many of them the tracked registry
//! (`native/tools/registry/switches.json`) holds, and which of those the
//! registry's census lists as taken but read by nothing or refused. It shows
//! what the registry says about the command line; it does not show that the
//! code behind a switch ran (a matched on/off capture does that). Every
//! parser takes it (main, play, net, ui).

use anyhow::{Context, Result};
use serde_json::{Value, json};

pub(crate) mod activation;
#[cfg(test)]
mod overrides;

/// The registry file the build carries, as `switch_registry.py` wrote it.
const REGISTRY_JSON: &str = include_str!("../../tools/registry/switches.json");

/// Keep a missing argument distinguishable from a valid invocation.
/// Probe the actual parsers without opening a world or reading a user file.
fn argument_example(flag: &str) -> Option<Value> {
    let (label, sample) = match flag.strip_prefix("--")? {
        "quality" => ("tier", "high"),
        "flags" => ("action", "toggle"),
        "look" => ("profile", "cinematic"),
        "weather" => ("preset", "marine"),
        "time" | "time-of-day" => ("hour", "16.5"),
        "weather-seed" | "resident-seed" => ("seed", "17"),
        "agent-density" => ("density", "1"),
        "perf-hitch-ms" | "slow-spots-ms" => ("milliseconds", "12.5"),
        "perf-interval-ms" => ("milliseconds", "1000"),
        "perf-tags" => ("tags", "hitch,gpu"),
        "devlogs-filter" => ("channels", "gpu,sim,ui"),
        "vehicle" => ("model", "sedan"),
        "vehicle-paint" => ("finish", "metallic-cobalt"),
        "vehicle-instance" => ("part=finish", "VehicleSeatInsert=seat-sand"),
        "cargo-kg" | "occupants-kg" => ("kilograms", "80"),
        "bicycle-color" => ("color", "red"),
        "ride-train" => ("line", "BART"),
        "bus-livery" => ("scheme", "mixed"),
        "bus-sign-route" => ("route", "14"),
        "spawn" => ("x,z", "10,20"),
        "dive-site" => ("site", "bay"),
        "physics-location" => ("saved location file", "start.json"),
        "planet-at" => ("latitude,longitude,height", "0,179.99,100"),
        "planet-package" => ("file", "survey.region"),
        "cache" => ("directory", "cache"),
        "bots" => ("count", "4"),
        "budget-ms" => ("milliseconds", "10"),
        "capture-every" => ("frames", "3"),
        "capture-ui" => ("screen", "pause"),
        "card8-fps" => ("frames per second", "30"),
        "card8-seconds" => ("seconds", "4"),
        "card8-speed" => ("meters per second", "5"),
        "cc0-res" => ("pixels", "4096"),
        "clip" => ("clip file", "tools/critic/cards/sf-rail.clips.json"),
        "collision-threads" | "hlod-threads" | "kit-threads" | "stream-threads" => ("threads", "2"),
        "connect" => ("host", "local"),
        "day-rate" => ("rate", "1"),
        "drive-frames" | "frames" => ("frames", "240"),
        "drs-min" => ("scale", "0.75"),
        "far" => ("meters", "8000"),
        "flags-prefix" => ("prefix", "cloud"),
        "ground-scale" | "height-scale" | "multiply" | "people-scale" | "vehicle-scale" => ("factor", "1"),
        "height" => ("pixels", "1080"),
        "hlod-max-pages" => ("pages", "256"),
        "hlod-pages" => ("pages", "512"),
        "hlod-radius" => ("meters", "3000"),
        "hlod-texel" => ("meters", "0.5"),
        "hlod-upload-mb" => ("MiB", "4"),
        "hud-backdrop" => ("image", "frame.png"),
        "hud-drive" => ("kph,rpm,gear,first person,lamps,health,armour", "50,2200,3,0,1,100,100"),
        "hud-geo" => ("latitude,longitude,heading,hour", "37.77,-122.42,90,15"),
        "hud-route" | "scale-card-at" => ("latitude,longitude", "37.77,-122.42"),
        "kit-arena-indices" => ("indices", "26000000"),
        "kit-arena-objects" => ("objects", "32768"),
        "kit-arena-vertices" => ("vertices", "16000000"),
        "kit-mid-load" => ("meters", "800"),
        "kit-near-load" => ("meters", "250"),
        "label" => ("name", "trial"),
        "leaf-diag" => ("mode", "1"),
        "light-calendar" => ("mode", "auto"),
        "moon-day" => ("lunar day", "12"),
        "msaa" => ("samples", "4"),
        "name" => ("player name", "Driver"),
        "net-shots" => ("shot file", "network.shots.json"),
        "net-sim" => ("RTT ms,jitter ms,loss", "50,5,0"),
        "one-cascade" => ("cascade", "1"),
        "out" => ("directory", "bench-out/trial"),
        "pace" => ("mode", "realtime"),
        "pair-before" => ("directory", "bench-out/before"),
        "record-physics" => ("route recording", ""),
        "render-scale" => ("scale", "1"),
        "replay-physics" => ("trace file", "physics.json"),
        "scale-card-match" => ("card file", "scale-card.json"),
        "scale-card-pin" => ("building records", "a=1,b=2,c=3"),
        "scale-card-tolerance" => ("fraction", "0.05"),
        "seconds" => ("seconds", "40"),
        "segments" => ("names", "drive"),
        "settings-layer" => ("settings file", "tools/registry/empty.settings.json"),
        "settle-timeout" => ("seconds", "60"),
        "shadow-map" => ("pixels", "2048"),
        "shots" => ("shot file", "tools/critic/cards/veg-cards.shots.json"),
        "shots-only" => ("name filter", "park"),
        "sky-quality" => ("quality", "high"),
        "stream-radius" => ("meters", "1200"),
        "sun-year" => ("year", "2026"),
        "tap-script" => ("taps", "1"),
        "texture-pool-mb" => ("MiB", "512"),
        "upload-budget-mb" => ("MiB", "16"),
        "view-hold-s" => ("seconds", "1"),
        "view-margin-deg" => ("degrees", "5"),
        "view-predict-s" => ("seconds", "0.25"),
        "warmup" => ("frames", "60"),
        "width" => ("pixels", "1920"),
        "world-time" => ("seconds", "3600"),
        "worst-frames" => ("count", "10"),
        _ => return None,
    };
    let mut example = vec![flag];
    if !sample.is_empty() {
        example.push(sample);
    }
    match flag {
        "--record-physics" => example.extend(["--bench", "--segments", "walk_player"]),
        "--replay-physics" | "--one-cascade" => example.push("--bench"),
        "--capture-every" => example.extend(["--bench", "--capture"]),
        "--hud-geo" | "--hud-route" | "--hud-drive" => example.extend(["--capture-ui", "hud"]),
        "--hud-backdrop" => example.extend(["--capture-ui", "hud", "--hud-geo", "37.77,-122.42,90,15"]),
        "--card8-fps" | "--card8-seconds" | "--card8-speed" => example.push("--scene-cards"),
        "--scale-card-at" | "--scale-card-pin" | "--scale-card-match" | "--scale-card-tolerance" => example.push("--scale-card"),
        _ => {}
    }
    let modes: Vec<_> = [
        ("main", ""), ("main_play_look", "--play-look"), ("play", "--play"),
        ("net", "--connect local"), ("ui", "--ui"),
    ].into_iter().filter_map(|(mode, prefix)| {
        // The command itself selects the network parser. A double --connect
        // would exercise replacement of a host instead of a normal start.
        let prefix = if flag == "--connect" {
            if mode != "net" {
                return None;
            }
            ""
        } else {
            prefix
        };
        let mut line: Vec<_> = prefix.split_whitespace().chain(example.iter().copied()).map(String::from).collect();
        if flag == "--settings-layer" {
            // The parser opens this file. Always use the project's empty fixture.
            *line.last_mut()? = eo_data::native_dir().join(sample).to_str()?.to_owned();
        }
        activation::profile(&line).ok().map(|_| mode)
    }).collect();
    Some(json!({"label":label, "example":example, "modes":modes}))
}

/// A parser's answer about one name.
pub fn verdict(r: Result<()>) -> Value {
    match r {
        Ok(()) => json!({"verdict": "accepted"}),
        Err(e) => {
            let msg = format!("{e:#}");
            if msg.contains("unknown argument") {
                json!({"verdict": "unknown"})
            } else {
                json!({"verdict": "error", "message": msg})
            }
        }
    }
}

/// Names a parser must never be asked about: they end the process.
fn skipped(name: &str) -> bool {
    matches!(name, "--help" | "-h")
}

/// The census of `names` over every parser, and the play look's defaults.
pub fn census(names: &[String]) -> Value {
    activation::cold_options();
    // The real parsers apply both forms of each house setting, including
    // --no-house-plans. Keep these probes out of concurrent house fixtures.
    #[cfg(test)]
    let _house_flags = crate::house_furnishings::house_plan_guard();
    let mut rows = Vec::new();
    for name in names {
        if skipped(name) {
            rows.push(json!({"name": name, "skipped": "ends the process"}));
            continue;
        }
        let main = verdict(crate::census_parse_main(&[name.clone()]));
        let main_pl = verdict(crate::census_parse_main(&["--play-look".to_string(), name.clone()]));
        let play = verdict(crate::play::census_parse(name));
        let net = verdict(crate::net::census_parse(name));
        let ui = verdict(crate::ui::census_parse(name));
        let mut row = json!({"name": name, "main": main, "main_play_look": main_pl, "play": play, "net": net, "ui": ui});
        if let Some(argument) = argument_example(name) {
            row["argument"] = argument;
        }
        rows.push(row);
    }
    let play_look: Vec<Value> = crate::play::play_look_default_table()
        .into_iter()
        .map(|(on, off, d)| json!({"on": on, "off": off, "on_in_play_look": d}))
        .collect();
    json!({"names": rows, "play_look_defaults": play_look})
}

/// A complete parser sweep sets process-wide switches (including live car
/// materials) in both directions. Give the sweep its own process just as
/// the release tool does. A mutex here would still race unrelated readers.
#[cfg(test)]
pub(super) fn isolated_test(name: &str, check: impl FnOnce()) {
    const KEY: &str = "EO_CENSUS_TEST";
    if std::env::var(KEY).as_deref() == Ok(name) {
        check();
        return;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .env(KEY, name)
        .args(["--exact", name, "--test-threads=1"])
        .output()
        .expect("start the parser test in a fresh process");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(result.status.success() && stdout.contains("1 passed; 0 failed"),
            "{name}: {stdout}\n{}", String::from_utf8_lossy(&result.stderr));
}

/// The shared engine admits a two-file census as an offline tool. Accept a
/// single launch query here too, so this check never needs a game slot.
fn census_request(text: &str) -> Result<Value> {
    if text.trim_start().starts_with('{') {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Query { launch: Vec<String> }
        let query: Query = serde_json::from_str(text).context("read switch launch request")?;
        return launch_help(&query.launch);
    }
    let names: Vec<String> = text.lines().map(str::trim).filter(|l| l.starts_with('-')).map(String::from).collect();
    let mut result = census(&names);
    result["launch"] = activation::profiles()?;
    Ok(result)
}

/// `--switch-census IN OUT`: the census of the names in IN, written to OUT.
pub fn run(args: &[String]) -> Result<()> {
    let i = args.iter().position(|a| a == "--switch-census").context("--switch-census IN OUT")?;
    let input = args.get(i + 1).context("--switch-census IN OUT: no IN")?;
    let output = args.get(i + 2).context("--switch-census IN OUT: no OUT")?;
    let text = std::fs::read_to_string(input).with_context(|| format!("read {input}"))?;
    let out = census_request(&text)?;
    std::fs::write(output, serde_json::to_string_pretty(&out)?).with_context(|| format!("write {output}"))?;
    if let Some(rows) = out["names"].as_array() {
        eprintln!("switch census: {} names asked; written to {output}", rows.len());
    } else {
        eprintln!("switch launch report written to {output}");
    }
    Ok(())
}

pub fn wants_launch_help(raw: &[String]) -> bool {
    raw.iter().any(|s| skipped(s)) && raw.iter().any(|s| s == "--switch-report")
}

/// Resolve a single launch without creating a window or opening a connection.
/// Keep unobserved switches distinct from ones the selected profile turns off.
pub fn launch_help(raw: &[String]) -> Result<Value> {
    let start: Vec<_> = raw.iter().filter(|s| !skipped(s) && *s != "--switch-report").cloned().collect();
    let parser = match start.first().map(String::as_str) {
        Some("--play") => "play",
        Some("--connect") => "net",
        Some("--ui" | "--ui-bench") => "ui",
        _ if start.iter().any(|s| s == "--play-look") => "main_play_look",
        _ => "main",
    };
    let profile = activation::profile(&start)?;
    let registry: Value = serde_json::from_str(REGISTRY_JSON)?;
    let mut controls = std::collections::BTreeMap::new();
    for row in registry["switches"].as_array().context("missing switch registry")? {
        if row["read"] != true { continue; }
        let feature = row["feature"].as_str().context("unnamed switch")?;
        let form = |key: &str| row[key].as_str().filter(|flag| row["parser"][*flag][parser] == "accepted");
        let (on, off) = (form("on"), form("off"));
        let argument = &row["argument"];
        let takes_value = argument["modes"].as_array().is_some_and(|modes| modes.iter().any(|m| m == parser));
        if on.is_some() || off.is_some() || takes_value {
            let mut entry = json!({"on": on, "off": off});
            if let Some(reason) = registry["launch"]["inactive"][feature].as_str() {
                entry["inactive_reason"] = json!(reason);
            }
            if takes_value {
                entry["argument"] = argument.clone();
            }
            controls.insert(feature, entry);
        }
    }
    Ok(json!({
        "parser": parser, "quality": profile["quality"], "resolved": profile["resolved"],
        "controls": controls, "aliases": registry["launch"]["aliases"],
        "prerequisites": registry["launch"]["prerequisites"],
        "requires_any": registry["launch"]["requires_any"],
        "excluded_by": registry["launch"]["excluded_by"],
    }))
}

/// The registry's switch names (every form it lists).
pub fn registry_names() -> Vec<String> {
    let v: Value = serde_json::from_str(REGISTRY_JSON).unwrap_or(Value::Null);
    let mut names = Vec::new();
    if let Some(feats) = v.get("switches").and_then(Value::as_array) {
        for f in feats {
            for key in ["on", "off"] {
                if let Some(n) = f.get(key).and_then(Value::as_str) {
                    names.push(n.to_string());
                }
            }
        }
    }
    names.sort();
    names.dedup();
    names
}

/// Readable on/off pairs accepted by the real interactive-play parser.
pub fn play_switch_pairs() -> std::collections::BTreeSet<(String, String)> {
    let registry: Value = serde_json::from_str(REGISTRY_JSON).unwrap_or(Value::Null);
    registry["switches"].as_array().into_iter().flatten().filter_map(|row| {
        let on = row["on"].as_str()?;
        let off = row["off"].as_str()?;
        let accepted = |flag: &str| row["parser"][flag]["play"] == "accepted";
        (row["read"] == true && accepted(on) && accepted(off))
            .then(|| (on.to_owned(), off.to_owned()))
    }).collect()
}

/// The registry's names whose row's census status is `status` (`accepted_unread`, `refused`).
fn registry_names_with_status(status: &str) -> Vec<String> {
    let v: Value = serde_json::from_str(REGISTRY_JSON).unwrap_or(Value::Null);
    let mut names = Vec::new();
    for f in v.get("switches").and_then(Value::as_array).into_iter().flatten() {
        let has = f.get("status").and_then(Value::as_array).is_some_and(|s| s.iter().any(|x| x == status));
        if has {
            for key in ["on", "off"] {
                if let Some(n) = f.get(key).and_then(Value::as_str) {
                    names.push(n.to_string());
                }
            }
        }
    }
    names.sort();
    names
}

/// The `switch report:` line for the given command line (the program name left out).
pub fn report_line(raw: &[String]) -> String {
    let reg = registry_names();
    let unread = registry_names_with_status("accepted_unread");
    let given: Vec<&String> = raw.iter().filter(|a| a.starts_with("--") && *a != "--switch-report").collect();
    let missing: Vec<&str> = given.iter().filter(|a| reg.binary_search(a).is_err()).map(|a| a.as_str()).collect();
    let inert: Vec<&str> = given.iter().filter(|a| unread.binary_search(a).is_ok()).map(|a| a.as_str()).collect();
    let list = |v: &[&str]| if v.is_empty() { String::new() } else { format!(" [{}]", v.join(" ")) };
    format!(
        "switch report: registry {} names; given {}; registered {}; unregistered {}{}; read by nothing {}{}; {}",
        reg.len(),
        given.len(),
        given.len() - missing.len(),
        missing.len(),
        list(&missing),
        inert.len(),
        list(&inert),
        activation::summary(raw),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_controls_publish_only_examples_the_selected_mode_accepts() {
        isolated_test("switch_census::tests::value_controls_publish_only_examples_the_selected_mode_accepts", || {
            let start = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
            let help = launch_help(&start("--play --switch-report --help")).unwrap();
            for flag in ["quality", "ride-train", "bus-sign-route", "bus-livery", "planet-at", "planet-package"] {
                let item = &help["controls"][flag];
                assert!(item["on"].is_null(), "{flag} requires a value");
                let sample = item["argument"]["example"].as_array().unwrap();
                assert_eq!(sample[0], format!("--{flag}"));
                let mut raw = start("--play");
                raw.push(sample[0].as_str().unwrap().into());
                assert!(activation::profile(&raw).is_err());
                raw.push(sample[1].as_str().unwrap().into());
                activation::profile(&raw).unwrap();
            }
            assert_eq!(help["controls"]["ride-train"]["off"], "--no-ride-train");
            let net = launch_help(&start("--connect local --switch-report --help")).unwrap();
            assert!(net["controls"].get("ride-train").is_none());
            assert_eq!(net["controls"]["bus-sign-route"]["argument"]["example"], json!(["--bus-sign-route", "14"]));
            assert!(activation::profile(&start("--play --planet-at 91,0,0")).is_err());
            assert!(activation::profile(&start("--play --ride-train unknown")).is_err());
        });
    }

    #[test]
    fn launch_help_uses_the_selected_parser_and_leaves_unknown_values_unset() {
        isolated_test("switch_census::tests::launch_help_uses_the_selected_parser_and_leaves_unknown_values_unset", || {
            let args = |line: &str| line.split_whitespace().map(String::from).collect::<Vec<_>>();
            for plain in ["--play --help", "--play --switch-report", "--help"] {
                assert!(!wants_launch_help(&args(plain)));
            }
            let start = args("--play --help --switch-report");
            assert!(wants_launch_help(&start));
            let base = launch_help(&start).unwrap();
            assert_eq!(base["parser"], "play");
            assert_eq!(base["resolved"]["npc-daily"], true);
            assert_eq!(base["resolved"]["npc-interact"], true);
            assert_eq!(base["resolved"]["npc-voice"], false);
            assert_eq!(base["controls"]["boats"]["off"], "--no-boats");
            assert_eq!(base["controls"]["boat-motion"]["on"], "--boat-motion");
            assert_eq!(base["prerequisites"]["boat-motion"], json!(["boats", "water"]));
            assert_eq!(base["aliases"]["car-door-animation"], "vehicle-entry");
            assert!(base["resolved"].get("car-door-animation").is_none());
            assert_eq!(census_request(r#"{"launch":["--play"]}"#).unwrap(), base);
            assert!(census_request(r#"{"launch":[],"unexpected":true}"#).is_err());
            assert!(census_request(r#"{"launch":true}"#).is_err());
            let off = launch_help(&args("--play --no-npc-interact --no-boats --no-car-door-animation --switch-report -h")).unwrap();
            for flag in ["npc-interact", "boats", "boat-motion", "vehicle-entry"] {
                assert_eq!(off["resolved"][flag], false, "{flag}");
            }
            let net = launch_help(&args("--connect local --switch-report --help")).unwrap();
            assert_eq!(net["parser"], "net");
            assert!(net.get("arguments").is_none());
            assert!(launch_help(&args("--play --switch-report --help --qa-planted-no-such-switch")).is_err());
        });
    }

    #[test]
    fn retired_unwired_controls_are_rejected_in_every_launch_mode() {
        let controls = ["camera-style", "haze-visibility", "sky-calibration",
            "swash-line", "terminator-bias", "veg-scans", "car-traffic", "people-near"];
        let names: Vec<_> = controls.iter().flat_map(|name|
            [format!("--{name}"), format!("--no-{name}")]).collect();
        let report = census(&names);
        let rows = report["names"].as_array().unwrap();
        assert_eq!(rows.len(), names.len());
        for row in rows {
            for mode in ["main", "main_play_look", "play", "net", "ui"] {
                assert_eq!(row[mode]["verdict"], "unknown", "{mode} {row}");
            }
        }
    }

    #[test]
    fn switch_census_knows_a_real_switch_and_refuses_a_made_up_one() {
        let out = census(&["--play-look".to_string(), "--qa-planted-no-such-switch".to_string()]);
        let rows = out["names"].as_array().unwrap();
        assert_eq!(rows[0]["main"]["verdict"], "accepted", "{out}");
        assert_eq!(rows[1]["main"]["verdict"], "unknown", "{out}");
        assert_eq!(rows[1]["play"]["verdict"], "unknown", "{out}");
        assert!(!out["play_look_defaults"].as_array().unwrap().is_empty());
    }

    #[test]
    fn switch_census_registry_holds_the_play_look() {
        let reg = registry_names();
        assert!(reg.len() > 100, "{} names", reg.len());
        assert!(reg.binary_search(&"--play-look".to_string()).is_ok());
        let line = report_line(&["--play-look".to_string(), "--qa-planted-no-such-switch".to_string()]);
        assert!(line.contains("registered 1; unregistered 1 [--qa-planted-no-such-switch]"), "{line}");
        assert!(line.contains("read by nothing 0"), "{line}");
    }

    /// Every name the tracked registry lists gets the verdicts it records from each parser,
    /// and the play look's defaults are the ones it records: a parser change that is not
    /// followed by `switch_registry.py build` fails here (and in CI).
    #[test]
    fn switch_census_registry_matches_the_parsers() {
        isolated_test("switch_census::tests::switch_census_registry_matches_the_parsers", check_registry);
    }

    fn check_registry() {
        let reg: Value = serde_json::from_str(REGISTRY_JSON).expect("the registry parses");
        let mut want: Vec<(String, Value)> = Vec::new();
        let mut play_look: std::collections::BTreeMap<String, String> = Default::default();
        for f in reg["switches"].as_array().expect("switches") {
            for (name, v) in f["parser"].as_object().expect("parser") {
                want.push((name.clone(), v.clone()));
            }
            if let Some(d) = f["play_look_default"].as_str() {
                for key in ["on", "off"] {
                    if let Some(n) = f[key].as_str() {
                        play_look.insert(n.to_string(), d.to_string());
                    }
                }
            }
        }
        for d in reg["documented"].as_array().into_iter().flatten() {
            want.push((d["name"].as_str().expect("name").to_string(), d["parser"].clone()));
        }
        assert!(want.len() > 1000, "{} names", want.len());
        let names: Vec<String> = want.iter().map(|(n, _)| n.clone()).collect();
        let got = census(&names);
        let mut wrong = Vec::new();
        let by_name: std::collections::BTreeMap<_, _> = got["names"].as_array().unwrap().iter()
            .filter_map(|r| Some((r["name"].as_str()?, &r["argument"]))).collect();
        for row in reg["switches"].as_array().unwrap() {
            let Some(on) = row["on"].as_str() else { continue };
            let example = by_name.get(on).copied().unwrap_or(&Value::Null);
            // A recognized flag with a missing operand must not disappear from
            // the review just because none of the parsers accept it by itself.
            if example.is_null() && row["parser"][on].as_object().is_some_and(|modes|
                modes.values().any(|v| v == "error") && modes.values().all(|v| v != "accepted"))
            {
                wrong.push(format!("{on} needs a complete launch example"));
            }
            if *example != row["argument"] || example["modes"].as_array().is_some_and(Vec::is_empty) {
                wrong.push(format!("{on} argument differs from the parser probe or has no accepted example"));
            }
        }
        let _guard = crate::house_furnishings::house_plan_guard();
        let launch = activation::profiles().unwrap();
        for (key, value) in launch.as_object().unwrap() {
            if reg["launch"][key] != *value {
                wrong.push(format!("launch {key} differs from the fresh mode parsers"));
            }
        }
        for ((name, v), row) in want.iter().zip(got["names"].as_array().expect("names")) {
            let now: serde_json::Map<String, Value> = if row.get("skipped").is_some() {
                Default::default()
            } else {
                ["main", "main_play_look", "play", "net", "ui"].iter().map(|k| (k.to_string(), row[*k]["verdict"].clone())).collect()
            };
            if v.as_object() != Some(&now) {
                wrong.push(format!("{name}: recorded {v}, now {}", Value::Object(now)));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for row in got["play_look_defaults"].as_array().expect("defaults") {
            let d = if row["on_in_play_look"].as_bool() == Some(true) { "on" } else { "off" };
            for key in ["on", "off"] {
                let n = row[key].as_str().expect("name");
                if let Some(rec) = play_look.get(n) {
                    seen.insert(n.to_string());
                    if rec != d {
                        wrong.push(format!("{n}: play look recorded {rec}, now {d}"));
                    }
                }
            }
        }
        for n in play_look.keys().filter(|n| !seen.contains(*n)) {
            wrong.push(format!("{n}: recorded a play-look default, the play look no longer reads it"));
        }
        assert!(wrong.is_empty(), "registry stale ({} differences): run native/tools/switch_registry.py build\n{}", wrong.len(), wrong.join("\n"));
    }
}
