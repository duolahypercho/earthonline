//! Check the result of changing every advertised, reversible launch choice.
//! The parser and the registry can agree while a later default silently undoes
//! the user's choice. Run each mode in isolation from the rest of the suite.
use super::{activation, isolated_test, launch_help};
use serde_json::Value;
use std::collections::BTreeSet;

fn names(v: &Value) -> impl Iterator<Item = &str> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|item| item.as_str().unwrap())
}

fn enable(
    name: &str,
    report: &Value,
    current: &Value,
    added: &mut BTreeSet<String>,
    flags: &mut Vec<String>,
) {
    if !added.insert(name.to_owned()) {
        return;
    }
    // A group supplies defaults. Name its particular sources after the group.
    let control = &report["controls"][name];
    if let Some(on) = control["on"].as_str() {
        flags.push(on.to_owned());
    } else {
        // File options are parsed here. Their loaders have separate asset tests.
        let example = &control["argument"]["example"];
        assert!(names(example).next().is_some(), "no launch form for {name}");
        flags.extend(names(example).map(String::from));
    }
    for parent in names(&report["prerequisites"][name]) {
        if current[parent] != true {
            enable(parent, report, current, added, flags);
        }
    }
    let sources = &report["requires_any"][name];
    if !names(sources).any(|key| current[key] == true) {
        if let Some(source) = names(sources).next() {
            enable(source, report, current, added, flags);
        }
    }
    for conflict in names(&report["excluded_by"][name]) {
        if current[conflict] == true {
            let off = &report["controls"][conflict]["off"];
            flags.push(
                off.as_str()
                    .unwrap_or_else(|| panic!("{name} has no way to disable {conflict}"))
                    .into(),
            );
        }
    }
}

fn resolved(line: &[String]) -> Value {
    activation::profile(line).unwrap_or_else(|e| panic!("{line:?}: {e:#}"))["resolved"].take()
}

fn exercise(mode: &str) {
    eo_data::external::set_default_enabled(false);
    let start = [mode.to_string()];
    let report = launch_help(&start).unwrap();
    let base = &report["resolved"];
    let mut direct = 0;
    let mut dependent = 0;
    let mut errors = Vec::new();
    for (name, control) in report["controls"].as_object().unwrap() {
        if report["aliases"][name].is_string() || control["inactive_reason"].is_string() {
            continue;
        }
        let Some(initial) = base[name].as_bool() else {
            continue;
        };
        let Some(flag) = control[if initial { "off" } else { "on" }].as_str() else {
            continue;
        };
        let line = [mode.to_owned(), flag.to_owned()];
        let changed = resolved(&line);
        if changed[name] == !initial {
            direct += 1;
            continue;
        }
        // A parent can prevent activation. It can never excuse a broken off switch.
        if initial {
            errors.push(format!("{mode} {flag} left {name} at {}", changed[name]));
            continue;
        }
        let mut supported = start.to_vec();
        enable(
            name,
            &report,
            &changed,
            &mut BTreeSet::new(),
            &mut supported,
        );
        if supported == line || resolved(&supported)[name] != true {
            errors.push(format!("{name} not enabled by {supported:?}"));
            continue;
        }
        if let Some(off) = control["off"].as_str() {
            supported.push(off.into());
            if resolved(&supported)[name] != false {
                errors.push(format!("{name} not disabled by {supported:?}"));
            }
        }
        dependent += 1;
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
    assert!(direct > 0 && dependent > 0, "{mode}: no override coverage");
    let final_state = resolved(&start);
    for (name, value) in base.as_object().unwrap() {
        assert_eq!(
            final_state[name], *value,
            "{mode}: {name} leaked from another launch"
        );
    }
}

#[test]
fn play_overrides_reach_the_selected_subsystem() {
    isolated_test(
        "switch_census::overrides::play_overrides_reach_the_selected_subsystem",
        || exercise("--play"),
    );
}

#[test]
fn capture_overrides_reach_the_selected_subsystem() {
    isolated_test(
        "switch_census::overrides::capture_overrides_reach_the_selected_subsystem",
        || exercise("--play-look"),
    );
}
