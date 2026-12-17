//! One controller for the live sky flags (the `SkyOptions` booleans the live
//! editor, the MCP scene and the command line all share).
//!
//! `SPECS` is generated at build time from every `bool` field of `SkyOptions`
//! (eo-render/src/sky.rs): every surface (editor sync/send, MCP
//! `earth_features`/`earth_apply`, the Flags panel rows, the command line and
//! its controller) reads it, so a new live bool added to `SkyOptions` is picked
//! up automatically. The controller can set every matching flag on or off, or
//! toggle every matching flag, and it accepts a name-prefix filter as well as
//! the actual command-line parameter forms (`--fog` / `--no-fog`, ...).
use anyhow::{Context, Result, bail, ensure};
use eo_render::sky::SkyOptions;
use serde_json::Value;

/// One live boolean flag: its live-editor field name, its CLI parameter base
/// (`--<cli>` / `--no-<cli>`), and its `SkyOptions` accessors.
pub struct FlagSpec {
    pub name: &'static str,
    pub cli: &'static str,
    pub get: fn(&SkyOptions) -> bool,
    pub set: fn(&mut SkyOptions, bool),
}

// Built by eo-app/build.rs from every `pub <name>: bool` field of SkyOptions.
include!(concat!(env!("OUT_DIR"), "/sky_flags_generated.rs"));

/// The live flags' field names, in `SPECS` order. Every surface (the live step,
/// the MCP scene, the editor pages, the CLI controller) derives its list from
/// `SPECS`, so one new row here loads the flag everywhere automatically.
pub fn names() -> impl Iterator<Item = &'static str> {
    SPECS.iter().map(|s| s.name)
}

/// The exact live-editor field name, if `name` is one of `SPECS`.
pub fn field_index(name: &str) -> Option<usize> {
    SPECS.iter().position(|s| s.name == name)
}

/// Whether `name` is a live flag's editor field.
pub fn is_live(name: &str) -> bool {
    field_index(name).is_some()
}

/// What the controller does to each selected flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    On,
    Off,
    Toggle,
}

impl Action {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "on" | "all-on" | "all_on" => Some(Action::On),
            "off" | "all-off" | "all_off" => Some(Action::Off),
            "toggle" | "all-toggle" | "all_toggle" | "toggle-all" | "toggle_all" => Some(Action::Toggle),
            _ => None,
        }
    }

    pub fn apply(self, current: bool) -> bool {
        match self {
            Action::On => true,
            Action::Off => false,
            Action::Toggle => !current,
        }
    }
}

fn normalize(s: &str) -> String {
    s.trim()
        .trim_start_matches("--")
        .trim_end_matches('*')
        .to_ascii_lowercase()
        .replace('_', "-")
}

/// The flag index for a live-editor field name or a CLI parameter base
/// (`cloud_shadows`, `cloud-shadows`, `contact`, `contact-shadows`, ...).
pub fn index_of(name: &str) -> Option<usize> {
    let n = normalize(name);
    if n.is_empty() {
        return None;
    }
    SPECS.iter().position(|s| normalize(s.name) == n || s.cli == n)
}

/// An actual parameter form (`--fog`, `--no-fog`, `--contact-shadows`,
/// `--no-contact-shadows`, ...): the flag index and the state the form sets.
pub fn parse_switch(arg: &str) -> Option<(usize, bool)> {
    if let Some(name) = arg.strip_prefix("--no-") {
        return index_of(name).map(|i| (i, false));
    }
    let name = arg.strip_prefix("--")?;
    index_of(name).map(|i| (i, true))
}

/// `parse_switch` plus whether the form used the negating `--no-` prefix,
/// for callers whose value is a boolean (MCP/editor change maps).
pub fn parse_parameter(arg: &str) -> Option<(usize, bool)> {
    if let Some(name) = arg.strip_prefix("--no-") {
        return index_of(name).map(|i| (i, true));
    }
    let name = arg.strip_prefix("--")?;
    index_of(name).map(|i| (i, false))
}

/// The flags whose live-editor name or CLI parameter starts with `prefix`.
/// An empty prefix, `all` or `*` selects every flag.
pub fn matching(prefix: &str) -> Vec<usize> {
    let n = normalize(prefix);
    if n.is_empty() || n == "all" {
        return (0..SPECS.len()).collect();
    }
    SPECS
        .iter()
        .enumerate()
        .filter(|(_, s)| normalize(s.name).starts_with(&n) || s.cli.starts_with(&n))
        .map(|(i, _)| i)
        .collect()
}

/// The distinct first words of the CLI parameter names, for the editor's
/// prefix picker (`cloud`, `lamp`, `wet`, ...).
pub fn prefixes() -> Vec<&'static str> {
    let mut words: Vec<&'static str> = SPECS
        .iter()
        .filter_map(|s| s.cli.split('-').next())
        .collect();
    words.sort_unstable();
    words.dedup();
    words
}

fn selected(prefix: &str) -> Result<Vec<usize>> {
    let list = matching(prefix);
    ensure!(
        !list.is_empty(),
        "no live flags match prefix {prefix:?}; use earth_features for the flag names"
    );
    Ok(list)
}

/// Apply `action` to every flag matching `prefix`, returning the edited field names.
#[cfg(test)]
pub fn apply_sky(sky: &mut SkyOptions, action: Action, prefix: &str) -> Result<Vec<&'static str>> {
    let list = selected(prefix)?;
    Ok(list
        .into_iter()
        .map(|i| {
            let s = &SPECS[i];
            (s.set)(sky, action.apply((s.get)(sky)));
            s.name
        })
        .collect())
}

/// Apply `action` to every flag matching `prefix`, starting from a map of
/// live-editor field values; returns the resulting field/value pairs.
pub fn action_fields(
    values: &std::collections::BTreeMap<String, Value>,
    action: Action,
    prefix: &str,
) -> Result<Vec<(String, bool)>> {
    let list = selected(prefix)?;
    Ok(list
        .into_iter()
        .map(|i| {
            let s = &SPECS[i];
            let current = values.get(s.name).and_then(Value::as_bool).unwrap_or(false);
            (s.name.to_owned(), action.apply(current))
        })
        .collect())
}

/// Parse the controller value from MCP/editor changes: `"on"`, `"off"`,
/// `"toggle"`, or `{"action": "...", "prefix": "..."}`.
pub fn request_from_value(v: &Value) -> Result<(Action, String)> {
    match v {
        Value::String(s) => {
            let action = Action::parse(s).with_context(|| {
                format!("flags controller expects on, off or toggle, not {s:?}")
            })?;
            Ok((action, String::new()))
        }
        Value::Object(m) => {
            for key in m.keys() {
                ensure!(
                    key == "action" || key == "prefix",
                    "flags controller takes action and prefix, not {key}"
                );
            }
            let action = m
                .get("action")
                .and_then(Value::as_str)
                .context("flags controller needs an action: on, off or toggle")
                .and_then(|s| {
                    Action::parse(s)
                        .with_context(|| format!("flags controller expects on, off or toggle, not {s:?}"))
                })?;
            let prefix = match m.get("prefix") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(_) => bail!("flags controller prefix must be a string"),
            };
            selected(&prefix)?;
            Ok((action, prefix))
        }
        _ => bail!("flags controller expects on, off or toggle, or {{action, prefix}}"),
    }
}

/// A controller token parsed from the command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ControlKind {
    Action(Action),
    Prefix(String),
}

/// Parse a controller command-line argument (`--flags <on|off|toggle>`,
/// `--no-flags`, `--flags-on`, `--flags-off`, `--flags-toggle`,
/// `--flags-prefix <prefix>`); returns the token's meaning and how many
/// following arguments it consumes.
pub fn parse_control(flag: &str, next: Option<&str>) -> Result<Option<(ControlKind, usize)>> {
    let consume_prefix = |prefix: &str| -> Result<String> {
        selected(prefix)?;
        Ok(prefix.to_owned())
    };
    if let Some(action) = flag.strip_prefix("--flags=") {
        return Ok(Some((
            ControlKind::Action(
                Action::parse(action).with_context(|| {
                    format!("--flags expects on, off or toggle, not {action:?}")
                })?,
            ),
            0,
        )));
    }
    if let Some(prefix) = flag.strip_prefix("--flags-prefix=") {
        return Ok(Some((ControlKind::Prefix(consume_prefix(prefix)?), 0)));
    }
    match flag {
        "--flags" => {
            let action = next.context("--flags needs on, off or toggle")?;
            let action = Action::parse(action).with_context(|| {
                format!("--flags expects on, off or toggle, not {action:?}")
            })?;
            Ok(Some((ControlKind::Action(action), 1)))
        }
        "--no-flags" => Ok(Some((ControlKind::Action(Action::Off), 0))),
        "--flags-on" => Ok(Some((ControlKind::Action(Action::On), 0))),
        "--flags-off" => Ok(Some((ControlKind::Action(Action::Off), 0))),
        "--flags-toggle" => Ok(Some((ControlKind::Action(Action::Toggle), 0))),
        "--flags-prefix" => {
            let prefix = next.context("--flags-prefix needs a prefix (or all)")?;
            if prefix.starts_with("--") {
                bail!("--flags-prefix needs a prefix (or all), not {prefix}");
            }
            Ok(Some((ControlKind::Prefix(consume_prefix(prefix)?), 1)))
        }
        _ => Ok(None),
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Set(bool),
    Act(Action),
}

/// Resolve every controller action and explicit live-flag switch in `raw`
/// over the already-parsed sky options, in command-line order.
pub fn resolve_cli(raw: &[String], sky: &mut SkyOptions) {
    let mut ops: Vec<Vec<Op>> = vec![Vec::new(); SPECS.len()];
    let mut prefix = String::new();
    let mut i = 0;
    while i < raw.len() {
        let token = raw[i].as_str();
        let next = raw.get(i + 1).map(String::as_str);
        if let Ok(Some((kind, consumed))) = parse_control(token, next) {
            match kind {
                ControlKind::Prefix(p) => prefix = p,
                ControlKind::Action(action) => {
                    for idx in matching(&prefix) {
                        ops[idx].push(Op::Act(action));
                    }
                }
            }
            i += 1 + consumed;
            continue;
        }
        if let Some((idx, target)) = parse_switch(token) {
            ops[idx].push(Op::Set(target));
            // Mutual exclusion in quality::Switches: the last of the two wins.
            if target {
                match SPECS[idx].cli {
                    "cmaa2" => {
                        if let Some(i) = index_of("metalfx") {
                            ops[i].push(Op::Set(false));
                        }
                    }
                    "metalfx" => {
                        if let Some(i) = index_of("cmaa2") {
                            ops[i].push(Op::Set(false));
                        }
                    }
                    _ => {}
                }
            }
        }
        // Group switches whose existing parser arms also move live flags.
        match token {
            "--wet-surfaces" | "--no-wet-surfaces" => {
                let on = token == "--wet-surfaces";
                if let Some(i) = index_of("lamp-streaks") {
                    ops[i].push(Op::Set(on));
                }
            }
            "--night-photometry" | "--no-night-photometry" => {
                let on = token == "--night-photometry";
                for name in ["lit-rooms", "room-depth", "lamp-bounce"] {
                    if let Some(i) = index_of(name) {
                        ops[i].push(Op::Set(on));
                    }
                }
            }
            "--volumetric-clouds" => {
                for name in ["clouds", "cloud-shadows"] {
                    if let Some(i) = index_of(name) {
                        ops[i].push(Op::Set(true));
                    }
                }
            }
            "--car-signals" | "--no-car-signals" => {
                let on = token == "--car-signals";
                if let Some(i) = index_of("vehicle-signal-lights") {
                    ops[i].push(Op::Set(on));
                }
            }
            _ => {}
        }
        i += 1;
    }
    for (idx, ops) in ops.into_iter().enumerate() {
        if ops.is_empty() {
            continue;
        }
        let spec = &SPECS[idx];
        let mut v = (spec.get)(sky);
        for op in ops {
            v = match op {
                Op::Set(b) => b,
                Op::Act(action) => action.apply(v),
            };
        }
        (spec.set)(sky, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn table_has_every_live_flag_once_and_actual_parameters_map_to_it() {
        let all: Vec<&str> = names().collect();
        assert!(all.len() >= 24, "only {} live flags generated", all.len());
        assert_eq!(all.len(), SPECS.len());
        for (i, spec) in SPECS.iter().enumerate() {
            assert_eq!(spec.name, all[i]);
            assert_eq!(field_index(spec.name), Some(i));
            assert!(is_live(spec.name));
            assert!(!is_live("not-a-live-flag"));
            assert!(parse_switch(&format!("--{}", spec.cli)) == Some((i, true)), "{}", spec.cli);
            assert!(parse_switch(&format!("--no-{}", spec.cli)) == Some((i, false)), "{}", spec.cli);
            assert!(parse_switch(&format!("--{}", spec.name)) == Some((i, true)), "{}", spec.name);
            assert!(parse_parameter(&format!("--no-{}", spec.cli)) == Some((i, true)), "{}", spec.cli);
        }
        assert_eq!(parse_switch("--not-a-live-flag"), None);
        let mut uniq = std::collections::BTreeSet::new();
        for name in names() {
            assert!(uniq.insert(name), "duplicate live flag {name}");
        }
    }

    #[test]
    fn prefix_matching_selects_groups_and_all_forms_work() {
        let names = |p: &str| matching(p).into_iter().map(|i| SPECS[i].name).collect::<Vec<_>>();
        assert_eq!(names("").len(), super::SPECS.len());
        assert_eq!(names("all"), super::names().collect::<Vec<_>>());
        assert_eq!(names("*"), super::names().collect::<Vec<_>>());
        assert!(names("cloud").contains(&"clouds") && names("cloud").contains(&"cloud_shadows"));
        assert_eq!(names("cloud-shadows"), ["cloud_shadows"]);
        assert_eq!(names("cloud_shadows"), ["cloud_shadows"]);
        assert!(names("lamp").contains(&"lamp_streaks") && names("lamp").contains(&"lamp_bounce"));
        assert!(names("wet").contains(&"wet") && names("wet").contains(&"wet_surfaces"));
        assert_eq!(names("--no-room"), Vec::<&str>::new());
        assert_eq!(names("room"), ["room_depth"]);
    }

    #[test]
    fn actions_set_all_or_toggle_a_prefix() {
        let mut sky = SkyOptions::default();
        for s in SPECS {
            (s.set)(&mut sky, false);
        }
        let changed = apply_sky(&mut sky, Action::On, "").unwrap();
        assert_eq!(changed.len(), SPECS.len());
        assert!(SPECS.iter().all(|s| (s.get)(&sky)));
        apply_sky(&mut sky, Action::Off, "cloud").unwrap();
        assert!(!sky.clouds && !sky.cloud_shadows && sky.fog);
        apply_sky(&mut sky, Action::Toggle, "lamp").unwrap();
        assert!(!sky.lamp_streaks && !sky.lamp_bounce && sky.fog);
        apply_sky(&mut sky, Action::Toggle, "cloud").unwrap();
        assert!(sky.clouds && sky.cloud_shadows);
        assert!(apply_sky(&mut sky, Action::Off, "nothing-matches").is_err());
    }

    #[test]
    fn controller_values_accept_actions_and_prefixes() {
        assert_eq!(request_from_value(&Value::String("toggle".into())).unwrap(), (Action::Toggle, String::new()));
        let v = serde_json::json!({"action":"off","prefix":"cloud"});
        assert_eq!(request_from_value(&v).unwrap(), (Action::Off, "cloud".into()));
        assert!(request_from_value(&serde_json::json!({"action":"on","prefix":"nope"})).is_err());
        assert!(request_from_value(&serde_json::json!({"action":"sideways"})).is_err());
        let mut values = BTreeMap::new();
        for s in SPECS {
            values.insert(s.name.to_owned(), Value::Bool(false));
        }
        let fields: BTreeMap<String, bool> = action_fields(&values, Action::On, "cloud")
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(fields.get("clouds"), Some(&true));
        assert_eq!(fields.get("cloud_shadows"), Some(&true));
        assert!(fields.keys().all(|k| k.starts_with("cloud")));
    }

    #[test]
    fn cli_controller_uses_last_switch_order_and_prefix() {
        let mut sky = SkyOptions::default();
        for s in SPECS {
            (s.set)(&mut sky, false);
        }
        let raw = |line: &[&str]| line.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        resolve_cli(&raw(&["--flags-on", "--no-fog", "--flags-prefix", "cloud", "--flags-toggle", "--flags-prefix", "all", "--flags-off"]), &mut sky);
        assert!(SPECS.iter().all(|s| !(s.get)(&sky)));
        resolve_cli(&raw(&["--flags-on", "--no-fog", "--flags-prefix", "cloud", "--flags-toggle"]), &mut sky);
        assert!(!sky.fog && !sky.clouds && !sky.cloud_shadows && sky.taa);
        resolve_cli(&raw(&["--flags", "on", "--no-clouds", "--flags-toggle"]), &mut sky);
        // cloud_flags off by --no-clouds, then toggle flips everything else from on to off and clouds back on
        assert!(sky.clouds && !sky.fog && !sky.taa);
        resolve_cli(&raw(&["--flags-toggle", "--no-fog"]), &mut sky);
        assert!(!sky.clouds && !sky.fog && sky.taa);
    }

    #[test]
    fn cli_parsers_accept_the_controller_and_new_actual_parameters() {
        let parse = |line: &[&str]| {
            let mut raw = vec!["--play-look".to_string()];
            raw.extend(line.iter().map(|s| s.to_string()));
            crate::parse_args_from(&raw).unwrap_or_else(|e| panic!("{line:?}: {e:#}"))
        };
        let all = parse(&["--flags", "on"]);
        assert!(SPECS.iter().all(|s| (s.get)(&all.look.sky)));
        let off = parse(&["--flags", "off"]);
        assert!(SPECS.iter().all(|s| !(s.get)(&off.look.sky)));
        let base = parse(&[]);
        let prefix = parse(&["--flags-prefix", "cloud", "--flags", "off"]);
        assert!(!prefix.look.sky.clouds && !prefix.look.sky.cloud_shadows);
        assert_eq!(prefix.look.sky.marine_fog, base.look.sky.marine_fog);
        let mixed = parse(&["--flags", "on", "--no-fog"]);
        assert!(!mixed.look.sky.fog && mixed.look.sky.clouds && mixed.look.sky.taa);
        let toggled = parse(&["--flags", "on", "--no-fog", "--flags-toggle"]);
        assert!(toggled.look.sky.fog && !toggled.look.sky.clouds);
        let cmaa = parse(&["--metalfx", "--cmaa2"]);
        assert!(cmaa.look.sky.cmaa2 && !cmaa.look.sky.metalfx);
        let mfx = parse(&["--cmaa2", "--metalfx"]);
        assert!(mfx.look.sky.metalfx && !mfx.look.sky.cmaa2);
        let actual = parse(&["--no-clouds", "--no-moon-stars", "--night-shaping", "--flags-prefix", "lamp", "--flags-toggle"]);
        assert!(!actual.look.sky.clouds && !actual.look.sky.moon_stars && actual.look.sky.night_shaping);
        assert!(crate::parse_args_from(&["--flags".into(), "off".into()]).is_ok());
        assert!(crate::parse_args_from(&["--flags".into(), "sideways".into()]).is_err());
        assert!(crate::parse_args_from(&["--flags-prefix".into(), "nope".into()]).is_err());
        assert!(crate::parse_args_from(&["--flags".into()]).is_err());
    }
}
