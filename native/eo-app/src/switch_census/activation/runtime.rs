//! Explain the configuration separately from what the live world has produced.
//! Keep measurements scoped to the presented scene. A resident instance is
//! evidence that the tile produced it, not that a particular pixel saw it.
use super::{Values, measured, values};
use crate::{Args, props::PropsRuntime, switch_census::REGISTRY_JSON};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

#[derive(Default)]
struct Launch {
    quality: String,
    explicit: BTreeMap<String, (usize, bool)>,
    inserted: Values,
    before: Values,
    resolved: Values,
}

impl Launch {
    fn new(raw: &[String], quality: &str, before: Values, resolved: Values) -> Self {
        let mut launch = Self { quality: quality.into(), before, resolved, ..Default::default() };
        let split = raw.iter().position(|s| s == "--measured-defaults").unwrap_or(0);
        for (i, arg) in raw.iter().enumerate() {
            let Some(name) = arg.strip_prefix("--") else { continue };
            let (name, on) = name.strip_prefix("no-").map_or((name, true), |s| (s, false));
            if i < split {
                launch.inserted.insert(name.into(), on);
            } else {
                launch.explicit.insert(name.into(), (i, on));
            }
        }
        launch
    }
}

static START: OnceLock<Launch> = OnceLock::new();

pub(crate) fn record(args: &Args, raw: &[String], before: Values, play: Values) {
    let mut resolved = values(args, raw);
    resolved.extend(play);
    let launch = Launch::new(raw, args.quality.name(), before, resolved);
    if raw.iter().any(|s| s == "--switch-report") {
        eprintln!("play options, {} resolved, {} enabled, {} changed by settings",
            launch.resolved.len(), launch.resolved.values().filter(|&&on| on).count(),
            launch.resolved.iter().filter(|(k, v)| launch.before.get(*k) != Some(*v)).count());
    }
    let _ = START.set(launch);
}

struct Props<'a> {
    on: bool,
    loaded: bool,
    regional: bool,
    counts: HashMap<String, usize>,
    revision: &'a str,
}

impl Props<'_> {
    fn observe(&self, name: &str, row: &mut Value) {
        let markers: &[&str] = match name {
            "wire-gauge" => &["gauge contact wires"],
            "wire-junctions" => &["junction contacts"],
            "tree-walk-room" => &["walk room trees"],
            "arbor-fit" => &["fitted arbor trees"],
            "fern-pinnae" => &["woodland fern"],
            "ivy-albedo" => &["woodland ivy groundcover patches"],
            "verge-bark" => &["mossy fallen woodland logs", "mossy woodland root flares"],
            _ => return,
        };
        if self.regional {
            row["inactive_reason"] = json!("regional view has no city tile observations");
            return;
        }
        row["initialized"] = json!(self.loaded);
        if row["resolved"] != true || !row["inactive_reason"].is_null() {
            return;
        }
        if !self.loaded || self.counts.is_empty() {
            row["inactive_reason"] = json!(if self.on { "waiting for resident props" } else { "props disabled" });
            return;
        }
        let count: usize = markers.iter().filter_map(|&k| self.counts.get(k)).sum();
        row["scene_eligible"] = json!(count > 0);
        if count == 0 {
            row["inactive_reason"] = json!("no matching instances in resident tiles");
        } else if matches!(name, "fern-pinnae" | "ivy-albedo" | "verge-bark") {
            // The plant count alone cannot establish which material, LOD
            // or fallback the renderer used.
            row["eligible_instances"] = json!(count);
        } else {
            row["last_effect"] = json!({"resident_count": count, "measure": markers[0], "revision": self.revision});
        }
    }
}

fn explain(start: &Launch, registry: &Value, groups: &Value, rendering: &Value, props: &Props<'_>) -> Value {
    let mut controls = BTreeMap::new();
    for section in ["launch_switches", "options"] {
        for (key, item) in rendering[section].as_object().into_iter().flatten() {
            if let Some(name) = item["switches"][0].as_str().and_then(|k| k.strip_prefix("--")) {
                controls.insert(name, (key, item));
            }
        }
    }
    let mut decisions = BTreeMap::new();
    for group in groups.as_array().into_iter().flatten() {
        for name in group["features"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            decisions.insert(name, group);
        }
    }
    let launch = &registry["launch"];
    let mut report = serde_json::Map::new();
    for spec in registry["switches"].as_array().into_iter().flatten() {
        let Some(name) = spec["feature"].as_str() else { continue };
        if launch["aliases"][name].is_string() { continue; }
        let on = spec["on"].as_str().or_else(|| spec["off"].as_str()).unwrap_or("");
        let modes: Vec<_> = spec["parser"][on].as_object().into_iter().flatten()
            .filter(|(_, v)| **v == "accepted").map(|(k, _)| k).collect();
        if !modes.iter().any(|m| m.as_str() == "play") && !start.resolved.contains_key(name) {
            continue;
        }
        let aliases: Vec<_> = launch["aliases"].as_object().into_iter().flatten()
            .filter(|(_, v)| **v == name).map(|(k, _)| k.as_str()).collect();
        let needs = launch["prerequisites"][name].as_array().cloned().unwrap_or_default();
        let explicit = std::iter::once(name).chain(aliases.iter().copied())
            .filter_map(|n| start.explicit.get(n)).max().map(|p| p.1);
        let (field, item) = controls.get(name).map_or((None, &Value::Null), |(k, v)| (Some(k.as_str()), *v));
        let configured = item["configured"].as_bool();
        let initial = start.resolved.get(name).copied();
        let drive = eo_data::drive_next::SWITCHES.iter().find(|s| s.name == name && s.live);
        let current = drive.map(|_| eo_data::drive_next::on(name)).or(configured).or(initial);
        let live = item["control"] == "live" || drive.is_some();
        let inserted = start.inserted.get(name).copied();
        let source = if live && initial.is_some() && current != initial { "live override" }
            else if initial.is_some() && start.before.get(name).copied() != initial { "saved settings" }
            else if explicit.is_some() { "explicit" }
            else if inserted.is_some() && measured::trial(name) { "world trial" }
            else if inserted.is_some() { "play profile" }
            else if initial.is_some() && launch["profiles"]["low"]["resolved"][name] != launch["profiles"]["hyper"]["resolved"][name] { "quality tier" }
            else if initial.is_some() { "play default" }
            else { "unknown" };
        let blocked: Vec<_> = needs.iter().filter_map(Value::as_str)
            .filter(|&n| start.resolved.get(n) == Some(&false)).collect();
        let reason = if source == "explicit" && explicit == Some(false) && current != Some(true) {
            json!("explicitly disabled")
        } else if !blocked.is_empty() {
            json!(format!("requires {}", blocked.join(", ")))
        } else if current == Some(false) {
            json!(format!("disabled by {source}"))
        } else { Value::Null };
        let decision = decisions.get(name).copied().unwrap_or(&Value::Null);
        let mut row = json!({
            "canonical":name, "aliases":aliases, "prerequisites":needs, "modes":modes,
            "owner":decision["owner"].as_str().or_else(|| spec["crates"][0].as_str()),
            "decision":decision["decision"], "condition":decision["condition"], "reason":decision["reason"],
            "test":decision["test"], "field":field, "requires_restart":!live,
            "requested_by":source, "requested":explicit.or(inserted),
            "resolved":current, "initialized":item["initialized"], "scene_eligible":null,
            "last_effect":null, "fallback":item["fallback"], "inactive_reason":reason
        });
        if let Some(ready) = item["compiled"].as_bool() {
            row["initialized"] = json!(ready);
        }
        props.observe(name, &mut row);
        report.insert(name.to_owned(), row);
    }
    json!({"quality":start.quality, "revision":props.revision, "unknown":null, "features":report})
}

pub(crate) fn attach(rendering: &mut Value, props: &PropsRuntime, revision: &str, regional: bool) {
    let Some(start) = START.get() else { return };
    static CATALOG: OnceLock<(Value, Value)> = OnceLock::new();
    let (registry, decisions) = CATALOG.get_or_init(|| (
        serde_json::from_str(REGISTRY_JSON).expect("validated switch registry"),
        serde_json::from_str(include_str!("../../../../tools/registry/decisions.json")).expect("validated decisions"),
    ));
    let props = Props { on: props.on, loaded: props.props_world().is_some(), regional,
        counts: props.resident_counts(), revision };
    rendering["activation"] = explain(start, registry, decisions, rendering, &props);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observations_require_a_loaded_world_an_enabled_feature_and_a_matching_scene() {
        let mut scene = Props { on: true, loaded: false, regional: false, counts: HashMap::new(), revision: "scene-4" };
        let registry = json!({
            "launch":{"prerequisites":{"wire-junctions":["wires"]}},
            "switches":[{"feature":"wire-junctions","on":"--wire-junctions","crates":["eo-props"]}]
        });
        let mut start = Launch::new(&["--wire-junctions", "--measured-defaults", "--play", "--no-wire-junctions"].map(String::from),
            "high", Values::default(), Values::default());
        let row = |s: &Launch, p: &Props| explain(s, &registry, &Value::Null, &Value::Null, p)["features"]["wire-junctions"].take();
        start.resolved.insert("wire-junctions".into(), false);
        start.before = start.resolved.clone();
        assert_eq!(row(&start, &scene)["inactive_reason"], "explicitly disabled");
        start.explicit.remove("wire-junctions");
        start.resolved.insert("wires".into(), false);
        assert_eq!(row(&start, &scene)["inactive_reason"], "requires wires");
        start.resolved.insert("wires".into(), true);
        start.resolved.insert("wire-junctions".into(), true);
        start.before = start.resolved.clone();
        assert_eq!(row(&start, &scene)["initialized"], false);
        scene.loaded = true;
        scene.counts.insert("walk room trees".into(), 3);
        let away = row(&start, &scene);
        assert_eq!(away["scene_eligible"], false);
        assert!(away["last_effect"].is_null());
        scene.counts.insert("junction contacts".into(), 8);
        let effect = row(&start, &scene);
        assert_eq!(effect["scene_eligible"], true);
        assert_eq!(effect["last_effect"]["revision"], "scene-4");
        assert_eq!(effect["last_effect"]["resident_count"], 8);
        scene.regional = true;
        assert!(row(&start, &scene)["last_effect"].is_null());
    }

    #[test]
    fn a_saved_or_live_choice_overrides_the_launch_value_in_the_report() {
        let props = Props { on:false, loaded:false, regional:false, counts:HashMap::new(), revision:"scene-2" };
        let reg = json!({"switches":[{"feature":"fog","on":"--fog"}]});
        let start = Launch::new(&["--play".to_string()], "medium",
            Values::from([("fog".into(), true)]), Values::from([("fog".into(), false)]));
        let mut renderer = json!({"options":{"fog":{"control":"live","switches":["--fog","--no-fog"],"configured":false}}});
        assert_eq!(explain(&start, &reg, &Value::Null, &renderer, &props)["features"]["fog"]["requested_by"], "saved settings");
        renderer["options"]["fog"]["configured"] = json!(true);
        let now = explain(&start, &reg, &Value::Null, &renderer, &props);
        let fog = &now["features"]["fog"];
        assert_eq!(fog["requested_by"], "live override");
        assert_eq!(fog["resolved"], true);
        assert_eq!(fog["requires_restart"], false);
        assert!(fog["initialized"].is_null() && fog["last_effect"].is_null());
    }
}
