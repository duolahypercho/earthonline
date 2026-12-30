//! Explain the configuration separately from what the live world has produced.
//! Keep measurements scoped to the presented scene. A resident instance is
//! evidence that the tile produced it, not that a particular pixel saw it.
use super::{Values, measured, values};
use crate::{Args, props::PropsRuntime, switch_census::REGISTRY_JSON};
use crate::props::vegetation::observed;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

mod observations;

#[derive(Default)]
struct Launch {
    quality: String,
    explicit: BTreeMap<String, (usize, bool)>,
    inserted: Values,
    before: Values,
    resolved: Values,
    parameters: super::Parameters,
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

    /// The hero preset also clears earlier opt-ins outside its nine default parts.
    fn resident_group(name: &str) -> Option<(&'static str, bool)> {
        Some(match name {
            "npc-behavior" | "npc-live-motion" | "npc-voice" | "npc-realism" | "npc-stories" =>
                ("npc-living", true),
            "people-live-pose" | "people-hd-head" | "people-morphs" | "people-sss"
            | "people-eyes" | "people-hair-hq" | "people-wrinkles" | "people-fur" | "hero-probe" =>
                ("npc-hero", true),
            "people-inset-shadows" | "people-eye-chart" | "people-wardrobe" | "people-portrait"
            | "strand-hair" | "strand-depth-order" => ("npc-hero", false),
            _ => return None,
        })
    }

    fn resident_request(&self, name: &str) -> Option<(usize, &'static str, bool)> {
        let (group, included) = Self::resident_group(name)?;
        let &(pos, enabled) = self.explicit.get(group)?;
        Some((pos, group, included && enabled))
    }

    fn inactive_members(&self, group: &str) -> Vec<&str> {
        self.resolved.iter().filter_map(|(name, &on)| {
            let (parent, included) = Self::resident_group(name)?;
            (parent == group && included && !on).then_some(name.as_str())
        }).collect()
    }
}

static START: OnceLock<Launch> = OnceLock::new();

pub(crate) fn record(args: &Args, raw: &[String], before: Values, play: super::Choices) {
    let mut resolved = values(args, raw);
    resolved.extend(play.switches);
    resolved.insert("context-hud".into(), crate::game_lane::hud_setting("ui/hud.context", args.game.context_hud));
    let mut launch = Launch::new(raw, args.quality.name(), before, resolved);
    launch.parameters = play.parameters;
    if raw.iter().any(|s| s == "--switch-report") {
        eprintln!("play options, {} resolved, {} enabled, {} changed by settings",
            launch.resolved.len(), launch.resolved.values().filter(|&&on| on).count(),
            launch.resolved.iter().filter(|(k, v)| launch.before.get(*k) != Some(*v)).count());
    }
    let _ = START.set(launch);
}

struct Props<'a> {
    models: &'a observed::Models,
    on: bool,
    loaded: bool,
    regional: bool,
    counts: HashMap<String, usize>,
    revision: &'a str,
}

impl Props<'_> {
    fn observe(&self, name: &str, row: &mut Value) {
        let plants = observed::labels(name);
        let markers: &[&str] = match name {
            "wire-gauge" => &["gauge contact wires"],
            "wire-junctions" => &["junction contacts"],
            "tree-walk-room" => &["walk room trees"],
            "arbor-fit" => &["fitted arbor trees"],
            _ => match &plants { Some(keys) => keys, None => return },
        };
        if self.regional && row["inactive_reason"].is_null() {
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
        } else if plants.is_some() {
            row["eligible_instances"] = json!(count);
            let mut models = BTreeMap::new();
            let mut atlas = 0;
            for &label in markers {
                let n = self.counts.get(label).copied().unwrap_or_default();
                if n == 0 { continue; }
                let Some(levels) = self.models.get(label) else {
                    row["inactive_reason"] = json!(format!("no uploaded mesh recorded for {label}"));
                    return;
                };
                if levels.iter().any(|level| level.atlas_corners > 0) { atlas += n; }
                models.insert(label, json!({"instances": n, "levels": levels}));
            }
            // Each level belongs to the attached library. The GPU chooses
            // the level per instance later, after culling.
            row["resident_models"] = json!(models);
            if name == "verge-bark" && atlas < count {
                row["fallback"] = json!({"material": "flat bark", "instances": count - atlas});
                if atlas == 0 {
                    row["inactive_reason"] = json!("resident wood has no bark atlas binding");
                    return;
                }
            }
            row["last_effect"] = json!({"resident_count": if name == "verge-bark" { atlas } else { count },
                "measure": "instances with uploaded plant meshes", "revision": self.revision});
        } else {
            row["last_effect"] = json!({"resident_count": count, "measure": markers[0], "revision": self.revision});
        }
    }
}

/// Keep pipeline configuration, resource availability and work submitted
/// to the GPU separate. None of these prove that a pixel saw the result.
fn observe_renderer(name: &str, item: &Value, rendering: &Value, revision: &str, row: &mut Value) {
    observations::record(name, item, rendering, revision, row);
    let report = match name {
        "virtual-texturing" => &rendering["virtual_texturing"],
        "vt-visible-feedback" => &rendering["vt_visible_feedback"],
        "posed-page-cull" => &rendering["posed_page_cull"],
        "virtual-shadow-maps" => &rendering["virtual_shadow_maps"],
        "nanite-pages" => &rendering["nanite_pages"],
        _ => match name.strip_prefix("lumen-") {
            Some(member) => {
                let stage = &rendering["lumen"][member.replace('-', "_")];
                if stage["supported"].is_boolean() { stage } else { item }
            }
            None => item,
        }
    };
    let report = if report.is_object() { report } else { item };
    let active = report["active"].as_bool();
    let specialized = report["specialized"].as_bool();
    let compiled = report["compiled"].as_bool();
    let supported = report["supported"].as_bool();
    if let Some(ready) = report["initialized"].as_bool().or_else(|| report["allocated"].as_bool()).or(compiled)
        .or(specialized).or(active.filter(|&on| on)) {
        row["initialized"] = json!(ready);
    }
    if let Some(active) = active {
        row["active"] = json!(active);
        row["observed_revision"] = json!(revision);
    }
    if let Some(supported) = supported {
        row["supported"] = json!(supported);
    }
    if let Some(frames) = report["submitted_frames"].as_u64() {
        row["submissions"] = json!({"frames":frames,"scope":"renderer lifetime","read_at":revision});
    }
    if !report["fallback"].is_null() {
        row["fallback"] = report["fallback"].clone();
    }
    if let Some(req) = item["requires"].as_array() {
        row["runtime_requirements"] = json!(req);
    }
    if row["requested"].is_null() {
        if let Some(request) = report["requested"].as_bool().or_else(|| report["asked"].as_bool())
            .or_else(|| item["requested"].as_bool()) {
            row["requested"] = json!(request);
            if row["requested_by"] == "unknown" {
                row["requested_by"] = json!("subsystem");
            }
        }
    }
    if !row["inactive_reason"].is_null() || active == Some(true) {
        return;
    }
    if let Some(reason) = report["reason"].as_str().filter(|s| !s.is_empty()) {
        row["inactive_reason"] = json!(reason);
    } else if row["requested"] == false && row["resolved"].is_null() {
        row["inactive_reason"] = json!("not requested");
    } else if supported == Some(false) {
        row["inactive_reason"] = json!("required renderer support unavailable");
    } else if compiled == Some(false) || specialized == Some(false) {
        row["inactive_reason"] = json!("excluded from the active pipeline");
    } else if name == "virtual-texturing" && active == Some(false) {
        row["inactive_reason"] = json!(if report["cache"].is_null() {
            "no virtual texture cache attached"
        } else {
            "surface material layers disabled"
        });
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
    let vehicle = crate::car_full::live_settings();
    let vehicle_setting = |name: &str| vehicle.iter().find(|r| r.0 == name);
    let driving = |name: &str| eo_data::drive_next::SWITCHES.iter().find(|s| s.live && s.name == name);
    let state = |name: &str| {
        if name == "context-hud" {
            return (rendering["context_hud"]["configured"].as_bool()
                .or_else(|| start.resolved.get(name).copied()), true);
        }
        if let Some(&(_, _, on)) = vehicle_setting(name) {
            return (Some(on), true);
        }
        let option = controls.get(name).map_or(&Value::Null, |(_, v)| *v);
        let drive = driving(name).is_some();
        let current = if drive {
            Some(eo_data::drive_next::on(name))
        } else {
            option["configured"].as_bool().or_else(|| start.resolved.get(name).copied())
        };
        (current, drive || option["control"] == "live")
    };
    for spec in registry["switches"].as_array().into_iter().flatten() {
        let Some(name) = spec["feature"].as_str() else { continue };
        if launch["aliases"][name].is_string() { continue; }
        let modes: std::collections::BTreeSet<_> = spec["parser"].as_object().into_iter()
            .flat_map(|p| p.values()).flat_map(|form| form.as_object().into_iter().flatten())
            .filter(|(_, v)| **v == "accepted").map(|(k, _)| k.as_str())
            .chain(spec["argument"]["modes"].as_array().into_iter().flatten().filter_map(Value::as_str))
            .collect();
        if !modes.contains("play") && !start.resolved.contains_key(name) {
            continue;
        }
        let aliases: Vec<_> = launch["aliases"].as_object().into_iter().flatten()
            .filter(|(_, v)| **v == name).map(|(k, _)| k.as_str()).collect();
        let needs = launch["prerequisites"][name].as_array().cloned().unwrap_or_default();
        let alternatives = launch["requires_any"][name].as_array().cloned().unwrap_or_default();
        let excludes = launch["excluded_by"][name].as_array().cloned().unwrap_or_default();
        let direct = std::iter::once(name).chain(aliases.iter().copied())
            .filter_map(|n| start.explicit.get(n)).max().map(|&(i, on)| (i, "explicit", on));
        let explicit = direct.max(start.resident_request(name));
        let (field, item) = controls.get(name).map_or((None, &Value::Null), |(k, v)| (Some(k.as_str()), *v));
        let initial = start.resolved.get(name).copied();
        let (current, live) = state(name);
        let inserted = start.inserted.get(name).copied();
        let group = if crate::car_full::grouped(name) {
            start.explicit.get("car-full").map(|x| x.1).or_else(|| start.inserted.get("car-full").copied())
        } else { None };
        let source = if live && initial.is_some() && current != initial { "live override" }
            else if initial.is_some() && start.before.get(name).is_some_and(|&v| Some(v) != initial) { "saved settings" }
            else if let Some((_, group, _)) = explicit { group }
            else if inserted.is_some() && measured::trial(name) { "world trial" }
            else if inserted.is_some() { "play profile" }
            else if group.is_some() { "car-full" }
            else if initial.is_some() && launch["profiles"]["low"]["resolved"][name] != launch["profiles"]["hyper"]["resolved"][name] { "quality tier" }
            else if initial.is_some() { "play default" }
            else { "unknown" };
        let launch_request = explicit.map(|(_, _, on)| on).or(inserted).or(group);
        let requested = match source {
            "live override" | "saved settings" => current,
            _ => launch_request,
        };
        let blocked: Vec<_> = needs.iter().filter_map(Value::as_str)
            .filter(|&n| state(n).0 == Some(false)).collect();
        let choices: Vec<_> = alternatives.iter().filter_map(Value::as_str).collect();
        let shadows: Vec<_> = excludes.iter().filter_map(Value::as_str)
            .filter(|&n| state(n).0 == Some(true)).collect();
        let inactive = if requested == Some(true) && current == Some(false) && matches!(name, "npc-living" | "npc-hero") {
            start.inactive_members(name)
        } else { Vec::new() };
        let reason = if source == "explicit" && launch_request == Some(false) && current != Some(true) {
            json!("explicitly disabled")
        } else if let Some(reason) = launch["inactive"][name].as_str() {
            json!(reason)
        } else if !blocked.is_empty() {
            json!(format!("requires {}", blocked.join(", ")))
        } else if !shadows.is_empty() {
            json!(format!("disabled by {}", shadows.join(", ")))
        } else if !choices.is_empty() && choices.iter().all(|n| state(n).0 == Some(false)) {
            json!(format!("requires one of {}", choices.join(", ")))
        } else if !inactive.is_empty() {
            json!(format!("group incomplete with {} off", inactive.join(", ")))
        } else if current == Some(false) {
            json!(format!("disabled by {source}"))
        } else { Value::Null };
        let decision = decisions.get(name).copied().unwrap_or(&Value::Null);
        let mut row = json!({
            "canonical":name, "aliases":aliases, "prerequisites":needs, "modes":modes,
            "requires_any":alternatives, "excluded_by":excludes,
            "owner":decision["owner"].as_str().or_else(|| spec["crates"][0].as_str()),
            "decision":decision["decision"], "condition":decision["condition"], "reason":decision["reason"],
            "test":decision["test"], "field":field, "requires_restart":!live,
            "requested_by":source, "requested":requested, "launch_request":launch_request,
            "resolved":current, "initialized":item["initialized"], "scene_eligible":null,
            "last_effect":null, "fallback":item["fallback"], "inactive_reason":reason
        });
        if !inactive.is_empty() {
            row["inactive_members"] = json!(inactive);
        }
        if let Some(parents) = launch["implied_by"][name].as_array() {
            row["implied_by"] = json!(parents);
            row["required_by"] = json!(parents.iter().filter_map(Value::as_str)
                .filter(|n| state(n).0 == Some(true)).collect::<Vec<_>>());
        }
        if let Some(&(_, key, _)) = vehicle_setting(name) {
            row["field"] = json!("vehicle.all");
            row["parameter"] = json!(key);
        }
        if let Some(sw) = driving(name) {
            let (record, parameter) = crate::drive_switches::setting(sw);
            row["field"] = json!(record);
            row["parameter"] = json!(parameter);
        }
        if name == "context-hud" {
            row["field"] = json!("ui/hud");
            row["parameter"] = json!("context");
        }
        if spec["argument"].is_object() {
            row["argument"] = spec["argument"].clone();
            if let Some(value) = start.parameters.get(name) {
                row["launch_value"] = value.clone();
            }
        }
        observe_renderer(name, item, rendering, props.revision, &mut row);
        props.observe(name, &mut row);
        if name == "street-tree-pack" && current == Some(true) {
            let loaded = eo_props::survey_models::collection::active();
            row["initialized"] = json!(loaded);
            if !loaded {
                row["inactive_reason"] = json!("street tree pack unavailable");
                row["fallback"] = json!("built-in survey trees");
            }
        }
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
    let scene = Props { on: props.on, loaded: props.props_world().is_some(), regional,
        counts: props.resident_counts(), models: &props.stats.plant_models, revision };
    let mut activation = explain(start, registry, decisions, rendering, &scene);
    if !regional && scene.on {
        observations::fleet(&mut activation["features"], props.boat_inventory(), scene.loaded, revision);
    }
    rendering["activation"] = activation;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fleet_measurements_distinguish_uploads_poses_and_available_interiors() {
        use crate::boats::Inventory;
        let sample = |inventory| {
            let mut rows = json!({"boats":{"resolved":true}, "boat-motion":{"resolved":true},
                "boat-interiors":{"resolved":true}});
            observations::fleet(&mut rows, inventory, true, "harbour-12");
            rows
        };
        let mut inventory = Inventory { slots: 12, ..Default::default() };
        assert!(sample(inventory)["boats"]["last_effect"].is_null());
        inventory.ready = true;
        inventory.hulls = 11;
        inventory.afloat = 4;
        let report = sample(inventory);
        assert_eq!(report["boats"]["last_effect"]["resident_count"], 11);
        assert_eq!(report["boat-motion"]["last_effect"]["resident_count"], 4);
        assert_eq!(report["boat-motion"]["last_effect"]["revision"], "harbour-12");
        assert_eq!(report["boat-interiors"]["scene_eligible"], false);
        assert!(report["boat-interiors"]["last_effect"].is_null());
        inventory.close = 3;
        assert_eq!(sample(inventory)["boat-interiors"]["last_effect"]["resident_count"], 3);
        let mut disabled = json!({"boats":{"resolved":false, "inactive_reason":"explicitly disabled"}});
        observations::fleet(&mut disabled, inventory, true, "harbour-13");
        assert_eq!(disabled, json!({"boats":{"resolved":false, "inactive_reason":"explicitly disabled"}}));
    }

    #[test]
    fn reported_modes_include_value_controls_without_a_bare_switch() {
        crate::switch_census::isolated_test("switch_census::activation::runtime::tests::reported_modes_include_value_controls_without_a_bare_switch", || {
            let props = Props { on: false, loaded: false, regional: false, models: &Default::default(),
                counts: HashMap::new(), revision: "scene-9" };
            let mut line: Vec<String> = "--play --bus-sign-route 14 --physics-location start.json"
                .split_whitespace().map(String::from).collect();
            let (args, _) = crate::play::census_start(&mut line).unwrap();
            let current = values(&args, &line);
            let launch = Launch::new(&line, "high", current.clone(), current);
            let registry: Value = serde_json::from_str(REGISTRY_JSON).unwrap();
            let report = explain(&launch, &registry, &Value::Null, &Value::Null, &props);
            for (name, sample) in [("bus-sign-route", "14"), ("physics-location", "start.json")] {
                let row = &report["features"][name];
                let modes = row["modes"].as_array().unwrap();
                assert!(modes.contains(&json!("play")));
                assert_eq!(modes.contains(&json!("net")), name == "bus-sign-route");
                assert_eq!(row["argument"]["example"], json!([format!("--{name}"), sample]));
                assert_eq!(row["requested_by"], "explicit");
            }
            let mut raw = "--play --collision-threads 0 --out private-folder".split_whitespace()
                .map(String::from).collect::<Vec<_>>();
            let (args, choices) = crate::play::census_start(&mut raw).unwrap();
            record(&args, &raw, values(&args, &raw), choices);
            let active = explain(START.get().unwrap(), &registry, &Value::Null, &Value::Null, &props);
            assert_eq!(active["features"]["collision-threads"]["launch_value"], 1);
            assert!(active["features"]["out"]["launch_value"].is_null());
            assert!(!active.to_string().contains("private-folder"));
        });
    }

    #[test]
    fn resident_groups_report_the_last_request_without_enabling_inference() {
        crate::switch_census::isolated_test("switch_census::activation::runtime::tests::resident_groups_report_the_last_request_without_enabling_inference", || {
            let props = Props { on: false, loaded: false, regional: false, models: &Default::default(),
                counts: HashMap::new(), revision: "scene-8" };
            let switches = ["npc-living", "npc-hero", "npc-behavior", "npc-live-motion", "npc-voice", "npc-realism",
                "npc-stories", "npc-llm-mind", "people-eyes", "people-hair-hq", "people-portrait"]
                .map(|feature| json!({"feature":feature}));
            let registry = json!({"switches":switches});
            let observe = |args: &[&str]| {
                let mut line = args.iter().map(|s| s.to_string()).collect::<Vec<_>>();
                let (args, _) = crate::play::census_start(&mut line).unwrap();
                let current = values(&args, &line);
                let launch = Launch::new(&line, "high", current.clone(), current);
                explain(&launch, &registry, &Value::Null, &Value::Null, &props)["features"].take()
            };
            let f = observe(&["--play", "--no-npc-stories", "--npc-living", "--no-npc-voice",
                "--people-portrait", "--no-people-eyes", "--npc-hero", "--no-people-hair-hq"]);
            for name in ["npc-behavior", "npc-live-motion", "npc-realism", "npc-stories"] {
                assert_eq!(f[name]["requested_by"], "npc-living", "{name}");
                assert_eq!(f[name]["launch_request"], true, "{name}");
                assert_eq!(f[name]["resolved"], true, "{name}");
            }
            for name in ["npc-voice", "people-hair-hq"] {
                assert_eq!(f[name]["requested_by"], "explicit");
                assert_eq!(f[name]["resolved"], false);
            }
            assert_ne!(f["npc-llm-mind"]["requested_by"], "npc-living");
            assert_eq!(f["npc-llm-mind"]["resolved"], false);
            assert_eq!(f["npc-living"]["requested"], true);
            assert_eq!(f["npc-living"]["resolved"], false);
            assert_eq!(f["npc-living"]["inactive_members"], json!(["npc-voice"]));
            assert!(f["npc-living"]["inactive_reason"].as_str().unwrap().contains("npc-voice"));
            assert_eq!(f["npc-hero"]["inactive_members"], json!(["people-hair-hq"]));
            for (name, on) in [("people-eyes", true), ("people-portrait", false)] {
                assert_eq!(f[name]["requested_by"], "npc-hero");
                assert_eq!(f[name]["launch_request"], on);
                assert_eq!(f[name]["resolved"], on);
            }
            let f = observe(&["--play", "--npc-voice", "--no-npc-living", "--npc-stories",
                "--no-npc-hero", "--people-eyes"]);
            assert_eq!(f["npc-living"]["inactive_reason"], "explicitly disabled");
            assert!(f["npc-living"]["inactive_members"].is_null());
            assert_eq!(f["npc-voice"]["requested_by"], "npc-living");
            assert_eq!(f["npc-voice"]["resolved"], false);
            for name in ["npc-stories", "people-eyes"] {
                assert_eq!(f[name]["requested_by"], "explicit");
                assert_eq!(f[name]["resolved"], true);
            }
            let quiet = observe(&["--play", "--npc-living", "--no-npc-voice", "--no-npc-llm-mind"]);
            assert_eq!(quiet["npc-living"]["inactive_members"], json!(["npc-voice"]));
            assert_eq!(quiet["npc-stories"]["resolved"], true);
            let full = observe(&["--play", "--no-npc-voice", "--npc-living"]);
            assert_eq!(full["npc-living"]["resolved"], true);
            assert!(full["npc-living"]["inactive_members"].is_null());
            assert!(full["npc-living"]["inactive_reason"].is_null());
        });
    }

    #[test]
    fn live_vehicle_readout_follows_fleet_edits_and_group_overrides() {
        crate::switch_census::isolated_test("switch_census::activation::runtime::tests::live_vehicle_readout_follows_fleet_edits_and_group_overrides", || {
            use eo_data::material_live::Fields;
            use eo_player::vehicle::settings;
            let props = Props { on: false, loaded: false, regional: false, models: &Default::default(),
                counts: HashMap::new(), revision: "scene-7" };
            let mut line = ["--car-full", "--car-own-drive", "--measured-defaults", "--play",
                "--no-car-decals"].map(String::from).to_vec();
            let (args, _) = crate::play::census_start(&mut line).unwrap();
            let values = super::values(&args, &line);
            let start = Launch::new(&line, "high", values.clone(), values);
            let registry = json!({"switches":[{"feature":"car-wear"}, {"feature":"car-decals"},
                {"feature":"car-own-drive"}, {"feature":"car-tyre-slip"}]});
            let report = || explain(&start, &registry, &Value::Null, &Value::Null, &props)["features"].take();
            let initial = report();
            assert_eq!(initial["car-wear"]["requested_by"], "car-full");
            assert_eq!(initial["car-wear"]["resolved"], true);
            assert_eq!(initial["car-decals"]["requested_by"], "explicit");
            assert_eq!(initial["car-decals"]["resolved"], false);
            assert_eq!(initial["car-own-drive"]["field"], "vehicle.all");
            assert_eq!(initial["car-own-drive"]["parameter"], "own_drive");
            assert_eq!(initial["car-own-drive"]["requires_restart"], false);
            let off = Fields::from([("own_drive".into(), eo_data::material_record::Value::Number(0.0))]);
            settings::replace(settings::ALL, &off).unwrap();
            let changed = report();
            assert_eq!(changed["car-own-drive"]["resolved"], false);
            assert_eq!(changed["car-own-drive"]["requested_by"], "live override");
            assert_eq!(changed["car-own-drive"]["launch_request"], true);
            settings::undo().unwrap();
            assert_eq!(report()["car-own-drive"], initial["car-own-drive"]);
        });
    }

    #[test]
    fn plant_reports_distinguish_resident_geometry_from_missing_atlas_bindings() {
        let mut loaded = observed::Models::new();
        let wood = observed::labels("verge-bark").unwrap();
        let ivy = observed::labels("ivy-albedo").unwrap()[0];
        let fern = observed::labels("fern-pinnae").unwrap()[0];
        let counts = HashMap::from([(wood[0].into(), 2), (wood[1].into(), 1),
            (ivy.into(), 7), (fern.into(), 4)]);
        let report = |models: &observed::Models, name: &str, enabled: bool| {
            let scene = Props { on: true, loaded: true, regional: false, models,
                counts: counts.clone(), revision: "park-6" };
            let mut row = json!({"resolved":enabled});
            scene.observe(name, &mut row);
            row
        };
        assert!(report(&loaded, "ivy-albedo", true)["last_effect"].is_null());
        for k in [ivy, fern, wood[0], wood[1]] {
            loaded.insert(k, observed::test_mesh(false));
        }
        for (feature, number) in [("ivy-albedo", 7), ("fern-pinnae", 4)] {
            let sample = report(&loaded, feature, true);
            assert_eq!(sample["last_effect"]["resident_count"], number);
            assert_eq!(sample["last_effect"]["revision"], "park-6");
            assert!(report(&loaded, feature, false)["last_effect"].is_null());
        }
        let flat = report(&loaded, "verge-bark", true);
        assert_eq!(flat["scene_eligible"], true);
        assert_eq!(flat["fallback"]["instances"], 3);
        assert!(flat["last_effect"].is_null());
        loaded.insert(wood[0], observed::test_mesh(true));
        let mixed = report(&loaded, "verge-bark", true);
        assert_eq!(mixed["last_effect"]["resident_count"], 2);
        assert_eq!(mixed["fallback"]["instances"], 1);
        loaded.insert(wood[1], observed::test_mesh(true));
        let bound = report(&loaded, "verge-bark", true);
        assert_eq!(bound["last_effect"]["resident_count"], 3);
        assert!(bound["fallback"].is_null());
    }

    #[test]
    fn the_live_report_names_alternative_sources_and_conflicting_cooks() {
        let scene = Props { models: &Default::default(), on: true, loaded: false, regional: false, counts: HashMap::new(), revision: "scene-4" };
        let registry = json!({
            "launch":{"requires_any":{"pbr-maps":["pbr-sheen","pbr-coat"]},
                "excluded_by":{"start-underwater":["dive-site"]}},
            "switches":[{"feature":"pbr-maps"},{"feature":"start-underwater"}]
        });
        let mut start = Launch::new(&["--play", "--pbr-maps", "--start-underwater"].map(String::from),
            "high", Values::default(), Values::default());
        for name in ["pbr-maps", "pbr-sheen", "pbr-coat", "start-underwater", "dive-site"] {
            start.resolved.insert(name.into(), name == "dive-site");
        }
        let report = |s: &Launch| explain(s, &registry, &Value::Null, &Value::Null, &scene)["features"].take();
        let blocked = report(&start);
        assert_eq!(blocked["pbr-maps"]["inactive_reason"], "requires one of pbr-sheen, pbr-coat");
        assert_eq!(blocked["start-underwater"]["inactive_reason"], "disabled by dive-site");
        assert_eq!(blocked["start-underwater"]["excluded_by"], json!(["dive-site"]));
        assert_eq!(blocked["pbr-maps"]["requires_any"], json!(["pbr-sheen", "pbr-coat"]));
        start.resolved.insert("dive-site".into(), false);
        for name in ["pbr-maps", "pbr-coat", "start-underwater"] {
            start.resolved.insert(name.into(), true);
        }
        let ready = report(&start);
        for name in ["pbr-maps", "start-underwater"] {
            assert_eq!(ready[name]["resolved"], true);
            assert!(ready[name]["inactive_reason"].is_null());
        }
    }

    #[test]
    fn observations_require_a_loaded_world_an_enabled_feature_and_a_matching_scene() {
        let mut scene = Props { models: &Default::default(), on: true, loaded: false, regional: false, counts: HashMap::new(), revision: "scene-4" };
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
    fn child_requirements_follow_the_current_live_parent_and_preserve_the_launch_request() {
        let props = Props { models: &Default::default(), on: true, loaded: true, regional: false, counts: HashMap::new(), revision: "r1" };
        let reg = json!({
            "launch":{"prerequisites":{"covering-relief":["window-habits"]}},
            "switches":[{"feature":"covering-relief"},{"feature":"window-habits"}]
        });
        let values = Values::from([("window-habits".into(), true), ("covering-relief".into(), true)]);
        let line = ["--window-habits".into(), "--covering-relief".into()];
        let start = Launch::new(&line, "high", values.clone(), values);
        let mut renderer = json!({"options":{"habits":{"control":"live",
            "switches":["--window-habits","--no-window-habits"], "configured":false}}});
        let off = explain(&start, &reg, &Value::Null, &renderer, &props);
        let parent = &off["features"]["window-habits"];
        assert_eq!(parent["launch_request"], true);
        assert_eq!(parent["requested"], false);
        assert_eq!(parent["requested_by"], "live override");
        assert_eq!(off["features"]["covering-relief"]["inactive_reason"], "requires window-habits");
        renderer["options"]["habits"]["configured"] = json!(true);
        let on = explain(&start, &reg, &Value::Null, &renderer, &props);
        assert!(on["features"]["covering-relief"]["inactive_reason"].is_null());
    }

    #[test]
    fn pipeline_reports_preserve_support_failures_and_bound_lifetime_counts() {
        let mut scene = Props { models: &Default::default(), on: true, loaded: true, regional: false, counts: HashMap::new(), revision: "outside" };
        let names = ["lumen-screen-probes", "lumen-reflections", "virtual-texturing", "plant-pictures"];
        let switches: Vec<_> = names.iter().map(|n| json!({"feature":n,"on":format!("--{n}"),"parser":{(format!("--{n}")):{"play":"accepted"}}})).collect();
        let reg = json!({"switches":switches});
        let values = Values::from([("lumen-screen-probes".into(), true), ("lumen-reflections".into(), true),
            ("virtual-texturing".into(), true)]);
        let start = Launch::new(&[], "medium", values.clone(), values);
        let mut rendering = json!({
            "lumen":{
                "screen_probes":{"supported":true,"active":true,"submitted_frames":14},
                "reflections":{"requested":true,"supported":false,"active":false,
                    "reason":"ray queries unavailable","fallback":"screen reflections"}
            },
            "virtual_texturing":{"requested":true,"compiled":true,"active":false,"cache":null},
            "launch_switches":{"pictures":{"switches":["--plant-pictures"],"requested":true,
                "active":false,"requires":["installed pictures"]}}
        });
        let check = |r: &Value, p: &Props<'_>| explain(&start, &reg, &Value::Null, r, p)["features"].clone();
        let first = check(&rendering, &scene);
        let probes = &first["lumen-screen-probes"];
        assert_eq!(probes["active"], true);
        assert_eq!(probes["submissions"]["frames"], 14);
        assert_eq!(probes["submissions"]["read_at"], "outside");
        assert!(probes["last_effect"].is_null() && probes["scene_eligible"].is_null());
        let reflections = &first["lumen-reflections"];
        assert_eq!(reflections["supported"], false);
        assert_eq!(reflections["inactive_reason"], "ray queries unavailable");
        assert_eq!(reflections["fallback"], "screen reflections");
        assert_eq!(first["virtual-texturing"]["initialized"], true);
        assert_eq!(first["virtual-texturing"]["inactive_reason"], "no virtual texture cache attached");
        assert_eq!(first["plant-pictures"]["runtime_requirements"][0], "installed pictures");
        assert_eq!(first["plant-pictures"]["requested"], true);
        assert!(first["plant-pictures"]["resolved"].is_null());
        scene.revision = "inside";
        rendering["virtual_texturing"]["cache"] = json!({});
        rendering["lumen"]["screen_probes"]["active"] = json!(false);
        let next = check(&rendering, &scene);
        assert_eq!(next["virtual-texturing"]["inactive_reason"], "surface material layers disabled");
        assert_eq!(next["lumen-screen-probes"]["active"], false);
        assert_eq!(next["lumen-screen-probes"]["observed_revision"], "inside");
        assert!(next["lumen-screen-probes"]["last_effect"].is_null());
    }

    #[test]
    fn live_evidence_distinguishes_compilation_attachment_and_scene_feedback() {
        let mut rendering = json!({
            "shader_features":{"rt_gi":true,"bloom_karis":false},
            "gpu_passes":{"rt_gi":false, "rt_shadow":true},
            "nanite_pages":{"applied":true,"effective_pages":60,"nanite_lod":false,
                "runtime":{"feedback":{"state":"measured","source_frame":22,"source_revision":"city-2",
                    "source_shading_active":true}}},
            "posed_page_cull":{"active":true,"asked":true},
            "vt_visible_feedback":{"active":false,"requested":true},
            "virtual_shadow_maps":{"active":false,"allocated":true}
        });
        let read = |name: &str, field: &str, scene: &Value, rev: &str| {
            let mut row = json!({"field":field,"resolved":true,"last_effect":null});
            observe_renderer(name, &json!({"configured":true}), scene, rev, &mut row);
            assert!(row["last_effect"].is_null());
            row
        };
        let gi = read("rt-gi", "lighting.rt_gi", &rendering, "city-2");
        assert_eq!(gi["shader_compiled"], true);
        assert_eq!(gi["pass_attached"], false);
        assert!(gi["active"].is_null());
        assert_eq!(read("rt-shadows", "rt_shadows", &rendering, "city-2")["pass_attached"], true);
        assert_eq!(read("bloom-karis", "bloom_karis", &rendering, "city-2")["shader_compiled"], false);
        assert_eq!(read("posed-page-cull", "", &rendering, "city-2")["active"], true);
        assert_eq!(read("vt-visible-feedback", "", &rendering, "city-2")["active"], false);
        let shadows = read("virtual-shadow-maps", "", &rendering, "city-2");
        assert_eq!(shadows["initialized"], true);
        assert_eq!(shadows["active"], false);
        let page = read("nanite-pages", "", &rendering, "city-2");
        assert_eq!(page["effective_pages"], 60);
        assert_eq!(page["feedback"]["frame"], 22);
        assert!(read("nanite-lod", "", &rendering, "city-2")["feedback"].is_null());
        assert!(read("nanite-pages", "", &rendering, "city-3")["feedback"].is_null());
        rendering["nanite_pages"]["applied"] = json!(false);
        rendering["nanite_pages"]["fallback"] = json!("page pool unavailable");
        let dropped = read("nanite-pages", "", &rendering, "city-2");
        assert_eq!(dropped["fallback"], "page pool unavailable");
        assert_eq!(dropped["initialized"], false);
        assert!(dropped["feedback"].is_null() && dropped["effective_pages"].is_null());
        let missing = read("rt-gi", "lighting.rt_gi", &Value::Null, "away");
        assert!(missing["shader_compiled"].is_null() && missing["pass_attached"].is_null());
    }

    #[test]
    fn resident_registration_is_distinct_from_upload_and_pixel_visibility() {
        let mut rendering = json!({"agents":{
            "pipeline":"full", "npc_live_motion":true, "npc_realism":false,
            "metahuman_actor":{"members":[{"model":0,"uploaded":null},{"model":9,"uploaded":{"slot":0}}]},
            "metahuman_crowd":{"members":[{"model":8,"live_slot":0},{"model":11,"live_slot":null}]}
        }});
        let check = |name: &str, scene: &Value| {
            let mut row = json!({"resolved":true});
            observe_renderer(name, &Value::Null, scene, "street-3", &mut row);
            assert!(row["last_effect"].is_null() && row["active"].is_null());
            row
        };
        for name in ["metahuman-actor","metahuman-crowd"] {
            let actor = check(name, &rendering);
            assert_eq!(actor["agent_pipeline"], "full");
            assert_eq!(actor["registered_models"], 2);
            assert_eq!(actor["uploaded_models"], 1);
            assert_eq!(actor["observed_revision"], "street-3");
        }
        assert_eq!(check("npc-live-motion", &rendering)["runtime_enabled"], true);
        assert_eq!(check("npc-realism", &rendering)["runtime_enabled"], false);
        rendering["agents"] = json!({"pipeline":"compact","fallback_reason":"no bindings"});
        let fallback = check("metahuman-actor", &rendering);
        assert_eq!(fallback["agent_pipeline"], "compact");
        assert_eq!(fallback["pipeline_fallback"], "no bindings");
        assert!(fallback["registered_models"].is_null() && fallback["uploaded_models"].is_null());
    }

    #[test]
    fn driving_controls_report_the_live_setting_that_the_game_reads() {
        use eo_data::drive_next::SWITCHES;
        let scene = Props { models: &Default::default(), on: false, loaded: false, regional: false,
            counts: HashMap::new(), revision: "drive-1" };
        let raw = ["--play".to_owned()];
        let launch: Values = SWITCHES.iter().map(|s| (s.name.to_owned(), crate::drive_switches::resolve(&raw, s.name))).collect();
        let start = Launch::new(&raw, "high", launch.clone(), launch);
        let reg = json!({"switches": SWITCHES.iter().map(|s| json!({"feature":s.name})).collect::<Vec<_>>()});
        let report = explain(&start, &reg, &Value::Null, &Value::Null, &scene);
        let store = crate::scoped_settings::store().unwrap();
        let here = crate::scoped_settings::in_city(&store);
        for sw in SWITCHES.iter() {
            let row = &report["features"][sw.name];
            assert_eq!(row["requires_restart"], !sw.live, "{}", sw.name);
            if sw.live {
                assert_eq!(row["field"], "car/drive");
                assert_eq!(row["parameter"], sw.name.replace('-', "_"));
                let key = format!("{}.{}", row["field"].as_str().unwrap(), row["parameter"].as_str().unwrap());
                for value in [0.0, 1.0] {
                    assert_eq!(store.resolve_number(&key, &here, value).unwrap(), value, "{key}");
                }
            } else {
                assert!(row["parameter"].is_null(), "{} has no live setting", sw.name);
            }
        }
    }

    #[test]
    fn district_hud_reports_the_presented_override_and_keeps_the_launch_choice() {
        let scene = Props { models: &Default::default(), on: false, loaded: false, regional: false,
            counts: HashMap::new(), revision: "district-4" };
        let reg = json!({"switches":[{"feature":"context-hud","on":"--context-hud"}]});
        let launched = Values::from([("context-hud".into(), true)]);
        let raw = ["--play".into(), "--context-hud".into()];
        let report = |start: &Launch, active: bool| {
            let frame = json!({"context_hud": {"configured":active}});
            explain(start, &reg, &Value::Null, &frame, &scene)["features"]["context-hud"].clone()
        };
        let start = Launch::new(&raw, "high", launched.clone(), launched.clone());
        let first = report(&start, true);
        assert_eq!(first["field"], "ui/hud");
        assert_eq!(first["parameter"], "context");
        assert_eq!(first["requires_restart"], false);
        assert_eq!(first["requested_by"], "explicit");
        let hidden = report(&start, false);
        assert_eq!(hidden["requested_by"], "live override");
        assert_eq!(hidden["resolved"], false);
        assert_eq!(hidden["launch_request"], true);
        assert!(hidden["last_effect"].is_null());
        assert_eq!(report(&start, true), first);
        let saved = Launch::new(&raw, "high", launched, Values::from([("context-hud".into(), false)]));
        assert_eq!(report(&saved, false)["requested_by"], "saved settings");
    }

    #[test]
    fn a_saved_or_live_choice_overrides_the_launch_value_in_the_report() {
        let props = Props { models: &Default::default(), on:false, loaded:false, regional:false, counts:HashMap::new(), revision:"scene-2" };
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
