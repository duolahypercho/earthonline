//! Scoped controls are projections of the live registry. Selecting another
//! target never writes a value. Mutations go through Scene::apply and undo.
use super::*;
use eo_assets::material_live::LiveRecords;
use eo_ui::photo::PhotoRow;
use std::collections::BTreeSet;

/// Scope and inherited defaults for a concrete object in a streamed plan.
/// The building ID, including any slashes, stays intact.
struct Interior {
    building: String,
    ids: Vec<String>,
    asset: Option<String>,
    defaults: BTreeMap<&'static str, Value>,
}

impl Interior {
    fn value(&self, s: &LiveRecords, name: &str) -> Result<Value> {
        let ids = self.ids.iter().map(String::as_str).collect::<Vec<_>>();
        let got =
            crate::house_settings::resolved(s, name, &self.building, &ids, self.asset.as_deref())
                .context("Interior property unavailable")?;
        let mut current = json!(got.value);
        if current.is_null() {
            current = self.defaults.get(name).cloned().unwrap_or_default();
        }
        Ok(json!({"value":current, "from":got.from.as_deref().unwrap_or("plan")}))
    }
}

fn interior_records(
    items: &crate::house_items::ItemStream,
    records: &mut BTreeSet<String>,
) -> BTreeMap<String, Interior> {
    use crate::{house_items, house_settings};
    let mut targets = BTreeMap::new();
    for (building, plan, library, switches) in items.resident_plans() {
        records.insert(format!("building/{building}"));
        let key = |id: &str| format!("object/{}", house_items::thing_name(building, id));
        for p in plan.placements.iter().filter(|p| library.present(p)) {
            let asset = house_settings::asset_key(&p.asset);
            records.insert(format!("asset/{asset}"));
            targets.insert(
                key(&p.id),
                Interior {
                    building: building.to_owned(),
                    ids: vec![p.id.clone()],
                    asset: Some(asset),
                    defaults: BTreeMap::from([
                        ("interior/item.x", json!(p.at[0])),
                        ("interior/item.y", json!(p.at[1])),
                        ("interior/item.z", json!(p.at[2])),
                        ("interior/item.turn", json!(p.yaw_deg)),
                        ("interior/item.pitch", json!(p.pitch_deg)),
                        ("interior/item.roll", json!(p.roll_deg)),
                        ("interior/item.visible", json!(true)),
                    ]),
                },
            );
        }
        for l in &plan.lamps {
            let owner = house_items::lamp_item(plan, l);
            let host = plan.placements.iter().find(|p| p.id == owner);
            if host.is_some_and(|p| !library.present(p)) {
                continue;
            }
            let mut ids = vec![l.id.clone(), l.belongs_to.clone(), owner.to_owned()];
            ids.retain(|id| !id.is_empty());
            ids.dedup();
            let on = switches
                .get(&l.id)
                .copied()
                .unwrap_or_else(|| plan.lit_at_first(l));
            let target = targets.entry(key(&l.id)).or_insert_with(|| Interior {
                building: building.to_owned(),
                ids,
                asset: host.map(|p| house_settings::asset_key(&p.asset)),
                defaults: BTreeMap::new(),
            });
            target.defaults.extend([
                ("interior/item.lamp_on", json!(on)),
                ("interior/item.lamp_intensity", json!(l.candela)),
                ("interior/item.lamp_colour", Value::Null),
            ]);
        }
        for p in plan.parts.iter().filter(|p| p.placement.is_none()) {
            targets.insert(
                key(&p.id),
                Interior {
                    building: building.to_owned(),
                    ids: vec![p.id.clone()],
                    asset: None,
                    defaults: BTreeMap::from([
                        ("interior/door.open", json!(p.open_at_first)),
                        ("interior/door.locked", json!(p.locked)),
                    ]),
                },
            );
        }
    }
    records.extend(targets.keys().cloned());
    targets
}

#[derive(Default)]
pub(super) struct Properties {
    interiors: BTreeMap<String, Interior>,
    scopes: BTreeMap<String, Vec<String>>,
    descriptors: Vec<Value>,
    surfaces: BTreeSet<String>,
    plants: BTreeMap<String, String>,
    kind: String,
    record: String,
    name: String,
    component: usize,
    current: Value,
    revision: Option<u64>,
    updated: Option<Instant>,
    error: Option<String>,
}

fn supports(d: &Value, kind: &str) -> bool {
    d["scopes"].as_array().is_some_and(|v| {
        v.iter().any(|k| {
            k == kind
                || (k == "place"
                    && matches!(kind, "building" | "block" | "area" | "city" | "climate"))
        })
    })
}

fn components(d: &Value) -> usize {
    match d["kind"].as_str() {
        Some("color") => 3,
        Some("numbers") => d["count"][0].as_u64().unwrap_or(1).clamp(1, 128) as usize,
        _ => 1,
    }
}

fn editable(d: &Value) -> bool {
    d["apply"] == "live"
        || (d["apply"] == "restart" && d["name"] == crate::window_screen::SETTING)
}

fn step(d: &Value, now: &Value, diff: i32, component: usize) -> Result<Value> {
    ensure!(editable(d), "This setting requires a restart");
    ensure!(
        d["read_in_this_run"] == true,
        "No active consumer for this setting"
    );
    if let Some(list) = d["choices"].as_array().filter(|c| !c.is_empty()) {
        let next = list
            .iter()
            .position(|v| v == now)
            .map_or(if diff < 0 { list.len() - 1 } else { 0 }, |i| {
                (i as i32 + diff).rem_euclid(list.len() as i32) as usize
            });
        return Ok(list[next].clone());
    }
    match d["kind"].as_str() {
        Some("flag") => Ok(json!(!now.as_bool().unwrap_or(diff < 0))),
        Some("color") => {
            let raw = now.as_str().unwrap_or("#FFFFFF").trim_start_matches('#');
            ensure!(raw.len() == 6 && component < 3, "Invalid RGB property");
            let rgb = u32::from_str_radix(raw, 16)?;
            let shift = 8 * (2 - component);
            let channel = (((rgb >> shift) & 255) as i32 + diff).clamp(0, 255) as u32;
            Ok(json!(format!(
                "#{:06X}",
                (rgb & !(255 << shift)) | (channel << shift)
            )))
        }
        Some("numbers") => {
            let mut values = now
                .as_array()
                .or_else(|| d["default"].as_array())
                .cloned()
                .unwrap_or_else(|| vec![d["range"][1].clone(); components(d)]);
            if now.is_null() && d["name"] == "surface/optics.uv" {
                values = vec![json!(0), json!(0), json!(1), json!(1)];
            }
            let value = values
                .get_mut(component)
                .context("Select a valid channel")?;
            let mut number = d.clone();
            number["kind"] = json!("number");
            *value = step(&number, value, diff, 0)?;
            Ok(Value::Array(values))
        }
        Some("number") => {
            let lo = d["range"][0].as_f64().context("No lower bound")?;
            let hi = d["range"][1].as_f64().context("No upper bound")?;
            ensure!(lo <= hi, "Invalid range");
            let value = now.as_f64().or_else(|| d["default"].as_f64());
            let v = value.map_or(if diff < 0 { hi } else { lo }, |x| {
                x + (hi - lo) * 0.01 * diff as f64
            });
            Ok(json!(v.clamp(lo, hi)))
        }
        _ => bail!("Use earth_apply to enter this compound value"),
    }
}

fn move_to(current: &mut String, entries: &[String], delta: i32) -> Result<()> {
    ensure!(!entries.is_empty(), "No matching settings");
    let i = entries.iter().position(|s| s == current).unwrap_or(0);
    *current = entries[(i as i32 + delta).rem_euclid(entries.len() as i32) as usize].clone();
    Ok(())
}

impl Properties {
    pub(super) fn selection(&self) -> (String, String, String, usize) {
        (
            self.kind.clone(),
            self.record.clone(),
            self.name.clone(),
            self.component,
        )
    }

    fn allowed(&self, d: &Value) -> bool {
        if !supports(d, &self.kind) {
            return false;
        }
        let name = d["name"].as_str().unwrap_or_default();
        if self.record.strip_prefix("object/")
            .is_some_and(|id| id.starts_with(crate::window_screen::PREFIX))
        {
            return name == crate::window_screen::SETTING;
        }
        if name == crate::window_screen::SETTING {
            return false;
        }
        if let Some(interior) = self.interiors.get(&self.record) {
            return interior.defaults.contains_key(name);
        }
        if eo_data::optics::relevant(name) {
            return eo_data::scoped::Scope::parse(&self.record)
                .is_ok_and(|scope| eo_data::optics::check_scope(&scope, name).is_ok());
        }
        let base = self.record.split('@').next().unwrap_or_default();
        if base
            .split_once('/')
            .is_some_and(|(_, id)| id.starts_with(crate::park_aaa_assets::motion::PREFIX))
        {
            return name == eo_render::veg_family::catalog::plant_settings::PLACED_MOVES;
        }
        if let Some(id) = base.strip_prefix("material/") {
            return name.starts_with("surface/shared.") && self.surfaces.contains(id);
        }
        if let Some(id) = base.strip_prefix("asset/") {
            return if id.starts_with("items/") {
                name.starts_with("interior/item.")
            } else if id.starts_with("vehicle/") {
                name.starts_with("car/")
                    && (!name.starts_with("car/bus.") || id.starts_with("vehicle/cityBus"))
            } else {
                id.starts_with("plant/") && name.starts_with("plant/placed.")
            };
        }
        if base.starts_with("object/") {
            if name.starts_with("car/") {
                return crate::agents::one_car::check(base, name).is_ok();
            }
            if name.starts_with("interior/") {
                return crate::house_settings::check(base, name).is_ok();
            }
            return self.plants.contains_key(base) && name.starts_with("plant/placed.");
        }
        true
    }

    fn names(&self) -> Vec<String> {
        self.descriptors
            .iter()
            .filter(|d| self.allowed(d))
            .filter_map(|d| d["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn descriptor(&self) -> Result<&Value> {
        self.descriptors
            .iter()
            .find(|d| d["name"] == self.name && self.allowed(d))
            .context("No matching property for this scope")
    }

    fn read(&self, scene: &Scene, s: &LiveRecords) -> Result<Value> {
        self.descriptor()?;
        ensure!(
            self.scopes
                .get(&self.kind)
                .is_some_and(|v| v.contains(&self.record)),
            "Target removed. Select another record."
        );
        let mut value = if let Some(target) = self.interiors.get(&self.record) {
            target.value(s, &self.name)?
        } else {
            settings::read(s, &self.name, &self.record, Some(scene))?
        };
        value["overridden"] = json!(
            s.layer()
                .at
                .get(&self.record)
                .is_some_and(|edits| edits.values.contains_key(&self.name))
        );
        Ok(value)
    }

    fn inspect(&mut self, scene: &Scene, s: &LiveRecords) {
        self.current = Value::Null;
        self.error = match self.read(scene, s) {
            Ok(v) => {
                self.current = v;
                None
            }
            Err(e) => Some(e.to_string()),
        };
    }

    pub(super) fn refresh(
        &mut self,
        scene: &Scene,
        items: Option<&crate::house_items::ItemStream>,
    ) {
        let expired = self.updated.is_none_or(|t| t.elapsed().as_secs() >= 2);
        if !expired && self.revision == Some(scene.settings_revision) {
            return;
        }
        self.revision = Some(scene.settings_revision);
        if expired {
            self.updated = Some(Instant::now());
            self.descriptors = match settings::descriptors() {
                Ok(rows) => rows,
                Err(e) => {
                    self.error = Some(e.to_string());
                    self.descriptors.clear();
                    return;
                }
            };
        }
        let mut records: BTreeSet<String> = scene
            .values
            .keys()
            .filter_map(|k| k.strip_prefix(settings::KEY).map(str::to_owned))
            .collect();
        records.extend(
            scene
                .catalog
                .models
                .keys()
                .chain(scene.catalog.plants.keys())
                .filter(|id| id.starts_with("vehicle/") || id.starts_with("plant/"))
                .map(|id| format!("asset/{id}")),
        );
        self.surfaces = live_surfaces::names();
        records.extend(self.surfaces.iter().map(|id| format!("material/{id}")));
        records.extend(eo_data::optics::GLASS.map(|id| format!("material/glass/{id}")));
        records.extend(eo_data::optics::PARTS.map(|part| format!("object/car/player/{part}")));
        self.plants = scene
            .objects
            .iter()
            .filter_map(|(key, obj)| {
                let id = key.strip_prefix("object.")?;
                obj.asset
                    .starts_with("plant/")
                    .then(|| (format!("object/{id}"), obj.asset.clone()))
            })
            .collect();
        records.extend(self.plants.keys().cloned());
        records.extend(scene.catalog.window_screens.iter().map(|p| format!("object/{}", p.object)));
        for p in scene.catalog.imported.iter() {
            records.insert(format!("asset/{}", p.asset));
            records.insert(format!("object/{}", p.object));
        }
        records.extend([
            format!("city/{}", crate::scoped_settings::CITY),
            "object/car/player".into(),
            "world".into(),
        ]);
        self.interiors = items
            .map(|i| interior_records(i, &mut records))
            .unwrap_or_default();
        self.scopes.clear();
        for record in records {
            let kind = record.split('/').next().unwrap_or_default();
            self.scopes.entry(kind.to_owned()).or_default().push(record);
        }
        if self.kind.is_empty() {
            self.kind = "object".into();
            self.record = "object/car/player".into();
            self.name = self.names().into_iter().next().unwrap_or_default();
        }
        match crate::scoped_settings::store() {
            Ok(s) => self.inspect(scene, &s),
            Err(e) => {
                self.current = Value::Null;
                self.error = Some(e.to_string());
            }
        }
    }

    pub(super) fn edit(
        &mut self,
        scene: &Scene,
        field: &str,
        delta: i32,
    ) -> Result<Option<(String, Value)>> {
        let s = crate::scoped_settings::store()?;
        self.edit_under(scene, &s, field, delta)
    }

    fn edit_under(
        &mut self,
        scene: &Scene,
        s: &LiveRecords,
        field: &str,
        delta: i32,
    ) -> Result<Option<(String, Value)>> {
        ensure!(
            self.updated.is_some(),
            "Waiting for the first presented property list"
        );
        match field {
            "Scope" => {
                let kinds: Vec<_> = self.scopes.keys().cloned().collect();
                move_to(&mut self.kind, &kinds, delta)?;
                self.component = 0;
                self.record = self.scopes[&self.kind][0].clone();
                self.name = self.names().into_iter().next().unwrap_or_default();
            }
            "Record" => {
                move_to(
                    &mut self.record,
                    self.scopes.get(&self.kind).context("Missing scope")?,
                    delta,
                )?;
                if self.descriptor().is_err() {
                    self.name = self.names().into_iter().next().unwrap_or_default();
                }
                self.component = 0;
            }
            "Property" => {
                let names = self.names();
                move_to(&mut self.name, &names, delta)?;
                self.component = 0;
            }
            "Channel" => {
                let count = components(self.descriptor()?);
                self.component = (self.component as i32 + delta).rem_euclid(count as i32) as usize;
            }
            "Value" | "Inherit" => {
                ensure!(
                    self.revision == Some(scene.settings_revision),
                    "Scene changed. Inspect the new value first."
                );
                if let Some(asset) = self.plants.get(&self.record) {
                    let id = self.record.trim_start_matches("object/");
                    ensure!(
                        scene
                            .objects
                            .get(&format!("object.{id}"))
                            .is_some_and(|obj| &obj.asset == asset),
                        "Plant changed. Select the new target first."
                    );
                }
                let current = self.read(scene, s)?;
                ensure!(
                    self.current == current,
                    "Value changed. Inspect the new value first."
                );
                let d = self.descriptor()?;
                let key = format!("{}{}", settings::KEY, self.record);
                let next = if field == "Inherit" {
                    ensure!(editable(d), "This setting requires a restart");
                    ensure!(
                        scene
                            .values
                            .get(&key)
                            .and_then(|v| v.get(&self.name))
                            .is_some(),
                        "Already inherited"
                    );
                    Value::Null
                } else {
                    if let Some(reason) = current["locked"].as_str() {
                        bail!("{reason}");
                    }
                    step(d, &current["value"], delta, self.component)?
                };
                return Ok(Some((key, json!({(self.name.clone()):next}))));
            }
            _ => bail!("Unknown property action"),
        }
        self.inspect(scene, s);
        Ok(None)
    }

    pub(super) fn rows(&self) -> Vec<PhotoRow> {
        let d = self.descriptor().unwrap_or(&Value::Null);
        let status = if self.current["locked"].is_string() {
            "Locked"
        } else if d["name"] == crate::window_screen::SETTING {
            if self.current["installed"] == true {
                "Installed · save layer and restart for changes"
            } else {
                "Absent · save layer and restart for changes"
            }
        } else if d["apply"] == "restart" {
            "Restart required"
        } else if d["read_in_this_run"] != true {
            "Inactive"
        } else {
            "Live"
        };
        let value = &self.current["value"];
        let v = if value.is_null() {
            "Inherited".to_owned()
        } else if let Some(n) = value.as_f64() {
            format!("{n:.4}")
        } else {
            value.to_string()
        };
        let range = if d["range"].is_array() {
            format!("  {}", d["range"])
        } else {
            String::new()
        };
        let source = self.current["from"].as_str().unwrap_or("unknown");
        let info = format!(
            "{status} · from {source}{range} · {}",
            self.current["locked"]
                .as_str()
                .or_else(|| self.current["note"].as_str())
                .unwrap_or_default()
        );
        let detail = self.error.as_deref().unwrap_or(&info);
        vec![
            PhotoRow::new("Scope", self.kind.clone(), None)
                .note("Change scope without applying edits. World affects every instance."),
            PhotoRow::new("Record", self.record.clone(), None).note(&self.record),
            PhotoRow::new("Property", self.name.clone(), None).note(&format!(
                "{} · {}",
                self.name,
                d["note"].as_str().unwrap_or(status)
            )),
            PhotoRow::new(
                "Channel",
                match d["kind"].as_str() {
                    Some("color") => ["Red", "Green", "Blue"][self.component.min(2)].into(),
                    Some("numbers") => format!("{} of {}", self.component + 1, components(d)),
                    _ => "Single value".into(),
                },
                None,
            )
            .note(&format!("Current value · {v}")),
            PhotoRow::new(
                "Value",
                format!("{v} {}", d["unit"].as_str().unwrap_or("")),
                None,
            )
            .note(detail),
            PhotoRow::new(
                "Inherit",
                match self.current["overridden"].as_bool() {
                    Some(true) => "Clear override".into(),
                    Some(false) => "Already inherited".into(),
                    None => "Unavailable".into(),
                },
                None,
            )
            .note(
                "Clear only this property at the selected scope. Backspace undoes your last edit.",
            ),
        ]
    }
}

#[test]
fn engine_dock_offers_properties_only_for_the_target_that_consumes_them() {
    let mut p = Properties::default();
    p.surfaces.insert("oak".into());
    p.plants.insert("object/fern".into(), "plant/fern".into());
    let mut offers = |record: &str, name: &str| {
        p.kind = record.split('/').next().unwrap().into();
        p.record = record.into();
        p.allowed(&json!({"name":name, "scopes":["asset","material","object"]}))
    };
    assert!(offers("asset/vehicle/sedan", "car/body.color"));
    assert!(!offers("asset/vehicle/sedan", "plant/placed.scale"));
    assert!(!offers("asset/plant/fern", "car/body.color"));
    assert!(offers("object/fern", "plant/placed.scale"));
    assert!(!offers("object/car/player", "surface/optics.opacity"));
    assert!(offers("object/car/player/left", "surface/optics.opacity"));
    assert!(!offers("object/car/player/left", "car/wear.dirt"));
    assert!(offers("object/car/player", "car/wear.dirt"));
    assert!(offers("material/glass/home", "window/glass.frost"));
    assert!(!offers("material/glass/home", "surface/shared.record"));
    assert!(offers("material/oak", "surface/shared.record"));
    assert!(!offers("material/oak", "window/glass.frost"));
}

#[test]
fn engine_dock_validates_scope_bounds_choices_and_restart() {
    let mut d = json!({"kind":"number","range":[0,1],"read_in_this_run":true,"apply":"live","scopes":["asset","place"]});
    assert!(supports(&d, "city") && supports(&d, "asset"));
    assert!(!supports(&d, "world"));
    assert_eq!(step(&d, &json!(0.999), 1, 0).unwrap(), json!(1.0));
    assert_eq!(step(&d, &json!(0.001), -1, 0).unwrap(), json!(0.0));
    d["choices"] = json!(["one", "two", "three"]);
    assert_eq!(step(&d, &json!("one"), -1, 0).unwrap(), json!("three"));
    d["apply"] = json!("restart");
    assert!(step(&d, &json!("one"), 1, 0).is_err());
    d["apply"] = json!("live");
    d["read_in_this_run"] = json!(false);
    assert!(step(&d, &json!("one"), 1, 0).is_err());
}

#[test]
fn engine_dock_interior_sources_preserve_object_asset_and_building_scope() {
    use crate::house_settings;
    let name = "interior/item.lamp_intensity";
    let read = |building: &str, asset: &str| {
        house_settings::read(|store| {
            let got =
                house_settings::resolved(store, name, building, &["lamp", "desk"], Some(asset))
                    .unwrap();
            (json!(got.value), got.from)
        })
        .unwrap()
    };
    house_settings::test_edit(
        r#"{
        "object/one/desk":{"interior/item.lamp_intensity":300},
        "asset/items/task_lamp":{"interior/item.lamp_intensity":210},
        "building/one":{"interior/item.lamp_intensity":120}
    }"#,
    );
    assert_eq!(
        read("one", "items/task_lamp"),
        (json!(300.0), Some("object/one/desk".into()))
    );
    assert_eq!(
        read("two", "items/task_lamp"),
        (json!(210.0), Some("asset/items/task_lamp".into()))
    );
    house_settings::test_edit(r#"{"building/one":{"interior/item.lamp_intensity":120}}"#);
    assert_eq!(
        read("one", "items/task_lamp"),
        (json!(120.0), Some("building/one".into()))
    );
    assert_eq!(read("two", "items/task_lamp"), (Value::Null, None));
    house_settings::test_edit("{}");
}

#[test]
fn engine_dock_channel_edits_preserve_the_other_components() {
    let mut d = json!({"kind":"color","read_in_this_run":true,"apply":"live"});
    assert_eq!(step(&d, &json!("#BE10AB"), -1, 1).unwrap(), "#BE0FAB");
    d["kind"] = json!("numbers");
    d["range"] = json!([0, 1]);
    d["count"] = json!([3, 3]);
    assert_eq!(
        step(&d, &json!([0.0, 0.5, 1.0]), 1, 1).unwrap(),
        json!([0.0, 0.51, 1.0])
    );
}

#[test]
fn engine_dock_inherited_plant_value_matches_placement_and_clear() -> Result<()> {
    use eo_render::veg_family::catalog::{
        PlantModel, SoilShape,
        plant_settings::{PLACED_MOVES, PLACED_SCALE},
    };
    let mut scene = Scene::new("plants".into());
    let tree = PlantModel {
        asset: "plant/fern".into(),
        label: "Fern".into(),
        model: eo_render::props_lib2::TREE_BASE,
        unit: [1.; 3],
        height_m: 1.,
        crown_m: [1.; 2],
        far_picture: false,
        draw_distance_m: 100.,
        soil_m: None,
        soil_shape: None,
        tint: [1.; 3],
        species: None,
    };
    let pot = PlantModel {
        asset: "planter/pot".into(),
        soil_m: Some(0.5),
        soil_shape: Some(SoilShape::Round(1.)),
        ..tree.clone()
    };
    scene.catalog.load_plants(&[tree, pot]);
    for (id, value) in [
        (
            "a",
            json!({"asset":"plant/fern", "on":"pot", "position":[0.5,0,0], "wind":false}),
        ),
        ("b", json!({"asset":"plant/fern"})),
        (
            "pot",
            json!({"asset":"planter/pot", "position":[4,0,7], "yaw":90}),
        ),
    ] {
        scene
            .objects
            .insert(format!("object.{id}"), serde_json::from_value(value)?);
    }
    let mut s = LiveRecords::default();
    s.add_settings()?;
    s.set_drawn("plant/placed");
    let mut panel = Properties {
        kind: "object".into(),
        record: "object/a".into(),
        name: PLACED_SCALE.into(),
        plants: BTreeMap::from([("object/a".into(), "plant/fern".into())]),
        scopes: BTreeMap::from([("object".into(), vec!["object/a".into()])]),
        descriptors: settings::list(&s),
        updated: Some(Instant::now()),
        revision: Some(scene.settings_revision),
        ..Default::default()
    };
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["value"], 1.0);
    scene.values.insert(
        "at.asset/plant/fern".into(),
        json!({(PLACED_SCALE): 2., (PLACED_MOVES): true}),
    );
    s.set_layer(settings::layer(&scene.values, &Patch::new())?)?;
    assert!(
        panel.edit_under(&scene, &s, "Value", 1).is_err(),
        "parent changed since display"
    );
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["from"], "asset/plant/fern");
    assert_eq!(panel.current["value"], 2.0);
    let before = scene.placements_under(Some(&s), |_| false);
    assert_eq!(before[0].pos, [4., 0.5, 6.5]);
    assert_eq!((before[0].scale, before[1].scale), (2., 2.));
    let update =
        |scene: &mut Scene, s: &mut LiveRecords, (key, edit): (String, Value)| -> Result<()> {
            assert_eq!(key, "at.object/a");
            let patch = Patch::from([(key.clone(), materials::merge(&scene.values, &key, &edit)?)]);
            s.set_layer(settings::layer(&scene.values, &patch)?)?;
            scene.values.extend(patch);
            Ok(())
        };
    let change = panel.edit_under(&scene, &s, "Value", 1)?.unwrap();
    update(&mut scene, &mut s, change)?;
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["from"], "object/a");
    assert_eq!(panel.current["overridden"], true);
    let after = scene.placements_under(Some(&s), |_| false);
    assert!((after[0].scale - 2.099).abs() < 1e-5);
    assert_eq!(after[1].scale, before[1].scale);
    let clear = panel.edit_under(&scene, &s, "Inherit", 1)?.unwrap();
    update(&mut scene, &mut s, clear)?;
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["from"], "asset/plant/fern");
    assert_eq!(panel.current["value"], 2.0);
    assert_eq!(panel.current["overridden"], false);
    assert_eq!(
        scene.placements_under(Some(&s), |_| false)[0].scale,
        before[0].scale
    );
    panel.name = PLACED_MOVES.into();
    panel.inspect(&scene, &s);
    assert!(before[0].sheltered && !before[1].sheltered);
    assert_eq!(panel.current["value"], false, "explicit wind wins");
    assert!(panel.edit_under(&scene, &s, "Value", 1).is_err());
    scene.objects.remove("object.pot");
    assert!(
        panel.read(&scene, &s).is_err(),
        "no local offset as a world position"
    );
    Ok(())
}

#[test]
fn engine_dock_inherited_vehicle_city_preserves_explicit_place() -> Result<()> {
    let city = format!("city/{}", crate::scoped_settings::CITY);
    let finish = "car/body.finish";
    let mut s = LiveRecords::default();
    s.add_settings()?;
    s.set_drawn("car/body");
    s.set_layer(eo_data::scoped::Layer {
        at: serde_json::from_value(json!({
            "world": {(finish): "gloss"},
            (city.clone()): {(finish): "pearl", "car/wear.dirt": 1.75},
            "asset/vehicle/taxi": {(finish): "metallic"}
        }))?,
        ..Default::default()
    })?;
    let scene = Scene::new("cars".into());
    let mut panel = Properties {
        kind: "asset".into(),
        record: "asset/vehicle/sedan".into(),
        name: finish.into(),
        scopes: BTreeMap::from([("asset".into(), vec!["asset/vehicle/sedan".into()])]),
        descriptors: settings::list(&s),
        updated: Some(Instant::now()),
        revision: Some(scene.settings_revision),
        ..Default::default()
    };
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["from"], city);
    assert_eq!(panel.current["value"], "pearl");
    let change = panel.edit_under(&scene, &s, "Value", 1)?.unwrap();
    assert_eq!(
        change,
        (
            "at.asset/vehicle/sedan".to_string(),
            json!({(finish): "satin"})
        )
    );
    assert_eq!(
        settings::read(&s, finish, "asset/vehicle/taxi", None)?["value"],
        "metallic"
    );
    assert_eq!(
        settings::read(&s, finish, "asset/vehicle/sedan@city/other", None)?["value"],
        "gloss"
    );
    assert_eq!(
        settings::read(&s, "car/wear.dirt", "object/car/player", None)?["value"],
        1.75
    );
    Ok(())
}

#[test]
fn window_screen_editor_stages_one_requested_pane_until_restart() -> Result<()> {
    use crate::window_screen::{Pane, PREFIX, SETTING};
    let pane = |x| Pane {
        object: format!("{PREFIX}host/{x}-150-20"),
        center: glam::Vec3::new(x as f32 * 0.01, 1.5, 0.2),
        normal: glam::Vec3::Z,
        glass: 12,
        size: [1., 2.],
        row: None,
        unavailable: None,
    };
    let a = pane(100);
    let b = pane(300);
    let mut scene = Scene::new("screen".into());
    scene.catalog.window_screens = vec![a.clone(), b.clone()].into();
    let page = scene.catalog.page(PREFIX, 0);
    let object = format!("object/{}", a.object);
    let details = &page["details"][a.object.as_str()];
    assert_eq!(details["scope"], object);
    assert_eq!(details["spawnable"], false);
    assert_eq!(details["installed"], false);
    let mut s = LiveRecords::default();
    s.add_settings()?;
    s.set_drawn("window/screen");
    let mut panel = Properties {
        kind: "object".into(),
        record: object.clone(),
        name: SETTING.into(),
        scopes: BTreeMap::from([("object".into(), vec![object.clone()])]),
        descriptors: settings::list(&s),
        updated: Some(Instant::now()),
        revision: Some(scene.settings_revision),
        ..Default::default()
    };
    assert_eq!(panel.names(), [SETTING]);
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["value"], false);
    let (key, patch) = panel.edit_under(&scene, &s, "Value", 1)?.unwrap();
    assert_eq!(key, format!("at.{object}"));
    scene.values.insert(key, patch);
    let layer = settings::layer(&scene.values, &Patch::new())?;
    assert_eq!(crate::window_screen::selected(Some(&layer)), BTreeSet::from([a.object.clone()]));
    s.set_layer(layer)?;
    let query = format!("setting.{SETTING}@{object}");
    let requested = settings::page_under(&s, &query, 0, Some(&scene))?;
    assert_eq!(requested["apply"], "restart");
    assert_eq!(requested["value"], true);
    assert_eq!(requested["from"], object);
    assert_eq!(requested["installed"], false);
    let neighbor = format!("object/{}", b.object);
    assert_eq!(settings::read(&s, SETTING, &neighbor, Some(&scene))?["value"], false);
    assert!(settings::read(&s, SETTING, "world", Some(&scene)).is_err());
    scene.catalog.window_screens = vec![Pane { row: Some(17), ..a }].into();
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["installed"], true);
    assert_eq!(panel.current["screen_row"], 17);
    let (_, reset) = panel.edit_under(&scene, &s, "Inherit", 1)?.unwrap();
    assert!(reset[SETTING].is_null());
    scene.catalog.window_screens = Default::default();
    assert!(panel.edit_under(&scene, &s, "Value", 1).is_err());
    assert!(settings::page_under(&s, &query, 0, Some(&scene)).is_err());
    Ok(())
}

#[test]
fn nanite_cutout_plant_exposes_only_wind_and_resolves_the_displayed_scope() -> Result<()> {
    use eo_render::veg_family::catalog::plant_settings::PLACED_MOVES;
    let (_, _, plants) = crate::park_aaa_assets::motion::test_plant();
    let mut scene = Scene::new("imported".into());
    scene.catalog.imported = plants.clone();
    let p = &plants[0];
    let page = scene.catalog.page("plant/imported/", 0);
    let object = format!("object/{}", p.object);
    let asset = format!("asset/{}", p.asset);
    let details = &page["details"][p.asset.as_str()];
    assert_eq!(details["spawnable"], false);
    assert_eq!(details["placements"][0]["scope"], object);
    let mut s = LiveRecords::default();
    s.add_settings()?;
    s.set_drawn("plant/placed");
    let mut panel = Properties {
        kind: "object".into(),
        record: object.clone(),
        name: PLACED_MOVES.into(),
        scopes: BTreeMap::from([("object".into(), vec![object.clone()])]),
        descriptors: settings::list(&s),
        updated: Some(Instant::now()),
        revision: Some(scene.settings_revision),
        ..Default::default()
    };
    assert_eq!(panel.names(), [PLACED_MOVES]);
    scene
        .values
        .insert("at.world".into(), json!({(PLACED_MOVES):true}));
    s.set_layer(settings::layer(&scene.values, &Patch::new())?)?;
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["value"], false);
    assert_eq!(panel.current["from"], "sheltered");
    scene
        .values
        .insert(format!("at.{asset}"), json!({(PLACED_MOVES):true}));
    s.set_layer(settings::layer(&scene.values, &Patch::new())?)?;
    panel.inspect(&scene, &s);
    assert_eq!(panel.current["value"], true);
    assert_eq!(panel.current["from"], asset);
    let (key, patch) = panel.edit_under(&scene, &s, "Value", 1)?.unwrap();
    assert_eq!(key, format!("at.{object}"));
    scene.values.insert(key, patch);
    s.set_layer(settings::layer(&scene.values, &Patch::new())?)?;
    assert_eq!(p.moves(&s), Some((false, object.clone())));
    panel.inspect(&scene, &s);
    let query = format!("setting.{PLACED_MOVES}@{object}");
    let published = settings::page_under(&s, &query, 0, Some(&scene))?;
    assert_eq!(published["value"], false);
    assert_eq!(published["from"], object);
    assert_eq!(published["value"], panel.current["value"]);
    let (key, patch) = panel.edit_under(&scene, &s, "Inherit", 1)?.unwrap();
    assert_eq!(patch[PLACED_MOVES], Value::Null);
    scene.values.remove(&key);
    s.set_layer(settings::layer(&scene.values, &Patch::new())?)?;
    assert_eq!(p.moves(&s), Some((true, asset.clone())));
    let inherited = settings::page_under(&s, &query, 0, Some(&scene))?;
    assert_eq!(inherited["value"], true);
    assert_eq!(inherited["from"], asset);
    scene.catalog.imported = Default::default();
    assert!(settings::page_under(&s, &query, 0, Some(&scene)).is_err());
    assert!(panel.read(&scene, &s).is_err());
    Ok(())
}
