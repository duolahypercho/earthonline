//! Scoped controls are projections of the live registry. Selecting another
//! target never writes a value. Mutations go through Scene::apply and undo.
use super::*;
use eo_ui::photo::PhotoRow;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Properties {
    scopes: BTreeMap<String, Vec<String>>,
    descriptors: Vec<Value>,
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

fn step(d: &Value, now: &Value, diff: i32, component: usize) -> Result<Value> {
    ensure!(d["apply"] == "live", "This setting requires a restart");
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
    fn names(&self) -> Vec<String> {
        self.descriptors
            .iter()
            .filter(|d| supports(d, &self.kind))
            .filter_map(|d| d["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn descriptor(&self) -> Result<&Value> {
        self.descriptors
            .iter()
            .find(|d| d["name"] == self.name && supports(d, &self.kind))
            .context("No matching property for this scope")
    }

    fn read(&self) -> Result<Value> {
        self.descriptor()?;
        ensure!(
            self.scopes
                .get(&self.kind)
                .is_some_and(|v| v.contains(&self.record)),
            "Target removed. Select another record."
        );
        settings::page(
            &format!("{}{}@{}", settings::READ, self.name, self.record),
            0,
        )
    }

    fn inspect(&mut self) {
        self.current = Value::Null;
        self.error = match self.read() {
            Ok(v) => {
                self.current = v;
                None
            }
            Err(e) => Some(e.to_string()),
        };
    }

    pub(super) fn refresh(&mut self, scene: &Scene) {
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
                .map(|id| format!("asset/{id}")),
        );
        records.extend(
            scene
                .values
                .keys()
                .filter_map(|k| k.strip_prefix(materials::KEY))
                .map(|id| format!("material/{id}")),
        );
        records.extend([
            format!("city/{}", crate::scoped_settings::CITY),
            "object/car/player".into(),
            "world".into(),
        ]);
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
        self.inspect();
    }

    pub(super) fn edit(
        &mut self,
        scene: &Scene,
        field: &str,
        delta: i32,
    ) -> Result<Option<(String, Value)>> {
        if self.updated.is_none() {
            self.refresh(scene);
        }
        match field {
            "Scope" => {
                let kinds: Vec<_> = self.scopes.keys().cloned().collect();
                move_to(&mut self.kind, &kinds, delta)?;
                self.component = 0;
                self.record = self.scopes[&self.kind][0].clone();
                self.name = self.names().into_iter().next().unwrap_or_default();
            }
            "Record" => move_to(
                &mut self.record,
                self.scopes.get(&self.kind).context("Missing scope")?,
                delta,
            )?,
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
                let current = self.read()?;
                ensure!(
                    self.current == current,
                    "Value changed. Inspect the new value first."
                );
                let d = self.descriptor()?;
                let key = format!("{}{}", settings::KEY, self.record);
                let next = if field == "Inherit" {
                    ensure!(d["apply"] == "live", "This setting requires a restart");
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
                    step(d, &current["value"], delta, self.component)?
                };
                return Ok(Some((key, json!({(self.name.clone()):next}))));
            }
            _ => bail!("Unknown property action"),
        }
        self.inspect();
        Ok(None)
    }

    pub(super) fn rows(&self) -> Vec<PhotoRow> {
        let d = self.descriptor().unwrap_or(&Value::Null);
        let status = if d["apply"] == "restart" {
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
            self.current["note"].as_str().unwrap_or_default()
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
            PhotoRow::new("Inherit", format!("From {source}"), None).note(
                "Clear only this property at the selected scope. Backspace undoes your last edit.",
            ),
        ]
    }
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
