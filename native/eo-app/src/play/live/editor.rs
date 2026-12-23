//! A transaction targets fields, not the whole scene. Object transforms are
//! indivisible. A stale revision may still change a different field.
use super::*;
use eo_agents::{CLASS_CREATURE, CLASS_PERSON, CLASS_VEHICLE, GpuAgent, automotive::PaintChoice, library::Library};
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};

pub(super) type Patch = BTreeMap<String, Value>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Light {
    pub position: [f64; 3],
    pub candela: f64,
    pub kelvin: f64,
    pub range: f64,
}

impl Light {
    pub fn lamp(&self) -> eo_sky::lights::LampLight {
        eo_sky::lights::LampLight {
            pos: self.position,
            candela: self.candela,
            range: self.range,
            color: eo_sky::lights::adapted_white(self.kelvin, 0.),
            kind: eo_sky::lights::LampKind::Point,
            dir: [0., -1., 0.],
            ..Default::default()
        }
    }
}
const MAX_INSTANCES: usize = 512;
const HISTORY: usize = 128;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Object {
    pub asset: String,
    pub position: [f32; 3],
    #[serde(default)]
    pub yaw: f32,
    #[serde(default = "unit")]
    pub scale: f32,
    #[serde(default = "white")]
    pub color: String,
    /// A vehicle's: metallic, gloss, pearl or satin; none, as the body is made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish: Option<String>,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub clip: Option<String>,
    #[serde(default)]
    pub phase: Option<f32>,
}
pub const CLIPS: &[&str] = &["walk", "idle", "talk", "phone"];
fn unit() -> f32 {
    1.0
}
fn white() -> String {
    "ffffff".into()
}

#[derive(Default)]
pub(super) struct Catalog {
    pub models: BTreeMap<String, u32>,
    pub missing: Vec<String>,
    pub duration: [f64; 4],
}

impl Catalog {
    pub fn load(&mut self, lib: &Library) {
        if !self.models.is_empty() {
            return;
        }
        self.missing.clone_from(&lib.meta.missing);
        self.duration = std::array::from_fn(|i| lib.meta.clip_seconds[i].max(0.1) as f64);
        for (name, &idx) in &lib.meta.vehicle_models {
            if lib
                .models
                .get(idx as usize)
                .is_some_and(|m| m.class == CLASS_VEHICLE)
            {
                self.models.insert(format!("vehicle/{name}"), idx);
            }
        }
        for (i, m) in lib.models.iter().enumerate() {
            if lib.meta.contact_model == Some(i as u32)
                || lib.meta.vehicle_models.values().any(|&id| id as usize == i)
            {
                continue;
            }
            let group = match m.class {
                CLASS_PERSON => "person",
                CLASS_CREATURE => "creature",
                _ => "prop",
            };
            let name = lib
                .meta
                .model_names
                .get(i)
                .map(String::as_str)
                .unwrap_or("model");
            self.models.insert(format!("{group}/{i}-{name}"), i as u32);
        }
    }
}

impl Object {
    fn validate(&self, catalog: &Catalog) -> Result<()> {
        ensure!(
            catalog.models.contains_key(&self.asset),
            "asset unavailable, check earth_assets"
        );
        ensure!(
            self.position.iter().all(|n| n.abs() <= 100000.)
                && self.yaw.abs() <= 360.
                && (0.1..=10.).contains(&self.scale),
            "invalid position, yaw or scale"
        );
        ensure!(
            self.color.len() == 6 && self.color.bytes().all(|b| b.is_ascii_hexdigit()),
            "color must be RRGGBB"
        );
        if let Some(name) = &self.finish {
            ensure!(self.asset.starts_with("vehicle/"), "finish is a vehicle's");
            paint::finish(name)?;
        }
        ensure!(
            (self.asset.starts_with("person/") || (self.clip.is_none() && self.phase.is_none()))
                && self
                    .clip
                    .as_ref()
                    .is_none_or(|c| CLIPS.contains(&c.as_str()))
                && self.phase.is_none_or(|v| (0.0..=1.).contains(&v)),
            "person animation requires walk, idle, talk or phone and optional phase 0 to 1"
        );
        Ok(())
    }

    /// The colour and finish, where a finish is chosen.
    pub fn paint(&self) -> Option<PaintChoice> {
        let finish = paint::finish(self.finish.as_deref()?).ok()?;
        Some(PaintChoice { finish, ..PaintChoice::parse(&self.color).ok()? })
    }

    pub fn instance(&self, catalog: &Catalog, time: f64) -> GpuAgent {
        let vehicle = self.asset.starts_with("vehicle/");
        let rgb = u32::from_str_radix(&self.color, 16).unwrap();
        let clip = match self.clip.as_deref() {
            Some("walk") => eo_agents::CLIP_WALK,
            Some("talk") => eo_agents::CLIP_TALK,
            Some("phone") => eo_agents::CLIP_PHONE,
            _ => eo_agents::CLIP_IDLE,
        };
        let phase = if self.asset.starts_with("person/") {
            self.phase.unwrap_or_else(|| {
                (time / catalog.duration[clip as usize].max(0.1)).rem_euclid(1.) as f32
            })
        } else {
            0.
        };
        let scale = if vehicle {
            eo_data::groundscale::vehicles() as f32
        } else {
            1.
        };
        let mut a = GpuAgent {
            model: catalog.models[&self.asset],
            pos: self.position,
            rot: glam::Quat::from_rotation_y(self.yaw.to_radians()).to_array(),
            scale: scale * self.scale,
            color: (rgb.swap_bytes() >> 8) | 0xff000000,
            flags: if vehicle {
                eo_sim::output::FLAG_STOPPED as u32
            } else {
                0
            },
            clip,
            clip_phase: phase,
            anim: phase,
            ..Default::default()
        };
        if let Some(p) = self.paint() {
            p.apply(&mut a);
        }
        a
    }
}

fn sky_fields(look: &LookGpu) -> Patch {
    let mut options = look.options;
    options.sky = look.sky.options();
    let mut fields = Patch::from([
        ("hour".into(), json!(look.time_of_day())),
        ("weather".into(), json!(weather_label(options.sky.weather))),
    ]);
    for spec in crate::flags::SPECS {
        fields.insert(spec.name.into(), json!((spec.get)(&options)));
    }
    fields
}

/// A field that holds the edits of one record, merged value by value.
fn is_record(key: &str) -> bool {
    [materials::KEY, vehicles::KEY, breakaway::KEY, settings::KEY].iter().any(|k| key.starts_with(k))
}

pub fn send(look: &mut LookGpu, patch: &Patch) {
    let mut options = look.options;
    options.sky = look.sky.options();
    let mut changed = false;
    settings::send(patch);
    for (k, v) in patch {
        match k.as_str() {
            k if k.starts_with(materials::KEY) => {
                materials::send(k, v);
                continue;
            }
            k if k.starts_with(vehicles::KEY) => {
                vehicles::send(k, v);
                continue;
            }
            k if k.starts_with(breakaway::KEY) => {
                breakaway::send(k, v);
                continue;
            }
            "hour" => {
                look.set_time_of_day(v.as_f64().unwrap());
                continue;
            }
            "weather" => {
                options.sky.weather = WEATHER_CYCLE
                    .iter()
                    .copied()
                    .find(|w| weather_label(*w) == v)
                    .unwrap()
            }
            _ => {
                let Some(i) = crate::flags::field_index(k) else {
                    continue;
                };
                let spec = &crate::flags::SPECS[i];
                (spec.set)(&mut options, v.as_bool().unwrap());
            }
        }
        changed = true;
    }
    if changed {
        look.options = options;
        look.set_sky_options(options.sky);
    }
}

#[derive(Clone)]
struct Change {
    id: u64,
    actor: String,
    before: Patch,
    after: Patch,
    undone: bool,
}

#[derive(Default)]
pub(super) struct Scene {
    pub values: Patch,
    // The game can tick before the first editor request initializes values.
    pub(super) startup_pause: bool,
    pub objects: BTreeMap<String, Object>,
    pub lights: BTreeMap<String, Light>,
    pub light_limit: usize,
    pub lights_dirty: bool,
    pub version: u64,
    pub launch: String,
    pub catalog: Catalog,
    pub events: VecDeque<Value>,
    versions: BTreeMap<String, u64>,
    history: VecDeque<Change>,
    floor: u64,
}

impl Scene {
    pub fn new(launch: String) -> Self {
        Self {
            launch,
            ..Default::default()
        }
    }
    pub fn revision(&self) -> String {
        format!("{}-{}", self.launch, self.version)
    }

    pub(super) fn paused(&self) -> bool {
        self.values.get("paused").and_then(Value::as_bool).unwrap_or(self.startup_pause)
    }

    pub fn sync(&mut self, look: &LookGpu, mix: [f32; 2]) {
        let mut current = sky_fields(look);
        current.insert("master".into(), json!(mix[0]));
        current.insert("music".into(), json!(mix[1]));
        self.sync_fields(current);
    }

    pub(super) fn sync_fields(&mut self, current: Patch) {
        if self.values.is_empty() {
            self.values = current;
            self.values.insert("fov".into(), Value::Null);
            let paused = std::mem::take(&mut self.startup_pause);
            self.values.insert("paused".into(), json!(paused));
            self.values.insert("panel".into(), Value::Null);
            self.values.append(&mut settings::fields());
            return;
        }
        // Also account for the game's own weather keys and photo controls.
        let changed: Patch = current
            .into_iter()
            .filter(|(k, v)| match k.as_str() {
                "music" | "master" => {
                    self.values[k].as_f64().map(|f| f as f32) != v.as_f64().map(|f| f as f32)
                }
                _ => self.values.get(k) != Some(v),
            })
            .collect();
        if !changed.is_empty() {
            self.record("game", &changed, "external");
        }
    }

    fn record(&mut self, actor: &str, patch: &Patch, kind: &str) {
        self.version += 1;
        for (k, v) in patch {
            self.versions.insert(k.clone(), self.version);
            if k.starts_with("light.") {
                self.lights_dirty = true;
                if v.is_null() {
                    self.lights.remove(k);
                    self.values.remove(k);
                    continue;
                }
                self.lights
                    .insert(k.clone(), serde_json::from_value(v.clone()).unwrap());
            }
            if is_record(k) && v.is_null() {
                self.values.remove(k);
                continue;
            }
            if k.starts_with("object.") {
                if v.is_null() {
                    self.objects.remove(k);
                    self.values.remove(k);
                    continue;
                }
                self.objects
                    .insert(k.clone(), serde_json::from_value(v.clone()).unwrap());
            }
            self.values.insert(k.clone(), v.clone());
        }
        self.events.push_back(json!({"id":self.version,"actor":actor,"kind":kind,"fields":patch.keys().collect::<Vec<_>>() }));
        if self.events.len() > HISTORY {
            self.floor = self.events.pop_front().unwrap()["id"].as_u64().unwrap();
            self.versions.retain(|_, v| *v > self.floor);
            self.history.retain(|h| h.id > self.floor);
        }
    }

    pub fn check(&self, revision: &str, patch: &Patch) -> Result<()> {
        let base = revision
            .rsplit_once('-')
            .filter(|(launch, _)| *launch == self.launch)
            .and_then(|(_, n)| n.parse::<u64>().ok())
            .filter(|v| (self.floor..=self.version).contains(v))
            .ok_or_else(|| anyhow::anyhow!("expired revision, read earth_status"))?;
        ensure!((1..=128).contains(&patch.len()), "provide 1 to 128 changes");
        let mut count = self.objects.len();
        let mut lights = self.lights.len();
        for (key, v) in patch {
            ensure!(
                self.versions.get(key).copied().unwrap_or_default() <= base,
                "conflict on {key}, read earth_status"
            );
            let ok = match key.as_str() {
                "hour" => v.as_f64().is_some_and(|n| (0.0..24.).contains(&n)),
                "weather" => WEATHER_CYCLE.iter().any(|w| weather_label(*w) == v),
                "fov" => v.is_null() || v.as_f64().is_some_and(|n| (25.0..=110.).contains(&n)),
                "paused" => v.is_boolean(),
                "master" | "music" => v.as_f64().is_some_and(|n| (0.0..=1.).contains(&n)),
                "panel" => v.is_null() || PAGES.iter().any(|(name, _)| *name == v),
                key if crate::flags::is_live(key) => v.is_boolean(),
                key if key.starts_with(materials::KEY) => {
                    materials::check(key, v)?;
                    true
                }
                key if key.starts_with(vehicles::KEY) => {
                    vehicles::check(key, v)?;
                    true
                }
                key if key.starts_with(breakaway::KEY) => {
                    breakaway::check(key, v)?;
                    true
                }
                // together, below: one scope's edits may need another's outline
                key if key.starts_with(settings::KEY) => v.is_null() || v.is_object(),
                key if key.starts_with("light.") => {
                    let id = &key[6..];
                    ensure!(
                        (1..=48).contains(&id.len())
                            && id
                                .bytes()
                                .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c)),
                        "invalid light id"
                    );
                    if v.is_null() {
                        ensure!(self.lights.contains_key(key), "unknown light");
                        lights -= 1;
                    } else {
                        let l: Light = serde_json::from_value(v.clone())?;
                        ensure!(
                            l.position.iter().all(|n| n.abs() <= 100000.)
                                && (0.0..=100000.).contains(&l.candela)
                                && (2000.0..=12000.).contains(&l.kelvin)
                                && (0.5..=100.).contains(&l.range),
                            "invalid lamp parameters"
                        );
                        if !self.lights.contains_key(key) {
                            lights += 1;
                        }
                    }
                    true
                }
                key if key.starts_with("object.") => {
                    let id = &key[7..];
                    ensure!(
                        (1..=48).contains(&id.len())
                            && id
                                .bytes()
                                .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c)),
                        "invalid object id"
                    );
                    if !v.is_null() {
                        let obj: Object = serde_json::from_value(v.clone())?;
                        obj.validate(&self.catalog)?;
                        if !self.objects.contains_key(key) {
                            count += 1;
                        }
                    } else {
                        ensure!(self.objects.contains_key(key), "unknown object");
                        count -= 1;
                    }
                    true
                }
                _ => false,
            };
            ensure!(
                ok,
                "unknown field or invalid value for {key}, see earth_features"
            );
        }
        settings::check(&self.values, patch, &self.catalog)?;
        ensure!(count <= MAX_INSTANCES, "scene is full");
        ensure!(
            lights <= self.light_limit,
            "live point light capacity exceeded"
        );
        Ok(())
    }

    pub fn transfer(&mut self, actor: &str, patch: &Patch) {
        self.history
            .retain(|h| !patch.keys().any(|k| h.after.contains_key(k)));
        self.record(actor, patch, "activate");
    }

    /// Expand the flag controller (`"flags": "on" | "off" | "toggle" |
    /// {"action": ..., "prefix": ...}`) and actual parameter keys (`"--fog"`,
    /// `"--no-fog"`, ...) into the concrete boolean fields a transaction holds.
    pub fn resolve_patch(&self, patch: &Patch) -> Result<Patch> {
        let mut resolved = Patch::new();
        let mut controller = None;
        for (key, value) in patch {
            if key == "flags" {
                ensure!(controller.is_none(), "provide the flags controller once");
                controller = Some(crate::flags::request_from_value(value)?);
                continue;
            }
            if key.starts_with("--") {
                let (i, negated) = crate::flags::parse_parameter(key)
                    .with_context(|| format!("unknown flag parameter {key}"))?;
                let value = value
                    .as_bool()
                    .with_context(|| format!("{key} needs a boolean value"))?;
                let target = if negated { !value } else { value };
                resolved.insert(
                    crate::flags::SPECS[i].name.to_owned(),
                    json!(target),
                );
                continue;
            }
            if is_record(key) {
                resolved.insert(key.clone(), materials::merge(&self.values, key, value)?);
                continue;
            }
            resolved.insert(key.clone(), value.clone());
        }
        if let Some((action, prefix)) = controller {
            let mut state = self.values.clone();
            for (key, value) in &resolved {
                if crate::flags::is_live(key) {
                    state.insert(key.clone(), value.clone());
                }
            }
            for (key, value) in crate::flags::action_fields(&state, action, &prefix)? {
                resolved.insert(key, json!(value));
            }
        }
        Ok(resolved)
    }

    pub fn apply(&mut self, actor: &str, revision: &str, patch: &Patch) -> Result<Patch> {
        let patch = self.resolve_patch(patch)?;
        self.check(revision, &patch)?;
        let before = patch
            .keys()
            .map(|k| (k.clone(), self.values.get(k).cloned().unwrap_or_default()))
            .collect();
        self.record(actor, &patch, "edit");
        self.history.push_back(Change {
            id: self.version,
            actor: actor.to_owned(),
            before,
            after: patch.clone(),
            undone: false,
        });
        Ok(patch)
    }

    pub fn revert(
        &mut self,
        actor: &str,
        revision: &str,
        redo: bool,
        id: Option<u64>,
    ) -> Result<Patch> {
        let eligible =
            |h: &&Change| h.actor == actor && h.undone == redo && id.is_none_or(|n| h.id == n);
        let change = if redo {
            self.history.iter().find(eligible)
        } else {
            self.history.iter().rev().find(eligible)
        }
        .ok_or_else(|| anyhow::anyhow!("no matching change in this session"))?;
        let id = change.id;
        let (patch, expected) = if redo {
            (&change.after, &change.before)
        } else {
            (&change.before, &change.after)
        };
        self.check(revision, patch)?;
        for (k, v) in expected {
            ensure!(
                self.values.get(k).unwrap_or(&Value::Null) == v,
                "conflict on {k}, value has since changed"
            );
        }
        let patch = patch.clone();
        self.history.iter_mut().find(|h| h.id == id).unwrap().undone = !redo;
        self.record(actor, &patch, if redo { "redo" } else { "undo" });
        Ok(patch)
    }
}
