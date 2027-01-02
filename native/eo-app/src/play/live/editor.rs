//! A transaction targets fields, not the whole scene. Object transforms are
//! indivisible. A stale revision may still change a different field.
use super::*;
use crate::agents::car_parts;
use crate::props::placed::Placement;
use eo_agents::automotive::{SLOTS, choose::{self, Choice}};
use eo_assets::material_live::LiveRecords;
use eo_data::scoped::Here;
use eo_props::ground_plants::{self as ground, areas::Planting};
use eo_render::veg_family::catalog::plant_settings;
use eo_render::veg_family::catalog::{PlantModel, SoilShape};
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
/// The fields that hold a planted area (`ground_plants::areas::Planting`), and how many there may be.
pub(super) const PLANTING: &str = "planting.";
const MAX_PLANTINGS: usize = 256;
/// The source the editor's plantings are given under.
pub(super) const SOURCE: &str = "editor";

fn planting(key: &str, v: &Value) -> Result<Planting> {
    let mut v = v.clone();
    let fields = v.as_object_mut().with_context(|| format!("{key}: give an object, see earth_features"))?;
    let id = &key[PLANTING.len()..];
    ensure!(fields.get("id").is_none_or(|given| given == id), "{key}: its id is the key's");
    fields.insert("id".into(), json!(id));
    serde_json::from_value(v).with_context(|| key.to_owned())
}

/// What `earth_features` says of a planted area's field.
pub(super) fn planting_features() -> Value {
    json!({"outline":"[[x,z],...] metres, or line with width_m","plants":"[[ground plant species id, part],...]","cover":"over 0 to 0.95, the part of the ground under leaves",
        "bare":"boolean, instead of plants and cover: nothing grows","height_m":"optional [least, most] metres","patch_m":"optional size of thick and thin patches, metres",
        "level_m":"optional height it stands at, a roof or a floor","needs":"--planted-areas","delete":"set planting.<id> to null"})
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Object {
    pub asset: String,
    /// World metres; with `on`, the offset from that planter's soil centre in its frame.
    #[serde(default)]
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
    /// A vehicle's lit lamps (`LAMPS`); none, as it is placed: all off.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lamps: Vec<String>,
    /// A vehicle's parts chosen by hand, by role: a finish, a colour or both.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parts: BTreeMap<String, String>,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub clip: Option<String>,
    #[serde(default)]
    pub phase: Option<f32>,
    /// Share the bounded character queue. False preserves baked clip playback.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub live_pose: bool,
    /// (plants and planters) the height to stand at (m); the scale follows from the model's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_m: Option<f32>,
    /// (plants) the object id of the planter it stands in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<String>,
    /// (plants) whether the wind moves it; None: unless something solid is over it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind: Option<bool>,
}
/// Plants and planters are prop instances (`props/placed.rs`), not agents.
pub(super) fn is_prop(asset: &str) -> bool {
    asset.starts_with("plant/") || asset.starts_with("planter/")
}
const SCALE: std::ops::RangeInclusive<f32> = 0.1..=10.;
pub const CLIPS: &[&str] = &["walk", "idle", "talk", "phone"];
/// The lamps a placed vehicle may have lit: the flags that light the traffic's (eo-sim `output`).
pub const LAMPS: &[(&str, u16)] = {
    use eo_sim::output::*;
    &[("brake", FLAG_BRAKING), ("headlamps", FLAG_HEADLAMPS), ("left", FLAG_TURN_LEFT), ("right", FLAG_TURN_RIGHT), ("reverse", FLAG_REVERSE), ("warning", FLAG_EMERGENCY_STROBE)]
};
fn unit() -> f32 {
    1.0
}
fn white() -> String {
    "ffffff".into()
}

#[derive(Default)]
pub(super) struct Catalog {
    pub models: BTreeMap<String, u32>,
    /// Verified live models, with a usable source groom when true.
    pub live_models: BTreeMap<u32, bool>,
    pub missing: Vec<String>,
    pub duration: [f64; 4],
    /// The plants and planters the props library holds, by asset; empty until it is loaded.
    pub plants: BTreeMap<String, PlantModel>,
    /// Registered scene placements, distinct from spawnable prop models.
    pub imported: std::sync::Arc<[crate::park_aaa_assets::motion::Plant]>,
    pub window_screens: std::sync::Arc<[crate::window_screen::Pane]>,
    /// Whether this run draws planted areas (`--planted-areas`).
    pub planted_areas: bool,
    /// By vehicle asset: what each of its roles is finished in as detected; empty for a
    /// library cooked without finishes.
    pub parts: BTreeMap<String, BTreeMap<usize, &'static str>>,
    /// By vehicle asset: the roles of an imported file's part names.
    pub part_names: BTreeMap<String, BTreeMap<String, usize>>,
}

impl Catalog {
    pub fn load_plants(&mut self, plants: &[PlantModel]) {
        if self.plants.is_empty() {
            self.plants = plants.iter().map(|p| (p.asset.clone(), p.clone())).collect();
        }
    }

    /// The role `name` means on the body `asset`: its slot.
    pub fn slot(&self, asset: &str, name: &str) -> Result<usize> {
        ensure!(self.models.contains_key(asset) && asset.starts_with("vehicle/"), "parts are a vehicle's, and {asset} is no vehicle of this run");
        let slot = self.part_names.get(asset).and_then(|p| p.get(name)).copied().or_else(|| choose::role(name))
            .with_context(|| format!("{name:?} is no role or part of {asset}, see earth_assets prefix {asset}/parts"))?;
        let has = self.parts.get(asset).with_context(|| format!("{asset} has no finishes to choose in this run (--vehicle-materials)"))?;
        ensure!(slot == choose::PAINT || has.contains_key(&slot), "{asset} has no {} part, see earth_assets prefix {asset}/parts", SLOTS[slot].0);
        Ok(slot)
    }

    /// The roles of a body: what each is, the finish detected and its group.
    pub fn part_list(&self, asset: &str) -> Result<Value> {
        ensure!(self.models.contains_key(asset), "unknown asset {asset}");
        let parts: Vec<Value> = self.parts.get(asset).into_iter().flatten().map(|(&slot, &finish)| {
            let names: Vec<&String> = self.part_names.get(asset).into_iter().flatten().filter(|(_, s)| **s == slot).map(|(n, _)| n).collect();
            let mut v = json!({"role": SLOTS[slot].0, "detected": finish, "group": eo_agents::automotive::find(finish).map(choose::group)});
            if !names.is_empty() {
                v["parts"] = json!(names);
            }
            v
        }).collect();
        Ok(json!({"asset": asset, "parts": parts, "set": "object.<id>.parts.<part or role> or vehicle.<name>.parts.<part or role>: a finish name, a colour, both, or null for the detected one"}))
    }

    /// A page of up to 128 asset names with `prefix`, and each plant's and planter's sizes.
    pub fn page(&self, prefix: &str, offset: usize) -> Value {
        let mut keys: Vec<&String> = self.models.keys().chain(self.plants.keys())
            .chain(self.imported.iter().map(|p| &p.asset))
            .chain(self.window_screens.iter().map(|p| &p.object))
            .filter(|k| k.starts_with(prefix)).collect();
        keys.sort_unstable();
        keys.dedup();
        let start = offset.min(keys.len());
        let end = (start + 128).min(keys.len());
        let mm = |v: f32| (f64::from(v) * 1000.).round() / 1000.;
        let mut details: serde_json::Map<String, Value> = keys[start..end]
            .iter()
            .filter_map(|k| self.plants.get(*k))
            .map(|p| {
                let mut d = json!({"label":p.label,"height_m":mm(p.height_m),"crown_m":p.crown_m.map(mm),
                    "far_picture":p.far_picture,"draw_distance_m":mm(p.draw_distance_m)});
                if let Some(soil) = p.soil_m {
                    d["soil_m"] = json!(mm(soil));
                }
                match p.soil_shape {
                    Some(SoilShape::Round(r)) => d["soil_radius_m"] = json!(mm(r)),
                    Some(SoilShape::Rect(half)) => d["soil_half_m"] = json!(half.map(mm)),
                    None => {}
                }
                if let Some(species) = &p.species {
                    // the species' shapes, and the range they span at scale 1
                    let shapes: Vec<&PlantModel> = self.plants.values().filter(|s| s.species.as_ref() == Some(species)).collect();
                    let span = |of: &dyn Fn(&PlantModel) -> f32| {
                        let (lo, hi) = shapes.iter().fold((f32::INFINITY, 0f32), |(lo, hi), s| (lo.min(of(s)), hi.max(of(s))));
                        [mm(lo), mm(hi)]
                    };
                    d["species"] = json!(species);
                    d["shapes"] = json!(shapes.iter().map(|s| &s.asset).collect::<Vec<_>>());
                    d["height_range_m"] = json!(span(&|s| s.height_m));
                    d["crown_range_m"] = json!(span(&|s| s.crown_m[0].max(s.crown_m[1])));
                }
                (p.asset.clone(), d)
            })
            .collect();
        for pane in self.window_screens.iter() {
            if keys[start..end].binary_search(&&pane.object).is_ok() {
                details.insert(pane.object.clone(), json!({
                    "scope": format!("object/{}", pane.object),
                    "setting": crate::window_screen::SETTING, "apply":"restart",
                    "spawnable":false, "installed":pane.row.is_some(),
                    "position_m":pane.center.to_array(), "outward":pane.normal.to_array(),
                    "size_m":pane.size, "glass_row":pane.glass, "screen_row":pane.row,
                    "unavailable":pane.unavailable,
                }));
            }
        }
        for key in &keys[start..end] {
            let plants = self.imported.iter().filter(|p| &p.asset == *key).map(|p| json!({
                "scope": format!("object/{}", p.object),
                "position_m": p.root.to_array(), "scene_rows": [p.rows.start, p.rows.end],
                "motion": p.status(), "vertex_uploads": p.writes(),
                "startup_exact_cutout_rows": p.selected(),
            })).collect::<Vec<_>>();
            if !plants.is_empty() {
                details.insert((*key).clone(), json!({
                    "placements": plants, "spawnable": false, "scope": format!("asset/{key}"),
                    "setting": plant_settings::PLACED_MOVES, "default": false,
                }));
            }
        }
        for key in &keys[start..end] {
            if key.starts_with("person/") && let Some(model) = self.models.get(*key) {
                details.insert((**key).clone(), json!({"model":model,
                    "live_pose":self.live_models.contains_key(model),
                    "strand_groom":self.live_models.get(model).copied().unwrap_or(false)}));
            }
        }
        let mut page = json!({"assets":&keys[start..end],"total":keys.len(),"next":(end<keys.len()).then_some(end)});
        if !details.is_empty() {
            page["details"] = Value::Object(details);
        }
        page
    }

    pub fn load(&mut self, lib: &Library) {
        if !self.models.is_empty() {
            return;
        }
        self.missing.clone_from(&lib.meta.missing);
        self.live_models = lib.meta.hero_models.iter().map(|m| {
            let groom = m.default_grooms.iter().any(|&id| lib.strand_grooms.get(id as usize)
                .is_some_and(|g| !g.strands.is_empty()));
            (m.model, groom)
        }).collect();
        self.part_names = car_parts::part_names();
        self.parts = choose::body_parts(lib).into_iter().map(|(name, p)| (format!("vehicle/{name}"), p)).collect();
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

/// Whether something solid is over each placed plant: a new place is asked at once, and the
/// known ones are asked again `Roofs::AGAIN` a turn, in the order they were last asked.
#[derive(Default)]
pub struct Roofs {
    /// By place: the answer, and the turn it was given or last wanted in.
    known: BTreeMap<[u32; 3], (bool, u64)>,
    order: VecDeque<[u32; 3]>,
    turn: u64,
    left: usize,
}

impl Roofs {
    const AGAIN: usize = 64;

    /// A new set of questions; places nothing asked about in the last turn are forgotten.
    pub fn turn(&mut self) {
        let last = self.turn;
        self.known.retain(|_, k| k.1 == last);
        self.order.retain(|p| self.known.contains_key(p));
        self.turn += 1;
        self.left = Self::AGAIN.min(self.order.len());
    }

    pub fn over(&mut self, p: [f32; 3], ask: impl Fn([f32; 3]) -> bool) -> bool {
        let key = p.map(f32::to_bits);
        // (the ones due are asked here, whichever place was wanted)
        while self.left > 0 {
            self.left -= 1;
            let Some(due) = self.order.pop_front() else { break };
            if let Some(k) = self.known.get_mut(&due) {
                k.0 = ask(due.map(f32::from_bits));
            }
            self.order.push_back(due);
        }
        let turn = self.turn;
        let order = &mut self.order;
        let k = self.known.entry(key).or_insert_with(|| {
            order.push_back(key);
            (ask(p), turn)
        });
        k.1 = turn;
        k.0
    }
}

impl Object {
    /// The panel's Scale: of the model, or of the height it was given.
    pub fn grow(&mut self, by: f32, catalog: &Catalog) {
        let model = catalog.plants.get(&self.asset).map(|p| p.height_m);
        match (&mut self.height_m, model) {
            (Some(h), Some(m)) => *h = (*h + by * m).clamp(m * SCALE.start(), m * SCALE.end()),
            _ => self.scale = (self.scale + by).clamp(*SCALE.start(), *SCALE.end()),
        }
    }

    /// The panel's step along an axis: on a planter a fifth of the usual, and never off its soil.
    pub fn nudge(&mut self, axis: usize, by: f32, scene: &Scene) {
        let Some(id) = &self.on else {
            self.position[axis] += by;
            return;
        };
        let holder = scene.objects.get(&format!("object.{id}"));
        let soil = holder.and_then(|h| Some((h, scene.catalog.plants.get(&h.asset)?)));
        let Some((shape, k)) = soil.and_then(|(h, p)| Some((p.soil_shape?, h.size(p)))) else { return };
        self.position[axis] += by * 0.2;
        self.position[1] = 0.;
        // (a hair inside, so the sum the check makes of it is not over the edge)
        const INSIDE: f32 = 0.999;
        let [x, _, z] = &mut self.position;
        match shape {
            SoilShape::Round(r) => {
                let fit = (r * k * INSIDE / x.hypot(*z).max(f32::MIN_POSITIVE)).min(1.);
                (*x, *z) = (*x * fit, *z * fit);
            }
            SoilShape::Rect([a, b]) => (*x, *z) = (x.clamp(-a * k * INSIDE, a * k * INSIDE), z.clamp(-b * k * INSIDE, b * k * INSIDE)),
        }
    }

    fn validate(&self, catalog: &Catalog) -> Result<()> {
        ensure!(!self.live_pose || self.asset.starts_with("person/"), "live_pose is for people");
        if is_prop(&self.asset) {
            return self.validate_prop(catalog);
        }
        ensure!(
            catalog.models.contains_key(&self.asset),
            "asset unavailable, check earth_assets"
        );
        ensure!(
            self.height_m.is_none() && self.on.is_none() && self.wind.is_none(),
            "height_m, on and wind belong to plant/ and planter/ assets"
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
        for (name, value) in &self.parts {
            let slot = catalog.slot(&self.asset, name)?;
            Choice::parse(slot, value).with_context(|| format!("parts.{name}"))?;
        }
        if let Some(name) = &self.finish {
            ensure!(self.asset.starts_with("vehicle/"), "finish is a vehicle's");
            paint::finish(name)?;
        }
        for name in &self.lamps {
            ensure!(self.asset.starts_with("vehicle/"), "lamps are a vehicle's");
            ensure!(LAMPS.iter().any(|(n, _)| n == name), "lamps are of {}", LAMPS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", "));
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

    fn validate_prop(&self, catalog: &Catalog) -> Result<()> {
        ensure!(
            !catalog.plants.is_empty(),
            "plants are not loaded (the props are still loading, or --no-props): retry after earth_status lists them"
        );
        let Some(plant) = catalog.plants.get(&self.asset) else {
            bail!("unknown plant asset {}, list them with earth_assets prefix plant/ or planter/", self.asset);
        };
        ensure!(
            self.position.iter().all(|n| n.abs() <= 100000.) && self.yaw.abs() <= 360.,
            "invalid position or yaw"
        );
        ensure!(
            self.color.eq_ignore_ascii_case("ffffff") && self.finish.is_none() && self.lamps.is_empty() && self.parts.is_empty() && self.clip.is_none() && self.phase.is_none(),
            "a plant or planter has no color, finish, lamps, parts, clip or phase"
        );
        match self.height_m {
            Some(h) => {
                ensure!(self.scale == 1., "give height_m or scale, not both");
                let (lo, hi) = (plant.height_m * SCALE.start(), plant.height_m * SCALE.end());
                ensure!(
                    (lo..=hi).contains(&h),
                    "height_m for {} must be {lo:.3} to {hi:.3} metres (its model stands {:.3} m)",
                    self.asset,
                    plant.height_m
                );
            }
            None => ensure!(SCALE.contains(&self.scale), "scale must be 0.1 to 10"),
        }
        ensure!(
            self.on.is_none() || self.asset.starts_with("plant/"),
            "only a plant/ asset can stand on a planter"
        );
        Ok(())
    }

    pub(super) fn plant_here<'a>(&'a self, s: &LiveRecords, object: Option<&'a str>, pos: [f32; 3]) -> Here<'a> {
        Here {
            object,
            asset: Some(&self.asset),
            ..plant_settings::ground(s, f64::from(pos[0]), f64::from(pos[2]))
        }
    }

    /// The model's scale: from `height_m` when it is given.
    fn size(&self, plant: &PlantModel) -> f32 {
        self.height_m.map_or(self.scale, |h| h / plant.height_m)
    }

    /// The agent's flags of a placed vehicle: it stands, its `lamps` lit. The turn signals blink
    /// and the warning lamps flash as the traffic's; a patrol car's are a police car's, any
    /// other body's a tow truck's.
    fn vehicle_flags(&self, time: f64) -> u32 {
        use eo_sim::output::{FLAG_STOPPED, KIND_POLICE, KIND_TOW_TRUCK};
        let lit = LAMPS.iter().filter(|(n, _)| self.lamps.iter().any(|l| l == n)).fold(FLAG_STOPPED, |f, (_, b)| f | b);
        let kind = if self.asset.starts_with("vehicle/patrol") { KIND_POLICE } else { KIND_TOW_TRUCK };
        let on = |hz: f64| (time * hz).rem_euclid(1.) < 0.5;
        eo_agents::feed::pack_vehicle_gpu_flags(lit, kind, on(eo_agents::feed::BLINK_HZ), on(eo_agents::feed::STROBE_HZ), None, false, 0)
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
            flags: if vehicle { self.vehicle_flags(time) } else { 0 },
            clip,
            clip_phase: phase,
            anim: phase,
            ..Default::default()
        };
        if let Some(p) = self.paint() {
            p.apply(&mut a);
        }
        if vehicle && !self.parts.is_empty() {
            let choices: car_parts::Choices = self.parts.iter().filter_map(|(name, value)| {
                let slot = catalog.part_names.get(&self.asset).and_then(|p| p.get(name)).copied().or_else(|| choose::role(name))?;
                Some((slot, Choice::parse(slot, value).ok()?))
            }).collect();
            if let Some(&c) = choices.get(&choose::PAINT) {
                car_parts::paint(&mut a, c);
            }
            let coat = (a.clip >> 24) as u8;
            let code = car_parts::looks().car(&choices, coat);
            a.clip = (a.clip & 0x00ff_ffff) | (code << 24);
        }
        // (`--bus-livery`) its colour is a colour: no paint scheme's number in its lowest bits
        if matches!(self.asset.as_str(), "vehicle/cityBus" | "vehicle/localCoupe") && eo_agents::bus_livery::chosen().is_some() {
            a.color = eo_agents::bus_livery::encode(a.color, 0);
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
    for spec in crate::flags::RUNTIME_SPECS {
        fields.insert(spec.name.into(), json!((spec.get)()));
    }
    fields
}

/// `vehicle.<name>.parts.<role>`: the body and the part.
fn body_part(key: &str) -> Option<(&str, &str)> {
    key.strip_prefix(vehicles::KEY)?.split_once(".parts.")
}

/// Apply any runtime-backed live flags (e.g., `npc_realism`) present in `patch`.
pub(super) fn apply_runtime_flags(patch: &Patch) -> bool {
    let mut changed = false;
    for (k, v) in patch {
        if let Some(i) = crate::flags::field_index(k)
            && let Some(spec) = crate::flags::runtime_spec_at(i)
            && let Some(on) = v.as_bool()
        {
            (spec.set)(on);
            changed = true;
        }
    }
    changed
}

/// A field that holds the edits of one record, merged value by value.
fn is_record(key: &str) -> bool {
    body_part(key).is_none() && [materials::KEY, vehicles::KEY, breakaway::KEY, settings::KEY].iter().any(|k| key.starts_with(k))
}

pub fn send(look: &mut LookGpu, patch: &Patch) {
    let _ = apply_runtime_flags(patch);
    let mut options = look.options;
    options.sky = look.sky.options();
    let mut changed = false;
    settings::send(patch);
    for (k, v) in patch {
        match k.as_str() {
            "slow_spots" => {
                if let Some(limit) = crate::perf_log::slow_value(v) {
                    crate::perf_log::set_slow(limit);
                }
                continue;
            }
            k if k.starts_with(materials::KEY) => {
                materials::send(k, v);
                continue;
            }
            k if body_part(k).is_some() => {
                let (body, part) = body_part(k).expect("matched");
                if let Some(slot) = choose::role(part) {
                    let choice = v.as_str().and_then(|v| Choice::parse(slot, v).ok());
                    car_parts::looks().set_body(body, slot, choice);
                }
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
                let Some(spec) = crate::flags::SPECS.get(i) else {
                    continue;
                };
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
    previous_writers: BTreeMap<String, u64>,
    after: Patch,
    undone: bool,
}

#[derive(Default)]
pub(super) struct Scene {
    pub values: Patch,
    // The game can tick before the first editor request initializes values.
    pub(super) startup_pause: bool,
    /// A planted area came, went or changed: the ground plants are to be told.
    pub plantings_dirty: bool,
    pub objects: BTreeMap<String, Object>,
    /// Status of requested poses on the last presented frame.
    pub placed_poses: Value,
    pub lights: BTreeMap<String, Light>,
    pub light_limit: usize,
    pub lights_dirty: bool,
    pub version: u64,
    pub(super) edit_revision: u64,
    pub(super) settings_revision: u64,
    pub launch: String,
    pub catalog: Catalog,
    pub events: VecDeque<Value>,
    /// Visible user changes outlive automatic clock events in the RPC journal.
    pub(super) recent: VecDeque<Value>,
    versions: BTreeMap<String, u64>,
    // Versions advance on every write. Undo restores the previous field owner.
    writers: BTreeMap<String, u64>,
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
            self.values.insert("slow_spots".into(), crate::perf_log::slow_ms().map_or(json!(false), |ms| json!(ms)));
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

    /// Associate accepted edits with the first presented frame that used their
    /// scene state. A second writer may replace some fields before this point.
    pub(super) fn presented(&mut self, frame: u64) {
        let mut count = 0;
        for event in self.events.iter_mut().rev() {
            if event.get("presented_frame").is_some() { break; }
            let id = event["id"].as_u64();
            let replaced: Vec<String> = event["fields"].as_array().into_iter().flatten()
                .filter_map(Value::as_str)
                .filter(|k| self.versions.get(*k).copied() != id)
                .map(str::to_owned).collect();
            if replaced.len() < event["fields"].as_array().map_or(0, Vec::len) {
                event["presented_frame"] = json!(frame);
            } else {
                event["presented_frame"] = Value::Null;
            }
            if !replaced.is_empty() { event["superseded"] = json!(replaced); }
            count += 1;
        }
        for event in self.events.iter().rev().take(count).rev() {
            if event["fields"].as_array().is_some_and(|fields| fields.len() == 1 &&
                (fields[0] == "panel" || (event["kind"] == "external" && fields[0] == "hour"))) {
                continue;
            }
            self.recent.push_front(event.clone());
            self.recent.truncate(64);
        }
    }

    /// A file operation or a physics request does not commit a scene patch.
    /// Keep its receipt separate from the undo journal and presented frames.
    pub(super) fn operation(&mut self, actor: &str, status: &str, change: String) {
        self.recent.push_front(json!({
            "id": self.version, "actor": actor, "kind": "command",
            "operation": status, "changes": [change]
        }));
        self.recent.truncate(64);
    }

    fn record(&mut self, actor: &str, patch: &Patch, kind: &str) {
        let mut changes = Vec::with_capacity(patch.len());
        let mut change_keys = Vec::with_capacity(patch.len());
        for (key, next) in patch {
            let previous = self.values.get(key).unwrap_or(&Value::Null);
            let compact = |v: &Value| {
                if v.is_null() { return "inherit".to_owned(); }
                let value = v.to_string();
                if value.chars().count() <= 60 { return value; }
                format!("{}…", value.chars().take(59).collect::<String>())
            };
            let start = changes.len();
            if next.is_object() || previous.is_object() {
                let names = next.as_object().into_iter().flat_map(|v| v.keys())
                    .chain(previous.as_object().into_iter().flat_map(|v| v.keys()))
                    .filter(|name| previous.get(*name) != next.get(*name))
                    .collect::<std::collections::BTreeSet<_>>();
                for name in names.iter().take(16) {
                    changes.push(format!("{key} / {name}  {} → {}", compact(&previous[*name]), compact(&next[*name])));
                }
                if names.len() > 16 {
                    changes.push(format!("{key} / {} more properties changed", names.len() - 16));
                }
            }
            if start == changes.len() {
                changes.push(format!("{key}  {} → {}", compact(previous), compact(next)));
            }
            change_keys.resize(changes.len(), key);
        }
        self.version += 1;
        // Advancing the world clock alone does not change the player's selection.
        if !(kind == "external" && patch.len() == 1 && patch.contains_key("hour")) {
            self.edit_revision = self.version;
        }
        for (k, v) in patch {
            self.versions.insert(k.clone(), self.version);
            self.writers.insert(k.clone(), self.version);
            // A moved planter can change the place inherited by all of its plants.
            if k.starts_with(settings::KEY) || k.starts_with(materials::KEY) || k.starts_with("object.") {
                self.settings_revision = self.version;
            }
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
            if k.starts_with(PLANTING) {
                self.plantings_dirty = true;
            }
            if (is_record(k) || k.starts_with(PLANTING) || body_part(k).is_some()) && v.is_null() {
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
        self.events.push_back(json!({"id":self.version,"actor":actor,"kind":kind,"changes":changes,"change_keys":change_keys,"fields":patch.keys().collect::<Vec<_>>() }));
        if self.events.len() > HISTORY {
            self.floor = self.events.pop_front().unwrap()["id"].as_u64().unwrap();
            self.versions.retain(|_, v| *v > self.floor);
            self.writers.retain(|key, _| self.versions.contains_key(key));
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
                "slow_spots" => crate::perf_log::slow_value(v).is_some(),
                "master" | "music" => v.as_f64().is_some_and(|n| (0.0..=1.).contains(&n)),
                "panel" => v.is_null() || PAGES.iter().any(|(name, _)| *name == v),
                key if crate::flags::is_live(key) => v.is_boolean(),
                key if key.starts_with(materials::KEY) => {
                    materials::check(key, v)?;
                    true
                }
                key if body_part(key).is_some() => {
                    let (body, part) = body_part(key).expect("matched");
                    let slot = self.catalog.slot(&format!("vehicle/{body}"), part)?;
                    if !v.is_null() {
                        Choice::parse(slot, v.as_str().context("a finish name, a colour or both")?).with_context(|| key.to_owned())?;
                    }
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
                key if key.starts_with(PLANTING) => {
                    let id = &key[PLANTING.len()..];
                    ensure!(
                        (1..=48).contains(&id.len()) && id.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c)),
                        "invalid planting id"
                    );
                    if v.is_null() {
                        ensure!(self.values.contains_key(key), "unknown planting");
                    } else {
                        ensure!(self.catalog.planted_areas, "{key}: this run draws no planted areas, start it with --planted-areas");
                        ground::areas::check(std::slice::from_ref(&planting(key, v)?))?;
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
                        ensure!(
                            obj.on.is_some() || v.get("position").is_some(),
                            "{key} needs a position (or a planter to stand on, with on)"
                        );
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
        let plantings: std::collections::BTreeSet<&String> = self.values.keys().chain(patch.keys()).filter(|k| k.starts_with(PLANTING) && patch.get(*k).is_none_or(|v| !v.is_null())).collect();
        ensure!(plantings.len() <= MAX_PLANTINGS, "at most {MAX_PLANTINGS} planted areas");
        self.check_planters(patch)?;
        ensure!(count <= MAX_INSTANCES, "scene is full");
        ensure!(
            lights <= self.light_limit,
            "live point light capacity exceeded"
        );
        Ok(())
    }

    /// The `on` relations as the patch would leave them: each names a planter in the
    /// scene, and the plant stands inside it.
    fn check_planters(&self, patch: &Patch) -> Result<()> {
        if !patch.keys().any(|k| k.starts_with("object.")) {
            return Ok(());
        }
        let mut after = self.objects.clone();
        for (key, v) in patch.iter().filter(|(k, _)| k.starts_with("object.")) {
            if v.is_null() {
                after.remove(key);
            } else {
                after.insert(key.clone(), serde_json::from_value(v.clone())?);
            }
        }
        for (key, obj) in &after {
            let Some(id) = &obj.on else { continue };
            let Some(holder) = after.get(&format!("object.{id}")) else {
                bail!("{key} stands on {id}, which is not in the scene (move or remove it in the same change)");
            };
            let Some(planter) = self.catalog.plants.get(&holder.asset).filter(|p| p.soil_m.is_some()) else {
                bail!("{key} stands on {id}, which is not a planter/ object");
            };
            let k = holder.size(planter);
            let [x, y, z] = obj.position;
            let (on_soil, bounds) = match planter.soil_shape {
                Some(SoilShape::Round(r)) => (x.hypot(z) <= r * k, format!("within {:.3} m of it", r * k)),
                Some(SoilShape::Rect([a, b])) => (x.abs() <= a * k && z.abs() <= b * k, format!("within x {:.3} and z {:.3} m", a * k, b * k)),
                None => (false, "of a planter with soil".to_owned()),
            };
            ensure!(y == 0. && on_soil, "{key}: on a planter, position is [x, 0, z] from its soil centre, {bounds}");
        }
        Ok(())
    }

    /// The planted areas as they stand.
    pub fn plantings(&self) -> Vec<Planting> {
        self.values
            .iter()
            .filter(|(k, _)| k.starts_with(PLANTING))
            .filter_map(|(k, v)| planting(k, v).inspect_err(|e| eprintln!("live editor: {e:#}")).ok())
            .collect()
    }

    /// The plants and planters to draw, under the plant settings now set.
    pub fn placements(&self, roofed: impl FnMut([f32; 3]) -> bool) -> Vec<Placement> {
        // (with nothing set no lock is taken and every plant is its own)
        if eo_assets::material_live::scoped_revision() == 0 {
            return self.placements_under(None, roofed);
        }
        plant_settings::with_settings(|s| self.placements_under(Some(s), roofed)).unwrap_or_default()
    }

    /// World position used by both the placement and its scoped controls.
    pub(super) fn plant_position(&self, obj: &Object) -> Option<[f32; 3]> {
        let Some(id) = &obj.on else { return Some(obj.position) };
        let holder = self.objects.get(&format!("object.{id}")).filter(|h| !h.hidden)?;
        let planter = self.catalog.plants.get(&holder.asset)?;
        let soil = planter.soil_m? * holder.size(planter);
        let turn = glam::Quat::from_rotation_y(holder.yaw.to_radians());
        let off = turn * glam::Vec3::new(obj.position[0], 0., obj.position[2]);
        Some([holder.position[0] + off.x, holder.position[1] + soil, holder.position[2] + off.z])
    }

    /// [`placements`](Self::placements) under `settings`. `roofed` answers whether something solid
    /// is over a point, for the objects whose `wind` nothing sets.
    pub(super) fn placements_under(&self, settings: Option<&LiveRecords>, mut roofed: impl FnMut([f32; 3]) -> bool) -> Vec<Placement> {
        self.objects
            .iter()
            .filter(|(_, obj)| !obj.hidden && is_prop(&obj.asset))
            .filter_map(|(key, obj)| {
                // (a saved asset this launch's library does not hold is left out, not drawn wrong)
                let plant = self.catalog.plants.get(&obj.asset)?;
                let pos = self.plant_position(obj)?;
                let mut size = obj.size(plant);
                let mut moves = obj.wind;
                // (`plant/placed.*`: plants only, a planter keeps its size)
                if let Some(s) = settings.filter(|_| obj.asset.starts_with("plant/")) {
                    let here = obj.plant_here(s, key.strip_prefix("object."), pos);
                    let (scale, set) = plant_settings::placed(s, &here);
                    if scale != 1.0 {
                        size = (size * scale).clamp(*SCALE.start(), *SCALE.end());
                    }
                    moves = moves.or(set);
                }
                let sheltered = !moves.unwrap_or_else(|| !roofed(pos));
                Some(Placement::of(plant, pos, obj.yaw.to_radians(), size, sheltered))
            })
            .collect()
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
                    crate::flags::live_name(i).unwrap().to_owned(),
                    json!(target),
                );
                continue;
            }
            // one part of a placed car: its object with that part changed
            if let Some((id, part)) = key.strip_prefix("object.").and_then(|k| k.split_once(".parts.")) {
                let object = format!("object.{id}");
                let mut o = resolved.get(&object).or_else(|| self.values.get(&object)).filter(|o| o.is_object()).cloned()
                    .with_context(|| format!("{key}: there is no {object}"))?;
                let asset = o["asset"].as_str().unwrap_or_default().to_owned();
                let role = SLOTS[self.catalog.slot(&asset, part)?].0;
                let mut parts = o["parts"].as_object().cloned().unwrap_or_default();
                if value.is_null() {
                    parts.remove(role);
                } else {
                    parts.insert(role.to_owned(), value.clone());
                }
                if parts.is_empty() {
                    o.as_object_mut().expect("an object").remove("parts");
                } else {
                    o["parts"] = Value::Object(parts);
                }
                resolved.insert(object, o);
                continue;
            }
            // one part of every car of a body: the role by its own name
            if let Some((body, part)) = body_part(key) {
                let role = SLOTS[self.catalog.slot(&format!("vehicle/{body}"), part)?].0;
                resolved.insert(format!("{}{body}.parts.{role}", vehicles::KEY), value.clone());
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
        let previous_writers = patch.keys().map(|k| {
            (k.clone(), self.writers.get(k).copied().unwrap_or_default())
        }).collect();
        self.record(actor, &patch, "edit");
        self.history.push_back(Change {
            id: self.version,
            actor: actor.to_owned(),
            before,
            previous_writers,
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
            let owner = if redo { change.previous_writers[k] } else { id };
            ensure!(
                self.writers.get(k).copied().unwrap_or_default() == owner
                    && self.values.get(k).unwrap_or(&Value::Null) == v,
                "conflict on {k}, value has since changed"
            );
        }
        let owners = change.previous_writers.clone();
        let patch = patch.clone();
        self.history.iter_mut().find(|h| h.id == id).unwrap().undone = !redo;
        self.record(actor, &patch, if redo { "redo" } else { "undo" });
        for (key, previous) in owners {
            self.writers.insert(key, if redo { id } else { previous });
        }
        Ok(patch)
    }
}
