//! The drawer consumes navigation keys only. Movement and the existing
//! controller keep running while the player edits a scene.
use super::*;
use eo_agents::automotive::{SLOTS, choose::{self, Choice}};
use eo_ui::photo::{PhotoPanel, PhotoRow};
use winit::keyboard::KeyCode;

const GROUPS: &[&str] = &["vehicle/", "person/", "creature/", "prop/", "plant/", "planter/", ""];

/// The scoped settings of the player's own car.
const MY_CAR: &str = "at.object/car/player";

fn my_car(row: &str) -> &'static str {
    if row == "Dirt" { "car/wear.dirt" } else { "car/wear.age" }
}

pub(super) const PAGES: &[(&str, &[&str])] = &[
    ("Create", &["Library", "Asset", "Distance", "Spawn", "Car file", "Import car"]),
    (
        "Point lights",
        &[
            "Place light",
            "Light",
            "East",
            "Height",
            "South",
            "Candela",
            "Kelvin",
            "Range",
            "Delete light",
        ],
    ),
    (
        "Objects",
        &[
            "Select",
            "X",
            "Y",
            "Z",
            "Yaw",
            "Scale",
            "Paint",
            "Finish",
            "Hidden",
            "Duplicate",
            "Make drivable",
            "Remove",
        ],
    ),
    ("My car", &["Dirt", "Wear", "Repair my car", "Repair all cars"]),
    (
        "Environment",
        &[
            "hour",
            "weather",
            "clouds",
            "cloud_shadows",
            "fog",
            "moon_stars",
        ],
    ),
    (
        "Lighting",
        &[
            "lights",
            "shafts",
            "sprites",
            "night_shaping",
            "lamp_bounce",
            "lit_rooms",
            "vehicle_signal_lights",
        ],
    ),
    (
        "Weather",
        &["wet", "rain", "wet_surfaces", "weather_fx", "marine_fog"],
    ),
    (
        "Effects",
        &[
            "ssr",
            "taa",
            "bloom",
            "adaptation",
            "contact",
            "lamp_streaks",
            "god_rays",
            "room_depth",
        ],
    ),
    (
        "Flags",
        &["Prefix", "Turn all on", "Turn all off", "Toggle all"],
    ),
    ("Camera", &["fov", "Reset lens"]),
    ("Animation", &["Select", "Clip", "Phase", "Play clip"]),
    ("Audio", &["master", "music"]),
    ("Simulation", &["paused"]),
    (
        "Performance",
        &[
            "Frame",
            "Wall ms",
            "CPU ms",
            "Present ms",
            "GPU ms",
            "GPU frame",
        ],
    ),
    ("GPU passes", &[]),
    ("Sessions", &[]),
    ("History", &["Undo", "Redo"]),
    ("Logs", &[]),
    ("Technology", &[]),
    ("Properties", &["Scope", "Record", "Property", "Channel", "Value", "Inherit"]),
    ("Tasks", &[]),
    ("Activity", &[]),
    ("Errors", &[]),
];

#[derive(Clone, Copy, Debug)]
pub(super) enum PointerAction {
    Row { page: usize, index: usize, side: i8 },
    Nav(i8),
    Tab(usize),
    Wheel(i8),
}

#[derive(Default)]
pub(super) struct Drawer {
    pub row: usize,
    pub asset: usize,
    pub category: usize,
    pub object: usize,
    pub light: usize,
    pub distance: i32,
    pub prefix: usize,
    pub message: Option<String>,
    pub keys: VecDeque<KeyCode>,
    pub pointer: VecDeque<PointerAction>,
    /// The `.glb` chosen for "Import car".
    pub car_file: Option<std::path::PathBuf>,
}

/// The rows the Objects page adds for the selected car's parts: `part:<slot>`.
const PART: &str = "part:";

/// The roles of a placed car that the panel lists.
fn part_slots(catalog: &editor::Catalog, obj: &editor::Object) -> Vec<usize> {
    catalog.parts.get(&obj.asset).map(|p| p.keys().copied().collect()).unwrap_or_default()
}

/// A part's row: its name, and what it is now.
pub(super) fn part_row(catalog: &editor::Catalog, obj: &editor::Object, slot: usize) -> (String, String) {
    let role = SLOTS[slot].0;
    let value = match obj.parts.get(role) {
        Some(chosen) => match Choice::parse(slot, chosen).ok().and_then(|c| c.finish).and_then(eo_agents::automotive::find) {
            Some(f) => format!("{}: {chosen}", choose::group(f)),
            None => chosen.clone(),
        },
        None => catalog.parts.get(&obj.asset).and_then(|p| p.get(&slot)).map_or_else(|| "-".into(), |f| format!("{f} (detected)")),
    };
    (role.trim_start_matches("Vehicle").to_owned(), value)
}

/// The choice one step left or right of the part's: the finishes by group, then the detected one.
pub(super) fn next_finish(obj: &editor::Object, slot: usize, diff: i32) -> Value {
    let all = choose::finishes(slot);
    let now = obj.parts.get(SLOTS[slot].0).and_then(|c| Choice::parse(slot, c).ok()).and_then(|c| c.finish);
    let at = now.and_then(|n| all.iter().position(|p| p.name == n)).map_or(0, |i| i + 1);
    cycle(at, all.len() + 1, diff).checked_sub(1).map_or(Value::Null, |i| json!(all[i].name))
}

impl Drawer {
    fn assets<'a>(&self, scene: &'a Scene) -> impl Iterator<Item = &'a String> {
        let prefix = GROUPS[self.category];
        scene
            .catalog
            .models
            .keys()
            .chain(scene.catalog.plants.keys())
            .filter(move |s| s.starts_with(prefix))
    }
    pub fn key(&mut self, visible: bool, key: KeyCode, repeat: bool) -> bool {
        use KeyCode::*;
        if key != F2
            && (!visible
                || !matches!(
                    key,
                    Escape
                        | PageUp
                        | PageDown
                        | Tab
                        | ArrowUp
                        | ArrowDown
                        | ArrowLeft
                        | ArrowRight
                        | Enter
                        | Backspace
                ))
        {
            return false;
        }
        if self.keys.len() < 16
            && (!repeat || matches!(key, ArrowUp | ArrowDown | ArrowLeft | ArrowRight))
        {
            self.keys.push_back(key);
        }
        true
    }
    pub fn page(&self, scene: &Scene) -> Option<usize> {
        PAGES
            .iter()
            .position(|(n, _)| *n == scene.values.get("panel").unwrap_or(&Value::Null))
    }
    fn flag_prefix(&self) -> String {
        if self.prefix == 0 {
            return String::new();
        }
        crate::flags::prefixes()
            .get(self.prefix - 1)
            .copied()
            .unwrap_or("")
            .to_owned()
    }
    fn flag_prefix_label(&self) -> String {
        let p = self.flag_prefix();
        if p.is_empty() { "All".into() } else { p }
    }
}

fn cycle(i: usize, n: usize, diff: i32) -> usize {
    (i as i32 + diff).rem_euclid(n.max(1) as i32) as usize
}

fn is_button(target: &str) -> bool {
    matches!(
        target,
        "Place light"
            | "Delete light"
            | "Spawn"
            | "Duplicate"
            | "Remove"
            | "Make drivable"
            | "Undo"
            | "Redo"
            | "Inherit"
            | "Reset lens"
            | "Play clip"
            | "Turn all on"
            | "Import car"
            | "Turn all off"
            | "Toggle all"
    )
}

impl Session {
    /// The rows of page `idx`: the static rows, plus for the Flags page every
    /// live flag matching the selected prefix (all of them by default).
    fn page_len(&self, idx: usize) -> usize {
        let base = PAGES[idx].1.len();
        if PAGES[idx].0 == "Flags" {
            base + crate::flags::matching(&self.drawer.flag_prefix()).len()
        } else if PAGES[idx].0 == "Objects" {
            base + self.selected().map_or(0, |(_, o)| part_slots(&self.scene.catalog, o).len())
        } else {
            base
        }
    }

    fn field_at(&self, idx: usize, row: usize) -> Option<String> {
        let base = PAGES[idx].1;
        if let Some(f) = base.get(row) {
            return Some((*f).to_owned());
        }
        if PAGES[idx].0 == "Flags" {
            let i = *crate::flags::matching(&self.drawer.flag_prefix()).get(row - base.len())?;
            return crate::flags::live_name(i).map(str::to_owned);
        }
        if PAGES[idx].0 == "Objects" {
            let slot = *part_slots(&self.scene.catalog, self.selected()?.1).get(row - base.len())?;
            return Some(format!("{PART}{slot}"));
        }
        None
    }

    pub(in crate::play) fn pointer_click(&mut self, pos: [f32; 2], vp: [u32; 2]) -> bool {
        let Some(panel) = self.panel() else { return false };
        let viewport = eo_ui::theme::Viewport {
            w: vp[0] as f32,
            h: vp[1] as f32,
        };
        match eo_ui::photo::hit_test(&panel, viewport, pos) {
            None => false,
            Some(eo_ui::photo::PanelHit::Row { index, side }) => {
                self.drawer.pointer.push_back(PointerAction::Row { page: panel.tab, index, side });
                true
            }
            Some(eo_ui::photo::PanelHit::Nav(d)) => {
                self.drawer.pointer.push_back(PointerAction::Nav(d));
                true
            }
            Some(eo_ui::photo::PanelHit::Tab(i)) => {
                self.drawer.pointer.push_back(PointerAction::Tab(i));
                true
            }
            Some(eo_ui::photo::PanelHit::Blank) => true,
        }
    }

    pub(in crate::play) fn pointer_wheel(&mut self, pos: [f32; 2], vp: [u32; 2], steps: f64) -> bool {
        let Some(panel) = self.panel() else { return false };
        let viewport = eo_ui::theme::Viewport {
            w: vp[0] as f32,
            h: vp[1] as f32,
        };
        if eo_ui::photo::hit_test(&panel, viewport, pos).is_none() {
            return false;
        }
        let dir = if steps < 0.0 {
            1
        } else if steps > 0.0 {
            -1
        } else {
            0
        };
        if dir != 0 {
            self.drawer.pointer.push_back(PointerAction::Wheel(dir));
        }
        true
    }

    pub(super) fn pointer_actions(&mut self, look: &mut LookGpu, position: [f32; 3]) {
        while let Some(action) = self.drawer.pointer.pop_front() {
            self.drawer.message = None;
            let res = match action {
                PointerAction::Tab(i) => {
                    if i >= PAGES.len() || self.drawer.page(&self.scene) == Some(i) { continue; }
                    let patch = Patch::from([("panel".into(), json!(PAGES[i].0))]);
                    self.scene.apply("player.ui", &self.scene.revision(), &patch)
                        .map(|_| self.drawer.row = 0)
                }
                PointerAction::Nav(d) => self.navigate(
                    if d < 0 { KeyCode::PageUp } else { KeyCode::PageDown },
                    look,
                    position,
                ),
                PointerAction::Wheel(d) => {
                    let key = if d < 0 { KeyCode::ArrowUp } else { KeyCode::ArrowDown };
                    let mut res = Ok(());
                    for _ in 0..d.unsigned_abs() {
                        res = self.navigate(key, look, position);
                        if res.is_err() {
                            break;
                        }
                    }
                    res
                }
                PointerAction::Row { page, index, side } => {
                    if self.drawer.page(&self.scene) != Some(page) { continue; }
                    if index >= self.page_len(page) {
                        if index < self.rows(page).len() { self.drawer.row = index; }
                        continue;
                    }
                    self.drawer.row = index;
                    let target = self.field_at(page, index).unwrap_or_default();
                    let key = if is_button(&target) {
                        KeyCode::Enter
                    } else if side < 0 {
                        KeyCode::ArrowLeft
                    } else {
                        KeyCode::ArrowRight
                    };
                    self.navigate(key, look, position)
                }
            };
            if let Err(e) = res {
                self.diagnostics.rejection("player", self.frame, &e.to_string());
                self.drawer.message = Some(e.to_string());
            }
        }
    }

    fn selected(&self) -> Option<(&String, &editor::Object)> {
        self.scene.objects.iter().nth(
            self.drawer
                .object
                .min(self.scene.objects.len().saturating_sub(1)),
        )
    }

    fn selected_light(&self) -> Option<(&String, &editor::Light)> {
        self.scene.lights.iter().nth(
            self.drawer
                .light
                .min(self.scene.lights.len().saturating_sub(1)),
        )
    }

    pub(in crate::play) fn key(&mut self, key: KeyCode, repeat: bool) -> bool {
        if key == KeyCode::Escape && !repeat && self.previews.as_mut().is_some_and(|p| p.hide()) {
            return true;
        }
        self.drawer
            .key(self.drawer.page(&self.scene).is_some(), key, repeat)
    }

    pub(super) fn navigate(
        &mut self,
        key: KeyCode,
        look: &mut LookGpu,
        position: [f32; 3],
    ) -> Result<()> {
        use KeyCode::*;
        let page = self.drawer.page(&self.scene);
        let idx = page.unwrap_or_default();
        let diff = if matches!(key, PageUp | ArrowLeft | ArrowUp) {
            -1
        } else {
            1
        };
        let s = &self.scene;
        let d = &self.drawer;
        let target = self.field_at(idx, d.row).unwrap_or_default();
        let target = target.as_str();
        let rev = s.revision();
        let (field, v) = match key {
            Escape | F2 if page.is_some() => ("panel".into(), Value::Null),
            F2 => ("panel".into(), json!(PAGES[0].0)),
            PageUp | PageDown | Tab => (
                "panel".into(),
                json!(PAGES[cycle(idx, PAGES.len(), diff)].0),
            ),
            ArrowUp | ArrowDown => {
                let count = self.rows(idx).len();
                self.drawer.row = cycle(self.drawer.row, count, diff);
                return Ok(());
            }
            _ if !self.enabled => bail!("Read-only session. Editing is unavailable."),
            _ if key == Backspace || target == "Undo" || target == "Redo" => {
                let patch = self.scene.revert(
                    "player",
                    &rev,
                    key != Backspace && target == "Redo",
                    None,
                )?;
                editor::send(look, &patch);
                return Ok(());
            }
            _ if PAGES[idx].0 == "Properties" => {
                let Some(edit) = self.properties.edit(s, target, diff)? else { return Ok(()) };
                edit
            }
            _ => match target {
                part if part.starts_with(PART) => {
                    let slot: usize = part[PART.len()..].parse()?;
                    let (id, obj) = self.selected().context("Select a car first")?;
                    (format!("{id}.parts.{}", SLOTS[slot].0), next_finish(obj, slot, diff))
                }
                "Car file" => {
                    let files = import::inbox();
                    let at = d.car_file.as_ref().and_then(|f| files.iter().position(|x| x == f));
                    let next = at.map_or(0, |i| cycle(i, files.len(), diff));
                    self.drawer.car_file = files.get(next).cloned();
                    ensure!(!files.is_empty(), "Put a .glb in external/vehicle-import/inbox");
                    return Ok(());
                }
                "Import car" => {
                    ensure!(key == Enter, "Enter imports the car file");
                    let file = d.car_file.clone().context("Choose a car file first")?;
                    let ask = import::Ask { name: import::name_of(&file), files: vec![file], ..Default::default() };
                    self.imports.start(ask)?;
                    self.drawer.message = None;
                    return Ok(());
                }
                "Place light" => {
                    let [x, y, z] = position;
                    (
                        format!("light.local-{}", s.version + 1),
                        json!({"position":[x,y+2.,z],"candela":450.,"kelvin":3200.,"range":12.}),
                    )
                }
                "Light" => {
                    self.drawer.light = cycle(d.light, s.lights.len(), diff);
                    return Ok(());
                }
                "East" | "Height" | "South" | "Candela" | "Kelvin" | "Range" | "Delete light" => {
                    let (name, light) = self.selected_light().context("Place a light first")?;
                    let mut light = light.clone();
                    let step = diff as f64;
                    match target {
                        "East" => light.position[0] += step * 0.25,
                        "Height" => light.position[1] += step * 0.25,
                        "South" => light.position[2] += step * 0.25,
                        "Candela" => {
                            light.candela = (light.candela + step * 50.).clamp(0., 100000.)
                        }
                        "Kelvin" => {
                            light.kelvin = (light.kelvin + step * 200.).clamp(2000., 12000.)
                        }
                        "Range" => light.range = (light.range + step * 0.5).clamp(0.5, 100.),
                        _ => ensure!(key == Enter, "Enter to delete"),
                    }
                    (
                        name.clone(),
                        if target == "Delete light" {
                            Value::Null
                        } else {
                            json!(light)
                        },
                    )
                }
                "Make drivable" => {
                    ensure!(key == Enter, "Enter transfers the vehicle to play");
                    let id = self.selected().context("Select a vehicle first")?.0.clone();
                    return self.activate("player", &rev, &id);
                }
                "Repair my car" | "Repair all cars" => {
                    ensure!(key == Enter, "Enter repairs");
                    self.cars.repair(&json!(if target == "Repair my car" { "player" } else { "all" }), false)?;
                    return Ok(());
                }
                "Dirt" | "Wear" => {
                    let setting = my_car(target);
                    let now = s.values.get(MY_CAR).and_then(|v| v[setting].as_f64()).unwrap_or(1.0);
                    (MY_CAR.to_owned(), json!({setting: (now + 0.25 * diff as f64).clamp(0.0, 3.0)}))
                }
                "Prefix" => {
                    let n = crate::flags::prefixes().len() + 1;
                    self.drawer.prefix = cycle(d.prefix, n, diff);
                    return Ok(());
                }
                "Turn all on" | "Turn all off" | "Toggle all" => {
                    ensure!(key == Enter, "Enter applies the flag controller");
                    let action = match target {
                        "Turn all on" => crate::flags::Action::On,
                        "Turn all off" => crate::flags::Action::Off,
                        _ => crate::flags::Action::Toggle,
                    };
                    let prefix = d.flag_prefix();
                    let mut patch = Patch::new();
                    for (field, value) in crate::flags::action_fields(&s.values, action, &prefix)? {
                        patch.insert(field, json!(value));
                    }
                    let patch = self.scene.apply("player", &rev, &patch)?;
                    editor::send(look, &patch);
                    return Ok(());
                }
                "Library" => {
                    self.drawer.category = cycle(d.category, GROUPS.len(), diff);
                    self.drawer.asset = 0;
                    return Ok(());
                }
                "Asset" => {
                    self.drawer.asset = cycle(d.asset, d.assets(s).count(), diff);
                    return Ok(());
                }
                "Distance" => {
                    self.drawer.distance = (d.distance + diff).clamp(2, 80);
                    return Ok(());
                }
                "Spawn" => {
                    let asset = d
                        .assets(s)
                        .nth(d.asset)
                        .context("No loaded assets in this group")?;
                    (
                        format!("object.local-{}", s.version + 1),
                        json!({"asset":asset,"position":position}),
                    )
                }
                "Select" => {
                    self.drawer.object = cycle(d.object, s.objects.len(), diff);
                    return Ok(());
                }
                "master" | "music" => (
                    target.into(),
                    json!((s.values[target].as_f64().unwrap() + diff as f64 * 0.05).clamp(0., 1.)),
                ),
                "paused" => (
                    "paused".into(),
                    json!(!s.values["paused"].as_bool().unwrap()),
                ),
                "X" | "Y" | "Z" | "Yaw" | "Scale" | "Paint" | "Finish" | "Hidden" | "Clip" | "Phase"
                | "Play clip" | "Duplicate" | "Remove" => {
                    let (id, obj) = self.selected().context("Create an object first")?;
                    let mut o = obj.clone();
                    let mut id = id.clone();
                    match target {
                        "X" => o.nudge(0, diff as f32 * 0.25, s),
                        "Hidden" => o.hidden = !o.hidden,
                        "Clip" => {
                            let clips = editor::CLIPS;
                            let i = clips
                                .iter()
                                .position(|c| *c == o.clip.as_deref().unwrap_or("idle"))
                                .unwrap_or(1);
                            o.clip = Some(clips[cycle(i, clips.len(), diff)].to_owned());
                        }
                        "Phase" => {
                            o.phase =
                                Some((o.phase.unwrap_or(0.) + diff as f32 * 0.05).clamp(0., 1.))
                        }
                        "Play clip" => o.phase = None,
                        "Y" => o.nudge(1, diff as f32 * 0.1, s),
                        "Z" => o.nudge(2, diff as f32 * 0.25, s),
                        "Yaw" => o.yaw = (o.yaw + diff as f32 * 5.).rem_euclid(360.),
                        "Scale" => o.grow(diff as f32 * 0.1, &s.catalog),
                        "Paint" => {
                            let colors =
                                ["ffffff", "205087", "992f21", "ecc66a", "263443", "508666"];
                            let i = colors.iter().position(|c| *c == o.color).unwrap_or(0);
                            o.color = colors[cycle(i, colors.len(), diff)].into();
                        }
                        "Finish" => {
                            ensure!(o.asset.starts_with("vehicle/"), "Only a vehicle has a finish");
                            let names = paint::finish_names();
                            let i = o.finish.as_ref().and_then(|f| names.iter().position(|n| n == f)).map_or(0, |i| i + 1);
                            o.finish = cycle(i, names.len() + 1, diff).checked_sub(1).map(|i| names[i].clone());
                        }
                        "Duplicate" => {
                            id = format!("object.local-{}", s.version + 1);
                            // (a potted one 5 cm along, in the same pot)
                            o.nudge(0, if o.on.is_some() { 0.25 } else { 2. }, s);
                        }
                        _ => {}
                    }
                    (
                        id,
                        if target == "Remove" {
                            Value::Null
                        } else {
                            json!(o)
                        },
                    )
                }
                "hour" => (
                    "hour".into(),
                    json!((s.values["hour"].as_f64().unwrap() + diff as f64 * 0.5).rem_euclid(24.)),
                ),
                "weather" => {
                    let i = WEATHER_CYCLE
                        .iter()
                        .position(|w| weather_label(*w) == &s.values["weather"])
                        .unwrap_or(0);
                    (
                        "weather".into(),
                        json!(weather_label(
                            WEATHER_CYCLE[cycle(i, WEATHER_CYCLE.len(), diff)]
                        )),
                    )
                }
                "fov" => (
                    "fov".into(),
                    json!(
                        (s.values["fov"].as_f64().unwrap_or(60.) + diff as f64 * 2.)
                            .clamp(25., 110.)
                    ),
                ),
                "Reset lens" => ("fov".into(), Value::Null),
                f if crate::flags::is_live(f) => {
                    (f.to_owned(), json!(!s.values[f].as_bool().unwrap()))
                }
                _ => return Ok(()),
            },
        };
        if field == "panel" {
            self.drawer.row = 0;
        }
        let patch = Patch::from([(field.clone(), v)]);
        let actor = if field == "panel" { "player.ui" } else { "player" };
        let patch = self.scene.apply(actor, &rev, &patch)?;
        if target == "Place light"
            && let Some(i) = self.scene.lights.keys().position(|k| *k == field)
        {
            self.drawer.light = i;
        }
        if matches!(target, "Spawn" | "Duplicate")
            && let Some(i) = self.scene.objects.keys().position(|k| *k == field)
        {
            self.drawer.object = i;
        }
        editor::send(look, &patch);
        Ok(())
    }

    fn rows(&self, idx: usize) -> Vec<PhotoRow> {
        let s = &self.scene;
        let d = &self.drawer;
        let stat = &self.stats;
        let show = |v: &Value| {
            v.as_f64()
                .map(|f| format!("{f:.2}"))
                .unwrap_or_else(|| "—".into())
        };
        let mut rows = match PAGES[idx].0 {
            "Technology" => self.diagnostics.features(),
            "Tasks" => self.work.rows(false),
            "Activity" => self.work.rows(true),
            "Errors" => self.diagnostics.errors(),
            "Properties" => return self.properties.rows(),
            _ => Vec::new(),
        };
        for r in 0..self.page_len(idx) {
            let field = self.field_at(idx, r).unwrap_or_default();
            let f = field.as_str();
            if let Some(slot) = f.strip_prefix(PART).and_then(|s| s.parse().ok())
                && let Some((_, obj)) = self.selected()
            {
                let (name, value) = part_row(&s.catalog, obj, slot);
                rows.push(PhotoRow::new(&name, value, None));
                continue;
            }
            let value = match f {
                "Place light" | "Delete light" => "Enter".into(),
                "Light" | "East" | "Height" | "South" | "Candela" | "Kelvin" | "Range" => {
                    match self.selected_light() {
                        None => "—".into(),
                        Some((id, l)) => match f {
                            "Light" => id[6..].chars().take(17).collect(),
                            "East" => format!("{:.2} m", l.position[0]),
                            "Height" => format!("{:.2} m", l.position[1]),
                            "South" => format!("{:.2} m", l.position[2]),
                            "Candela" => format!("{:.0} cd", l.candela),
                            "Kelvin" => format!("{:.0} K", l.kelvin),
                            _ => format!("{:.1} m", l.range),
                        },
                    }
                }
                "Library" => format!(
                    "{} ({})",
                    ["Vehicles", "People", "Creatures", "Props", "Plants", "Planters", "All"][d.category],
                    d.assets(s).count()
                ),
                "Asset" => d
                    .assets(s)
                    .nth(d.asset)
                    .map(|k| {
                        k.trim_start_matches(GROUPS[d.category])
                            .chars()
                            .take(21)
                            .collect()
                    })
                    .unwrap_or_else(|| "—".into()),
                "Distance" => format!("{} m", d.distance),
                "Car file" => d.car_file.as_ref().and_then(|f| f.file_name()).map_or_else(|| "Left/right".into(), |n| n.to_string_lossy().chars().take(21).collect()),
                "Import car" => "Enter".into(),
                "Make drivable" => "Enter".into(),
                "Frame" => self.frame.to_string(),
                "Wall ms" => show(&stat["wall_ms"]),
                "CPU ms" => show(&stat["cpu_work_ms"]),
                "Present ms" => show(&stat["present_wait_ms"]),
                "GPU ms" => show(&stat["gpu"]["total_ms"]),
                "GPU frame" => stat["gpu"]["frame"]
                    .as_u64()
                    .map(|n| n.to_string())
                    .unwrap_or_default(),
                "Spawn" | "Duplicate" | "Remove" | "Undo" | "Redo" | "Reset lens" => "Enter".into(),
                "Prefix" => format!(
                    "{} ({} flags)",
                    d.flag_prefix_label(),
                    crate::flags::matching(&d.flag_prefix()).len()
                ),
                "Turn all on" | "Turn all off" | "Toggle all" => "Enter".into(),
                "Play clip" | "Repair my car" | "Repair all cars" => "Enter".into(),
                "Dirt" | "Wear" => format!("{:.2}x", s.values.get(MY_CAR).and_then(|v| v[my_car(f)].as_f64()).unwrap_or(1.0)),
                f if crate::flags::is_live(f) => match &s.values[f] {
                    Value::Bool(on) => if *on { "On".into() } else { "Off".into() },
                    _ => "Default".into(),
                },
                "Select" | "X" | "Y" | "Z" | "Yaw" | "Scale" | "Paint" | "Finish" | "Hidden" | "Clip"
                | "Phase" => match self.selected() {
                    None => "—".into(),
                    Some((id, obj)) => match f {
                        "Select" => id[7..].chars().take(18).collect(),
                        "X" => format!("{:.2}", obj.position[0]),
                        "Hidden" => if obj.hidden { "Yes" } else { "No" }.to_owned(),
                        "Clip" => obj.clip.clone().unwrap_or_else(|| "idle".into()),
                        "Phase" => obj
                            .phase
                            .map(|v| format!("{v:.2}"))
                            .unwrap_or_else(|| "Playing".into()),
                        "Y" => format!("{:.2}", obj.position[1]),
                        "Z" => format!("{:.2}", obj.position[2]),
                        "Yaw" => format!("{:.0}°", obj.yaw),
                        "Scale" => format!("{:.1}x", obj.scale),
                        "Finish" => obj.finish.clone().unwrap_or_else(|| "As made".into()),
                        _ => format!("#{}", obj.color),
                    },
                },
                _ => match &s.values[f] {
                    Value::String(x) => x.clone(),
                    Value::Bool(on) => if *on { "On" } else { "Off" }.into(),
                    Value::Null => "Default".into(),
                    v => show(v),
                },
            };
            rows.push(PhotoRow::new(&f.replace('_', " "), value, None));
        }
        match PAGES[idx].0 {
            "Performance" => rows.extend(self.diagnostics.timing()),
            "GPU passes" => {
                if let Some(map) = stat["gpu"]["passes_ms"].as_object() {
                    for (name, val) in map {
                        rows.push(PhotoRow::new(name, format!("{} ms", show(val)), None));
                    }
                }
            }
            "History" => {
                for e in &s.recent {
                    let mut state = match e.get("presented_frame") {
                        Some(Value::Null) => "Superseded".into(),
                        Some(n) => format!("Frame {n}"),
                        None => "Pending".into(),
                    };
                    if e["presented_frame"].is_number() && e["superseded"].is_array() {
                        state.push_str(" · partial");
                    }
                    let changes = e["changes"].as_array().into_iter().flatten()
                        .filter_map(Value::as_str).collect::<Vec<_>>().join(" · ");
                    rows.push(PhotoRow::new(
                        &format!("r{}  {}  {}", e["id"], work::label(e["actor"].as_str().unwrap_or("")), e["kind"].as_str().unwrap_or("")),
                        state, None,
                    ).note(&changes));
                }
            }
            "Sessions" => {
                for (actor, time) in &self.actors {
                    rows.push(PhotoRow::new(
                        &work::label(actor),
                        format!("{}s ago", time.elapsed().as_secs()),
                        None,
                    ).note(&format!("{} · {}", self.work.assignments(actor), actor)));
                }
            }
            "Logs" => {
                for e in eo_render::devlog::recent(30).1.iter().rev() {
                    rows.push(
                        PhotoRow::new(e.level.as_str(), e.tag.to_string(), None)
                            .note(&e.message.chars().take(240).collect::<String>()),
                    );
                }
            }
            _ => {}
        }
        if rows.is_empty() {
            rows.push(PhotoRow::new("No samples yet", String::new(), None));
        }
        rows
    }

    pub(in crate::play) fn panel(&self) -> Option<PhotoPanel> {
        let idx = self.drawer.page(&self.scene)?;
        let rows = self.rows(idx);
        let d = &self.drawer;
        PhotoPanel::editor(
            PAGES.iter().map(|(title, _)| *title),
            idx, rows, d.row,
            self.diagnostics.summary(&self.stats, self.scene.version),
            d.message.clone(),
        )
    }
}
