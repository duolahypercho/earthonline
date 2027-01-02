//! The drawer consumes navigation keys only. Movement and the existing
//! controller keep running while the player edits a scene.
use super::*;
use eo_agents::automotive::{SLOTS, choose::{self, Choice}};
use eo_ui::photo::{PhotoPanel, PhotoRow};
use std::borrow::Cow;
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
    ("Animation", &["Select", "Clip", "Phase", "Play clip", "Live pose"]),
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
    ("Logs", crate::devlog::CONTROLS),
    ("Technology", &[]),
    ("Renderer", launch::PAGE),
    ("Lumen coverage", &[]),
    ("Properties", &["Scope", "Record", "Property", "Channel", "Value", "Inherit"]),
    ("Tasks", &[]),
    ("Activity", &[]),
    ("Errors", &[]),
];

#[derive(Clone, Debug, PartialEq, Eq)]
struct RowIntent {
    revision: u64,
    staged_generation: u64,
    log_generation: Option<u64>,
    selection: Option<String>,
    library: Option<(usize, i32, std::path::PathBuf)>,
    prefix: usize,
    property: Option<(String, String, String, usize)>,
}

#[derive(Clone, Debug)]
enum PointerAction {
    Row { page: usize, index: usize, side: i8, intent: RowIntent },
    Nav(i8),
    Tab(usize),
    Wheel(i8),
}

#[derive(Default)]
pub(super) struct Drawer {
    pub row: usize,
    pub asset: usize,
    pub category: usize,
    object: Option<String>,
    light: Option<String>,
    pub distance: i32,
    pub prefix: usize,
    pub message: Option<String>,
    pub keys: VecDeque<KeyCode>,
    pointer: VecDeque<PointerAction>,
    displayed: Option<RowIntent>,
    check_step: usize,
    check_setting: Option<String>,
    look: LookReturn,
    pub(super) launch: launch::Launch,
    pub(super) logs: crate::devlog::LogView,
    /// The `.glb` chosen for "Import car".
    pub car_file: Option<std::path::PathBuf>,
}

/// The rows the Objects page adds for the selected car's parts: `part:<slot>`.
const PART: &str = "part:";

/// Display, clicks and key navigation must use the same compact row indices.
fn object_fields<'a>(
    base: &'static [&'static str],
    catalog: &'a editor::Catalog,
    selected: Option<&editor::Object>,
) -> impl Iterator<Item = Cow<'static, str>> + 'a {
    let vehicle = selected.filter(|obj| obj.vehicle_body().is_some());
    let car = vehicle.is_some();
    let parts = vehicle.and_then(|obj| catalog.parts.get(&obj.asset));
    base.iter().copied()
        .filter(move |&field| car || !matches!(field, "Finish" | "Make drivable"))
        .map(Cow::Borrowed)
        .chain(parts.into_iter().flat_map(|p| p.keys()).map(|slot| Cow::Owned(format!("{PART}{slot}"))))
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

fn selection<'a, T>(items: &'a BTreeMap<String, T>, key: Option<&str>) -> Option<(&'a String, &'a T)> {
    match key {
        Some(key) => items.get_key_value(key),
        None => items.first_key_value(),
    }
}

fn cycle_key<T>(items: &BTreeMap<String, T>, key: Option<&str>, diff: i32) -> Option<String> {
    let current = selection(items, key).and_then(|(id, _)| items.keys().position(|k| k == id));
    let i = current.map_or_else(
        || if diff < 0 { items.len().saturating_sub(1) } else { 0 },
        |i| cycle(i, items.len(), diff),
    );
    items.keys().nth(i).cloned()
}

fn local_id(scene: &Scene, kind: &str) -> String {
    let mut n = scene.version + 1;
    loop {
        let id = format!("{kind}.local-{n}");
        if !scene.values.contains_key(&id) { return id; }
        n += 1;
    }
}

/// Only a local window gesture can give control back to the mouse.
/// A remote close, a cancelled key or a lost window must never grab it.
#[derive(Default, Copy, Clone, PartialEq, Eq)]
enum LookReturn {
    #[default]
    None,
    Editing,
    LocalClose,
}

impl Drawer {
    pub(super) fn new() -> Self {
        Self { distance: 9, ..Default::default() }
    }

    pub(super) fn pin_selection(&mut self, scene: &Scene) {
        if self.object.is_none() {
            self.object = scene.objects.keys().next().cloned();
        }
        if self.light.is_none() {
            self.light = scene.lights.keys().next().cloned();
        }
    }

    fn after_edit(&mut self, target: &str, field: String, closed: bool) {
        if field == "panel" {
            self.logs.dismiss();
            self.row = 0;
            // A pending pointer belongs to the page that was actually drawn.
            self.pointer.clear();
            if closed {
                let resume = self.look == LookReturn::Editing;
                self.cancel_input();
                if resume {
                    self.look = LookReturn::LocalClose;
                }
            }
            return;
        }
        match target {
            "Place light" if field.starts_with("light.") => self.light = Some(field),
            "Spawn" | "Duplicate" if field.starts_with("object.") => self.object = Some(field),
            _ => {}
        }
    }

    fn window_edit(&mut self, looking: bool) {
        if looking {
            self.look = LookReturn::Editing;
        }
    }

    fn take_look_return(&mut self, open: bool) -> bool {
        if open {
            if self.look == LookReturn::LocalClose {
                self.look = LookReturn::Editing;
            }
            return false;
        }
        std::mem::take(&mut self.look) == LookReturn::LocalClose
    }

    fn renderer_input(&mut self, dir: &std::path::Path, key: KeyCode, diff: i32, editable: bool) -> Result<()> {
        use KeyCode::*;
        if self.row == launch::FILTER {
            if matches!(key, ArrowLeft | ArrowRight | Enter) {
                self.launch.browse(diff);
            }
            return Ok(());
        }
        // This page owns its staged choices. Backspace never undoes a
        // scene edit and never confirms a restart or a bulk discard.
        if key == Backspace && self.row < launch::PAGE.len() {
            return Ok(());
        }
        ensure!(editable, "Read-only session. Editing is unavailable.");
        self.launch.edit(dir, self.row, diff, matches!(key, Enter | Backspace))
    }

    pub(super) fn task_input(&mut self, work: &mut work::Work, key: KeyCode, diff: i32) {
        use KeyCode::*;
        match key {
            // A turn leaves the previous rows visible until the requested page arrives.
            // Keep focus on the page selector while allowing further turns.
            ArrowUp | ArrowDown if work.page_ready() => {
                let count = work.rows(false).len();
                let current = work.selected_row(count).unwrap_or(self.row);
                self.row = cycle(current, count, diff);
                work.select(self.row, count);
            }
            ArrowLeft | ArrowRight | Enter if work.has_pages() => {
                work.turn(diff);
                self.row = 0;
            }
            _ => {}
        }
    }

    fn log_input(&mut self, key: KeyCode, target: &str, diff: i32, editable: bool) -> Result<()> {
        if key == KeyCode::Backspace {
            self.logs.dismiss();
            return Ok(());
        }
        ensure!(editable || matches!(target, "Log view" | "Severity"), "Read-only session. Shared logging is locked.");
        ensure!(confirms(target, key), "Press Enter to confirm");
        let displayed = self.displayed.as_ref().and_then(|intent| intent.log_generation);
        self.logs.edit(target, diff, displayed)
    }

    pub(super) fn cancel_input(&mut self) {
        self.logs.dismiss();
        self.look = LookReturn::None;
        self.keys.clear();
        self.pointer.clear();
    }

    pub(super) fn has_input(&self) -> bool {
        !self.keys.is_empty() || !self.pointer.is_empty()
    }

    fn intent(&self, scene: &Scene, properties: &properties::Properties, page: usize) -> RowIntent {
        let name = PAGES[page].0;
        let selection = match name {
            "Create" => self.assets(scene).nth(self.asset).cloned(),
            "Objects" | "Animation" => selection(&scene.objects, self.object.as_deref()).map(|(k, _)| k.clone()),
            "Point lights" => selection(&scene.lights, self.light.as_deref()).map(|(k, _)| k.clone()),
            _ => None,
        };
        RowIntent {
            revision: scene.edit_revision,
            staged_generation: self.launch.generation,
            log_generation: (name == "Logs").then(|| self.logs.generation()),
            selection,
            library: (name == "Create").then(|| (self.category, self.distance, self.car_file.clone().unwrap_or_default())),
            prefix: self.prefix,
            property: (name == "Properties").then(|| properties.selection()),
        }
    }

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

fn confirms(target: &str, key: KeyCode) -> bool {
    !is_button(target) || matches!(key, KeyCode::Enter | KeyCode::Backspace)
}

fn live_pose_label(obj: &editor::Object, status: &Value) -> &'static str {
    if !obj.asset.starts_with("person/") { return "People only"; }
    if !obj.live_pose { return "Off"; }
    if obj.hidden { return "Hidden"; }
    if status["state"] == "live" { return "On"; }
    match status["reason"].as_str() {
        Some("unsupported_model") => "Baked, no live rig",
        Some("unsupported_scale") => "Baked, below 0.5x",
        Some("live_pose_disabled") => "Baked, posing off",
        Some("hero_renderer_unavailable") => "Baked, no renderer",
        Some("no_character_feed") => "Baked, no feed",
        Some("agents_unavailable") => "Agents off",
        Some("not_selected_or_filtered") => "Baked, unselected",
        _ => "Baked, awaiting pose",
    }
}

fn is_button(target: &str) -> bool {
    matches!(
        target,
        "Logging"
            | "Log view"
            | "Clear buffer"
            | "Place light"
            | "Delete light"
            | "Spawn"
            | "Duplicate"
            | "Remove"
            | "Make drivable"
            | "Apply and restart"
            | "Discard staged"
            | "Repair my car"
            | "Repair all cars"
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
        if PAGES[idx].0 == "Tasks" {
            usize::from(self.work.has_pages())
        } else if PAGES[idx].0 == "Renderer" {
            base + self.drawer.launch.len()
        } else if PAGES[idx].0 == "Flags" {
            base + crate::flags::matching(&self.drawer.flag_prefix()).len()
        } else if PAGES[idx].0 == "Objects" {
            object_fields(PAGES[idx].1, &self.scene.catalog, self.selected().map(|(_, o)| o)).count()
        } else {
            base
        }
    }

    fn field_at(&self, idx: usize, row: usize) -> Option<String> {
        let base = PAGES[idx].1;
        if PAGES[idx].0 == "Objects" {
            return object_fields(base, &self.scene.catalog, self.selected().map(|(_, o)| o))
                .nth(row).map(Cow::into_owned);
        }
        if let Some(f) = base.get(row) {
            return Some((*f).to_owned());
        }
        if PAGES[idx].0 == "Flags" {
            let i = *crate::flags::matching(&self.drawer.flag_prefix()).get(row - base.len())?;
            return crate::flags::live_name(i).map(str::to_owned);
        }
        None
    }

    /// A private release check drives the normal input queue between real
    /// submissions. It has no socket command and cannot run in shared play.
    pub(super) fn check_input(
        &mut self,
        panel: Option<&PhotoPanel>,
        viewport: [u32; 2],
        fov: f32,
    ) -> Result<bool> {
        use eo_ui::photo::EditorProject;
        use KeyCode::*;
        let page = panel.and_then(|p| p.title.as_deref());
        let camera = PAGES.iter().position(|(name, _)| *name == "Camera")
            .context("Camera tab missing")?;
        let logs = PAGES.iter().position(|(name, _)| *name == "Logs")
            .context("Logs tab missing")?;
        let step = self.drawer.check_step;
        match step {
            0 => {
                ensure!(page.is_none(), "Native input proof needs an unobstructed viewport");
                ensure!(self.key(F2, false), "F2 did not open the editor");
            }
            1 => {
                ensure!(page == Some("Create") && self.drawer.category == 0, "F2 missed the Create tab");
                let panel = panel.context("No editor in the viewport")?;
                let center = [viewport[0] as f32 * 0.45, viewport[1] as f32 * 0.50];
                ensure!(!self.editor_pointer(panel, viewport, center, None), "Dock intercepted play input");
                let first = [viewport[0] as f32 - 60., 108.];
                ensure!(self.editor_pointer(panel, viewport, first, None), "Visible library row missed");
            }
            2 => {
                ensure!(self.drawer.category == 1, "Click changed the wrong library");
                ensure!(self.key(ArrowLeft, false) && self.key(Tab, false), "Navigation refused");
            }
            n if n < camera + 2 => {
                ensure!(self.drawer.category == 0 && page == Some(PAGES[n - 2].0),
                    "Active tab did not follow the displayed selection");
                ensure!(self.key(PageDown, false), "Next tab refused");
            }
            n if n == camera + 2 => {
                ensure!(page == Some("Camera") && self.scene.values["fov"].is_null(),
                    "Camera input needs an inherited lens");
                ensure!(self.key(ArrowRight, false), "Lens adjustment refused");
            }
            n if n == camera + 3 => {
                ensure!((fov - 62.).abs() < 0.01, "Displayed camera missed the 62 degree edit");
                ensure!(self.key(Backspace, false), "Undo refused");
            }
            n if n == camera + 4 => {
                ensure!(self.scene.values["fov"].is_null(), "Lens did not return to inherited scope");
                ensure!(self.key(PageDown, false), "Next tab refused");
            }
            n if n < logs + 4 => {
                ensure!(page == Some(PAGES[n - 4].0), "Skipped a tab on the way to Logs");
                ensure!(self.key(PageDown, false), "Next tab refused");
            }
            n if n <= logs + 10 => {
                let p = panel.context("Logs disappeared")?;
                ensure!(page == Some("Logs"), "Navigation missed the Logs tab");
                let expect = |label: &str, value: &str| -> Result<()> {
                    ensure!(p.rows.iter().any(|r| r.label == label && r.value == value),
                        "Logs did not present {label} = {value}");
                    Ok(())
                };
                let keys: &[KeyCode] = match n - (logs + 4) {
                    0 => {
                        expect("Log view", "Live")?;
                        expect("Severity", "All")?;
                        &[ArrowDown, Enter]
                    }
                    1 => {
                        expect("Log view", "Paused")?;
                        &[ArrowDown, ArrowRight]
                    }
                    2 => {
                        expect("Severity", "Info and up")?;
                        &[ArrowLeft]
                    }
                    3 => {
                        expect("Severity", "All")?;
                        &[ArrowUp, Enter]
                    }
                    4 => {
                        expect("Log view", "Live")?;
                        &[ArrowDown, ArrowDown, Enter]
                    }
                    5 => {
                        expect("Clear buffer", "Confirm")?;
                        &[Backspace]
                    }
                    _ => {
                        expect("Clear buffer", "Clear…")?;
                        ensure!(self.scene.values["fov"].is_null(), "Log input changed the camera");
                        &[PageDown]
                    }
                };
                for &key in keys {
                    ensure!(self.key(key, false), "Logs refused {key:?}");
                }
            }
            n if n == logs + 11 => {
                ensure!(page == Some("Technology"), "Navigation missed Technology");
                ensure!(self.key(PageDown, false), "Renderer tab refused");
            }
            n if n <= logs + 17 => {
                ensure!(page == Some("Renderer"), "Navigation missed Renderer");
                let p = panel.context("Renderer disappeared")?;
                let first = launch::PAGE.len();
                let filter = p.rows.get(launch::FILTER).context("Missing renderer categories")?;
                let first_control = || p.rows.get(first).context("No renderer control");
                let keys: &[KeyCode] = match n - (logs + 12) {
                    0 => {
                        // The first presentation requests the capability survey.
                        ensure!(filter.value == "All" && p.selected == 0, "Unexpected renderer selection");
                        &[ArrowDown, ArrowDown]
                    }
                    1 => {
                        ensure!(p.selected == launch::FILTER, "Renderer category missed");
                        let entry = first_control()?;
                        self.drawer.check_setting = Some(entry.label.clone());
                        &[ArrowDown, ArrowRight]
                    }
                    2 => {
                        let entry = first_control()?;
                        ensure!(p.selected == first && entry.value.ends_with("→ On"), "No staged launch edit");
                        &[ArrowUp, ArrowRight]
                    }
                    3 => {
                        let entry = first_control()?;
                        ensure!(filter.value == "Staged" && p.rows.len() == first + 1
                            && Some(&entry.label) == self.drawer.check_setting.as_ref()
                            && entry.value.ends_with("→ On"), "Staged renderer identity changed");
                        &[ArrowDown]
                    }
                    4 => {
                        // Never confirm an action row in this check.
                        ensure!(filter.value == "Staged" && p.selected == first && self.drawer.row == first
                            && Some(&first_control()?.label) == self.drawer.check_setting.as_ref(),
                            "Staged renderer selection changed");
                        &[Backspace]
                    }
                    _ => {
                        ensure!(filter.value == "Staged" && p.rows.len() == first
                            && p.selected == launch::FILTER && !self.dir.join("restart.request").exists(),
                            "Clearing a launch edit changed focus or queued a restart");
                        eprintln!("Renderer input confirmed on frame {}: {:?} staged and cleared", self.frame,
                            self.drawer.check_setting.take().context("No selected renderer setting")?);
                        &[ArrowLeft, Escape]
                    }
                };
                for &key in keys {
                    ensure!(self.key(key, false), "Renderer refused {key:?}");
                }
            }
            _ => {
                ensure!(page.is_none() && self.drawer.page(&self.scene).is_none(), "Dock still covers play");
                eprintln!("Editor input confirmed on frame {} (F2, pointer, keyboard, camera, undo, Logs, Escape)", self.frame);
                return Ok(true);
            }
        }
        self.drawer.check_step += 1;
        Ok(false)
    }

    pub(super) fn pointer_actions(&mut self, look: &mut LookGpu, position: [f32; 3]) {
        while let Some(action) = self.drawer.pointer.pop_front() {
            self.drawer.message = None;
            let res = match action {
                PointerAction::Tab(i) => {
                    if i >= PAGES.len() || self.drawer.page(&self.scene) == Some(i) { continue; }
                    let patch = Patch::from([("panel".into(), json!(PAGES[i].0))]);
                    self.scene.apply("player.ui", &self.scene.revision(), &patch)
                        .map(|_| self.drawer.after_edit("", "panel".into(), false))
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
                PointerAction::Row { page, index, side, intent } => {
                    if self.drawer.page(&self.scene) != Some(page)
                        || (PAGES[page].0 == "Tasks" && !self.work.accepts_pointer())
                        || self.drawer.intent(&self.scene, &self.properties, page) != intent
                    {
                        let reason = "Selection changed. Choose again.";
                        self.diagnostics.rejection("player", self.frame, reason);
                        self.drawer.message = Some(reason.into());
                        continue;
                    }
                    if index != self.drawer.row {
                        let before = self.drawer.logs.generation();
                        self.drawer.logs.dismiss();
                        if self.drawer.logs.generation() != before {
                            self.drawer.row = index.min(self.rows(page).len().saturating_sub(1));
                            self.drawer.message = Some("Clear cancelled. Choose again.".into());
                            continue;
                        }
                    }
                    if index >= self.page_len(page) {
                        let count = self.rows(page).len();
                        if index < count {
                            self.drawer.row = index;
                            if PAGES[page].0 == "Tasks" {
                                self.work.select(index, count);
                            }
                        }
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
        selection(&self.scene.objects, self.drawer.object.as_deref())
    }

    fn selected_light(&self) -> Option<(&String, &editor::Light)> {
        selection(&self.scene.lights, self.drawer.light.as_deref())
    }

    pub(in crate::play) fn cancel_editor_input(&mut self) {
        self.drawer.cancel_input();
    }

    pub(in crate::play) fn window_key(&mut self, key: KeyCode, repeat: bool, looking: bool) -> bool {
        if !self.key(key, repeat) {
            return false;
        }
        self.drawer.window_edit(looking);
        true
    }

    pub(in crate::play) fn take_look_return(&mut self) -> bool {
        self.drawer.take_look_return(self.drawer.page(&self.scene).is_some())
    }

    fn key(&mut self, key: KeyCode, repeat: bool) -> bool {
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
        if key != Enter {
            self.drawer.logs.dismiss();
        }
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
            _ if PAGES[idx].0 == "Tasks" => {
                self.drawer.task_input(&mut self.work, key, diff);
                return Ok(());
            }
            ArrowUp | ArrowDown => {
                let count = self.rows(idx).len();
                self.drawer.row = cycle(self.drawer.row, count, diff);
                return Ok(());
            }
            _ if PAGES[idx].0 == "Logs" => {
                return self.drawer.log_input(key, target, diff, self.enabled);
            }
            _ if PAGES[idx].0 == "Renderer" => {
                return self.drawer.renderer_input(&self.dir, key, diff, self.enabled);
            }
            _ if !self.enabled => bail!("Read-only session. Editing is unavailable."),
            _ if !confirms(target, key) => bail!("Press Enter to confirm"),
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
                    let ask = import::Ask { actor: "player".into(), name: import::name_of(&file), files: vec![file], ..Default::default() };
                    self.imports.start(ask)?;
                    self.drawer.message = None;
                    return Ok(());
                }
                "Place light" => {
                    let [x, y, z] = position;
                    (
                        local_id(s, "light"),
                        json!({"position":[x,y+2.,z],"candela":450.,"kelvin":3200.,"range":12.}),
                    )
                }
                "Light" => {
                    self.drawer.light = cycle_key(&s.lights, d.light.as_deref(), diff);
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
                    self.scene.operation("player", "Queued", target.into());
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
                        local_id(s, "object"),
                        json!({"asset":asset,"position":position}),
                    )
                }
                "Select" => {
                    self.drawer.object = cycle_key(&s.objects, d.object.as_deref(), diff);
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
                | "Play clip" | "Live pose" | "Duplicate" | "Remove" => {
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
                        "Live pose" => {
                            ensure!(o.asset.starts_with("person/"), "Select a person for live posing");
                            o.live_pose = !o.live_pose;
                        }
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
                            ensure!(o.vehicle_body().is_some(), "Only a vehicle has a finish");
                            let names = paint::finish_names();
                            let i = o.finish.as_ref().and_then(|f| names.iter().position(|n| n == f)).map_or(0, |i| i + 1);
                            o.finish = cycle(i, names.len() + 1, diff).checked_sub(1).map(|i| names[i].clone());
                        }
                        "Duplicate" => {
                            id = local_id(s, "object");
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
        let closed = field == "panel" && v.is_null();
        let patch = Patch::from([(field.clone(), v)]);
        let actor = if field == "panel" { "player.ui" } else { "player" };
        let patch = self.scene.apply(actor, &rev, &patch)?;
        self.drawer.after_edit(target, field, closed);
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
            "Logs" => return d.logs.rows(),
            "Technology" => self.diagnostics.features(),
            "Renderer" => return self.drawer.launch.rows(),
            "Lumen coverage" => return self.coverage.rows(),
            "Tasks" => return self.work.rows(false),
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
                "Frame" => stat["frame"].as_u64().map(|id| id.to_string()).unwrap_or_else(|| "—".into()),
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
                | "Phase" | "Live pose" => match self.selected() {
                    None => "—".into(),
                    Some((id, obj)) => match f {
                        "Select" => id[7..].chars().take(18).collect(),
                        "X" => format!("{:.2}", obj.position[0]),
                        "Hidden" => if obj.hidden { "Yes" } else { "No" }.to_owned(),
                        "Live pose" => live_pose_label(obj, &s.placed_poses[id]).into(),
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
            "Performance" => {
                self.diagnostics.trends(&mut rows);
                rows.extend(self.diagnostics.timing());
            }
            "GPU passes" => return diagnostics::gpu_rows(stat),
            "History" => {
                for e in &s.recent {
                    let label = format!("r{}  {}  {}", e["id"], work::label(e["actor"].as_str().unwrap_or("")), e["kind"].as_str().unwrap_or(""));
                    for (i, change) in e["changes"].as_array().into_iter().flatten().enumerate() {
                        let key = &e["change_keys"][i];
                        let replaced = e["superseded"].as_array().is_some_and(|fields| fields.contains(key));
                        let state = match e.get("presented_frame") {
                            _ if replaced => "Superseded".into(),
                            Some(Value::Null) => "Superseded".into(),
                            Some(frame) => format!("Frame {frame}"),
                            None => e["operation"].as_str().unwrap_or("Pending").into(),
                        };
                        rows.push(PhotoRow::new(&label, state, None).note(change.as_str().unwrap_or("")));
                    }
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
            _ => {}
        }
        if rows.is_empty() {
            rows.push(PhotoRow::new("No samples yet", String::new(), None));
        }
        rows
    }

}

impl eo_ui::photo::EditorProject for Session {
    fn editor_event(&mut self, page: usize, hit: eo_ui::photo::PanelHit, wheel: Option<f64>) {
        use eo_ui::photo::PanelHit;
        if self.drawer.page(&self.scene) != Some(page) || self.drawer.pointer.len() >= 16 {
            return;
        }
        let action = if let Some(steps) = wheel {
            if !steps.is_finite() || steps == 0.0 { return; }
            PointerAction::Wheel(if steps < 0.0 { 1 } else { -1 })
        } else {
            match hit {
                PanelHit::Row { index, side } => {
                    let Some(intent) = self.drawer.displayed.clone() else { return };
                    PointerAction::Row { page, index, side, intent }
                }
                PanelHit::Nav(d) => PointerAction::Nav(d),
                PanelHit::Tab(i) => PointerAction::Tab(i),
                PanelHit::Blank => return,
            }
        };
        self.drawer.pointer.push_back(action);
    }

    fn editor_panel(&mut self) -> Option<PhotoPanel> {
        self.drawer.displayed = None;
        let page = self.drawer.page(&self.scene);
        self.work.present_tasks(page.is_some_and(|idx| PAGES[idx].0 == "Tasks"));
        let idx = page?;
        if PAGES[idx].0 == "Lumen coverage" {
            self.coverage.retain_revision(self.scene.version);
        }
        self.drawer.displayed = Some(self.drawer.intent(&self.scene, &self.properties, idx));
        let rows = self.rows(idx);
        if PAGES[idx].0 == "Tasks" {
            if let Some(row) = self.work.selected_row(rows.len()) {
                self.drawer.row = row;
            } else if self.drawer.row >= rows.len() {
                self.drawer.row = 0;
            }
        }
        if self.drawer.row >= rows.len() {
            match PAGES[idx].0 {
                "Objects" | "Logs" => self.drawer.row = 0,
                // A cleared staged row must never move focus to Apply and restart.
                "Renderer" => self.drawer.row = launch::FILTER,
                _ => {}
            }
        }
        let d = &self.drawer;
        PhotoPanel::editor(
            editor_tabs(),
            idx, rows, d.row,
            self.diagnostics.summary(&self.stats, self.scene.version),
            d.message.clone().or_else(|| match PAGES[idx].0 {
                "Logs" => d.logs.notice.map(str::to_owned),
                "Tasks" | "Activity" | "Sessions" => self.work.warning(),
                _ => None,
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(title: &str) -> usize {
        PAGES.iter().position(|(name, _)| *name == title).unwrap()
    }

    #[test]
    fn placed_live_pose_shows_resolved_state_in_animation() {
        let mut person: editor::Object = serde_json::from_value(json!({"asset":"person/actor"})).unwrap();
        assert_eq!(live_pose_label(&person, &Value::Null), "Off");
        person.live_pose = true;
        assert_eq!(live_pose_label(&person, &json!({"state":"ordinary","reason":"unsupported_model"})), "Baked, no live rig");
        assert_eq!(live_pose_label(&person, &json!({"state":"live"})), "On");
        person.hidden = true;
        assert_eq!(live_pose_label(&person, &json!({"state":"live"})), "Hidden");
    }

    #[test]
    fn object_rows_follow_selection_and_preserve_navigation_and_vehicle_parts() {
        let mut scene = Scene::new("view".into());
        let seat = choose::role("VehicleLeather").unwrap();
        scene.catalog.parts.insert("vehicle/sedan".into(), [(seat, "leather")].into());
        for (id, asset, model) in [("object.a", "person/sedan", 1), ("object.b", "vehicle/sedan", 2)] {
            scene.catalog.models.insert(asset.into(), model);
            let patch = Patch::from([(id.into(), json!({"asset":asset,"position":[model,0,1]}))]);
            scene.apply("player", &scene.revision(), &patch).unwrap();
            assert_eq!(scene.objects[id].asset, asset);
        }
        let base = PAGES[page("Objects")].1;
        let fields = |key| {
            let obj = selection(&scene.objects, key).map(|(_, o)| o);
            object_fields(base, &scene.catalog, obj).map(Cow::into_owned).collect::<Vec<_>>()
        };
        let person = fields(None);
        assert_eq!(person, ["Select", "X", "Y", "Z", "Yaw", "Scale", "Paint", "Hidden", "Duplicate", "Remove"]);
        assert_eq!(fields(Some("object.missing")), person);
        assert_eq!(person[cycle(0, person.len(), -1)], "Remove");
        assert!(!confirms(&person[9], KeyCode::ArrowRight));
        assert!(confirms(&person[7], KeyCode::ArrowRight));
        let next = cycle_key(&scene.objects, None, 1);
        let car = fields(next.as_deref());
        let part = format!("part:{seat}");
        assert_eq!(car, [
            "Select", "X", "Y", "Z", "Yaw", "Scale", "Paint", "Finish", "Hidden",
            "Duplicate", "Make drivable", "Remove", part.as_str(),
        ]);
        assert_eq!(car[cycle(car.len() - 1, car.len(), 1)], "Select");
        assert!(!confirms(&car[10], KeyCode::ArrowRight));
        assert!(confirms(&car[10], KeyCode::Enter));
        let mut bad = scene.values["object.a"].clone();
        bad["finish"] = json!("satin");
        let patch = Patch::from([("object.a".into(), bad)]);
        let refusal = scene.apply("player", &scene.revision(), &patch).unwrap_err();
        assert!(refusal.to_string().contains("finish is a vehicle's"), "{refusal:#}");
        assert!(scene.objects["object.a"].finish.is_none());
    }

    #[test]
    fn queued_rows_follow_the_displayed_identity_and_never_the_next_item() {
        let mut scene = Scene::new("view".into());
        scene.catalog.models.insert("vehicle/test".into(), 1);
        let model = json!({"asset":"vehicle/test","position":[1,3,5]});
        let mut drawer = Drawer::new();
        let fields = properties::Properties::default();
        let objects = page("Objects");
        let edit = |s: &mut Scene, id: &str, v: Value| {
            s.apply("other", &s.revision(), &Patch::from([(id.into(), v)])).unwrap();
        };
        edit(&mut scene, "object.local-2", model.clone());
        assert_eq!(local_id(&scene, "object"), "object.local-3");
        drawer.pin_selection(&scene);
        let click = drawer.intent(&scene, &fields, objects);
        edit(&mut scene, "object.earlier", model);
        assert_eq!(drawer.intent(&scene, &fields, objects).selection, click.selection);
        assert_ne!(drawer.intent(&scene, &fields, objects), click);
        let remove = drawer.intent(&scene, &fields, objects);
        edit(&mut scene, "object.local-2", Value::Null);
        drawer.pin_selection(&scene);
        let stale = drawer.intent(&scene, &fields, objects);
        assert_ne!(stale, remove);
        assert_eq!(stale.selection, None);
        assert_eq!(cycle_key(&scene.objects, drawer.object.as_deref(), 1).as_deref(), Some("object.earlier"));
        assert!(scene.objects.contains_key("object.earlier"));
    }

    #[test]
    fn editor_only_returns_mouse_look_after_a_committed_local_close() {
        let mut drawer = Drawer::new();
        let close = |d: &mut Drawer| d.after_edit("", "panel".into(), true);
        drawer.window_edit(true);
        assert!(!drawer.take_look_return(true));
        drawer.window_edit(false);
        close(&mut drawer);
        assert!(drawer.take_look_return(false));
        assert!(!drawer.take_look_return(false));
        // A cursor that was already free stays free.
        drawer.window_edit(false);
        close(&mut drawer);
        assert!(!drawer.take_look_return(false));
        drawer.window_edit(true);
        drawer.cancel_input();
        close(&mut drawer);
        assert!(!drawer.take_look_return(false));
        // Another session can close the panel or reopen it before presentation.
        drawer.window_edit(true);
        assert!(!drawer.take_look_return(false));
        drawer.window_edit(true);
        close(&mut drawer);
        assert!(!drawer.take_look_return(true));
        assert!(!drawer.take_look_return(false));
    }

    #[test]
    fn editor_logs_only_confirm_a_displayed_action_and_cancel_on_focus_loss() {
        let mut drawer = Drawer::new();
        let scene = Scene::new("view".into());
        let fields = properties::Properties::default();
        let logs = page("Logs");
        assert!(!drawer.key(false, KeyCode::F9, false));
        assert!(!drawer.key(true, KeyCode::F9, false));
        assert!(!drawer.key(false, KeyCode::Enter, false));
        assert!(drawer.key(true, KeyCode::Enter, true));
        assert!(!drawer.has_input());
        for button in ["Logging", "Log view", "Clear buffer"] {
            assert!(is_button(button));
            assert!(confirms(button, KeyCode::Enter));
            assert!(!confirms(button, KeyCode::ArrowLeft));
            assert!(!confirms(button, KeyCode::ArrowRight));
        }
        let shown = drawer.intent(&scene, &fields, logs);
        drawer.logs.edit("Clear buffer", 1, shown.log_generation).unwrap();
        let armed = drawer.intent(&scene, &fields, logs);
        assert_ne!(shown, armed);
        assert!(drawer.logs.edit("Clear buffer", 1, shown.log_generation).is_err());
        drawer.cancel_input();
        assert_ne!(armed, drawer.intent(&scene, &fields, logs));
        assert!(drawer.logs.edit("Clear buffer", 1, armed.log_generation).is_err());
        assert!(drawer.logs.notice.is_none());
    }

    #[test]
    fn editor_logs_read_only_views_allow_local_controls_and_backspace_cancels() {
        use KeyCode::*;
        let mut drawer = Drawer::new();
        let scene = Scene::new("view".into());
        let fields = properties::Properties::default();
        let present = |d: &mut Drawer| d.displayed = Some(d.intent(&scene, &fields, page("Logs")));
        present(&mut drawer);
        for name in ["Logging", "Clear buffer"] {
            assert!(drawer.log_input(Enter, name, 1, false).is_err());
        }
        assert!(drawer.log_input(ArrowRight, "Log view", 1, false).is_err());
        drawer.log_input(Enter, "Log view", 1, false).unwrap();
        assert_eq!(drawer.logs.rows()[1].value, "Paused");
        present(&mut drawer);
        drawer.log_input(ArrowRight, "Severity", 1, false).unwrap();
        assert_eq!(drawer.logs.rows()[2].value, "Info and up");
        present(&mut drawer);
        drawer.log_input(Enter, "Clear buffer", 1, true).unwrap();
        present(&mut drawer);
        drawer.log_input(Backspace, "Clear buffer", 1, false).unwrap();
        assert_ne!(drawer.logs.rows()[3].value, "Confirm");
        assert!(drawer.log_input(Enter, "Clear buffer", 1, true).is_err());
    }

    #[test]
    fn renderer_launch_backspace_clears_only_the_selected_pending_change() {
        use KeyCode::*;
        let mut drawer = Drawer::new();
        let dir = std::path::Path::new("no-editor-supervisor");
        drawer.launch.refresh(dir, || json!({"options":{
            "rt_gi":{"control":"launch","switches":["--rt-gi","--no-rt-gi"]},
            "restir_di":{"control":"launch","switches":["--restir-di","--no-restir-di"]}
        }}));
        let first = launch::PAGE.len();
        for i in first..first+2 {
            drawer.row = i;
            drawer.renderer_input(dir, ArrowRight, 1, true).unwrap();
        }
        for i in 0..first {
            drawer.row = i;
            drawer.renderer_input(dir, Backspace, 1, true).unwrap();
        }
        drawer.row = launch::FILTER;
        drawer.renderer_input(dir, ArrowRight, 1, false).unwrap();
        assert_eq!(drawer.launch.len(), 2);
        let frame = drawer.launch.rows();
        drawer.row = first;
        assert!(drawer.renderer_input(dir, Backspace, 1, false).is_err());
        assert_eq!(drawer.launch.len(), 2);
        drawer.renderer_input(dir, Backspace, 1, true).unwrap();
        assert_eq!(drawer.launch.len(), 1);
        assert_eq!(drawer.launch.rows()[first].label, frame[first+1].label);
        assert!(drawer.launch.rows()[first].value.ends_with("→ On"));
    }

    #[test]
    fn editor_navigation_keeps_scene_identity_and_drops_hidden_input() {
        let mut drawer = Drawer::new();
        drawer.after_edit("Place light", "light.one".into(), false);
        drawer.after_edit("Spawn", "object.two".into(), false);
        for old_row in ["Place light", "Spawn", "Duplicate"] {
            drawer.pointer.push_back(PointerAction::Tab(page("Camera")));
            drawer.after_edit(old_row, "panel".into(), false);
            assert!(!drawer.has_input());
            assert_eq!(drawer.light.as_deref(), Some("light.one"));
            assert_eq!(drawer.object.as_deref(), Some("object.two"));
        }
        drawer.key(true, KeyCode::Backspace, false);
        drawer.pointer.push_back(PointerAction::Nav(-1));
        drawer.after_edit("Spawn", "panel".into(), true);
        assert!(!drawer.has_input());
    }

    #[test]
    fn editor_focus_and_button_guards_block_repeats_and_stale_bulk_edits() {
        let mut drawer = Drawer::new();
        let scene = Scene::new("view".into());
        let fields = properties::Properties::default();
        let intent = drawer.intent(&scene, &fields, page("Flags"));
        drawer.prefix += 1;
        assert_ne!(intent, drawer.intent(&scene, &fields, page("Flags")));
        drawer.pointer.push_back(PointerAction::Wheel(-1));
        drawer.key(true, KeyCode::Enter, false);
        drawer.cancel_input();
        assert!(!drawer.has_input());
        for button in ["Remove", "Delete light", "Repair my car", "Repair all cars", "Inherit", "Undo"] {
            assert!(is_button(button));
            assert!(confirms(button, KeyCode::Enter));
            assert!(!confirms(button, KeyCode::ArrowLeft));
            assert!(!confirms(button, KeyCode::ArrowRight));
        }
        assert!(confirms("Height", KeyCode::ArrowRight));
    }
}
