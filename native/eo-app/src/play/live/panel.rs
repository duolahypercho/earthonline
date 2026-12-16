//! The drawer consumes navigation keys only. Movement and the existing
//! controller keep running while the player edits a scene.
use super::*;
use eo_ui::photo::{PhotoPanel, PhotoRow};
use winit::keyboard::KeyCode;

const GROUPS: &[&str] = &["vehicle/", "person/", "creature/", "prop/", ""];

pub(super) const PAGES: &[(&str, &[&str])] = &[
    ("Create", &["Library", "Asset", "Distance", "Spawn"]),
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
            "Hidden",
            "Duplicate",
            "Make drivable",
            "Remove",
        ],
    ),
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
];

#[derive(Default)]
pub(super) struct Drawer {
    pub row: usize,
    pub asset: usize,
    pub category: usize,
    pub object: usize,
    pub light: usize,
    pub distance: i32,
    pub message: Option<String>,
    pub keys: VecDeque<KeyCode>,
}

impl Drawer {
    fn assets<'a>(&self, scene: &'a Scene) -> impl Iterator<Item = &'a String> {
        let prefix = GROUPS[self.category];
        scene
            .catalog
            .models
            .keys()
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
}

fn cycle(i: usize, n: usize, diff: i32) -> usize {
    (i as i32 + diff).rem_euclid(n.max(1) as i32) as usize
}

impl Session {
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
        look: &LookGpu,
        position: [f32; 3],
    ) -> Result<()> {
        use KeyCode::*;
        let page = self.drawer.page(&self.scene);
        let idx = page.unwrap_or_default();
        let fields = PAGES[idx].1;
        let diff = if matches!(key, PageUp | ArrowLeft | ArrowUp) {
            -1
        } else {
            1
        };
        let s = &self.scene;
        let d = &self.drawer;
        let target = fields.get(d.row).copied().unwrap_or_default();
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
            _ => match target {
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
                "X" | "Y" | "Z" | "Yaw" | "Scale" | "Paint" | "Hidden" | "Clip" | "Phase"
                | "Play clip" | "Duplicate" | "Remove" => {
                    let (id, obj) = self.selected().context("Create an object first")?;
                    let mut o = obj.clone();
                    let mut id = id.clone();
                    match target {
                        "X" => o.position[0] += diff as f32 * 0.25,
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
                        "Y" => o.position[1] += diff as f32 * 0.1,
                        "Z" => o.position[2] += diff as f32 * 0.25,
                        "Yaw" => o.yaw = (o.yaw + diff as f32 * 5.).rem_euclid(360.),
                        "Scale" => o.scale = (o.scale + diff as f32 * 0.1).clamp(0.1, 10.),
                        "Paint" => {
                            let colors =
                                ["ffffff", "205087", "992f21", "ecc66a", "263443", "508666"];
                            let i = colors.iter().position(|c| *c == o.color).unwrap_or(0);
                            o.color = colors[cycle(i, colors.len(), diff)].into();
                        }
                        "Duplicate" => {
                            id = format!("object.local-{}", s.version + 1);
                            o.position[0] += 2.;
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
                f if editor::FLAGS.contains(&f) => {
                    (f.to_owned(), json!(!s.values[f].as_bool().unwrap()))
                }
                _ => return Ok(()),
            },
        };
        if field == "panel" {
            self.drawer.row = 0;
        }
        let patch = Patch::from([(field.clone(), v)]);
        self.scene.apply("player", &rev, &patch)?;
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
        let mut rows = Vec::new();
        for &f in PAGES[idx].1 {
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
                    ["Vehicles", "People", "Creatures", "Props", "All"][d.category],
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
                "Play clip" => "Enter".into(),
                "Select" | "X" | "Y" | "Z" | "Yaw" | "Scale" | "Paint" | "Hidden" | "Clip"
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
            "GPU passes" => {
                if let Some(map) = stat["gpu"]["passes_ms"].as_object() {
                    for (name, val) in map {
                        rows.push(PhotoRow::new(name, format!("{} ms", show(val)), None));
                    }
                }
            }
            "History" => {
                for e in s.events.iter().rev().take(30) {
                    rows.push(PhotoRow::new(
                        &format!("#{} {}", e["id"], e["kind"].as_str().unwrap_or("")),
                        e["fields"][0]
                            .as_str()
                            .unwrap_or("")
                            .chars()
                            .take(17)
                            .collect(),
                        None,
                    ));
                }
            }
            "Sessions" => {
                for (actor, time) in &self.actors {
                    rows.push(PhotoRow::new(
                        &actor.chars().take(12).collect::<String>(),
                        format!("{}s ago", time.elapsed().as_secs()),
                        None,
                    ));
                }
            }
            "Logs" => {
                for e in eo_render::devlog::recent(30).1.iter().rev() {
                    rows.push(
                        PhotoRow::new(e.level.as_str(), e.tag.to_string(), None)
                            .note(&e.message.chars().take(42).collect::<String>()),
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
        Some(PhotoPanel {
            title: Some(format!("Earth  /  {}", PAGES[idx].0)),
            summary: format!(
                "{} / {}     {} objects     r{}",
                idx + 1,
                PAGES.len(),
                self.scene.objects.len(),
                self.scene.version
            ),
            visible: true,
            alpha: 1.,
            dock_left: true,
            selected: d.row.min(rows.len() - 1),
            rows,
            hints: vec![
                ("Tab".into(), "Panel".into()),
                ("← →".into(), "Edit".into()),
                ("F2".into(), "Play".into()),
            ],
            toast: d.message.clone(),
            ..Default::default()
        })
    }
}
