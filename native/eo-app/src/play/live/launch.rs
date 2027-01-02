//! Native client of the same supervised render_plan used by earth_restart.
//! Nothing is saved to the project. Only an explicit Apply queues a restart.
use super::*;
use eo_ui::photo::PhotoRow;
use std::path::Path;

pub(super) const PAGE: &[&str] = &["Apply and restart", "Discard staged", "Show"];
pub(super) const FILTER: usize = PAGE.len() - 1;
const STAGED: &str = "Staged";
const OTHER: &str = "Other renderer";
// Only renderer controls belong here. Level, process and diagnostic switches
// must never become restart actions just because they are paired CLI flags.
const GROUPS: &[(&str, &[&str])] = &[
    ("Device", &["ray-query-preview", "software-rays-only"]),
    (
        "Geometry",
        &[
            "virtual-geometry",
            "shared-geometry",
            "nanite-pages",
            "nanite-lod",
            "nanite-city",
            "nanite-displacement",
            "nanite-foliage",
            "nanite-groves",
            "grove-voxels",
            "cluster-models",
            "cluster-cache",
            "cluster-geometry",
            "posed-page-cull",
            "city-bins",
            "city-clusters",
            "cluster-hzb",
            "cluster-view",
            "cluster-fit",
            "physical-materials",
            "uv0-maps",
            "material-parallax",
        ],
    ),
    (
        "Virtual textures",
        &["vt-visible-feedback", "vt-split-feedback"],
    ),
    (
        "Shadows",
        &[
            "virtual-shadow-maps",
            "sun-cutout-shadows",
            "vsm-compact-receivers",
            "sun-clipmap",
            "keep-sun-pages",
            "rt-shadows",
            "rt-contact",
            "light-shadows",
            "light-shadow-moving",
            "headlight-shadows",
            "stable-car-shadows",
            "shadow-slope-bias",
            "z-stabilize",
            "soft-shadows",
            "cascade-blend",
            "rt-leaf-shadows",
        ],
    ),
    (
        "Direct light",
        &[
            "restir-di",
            "rt-local-lights",
            "rt-dynamic-lights",
            "rt-people-receivers",
        ],
    ),
    (
        "Diffuse",
        &[
            "rt-gi",
            "lumen",
            "lumen-screen-probes",
            "lumen-probe-visibility",
            "lumen-screen-trace",
            "lumen-surface-cache",
            "lumen-radiosity",
            "radiance-cache",
            "lumen-radiance-cache",
            "lumen-hit-cache",
            "lumen-restir-gather",
            "lumen-lite",
            "light-field",
            "lumen-haze",
            "restir-gi",
            "sharc",
            "ground-bounce",
            "ambient-volume",
            "probe-grid",
            "probe-aim-rays",
            "probe-spatial-filter",
            "gi-contact",
            "gi-stability",
            "room-contact-shade",
            "surface-lighting",
            "bounce-by-ray",
            "room-diffuse",
        ],
    ),
    (
        "Reflections",
        &[
            "rt-reflect",
            "lumen-reflections",
            "glass-rt",
            "glass-reproject",
            "glass-by-material",
            "reflected-city",
            "ray-waves",
        ],
    ),
    (
        "Path tracing",
        &["path-trace", "pt-reference", "pt-restir-di", "pt-specular"],
    ),
    (
        "Camera output",
        &[
            "hyper-tonemap",
            "exposure-rolloff",
            "agx",
            "hdr",
            "neutral-agx",
            "photo-tonemap",
            "scene-tonemap",
            "natural-grade",
        ],
    ),
];

struct Entry {
    key: String,
    name: String,
    group: &'static str,
    state: String,
    note: String,
}

#[derive(Default)]
pub(super) struct Launch {
    entries: Vec<Entry>,
    group: Option<&'static str>,
    staged: BTreeMap<String, bool>,
    host: Option<String>,
    sent: Option<String>,
    result: Option<String>,
    last: Option<Instant>,
    pub(super) generation: u64,
}

fn read(path: &Path) -> Option<Value> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(65_537)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > 65_536 {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

fn supervisor(dir: &Path) -> Option<String> {
    let host = read(&dir.join("launch.json"))?;
    if host["supervised"] != true || host["pid"] != std::process::id() {
        return None;
    }
    Some(host["launch"].as_str()?.to_owned())
}

impl Launch {
    fn discover(&mut self, report: &Value) {
        // Resolve published keys exactly as render_plan does. Live options
        // take precedence over startup aliases with the same name.
        let options = &report["options"];
        let advertised = options.as_object().into_iter().flatten().chain(
            report["launch_switches"]
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(key, _)| options.get(key.as_str()).is_none()),
        );
        let mut available = BTreeMap::new();
        for (key, v) in advertised {
            let Some([on, off]) = v["switches"].as_array().map(Vec::as_slice) else {
                continue;
            };
            let Some(name) = on.as_str().and_then(|s| s.strip_prefix("--")) else {
                continue;
            };
            if name.is_empty() || off.as_str().and_then(|s| s.strip_prefix("--no-")) != Some(name) {
                continue;
            }
            available.entry(name).or_insert((key, v));
        }
        self.entries.clear();
        for &(group, names) in GROUPS {
            for &name in names {
                if let Some((key, v)) = available.remove(name) {
                    self.register(group, name, key, v);
                }
            }
        }
        // Only the renderer's existing registries can expand this menu.
        // The wider launch census also includes map, process and debug flags.
        let fields = crate::flags::LOOK_OPTIONS
            .iter()
            .map(|(k, _)| *k)
            .chain(crate::flags::LEVEL_OPTIONS.iter().map(|(k, _)| *k))
            .collect::<std::collections::BTreeSet<_>>();
        for (name, (key, v)) in available {
            let group = if crate::flags::lumen::recognizes(&format!("--{name}")) {
                if name.starts_with("restir-") || name.starts_with("lamp-") {
                    "Direct light"
                } else {
                    "Ray lighting"
                }
            } else if fields.contains(key.as_str())
                && options.get(key).is_some()
                && key.rsplit('.').next().unwrap().replace('_', "-") == name
            {
                OTHER
            } else {
                continue;
            };
            self.register(group, name, key, v);
        }
        self.generation += 1;
    }

    fn register(&mut self, group: &'static str, name: &str, key: &str, v: &Value) {
        if v["control"] != "launch" {
            return;
        }
        let toggle = |b| if b { "On" } else { "Off" };
        let state = if let Some(level) = v["level"].as_u64().filter(|&n| n > 0) {
            format!("Level {level}")
        } else if let Some(b) = v["configured"].as_bool() {
            format!("Set {}", toggle(b))
        } else if let Some(b) = v["requested"].as_bool() {
            format!("Asked {}", toggle(b))
        } else {
            "Default".into()
        };
        let requires = v["requires"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" · ")
            })
            .unwrap_or_default();
        let note = if let Some(effect) = v["effect"].as_str() {
            format!("{group} · Restart required · {effect}")
        } else if requires.is_empty() {
            format!("{group} · Restart required · See Technology for actual use")
        } else {
            format!("{group} · Restart required · Requires {requires}")
        };
        self.entries.push(Entry {
            key: key.to_owned(),
            name: name.replace('-', " "),
            group,
            state,
            note,
        });
    }

    fn visible(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(|e| match self.group {
            None => true,
            Some(STAGED) => self.staged.contains_key(&e.key),
            Some(name) => e.group == name,
        })
    }

    pub(super) fn browse(&mut self, step: i32) {
        let groups: Vec<_> = [None, Some(STAGED)]
            .into_iter()
            .chain(
                GROUPS
                    .iter()
                    .map(|(g, _)| *g)
                    .chain(["Ray lighting", OTHER])
                    .filter(|g| self.entries.iter().any(|e| e.group == *g))
                    .map(Some),
            )
            .collect();
        let i = groups
            .iter()
            .position(|&g| g == self.group)
            .unwrap_or_default();
        self.group = groups[(i as i32 + step).rem_euclid(groups.len() as i32) as usize];
        self.generation += 1;
    }

    pub(super) fn refresh(&mut self, dir: &Path, survey: impl FnOnce() -> Value) {
        if self.last.is_none() {
            self.discover(&survey());
        }
        if self.last.is_some_and(|t| t.elapsed().as_secs() < 1) {
            return;
        }
        self.last = Some(Instant::now());
        self.host = supervisor(dir);
        let Some(result) = read(&dir.join("rendering-result.json")) else {
            return;
        };
        if self.host.as_deref().is_none_or(|id| result["launch"] != id) {
            return;
        }
        if self
            .sent
            .as_deref()
            .is_some_and(|id| result["request_id"] != id)
        {
            return;
        }
        let Some(state) = result["state"].as_str() else {
            return;
        };
        self.sent = None;
        let detail = result["error"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| {
                result["flags"]
                    .as_object()
                    .into_iter()
                    .flat_map(|m| m.iter())
                    .map(|(k, v)| format!("{k} {v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            });
        let actor = work::label(result["actor"].as_str().unwrap_or("Unknown actor"));
        self.result = Some(format!("{actor} · Restart {state} · {detail}"));
    }

    pub(super) fn len(&self) -> usize {
        self.visible().count()
    }

    pub(super) fn rows(&self) -> Vec<PhotoRow> {
        let status = if self.sent.is_some() {
            "Queued".to_owned()
        } else if self.host.is_none() {
            "Unavailable".to_owned()
        } else {
            format!("{} staged", self.staged.len())
        };
        let note = if self.host.is_none() {
            "Requires the supervised game. Use Flags for live controls."
        } else {
            "Restarts the shared game for all sessions. Review staged changes first."
        };
        let mut rows = vec![
            PhotoRow::new(PAGE[0], status, None).note(note),
            PhotoRow::new(PAGE[1], "Enter".into(), None).note(
                self.result
                    .as_deref()
                    .unwrap_or("Left stages Off · Right stages On · Enter clears one"),
            ),
        ];
        rows.push(
            PhotoRow::new(PAGE[FILTER], self.group.unwrap_or("All").into(), None)
                .note("Left or right changes category. Staged shows every pending change."),
        );
        for e in self.visible() {
            let value = match self.staged.get(&e.key) {
                Some(true) => format!("{} → On", e.state),
                Some(false) => format!("{} → Off", e.state),
                None => e.state.clone(),
            };
            rows.push(PhotoRow::new(&e.name, value, None).note(&e.note));
        }
        rows
    }

    pub(super) fn edit(&mut self, dir: &Path, row: usize, step: i32, confirm: bool) -> Result<()> {
        ensure!(self.sent.is_none(), "Waiting for the supervisor");
        match row {
            0 => {
                ensure!(confirm, "Enter restarts the shared game");
                ensure!(!self.staged.is_empty(), "No staged changes");
                let launch = self.host.as_ref().context("Use the supervised game")?;
                ensure!(
                    supervisor(dir).as_ref() == Some(launch),
                    "Game launch changed"
                );
                let now = SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
                let request_id = format!("{:032x}", now.as_nanos());
                let config = json!({"request_id":request_id, "actor":"player", "at":now.as_secs_f64(),
                    "launch":launch, "render_flags":self.staged});
                let tmp = dir.join(format!(".editor-{request_id}"));
                let mut file = std::fs::File::create_new(&tmp)?;
                let result = (|| -> Result<()> {
                    serde_json::to_writer(&mut file, &config)?;
                    file.sync_data()?;
                    std::fs::hard_link(&tmp, dir.join("restart.request"))
                        .context("Cannot queue restart. Check pending requests.")?;
                    Ok(())
                })();
                let _ = std::fs::remove_file(tmp);
                result?;
                self.sent = Some(request_id);
            }
            1 => {
                ensure!(confirm, "Enter discards staged changes");
                self.staged.clear();
            }
            _ => {
                let key = self
                    .visible()
                    .nth(
                        row.checked_sub(PAGE.len())
                            .context("Select a renderer setting")?,
                    )
                    .context("Select a renderer setting")?
                    .key
                    .clone();
                if confirm {
                    self.staged.remove(&key);
                } else {
                    self.staged.insert(key, step > 0);
                }
            }
        }
        self.generation += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_launch_only_stages_software_queries_without_flipping_a_pass() {
        let mut menu = Launch::default();
        let [force, normal] = eo_render::rt_scene::query_device::SOFTWARE;
        let mut entry = json!({"switches":[force, normal], "control":"launch","requested":false});
        crate::flags::lumen::Request::default().record_launch(force, Some(false), &mut entry);
        menu.discover(&json!({"launch_switches":{"software-rays-only":entry}}));
        assert_eq!(menu.len(), 1);
        assert!(menu.entries[0].note.contains("hardware ray queries"));
        let path = Path::new(".");
        menu.edit(path, 3, 1, false).unwrap();
        assert_eq!(
            menu.staged,
            BTreeMap::from([("software-rays-only".into(), true)])
        );
        menu.edit(path, 3, -1, false).unwrap();
        assert_eq!(
            menu.staged,
            BTreeMap::from([("software-rays-only".into(), false)])
        );
    }

    #[test]
    fn renderer_launch_stages_independent_paths_with_their_published_keys() {
        let mut menu = Launch::default();
        let option = |name: &str| json!({"switches":[format!("--{name}"),format!("--no-{name}")], "control":"launch"});
        let mut atlas = option("light-shadows");
        atlas["level"] = json!(32);
        menu.discover(&json!({
            "options": {
                "lighting.light_shadows":atlas,
                "lighting.pt_reference":option("pt-reference"),
                "ambiguous":{"control":"live"}
            },
            "launch_switches": {
                "hdr":option("hdr"), "agx":option("agx"),
                "posed-page-cull":option("posed-page-cull"),
                "nanite-displacement":option("nanite-displacement"),
                "grove-voxels":option("grove-voxels"),
                "gi-contact":option("gi-contact"),
                "vt-split-feedback":option("vt-split-feedback"),
                "ambiguous":option("reflected-city"),
                "invalid":{"switches":["--ray-waves","--no-ray-waves","--play"],"control":"launch"},
                "unrelated":option("devlogs")
            }
        }));
        let mut expected = BTreeMap::new();
        let dir = Path::new(".");
        for (key, enabled) in [
            ("lighting.light_shadows", false),
            ("hdr", true),
            ("agx", false),
            ("lighting.pt_reference", true),
            ("posed-page-cull", false),
            ("nanite-displacement", false),
            ("grove-voxels", true),
            ("gi-contact", true),
            ("vt-split-feedback", true),
        ] {
            let i = menu.entries.iter().position(|e| e.key == key).unwrap();
            if key == "lighting.light_shadows" {
                assert_eq!(menu.rows()[i + PAGE.len()].value, "Level 32");
            }
            menu.edit(dir, i + PAGE.len(), if enabled { 1 } else { -1 }, false)
                .unwrap();
            expected.insert(key.to_owned(), enabled);
        }
        assert_eq!(menu.len(), expected.len());
        assert_eq!(menu.staged, expected);
        menu.edit(dir, 1, 0, true).unwrap();
        assert!(menu.staged.is_empty());
        assert!(menu.sent.is_none());
    }

    #[test]
    fn renderer_launch_only_queues_advertised_switches_for_the_current_host() {
        let dir = std::env::temp_dir().join(format!(
            "eo-launch-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut menu = Launch::default();
        let survey = || {
            json!({
                "options": {
                    "sun_cutout_shadows":{
                        "switches":["--sun-cutout-shadows","--no-sun-cutout-shadows"],
                        "control":"launch","configured":false
                    },
                    "rt_gi":{"switches":["--rt-gi","--no-rt-gi"],"control":"launch","configured":true},
                    "dynamic":{"switches":["--lumen","--no-lumen"],"control":"live"}
                },
                "launch_switches": {
                    "nanite-pages":{"switches":["--nanite-pages","--no-nanite-pages"],"control":"launch"},
                    "virtual-shadow-maps":{"switches":["--virtual-shadow-maps","--no-vsm"],"control":"launch"},
                    "unrelated":{"switches":["--unrelated","--no-unrelated"],"control":"launch"}
                }
            })
        };
        menu.refresh(&dir, survey);
        assert_eq!(menu.len(), 3);
        let rows = menu.rows();
        assert_eq!(rows[3].value, "Default");
        let cutouts = &rows[4];
        assert_eq!(cutouts.label, "sun cutout shadows");
        assert_eq!(cutouts.value, "Set Off");
        assert!(
            cutouts
                .note
                .as_deref()
                .unwrap()
                .contains("Shadows · Restart required")
        );
        assert_eq!(rows[5].value, "Set On");
        menu.edit(&dir, 3, 1, false).unwrap();
        menu.edit(&dir, 4, -1, false).unwrap();
        assert_eq!(menu.rows()[4].value, "Set Off → Off");
        menu.edit(&dir, 4, 1, true).unwrap();
        assert_eq!(menu.rows()[4].value, "Set Off");
        menu.edit(&dir, 4, 1, false).unwrap();
        assert_eq!(menu.rows()[4].value, "Set Off → On");
        menu.edit(&dir, 5, -1, false).unwrap();
        assert!(menu.edit(&dir, 0, 1, true).is_err());
        let request = dir.join("restart.request");
        assert!(!request.exists());
        let set_host = |launch: &str| {
            std::fs::write(
                dir.join("launch.json"),
                json!({"pid":std::process::id(),"launch":launch,"supervised":true}).to_string(),
            )
            .unwrap()
        };
        set_host("game");
        menu.host = supervisor(&dir);
        assert!(menu.edit(&dir, 0, 1, false).is_err());
        set_host("other");
        assert!(menu.edit(&dir, 0, 1, true).is_err());
        set_host("game");
        std::fs::write(&request, "other writer").unwrap();
        assert!(menu.edit(&dir, 0, 1, true).is_err());
        assert_eq!(std::fs::read_to_string(&request).unwrap(), "other writer");
        std::fs::remove_file(&request).unwrap();
        menu.edit(&dir, 0, 1, true).unwrap();
        let payload = read(&request).unwrap();
        assert_eq!(payload["launch"], "game");
        assert_eq!(
            payload["render_flags"],
            json!({"nanite-pages":true,"sun_cutout_shadows":true,"rt_gi":false})
        );
        assert!(menu.edit(&dir, 0, 1, true).is_err());
        std::fs::write(
            dir.join("rendering-result.json"),
            json!({
                "request_id":payload["request_id"],"launch":"game","state":"rejected","error":"Busy"
            })
            .to_string(),
        )
        .unwrap();
        menu.last = None;
        menu.entries.clear();
        menu.refresh(&dir, survey);
        assert!(menu.result.as_ref().unwrap().contains("Busy"));
        menu.edit(&dir, 1, 1, true).unwrap();
        assert!(menu.staged.is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn renderer_launch_filters_stage_only_visible_keys_and_retain_other_groups() {
        let mut menu = Launch::default();
        let dir = Path::new(".");
        let option = |name: &str| json!({"switches":[format!("--{name}"),format!("--no-{name}")], "control":"launch"});
        menu.discover(&json!({
            "options":{
                "rt_gi":option("rt-gi"),
                "aniso_16x":option("aniso-16x"),
                "unknown":option("play"),
                "tone":{"switches":["--agx","--no-agx"], "control":"live"}
            },
            "launch_switches":{
                "city-bins":option("city-bins"),
                "probe-adapt":option("lumen-adaptive-probes"),
                "fake":option("aniso-16x"),
                "logs":option("devlogs"),
                "mode":option("play"),
                "agx":option("agx")
            }
        }));
        let first = PAGE.len();
        assert_eq!(menu.len(), 4);
        let epoch = menu.generation;
        menu.browse(1);
        assert!(menu.generation > epoch);
        assert_eq!(menu.rows()[FILTER].value, STAGED);
        assert_eq!(menu.len(), 0);
        assert!(menu.edit(dir, first, 1, false).is_err());
        for (group, label, step) in [
            ("Geometry", "city bins", 1),
            ("Diffuse", "rt gi", -1),
            ("Ray lighting", "lumen adaptive probes", 1),
            (OTHER, "aniso 16x", -1),
        ] {
            menu.browse(1);
            let rows = menu.rows();
            assert_eq!(rows[FILTER].value, group);
            assert_eq!(rows.len(), first + 1);
            assert_eq!(rows[first].label, label);
            menu.edit(dir, first, step, false).unwrap();
        }
        menu.browse(1);
        assert_eq!(menu.rows()[FILTER].value, "All");
        menu.browse(1);
        assert_eq!(menu.len(), 4);
        assert_eq!(
            menu.staged,
            BTreeMap::from([
                ("city-bins".to_string(), true),
                ("rt_gi".to_string(), false),
                ("probe-adapt".to_string(), true),
                ("aniso_16x".to_string(), false)
            ])
        );
        menu.edit(dir, first, 1, true).unwrap();
        assert_eq!(menu.len(), 3);
        assert!(!menu.staged.contains_key("city-bins"));
        menu.browse(-1);
        assert_eq!(menu.len(), 4);
        menu.browse(1);
        menu.edit(dir, 1, 0, true).unwrap();
        assert_eq!(menu.len(), 0);
        assert!(menu.staged.is_empty());
        assert!(menu.sent.is_none());
    }
}
