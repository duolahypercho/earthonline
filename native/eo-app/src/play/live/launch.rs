//! Native client of the same supervised render_plan used by earth_restart.
//! Nothing is saved to the project. Only an explicit Apply queues a restart.
use super::*;
use eo_ui::photo::PhotoRow;
use std::path::Path;

pub(super) const PAGE: &[&str] = &["Apply and restart", "Discard staged"];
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
            "nanite-foliage",
            "nanite-groves",
            "grove-voxels",
            "cluster-models",
            "cluster-cache",
            "cluster-geometry",
            "posed-page-cull",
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
        &["hyper-tonemap", "exposure-rolloff", "agx", "hdr"],
    ),
];

struct Entry {
    key: String,
    name: &'static str,
    state: String,
    note: String,
}

#[derive(Default)]
pub(super) struct Launch {
    entries: Vec<Entry>,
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
        let options = &report["options"];
        let switches = &report["launch_switches"];
        for &(group, names) in GROUPS {
            for &name in names {
                let on = format!("--{name}");
                let off = format!("--no-{name}");
                // Match the supervisor's precedence. A fallback alias cannot
                // stage a different option or a live flag with the same key.
                let Some((key, v)) = options
                    .as_object()
                    .into_iter()
                    .flat_map(|m| m.iter())
                    .chain(
                        switches
                            .as_object()
                            .into_iter()
                            .flat_map(|m| m.iter())
                            .filter(|(k, _)| options.get(k.as_str()).is_none()),
                    )
                    .find(|(_, v)| {
                        v["switches"]
                            .as_array()
                            .is_some_and(|pair| pair.len() == 2 && pair[0] == on && pair[1] == off)
                    })
                else {
                    continue;
                };
                if v["control"] != "launch" {
                    continue;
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
                    format!("{group} · Requires {requires}")
                };
                self.entries.push(Entry {
                    key: key.clone(),
                    name,
                    state,
                    note,
                });
            }
        }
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
        self.entries.len()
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
        for e in &self.entries {
            let value = match self.staged.get(&e.key) {
                Some(true) => format!("{} → On", e.state),
                Some(false) => format!("{} → Off", e.state),
                None => e.state.clone(),
            };
            rows.push(PhotoRow::new(&e.name.replace('-', " "), value, None).note(&e.note));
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
                let key = &self
                    .entries
                    .get(row - 2)
                    .context("Select a renderer setting")?
                    .key;
                if confirm {
                    self.staged.remove(key);
                } else {
                    self.staged.insert(key.clone(), step > 0);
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
        menu.edit(path, 2, 1, false).unwrap();
        assert_eq!(
            menu.staged,
            BTreeMap::from([("software-rays-only".into(), true)])
        );
        menu.edit(path, 2, -1, false).unwrap();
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
            ("grove-voxels", true),
            ("gi-contact", true),
            ("vt-split-feedback", true),
        ] {
            let i = menu.entries.iter().position(|e| e.key == key).unwrap();
            if key == "lighting.light_shadows" {
                assert_eq!(menu.rows()[i + 2].value, "Level 32");
            }
            menu.edit(dir, i + 2, if enabled { 1 } else { -1 }, false)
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
        assert_eq!(rows[2].value, "Default");
        let cutouts = &rows[3];
        assert_eq!(cutouts.label, "sun cutout shadows");
        assert_eq!(cutouts.value, "Set Off");
        assert!(cutouts.note.as_deref().unwrap().contains("Shadows · Restart required"));
        assert_eq!(rows[4].value, "Set On");
        menu.edit(&dir, 2, 1, false).unwrap();
        menu.edit(&dir, 3, -1, false).unwrap();
        assert_eq!(menu.rows()[3].value, "Set Off → Off");
        menu.edit(&dir, 3, 1, true).unwrap();
        assert_eq!(menu.rows()[3].value, "Set Off");
        menu.edit(&dir, 3, 1, false).unwrap();
        assert_eq!(menu.rows()[3].value, "Set Off → On");
        menu.edit(&dir, 4, -1, false).unwrap();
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
}
