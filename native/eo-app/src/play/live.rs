//! One optional local editor in the play window. Only the render thread
//! mutates the scene. Reply after present, never wait on a client.
mod bridge;
mod control;
mod editor;
mod frame;
mod panel;
#[cfg(test)]
mod tests;

use super::window::{WEATHER_CYCLE, weather_label};
use anyhow::{Context, Result, bail, ensure};
use editor::{Patch, Scene};
use eo_render::{camera::Camera, look::LookGpu, wgpu};
use panel::PAGES;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc;
use std::time::{Instant, SystemTime};

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Status {
        actor: String,
    },
    Assets {
        actor: String,
        prefix: Option<String>,
        offset: Option<usize>,
    },
    Features {},
    Frame {
        revision: Option<String>,
    },
    Memory {},
    Logs {
        after: Option<u64>,
        limit: Option<usize>,
    },
    Events {
        after: Option<u64>,
    },
    Edit {
        actor: String,
        action: Action,
        revision: String,
        request: String,
        changes: Option<Patch>,
        id: Option<u64>,
    },
}
#[derive(Debug, Deserialize, Copy, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Action {
    Play,
    Activate,
    Apply,
    Preview,
    Undo,
    Redo,
}

struct Request {
    command: Command,
    deadline: Instant,
    reply: mpsc::Sender<Result<Reply>>,
}
struct Reply {
    data: Value,
    image: Option<frame::Readback>,
}
struct Pending {
    request: Request,
    data: Value,
    image: Option<Result<frame::Readback>>,
}

pub(super) struct Session {
    _server: bridge::Server,
    inbox: mpsc::Receiver<Request>,
    enabled: bool,
    scene: Scene,
    pending: Vec<Pending>,
    actors: BTreeMap<String, Instant>,
    drawer: panel::Drawer,
    frame: u64,
    stats: Value,
    player: Value,
    control: Option<control::Control>,
    vehicles: Vec<(eo_player::vehicle::VehicleModel, editor::Object)>,
    activated: usize,
    city_lights: Option<u32>,
    seen: VecDeque<(String, String, String, Value)>,
    started: Option<Instant>,
    test_seconds: Option<u64>,
}

impl Session {
    pub(super) fn timed_test(&self) -> bool {
        self.test_seconds.is_some()
    }

    pub(super) fn test_finished(&self) -> bool {
        self.started
            .zip(self.test_seconds)
            .is_some_and(|(t, seconds)| t.elapsed().as_secs() >= seconds)
    }

    pub(super) fn from_env() -> Result<Option<Self>> {
        let enabled = match std::env::var("EO_LIVE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("off") => return Ok(None),
            Ok("read") => false,
            Ok("edit") => true,
            _ => bail!("EO_LIVE must be read, edit or off"),
        };
        let dir = std::env::var_os("EO_LIVE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                    .join(".cache/earth-online/performance")
            });
        let (server, inbox) = bridge::Server::bind(&dir)?;
        let launch = format!(
            "{:x}",
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)?
                .as_nanos()
        );
        Ok(Some(Self {
            _server: server,
            inbox,
            enabled,
            scene: Scene::new(launch),
            pending: vec![],
            actors: BTreeMap::new(),
            drawer: panel::Drawer {
                distance: 9,
                ..Default::default()
            },
            frame: 0,
            stats: Value::Null,
            player: Value::Null,
            control: None,
            vehicles: Vec::new(),
            activated: 0,
            city_lights: None,
            seen: VecDeque::new(),
            started: None,
            test_seconds: std::env::var("EO_LIVE_TEST_SECONDS")
                .ok()
                .map(|n| n.parse())
                .transpose()?,
        }))
    }

    fn touch(&mut self, actor: &str) -> Result<()> {
        ensure!(
            actor.len() == 32 && actor.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid session"
        );
        self.actors.retain(|_, v| v.elapsed().as_secs() < 120);
        if self.actors.len() < 128 || self.actors.contains_key(actor) {
            self.actors.insert(actor.to_owned(), Instant::now());
        }
        Ok(())
    }

    fn execute(
        &mut self,
        cmd: &Command,
        look: &LookGpu,
        frozen: bool,
        position: [f32; 3],
    ) -> Result<Value> {
        Ok(match cmd {
            Command::Status { actor } => {
                self.touch(actor)?;
                json!({"actor":actor,"recent_sessions":self.actors.len(),"editable":self.enabled&&!frozen,
                    "frozen":frozen,"values":self.scene.values,"placement_m":position,"player":self.player,
                    "assets":self.scene.catalog.models.len(),"devlogs":eo_render::devlog::enabled()})
            }
            Command::Assets {
                actor,
                prefix,
                offset,
            } => {
                self.touch(actor)?;
                let keys = self
                    .scene
                    .catalog
                    .models
                    .keys()
                    .filter(|k| k.starts_with(prefix.as_deref().unwrap_or("")))
                    .collect::<Vec<_>>();
                let start = offset.unwrap_or_default().min(keys.len());
                let end = (start + 128).min(keys.len());
                json!({"assets":&keys[start..end],"total":keys.len(),"next":(end<keys.len()).then_some(end),"missing":self.scene.catalog.missing})
            }
            Command::Features {} => {
                json!({"panels":PAGES,"boolean":editor::FLAGS,"hour":"0 <= hour < 24","fov":"25-110 degrees or null",
                "weather":WEATHER_CYCLE.map(weather_label),"panel":"page name or null to close",
                "paused":"boolean, suspend local simulation while editing","master":"0-1","music":"0-1",
                "model_options":{"hidden":"boolean","clip":"person only, walk/idle/talk/phone","phase":"person only, 0 to 1 freezes clip, null to play"},
                "light.<id>":{"position":"[x,y,z] metres","candela":"0-100000","kelvin":"2000-12000","range":"0.5-100 metres","limit":self.scene.light_limit,
                    "kind":"point, existing night-light gather. Delete with null."},
                "object.<id>":{"asset":"exact earth_assets key","position":"[x,y,z] metres, see placement_m","yaw":"optional degrees +/-360","scale":"optional 0.1 .. 10","color":"optional RRGGBB"},
                "delete":"set object.<id> to null","instances":"visual, session only, up to 512","change_limit":64,
                "activation":"earth_activate transfers one stock-size sedan, sedanLuxe, deliveryVan or compactHatch to gameplay for the rest of this run. Walk up and press F to drive.",
                "play":"earth_play accepts forward and right inputs (-1..1), turn (degrees/s, positive left), duration_ms up to 1000. Local input takes priority.",
                "rebuild":"New Rust, shader source, pipeline layouts and assets outside the loaded library require a build or reload."})
            }
            Command::Events { after } => {
                let n = after.unwrap_or_default();
                json!({"next":self.scene.version,"gap":self.scene.events.front().is_some_and(|e|e["id"].as_u64().unwrap()>n.saturating_add(1))||n>self.scene.version,
                    "events":self.scene.events.iter().filter(|e|e["id"].as_u64().unwrap()>n).collect::<Vec<_>>()})
            }
            Command::Frame { revision } => {
                ensure!(
                    revision
                        .as_ref()
                        .is_none_or(|r| *r == self.scene.revision()),
                    "scene changed, refresh revision"
                );
                json!({})
            }
            Command::Edit {
                actor,
                action,
                request,
                revision,
                changes,
                id,
            } => {
                self.touch(actor)?;
                ensure!(
                    !request.is_empty() && request.len() <= 64,
                    "invalid request id"
                );
                let fingerprint = format!("{cmd:?}");
                if let Some((_, _, prior, reply)) = self
                    .seen
                    .iter()
                    .find(|(a, r, _, _)| a == actor && r == request)
                {
                    ensure!(
                        prior == &fingerprint,
                        "request id already used for another edit"
                    );
                    let mut reply = reply.clone();
                    reply["replayed"] = json!(true);
                    return Ok(reply);
                }
                ensure!(
                    *action == Action::Preview || (self.enabled && !frozen),
                    "edits require live edit mode, exit pause or photo mode"
                );
                let patch = match action {
                    Action::Play => {
                        ensure!(
                            self.scene.values["paused"] == false,
                            "resume simulation before moving"
                        );
                        let input = changes.as_ref().context("provide movement")?;
                        self.move_player(actor, revision, input)?;
                        input.clone()
                    }
                    Action::Activate => {
                        let key = changes
                            .as_ref()
                            .and_then(|p| p.get("object"))
                            .and_then(Value::as_str)
                            .context("provide object key")?;
                        self.activate(actor, revision, key)?;
                        Patch::from([(key.to_owned(), Value::Null)])
                    }
                    Action::Apply | Action::Preview => {
                        let patch = changes.as_ref().context("missing changes")?;
                        if *action == Action::Preview {
                            self.scene.check(revision, patch)?;
                            return Ok(json!({"valid":true,"would_change":patch}));
                        }
                        self.scene.apply(actor, revision, patch)?;
                        patch.clone()
                    }
                    Action::Undo | Action::Redo => {
                        self.scene
                            .revert(actor, revision, *action == Action::Redo, *id)?
                    }
                };
                if patch.contains_key("panel") {
                    self.drawer.row = 0;
                }
                editor::send(look, &patch);
                let data = json!({"applied":patch,"change":(*action!=Action::Play).then_some(self.scene.version),"revision":self.scene.revision(),"actor":actor});
                if self.seen.len() >= 256 {
                    self.seen.pop_front();
                }
                self.seen
                    .push_back((actor.clone(), request.clone(), fingerprint, data.clone()));
                data
            }
            _ => bail!("unknown game request"),
        })
    }

    pub(super) fn begin(
        &mut self,
        look: &LookGpu,
        cam: &mut Camera,
        cw: &eo_player::world::CollisionWorld,
        player: &eo_player::Player,
        audio: &mut crate::audio::AudioRuntime,
        lib: Option<&eo_agents::library::Library>,
        frozen: bool,
    ) {
        if let Some(lib) = lib {
            self.scene.catalog.load(lib);
        }
        let first = self.inbox.try_recv().ok();
        let city = *self
            .city_lights
            .get_or_insert_with(|| look.sky.lamp_count());
        self.scene.light_limit = eo_render::sky::LAMP_CAP
            .saturating_sub(city + eo_render::sky::SIGNAL_LIGHT_CAP)
            .min(64) as usize;
        if frozen {
            self.control = None;
        }
        if first.is_some() {
            self.player = json!({"feet":player.position(cw).to_array(),"mode":format!("{:?}",player.mode),
                "vehicles":player.vehicles.len(),"yaw":player.yaw,"activated":self.activated});
        }
        if first.is_some()
            || !self.drawer.keys.is_empty()
            || self.drawer.page(&self.scene).is_some()
        {
            self.scene.sync(look, audio.live_mix(None));
            let front = cam.eye + cam.forward() * self.drawer.distance as f32;
            let y = cw.surface_below(front.x as f64, front.z as f64, cam.eye.y as f64 + 1.);
            let position = [front.x, y as f32, front.z];
            while let Some(key) = self.drawer.keys.pop_front() {
                if frozen {
                    continue;
                }
                self.drawer.message = self
                    .navigate(key, look, position)
                    .err()
                    .map(|e| e.to_string());
            }
            let mut next = first;
            for _ in 0..40 {
                let Some(request) = next.take().or_else(|| self.inbox.try_recv().ok()) else {
                    break;
                };
                if Instant::now() >= request.deadline {
                    continue;
                }
                match self.execute(&request.command, look, frozen, position) {
                    Err(e) => {
                        let _ = request.reply.send(Err(e));
                    }
                    Ok(mut data) => {
                        if data.get("revision").is_none() {
                            data["revision"] = json!(self.scene.revision());
                        }
                        let capture = matches!(request.command, Command::Frame { .. });
                        self.pending.push(Pending {
                            request,
                            data,
                            image: None,
                        });
                        // A readback must show exactly the acknowledged revision.
                        if capture {
                            break;
                        }
                    }
                }
            }
            let levels = ["master", "music"].map(|k| self.scene.values[k].as_f64().unwrap() as f32);
            audio.live_mix(Some(levels));
        }
        if !frozen && let Some(fov) = self.scene.values.get("fov").and_then(Value::as_f64) {
            cam.fov_y_deg = fov as f32;
        }
    }

    pub(super) fn upload(&mut self, look: &LookGpu, queue: &wgpu::Queue) {
        if std::mem::take(&mut self.scene.lights_dirty) {
            let lamps = self
                .scene
                .lights
                .values()
                .map(editor::Light::lamp)
                .collect::<Vec<_>>();
            look.sky
                .set_editor_lights(queue, self.city_lights.unwrap(), &lamps);
        }
    }

    pub(super) fn paused(&self) -> bool {
        self.scene.values.get("paused").and_then(Value::as_bool) == Some(true)
    }

    pub(super) fn append(&self, out: &mut Vec<eo_agents::GpuAgent>, time: f64) {
        out.extend(
            self.scene
                .objects
                .values()
                .filter(|obj| !obj.hidden)
                .map(|obj| obj.instance(&self.scene.catalog, time)),
        );
    }

    pub(super) fn capture(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        surface: &wgpu::Texture,
    ) {
        for p in &mut self.pending {
            if matches!(p.request.command, Command::Frame { .. }) {
                p.image = Some(frame::Readback::record(device, enc, surface));
            }
        }
    }

    pub(super) fn presented(
        &mut self,
        frame: u64,
        cam: &Camera,
        config: &wgpu::SurfaceConfiguration,
        perf: &crate::perf_log::LivePerfTracker,
    ) -> bool {
        self.frame = frame;
        if !self.pending.is_empty() || self.drawer.page(&self.scene).is_some() {
            self.stats = perf.live_sample();
        }
        for mut p in self.pending.drain(..) {
            p.data["presented_frame"] = json!(frame);
            p.data["presented_revision"] = json!(self.scene.revision());
            if matches!(
                p.request.command,
                Command::Status { .. } | Command::Frame { .. }
            ) {
                p.data["viewport"] = json!([config.width, config.height]);
                p.data["camera"] = json!({"eye_m":cam.eye.to_array(),"forward":cam.forward().to_array(),"fov_y_deg":cam.fov_y_deg});
                p.data["performance"] = self.stats.clone();
            }
            let _ = p.request.reply.send(p.image.transpose().map(|image| Reply {
                data: p.data,
                image,
            }));
        }
        let t = self.started.get_or_insert_with(|| {
            eprintln!("Earth live READY");
            Instant::now()
        });
        self.test_seconds
            .is_some_and(|s| t.elapsed().as_secs() >= s)
    }
}
