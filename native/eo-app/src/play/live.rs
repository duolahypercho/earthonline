//! One optional local editor in the play window. Only the render thread
//! mutates the scene. Reply after present, never wait on a client.
mod bridge;
mod city_stream;
mod control;
mod editor;
mod import;
mod frame;
mod hot;
mod materials;
mod paint;
mod panel;
mod paging_proof;
mod diagnostics;
mod launch;
mod coverage;
mod properties;
mod work;
mod record;
mod region_clusters;
mod settings;
mod vehicles;
mod breakaway;
mod cars;
mod walk;
pub(super) use walk::WALK_DT;
#[cfg(test)]
mod tests;

pub(super) use control::PlanetInput;
use super::window::{WEATHER_CYCLE, weather_label};
use crate::live_surfaces;
use anyhow::{Context, Result, bail, ensure};
use editor::{Patch, Scene};
use eo_render::{camera::Camera, look::LookGpu, wgpu};
use panel::PAGES;
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc;
use std::time::{Instant, SystemTime};

pub(super) fn editor_tabs() -> impl Iterator<Item = &'static str> {
    PAGES.iter().map(|(name, _)| *name)
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Status {
        actor: String,
        #[serde(default)]
        include_features: bool,
    },
    Assets {
        actor: String,
        prefix: Option<String>,
        offset: Option<usize>,
    },
    Features {},
    VehicleImport {
        actor: String,
        action: import::Step,
        name: String,
        #[serde(default)]
        files: Vec<std::path::PathBuf>,
        length_m: Option<f64>,
        #[serde(default)]
        parts: BTreeMap<String, String>,
    },
    Benchmark {
        actor: String,
        action: hot::bench::Action,
        options: hot::bench::Options,
    },
    Record {
        actor: String,
        action: record::Operation,
        source: Option<record::Source>,
        mode: Option<record::Mode>,
        seconds: Option<u32>,
        generation: Option<u64>,
    },
    Reload {
        actor: String,
        action: hot::Action,
        worktree: Option<std::path::PathBuf>,
        sources: Option<hot::Sources>,
        benchmark: Option<hot::bench::Auto>,
        generation: Option<u64>,
    },
    Frame {
        revision: Option<String>,
        #[serde(default)]
        native_frame: bool,
        lamp_edit: Option<LampEdit>,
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

/// One private lamp proof can ask for the very submission which applies an
/// edit. It must follow the normal apply, ownership and event journal path.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LampEdit {
    actor: String,
    request: String,
    changes: Patch,
}

// The shared scene can admit fewer lights when the city fills the buffer.
const EDITOR_LIGHT_LIMIT: usize = 64;

impl LampEdit {
    fn apply(&self, revision: Option<&str>, isolated: bool, seen: &Receipts) -> Result<Command> {
        ensure!(isolated, "first lamp frame requires an isolated native lamp series");
        let revision = revision.context("first lamp frame needs a pinned scene")?;
        ensure!(!seen.iter().any(|(a, r, _, _)| a == &self.actor && r == &self.request),
            "cannot recapture an already submitted lamp edit");
        let target = self.changes.get("object.receiver").context("missing lamp receiver")?;
        ensure!(self.changes.len() <= 1 + EDITOR_LIGHT_LIMIT
            && self.changes.keys().all(|k| k == "object.receiver" || k.starts_with("light."))
            && (target.is_null() || (target["asset"].as_str().is_some_and(|s| s.starts_with("person/"))
                && target["clip"] == "walk")), "expected a walking receiver and at most {EDITOR_LIGHT_LIMIT} point lights");
        Ok(Command::Edit {
            actor: self.actor.clone(),
            action: Action::Apply,
            revision: revision.to_owned(),
            request: self.request.clone(),
            changes: Some(self.changes.clone()),
            id: None,
        })
    }
}

#[test]
fn lamp_first_frame_requires_pinned_isolated_unreplayed_staging() {
    let mut edit = LampEdit {
        actor: "only".into(),
        request: "edit".into(),
        changes: Patch::from([
            ("object.receiver".into(), json!({"asset":"person/1-a","clip":"walk"})),
            ("light.study".into(), Value::Null),
        ]),
    };
    let mut seen = Receipts::new();
    assert!(edit.apply(None, true, &seen).is_err());
    assert!(edit.apply(Some("scene-1"), false, &seen).is_err());
    let cmd = edit.apply(Some("scene-1"), true, &seen).unwrap();
    assert!(matches!(cmd, Command::Edit {
        actor, action: Action::Apply, revision, request, changes: Some(fields), id: None
    } if actor == "only" && request == "edit" && revision == "scene-1" && fields == edit.changes));
    for i in 1..EDITOR_LIGHT_LIMIT {
        edit.changes.insert(format!("light.study{i}"), Value::Null);
    }
    assert!(edit.apply(Some("scene-1"), true, &seen).is_ok());
    edit.changes.insert("light.extra".into(), Value::Null);
    assert!(edit.apply(Some("scene-1"), true, &seen).is_err());
    edit.changes.retain(|key, _| key == "object.receiver");
    edit.changes.insert("hour".into(), json!(7));
    assert!(edit.apply(Some("scene-1"), true, &seen).is_err());
    edit.changes.remove("hour");
    edit.changes.insert("object.receiver".into(), Value::Null);
    assert!(edit.apply(Some("scene-1"), true, &seen).is_ok());
    seen.push_back(("only".into(), "edit".into(), String::new(), Value::Null));
    assert!(edit.apply(Some("scene-2"), true, &seen).is_err());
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

/// A paired editor survey can inspect only its own mapped camera copy.
/// Check the submitted identity even when the last consumed copy is older.
fn paired_nanite_survey(
    pending: &[Pending], frame: u64, revision: &str, runtime: impl FnOnce() -> Value,
) -> bool {
    if !pending.iter().any(|p| matches!(p.request.command, Command::Status { include_features: true, .. })
        && p.data["revision"] == revision)
    {
        return false;
    }
    let runtime = runtime();
    let feedback = &runtime["feedback"];
    let Some(serial) = feedback["submitted_serial"].as_u64() else { return false };
    matches!(feedback["state"].as_str(), Some("measured" | "unmeasured"))
        && feedback["submitted_frame"] == frame
        && feedback["submitted_revision"] == revision
        && feedback["submitted_copy_skipped"] == false
        && feedback["consumed_serial"].as_u64().is_some_and(|s| s < serial)
        && feedback["retired_through"].as_u64().is_some_and(|s| s < serial)
}

#[cfg(test)]
#[test]
fn nanite_survey_requires_a_paired_request_and_the_current_pending_copy() {
    let request = |command| Pending {
        request: Request { command, deadline: Instant::now(), reply: mpsc::channel().0 },
        data: json!({"revision":"view-7"}),
        image: None,
    };
    let status = |include_features| request(Command::Status { actor: "editor".into(), include_features });
    let unrelated = [status(false), request(Command::Features {}),
        request(Command::Frame { revision: None, native_frame: true, lamp_edit: None })];
    assert!(!paired_nanite_survey(&unrelated, 42, "view-7", || panic!("unexpected survey")));
    let pending = [status(true)];
    assert!(!paired_nanite_survey(&pending, 42, "view-8", || panic!("stale request")));
    let runtime = json!({"feedback":{
        "state":"measured", "submitted_serial":33, "submitted_frame":42,
        "submitted_revision":"view-7", "submitted_copy_skipped":false,
        "consumed_serial":31, "retired_through":0, "source_frame":40,
    }});
    let requested = |r| paired_nanite_survey(&pending, 42, "view-7", || r);
    assert!(requested(runtime.clone()));
    let mut first = runtime.clone();
    first["feedback"]["state"] = json!("unmeasured");
    assert!(requested(first));
    for (key, value) in [
        ("submitted_frame", json!(40)), ("submitted_revision", json!("view-6")),
        ("state", json!("unavailable")), ("submitted_copy_skipped", json!(true)),
        ("consumed_serial", json!(33)), ("retired_through", json!(33)),
    ] {
        let mut stale = runtime.clone();
        stale["feedback"][key] = value;
        assert!(!requested(stale), "{key}");
    }
}

/// Only the attached renderer can establish a return. A pending jump may
/// still be presenting the previous route for several frames.
#[derive(Default)]
struct CityReturn {
    parked: bool,
    receipt: Option<Value>,
}

impl CityReturn {
    fn presented(&mut self, regional: bool, capture: impl FnOnce() -> Value) {
        if regional != self.parked {
            self.receipt = (!regional).then(capture);
            self.parked = regional;
        }
    }
}

/// An offscreen diagnostic can retain a short consecutive presentation
/// sequence, including camera cuts, even if RPCs arrive less frequently.
#[derive(Default)]
struct GroveFrames {
    history: VecDeque<Value>,
}

impl GroveFrames {
    const CAP: usize = 6;

    fn push(&mut self, frame: u64, sample: Option<Value>) {
        let Some(sample) = sample.filter(|s| s["frame"].as_u64() == Some(frame)) else {
            self.history.clear();
            return;
        };
        if self.history.back().is_some_and(|s| {
            s["frame"].as_u64().and_then(|n| n.checked_add(1)) != Some(frame)
                || s["epoch"] != sample["epoch"]
        }) {
            self.history.clear();
        }
        if self.history.len() == Self::CAP {
            self.history.pop_front();
        }
        self.history.push_back(sample);
    }
}

/// The cars' finishes by group (those of the groups that start with `group`), with their colours.
fn finishes(group: &str) -> Value {
    let groups: serde_json::Map<String, Value> = eo_agents::automotive::choose::by_group().into_iter().filter(|(g, _)| g.starts_with(group))
        .map(|(g, all)| (g.to_owned(), json!(all.iter().map(|p| json!({"name": p.name, "color": p.color})).collect::<Vec<_>>())))
        .collect();
    json!({"finishes": groups, "groups": eo_agents::automotive::choose::GROUPS})
}

type Receipts = VecDeque<(String, String, String, Value)>;

/// Resolve the original acknowledgement once, even for retries queued in
/// the same frame. An edit overwritten before submission never reached play.
fn present_edit(
    scene: &Scene,
    receipts: &mut Receipts,
    actor: &str,
    request: &str,
    data: &mut Value,
    frame: u64,
) {
    present_edit_with_cache(scene, receipts, actor, request, data, frame, || None)
}

fn present_edit_with_cache(
    scene: &Scene,
    receipts: &mut Receipts,
    actor: &str,
    request: &str,
    data: &mut Value,
    frame: u64,
    cache: impl FnOnce() -> Option<Value>,
) {
    let cached = receipts.iter_mut().rev().find(|(a, id, _, _)| a == actor && id == request);
    if data["replayed"] == true {
        if let Some((_, _, _, original)) = cached {
            *data = original.clone();
            data["replayed"] = json!(true);
        }
        return;
    }
    data["presented_frame"] = json!(frame);
    data["presented_revision"] = json!(scene.revision());
    if let Some(id) = data["change"].as_u64() {
        let event = scene.events.iter().rev().find(|e| e["id"] == id);
        if let Some(fields) = event.and_then(|e| e.get("superseded")) {
            data["superseded"] = fields.clone();
        }
        if event.is_none_or(|e| e["presented_frame"] != frame) {
            data["presented_frame"] = Value::Null;
            data["presented_revision"] = Value::Null;
            data["presentation"] = json!(if event.is_some() { "superseded" } else { "unknown" });
        } else {
            data["presentation"] = json!(if data.get("superseded").is_some() { "partial" } else { "presented" });
        }
    }
    if data["presentation"] == "presented" && data["revision"] == data["presented_revision"]
        && data["applied"].as_object().is_some_and(|fields| fields.keys().any(|k| k.starts_with("light.")))
        && let Some(snapshot) = cache()
    {
        data["world_cache"] = snapshot;
    }
    if let Some((_, _, _, original)) = cached {
        *original = data.clone();
    }
}

#[test]
fn editor_world_cache_receipt_keeps_the_first_lamp_submission_through_undo_and_retry() {
    let mut scene = Scene::new("fixture".into());
    scene.light_limit = 1;
    let lamp = Patch::from([("light.left".into(), json!({
        "position":[0.,2.,0.], "candela":800., "kelvin":3200., "range":12.
    }))]);
    let mut seen = Receipts::new();
    for frame in [10, 11] {
        let rev = scene.revision();
        let applied = if frame == 10 {
            scene.apply("alice", &rev, &lamp).unwrap()
        } else {
            scene.revert("alice", &rev, false, None).unwrap()
        };
        scene.presented(frame);
        let mut reply = json!({"change":scene.version, "applied":applied, "revision":scene.revision()});
        let id = frame.to_string();
        seen.push_back(("alice".into(), id.clone(), String::new(), reply.clone()));
        present_edit_with_cache(&scene, &mut seen, "alice", &id, &mut reply, frame,
            || Some(json!({"editor_light_resets": frame - 9})));
        assert_eq!(reply["world_cache"]["editor_light_resets"], frame - 9);
    }
    let mut retry = json!({"replayed":true});
    present_edit_with_cache(&scene, &mut seen, "alice", "10", &mut retry, 12,
        || panic!("a replay must not resample the world cache"));
    assert_eq!(retry["world_cache"]["editor_light_resets"], 1);
    assert_eq!(retry["presented_frame"], 10);
}

/// Only the isolated, timed lamp script controls draw boundaries. A
/// delayed request waits for the next real even DI bank before edit 1.
#[derive(Default)]
struct LampClock {
    next: Option<Request>,
    started: bool,
    seeded: bool,
}

impl LampClock {
    fn can_draw(&mut self, inbox: &mpsc::Receiver<Request>) -> bool {
        if self.started && self.next.is_none() {
            self.next = inbox.try_recv().ok();
        }
        !self.started || self.next.is_some()
    }

    fn simulation_step(&mut self, loaded: bool) -> f64 {
        // The library and the simulator can arrive on separate draws.
        // Post one synchronous tick once both exist to seed the feeder.
        if self.started {
            1. / 60.
        } else if loaded && !self.seeded {
            self.seeded = true;
            eo_sim::consts::FIXED_STEP_S
        } else {
            0.
        }
    }
}

#[test]
fn lamp_clock_waits_for_each_draw_and_seeds_after_both_loaders() {
    let mut clock = LampClock::default();
    let (tx, rx) = mpsc::channel();
    assert!(clock.can_draw(&rx));
    assert_eq!(clock.simulation_step(false), 0.);
    assert_eq!(clock.simulation_step(true), eo_sim::consts::FIXED_STEP_S);
    assert_eq!(clock.simulation_step(true), 0.);
    clock.started = true;
    assert!(!clock.can_draw(&rx));
    for id in 1..=2 {
        tx.send(Request {
            command: Command::Events { after: Some(id) },
            deadline: Instant::now(),
            reply: mpsc::channel().0,
        }).unwrap();
    }
    for id in 1..=2 {
        assert!(clock.can_draw(&rx));
        assert!(clock.can_draw(&rx));
        assert!(matches!(clock.next.take().unwrap().command, Command::Events { after: Some(n) } if n == id));
        assert_eq!(clock.simulation_step(true), 1. / 60.);
    }
    assert!(!clock.can_draw(&rx));
}

pub(super) struct Session {
    pub(super) offscreen: bool,
    city_return: CityReturn,
    grove_frames: Option<GroveFrames>,
    /// The engine's state folder; its own checkout is under it.
    dir: std::path::PathBuf,
    materials: Option<materials::Upload>,
    recording: record::Recorder,
    walk: Option<Box<walk::Trial>>,
    previews: Option<hot::Previews>,
    _server: bridge::Server,
    inbox: mpsc::Receiver<Request>,
    lamp_clock: LampClock,
    enabled: bool,
    scene: Scene,
    launch_ns: u128,
    pending: Vec<Pending>,
    actors: BTreeMap<String, Instant>,
    drawer: panel::Drawer,
    diagnostics: diagnostics::Diagnostics,
    coverage: coverage::Coverage,
    properties: properties::Properties,
    work: work::Work,
    imports: import::Imports,
    frame: u64,
    stats: Value,
    player: Value,
    control: Option<control::Control>,
    look_frame: Option<control::LookFrame>,
    look_hour: Option<f64>,
    vehicles: Vec<(String, editor::Object)>,
    activated: usize,
    cars: cars::Cars,
    city_lights: Option<u32>,
    /// (scene version, when) the placed plants were last handed to the props.
    plants_synced: Option<(u64, Instant)>,
    roofs: editor::Roofs,
    seen: Receipts,
    started: Option<Instant>,
    test_seconds: Option<u64>,
    test_agents_from: Option<Instant>,
    paging_check: Option<Box<paging_proof::Check>>,
    /// (`EO_LIVE_RESUME`, opt-in) on-foot pose saved by the previous live process.
    resume: Option<ResumePose>,
}

struct ResumePose {
    layer: Option<eo_data::scoped::Layer>,
    feet: glam::DVec3,
    yaw: f64,
    pitch: Option<f64>,
    first_person: bool,
    // Only complete on-foot receipts can bootstrap the editor before the first tick.
    // Legacy snapshots still work through the ordinary post-view transfer.
    startup_pause: Option<bool>,
}

// Keep pose number tokens until conversion. A default serde_json Value can
// round a coordinate to an adjacent f64 on input.
type SnapshotFields<'a> = BTreeMap<String, &'a RawValue>;

fn snapshot_number(raw: &RawValue) -> Option<f64> {
    let number = raw.get().parse::<f64>().ok()?;
    number.is_finite().then_some(number)
}

fn snapshot_vec3(raw: &RawValue) -> Option<[f64; 3]> {
    let [x, y, z]: [&RawValue; 3] = serde_json::from_str(raw.get()).ok()?;
    Some([snapshot_number(x)?, snapshot_number(y)?, snapshot_number(z)?])
}

fn snapshot_field<T: serde::de::DeserializeOwned>(fields: &SnapshotFields<'_>, name: &str) -> Option<T> {
    serde_json::from_str(fields.get(name)?.get()).ok()
}

/// Old snapshots only have the rendered view. An eye directly over the
/// player uses pitch alone, including in places that force first person.
/// A trailing camera adds a rest angle. New snapshots preserve input exactly.
fn legacy_pitch(camera: &RawValue, feet: &[f64; 3]) -> Option<f64> {
    let fields: SnapshotFields<'_> = serde_json::from_str(camera.get()).ok()?;
    let [x, y, z] = snapshot_vec3(fields.get("forward")?)?;
    let horizontal = x.hypot(z);
    let eye_view = fields.get("eye_m").and_then(|eye| snapshot_vec3(eye))
        .is_some_and(|eye| (eye[0] - feet[0]).hypot(eye[2] - feet[2]) < 0.02);
    let rest = if eye_view { 0. } else { eo_player::camera::on_foot::rest_elevation() };
    (horizontal > 0. || y != 0.).then(|| (-y).atan2(horizontal) - rest)
}

fn resume_pose(path: &std::path::Path) -> Result<ResumePose> {
    decode_resume_pose(&std::fs::read(path)?)
}

fn decode_resume_pose(bytes: &[u8]) -> Result<ResumePose> {
    // Retain the original validation of the entire snapshot, including
    // unused fields. Raw values alone skip range and nesting checks.
    let snapshot = serde_json::from_slice::<Value>(bytes)?;
    let layer = snapshot["values"].as_object().map(|fields| {
        let scoped = fields.iter().filter(|(key, _)| key.starts_with(settings::KEY))
            .map(|(key, value)| (key.clone(), value.clone())).collect();
        settings::layer(&Patch::new(), &scoped)
    }).transpose()?;
    let snap: SnapshotFields<'_> = serde_json::from_slice(bytes)?;
    let raw_player = snap.get("player").context("snapshot needs player")?;
    let player: SnapshotFields<'_> = serde_json::from_str(raw_player.get())?;
    let feet = player.get("feet").and_then(|v| snapshot_vec3(v))
        .context("snapshot needs finite player.feet [x,y,z]")?;
    let yaw = player.get("yaw").and_then(|v| snapshot_number(v))
        .context("snapshot needs finite player.yaw")?;
    let explicit_pitch = match player.get("pitch") {
        Some(v) => Some(snapshot_number(v).context("snapshot needs a finite numeric player.pitch")?),
        None => None,
    };
    let pitch = explicit_pitch.or_else(|| snap.get("camera").and_then(|camera| legacy_pitch(camera, &feet)));
    let first_person = snapshot_field::<bool>(&player, "first_person");
    let on_foot = snapshot_field::<String>(&player, "mode").as_deref() == Some("OnFoot")
        && snapshot_field::<u64>(&player, "activated") == Some(0)
        && snapshot_field::<bool>(&player, "temporary_view") == Some(false)
        && snapshot_field::<bool>(&player, "in_lift") == Some(false)
        && snapshot_field::<bool>(&player, "swimming") == Some(false)
        && first_person.is_some()
        && explicit_pitch.is_some_and(|p| {
            (eo_player::camera::WALK_PITCH_MIN..=eo_player::camera::WALK_PITCH_MAX).contains(&p)
        });
    let startup_pause = snap.get("values")
        .and_then(|v| serde_json::from_str::<SnapshotFields<'_>>(v.get()).ok())
        .and_then(|values| snapshot_field::<bool>(&values, "paused"))
        .filter(|_| on_foot);
    Ok(ResumePose {
        layer,
        startup_pause,
        feet: glam::DVec3::from_array(feet),
        yaw,
        pitch: pitch.map(|p| p.clamp(eo_player::camera::WALK_PITCH_MIN, eo_player::camera::WALK_PITCH_MAX)),
        first_person: first_person.unwrap_or(false),
    })
}

fn validate_prefetch_start(
    args: &crate::Args,
    opts: &super::PlayOpts,
    pending: Option<&ResumePose>,
) -> Result<()> {
    let Some(pose) = pending.filter(|_| opts.prefetch_materials) else {
        return Ok(());
    };
    pose.prefetch_pause()?;
    ensure!(opts.physics_location.is_none(), "prefetched on-foot resume conflicts with a physics location");
    ensure!(!opts.gate_drive && !opts.boat_drive && opts.ride_train.is_none() && opts.dive.is_none(),
        "prefetched on-foot resume conflicts with a driving, boat, train or dive start");
    // A bicycle start promises a bike by the spawn. Teleporting only the
    // player would strand it there. A tap script drives the first redraw.
    ensure!(!args.bicycle && args.game.tap_script == 0,
        "prefetched on-foot resume conflicts with a bicycle start or scripted taps");
    Ok(())
}

impl ResumePose {
    fn prefetch_pause(&self) -> Result<bool> {
        self.startup_pause.context(
            "prefetched resume requires an on-foot supervisor snapshot with a valid pause state",
        )
    }
}

impl Session {
    pub(super) fn validate_prefetch_start(&self, args: &crate::Args, opts: &super::PlayOpts) -> Result<()> {
        validate_prefetch_start(args, opts, self.resume.as_ref())
    }

    pub(super) fn has_resume_pose(&self) -> bool {
        self.resume.is_some()
    }

    pub(super) fn timed_test(&self) -> bool {
        self.test_seconds.is_some()
    }

    pub(super) fn test_finished(&self) -> bool {
        let Some((start, seconds)) = self.started.zip(self.test_seconds) else {
            return false;
        };
        if self.offscreen && self.enabled && std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1") {
            // Only the private release worker can signal this session. Never
            // infer completion from elapsed time or a partial set of frames.
            if self.dir.join("editor.finished").is_file() {
                return true;
            }
            if start.elapsed().as_secs() >= seconds {
                eprintln!("Earth live proof failed: editor sequence timed out");
                return true;
            }
            return false;
        }
        start.elapsed().as_secs() >= seconds
    }

    // A private release run needs a presented agent feed. A window, a disabled
    // feed or a terminal loader error must never turn an ordinary live session
    // into a waiting worker. Use the existing driver startup limit.
    fn test_ready(ready: bool, failed: bool, elapsed: u64) -> Result<bool> {
        ensure!(!failed, "agent startup failed");
        ensure!(ready || elapsed < 1800, "agent startup timed out");
        Ok(ready)
    }

    // A moving view need never settle completely. A settled view can also
    // legitimately have no tiles, including when props are disabled.
    fn test_props_ready(resident: bool, settled: bool, errors: &[String], elapsed: u64) -> Result<bool> {
        if let Some(error) = errors.first() {
            bail!("prop startup failed: {error}");
        }
        let ready = resident || settled;
        ensure!(ready || elapsed < 1800, "prop startup timed out");
        Ok(ready)
    }

    pub(super) fn from_env(allow_reload: bool) -> Result<Option<Self>> {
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
        let launch_ns = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_nanos();
        Ok(Some(Self {
            offscreen: std::env::var("EO_LIVE_OFFSCREEN").as_deref() == Ok("1"),
            city_return: CityReturn::default(),
            grove_frames: (std::env::var("EO_GROVE_FRAME_EVIDENCE").as_deref() == Ok("1"))
                .then(GroveFrames::default),
            walk: None,
            dir: dir.clone(),
            materials: None,
            recording: record::Recorder::new(
                dir,
                enabled && std::env::var("EO_LIVE_RECORD_STEP").as_deref() == Ok("1"),
            ),
            previews: (enabled && allow_reload).then(hot::Previews::default),
            _server: server,
            inbox,
            lamp_clock: LampClock::default(),
            enabled,
            scene: Scene::new(format!("{launch_ns:x}")),
            launch_ns,
            pending: vec![],
            actors: BTreeMap::new(),
            diagnostics: Default::default(),
            coverage: Default::default(),
            properties: Default::default(),
            work: Default::default(),
            drawer: panel::Drawer::new(),
            imports: Default::default(),
            frame: 0,
            stats: Value::Null,
            player: Value::Null,
            control: None,
            look_frame: None,
            look_hour: None,
            vehicles: Vec::new(),
            activated: 0,
            cars: Default::default(),
            city_lights: None,
            plants_synced: None,
            roofs: editor::Roofs::default(),
            seen: VecDeque::new(),
            started: None,
            paging_check: None,
            test_agents_from: (std::env::var("EO_LIVE_WAIT_FOR_AGENTS").as_deref() == Ok("1"))
                .then(Instant::now),
            test_seconds: std::env::var("EO_LIVE_TEST_SECONDS")
                .ok()
                .map(|n| n.parse())
                .transpose()?,
            resume: match std::env::var_os("EO_LIVE_RESUME") {
                Some(p) if !p.is_empty() => {
                    let mut pose = resume_pose(p.as_ref())?;
                    if let Some(layer) = pose.layer.take() {
                        crate::scoped_settings::resume(layer)?;
                    }
                    Some(pose)
                }
                _ => None,
            },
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

    pub(super) fn lamp_can_draw(&mut self) -> bool {
        self.lamp_clock.can_draw(&self.inbox)
    }

    pub(super) fn lamp_agent_step(
        &mut self, agents: &mut crate::agents::AgentRuntime, renderer: &eo_render::Renderer,
        base: f64, dt: f64,
    ) -> f64 {
        if !self.lamp_proof_session() {
            return dt;
        }
        agents.lock_capture_feed(Some(std::time::Duration::from_secs(10)));
        let sky = &renderer.look.sky;
        if self.lamp_clock.started {
            sky.set_clock(sky.world_time(), 1. / 60.);
        } else {
            sky.set_clock(base, 0.);
        }
        self.lamp_clock.simulation_step(agents.sim.is_some() && agents.lib.is_some())
    }

    pub(super) fn recording_dt(&mut self, d: &wgpu::Device, dt: f64, frozen: bool) -> Option<f64> {
        let dt = if self.lamp_clock.started { 1. / 60. } else { dt };
        self.recording.prepare(d, dt, frozen || self.paused())
    }

    /// A session records the game now: an A/B job would cut the film, so it waits.
    pub(super) fn recording_now(&self) -> bool {
        self.recording.busy() || self.walk_busy()
    }

    pub(super) fn recording_interrupted(&mut self) {
        self.recording.interrupted();
    }

    fn execute(
        &mut self,
        cmd: &Command,
        renderer: &mut eo_render::Renderer,
        frozen: bool,
        position: [f32; 3],
        camera: &Camera,
        planet_view: Option<(crate::planet::live::View, usize)>,
    ) -> Result<Value> {
        if !matches!(cmd, Command::Edit { .. }) {
            self.walk_guard(cmd)?;
        }
        Ok(match cmd {
            Command::Benchmark {
                actor,
                action,
                options,
            } => {
                self.touch(actor)?;
                self.previews
                    .as_mut()
                    .context("live benchmarks require an edit-enabled hot reload host")?
                    .benchmark(renderer.gpu_device(), actor, *action, options)?
            }
            Command::Record {
                actor,
                action,
                source,
                mode,
                seconds,
                generation,
            } => {
                ensure!(self.enabled, "recording requires an edit-enabled host");
                self.touch(actor)?;
                self.recording.command(
                    actor,
                    *action,
                    *source,
                    *mode,
                    *seconds,
                    *generation,
                    self.previews.as_ref(),
                )?
            }
            Command::Status { actor, .. } => {
                self.touch(actor)?;
                let recording = self.recording.has_pending();
                let restart_blocked = if self.walk_busy() {
                    Some("offscreen walk in progress")
                } else if self.resume.is_some() {
                    Some("restoring player")
                } else if recording {
                    Some("recording")
                } else if frozen {
                    Some("pause or photo mode")
                } else if self.player["temporary_view"] == true {
                    Some("fly camera, train ride or vehicle boarding")
                } else if self.activated > 0 || !self.vehicles.is_empty() {
                    Some("activated vehicles")
                } else if self.player["mode"] != "OnFoot" {
                    Some("player is riding or driving")
                } else if self.player["swimming"] == true {
                    Some("swimming")
                } else if self.player["in_lift"] == true {
                    Some("lift ride")
                } else {
                    None
                };
                json!({"actor":actor,"offscreen":self.offscreen,"recent_sessions":self.actors.len(),"editable":self.enabled&&!frozen,
                    "frozen":frozen,"screen":crate::ui::screen_report().0,"opened_by":crate::ui::screen_report().1,"values":self.scene.values,"placement_m":position,"player":self.player,
                    "recording":recording,"restart_blocked":restart_blocked,
                    "assets":self.scene.catalog.models.len() + self.scene.catalog.plants.len(),
                    // (plants and planters listed; 0 while the props load, and with --no-props)
                    "plants":self.scene.catalog.plants.len(),"imported_plant_placements":self.scene.catalog.imported.len(),
                    "devlogs":eo_render::devlog::enabled()})
            }
            Command::Assets {
                actor,
                prefix,
                offset,
            } => {
                self.touch(actor)?;
                if let Some(group) = prefix.as_deref().and_then(|p| p.strip_prefix("material/car/")) {
                    return Ok(finishes(group));
                }
                if let Some(body) = prefix.as_deref().and_then(|p| p.strip_suffix("/parts")) {
                    return self.scene.catalog.part_list(body);
                }
                if let Some(prefix) = prefix.as_deref().filter(|p| p.starts_with(materials::KEY)) {
                    return materials::page(prefix, offset.unwrap_or_default());
                }
                if let Some(prefix) = prefix.as_deref().filter(|p| p.starts_with(vehicles::KEY)) {
                    return vehicles::page(prefix, offset.unwrap_or_default());
                }
                if let Some(prefix) = prefix.as_deref().filter(|p| p.starts_with(breakaway::KEY)) {
                    return breakaway::page(prefix, offset.unwrap_or_default());
                }
                if let Some(prefix) = prefix.as_deref().filter(|p| p.starts_with(settings::READ)) {
                    return settings::page(prefix, offset.unwrap_or_default(), Some(&self.scene));
                }
                if let Some(prefix) = prefix.as_deref().filter(|p| p.starts_with(live_surfaces::READ)) {
                    return live_surfaces::page(prefix, offset.unwrap_or_default());
                }
                let mut page = self.scene.catalog.page(prefix.as_deref().unwrap_or(""), offset.unwrap_or_default());
                page["missing"] = json!(self.scene.catalog.missing);
                page
            }
            Command::VehicleImport { actor, action, name, files, length_m, parts } => {
                self.touch(actor)?;
                match action {
                    import::Step::Start => {
                        ensure!(self.enabled && !frozen, "an import needs live edit mode, out of pause and photo mode");
                        self.imports.start(import::Ask { actor: actor.clone(), files: files.clone(), name: name.clone(), length_m: *length_m, parts: parts.clone() })?
                    }
                    import::Step::Status => self.imports.status(name)?,
                }
            }
            Command::Features {} => {
                let mut features = json!({"panels":PAGES,"boolean":crate::flags::names().collect::<Vec<_>>(),"hour":"0 <= hour < 24","fov":"25-110 degrees or null",
                "weather":WEATHER_CYCLE.map(weather_label),"panel":"page name or null to close",
                "flags":{"actions":["on","off","toggle"],"prefix":"optional name prefix matching live fields or CLI parameters, e.g. cloud, lamp, wet; empty, all or * selects every flag",
                    "controller":"set flags to on, off or toggle, or {action, prefix}; expands to the live boolean fields in one undoable change",
                    "parameters":"actual CLI parameter keys are accepted too: --fog / --no-fog, --contact-shadows / --no-contact-shadows, ... with a boolean value"},
                "paused":"boolean, suspend local simulation while editing","master":"0-1","music":"0-1",
                "model_options":{"hidden":"boolean","live_pose":{"scope":"object","default":false,"type":"boolean","requires":"person/* with live_pose in earth_assets, --npc-hero and --people-live-pose","fallback":"ordinary clip when the renderer cannot claim the pose. See rendering.placed_poses."},"clip":"person only, walk/idle/talk/phone","phase":"person only, 0 to 1 freezes clip, null to play"},
                "light.<id>":{"position":"[x,y,z] metres","candela":"0-100000","kelvin":"2000-12000","range":"0.5-100 metres","limit":self.scene.light_limit,
                    "kind":"point, existing night-light gather. Delete with null."},
                "object.<id>":{"asset":"exact earth_assets key","position":"[x,y,z] metres, see placement_m","yaw":"optional degrees +/-360","scale":"optional 0.1 .. 10","color":"optional RRGGBB, not on plants","finish":"vehicles, optional metallic, gloss, pearl or satin","lamps":"vehicles, optional list of brake, headlamps, left, right, reverse, warning"},
                "plant_options":{"assets":"plant/<name> and planter/<name>, earth_assets gives each one's height_m and crown_m",
                    "height_m":"metres, default the model's own; 0.1 .. 10 times it, instead of scale",
                    "on":"object id of a planter/ object the plant stands in; position is then [x,0,z] metres from its soil centre, default [0,0,0]",
                    "wind":"boolean, default: moves unless something solid is over it"},
                "materials":materials::features(),
                "vehicles":vehicles::features(),
                "breakaway":breakaway::features(),
                "settings":settings::features(),
                "surfaces":live_surfaces::features(),
                "delete":"set object.<id> to null","instances":"visual, session only, up to 512","change_limit":128,
                "activation":"earth_activate transfers one stock-size sedan, sedanLuxe, deliveryVan or compactHatch to gameplay for the rest of this run. Walk up and press F to drive.",
                "play":"earth_play accepts forward and right inputs (-1..1), turn (degrees/s, positive left), duration_ms up to 1000. Local input takes priority. With --planet, a grounded on-foot player can send input.planet city with duration_ms 0 to open the SF fly camera. Wait for planet.view city before choosing a region. With the fly camera active, input.planet accepts land/fly/sf/player or a mounted region1 through region4 with duration_ms 0, walk for 1-1000 ms while walking, or look for 1-1000 ms while flying or walking with turn (left positive) and/or pitch (up positive), each +/-180 degrees/s.",
                "player_look":"Offscreen hosts only. For a stationary on-foot turn, send only look_frame from your latest status, turn (nonzero, +/-180 degrees/s), and duration_ms (1-1000). Scheduling permits one automatic hour update. Daylight continues during the pulse. Wait for a fresh look_frame before the next pulse.",
                "recording":{"enabled":self.enabled,"step_enabled":self.recording.allow_step,
                "sources":if self.previews.is_some(){vec!["preview","window"]}else{vec!["window"]},
                "fps":60,"max_seconds":30,"format":"H.264 MP4, no audio","flow":"earth_record_start then earth_record_status, earth_record_frame for review. Step mode affects shared play timing."},
                "benchmark":{"enabled":self.previews.is_some(),"gpu_timestamps":renderer.gpu_device().features().contains(wgpu::Features::TIMESTAMP_QUERY),
                    "scope":"Private preview estimates. No full benchmark or game launch. GPU trials wait during recording.",
                    "flow":"earth_watch with optional benchmark asset, selection or shader. earth_preview_status returns model counts and latest result. earth_benchmark_asset, selection, stress, shader, pin, compare, status, cancel use the same session."},
                "hot_reload":{"enabled":self.previews.is_some(),"shaders":eo_render::reload::modules(),
                    "sources":{"shaders":["look_post.wgsl"],"models":[{"file":"tmp/item.glb","albedo":"tmp/base.png","normal":"tmp/n.png","orm":"tmp/orm.png","scale":1,"yaw":0}]},
                    "model":"Static GLB or texture swatch. Optional position [x,y,z] in metres. PNG and baseline JPEG. Paths relative to a registered checkout.",
                    "flow":"earth_watch then earth_preview_status and earth_preview_frame. Private until earth_show_preview. Escape restores play.",
                    "game_target":{"enabled":eo_render::live_game::enabled() && renderer.live_game_compiler().is_some(),"active":renderer.live_game_active(),
                        "sources":{"shaders":["look_sky.wgsl"],"target":"game"},
                        "passes":["city classes (with the traced G-buffer twins)","sky","post (not cinematic or photo finish)"],
                        "preview_only":["agents","props","preview models"],
                        "flow":"Start with EO_LIVE=edit EO_LIVE_GAME=1. earth_watch with target game swaps the play frame's own pipelines at a frame boundary once compiled; earth_frame shows it with RT, water and history. Errors keep the last good version; earth_unwatch restores the host."}},
                "rebuild":"Rust, new pipeline layouts and modules outside hot_reload.shaders require a build or reload."});
                // (apart: one more entry is past the macro's recursion limit)
                features["planting.<id>"] = editor::planting_features();
                features["paired_renderer_status"] = json!(true);
                features["parts"] = json!({"object.<id>.parts.<part or role>":"a finish name, a colour RRGGBB, both, or null for the detected one; one placed car, and wins over its body's","vehicle.<name>.parts.<part or role>":"the same for every car of a body","list":"earth_assets prefix vehicle/<name>/parts gives a body's roles; prefix material/car/ every finish by group"});
                features["slow_spots"] = json!("false off; true or a number of ms (0.1-1000, true is 10): write a record where 30 frames in a row take longer (slow_spots.py)");
                features
            }
            Command::Reload {
                actor,
                action,
                worktree,
                sources,
                benchmark,
                generation,
            } => {
                self.touch(actor)?;
                ensure!(
                    !frozen
                        || !matches!(action, hot::Action::ShowPreview | hot::Action::PreviewFrame),
                    "exit pause or photo mode for live rendering"
                );
                let f = camera.forward();
                let anchor = camera.eye + f * 4.;
                let angle = (-f.x).atan2(-f.z).to_degrees();
                self.previews
                    .as_mut()
                    .context("hot reload requires edit mode and no --no-hot-reload")?
                    .command(
                        renderer,
                        actor,
                        *action,
                        worktree,
                        sources,
                        *benchmark,
                        *generation,
                        anchor.to_array(),
                        angle,
                    )?
            }
            Command::Events { after } => {
                let n = after.unwrap_or_default();
                json!({"next":self.scene.version,"gap":self.scene.events.front().is_some_and(|e|e["id"].as_u64().unwrap()>n.saturating_add(1))||n>self.scene.version,
                    "events":self.scene.events.iter().filter(|e|e["id"].as_u64().unwrap()>n).collect::<Vec<_>>()})
            }
            Command::Frame { revision, native_frame, lamp_edit } => {
                ensure!(
                    revision
                        .as_ref()
                        .is_none_or(|r| *r == self.scene.revision()),
                    "scene changed, refresh revision"
                );
                if let Some(edit) = lamp_edit {
                    let isolated = *native_frame && self.pending.is_empty() && self.lamp_proof_session()
                        && !frozen && !self.paused() && self.drawer.page(&self.scene).is_none()
                        && renderer.planet_scene().is_none() && renderer.light_samples.get().is_some();
                    let apply = edit.apply(revision.as_deref(), isolated, &self.seen)?;
                    let receipt = self.execute(&apply, renderer, frozen, position, camera, planet_view)?;
                    // begin() pins this command as the last one in the batch.
                    // upload() and capture() now see the new revision together.
                    json!({"first_edit":receipt})
                } else {
                    json!({})
                }
            }
            Command::Edit {
                actor,
                action,
                request,
                revision,
                changes,
                id,
            } => {
                if !self.walk_busy() {
                    self.touch(actor)?;
                }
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
                self.walk_guard(cmd)?;
                // closing the screen is the one edit a paused or frozen game takes
                let closes = *action == Action::Apply && changes.as_ref().is_some_and(crate::ui::closes_a_screen);
                ensure!(
                    *action == Action::Preview || (self.enabled && (!frozen || closes)),
                    "edits require live edit mode, exit pause or photo mode"
                );
                if closes {
                    crate::ui::ask_close();
                }
                let patch = match action {
                    Action::Play if changes.as_ref().is_some_and(|p| p.contains_key("walk_trial")) => {
                        let input = changes.as_ref().context("missing trial request")?;
                        ensure!(id.is_none() && renderer.planet_scene().is_none() && !renderer.live_game_active()
                            && renderer.trace_camera_supported(), "requires active city gameplay");
                        self.queue_walk(actor, revision, request, input)?;
                        input.clone()
                    }
                    Action::Play => {
                        ensure!(
                            self.scene.values["paused"] == false,
                            "resume simulation before moving"
                        );
                        let input = changes.as_ref().context("provide movement")?;
                        if input.contains_key("look_frame") {
                            self.turn_player(actor, revision, input, camera, planet_view)?;
                        } else {
                            self.move_player(actor, revision, input, planet_view)?;
                        }
                        self.look_frame = None;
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
                        let raw = changes.as_ref().context("missing changes")?;
                        type Save = fn(&std::path::Path, &std::path::Path, &Patch, bool) -> Result<Value>;
                        let saves: [(&str, Save); 4] = [(vehicles::SAVE, vehicles::save), (breakaway::SAVE, breakaway::save), (materials::SAVE, materials::save), (settings::SAVE, settings::save)];
                        if let Some((_, save)) = saves.iter().find(|(key, _)| raw.contains_key(*key)) {
                            // It writes every session's edits: save the scene this one last read.
                            ensure!(*revision == self.scene.revision(), "scene changed, read earth_status before a save");
                            let host = eo_data::DataPaths::discover()?.repo_root;
                            let preview = *action == Action::Preview;
                            let mut data = save(&host, &self.dir.join("sync/engine"), raw, preview)?;
                            if !preview {
                                data["revision"] = json!(self.scene.revision());
                                self.scene.operation(actor, "Saved", raw.keys().cloned().collect::<Vec<_>>().join(", "));
                                self.remember(actor, request, fingerprint, &data);
                            }
                            return Ok(data);
                        }
                        if let Some((key, which)) = raw.iter().find(|(k, _)| [cars::REPAIR, cars::REMOVE, cars::PLACE].contains(&k.as_str())) {
                            ensure!(raw.len() == 1, "{key} is a change of its own");
                            let preview = *action == Action::Preview;
                            let mut data = match key.as_str() {
                                cars::REPAIR => self.cars.repair(which, preview)?,
                                cars::REMOVE => self.cars.remove(which, preview)?,
                                _ => self.cars.place_player(which, preview)?,
                            };
                            if !preview {
                                data["revision"] = json!(self.scene.revision());
                                self.scene.operation(actor, "Queued", format!("{key} · {which}"));
                                self.remember(actor, request, fingerprint, &data);
                            }
                            return Ok(data);
                        }
                        if *action == Action::Preview {
                            let patch = self.scene.resolve_patch(raw)?;
                            self.scene.check(revision, &patch)?;
                            return Ok(json!({"valid":true,"would_change":patch}));
                        }
                        self.scene.apply(actor, revision, raw)?
                    }
                    Action::Undo | Action::Redo => {
                        self.scene
                            .revert(actor, revision, *action == Action::Redo, *id)?
                    }
                };
                if patch.contains_key("panel") {
                    self.drawer.logs.dismiss();
                    self.drawer.row = 0;
                }
                editor::send(&mut renderer.look, &patch);
                let data = json!({"applied":patch,"change":(*action!=Action::Play).then_some(self.scene.version),"revision":self.scene.revision(),"actor":actor});
                self.remember(actor, request, fingerprint, &data);
                data
            }
            _ => bail!("unknown game request"),
        })
    }

    /// Keep a request's reply, for the same request sent again.
    fn remember(&mut self, actor: &str, request: &str, fingerprint: String, data: &Value) {
        if self.seen.len() >= 256 {
            self.seen.pop_front();
        }
        self.seen.push_back((actor.to_owned(), request.to_owned(), fingerprint, data.clone()));
    }

    pub(super) fn begin(
        &mut self,
        ctx: &eo_render::GpuContext,
        renderer: &mut eo_render::Renderer,
        cam: &mut Camera,
        cw: &eo_player::world::CollisionWorld,
        player: &eo_player::Player,
        audio: &mut crate::audio::AudioRuntime,
        lib: Option<&eo_agents::library::Library>,
        frozen: bool,
        first_person: bool,
        temporary_view: bool,
        city_idle: bool,
        planet: Option<(&crate::planet::Flight, &crate::fly::FlyMode)>,
    ) -> Option<f32> {
        if let Some(hot) = &mut self.previews {
            hot.poll(renderer);
            if frozen {
                hot.hide();
            }
        }
        if let Some(lib) = lib {
            self.scene.catalog.load(lib);
        }
        if self.diagnostics.query_device.is_null() {
            self.diagnostics.query_device = crate::models::query_device(ctx);
        }
        let retry = self.lamp_clock.next.is_some();
        let mut first = self.lamp_clock.next.take().or_else(|| self.inbox.try_recv().ok());
        if !self.lamp_clock.started && matches!(first.as_ref().map(|r| &r.command),
            Some(Command::Frame { native_frame: true, lamp_edit: Some(_), .. }))
            && self.lamp_proof_session()
        {
            if renderer.align_lamp_capture_phase() {
                self.lamp_clock.started = true;
            } else if !retry {
                // One ordinary, unedited draw reaches the other bank.
                self.lamp_clock.next = first.take();
            } else if let Some(request) = first.take() {
                let _ = request.reply.send(Err(anyhow::anyhow!("DI bank did not advance")));
            }
        }
        let city = *self
            .city_lights
            .get_or_insert_with(|| renderer.look.sky.lamp_count());
        self.scene.light_limit = eo_render::sky::LAMP_CAP
            .saturating_sub(city + eo_render::sky::SIGNAL_LIGHT_CAP)
            .min(EDITOR_LIGHT_LIMIT as u32) as usize;
        if frozen {
            self.control = None;
            self.drawer.cancel_input();
        }
        let refresh_player = first.is_some() || self.player_looking();
        if refresh_player || (self.drawer.has_input() &&
            self.drawer.page(&self.scene).is_some_and(|page| PAGES[page].0 == "My car"))
        {
            self.cars.look(player, cw);
        }
        if refresh_player {
            self.player = json!({"cars":self.cars.status(),"feet":player.position(cw).to_array(),"mode":format!("{:?}",player.mode),
                "vehicles":player.vehicles.len(),"driving":vehicles::driving(player, cw),"yaw":player.yaw,"pitch":player.pitch,"activated":self.activated,
                "first_person":first_person,"temporary_view":temporary_view,
                "swimming":player.is_swimming(cw),"in_lift":player.lift.is_some() || player.in_lift_cab(cw)});
        }
        // Only the agents pump between begin() and presented() advances the
        // smooth hour. A different hour before the next pump is a manual change.
        if (self.look_frame.is_some() || self.player_looking())
            && (frozen || temporary_view || self.look_hour != Some(renderer.look.time_of_day()))
        {
            self.cancel_player_look();
        }
        if first.is_some()
            || !self.drawer.keys.is_empty()
            || self.drawer.page(&self.scene).is_some()
        {
            self.scene.sync(&renderer.look, audio.live_mix(None));
            let front = cam.eye + cam.forward() * self.drawer.distance as f32;
            let y = cw.surface_below(front.x as f64, front.z as f64, cam.eye.y as f64 + 1.);
            let position = [front.x, y as f32, front.z];
            self.drawer.pin_selection(&self.scene);
            while let Some(key) = self.drawer.keys.pop_front() {
                self.drawer.message = self
                    .navigate(key, &mut renderer.look, position)
                    .err()
                    .map(|e| e.to_string());
                if let Some(reason) = &self.drawer.message {
                    self.diagnostics.rejection("player", self.frame, reason);
                }
            }
            if !frozen {
                self.pointer_actions(&mut renderer.look, position);
            }
            let mut next = first;
            let limit = if self.lamp_clock.started { 1 } else { 40 };
            for _ in 0..limit {
                let Some(request) = next.take().or_else(|| self.inbox.try_recv().ok()) else {
                    break;
                };
                if Instant::now() >= request.deadline {
                    if let Command::Edit { actor, .. } | Command::VehicleImport { actor, action: import::Step::Start, .. } = &request.command {
                        self.diagnostics.rejection(actor, self.frame, "Request timed out before it could be applied");
                    }
                    continue;
                }
                let view = planet.and_then(|(p, fly)| {
                    control::control_view(
                        p.live_view(fly),
                        player,
                        cw,
                        city_idle && !temporary_view && self.drawer.page(&self.scene).is_none(),
                    )
                    .map(|v| (v, p.live_stops()))
                });
                match self.execute(&request.command, renderer, frozen, position, cam, view) {
                    Err(e) => {
                        if let Command::Edit { actor, .. } | Command::VehicleImport { actor, action: import::Step::Start, .. } = &request.command {
                            self.diagnostics.rejection(actor, self.frame, &e.to_string());
                        }
                        let _ = request.reply.send(Err(e));
                    }
                    Ok(mut data) => {
                        if let Some((p, fly)) = planet
                            && matches!(
                                request.command,
                                Command::Status { .. } | Command::Frame { .. }
                            )
                        {
                            data["planet"] = p.live_status(fly);
                            data["planet"]["input_active"] = json!(self.planet_input_active());
                        }
                        if data.get("revision").is_none() {
                            data["revision"] = json!(self.scene.revision());
                        }
                        let capture = matches!(
                            request.command,
                            Command::Frame { .. }
                                | Command::Reload {
                                    action: hot::Action::PreviewFrame,
                                    ..
                                }
                        );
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
            // The panel is built immediately after begin. Retire the previous
            // sample before drawing the first frame after an editor action.
            self.diagnostics.invalidate_features(
                self.scene.values.get("panel").is_some_and(|page| page.as_str() == Some("Technology")),
                self.scene.edit_revision,
            );
            let levels = ["master", "music"].map(|k| self.scene.values[k].as_f64().unwrap() as f32);
            audio.live_mix(Some(levels));
        }
        let fov = self.scene.values.get("fov").and_then(Value::as_f64)
            .filter(|_| !frozen).map(|f| f as f32);
        if let Some(fov) = fov {
            cam.fov_y_deg = fov;
        }
        fov
    }

    pub(super) fn upload(&mut self, renderer: &eo_render::Renderer, queue: &wgpu::Queue) {
        let look = &renderer.look;
        // Agents made after an edit take it here too: they start at the store's first revision.
        let pipelines = eo_render::pipeline_threads::built();
        if let Some(written) = renderer.agents.get().and_then(|a| a.update_materials(queue)) {
            self.materials = Some(materials::Upload { written, pipelines });
        }
        let surfaces = live_surfaces::update(renderer, queue);
        if surfaces > 0 {
            eprintln!("live surfaces: {surfaces} materials written, {} pipelines built", eo_render::pipeline_threads::built() - pipelines);
        }
        if self.lamp_series_requested() {
            let lamp = self.scene.lights.values().next()
                .filter(|l| self.scene.lights.len() == 1 && l.candela > 0.)
                .map(|l| [l.position[0] as f32, l.position[1] as f32, l.position[2] as f32, l.range as f32]);
            let feet = self.scene.objects.get("object.receiver")
                .filter(|p| p.asset.starts_with("person/")).map(|p| p.position);
            look.stage_lamp_receivers(queue, self.scene.version, lamp, feet);
        }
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

    pub(super) fn nanite_survey_requested(&self, renderer: &eo_render::Renderer, frame: u64) -> bool {
        if self.pending.is_empty() || !self.offscreen || !self.enabled || !self.timed_test()
            || std::env::var("EO_EDITOR_CHECK").as_deref() != Ok("1")
            || crate::last_switch("cluster-view") != Some(true)
            || renderer.planet_scene().is_some()
        {
            return false;
        }
        let Some(draw) = renderer.cluster_draw.as_ref() else { return false };
        paired_nanite_survey(&self.pending, frame, &self.scene.revision(), || draw.stats().nanite_runtime())
    }

    pub(super) fn regional_observation_requested(&self) -> bool {
        // At most one eligible recipient. Either evidence arm reuses the
        // existing offscreen single-encoder and submission wait.
        self.offscreen && region_clusters::requests().any()
            && self.pending.iter().filter(|p|
                matches!(p.request.command, Command::Status { .. } | Command::Frame { .. })
            ).take(2).count() == 1
    }

    pub(super) fn capture_region(
        &self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, renderer: &eo_render::Renderer,
        frame: u64, cam: &Camera, viewport: [u32; 2], planet: (&crate::planet::Flight, &crate::fly::FlyMode),
    ) -> Result<region_clusters::Readback> {
        region_clusters::Readback::record(device, enc, renderer, frame, self.scene.revision(), cam, viewport,
            planet, region_clusters::requests())
    }

    pub(super) fn vehicle_observation_requested(&self) -> bool {
        self.offscreen && self.pending.iter().any(|p| {
            matches!(p.request.command, Command::Status { .. } | Command::Frame { .. })
        })
    }

    // A blocking atlas probe belongs only to a single requested offscreen
    // native image. A batched or status-only request still gets the CPU ground data.
    pub(super) fn driver_frame_requested(&self) -> bool {
        self.offscreen && matches!(self.pending.as_slice(), [p]
            if matches!(p.request.command, Command::Frame { native_frame: true, .. })
                && p.data["revision"] == self.scene.revision())
    }

    pub(super) fn lamp_series_requested(&self) -> bool {
        self.driver_frame_requested() && self.lamp_proof_session()
    }

    fn lamp_proof_session(&self) -> bool {
        self.offscreen && self.enabled && self.timed_test()
            && std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1")
            && std::env::var("EO_LAMP_SERIES").as_deref() == Ok("1")
    }

    pub(super) fn grass_observation_requested(&self) -> bool {
        self.offscreen && (self.city_return.parked || self.pending.iter().any(|p| {
            matches!(p.request.command, Command::Status { .. } | Command::Frame { .. })
        }))
    }

    pub(super) fn camera_revision(&self) -> (u128, u64) {
        (self.launch_ns, self.scene.version)
    }

    /// The agent loan is safe only between uncontested offscreen
    /// city presentations with a single paused editor.
    pub(super) fn isolated_shots_idle(&self) -> bool {
        self.enabled && self.offscreen && self.paused() && self.walk_idle()
            && !self.walk_busy() && self.look_frame.is_none()
            && self.actors.len() == 1 && self.actors.values().all(|t| t.elapsed().as_secs() < 120)
            && self.pending.is_empty() && self.scene.objects.is_empty() && self.scene.lights.is_empty()
    }

    pub(super) fn paused(&self) -> bool {
        self.scene.paused()
    }

    /// The placed plants and planters to the props, and the props' plants to the
    /// catalog. A plant with no `wind` of its own stands still under a roof: a ray
    /// straight up from it meets the fixed world. A few are asked again each second
    /// (`Roofs`), as the collision streams in.
    pub(super) fn sync_plants(&mut self, props: &mut crate::props::PropsRuntime, cw: &eo_player::world::CollisionWorld) {
        use eo_props::ground_plants as ground;
        self.scene.catalog.planted_areas = ground::on(ground::AREAS);
        if std::mem::take(&mut self.scene.plantings_dirty)
            && let Err(e) = ground::areas::set(editor::SOURCE, self.scene.plantings())
        {
            eprintln!("live editor: {e:#}");
        }
        if self.scene.catalog.plants.is_empty()
            && let Some(plants) = props.plants()
        {
            self.scene.catalog.load_plants(&plants);
        }
        let now = Instant::now();
        let due = self.plants_synced.is_none_or(|(v, t)| v != self.scene.version || now.duration_since(t).as_secs() >= 1);
        if !due || self.scene.catalog.plants.is_empty() {
            return;
        }
        self.plants_synced = Some((self.scene.version, now));
        self.roofs.turn();
        let roofs = &mut self.roofs;
        let placements = self.scene.placements(|p| {
            roofs.over(p, |p| {
                // (from 5 cm over its foot, clear of the floor it stands on; 10 km is past any roof)
                let from = glam::DVec3::new(f64::from(p[0]), f64::from(p[1]) + 0.05, f64::from(p[2]));
                cw.raycast(from, glam::DVec3::Y, 10_000.0, eo_player::world::layer::WORLD | eo_player::world::layer::STREET, None).is_some()
            })
        });
        props.set_placed(&placements);
    }

    pub(super) fn append(&self, agents: &mut crate::agents::AgentRuntime) {
        let mut posed = Vec::new();
        for (id, obj) in &self.scene.objects {
            if obj.hidden || editor::is_prop(&obj.asset) { continue; }
            let body = obj.instance(&self.scene.catalog, agents.sim_time);
            if obj.live_pose && self.scene.catalog.live_models.contains_key(&body.model) && body.scale >= 0.5 {
                posed.push(eo_agents::feed::PlacedPerson { id: id.clone(), body, frozen: obj.phase.is_some() });
            } else {
                agents.extras.push(body);
            }
        }
        agents.place_people(posed);
    }

    pub(super) fn outputs(
        &mut self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
    ) -> Vec<eo_render::reload::Output> {
        let mut outputs = self
            .previews
            .as_mut()
            .map(|hot| hot.outputs(device, view, self.recording.busy()))
            .unwrap_or_default();
        if let Some(output) = self.recording.output(device, view) {
            outputs.push(output);
        }
        outputs
    }

    pub(super) fn capture(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        surface: &wgpu::Texture,
    ) {
        self.recording.copy(device, enc, surface);
        self.copy_walk(device, enc, surface);
        if let Some(previews) = &self.previews {
            previews.resolve(enc);
        }
        for p in &mut self.pending {
            if let Command::Frame { native_frame, .. } = p.request.command {
                let image = frame::Readback::shared(
                    device, enc, surface, native_frame, self.offscreen,
                    std::env::var("EO_LIVE_FRAME_EDGE").ok().as_deref(),
                );
                if native_frame && image.is_ok() {
                    p.data["native_frame"] = json!(true);
                }
                p.image = Some(image);
            } else if matches!(
                p.request.command,
                Command::Reload {
                    action: hot::Action::PreviewFrame,
                    ..
                }
            ) {
                p.image = Some(
                    self.previews
                        .as_ref()
                        .context("previews disabled")
                        .and_then(|h| h.private())
                        .and_then(|tex| frame::Readback::record(device, enc, tex)),
                );
            }
        }
    }

    pub(super) fn presented(
        &mut self,
        frame: u64,
        cam: &Camera,
        config: &wgpu::SurfaceConfiguration,
        perf: &crate::perf_log::LivePerfTracker,
        renderer: &eo_render::Renderer,
        planet: Option<(&crate::planet::Flight, &crate::fly::FlyMode)>,
        region_readback: Option<Result<region_clusters::Readback>>,
        lamp_readback: Option<Result<Value>>,
        city_sources: (&crate::models::ModelRuntime, &crate::props::PropsRuntime),
        agents: &crate::agents::AgentRuntime,
        context_hud: bool,
        displayed_panel: Option<&eo_ui::photo::PhotoPanel>,
        vehicle_ground: impl FnOnce() -> Option<Value>,
    ) -> bool {
        self.frame = frame;
        if !self.pending.is_empty() || self.drawer.page(&self.scene).is_some() {
            self.stats = perf.live_sample();
        }
        let imported = &city_sources.0.plant_motion.plants;
        if !std::sync::Arc::ptr_eq(&self.scene.catalog.imported, imported) {
            self.scene.catalog.imported = imported.clone();
        }
        let screens = &city_sources.0.window_screens;
        if !std::sync::Arc::ptr_eq(&self.scene.catalog.window_screens, screens) {
            self.scene.catalog.window_screens = screens.clone();
        }
        self.scene.presented(frame);
        if !self.pending.is_empty() || self.drawer.page(&self.scene).is_some() {
            let mut states = agents.placed_poses(renderer);
            for (id, obj) in &self.scene.objects {
                if obj.live_pose && states.get(id).is_none() {
                    states[id] = if obj.hidden {
                        json!({"state":"hidden"})
                    } else {
                        let reason = if obj.scale < 0.5 { "unsupported_scale" } else { "unsupported_model" };
                        json!({"state":"ordinary","reason":reason})
                    };
                }
            }
            self.scene.placed_poses = states;
        }
        if let Some(i) = self.drawer.page(&self.scene) {
            self.drawer.pin_selection(&self.scene);
            let page = PAGES[i].0;
            self.diagnostics.presented(&self.stats, renderer, page == "Technology", frame, self.scene.version);
            if page == "Renderer" {
                self.drawer.launch.refresh(&self.dir, || crate::flags::rendering(renderer, &self.scene.catalog.models));
            }
            if page == "Properties" {
                self.properties.refresh(&self.scene, city_sources.0.items.as_ref());
            }
        }
        let camera = || json!({
            "eye_m": cam.eye.to_array(), "forward": cam.forward().to_array(), "fov_y_deg": cam.fov_y_deg
        });
        let viewport = [config.width, config.height];
        let revision = self.camera_revision();
        let offscreen = self.offscreen;
        let presented = eo_render::cluster_draw::PresentedFrame {
            frame,
            revision: Some(revision),
        };
        if offscreen && let Some(frames) = self.grove_frames.as_mut() {
            frames.push(frame, renderer.observe_grove(presented).map(|mut sample| {
                sample["camera"] = camera();
                sample["virtual_shadow_maps"] = renderer.virtual_shadow_stats();
                sample
            }));
        }
        let rendering = |grove: Option<&GroveFrames>, coverage: &Value, query_device: &Value| {
            let mut status = crate::flags::rendering_status(renderer);
            status["query_device"] = query_device.clone();
            if coverage.is_object() {
                status["lumen_observation"] = coverage.clone();
            }
            if offscreen && renderer.planet_scene().is_none() {
                if status["wind_leaf_shadows"].get("witness").is_some() {
                    status["prop_wind"] = renderer.props.get()
                        .map_or(Value::Null, |p| p.wind_diagnostics());
                }
                if let Some(ring) = grove {
                    status["grove_history"] = json!(ring.history);
                    status["grove_observation"] = ring.history.back().cloned().unwrap_or(Value::Null);
                }
                status["nanite_observation"] = renderer.cluster_draw.as_ref()
                    .and_then(|draw| draw.observe_nanite(presented))
                    .unwrap_or(Value::Null);
                if let Some(grass) = renderer.groundcover.observe_grass(presented) {
                    status["grass_observation"] = grass;
                }
            }
            status
        };
        if offscreen {
            // The existing offscreen submission wait has already serviced
            // map callbacks. Preserve this frame even if no RPC is pending.
            self.city_return.presented(renderer.planet_scene().is_some(), || {
                let mut receipt = json!({
                    "offscreen": true, "route": "city", "launch": format!("{:x}", revision.0),
                    "presented_frame": frame, "presented_revision": self.scene.revision(),
                    "revision": self.scene.revision(), "viewport": viewport, "camera": camera(),
                    "planet": {"view": planet.map(|(p, fly)| p.live_view(fly))},
                });
                receipt["rendering"] = rendering(self.grove_frames.as_ref(), &self.coverage.sample, &self.diagnostics.query_device);
                receipt
            });
        }
        self.present_player_look(frame, cam, &renderer.look);
        // Correlate with this completed city submission, once per request batch.
        // Projection is a CPU estimate, not an object ID or a depth readback.
        let ground = (self.vehicle_observation_requested() && renderer.planet_scene().is_none()
            && renderer.agents.get().is_some_and(|g| g.enabled()))
            .then(vehicle_ground).flatten();
        let planet_input_active = region_readback.is_some() && self.planet_input_active();
        let region = region_readback.map(|readback| {
            readback.and_then(|r| r.finish(renderer, frame, &self.scene.revision(), cam, viewport, planet))
                .unwrap_or_else(|error| region_clusters::Reports::unavailable(region_clusters::requests(),error))
        });
        // Only the single native image request that encoded the samples
        // can receive them. The graph and presentation have different clocks.
        let mut lamp_series = lamp_readback.filter(|_| self.lamp_series_requested()).map(|result| {
            let values: editor::Patch = self.scene.values.iter()
                .filter(|(k, _)| k.starts_with("object.") || k.starts_with("light."))
                .map(|(k, v)| (k.clone(), v.clone())).collect();
            let samples = match result {
                Ok(v) => json!({
                    "frame":v["frame"], "uv":v["uv"], "di_clip":v["di_clip"],
                    "lamp_clock": {"frame":v["frame"], "feed_current":agents.capture_feed_current(),
                        "sim_time_s":agents.sim_time, "world_time_s":renderer.look.sky.world_time()},
                    "lamp_receivers":v["lamp_receivers"],
                    "layers":{"restir_diffuse":v["layers"]["restir_diffuse"]},
                }),
                Err(err) => json!({"state":"unavailable","reason":err.to_string()}),
            };
            json!({"frame":frame,"revision":self.scene.revision(),"values":values,"samples":samples,"placed_poses":self.scene.placed_poses,
                "player":{"feet":self.player["feet"],"first_person":self.player["first_person"]}})
        });
        let written = self.materials.take().map(materials::Upload::finish);
        let mut city_sample = None;
        for mut p in self.pending.drain(..) {
            // The flight worker may have installed a new cut before begin(),
            // while the renderer still owned the previous cut. Sample after
            // encode so the camera, pass counters and readback agree.
            match &p.request.command {
                Command::Status { .. } | Command::Frame { .. } => {
                    p.data["rendering"] = rendering(self.grove_frames.as_ref(), &self.coverage.sample, &self.diagnostics.query_device);
                    p.data["rendering"]["placed_poses"] = self.scene.placed_poses.clone();
                    if let Some(receipt) = lamp_series.take() {
                        p.data["rendering"]["lamp_series"] = receipt;
                    }
                    if let Some(receipt) = &ground {
                        p.data["rendering"]["vehicle_ground"] = receipt.clone();
                    }
                    if let Some(region) = &region {
                        if let Some(receipt) = &region.clusters {
                            p.data["rendering"]["regional_clusters_gpu"] = if receipt["status"] != "recorded"
                                || region_clusters::matches_reply(receipt, &p.data, planet_input_active) {
                                receipt.clone()
                            } else { json!({"status":"unavailable","reason":"request and submitted regional cut differ"}) };
                        }
                        if let Some(receipt) = &region.blades {
                            p.data["rendering"]["regional_blades_gpu"] = if receipt["status"] != "recorded"
                                || region_clusters::matches_blade_reply(receipt, &p.data, planet_input_active) {
                                receipt.clone()
                            } else { json!({"status":"unavailable","reason":"request and submitted regional blade cut differ"}) };
                        }
                    }
                    if matches!(p.request.command, Command::Status { .. })
                        // The RPC may time out. Retain one receipt until the next regional attachment.
                        && let Some(receipt) = self.city_return.receipt.clone()
                    {
                        p.data["city_return"] = receipt;
                    }
                }
                Command::Edit { .. } => {
                    if let (Some(w), Some(fields)) = (&written, p.data["applied"].as_object())
                        && fields.keys().any(|k| k.starts_with(materials::KEY))
                    {
                        p.data["materials"] = w.clone();
                    }
                }
                _ => {}
            }
            // A status request can opt in to the same feature survey as
            // earth_features, sampled on this submission, even as play advances.
            let survey = match &p.request.command {
                Command::Features {} => Some("rendering"),
                Command::Status { include_features: true, .. } => Some("feature_rendering"),
                _ => None,
            };
            if let Some(key) = survey {
                p.data[key] = crate::flags::rendering(renderer, &self.scene.catalog.models);
                p.data[key]["query_device"] = self.diagnostics.query_device.clone();
                p.data[key]["placed_poses"] = self.scene.placed_poses.clone();
                // Use the setting the UI consumed on this submission. A later
                // read from the editor may already describe the next frame.
                p.data[key]["context_hud"] = json!({"configured": context_hud});
                crate::switch_census::activation::attach(
                    &mut p.data[key], city_sources.1, &self.scene.revision(),
                    renderer.planet_scene().is_some(),
                );
            }
            if let Command::Edit { actor, request, .. } = &p.request.command {
                present_edit_with_cache(&self.scene, &mut self.seen, actor, request, &mut p.data, frame, || {
                    (offscreen && std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1"))
                        .then(|| crate::flags::lumen::state(renderer)["world_cache"].take())
                });
            } else {
                p.data["presented_frame"] = json!(frame);
                p.data["presented_revision"] = json!(self.scene.revision());
                if let Command::Frame { lamp_edit: Some(edit), .. } = &p.request.command {
                    // Cache only the normal edit receipt for idempotency. The
                    // native image and samples belong solely to this request.
                    present_edit(&self.scene, &mut self.seen, &edit.actor, &edit.request,
                        &mut p.data["first_edit"], frame);
                }
            }
            city_stream::attach(
                &mut city_sample, &p.request.command, &mut p.data,
                offscreen && renderer.planet_scene().is_none(),
                || {
                    // Receipt time since the first presentation's READY marker.
                    // This can be absent on that presentation and excludes boot.
                    // It is not a GPU timestamp or the instant a worker finished.
                    let elapsed = self.started.and_then(|t| u64::try_from(t.elapsed().as_micros()).ok());
                    let mut sample = city_stream::snapshot(frame, city_sources, renderer);
                    sample["sample_us_from_live_ready"] = json!(elapsed);
                    sample
                },
            );
            #[cfg(eo_resident_host)]
            if matches!(p.request.command, Command::Status { .. }) {
                p.data["resident"] = super::resident::status();
            }
            if matches!(
                p.request.command,
                Command::Status { .. }
                    | Command::Frame { .. }
                    | Command::Reload {
                        action: hot::Action::PreviewFrame,
                        ..
                    }
            ) {
                p.data["viewport"] = json!(viewport);
                p.data["camera"] = camera();
                // Private play checks must inspect the rows sent to the UI for
                // this frame, not a reconstruction from the requested page.
                if offscreen && self.enabled && self.test_seconds.is_some()
                    && std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1")
                {
                    p.data["editor_panel"] = displayed_panel.filter(|panel| panel.title.is_some())
                        .map_or(Value::Null, |panel| {
                            let rows = panel.rows.iter().take(96).map(|r| {
                                json!({"label": r.label, "value": r.value, "note": r.note})
                            }).collect::<Vec<_>>();
                            json!({"title": panel.title, "selected": panel.selected, "rows": rows,
                                "warning": self.work.warning(), "task_seq": self.work.latest_seq()})
                        });
                }
                p.data["performance"] = self.stats.clone();
            }
            if let Command::Status { actor, .. } = &p.request.command
                && let Some(w) = self.walk.as_ref()
                && w.belongs_to(actor)
            {
                p.data["walk_trial"] = w.status(self.launch_ns);
            }
            let delivered = p.request.reply.send(p.image.transpose().map(|image| Reply {
                data: p.data,
                image,
            })).is_ok();
            if let Some(w) = self.walk.as_mut() {
                w.handoff(&p.request.command, frame, delivered && Instant::now() < p.request.deadline);
            }
        }
        // The task sequence in a reply belongs to the rows in this frame.
        // Consume the next journal snapshot only after handing off all replies.
        if let Some(i) = self.drawer.page(&self.scene)
            && matches!(PAGES[i].0, "Tasks" | "Activity" | "Sessions")
        {
            self.work.update(&self.dir);
        }
        // Keep streaming and presenting while the private proof waits for
        // both feeds. Use one startup deadline and keep the RPC timeout.
        if self.started.is_none() && self.test_seconds.is_some() && offscreen
            && let Some(start) = self.test_agents_from
            && (!self.enabled || std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1"))
        {
            let elapsed = start.elapsed().as_secs();
            let ready = Self::test_ready(agents.ready(), agents.startup_failed(), elapsed).and_then(|agents_ready| {
                if !agents_ready || renderer.planet_scene().is_some() {
                    return Ok(agents_ready);
                }
                let props = city_sources.1;
                Self::test_props_ready(props.has_resident_tile(), props.settled(), &props.errors, elapsed)
            });
            let ready = ready.and_then(|loaded| {
                if loaded && self.enabled && std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1") {
                    self.check_editor_input(displayed_panel, viewport, cam.fov_y_deg)
                } else {
                    Ok(loaded)
                }
            });
            match ready {
                Ok(false) => return false,
                Ok(true) => {}
                Err(error) => {
                    eprintln!("Earth live proof failed: {error}");
                    return true;
                }
            }
        }
        self.started.get_or_insert_with(|| {
            eprintln!("Earth live READY");
            Instant::now()
        });
        self.test_finished()
    }
}
