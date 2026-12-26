//! The A/B jobs of one loaded world: timing, stills and clips of two sides, without
//! restarting. Two hosts run them: the shared live game (`Host`, `EO_LIVE=edit
//! EO_LIVE_AB=1`, play.rs: between two frames, then everything is put back as it
//! was), and a `--bench` run (`EO_LAB_DIR=<dir>`, `run`). Jobs are taken from
//! `<dir>/queue/*.json` one at a time. A job names two shader sets (a directory laid over
//! the shaders, eo-render `shader_src::set_overlay`, and optional run-time toggles,
//! eo-render `lab::toggle`) and times them base, new, new, base on each path at
//! the same camera frames, then draws matched frames of each and compares them.
//! The traced passes are built again for every change of side (eo-render
//! `Renderer::lab_rebuild_traced`); the city, props, trees, agents, far layer
//! and sky pipelines are built once at launch (phase 2).
//!
//! Job (JSON): `name`, `track`, `base` and `new` (each `{"dir": path or null,
//! "toggles": {name: value}}`, or a bare path string), `segments` (default the
//! launch's, or `here` in the live game: names of paths, `"here"` for the player's
//! camera, or held cameras `{"name", "eye", "target", "fov"}`), `timing` (false:
//! pictures only), `clip` (`{"seconds", "fps"}` at the first segment's camera, or
//! `{"file"}`, a `--clip` file: both sides' frames in `clip-base/`, `clip-new/`),
//! `shots` (a `--shots` file, both sides in `shots-base/`, `shots-new/`), `frames` (measured, default 120), `warmup` (default 30), `rounds`
//! (default 2), `captures` (`[{"segment", "frame"}]`, default frame 0 of each
//! segment; `[]` for none), `capture_frames` (frames drawn before a capture,
//! default 48), `hour` (0 to 24) and `weather` (a `--weather` name): what both sides are timed and
//! drawn under, the engine's own again after the job (default; not with `shots`, which bring their own),
//! `place_agents` (true: before a view is timed, the traffic and people are built round it at the job's hour;
//! always with `hour`), `moving` (true: the simulation runs while a view is timed, a frame's time a frame, and every
//! run starts from the seed again: doors, gates, traffic and people cost what they cost in play), `exit_after` (true: the process ends after this job), `keep_new` (true: the
//! new side's vehicle files stay the engine's own after the job, lab/library.rs).
//! Result: `<dir>/out/<name>/result.json` beside the PNGs and PFMs; the job file
//! moves to `<dir>/done` (or `<dir>/failed`). `<dir>/stop` ends the process
//! between jobs; `<dir>/status.json` says what it is doing.

use super::{CAPTURE_PHASE_PERIOD, FRAME_PERIOD_S, LATE_TO_WATER, SERIAL, Segment, TS_FRAMES};
use crate::agents::AgentRuntime;
use crate::models::ModelRuntime;
use crate::props::PropsRuntime;
use crate::{Args, World};
use anyhow::{Context, Result, anyhow, bail};
use eo_render::camera::Camera;
use eo_render::{GpuContext, QUERIES_PER_FRAME, Renderer, Targets, wgpu};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

mod assets;
mod library;

/// sky_bloom + ao serial shares of a clean run (BRIEF.md): more means other GPU work ran beside ours.
const CANARY_CLEAN_MS: f64 = 1.2;
/// The query sets of one kind a path may use (Metal keeps at most 32 alive).
const MAX_SETS: usize = 8;
/// The frame a job draws in the shared live game, whatever its window's size: 1080p, as the bench's.
const LIVE_SIZE: (u32, u32) = (1920, 1080);
/// How long a job waits for a view to load, s: the bench's, and the shared game's (others wait behind it).
const SETTLE_S: (f64, f64) = (600.0, 90.0);
/// The longest a job may hold the shared live game, s (a clip or shots file may finish past it).
const LIVE_JOB_S: f64 = 300.0;
/// The smallest change of a frame worth a verdict: a share of the frame, and ms.
const FLOOR: (f64, f64) = (0.01, 0.1);
/// The same of one pass, ms.
const PASS_FLOOR_MS: f64 = 0.05;
/// The same of the main thread's work for a frame, ms.
const CPU_FLOOR_MS: f64 = 0.05;

pub fn requested() -> Option<PathBuf> {
    std::env::var_os("EO_LAB_DIR").filter(|d| !d.is_empty()).map(PathBuf::from)
}

pub struct Io<'a> {
    pub ctx: &'a GpuContext,
    pub renderer: &'a mut Renderer,
    pub world: &'a World,
    pub models: &'a mut ModelRuntime,
    pub props: &'a mut PropsRuntime,
    pub agents: &'a mut AgentRuntime,
    pub args: &'a Args,
    pub color: &'a wgpu::Texture,
    pub attach: &'a wgpu::TextureView,
    pub resolve: Option<&'a wgpu::TextureView>,
    pub targets: &'a Targets,
    pub segs: &'a [Segment],
    /// (the shared live game) the player's camera: a job's `"here"`.
    pub here: Option<Camera>,
    /// The world clock every picture is drawn at (the launch's, or the live game's when the job began).
    pub world_s: f64,
}

// The lab has its own ViewTracker. Its tile timestamps must move with
// that clock, including the flush and any error during the job.
#[derive(Default)]
pub(super) struct ViewHolds {
    authored: eo_render::view_detail::ViewHold<usize>,
    kit: eo_render::view_detail::ViewHold<u32>,
    street: eo_render::view_detail::ViewHold<u32>,
    structures: eo_render::view_detail::ViewHold<u32>,
}

impl ViewHolds {
    pub(super) fn exchange(&mut self, models: &mut ModelRuntime) {
        models.exchange_view_hold(&mut self.authored);
        if let Some(kit) = &mut models.kit {
            kit.exchange_view_hold(&mut self.kit);
        }
        if let Some(street) = &mut models.street {
            street.exchange_view_hold(&mut self.street);
        }
        if let Some(structures) = &mut models.structures {
            structures.exchange_view_hold(&mut self.structures);
        }
    }
}

impl Io<'_> {
    fn settle_s(&self) -> f64 {
        if self.here.is_some() { SETTLE_S.1 } else { SETTLE_S.0 }
    }
    fn aspect(&self) -> f32 {
        self.color.width() as f32 / self.color.height() as f32
    }
}

/// A held camera as a path (its name kept for the process: a few short strings).
fn held(name: &str, cam: Camera) -> Segment {
    static NAMES: std::sync::Mutex<std::collections::BTreeSet<&'static str>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let name = match names.get(name) {
        Some(n) => *n,
        None => {
            let n: &'static str = Box::leak(name.to_string().into_boxed_str());
            names.insert(n);
            n
        }
    };
    Segment { name, description: "held camera".into(), camera: Box::new(move |_, _| cam), frames: 120, paced: false, streams: false }
}

/// One side of a job: the shader overlay, the toggles, changed Rust code (a folder `eo-hot link --side` wrote)
/// and the assets drawn in place of the tree's (assets.rs).
#[derive(Clone, PartialEq, Debug, Default)]
struct Side {
    dir: Option<PathBuf>,
    toggles: BTreeMap<String, String>,
    code: Option<PathBuf>,
    reuse_pipelines: bool,
    assets: assets::Swaps,
    /// the vehicle files among them: a second agent library (library.rs)
    cars: library::Swaps,
}

impl Side {
    fn parse(v: Option<&Value>) -> Result<Self> {
        let (dir, toggles, swaps) = match v {
            None | Some(Value::Null) => (None, None, None),
            Some(Value::String(s)) => (Some(s.clone()), None, None),
            Some(Value::Object(o)) => (o.get("dir").and_then(Value::as_str).map(str::to_string), o.get("toggles"), o.get("assets")),
            Some(other) => bail!("a side is a path or {{\"dir\", \"toggles\", \"assets\"}}, not {other}"),
        };
        let mut t = BTreeMap::new();
        if let Some(Value::Object(m)) = toggles {
            for (k, v) in m {
                t.insert(k.clone(), match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                });
            }
        }
        let dir = dir.filter(|d| !d.is_empty()).map(PathBuf::from);
        if let Some(d) = &dir {
            anyhow::ensure!(d.is_dir(), "shader dir {} is not a directory", d.display());
        }
        let code = v.and_then(|v| v.get("code")).and_then(Value::as_str).map(PathBuf::from);
        if let Some(c) = &code {
            anyhow::ensure!(cfg!(feature = "engine"), "this build takes no changed Rust code (tools/engine_build.sh builds one that does)");
            anyhow::ensure!(c.join("swap.json").is_file(), "no code in {}", c.display());
        }
        let reuse_pipelines = if let Some(c) = &code {
            let swap: Value = serde_json::from_slice(&std::fs::read(c.join("swap.json"))?)?;
            swap["reuse_pipelines"] == true
        } else {
            false
        };
        let (assets, cars) = library::split(assets::parse(swaps)?);
        Ok(Self { dir, toggles: t, code, reuse_pipelines, assets, cars })
    }
    fn pipeline_code(&self) -> Option<&PathBuf> {
        self.code.as_ref().filter(|_| !self.reuse_pipelines)
    }
    fn json(&self) -> Value {
        json!({ "dir": self.dir, "toggles": self.toggles, "code": self.code, "assets": self.assets.iter().chain(&self.cars).collect::<BTreeMap<_, _>>() })
    }
}

/// One matched capture: a path's camera at a frame, or an explicit eye and target; optionally
/// the traffic and people rebuilt round it from the simulation's seed (`place_agents`: the same
/// in every process), and the camera moved to look at the nearest car from `aim_car` metres.
#[derive(Clone)]
struct Cap {
    seg: usize,
    frame: usize,
    eye: Option<[f32; 3]>,
    target: Option<[f32; 3]>,
    fov: Option<f32>,
    place_agents: bool,
    aim_car: Option<f32>,
    label: Option<String>,
}

#[path = "lab_response.rs"]
mod response;

struct Job {
    /// (`response`) instead of a picture pair: how the light arrives after the toggles change.
    response: Option<response::Response>,
    name: String,
    track: String,
    base: Side,
    new: Side,
    segments: Vec<usize>,
    frames: usize,
    warmup: usize,
    rounds: usize,
    captures: Vec<Cap>,
    capture_frames: usize,
    exit_after: bool,
    allow_ignored: bool,
    /// Frames on the GPU at once while timing: 2 as the game presents, 1 so that no frame's
    /// work runs inside another's times.
    in_flight: usize,
    /// The held cameras this job named: segment indices past the launch's paths.
    held: Vec<Segment>,
    timing: bool,
    /// Clips and shots files run whole on each side, after the timing and the stills.
    clip: Option<Value>,
    shots: Option<PathBuf>,
    /// (`keep_new`) the new side's agent library stays the engine's own after a job that went well.
    keep_new: bool,
    /// The hour and the weather both sides are timed and drawn under (None: the engine's own).
    hour: Option<f64>,
    weather: Option<eo_render::sky::WeatherMode>,
    /// The traffic and people are built round each view before it is timed.
    place_agents: bool,
    /// The simulation runs while a view is timed; every run starts from the seed.
    moving: bool,
}

impl Job {
    fn parse(v: &Value, io: &Io) -> Result<Self> {
        let segs = io.segs;
        let name = v.get("name").and_then(Value::as_str).context("job has no name")?.to_string();
        anyhow::ensure!(plain_name(&name), "job name {name:?}: letters, digits, - _ . only");
        let mut held_cams: Vec<Segment> = vec![];
        let mut seg_index = |s: &Value| -> Result<usize> {
            let mut add = |name: &str, cam: Camera| match held_cams.iter().position(|h| h.name == name) {
                Some(i) => segs.len() + i,
                None => {
                    held_cams.push(held(name, cam));
                    segs.len() + held_cams.len() - 1
                }
            };
            match s {
                Value::String(s) if s == "here" => Ok(add("here", Camera { aspect: io.aspect(), ..io.here.context("\"here\" is the live game's camera: this is a bench")? })),
                Value::String(s) => segs.iter().position(|g| g.name == s).with_context(|| format!("segment {s} is not one of {:?}", segs.iter().map(|g| g.name).collect::<Vec<_>>())),
                Value::Object(o) => {
                    let name = o.get("name").and_then(Value::as_str).unwrap_or("view");
                    anyhow::ensure!(!name.is_empty() && name.len() <= 48 && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_".contains(c)), "view name {name:?}: letters, digits, - _ only");
                    let v3 = |k: &str| o.get(k).and_then(Value::as_array).filter(|a| a.len() == 3).and_then(|a| Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])).map(glam::Vec3::from);
                    let (eye, target) = v3("eye").zip(v3("target")).context("a view needs \"eye\" and \"target\", each [x, y, z]")?;
                    let fov = o.get("fov").and_then(Value::as_f64).unwrap_or(eo_render::camera::GAME_FOV_Y_DEG as f64) as f32;
                    Ok(add(name, super::look_at(eye, target, io.args.far, io.aspect(), fov)))
                }
                other => bail!("a segment is a path's name, \"here\" or a view, not {other}"),
            }
        };
        let segments = match v.get("segments") {
            Some(Value::Array(a)) => a.iter().map(&mut seg_index).collect::<Result<Vec<_>>>()?,
            Some(Value::String(s)) => s.split(',').map(|s| seg_index(&json!(s.trim()))).collect::<Result<Vec<_>>>()?,
            _ if io.here.is_some() => vec![seg_index(&json!("here"))?],
            _ => (0..segs.len()).collect(),
        };
        // the live game's jobs are short: others, and the player, wait for them.
        let live = io.here.is_some();
        let num = |k: &str, d: usize| v.get(k).and_then(Value::as_u64).map_or(d, |n| n as usize);
        let frames = num("frames", if live { 32 } else { 120 }).max(10);
        let warmup = num("warmup", if live { 10 } else { 30 });
        anyhow::ensure!((frames + warmup).div_ceil(TS_FRAMES) <= MAX_SETS, "frames + warmup at most {}", MAX_SETS * TS_FRAMES);
        let captures = match v.get("captures") {
            Some(Value::Array(a)) => a
                .iter()
                .map(|c| {
                    let v3 = |k: &str| c.get(k).and_then(Value::as_array).and_then(|a| (a.len() == 3).then(|| [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32)));
                    let seg = match c.get("segment") {
                        Some(s) => seg_index(s)?,
                        None if v3("eye").is_some() => 0,
                        None => bail!("a capture needs a segment, or an eye and a target"),
                    };
                    Ok(Cap {
                        seg,
                        frame: c.get("frame").and_then(Value::as_u64).unwrap_or(0) as usize,
                        eye: v3("eye"),
                        target: v3("target"),
                        fov: c.get("fov").and_then(Value::as_f64).map(|f| f as f32),
                        place_agents: c.get("place_agents").and_then(Value::as_bool).unwrap_or(false) || c.get("aim_car").is_some(),
                        aim_car: c.get("aim_car").and_then(Value::as_f64).map(|f| f as f32),
                        label: c.get("label").and_then(Value::as_str).map(str::to_string),
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            _ => segments.iter().map(|&s| Cap { seg: s, frame: 0, eye: None, target: None, fov: None, place_agents: false, aim_car: None, label: None }).collect(),
        };
        let response = response::Response::parse(v.get("response"))?;
        Ok(Self {
            response,
            name,
            track: v.get("track").and_then(Value::as_str).unwrap_or("").to_string(),
            base: Side::parse(v.get("base"))?,
            new: Side::parse(v.get("new"))?,
            segments,
            frames,
            warmup,
            rounds: num("rounds", if live { 4 } else { 2 }).clamp(1, 20),
            captures,
            capture_frames: num("capture_frames", 48).max(8),
            exit_after: v.get("exit_after").and_then(Value::as_bool).unwrap_or(false),
            allow_ignored: v.get("allow_ignored").and_then(Value::as_bool).unwrap_or(false),
            in_flight: num("in_flight", 2).clamp(1, 2),
            held: held_cams,
            timing: v.get("timing").and_then(Value::as_bool).unwrap_or(true),
            clip: v.get("clip").filter(|c| c.is_object()).cloned(),
            shots: v.get("shots").and_then(Value::as_str).map(PathBuf::from),
            keep_new: v.get("keep_new").and_then(Value::as_bool).unwrap_or(false),
            hour: job_hour(v)?,
            place_agents: v.get("place_agents").and_then(Value::as_bool).unwrap_or(false) || v.get("hour").is_some(),
            moving: v.get("moving").and_then(Value::as_bool).unwrap_or(false),
            weather: v.get("weather").map(|w| crate::ui::parse_weather_mode(w.as_str().context("weather is a name")?)).transpose()?,
        })
    }

    // A timed path builds its agents for place_agents (including hour)
    // or moving. Pictures can independently request placement or aim_car.
    // Whole clips and ordinary shots build their own traffic on each side.
    fn reseeds_agents(&self) -> bool {
        (self.timing && !self.segments.is_empty() && (self.place_agents || self.moving))
            || self.captures.iter().any(|c| c.place_agents)
            || self.clip.is_some() || self.shots.is_some()
    }

    fn isolated_agents(&self, offscreen_paused: bool) -> Result<bool> {
        if !paired_shot_agents(&self.base, &self.new)? {
            return Ok(false);
        }
        // A live job may have an implicit 'here' segment even when it
        // never evaluates a segment. Only whole-file stills are isolated.
        anyhow::ensure!(offscreen_paused && self.shots.is_some() && !self.timing && self.captures.is_empty()
            && self.clip.is_none() && !self.keep_new && !self.exit_after
            && [&self.base, &self.new].iter().all(|s| s.code.is_none() && s.cars.is_empty() && s.assets.is_empty()),
            "shot_agents requires paused offscreen live shots only, without timing, pictures, code or asset swaps");
        Ok(true)
    }

    /// Segment `i`: the launch's paths, then this job's held cameras.
    fn seg<'a>(&'a self, segs: &'a [Segment], i: usize) -> &'a Segment {
        segs.get(i).unwrap_or_else(|| &self.held[i - segs.len()])
    }
}

/// A job's `hour`, 0 to 24.
fn job_hour(v: &Value) -> Result<Option<f64>> {
    let Some(h) = v.get("hour") else { return Ok(None) };
    let h = h.as_f64().filter(|h| (0.0..=24.0).contains(h)).with_context(|| format!("hour {h} is not 0 to 24"))?;
    Ok(Some(h))
}

/// How long a job's `weather` has lasted when its first frame is drawn, s: rain has filled the puddles by then.
const WEATHER_LASTED_S: f64 = 3600.0;

/// The job's hour and weather in the look; what was there before (hour, sky, when its weather began), to put back.
fn set_job_look(io: &Io, job: &Job) -> Option<(f64, eo_render::sky::SkyOptions, f64)> {
    if job.hour.is_none() && job.weather.is_none() {
        return None;
    }
    let look = &io.renderer.look;
    let was = (look.time_of_day(), look.sky.options(), look.sky.rain_started_s());
    look.set_time_of_day(job.hour.unwrap_or(was.0));
    if let Some(weather) = job.weather {
        look.set_sky_options(eo_render::sky::SkyOptions { weather, ..was.1 });
        look.sky.set_rain_started_s(look.sky.world_time() - WEATHER_LASTED_S);
    }
    look.sky.snap_adaptation();
    Some(was)
}

/// A job's name is a folder's: letters, digits, - _ . only.
fn plain_name(n: &str) -> bool {
    !n.is_empty() && !n.starts_with('.') && n.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

/// What a side's pipelines are built from: the shader folder, the toggles their builders ask for, the
/// Rust code that can change a builder. A CPU-only side still switches code on every turn.
/// A job whose sides differ here gets two sets of pipelines; else one set draws both.
type Built = (Option<PathBuf>, BTreeMap<String, String>, Option<PathBuf>);

/// The lab's state across jobs: the side in force.
struct Lab {
    dir: PathBuf,
    current: Option<Side>,
    started: Instant,
    jobs_done: usize,
    /// (this job) overlay files no rebuilt pipeline read: a change there is not measured.
    ignored: Vec<PathBuf>,
    /// (phase 2) the shader dir whose city class pipelines the renderer draws with, the other
    /// dirs' sets built this job, and the overlay files each dir's city build read.
    city_key: Built,
    city_cache: std::collections::HashMap<Built, eo_render::lab::CitySet>,
    /// The toggles the pipelines' builders ask for (found once): a side with one of them has
    /// pipelines of its own.
    build_reads: Option<std::collections::BTreeSet<String>>,
    city_read: std::collections::HashMap<PathBuf, Vec<PathBuf>>,
    /// (this job) views that were still loading when they were drawn.
    loading: std::collections::BTreeSet<String>,
    /// (this job) each view's building tile arenas once it had streamed in (`note_kit_room`).
    kit_room: BTreeMap<String, Value>,
    /// (this job) pictures that kept a cut draw list however often they were drawn.
    dropped: std::collections::BTreeSet<String>,
    /// (this job) the lists found cut short while those were drawn.
    dropped_lists: Vec<Value>,
    /// (the shared live game) when this job must have ended.
    deadline: Option<Instant>,
    /// (this job) the traffic was rebuilt from its seed: the live game gets its own back after.
    placed: bool,
    // An isolated shot can move the shared sun clock independently of the renderer.
    shot_calendar: Option<f64>,
    /// loads changed Rust code between two frames (eo-hot)
    #[cfg(feature = "engine")]
    swaps: Option<eo_hot::runtime::Loader>,
    /// The sides' assets: cooked ahead, held on the GPU for a job, the engine's own put back after.
    assets: assets::Assets,
    /// The sides' agent libraries: cooked ahead, swapped whole for a job.
    libraries: library::Libraries,
}

impl Lab {
    fn built(&self, side: &Side) -> Built {
        let reads = |k: &String| self.build_reads.as_ref().is_some_and(|b| b.contains(k));
        (side.dir.clone(), side.toggles.iter().filter(|(k, _)| reads(k)).map(|(k, v)| (k.clone(), v.clone())).collect(), side.pipeline_code().cloned())
    }

    /// Which toggles the pipelines' builders ask for (`build_reads`), once: one build of everything, not
    /// drawn with. Names are only noted while the lab sets toggles, so an empty set is in force after it.
    fn learn_reads(&mut self, renderer: &mut Renderer) -> Result<()> {
        if self.build_reads.is_some() {
            return Ok(());
        }
        eo_render::lab::set_toggles(Some(HashMap::new()));
        eo_render::lab::take_asked();
        renderer.lab_rebuild_traced()?;
        // (a pipeline that fails on a worker thread panics here: it ends the job, not the game)
        let set = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eo_render::pipeline_threads::defer(|| renderer.lab_city_build())));
        drop(set.map_err(|_| anyhow!("the pipelines of the city, props and agents did not build again (Metal; see lab.log)"))?);
        self.build_reads = Some(eo_render::lab::take_asked());
        eprintln!("lab: toggles the pipelines' builders read: {}", self.build_reads.iter().flatten().cloned().collect::<Vec<_>>().join(", "));
        Ok(())
    }

    /// `side`'s Rust code in force from here on, the game's own without one.
    #[cfg(feature = "engine")]
    fn code(&mut self, side: Option<&Path>) -> Result<()> {
        // Independent modules have no branches in the host binary. Select
        // the side's actual view and world code for the timed frames.
        #[cfg(eo_resident_host)]
        let side = if let Some(dir) = side {
            let plan: Value = serde_json::from_slice(&std::fs::read(dir.join("swap.json"))?)?;
            crate::play::resident::select(plan["resident"].as_str())?;
            (plan["resident_only"] != true).then_some(dir)
        } else {
            crate::play::resident::select(None)?;
            None
        };
        match &mut self.swaps {
            Some(s) => s.show(side),
            None if side.is_none() => Ok(()),
            None => bail!("changed Rust code cannot be loaded here (see the log's \"live swap: off\")"),
        }
    }
    #[cfg(not(feature = "engine"))]
    fn code(&mut self, _: Option<&Path>) -> Result<()> {
        Ok(())
    }

    /// Others wait behind a live job: one past its time ends here, between two runs.
    fn in_time(&self) -> Result<()> {
        anyhow::ensure!(self.deadline.is_none_or(|d| Instant::now() < d), "the job held the game for {LIVE_JOB_S:.0} s: ask for fewer views, rounds or frames");
        Ok(())
    }
}

fn now_s() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn write_json(path: &Path, v: &Value) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

impl Lab {
    fn status(&self, state: &str, job: Option<&str>) {
        #[cfg(eo_resident_host)]
        let resident = crate::play::resident::status();
        #[cfg(not(eo_resident_host))]
        let resident = Value::Null;
        let _ = write_json(
            &self.dir.join("status.json"),
            &json!({
                "pid": std::process::id(), "state": state, "job": job, "updated": now_s(),
                "host": if Host::requested() { "live game" } else { "bench" },
                "source": Path::new(env!("CARGO_MANIFEST_DIR")).parent(), "started": now_s() - self.started.elapsed().as_secs_f64(),
                "up_s": self.started.elapsed().as_secs_f64(), "jobs_done": self.jobs_done,
                "binary": std::env::current_exe().ok(), "args": std::env::args().collect::<Vec<_>>(),
                "side": self.current.as_ref().map(Side::json),
                "resident": resident,
                "memory": memory(),
            }),
        );
    }
}

impl Lab {
    fn new(dir: &Path) -> Result<Self> {
        for d in ["queue", "running", "done", "failed", "out"] {
            std::fs::create_dir_all(dir.join(d))?;
        }
        Ok(Lab {
            dir: dir.to_path_buf(),
            current: Some(Side::default()),
            started: Instant::now(),
            jobs_done: 0,
            ignored: vec![],
            city_key: Default::default(),
            city_cache: Default::default(),
            build_reads: None,
            city_read: Default::default(),
            loading: Default::default(),
            kit_room: Default::default(),
            dropped: Default::default(),
            dropped_lists: Default::default(),
            deadline: None,
            placed: false,
            shot_calendar: None,
            #[cfg(feature = "engine")]
            swaps: None,
            assets: assets::Assets::new(),
            libraries: Default::default(),
        })
    }

    /// An I/O error can end a live job before its result reaches the client.
    /// Retire the running marker even if the disk still cannot hold the answer.
    fn fail_unanswered(&self, file: &Path, error: &anyhow::Error) {
        let Some(entry) = file.file_name() else { return };
        let running = self.dir.join("running").join(entry);
        if let Ok(raw) = std::fs::read(&running)
            && let Ok(job) = serde_json::from_slice::<Value>(&raw)
            && let Some(name) = job["name"].as_str().filter(|n| plain_name(n))
        {
            let out = self.dir.join("out").join(name);
            let path = out.join("result.json");
            if !path.exists() && std::fs::create_dir_all(&out).is_ok() {
                let answer = json!({
                    "name": name, "status": "failed", "finished": now_s(),
                    "error": format!("The job ended without an answer: {error:#}. Submit it again."),
                });
                let _ = write_json(&path, &answer);
            }
        }
        let _ = std::fs::rename(&running, self.dir.join("failed").join(entry));
        self.status("idle", None);
    }

    /// The oldest job in the queue.
    fn next(&self) -> Result<Option<PathBuf>> {
        Ok(std::fs::read_dir(self.dir.join("queue"))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "json")).min())
    }
}

/// The A/B jobs in the shared live game (`EO_LIVE=edit EO_LIVE_AB=1`): the city, its streets and
/// traffic are the ones being played, so a job starts at once. A job holds the game while it
/// runs; then the look, the clocks, the player's camera and the pipelines are what they were.
pub struct Host {
    lab: Lab,
    offscreen_paused: bool,
    color: wgpu::Texture,
    targets: Targets,
    segs: Option<Vec<Segment>>,
    looked: Instant,
    /// The sets of pipelines Metal has compiled once for this process: built again in a second or two.
    warm: std::collections::HashSet<Built>,
    warming: Option<Warming>,
}

/// A job's pipelines compiling on worker threads while the game goes on.
struct Warming {
    key: Built,
    job: String,
    builds: eo_render::pipeline_threads::Pending,
    since: Instant,
}

/// macOS naps a process that shows no window: its timers stretch (a 5 ms sleep took over 100 ms)
/// and its threads get less, so loading crawled and timings wandered. The engine works for the
/// sessions that wait on it: no nap for as long as it runs. The Mac may still go to sleep.
#[cfg(target_os = "macos")]
fn stay_awake() {
    use std::ffi::{CStr, c_char, c_void};
    type Id = *mut c_void;
    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Id;
        fn objc_msgSend();
    }
    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}
    /// NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
    const OPTIONS: u64 = (0x00FF_FFFF & !(1 << 20)) | 0xFF_0000_0000;
    // SAFETY: Foundation's documented messages with their own signatures; the token is retained and never ended.
    unsafe {
        let class = |n: &CStr| objc_getClass(n.as_ptr());
        let sel = |n: &CStr| sel_registerName(n.as_ptr());
        let plain: unsafe extern "C" fn(Id, Id) -> Id = std::mem::transmute(objc_msgSend as *const ());
        let string: unsafe extern "C" fn(Id, Id, *const c_char) -> Id = std::mem::transmute(objc_msgSend as *const ());
        let begin: unsafe extern "C" fn(Id, Id, u64, Id) -> Id = std::mem::transmute(objc_msgSend as *const ());
        let info = plain(class(c"NSProcessInfo"), sel(c"processInfo"));
        let reason = string(class(c"NSString"), sel(c"stringWithUTF8String:"), c"the shared engine runs A/B jobs".as_ptr());
        let token = begin(info, sel(c"beginActivityWithOptions:reason:"), OPTIONS, reason);
        if !token.is_null() {
            plain(token, sel(c"retain"));
        }
    }
    let t = Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(5));
    eprintln!("live A/B: no App Nap; a 5 ms sleep takes {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
}

#[cfg(not(target_os = "macos"))]
fn stay_awake() {}

/// Whether everything the game draws is loaded: the people and cars, and no new part of the renderer for
/// 3 s. A job before that would build its pipelines without the late ones, and call a change to them "same".
fn settled(renderer: &Renderer, agents: &AgentRuntime) -> bool {
    static SEEN: std::sync::Mutex<Option<(u32, Instant)>> = std::sync::Mutex::new(None);
    if !agents.ready() && !agents.startup_failed() {
        return false;
    }
    let parts = renderer.lab_parts();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    match *seen {
        Some((p, since)) if p == parts => since.elapsed().as_secs_f64() > 3.0,
        _ => {
            *seen = Some((parts, Instant::now()));
            false
        }
    }
}

impl Host {
    /// The next job that can run without waiting for Metal's compiler. A job whose shaders it has not
    /// seen compiles them first, next to the game and the other jobs.
    fn ready(&mut self, ctx: &GpuContext, renderer: &mut Renderer, agents: &AgentRuntime, offscreen_paused: bool) -> Option<PathBuf> {
        let note = self.lab.dir.join("compiling.json");
        if let Some(w) = &self.warming {
            // (a pipeline whose input is unchanged is a kept one, `pipeline_threads::set_reuse`:
            // only the others are compiled, and counted)
            let (left, reused) = (w.builds.left(), w.builds.reused());
            let changed = w.builds.total() - reused;
            if left == 0 {
                eprintln!("live A/B: {changed} of {} pipelines of {} changed, all ready after {:.1} s (other jobs ran meanwhile)", w.builds.total(), w.job, w.since.elapsed().as_secs_f64());
                let w = self.warming.take().expect("checked");
                self.warm.insert(w.key);
                let _ = std::fs::remove_file(&note);
            } else {
                let _ = write_json(&note, &json!({ "job": w.job, "left": left, "of": changed, "reused": reused, "seconds": w.since.elapsed().as_secs() }));
            }
        }
        let mut files: Vec<_> = std::fs::read_dir(self.lab.dir.join("queue")).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
        files.sort();
        for file in files {
            let job: Option<Value> = std::fs::read_to_string(&file).ok().and_then(|s| serde_json::from_str(&s).ok());
            let sides = job.as_ref().map(|j| [j.get("new"), j.get("base")].map(Side::parse));
            // (what cannot be read is answered by the job's own run)
            let Some([Ok(new), Ok(base)]) = sides else { return Some(file) };
            // Answer unsafe loan requests through serve before preparing
            // any code, altered library or asset for these sides.
            if let Some(j) = &job
                && (!can_prepare_agents(j, &base, &new, offscreen_paused)
                    || !can_prepare_cold_banks(j, &base, &new, offscreen_paused))
            {
                return Some(file);
            }
            // (its assets cook on worker threads meanwhile)
            if !self.lab.assets.prepare(&[&new.assets, &base.assets]) | !self.lab.libraries.prepare(agents.recipe.as_ref(), &[&new.cars, &base.cars]) {
                continue;
            }
            // (a side whose toggles reach the builders has pipelines of its own: they compile ahead too)
            if !(new.toggles.is_empty() && base.toggles.is_empty()) && self.lab.build_reads.is_none() {
                let learnt = self.lab.learn_reads(renderer);
                eo_render::lab::set_toggles(None);
                if let Err(e) = learnt {
                    eprintln!("live A/B: the pipelines' toggles are not known: {e:#}");
                    return Some(file); // (its own run meets the same error, and answers with it)
                }
            }
            let cars = [new.cars.clone(), base.cars.clone()];
            let cold = [new, base].into_iter().map(|s| (self.lab.built(&s), s)).find(|(k, _)| *k != Built::default() && !self.warm.contains(k));
            let Some((key, side)) = cold else {
                // (their agent renderers, now: between two frames, not inside the job)
                self.lab.libraries.build(ctx, renderer, agents, &[&cars[0], &cars[1]]);
                return Some(file);
            };
            if self.warming.is_none() {
                let name = job.as_ref().and_then(|j| j.get("name")).and_then(Value::as_str).unwrap_or("a job").to_string();
                eo_render::lab::take_asked();
                let ahead = self.lab.code(side.code.as_deref()).and_then(|_| compile_ahead(ctx, renderer, &side));
                // (toggles a builder reads only with another one on, or only in this side's own code)
                let asked = eo_render::lab::take_asked();
                if let Some(reads) = &mut self.lab.build_reads {
                    reads.extend(asked);
                }
                if let Err(e) = self.lab.code(None) {
                    eprintln!("live A/B: {e:#}");
                }
                match ahead {
                    Ok(builds) => self.warming = Some(Warming { key, job: name, builds, since: Instant::now() }),
                    Err(e) => {
                        // the run says the same to the job's client
                        eprintln!("live A/B: {name} does not build: {e:#}");
                        self.warm.insert(key);
                        return Some(file);
                    }
                }
            }
        }
        None
    }

    /// Asked for in this process (the renderer must then keep its builders: `eo_render::lab::keep_builders`).
    pub fn requested() -> bool {
        std::env::var("EO_LIVE").as_deref() == Ok("edit") && std::env::var("EO_LIVE_AB").as_deref() == Ok("1")
    }

    pub fn new(ctx: &GpuContext, format: wgpu::TextureFormat, args: &Args) -> Result<Self> {
        // (a build without `disk-shaders` has no shader overlays: say so now, not at the first job)
        eo_render::shader_src::set_overlay(None)?;
        anyhow::ensure!(ctx.timestamps, "A/B jobs need GPU timestamps");
        let home = std::env::var_os("EO_LIVE_DIR").map(PathBuf::from).context("EO_LIVE_DIR is not set")?;
        #[cfg_attr(not(feature = "engine"), expect(unused_mut))]
        let mut lab = Lab::new(&home.join("ab"))?;
        #[cfg(feature = "engine")]
        {
            lab.swaps = eo_hot::runtime::Loader::for_host(&home.join("hot"), cfg!(eo_resident_host)).inspect_err(|e| eprintln!("live swap: off: {e:#}")).ok();
        }
        // jobs left running by a game that ended are answered, not lost in silence.
        for e in std::fs::read_dir(lab.dir.join("running"))?.flatten() {
            let _ = std::fs::rename(e.path(), lab.dir.join("failed").join(e.file_name()));
        }
        let (w, h) = LIVE_SIZE;
        let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("live A/B frame"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let targets = Targets::new(&ctx.device, w, h, format, args.msaa);
        stay_awake();
        lab.status("idle", None);
        eprintln!("live A/B: ready, jobs from {}", lab.dir.join("queue").display());
        let _ = std::fs::remove_file(lab.dir.join("compiling.json"));
        Ok(Self { lab, offscreen_paused: false, color, targets, segs: None, looked: Instant::now(), warm: Default::default(), warming: None })
    }

    /// CPU-only swaps finish within poll. Rebuild for renderer dependencies and shader edits.
    #[cfg(feature = "engine")]
    fn swap(&mut self, ctx: &GpuContext, renderer: &mut Renderer) -> bool {
        let t = Instant::now();
        // (its answer waits for the pipelines: a builder the change broke must not read as success)
        let Some(swaps) = &mut self.lab.swaps else { return false };
        let Some(r) = swaps.poll() else { return false };
        let loaded_ms = t.elapsed().as_secs_f64() * 1e3;
        let r = r.and_then(|done| {
            self.warm.clear();
            self.lab.city_cache.clear();
            self.lab.build_reads = None;
            build_again(ctx, renderer).map(|_| done).context("the code is in, but the game's pipelines do not build with it")
        });
        match &r {
            Ok(d) => eprintln!("live swap: {} functions ({} KB) in {loaded_ms:.0} ms, pipelines again in {:.0} ms: {}", d.functions, d.bytes / 1024, t.elapsed().as_secs_f64() * 1e3 - loaded_ms, d.what),
            Err(e) => eprintln!("live swap: failed: {e:#}"),
        }
        if let Some(s) = &self.lab.swaps {
            s.answer(&r);
        }
        true
    }

    /// Applies to the next poll only, even if it is throttled or still preparing shaders.
    pub(crate) fn set_offscreen_paused(&mut self, active: bool) {
        self.offscreen_paused = active;
    }

    /// Between two frames: run the next job, if there is one. True when one ran.
    #[allow(clippy::too_many_arguments)]
    pub fn poll(&mut self, ctx: &GpuContext, renderer: &mut Renderer, world: &World, models: &mut ModelRuntime, props: &mut PropsRuntime, agents: &mut AgentRuntime, args: &Args, here: &Camera, #[cfg(eo_resident_host)] cw: &eo_player::world::CollisionWorld) -> bool {
        let offscreen_paused = std::mem::take(&mut self.offscreen_paused);
        if self.looked.elapsed().as_millis() < 100 {
            return false;
        }
        self.looked = Instant::now();
        #[cfg(eo_resident_host)]
        if crate::play::resident::poll(|| {
            // Record the actual device, draw buffer handles and city/collision
            // allocations. These identifiers are comparable within this PID.
            use std::hash::{DefaultHasher, Hash, Hasher};
            use std::sync::Arc;
            fn id(value: impl Hash) -> String {
                let mut hash = DefaultHasher::new();
                value.hash(&mut hash);
                format!("{:016x}", hash.finish())
            }
            json!({"device": id(&ctx.device), "buffers": id(renderer.resident_buffers()),
                "city": id(Arc::as_ptr(&world.city)),
                "collision": id((Arc::as_ptr(&cw.ground), Arc::as_ptr(&cw.buildings)))})
        }) {
            self.lab.status("idle", None);
            return true;
        }
        #[cfg(feature = "engine")]
        if self.swap(ctx, renderer) {
            return true;
        }
        // (tools/earth_perf) the engine is about to restart, or is putting the game's state back: jobs wait.
        // A hold left behind by a tool that died ends by itself.
        if std::fs::metadata(self.lab.dir.join("hold")).and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|e| e.as_secs() < 600)) {
            return false;
        }
        if !settled(renderer, agents) {
            return false;
        }
        let Some(file) = self.ready(ctx, renderer, agents, offscreen_paused) else { return false };
        let (w, h) = LIVE_SIZE;
        let segs = self.segs.get_or_insert_with(|| super::segments(world, args, w as f32 / h as f32, args.far));
        let view = self.color.create_view(&Default::default());
        let (attach, resolve) = match &self.targets.msaa {
            Some(m) => (m, Some(&view)),
            None => (&view, None),
        };
        // what a job moves: the look, the clocks, the sea, the watched shaders in the frame, the rail view.
        let was = (renderer.look.time_of_day(), renderer.look.sky.options(), renderer.look.sky.world_time(), renderer.look.sky.frame_dt());
        let watched = renderer.take_live_game();
        let live_view = renderer.take_resident_view();
        let mut live_holds = ViewHolds::default();
        live_holds.exchange(models);
        #[cfg(eo_resident_host)]
        let footing = agents.exchange_prediction(Default::default());
        let rail = agents.rail_view_time.take();
        let mut io = Io { ctx, renderer, world, models, props, agents, args, color: &self.color, attach, resolve, targets: &self.targets, segs, here: Some(*here), world_s: was.2 };
        self.lab.deadline = Some(Instant::now() + std::time::Duration::from_secs_f64(LIVE_JOB_S));
        self.lab.placed = false;
        if let Err(e) = serve(&mut io, &mut self.lab, &file, offscreen_paused) {
            eprintln!("live A/B: {e:#}");
            self.lab.fail_unanswered(&file, &e);
            let _ = std::fs::remove_file(&file); // (an unreadable queue entry must not be tried every frame)
        }
        // the game's own shaders again, whatever the job left in force.
        if let Err(e) = built_in(&mut io, &mut self.lab, false) {
            eprintln!("live A/B: the game's shaders were not restored: {e:#}");
        }
        if let Err(e) = self.lab.code(None) {
            eprintln!("live A/B: the game's own code was not restored: {e:#}");
        }
        self.lab.city_cache.clear();
        eo_render::lab::set_toggles(None);
        io.agents.rail_view_time = rail;
        live_holds.exchange(io.models);
        io.renderer.restore_resident_view(live_view);
        #[cfg(eo_resident_host)]
        io.agents.exchange_prediction(footing);
        let r = &*io.renderer;
        r.set_live_game(watched);
        if let Some(w) = r.water.get() {
            w.release_clock();
        }
        eo_look::sun::release_day();
        eo_sky::clouds::set_sky_state(None);
        eo_sky::clouds::set_sky_oktas(None);
        eo_sky::clouds::set_game_day(None);
        r.look.set_time_of_day(was.0);
        r.look.set_sky_options(was.1);
        r.look.sky.set_clock(was.2, was.3);
        // Sky::set_clock only writes the renderer. Restore the calendar
        // after shader teardown, including a caught shot panic or error.
        if let Some(clock) = self.lab.shot_calendar.take() {
            eo_look::sun::set_calendar_clock(clock);
        }
        r.look.sky.snap_adaptation();
        if std::mem::take(&mut self.lab.placed) {
            // the game's traffic round the player, from its seed (the job's stood round the job's views).
            let focus = AgentRuntime::focus_of(here.eye, here.forward());
            io.agents.set_life_hour(was.0);
            io.agents.set_start_hour(was.0);
            io.agents.restart_sim(world, focus, io.agents.opts.density);
            let t = Instant::now();
            while !io.agents.ready() && t.elapsed().as_secs_f64() < 60.0 {
                io.agents.pump_for_view(ctx, io.renderer, focus, 0.0, Some(here));
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        true
    }
}

/// Every pipeline the lab can build, made again with what is in force now.
#[cfg(feature = "engine")]
fn build_again(ctx: &GpuContext, renderer: &mut Renderer) -> Result<()> {
    let d = &ctx.device;
    eo_render::shader_src::set_overlay(None)?;
    let internal = d.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        eo_render::pipeline_threads::defer(|| {
            renderer.lab_rebuild_traced()?;
            anyhow::Ok(renderer.lab_city_build())
        })
    }));
    let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
    let city = r.map_err(|_| anyhow!("a pass's builder panicked (see the log)"))??;
    if let Some(e) = errors.into_iter().flatten().next() {
        return Err(anyhow!("{e}"));
    }
    // A rejected hot rebuild must leave the previous city family installed.
    if let Some(set) = city {
        drop(renderer.lab_city_swap(set));
    }
    Ok(())
}

/// Start the compiles of every pipeline `side` changes, on worker threads, and put the game's own
/// passes back: Metal keeps what it compiled, so building the side again later takes a second or two.
fn compile_ahead(ctx: &GpuContext, renderer: &mut Renderer, side: &Side) -> Result<eo_render::pipeline_threads::Pending> {
    let d = &ctx.device;
    eo_render::lab::set_toggles(Some(side.toggles.iter().map(|(k, v)| (k.clone(), v.clone())).collect()));
    let internal = d.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
    let built = eo_render::shader_src::set_overlay(side.dir.clone()).map(|_| {
        eo_render::pipeline_threads::detach(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                renderer.lab_rebuild_traced()?;
                drop(renderer.lab_city_build());
                anyhow::Ok(())
            }))
        })
    });
    let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
    eo_render::lab::set_toggles(None);
    eo_render::shader_src::set_overlay(None)?;
    renderer.lab_rebuild_traced()?;
    let (r, builds) = built?;
    r.map_err(|_| anyhow!("a pass's builder panicked (see the log)"))??;
    if let Some(e) = errors.into_iter().flatten().next() {
        bail!("{e}");
    }
    Ok(builds)
}

pub fn run(io: &mut Io, dir: &Path) -> Result<()> {
    let mut lab = Lab::new(dir)?;
    eo_render::lab::set_toggles(Some(HashMap::new()));
    // the launch's first turn (taken for the first frame and settle) goes back: each job takes its own.
    eo_render::gpu_turn::release(&io.ctx.device)?;
    eprintln!("lab: ready in {} (pid {}), segments {:?}", dir.display(), std::process::id(), io.segs.iter().map(|s| s.name).collect::<Vec<_>>());
    lab.status("idle", None);
    let mut last_status = Instant::now();
    // (`EO_LAB_IDLE_EXIT_S`, default 45 min) an empty queue for this long ends the process:
    // it holds ~40 GB and a run slot while it waits.
    let idle_exit_s = std::env::var("EO_LAB_IDLE_EXIT_S").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(2700.0);
    let mut last_job = Instant::now();
    loop {
        if last_job.elapsed().as_secs_f64() > idle_exit_s {
            lab.status("stopped", None);
            eprintln!("lab: idle for {idle_exit_s:.0} s with an empty queue, exiting");
            return Ok(());
        }
        if dir.join("stop").exists() {
            let _ = std::fs::remove_file(dir.join("stop"));
            lab.status("stopped", None);
            eprintln!("lab: stop file seen, exiting");
            return Ok(());
        }
        let Some(file) = lab.next()? else {
            if last_status.elapsed().as_secs_f64() > 10.0 {
                lab.status("idle", None);
                last_status = Instant::now();
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
            continue;
        };
        // (a side's agent library: cooked and built first; nobody plays this game)
        let sides = std::fs::read_to_string(&file).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok()).map(|j| [j.get("new"), j.get("base")].map(Side::parse));
        if let Some([Ok(new), Ok(base)]) = sides {
            while !lab.libraries.prepare(io.agents.recipe.as_ref(), &[&new.cars, &base.cars]) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            lab.libraries.build(io.ctx, io.renderer, io.agents, &[&new.cars, &base.cars]);
        }
        let exit_after = serve(io, &mut lab, &file, false)?;
        last_job = Instant::now();
        if exit_after {
            lab.status("stopped", None);
            return Ok(());
        }
    }
}

/// Run the job in `file` and write its result; whether the job asked the process to end after it.
fn serve(io: &mut Io, lab: &mut Lab, file: &Path, offscreen_paused: bool) -> Result<bool> {
    let dir = lab.dir.clone();
    let running = dir.join("running").join(file.file_name().unwrap());
    std::fs::rename(&file, &running)?;
    let t = Instant::now();
    let raw = std::fs::read_to_string(&running).map_err(anyhow::Error::from).and_then(|s| serde_json::from_str::<Value>(&s).map_err(anyhow::Error::from));
    // a job that cannot be read is answered under the name its client waits for (a file name's `<time>-<name>` without one).
    let stem = file.file_stem().unwrap().to_string_lossy().to_string();
    let stem = raw.as_ref().ok().and_then(|v| v.get("name")).and_then(Value::as_str).filter(|n| plain_name(n)).map(str::to_string).unwrap_or(stem);
    let parsed = raw.and_then(|v| -> Result<_> {
        let job = Job::parse(&v, io)?;
        anyhow::ensure!(job.shots.is_none() || (job.hour.is_none() && job.weather.is_none()), "a shots file's shots bring their own time_of_day and weather: leave the job's hour and weather out");
        let paused = io.here.is_some() && offscreen_paused;
        let loan = job.isolated_agents(paused)?;
        anyhow::ensure!(can_prepare_agents(&v, &job.base, &job.new, paused),
            "shot_agents needs explicit timing=false and captures=[]");
        anyhow::ensure!(can_prepare_cold_banks(&v, &job.base, &job.new, paused),
            "shot_cold_camera_banks needs matched recut and isolated paused stills");
        Ok((job, loan))
    });
    let (name, exit_after, outcome) = match parsed {
        Err(e) => (stem, false, Err(e)),
        Ok((job, loan)) => {
            lab.status("running", Some(&job.name));
            eprintln!("lab: job {} ({}) started", job.name, job.track);
            // a job's views are where its cameras are, not where play left the player
            crate::house_items::forget_walker(io.models.items.as_mut());
            let out = dir.join("out").join(&job.name);
            let _ = std::fs::remove_dir_all(&out);
            std::fs::create_dir_all(&out)?;
            eo_render::lab::take_asked();
            // The live simulation can feed a different phase from the
            // elapsed prop clock. Keep both across clips, shots and errors.
            let host_clock = io.props.clock();
            let gpu_clock = io.renderer.props.get().map(|p| p.phase());
            lab.shot_calendar = loan.then(eo_look::sun::calendar_clock);
            let own_look = set_job_look(io, &job);
            let replay = !loan && io.here.is_some() && job.reseeds_agents()
                && io.agents.can_replay_live_residents();
            let mut r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if !replay {
                    return run_job(io, lab, &job, &out, loan);
                }
                io.agents.with_reseeded_agents(io.world, io.args, |agents| {
                    let mut replay_io = Io {
                        ctx: io.ctx, renderer: &mut *io.renderer, world: io.world,
                        models: &mut *io.models, props: &mut *io.props, agents, args: io.args,
                        color: io.color, attach: io.attach, resolve: io.resolve, targets: io.targets,
                        segs: io.segs, here: io.here, world_s: io.world_s,
                    };
                    run_job(&mut replay_io, lab, &job, &out, false)
                })
            }))
                .unwrap_or_else(|p| Err(anyhow!("panic: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())));
            // The side's toggles are still installed, including on errors and
            // unwinds. Retire its camera ballot before the held view resumes.
            if matches!(paired_shot_cold_banks(&job.base, &job.new), Ok(true))
                && eo_render::lab::toggle("shot_cold_camera_banks").as_deref() == Some("1")
            {
                let retired = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    finish_cold_banks(io.renderer)
                })).unwrap_or(false);
                if !retired {
                    let prior = r.as_ref().err().map(|e| format!("{e:#}"));
                    r = Err(anyhow!("cold camera bank teardown failed; previous error: {prior:?}"));
                }
            }
            if let Some((hour, sky, began)) = own_look {
                io.renderer.look.set_time_of_day(hour);
                io.renderer.look.set_sky_options(sky);
                io.renderer.look.sky.set_rain_started_s(began);
                io.renderer.look.sky.snap_adaptation();
            }
            if replay {
                // The loan has returned even on failure. The host must
                // not rebuild the live world after placing the replay.
                lab.placed = false;
            }
            if loan || replay {
                io.props.reset_shot_parking(io.agents.occupied_stalls());
            }
            io.props.set_clock(host_clock);
            if let Some(p) = io.renderer.props.get() {
                match gpu_clock {
                    Some(phase) => p.restore_phase(phase),
                    None => p.set_time(host_clock),
                }
            }
            // the engine's own assets, and the GPU turn back between jobs, whatever happened.
            let keep = job.keep_new.then_some(&job.new.cars).filter(|_| r.is_ok());
            let restored = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let cars = lab.libraries.end(io.renderer, io.agents, keep);
                lab.assets.end(io.ctx, io.renderer).and(cars)
            }))
            .unwrap_or_else(|_| Err(anyhow!("panic")));
            if let Err(e) = &restored {
                eprintln!("lab: the engine's own assets were not put back: {e:#}");
            }
            let _ = eo_render::gpu_turn::release(&io.ctx.device);
            // a toggle no code asked for while the job drew: mistyped, or not in this build.
            let asked = eo_render::lab::take_asked();
            let unread: std::collections::BTreeSet<&String> = job.base.toggles.keys().chain(job.new.toggles.keys()).filter(|k| !asked.contains(*k) && !lab.build_reads.as_ref().is_some_and(|b| b.contains(*k))).collect();
            let r = r.map(|mut v| {
                if loan {
                    v["agent_state"] = json!("seeded-local-loan");
                }
                v["toggles_nothing_reads"] = json!(unread);
                v
            });
            let r = match restored {
                Ok(()) => r,
                Err(e) => r.and_then(|_| Err(anyhow!("the engine's own assets were not put back: {e:#}"))),
            };
            (job.name.clone(), job.exit_after, r)
        }
    };
    let out = dir.join("out").join(&name);
    std::fs::create_dir_all(&out)?;
    let ok = outcome.is_ok();
    let result = match outcome {
        Ok(mut v) => {
            v["status"] = json!("ok");
            v
        }
        Err(e) => {
            eprintln!("lab: job {name} failed: {e:#}");
            // a failed side may have left broken passes: back to the built-in shaders.
            let restore = (|| -> Result<()> {
                eo_render::gpu_turn::take()?;
                lab.current = None;
                let built = built_in(io, lab, true);
                eo_render::gpu_turn::release(&io.ctx.device)?;
                built
            })();
            json!({ "name": name, "status": "failed", "error": format!("{e:#}"), "restored_builtin": restore.as_ref().map_err(|e| format!("{e:#}")).is_ok() })
        }
    };
    let mut result = result;
    result["wall_s"] = json!(t.elapsed().as_secs_f64());
    result["finished"] = json!(now_s());
    write_json(&out.join("result.json"), &result)?;
    let _ = std::fs::rename(&running, dir.join(if ok { "done" } else { "failed" }).join(running.file_name().unwrap()));
    lab.jobs_done += 1;
    eprintln!("lab: job {name} {} in {:.1} s", if ok { "done" } else { "FAILED" }, t.elapsed().as_secs_f64());
    lab.status("idle", None);
    Ok(exit_after)
}

/// The process's own shaders and no toggles. A panic in a pass's builder is an error here, not the game's end.
fn built_in(io: &mut Io, lab: &mut Lab, force: bool) -> Result<()> {
    let none = Side::default();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| apply_side(io, lab, &none, force))).unwrap_or_else(|_| Err(anyhow!("a pass's builder panicked (see the log)"))).map(|_| ())
}

/// Put `side` in force: its overlay, its toggles, and the traced passes built
/// from them (always with `force`: a capture's passes start with no history).
/// Milliseconds spent and the passes rebuilt.
fn apply_side(io: &mut Io, lab: &mut Lab, side: &Side, force: bool) -> Result<(f64, Vec<&'static str>)> {
    let t = Instant::now();
    lab.code(side.code.as_deref())?;
    lab.libraries.apply(io.renderer, io.agents, &side.cars)?;
    lab.assets.apply(io.ctx, io.renderer, &side.assets)?;
    eo_render::lab::set_toggles(Some(side.toggles.iter().map(|(k, v)| (k.clone(), v.clone())).collect()));
    let key = lab.built(side);
    let shaders_same = lab.current.as_ref().is_some_and(|c| lab.built(c) == key);
    if shaders_same && !force {
        lab.current = Some(side.clone());
        return Ok((0.0, vec![]));
    }
    lab.current = None;
    eo_render::shader_src::set_overlay(side.dir.clone())?;
    let device = io.ctx.device.clone();
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let built = io.renderer.lab_rebuild_traced();
    let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
    let mut rebuilt = built?;
    if let Some(e) = errors.into_iter().flatten().next() {
        bail!("shader set {:?} did not build: {e}", side.dir);
    }
    // (phase 2) the city's class pipelines: one build per shader dir and job, swapped in whole
    // (the set the renderer started with is the built-in sources' set).
    if lab.city_key != key {
        let set = match lab.city_cache.remove(&key) {
            Some(set) => set,
            None => {
                let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
                let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let set = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eo_render::pipeline_threads::defer(|| io.renderer.lab_city_build())));
                let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
                let set = set.map_err(|_| anyhow!("city pipelines for {:?} did not build (Metal; see lab.log)", side.dir))?;
                if let Some(e) = errors.into_iter().flatten().next() {
                    bail!("city shader set {:?} did not build: {e}", side.dir);
                }
                if let Some(d) = &side.dir {
                    lab.city_read.insert(d.clone(), eo_render::shader_src::overlay_read());
                }
                set.context("this renderer keeps no city class builder")?
            }
        };
        let old = io.renderer.lab_city_swap(set);
        lab.city_cache.insert(std::mem::replace(&mut lab.city_key, key), old);
        rebuilt.push("city_classes");
    }
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    if let Some(d) = &side.dir {
        let mut read = eo_render::shader_src::overlay_read();
        read.extend(lab.city_read.get(d).cloned().unwrap_or_default());
        for f in wgsl_files(d) {
            if !read.iter().any(|r| r == &f) && !lab.ignored.contains(&f) {
                lab.ignored.push(f);
            }
        }
    }
    lab.current = Some(side.clone());
    Ok((t.elapsed().as_secs_f64() * 1e3, rebuilt))
}

/// The largest `lab_rss_gib` seen (tenths of a GiB; sampled at each status write and job edge).
static PEAK_RSS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The machine's memory pressure and this process's footprint, now.
fn memory() -> Value {
    let run = |cmd: &str, args: &[&str]| std::process::Command::new(cmd).args(args).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let level: Option<u64> = run("/usr/sbin/sysctl", &["-n", "kern.memorystatus_vm_pressure_level"]).trim().parse().ok();
    let free: Option<u64> = run("/usr/sbin/sysctl", &["-n", "kern.memorystatus_level"]).trim().parse().ok();
    let vm = run("/usr/bin/vm_stat", &[]);
    let page: f64 = vm.split("page size of ").nth(1).and_then(|r| r.split_whitespace().next()).and_then(|v| v.parse().ok()).unwrap_or(16384.0);
    let field = |name: &str| vm.lines().find(|l| l.starts_with(name)).and_then(|l| l.rsplit(':').next()).and_then(|v| v.trim().trim_end_matches('.').parse::<f64>().ok());
    let gib = |pages: Option<f64>| pages.map(|p| (p * page / (1u64 << 30) as f64 * 10.0).round() / 10.0);
    let rss = run("/bin/ps", &["-o", "rss=", "-p", &std::process::id().to_string()]).trim().parse::<f64>().ok().map(|kb| (kb / (1u64 << 20) as f64 * 10.0).round() / 10.0);
    json!({
        "pressure_level": level,
        "free_percent": free,
        "compressed_gib": gib(field("Pages occupied by compressor")),
        "swapouts": field("Swapouts"),
        "decompressions": field("Decompressions"),
        "lab_rss_gib": rss,
        "lab_peak_rss_gib": PEAK_RSS.fetch_max(rss.map_or(0, |g| (g * 10.0) as u64), std::sync::atomic::Ordering::Relaxed).max(rss.map_or(0, |g| (g * 10.0) as u64)) as f64 / 10.0,
    })
}

/// The `.wgsl` files under `dir`.
fn wgsl_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "wgsl") {
                out.push(p);
            }
        }
    }
    out
}

/// One path drawn once: per measured frame, each pass's serial share, the
/// split of late_city..water, the lighting passes' (overlapping) spans and the frame.
#[derive(Default)]
struct PathRun {
    serial: Vec<Vec<f64>>,
    late: Vec<Vec<f64>>,
    spans: Vec<Vec<f64>>,
    frame: Vec<f64>,
    /// the main thread's work for a frame, its waits for the GPU left out
    cpu: Vec<f64>,
    /// `cpu` cut where it goes, one row a frame, in `CPU_PARTS`' order
    parts: Vec<[f64; CPU_PARTS.len()]>,
    /// from one frame's start to the next, everything in it: what a player feels
    wall: Vec<f64>,
    untimed: usize,
    /// The view was still loading when it was timed.
    late_loading: bool,
}

/// What a timed frame's main thread does, in order: each part's time ends where the next begins.
const CPU_PARTS: [&str; 8] = ["models", "props", "crowd_and_traffic", "gates", "renderer_update", "encode", "finish", "submit"];

/// The time since `last`, and `last` moved to now.
fn lap(last: &mut Instant) -> f64 {
    let now = Instant::now();
    let ms = now.duration_since(*last).as_secs_f64() * 1e3;
    *last = now;
    ms
}

/// `{part: [ms a frame]}` of the rows.
fn parts_json(rows: &[[f64; CPU_PARTS.len()]]) -> Value {
    Value::Object(CPU_PARTS.iter().enumerate().map(|(k, name)| (name.to_string(), json!(rows.iter().map(|r| r3(r[k])).collect::<Vec<_>>()))).collect())
}

/// A run's value of one quantity: the mean of its frames without the top and bottom tenth. Some
/// passes do their work every second frame, so a run's frames fall in two groups: a median
/// picks one of the two by chance, the mean does not.
fn typical(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let cut = s.len() / 10;
    let mid = &s[cut..s.len() - cut];
    if mid.is_empty() { f64::NAN } else { mid.iter().sum::<f64>() / mid.len() as f64 }
}

impl PathRun {
    fn typical(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64) {
        (self.serial.iter().map(|v| typical(v)).collect(), self.late.iter().map(|v| typical(v)).collect(), self.spans.iter().map(|v| typical(v)).collect(), typical(&self.frame), typical(&self.cpu))
    }

    /// Every frame of the run, whole and by pass. Other programs' GPU work only ever adds to a
    /// pass, so on a shared GPU the least of its frames is nearest to its own cost.
    fn frames(&self, side: &str, round: usize) -> Value {
        let r = |v: &[f64]| v.iter().map(|x| r3(*x)).collect::<Vec<_>>();
        let passes = |names: &[&str], v: &[Vec<f64>]| -> serde_json::Map<String, Value> {
            names.iter().zip(v).filter(|(_, v)| v.iter().any(|x| *x > 0.0)).map(|(n, v)| (n.to_string(), json!(r(v)))).collect()
        };
        let serial: Vec<&str> = SERIAL.iter().map(|s| s.0).collect();
        json!({ "side": side, "round": round, "frame_ms": r(&self.frame), "cpu_ms": r(&self.cpu), "cpu_parts_ms": parts_json(&self.parts), "wall_ms": r(&self.wall), "serial_ms": passes(&serial, &self.serial), "late_to_water_ms": passes(&LATE_TO_WATER, &self.late) })
    }
}

fn time_path(io: &mut Io, seg: &Segment, job: &Job) -> Result<PathRun> {
    let (warmup, frames, in_flight) = (job.warmup, job.frames, job.in_flight);
    let ctx = io.ctx;
    let path_frames = warmup + frames;
    let sky_restore = super::sky_shots::enter(io.renderer, io.args, seg.name);
    let start_cam = (seg.camera)(0, path_frames);
    let limit = io.settle_s();
    let late = super::settle_p(ctx, io.renderer, io.world, io.models, Some(&mut *io.props), &start_cam, limit)? >= limit * 1e3; // (ms)
    let step = if job.moving { FRAME_PERIOD_S } else { 0.0 };
    if job.moving {
        place_agents(io, AgentRuntime::focus_of(start_cam.eye, start_cam.forward()), &start_cam);
    }
    let path_t0 = super::view_bench::clock();
    // every run starts at one frame of the passes' own rounds (dither, staggered updates).
    io.renderer.look.align_frame_phase(CAPTURE_PHASE_PERIOD);
    io.renderer.lab_restart_frames();
    let lq = eo_render::lighting::QUERIES_PER_FRAME;
    let sets = path_frames.div_ceil(TS_FRAMES);
    anyhow::ensure!(ctx.timestamps, "the lab needs GPU timestamps");
    let mk = |label: &'static str, per: u32| -> Vec<wgpu::QuerySet> {
        (0..sets).map(|_| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some(label), ty: wgpu::QueryType::Timestamp, count: per * TS_FRAMES as u32 })).collect()
    };
    let (qsets, lsets) = (mk("lab-ts", QUERIES_PER_FRAME), mk("lab-lighting-ts", lq));
    let (ts_stride, li_stride) = (super::ts_chunk_stride(QUERIES_PER_FRAME), super::ts_chunk_stride(lq));
    let target = |label: &'static str, stride: u64| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: sets as u64 * stride, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let (ts_target, li_target) = (target("lab-ts-resolve", ts_stride), target("lab-li-resolve", li_stride));
    let mut subs: Vec<wgpu::SubmissionIndex> = Vec::with_capacity(path_frames);
    let mut cpu = Vec::with_capacity(path_frames);
    let mut parts = Vec::with_capacity(path_frames);
    let mut wall = Vec::with_capacity(path_frames);
    let mut began = Instant::now();
    // the gates written so far in this run: the others' vertices stay as they are
    let mut gates = crate::subway_life::GateUploads::default();
    for i in 0..path_frames {
        if i > 0 {
            wall.push(began.elapsed().as_secs_f64() * 1e3);
            began = Instant::now();
        }
        if i >= in_flight {
            ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(subs[i - in_flight].clone()), timeout: None }).map_err(|e| anyhow!("{e}"))?;
        }
        let work = Instant::now();
        let mut last = work;
        let mut part = [0.0; CPU_PARTS.len()];
        let cam = (seg.camera)(i, path_frames);
        io.renderer.observe_view(&cam, Some(path_t0 + i as f64 * FRAME_PERIOD_S));
        if seg.streams {
            io.models.set_camera(cam.eye);
            io.models.pump(ctx, io.renderer, io.world, &cam)?;
        }
        part[0] = lap(&mut last);
        if io.props.on {
            io.props.pump(ctx, io.renderer, &mut io.models.uploads, cam.eye, Some(io.agents.sim_time), step);
            if !seg.streams {
                let _ = io.models.uploads.pump(io.renderer, &ctx.queue);
            }
            io.agents.parked = io.props.parked_agents(io.agents.lib.as_deref(), cam.eye).to_vec();
        }
        part[1] = lap(&mut last);
        io.agents.driver_eye = Some(cam.eye);
        // the simulation held (dt 0), or stepped alike from one seed (`moving`): both sides draw the same traffic and people.
        io.agents.pump_for_view(ctx, io.renderer, AgentRuntime::focus_of(cam.eye, cam.forward()), step, Some(&cam));
        part[2] = lap(&mut last);
        if job.moving {
            sync_gates(io, Some(io.agents.sim_time), &mut gates);
        }
        part[3] = lap(&mut last);
        if let Some(w) = io.renderer.water.get() {
            w.set_time(i as f64 * FRAME_PERIOD_S);
        }
        io.renderer.update(&ctx.queue, &cam);
        part[4] = lap(&mut last);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let (k, j) = (i / TS_FRAMES, (i % TS_FRAMES) as u32);
        io.renderer.set_lighting_timestamps(Some((lsets[k].clone(), lq * j)));
        io.renderer.arm_split_finish();
        io.renderer.encode(&mut enc, io.attach, io.resolve, &io.targets.depth, Some((&qsets[k], QUERIES_PER_FRAME * j)));
        part[5] = lap(&mut last);
        let cmds = io.renderer.finish_frame(enc);
        part[6] = lap(&mut last);
        subs.push(eo_render::pace::submit(&ctx.queue, cmds));
        part[7] = lap(&mut last);
        cpu.push(work.elapsed().as_secs_f64() * 1e3);
        parts.push(part);
    }
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for k in 0..sets {
        enc.resolve_query_set(&qsets[k], 0..QUERIES_PER_FRAME * TS_FRAMES as u32, &ts_target, k as u64 * ts_stride);
        enc.resolve_query_set(&lsets[k], 0..lq * TS_FRAMES as u32, &li_target, k as u64 * li_stride);
    }
    eo_render::pace::submit(&ctx.queue, [enc.finish()]);
    io.renderer.set_lighting_timestamps(None);
    if job.moving {
        sync_gates(io, None, &mut gates);
    }
    // Commit the last simulated camera time, just as the standalone
    // segment runner does. The next settle must not rewind hysteresis.
    super::view_bench::set_clock(path_t0 + path_frames.saturating_sub(1) as f64 * FRAME_PERIOD_S);
    super::sky_shots::leave(io.renderer, sky_restore);
    let ts = super::read_resolved(ctx, &ts_target, sets, QUERIES_PER_FRAME, ts_stride)?;
    let li = super::read_resolved(ctx, &li_target, sets, lq, li_stride)?;
    let period = ctx.queue.get_timestamp_period() as f64;
    let ms = |a: u64, b: u64| b.wrapping_sub(a) as f64 * period / 1e6;
    let mut run = PathRun { late_loading: late, cpu: cpu.split_off(warmup), parts: parts.split_off(warmup), wall: wall.split_off(warmup.min(path_frames - 1)), serial: vec![vec![]; SERIAL.len()], late: vec![vec![]; LATE_TO_WATER.len()], spans: vec![vec![]; eo_render::lighting::PASSES.len()], ..Default::default() };
    for i in warmup..path_frames {
        let b = i * QUERIES_PER_FRAME as usize;
        let l = i * lq as usize;
        if ts[b + 9] < ts[b] || ts[b] == 0 {
            run.untimed += 1;
            continue;
        }
        run.frame.push(ms(ts[b], ts[b + 9]));
        let mut prev = ts[b];
        for (k, &(_, q)) in SERIAL.iter().enumerate() {
            let end = ts[b + q as usize + 1];
            run.serial[k].push(if end.wrapping_sub(prev) as i64 > 0 { ms(prev, end) } else { 0.0 });
            prev = prev.max(end);
            if q == eo_render::Q_LATE_DRAW
                && let Some(parts) = super::late_to_water(prev, &li[l..], &ts[b..])
            {
                for (v, t) in run.late.iter_mut().zip(parts) {
                    v.push(t as f64 * period / 1e6);
                }
            }
        }
        for (k, (_, q)) in eo_render::lighting::PASSES.iter().enumerate() {
            let (a, e) = (li[l + *q as usize], li[l + *q as usize + 1]);
            run.spans[k].push(if a != 0 && e >= a { ms(a, e) } else { 0.0 });
        }
    }
    Ok(run)
}

/// The station's fare gates as the simulation's people work them (None: shut).
fn sync_gates(io: &Io, time: Option<f64>, gates: &mut crate::subway_life::GateUploads) {
    crate::subway_life::sync_capture_faregates(
        &io.ctx.queue, io.renderer, &io.world.hero_faregate_leaves, &io.world.hero_faregate_beacons, time, io.agents.daily_walkers(), Some(gates),
    );
}

/// The two-sided t quantile for `dof` at the normal quantile `z` (Cornish-Fisher; within 2 % from 6 up).
fn t_quantile(z: f64, dof: f64) -> f64 {
    z + (z.powi(3) + z) / (4.0 * dof) + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * dof * dof)
}

/// Normal quantiles: 1 % false alarms for a frame; 0.1 % for a pass, of which a job reads dozens.
const Z_FRAME: f64 = 2.576;
const Z_PASS: f64 = 3.291;

/// One quantity's runs, two of each side a round, as a JSON summary. The turned order (base new
/// new base, new base base new) takes steady drift out of the sides' means; the runs' own scatter
/// gives the smallest change this job can prove (`proves_ms`, at `z`). `clear`: the change is past
/// that and past `floor`. One round has too few runs for a verdict.
fn verdict(b: &[f64], w: &[f64], z: f64, floor: f64) -> Value {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let (mb, mw) = (mean(b), mean(w));
    let delta = mw - mb;
    let n = b.len().min(w.len());
    let square = |v: &[f64], m: f64| v.iter().map(|x| (x - m).powi(2)).sum::<f64>();
    let proves = (n >= 4).then(|| {
        let dof = (b.len() + w.len() - 2) as f64;
        let var = (square(b, mb) + square(w, mw)) / dof;
        (t_quantile(z, dof) * (var * (1.0 / b.len() as f64 + 1.0 / w.len() as f64)).sqrt()).max(floor)
    });
    let r = |v: &[f64]| v.iter().map(|x| r3(*x)).collect::<Vec<_>>();
    json!({ "base": r3(mb), "new": r3(mw), "delta": r3(delta), "proves_ms": proves.map(r3), "clear": proves.is_some_and(|p| delta.abs() > p), "base_runs": r(b), "new_runs": r(w) })
}

/// `verdict` per name; a pass that did not run (no value) is left out.
fn compare(names: &[&str], base: &[Vec<f64>], new: &[Vec<f64>], z: f64, floor: impl Fn(f64) -> f64) -> Value {
    let mut out = serde_json::Map::new();
    for (k, n) in names.iter().enumerate() {
        let b: Vec<f64> = base.iter().map(|r| r[k]).collect();
        let w: Vec<f64> = new.iter().map(|r| r[k]).collect();
        if b.iter().chain(&w).any(|x| !x.is_finite()) {
            continue;
        }
        let first = b.first().copied().unwrap_or(0.0);
        out.insert(n.to_string(), verdict(&b, &w, z, floor(first)));
    }
    Value::Object(out)
}

fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// Read-backs so far that found a draw list cut short (eo-render counted.rs).
fn overflows(r: &Renderer) -> u64 {
    r.counts.as_ref().map_or(0, |c| c.stats().iter().map(|s| s.overflows).sum())
}

/// How full the building tile arenas are at `view`, and the tiles that found no room (they are
/// drawn coarser, and nothing else in a result shows it).
fn note_kit_room(io: &Io, lab: &mut Lab, view: String) {
    let Some(kit) = &io.models.kit else { return };
    let demand = kit.demand_status(io.renderer);
    let part = |name: &str| json!({ "capacity": demand[name]["capacity"], "free": demand[name]["free"], "waiting": demand[name]["deferred_sum"] });
    lab.kit_room.insert(view, json!({ "tiles_without_room": kit.deferred_count(), "near": part("near"), "mid": part("mid") }));
}

/// One matched frame of `side` at `cam`: the view streamed in, the passes built
/// afresh, the clocks pinned, the histories cut, `frames` frames drawn. The passes
/// come after the stream-in: they seed their rays by the frames they have drawn, and
/// the stream-in draws as many as its wall time allows.
fn capture_side(io: &mut Io, lab: &mut Lab, side: &Side, cam: &Camera, frames: usize, png: &Path, place: Option<[f64; 3]>) -> Result<(Vec<u8>, Option<eo_render::scene_light::SceneLight>, f64)> {
    apply_side(io, lab, side, false)?;
    let ctx = io.ctx;
    let limit = io.settle_s();
    if super::settle_p(ctx, io.renderer, io.world, io.models, Some(&mut *io.props), cam, limit)? >= limit * 1e3 {
        lab.loading.insert(png.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default());
    }
    note_kit_room(io, lab, png.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default());
    if let Some(f) = place {
        place_agents(io, f, cam);
    }
    hold_traffic(io, cam);
    // A draw list whose count outgrew its bound leaves objects out for a frame or more (the reflection
    // probe's mostly): a picture drawn over one is drawn again, with the bounds grown.
    let mut tries = 0;
    let (frame, rebuild_ms) = loop {
        let (rebuild_ms, _) = apply_side(io, lab, side, true)?;
        let r: &Renderer = io.renderer;
        let before = overflows(r);
        let mark = r.counts.as_ref().map_or(0, |c| c.overflow_serial());
        r.look.sky.set_clock(io.world_s, 0.0);
        r.look.sky.snap_adaptation();
        // a camera cut (an update 100 m up, then back): the next frame starts every history afresh.
        r.update(&ctx.queue, &Camera { eye: cam.eye + glam::Vec3::Y * 100.0, ..*cam });
        r.look.align_frame_phase(CAPTURE_PHASE_PERIOD);
        r.lab_restart_frames();
        // Hold the view at the end of settle, independent of world time.
        let pose_s = super::view_bench::clock();
        for _ in 0..frames {
            if let Some(w) = r.water.get() {
                w.set_time(0.0);
            }
            r.observe_view(cam, Some(pose_s));
            super::draw(ctx, r, io.attach, io.resolve, &io.targets.depth, cam);
        }
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
        let frame = crate::display::Frame::read(ctx, io.color)?;
        super::draw(ctx, r, io.attach, io.resolve, &io.targets.depth, cam); // (this frame takes the last counts in)
        tries += 1;
        if overflows(r) == before {
            break (frame, rebuild_ms);
        }
        if tries == 4 {
            let picture = png.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            // the last try's records: which list, by how much, on which frame, how long after a cut.
            lab.dropped_lists.extend(r.counts.iter().flat_map(|c| c.overflows_since(mark)).map(|o| {
                json!({ "picture": picture, "list": format!("{}[{}]", o.label, o.list), "missed": o.missed(), "count": o.count, "bound": o.bound, "frame": o.frame, "frames_since_cut": o.since_cut })
            }));
            lab.dropped.insert(picture);
            break (frame, rebuild_ms);
        }
    };
    frame.write(png)?;
    let hdr = eo_render::scene_light::enabled().then(|| eo_render::scene_light::read(ctx, io.renderer)).transpose()?;
    if let Some(h) = &hdr {
        h.write_pfm(&png.with_extension("pfm"))?;
    }
    Ok((frame.rgba, hdr, rebuild_ms))
}

/// The same world for the stills' and clips' code (shots.rs, clip.rs).
fn shots_io<'a>(io: &'a mut Io) -> super::shots::Io<'a> {
    super::shots::Io {
        ctx: io.ctx, renderer: &*io.renderer, world: io.world, models: &mut *io.models, props: &mut *io.props, agents: &mut *io.agents,
        args: io.args, color: io.color, attach: io.attach, resolve: io.resolve, targets: io.targets,
    }
}

/// The traffic and people rebuilt round `focus` from the simulation's seed (shots.rs `place_agents`).
fn place_agents(io: &mut Io, focus: [f64; 3], cam: &Camera) -> Value {
    shots_io(io).place_agents(focus, cam)
}

/// The parked cars, the traffic and the people round `cam`, all there and standing still (the
/// simulation and its feed answer on their own threads, some pumps after the camera moved).
fn hold_traffic(io: &mut Io, cam: &Camera) {
    if io.props.on {
        io.agents.parked = io.props.parked_agents(io.agents.lib.as_deref(), cam.eye).to_vec();
    }
    io.agents.driver_eye = Some(cam.eye);
    let focus = AgentRuntime::focus_of(cam.eye, cam.forward());
    let (mut last, mut same) = (vec![], 0);
    for i in 0..400 {
        io.agents.pump_for_view(io.ctx, io.renderer, focus, 0.0, Some(cam));
        std::thread::sleep(std::time::Duration::from_millis(5));
        let now = io.agents.snapshot();
        same = if now == last { same + 1 } else { 0 };
        last = now;
        if i >= 60 && same >= 20 {
            return;
        }
    }
    eprintln!("lab: the traffic still changed after 2 s at ({:.0}, {:.0}, {:.0})", cam.eye.x, cam.eye.y, cam.eye.z);
}

/// A job's `clip` as a `--clip` file: its own, or a held clip at the first segment's camera, under
/// the hour and weather in force.
fn clip_file(io: &Io, job: &Job, spec: &Value, out: &Path) -> Result<PathBuf> {
    if let Some(f) = spec.get("file").and_then(Value::as_str) {
        return Ok(f.into());
    }
    let seconds = spec.get("seconds").and_then(Value::as_f64).unwrap_or(3.0).clamp(0.5, 30.0);
    let fps = spec.get("fps").and_then(Value::as_f64).unwrap_or(30.0);
    let seg = job.seg(io.segs, *job.segments.first().context("a clip needs a segment")?);
    let frames = (seconds * 60.0) as usize;
    // the path's own motion, a key every quarter second (a held camera: the same pose).
    let keys: Vec<Value> = (0..=(seconds * 4.0).ceil() as usize)
        .map(|k| {
            let t = (k as f64 / 4.0).min(seconds + 0.25);
            let cam = (seg.camera)(((t * 60.0) as usize).min(frames), frames.max(1));
            json!({ "t": t, "eye": cam.eye.to_array(), "look_at": (cam.eye + cam.forward() * 10.0).to_array() })
        })
        .collect();
    let mut clip = json!({ "name": seg.name, "seconds": seconds, "fps": fps, "time_of_day": io.renderer.look.time_of_day(), "fov": (seg.camera)(0, frames.max(1)).fov_y_deg, "keys": keys });
    match io.renderer.look.sky.options().weather {
        eo_render::sky::WeatherMode::Schedule => clip["weather"] = json!("schedule"),
        eo_render::sky::WeatherMode::Preset(k) => clip["weather"] = json!(k.name()),
    }
    let path = out.join("clip.json");
    write_json(&path, &clip)?;
    Ok(path)
}

/// The camera of a capture (with `aim_car`: the traffic placed, then the nearest car looked at).
fn capture_camera(io: &mut Io, job: &Job, c: &Cap) -> (Camera, Option<[f64; 3]>, Value) {
    let path_frames = job.warmup + job.frames;
    let segs = io.segs;
    let seg = job.seg(segs, c.seg);
    let mut cam = (seg.camera)(c.frame.min(path_frames.saturating_sub(1)), path_frames);
    if let (Some(e), Some(t)) = (c.eye, c.target) {
        cam = super::look_at(glam::Vec3::from(e), glam::Vec3::from(t), cam.far, cam.aspect, c.fov.unwrap_or(cam.fov_y_deg));
    }
    let focus = AgentRuntime::focus_of(cam.eye, cam.forward());
    if !c.place_agents {
        return (cam, None, json!(null));
    }
    let placed = place_agents(io, focus, &cam);
    let mut aimed = json!(null);
    if let Some(dist) = c.aim_car {
        let lib = io.agents.lib.clone();
        let car = io.agents.snapshot().into_iter()
            .filter(|a| lib.as_ref().and_then(|l| l.models.get(a.model as usize)).is_some_and(|m| m.class == eo_agents::CLASS_VEHICLE))
            .map(|a| glam::Vec3::from(a.pos))
            .min_by(|a, b| a.distance(cam.eye).total_cmp(&b.distance(cam.eye)));
        if let Some(p) = car {
            let mut away = cam.eye - p;
            away.y = 0.0;
            let away = away.normalize_or(glam::Vec3::X);
            let eye = p + away * dist + glam::Vec3::Y * 1.5;
            cam = super::look_at(eye, p + glam::Vec3::Y * 0.8, cam.far, cam.aspect, c.fov.unwrap_or(cam.fov_y_deg));
            aimed = json!({ "car": p.to_array(), "eye": eye.to_array() });
        }
    }
    (cam, Some(focus), json!({ "agents": placed, "aimed": aimed }))
}

/// Max and mean absolute difference and the differing pixels of two images
/// (`n` channels a pixel), and an amplified difference image (RGBA8).
fn diff<T: Copy>(a: &[T], b: &[T], n: usize, val: impl Fn(T) -> f64, bits: impl Fn(T) -> u64, gain: f64) -> (Value, Vec<u8>) {
    let px = a.len() / n;
    let (mut max, mut sum, mut differing) = (0.0f64, 0.0f64, 0usize);
    let mut img = vec![0u8; px * 4];
    for p in 0..px {
        let mut pmax = 0.0f64;
        let mut differs = false;
        for c in 0..n.min(3) {
            let (x, y) = (a[p * n + c], b[p * n + c]);
            differs |= bits(x) != bits(y);
            let d = (val(x) - val(y)).abs();
            let d = if d.is_finite() { d } else { 0.0 };
            sum += d;
            pmax = pmax.max(d);
            img[p * 4 + c] = (d * gain).min(255.0) as u8;
        }
        max = max.max(pmax);
        if differs {
            differing += 1;
            if img[p * 4] == 0 && img[p * 4 + 1] == 0 && img[p * 4 + 2] == 0 {
                img[p * 4] = 64; // a bit-level difference too small to show: dark red
            }
        }
        img[p * 4 + 3] = 255;
    }
    (json!({ "max_abs": max, "mean_abs": sum / (px.max(1) * n.min(3)) as f64, "differing_pixels": differing, "pixels": px, "identical": differing == 0 }), img)
}

fn compare_frames(io: &Io, a: &(Vec<u8>, Option<eo_render::scene_light::SceneLight>, f64), b: &(Vec<u8>, Option<eo_render::scene_light::SceneLight>, f64), png: &Path) -> Result<Value> {
    let (w, h) = (io.color.width(), io.color.height());
    let (display, img) = diff(&a.0, &b.0, 4, |x: u8| x as f64, |x: u8| x as u64, 32.0);
    super::write_png(png, w, h, &img)?;
    let hdr = match (&a.1, &b.1) {
        (Some(x), Some(y)) if x.rgb.len() == y.rgb.len() => {
            let fa: Vec<f32> = x.rgb.iter().flatten().copied().collect();
            let fb: Vec<f32> = y.rgb.iter().flatten().copied().collect();
            let (v, img) = diff(&fa, &fb, 3, |x: f32| x as f64, |x: f32| x.to_bits() as u64, 255.0 * 16.0);
            super::write_png(&png.with_extension("hdr.png"), x.width, x.height, &img)?;
            v
        }
        _ => json!(null),
    };
    Ok(json!({ "display_8bit": display, "linear_hdr": hdr, "diff_png": png.file_name().map(|n| n.to_string_lossy().to_string()) }))
}

/// Side of the areas `local_change` compares, pixels.
const AREA_PX: usize = 16;
/// An area counts as changed when it moved this much (of 255) more than the engine's own repeat did there.
const AREA_CHANGE: f32 = 1.5;

/// Small changes a whole picture's mean hides (a car's paint is a hundredth of a frame): the areas
/// where `new` is further from both bases than the bases are from each other there or next to there.
/// Same-against-same jobs of 2026-12-16 gave 0 or 1 area, the cars' other shader 66 to 69.
fn local_change(w: usize, h: usize, base: &[u8], base2: &[u8], new: &[u8]) -> Value {
    let (nx, ny) = (w / AREA_PX, h / AREA_PX);
    let areas = |a: &[u8], b: &[u8]| -> Vec<f32> {
        let mut sum = vec![[0u32; 3]; nx * ny];
        for y in 0..ny * AREA_PX {
            for x in 0..nx * AREA_PX {
                let (p, t) = ((y * w + x) * 4, y / AREA_PX * nx + x / AREA_PX);
                for c in 0..3 {
                    sum[t][c] += a[p + c].abs_diff(b[p + c]) as u32;
                }
            }
        }
        sum.iter().map(|s| s.iter().copied().max().unwrap_or(0) as f32 / (AREA_PX * AREA_PX) as f32).collect()
    };
    let (null, n1, n2) = (areas(base, base2), areas(new, base), areas(new, base2));
    let (mut count, mut most, mut at, mut lo, mut hi) = (0, f32::MIN, [0; 2], [usize::MAX; 2], [0; 2]);
    for y in 0..ny {
        for x in 0..nx {
            let near = (y.saturating_sub(1)..(y + 2).min(ny)).flat_map(|v| (x.saturating_sub(1)..(x + 2).min(nx)).map(move |u| v * nx + u)).map(|t| null[t]).fold(0.0, f32::max);
            let more = n1[y * nx + x].min(n2[y * nx + x]) - near;
            if more > most {
                (most, at) = (more, [x * AREA_PX + AREA_PX / 2, y * AREA_PX + AREA_PX / 2]);
            }
            if more > AREA_CHANGE {
                count += 1;
                lo = [lo[0].min(x * AREA_PX), lo[1].min(y * AREA_PX)];
                hi = [hi[0].max((x + 1) * AREA_PX), hi[1].max((y + 1) * AREA_PX)];
            }
        }
    }
    json!({ "areas": count, "of": nx * ny, "area_px": AREA_PX, "strongest": r3(most.max(0.0) as f64), "at": at, "box": if count > 0 { json!([lo[0], lo[1], hi[0], hi[1]]) } else { json!(null) } })
}

/// Matched frames: base, new, base again (the second base against the first is the null test).
/// The frames after a change of toggles, with no cut and nothing dropped, and the way back.
fn response_capture(io: &mut Io, lab: &mut Lab, job: &Job, r: &response::Response, cam: &Camera, place: Option<[f64; 3]>, stem: &str, out: &Path) -> Result<Value> {
    anyhow::ensure!(eo_render::scene_light::enabled(), "response: the engine keeps no linear picture (start it with --scene-light-capture)");
    anyhow::ensure!(job.base.dir == job.new.dir && job.base.code == job.new.code && job.base.cars == job.new.cars && job.base.assets == job.new.assets,
        "response: the two sides may differ only in toggles");
    let eye = cam.eye.to_array();
    let lamp = |side: &Side| side.toggles.get("lab_lamp_off").is_some_and(|v| v == "1");
    // settled, as a still is
    let (_, before, _) = capture_side(io, lab, &job.base, cam, r.settle, &out.join(format!("{stem}-response-before.png")), place)?;
    let mut before = before.context("response: no linear picture")?;
    io.renderer.look.sky.lab_lamp_off(&io.ctx.queue, eye, lamp(&job.base));
    let pose_s = super::view_bench::clock();
    let mut draw_one = |io: &mut Io| {
        let r: &Renderer = io.renderer;
        if let Some(w) = r.water.get() {
            w.set_time(0.0);
        }
        r.observe_view(cam, Some(pose_s));
        super::draw(io.ctx, r, io.attach, io.resolve, &io.targets.depth, cam);
    };
    // the lamp's own write must have arrived before the first change is measured
    for _ in 0..r.settle {
        draw_one(io);
    }
    before = eo_render::scene_light::read(io.ctx, io.renderer)?;
    let mut curves = serde_json::Map::new();
    let mut lamp_at = None;
    for (tag, side) in [("change", &job.new), ("back", &job.base)] {
        lab.in_time()?;
        let (_, rebuilt) = apply_side(io, lab, side, false)?;
        let _ = eo_render::lab::toggle("lab_lamp_off"); // (read: the job names it)
        anyhow::ensure!(rebuilt.is_empty(), "response: the toggles rebuild {rebuilt:?}, which drops what they keep: nothing to time");
        lamp_at = io.renderer.look.sky.lab_lamp_off(&io.ctx.queue, eye, lamp(side)).or(lamp_at);
        let mut shots = vec![(0usize, before.rgb.clone())];
        let mut next = r.frames.iter().copied().peekable();
        for frame in 1..=*r.frames.last().context("response: no frames")? {
            draw_one(io);
            if next.peek() == Some(&frame) {
                next.next();
                let picture = eo_render::scene_light::read(io.ctx, io.renderer)?;
                picture.write_pfm(&out.join(format!("{stem}-response-{tag}-f{frame}.pfm")))?;
                shots.push((frame, picture.rgb.clone()));
                before = picture;
            }
        }
        curves.insert(tag.to_string(), response::curve(&shots)?);
    }
    anyhow::ensure!(job.new.toggles.get("lab_lamp_off").is_none() || lamp_at.is_some(), "response: lab_lamp_off, but the game has written no lit lamp");
    Ok(json!({ "stem": stem, "response": curves, "settle": r.settle, "lamp": lamp_at }))
}

fn capture(io: &mut Io, lab: &mut Lab, job: &Job, ci: usize, c: &Cap, out: &Path) -> Result<Value> {
    let segs = io.segs;
    lab.in_time()?;
    let f = c.frame;
    let seg_name = job.seg(segs, c.seg).name;
    lab.placed |= c.place_agents;
    let (cam, place, placed) = capture_camera(io, job, c);
    let stem = c.label.clone().unwrap_or_else(|| if c.eye.is_some() || c.aim_car.is_some() { format!("cap{ci}") } else { format!("{seg_name}-f{f}") });
    lab.status("running", Some(&format!("{} capture {stem}", job.name)));
    if let Some(r) = &job.response {
        return response_capture(io, lab, job, r, &cam, place, &stem, out);
    }
    // the first picture of a view is the odd one out (streaming and caches still filling): drawn twice, kept once.
    let first = out.join(format!("{stem}-base.png"));
    capture_side(io, lab, &job.base, &cam, job.capture_frames, &first, place)?;
    let base = capture_side(io, lab, &job.base, &cam, job.capture_frames, &first, place)?;
    let new = capture_side(io, lab, &job.new, &cam, job.capture_frames, &out.join(format!("{stem}-new.png")), place)?;
    let base2 = capture_side(io, lab, &job.base, &cam, job.capture_frames, &out.join(format!("{stem}-base2.png")), place)?;
    Ok(json!({
        "segment": seg_name, "frame": f, "index": ci, "frames_drawn": job.capture_frames, "stem": stem,
        "camera": { "eye": cam.eye.to_array(), "forward": cam.forward().to_array(), "fov_y_deg": cam.fov_y_deg }, "placed": placed,
        "local_change": local_change(io.color.width() as usize, io.color.height() as usize, &base.0, &base2.0, &new.0),
        "null_base_vs_base": compare_frames(io, &base, &base2, &out.join(format!("{stem}-diff-null.png")))?,
        "new_vs_base": compare_frames(io, &base, &new, &out.join(format!("{stem}-diff-new.png")))?,
        "new_vs_base2": compare_frames(io, &base2, &new, &out.join(format!("{stem}-diff-new2.png")))?,
    }))
}

fn paired_shot_agents(base: &Side, new: &Side) -> Result<bool> {
    match (base.toggles.get("shot_agents").map(String::as_str), new.toggles.get("shot_agents").map(String::as_str)) {
        (None, None) | (Some("0"), Some("0")) => Ok(false),
        (Some("1"), Some("1")) => Ok(true),
        _ => bail!("shot_agents requires identical 0 or 1 values on both sides"),
    }
}

// Host::ready runs before Io exists. Validate the exact envelope again
// when the queued file is claimed, and use only that parsed request.
fn can_prepare_agents(v: &Value, base: &Side, new: &Side, paused: bool) -> bool {
    match paired_shot_agents(base, new) {
        Ok(false) => true,
        Err(_) => false,
        Ok(true) => paused && v["shots"].is_string() && v["timing"] == false
            && v["captures"].as_array().is_some_and(Vec::is_empty) && v["clip"].is_null()
            && v["keep_new"] != true && v["exit_after"] != true
            && [base, new].iter().all(|s| s.code.is_none() && s.cars.is_empty() && s.assets.is_empty()),
    }
}

// The first side follows the live look. The second follows the last
// camera on the first side. Request the same ordinary history cut on
// both boundaries without rewinding a frame counter or adding a draw.
fn paired_shot_cold_banks(base: &Side, new: &Side) -> Result<bool> {
    match (base.toggles.get("shot_cold_camera_banks").map(String::as_str),
           new.toggles.get("shot_cold_camera_banks").map(String::as_str)) {
        (None, None) | (Some("0"), Some("0")) => Ok(false),
        (Some("1"), Some("1")) => Ok(true),
        _ => bail!("shot_cold_camera_banks requires identical 0 or 1 values on both sides"),
    }
}

fn can_prepare_cold_banks(v: &Value, base: &Side, new: &Side, paused: bool) -> bool {
    match paired_shot_cold_banks(base, new) {
        Ok(false) => true,
        Err(_) => false,
        Ok(true) => matches!(paired_shot_agents(base, new), Ok(true))
            && matches!(paired_shot_recut(base, new), Ok(true))
            && can_prepare_agents(v, base, new, paused),
    }
}

fn finish_cold_banks(renderer: &Renderer) -> bool {
    renderer.cluster_draw.as_ref().is_some_and(|c| c.lab_finish_cold_camera_banks())
}

fn paired_shot_recut(base: &Side, new: &Side) -> Result<bool> {
    match (base.toggles.get("shot_recut").map(String::as_str), new.toggles.get("shot_recut").map(String::as_str)) {
        (None, None) | (Some("0"), Some("0")) => Ok(false),
        (Some("1"), Some("1")) => Ok(true),
        _ => bail!("shot_recut requires identical 0 or 1 values on both sides"),
    }
}

fn run_job(io: &mut Io, lab: &mut Lab, job: &Job, out: &Path, isolated: bool) -> Result<Value> {
    // Resolve the file once. Neither side can change the approved poses.
    let fixed = if isolated {
        anyhow::ensure!(!io.renderer.photo_mode.active(), "shot_agents requires live photo mode off");
        io.agents.check_shot_admission()?;
        Some(super::shots::AgentShots::load(
            job.shots.as_deref().context("shot_agents file missing")?,
            lab.deadline.context("shot_agents needs a bounded live job")?,
        )?)
    } else { None };
    let recut = paired_shot_recut(&job.base, &job.new)?;
    let cold_banks = paired_shot_cold_banks(&job.base, &job.new)?;
    if cold_banks {
        anyhow::ensure!(isolated && recut && job.shots.is_some() && job.clip.is_none()
            && crate::last_switch("capture-lock") == Some(true)
            && crate::last_switch("sync-capture") == Some(true),
            "shot_cold_camera_banks requires isolated fixed, locked, recut stills");
    }
    if recut {
        anyhow::ensure!(job.shots.is_some(), "shot_recut requires a shots file");
        anyhow::ensure!(std::env::var("EO_SHOT_FRAMES").ok().and_then(|s| s.parse::<usize>().ok()).is_some_and(|n| n > 0),
            "shot_recut requires a fixed EO_SHOT_FRAMES");
    }
    let t = Instant::now();
    let segs = io.segs;
    lab.loading.clear();
    lab.kit_room.clear();
    lab.dropped.clear();
    lab.dropped_lists.clear();
    let wait0 = eo_render::gpu_turn::wait_ms();
    eo_render::gpu_turn::take()?;
    let gpu_wait_ms = eo_render::gpu_turn::wait_ms() - wait0;
    let mut swapped = lab.assets.begin(io.ctx, io.renderer, &job.base.assets, &job.new.assets)?;
    swapped.warnings.extend(lab.libraries.begin(io.renderer, &[&job.base.cars, &job.new.cars])?);
    if swapped.live == 0 && job.base.cars == job.new.cars && !swapped.warnings.is_empty() && lab.built(&job.base) == lab.built(&job.new) && job.base.toggles == job.new.toggles {
        bail!("nothing left to compare: {}", swapped.warnings.join("; "));
    }
    // a dir's files may have changed since the last job: its city set is built again.
    if lab.city_key != Built::default() {
        if let Some(set) = lab.city_cache.remove(&Built::default()) {
            let old = io.renderer.lab_city_swap(set);
            drop(old);
            lab.city_key = Default::default();
        }
    }
    lab.city_cache.clear();
    lab.city_read.clear();
    if !(job.base.toggles.is_empty() && job.new.toggles.is_empty()) {
        lab.learn_reads(io.renderer)?;
    }
    // a side's agent set has the engine's own pipelines: the city sets would swap theirs into the other set.
    if (!job.base.cars.is_empty() || !job.new.cars.is_empty()) && [&job.base, &job.new].iter().any(|s| lab.built(s) != Built::default()) {
        bail!("a job with vehicle files compares models only: its sides take no shader dir and no toggles that pipelines are built with (run those as a job of their own)");
    }
    // every overlay file must reach a rebuilt pipeline, or its change would read as "no change".
    lab.ignored.clear();
    for side in [&job.new, &job.base] {
        if side.dir.is_some() || side.pipeline_code().is_some() {
            apply_side(io, lab, side, true)?;
        }
    }
    if !lab.ignored.is_empty() && !job.allow_ignored {
        bail!(
            "no part of the frame this engine can swap live reads these shader files, so their change cannot be measured like this: {}. Put the change behind a run-time toggle and join it (earth_ab.py --join), or set \"allow_ignored\": true to run anyway",
            lab.ignored.iter().map(|f| f.file_name().unwrap_or_default().to_string_lossy()).collect::<Vec<_>>().join(", ")
        );
    }
    // a shared file's other readers, which keep the engine's own text: the change is seen without them.
    let partly: BTreeMap<String, Vec<&str>> = [&job.new, &job.base]
        .iter()
        .filter_map(|s| s.dir.as_deref())
        .flat_map(|d| wgsl_files(d).into_iter().filter_map(move |f| f.strip_prefix(d).ok().map(|f| f.to_string_lossy().to_string())))
        .map(|f| (f.clone(), eo_render::lab::not_rebuilt(&f)))
        .filter(|(_, parts)| !parts.is_empty())
        .collect();
    // (which of a side's changed functions the job calls, its pipelines' builders aside)
    #[cfg(feature = "engine")]
    if let Some(s) = &mut lab.swaps {
        [&job.new, &job.base].iter().filter_map(|s| s.code.as_deref()).for_each(|c| s.unmark(c));
    }
    let mem0 = memory();
    let mut rebuilds = vec![];
    // per segment, per side: one PathRun's values per run.
    type Med = (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64);
    let mut runs: Vec<(Vec<Med>, Vec<Med>)> = job.segments.iter().map(|_| (vec![], vec![])).collect();
    let mut untimed = 0;
    let mut series: Vec<Vec<Value>> = job.segments.iter().map(|_| vec![]).collect();
    // what each side drew the view with at its last run's end: which speedups worked there, and what a full cap left out.
    let mut drawn_by: Vec<[Value; 2]> = job.segments.iter().map(|_| [Value::Null, Value::Null]).collect();
    let mut captures: Vec<Option<Value>> = job.captures.iter().map(|_| None).collect();
    // one view is timed and drawn before the next: moving to a view streams it in.
    for (si, &s) in job.segments.iter().enumerate() {
        let seg = job.seg(segs, s);
        if job.timing {
            // the first run of a view is the odd one out (clocks ramping, caches filling): not counted.
            lab.status("running", Some(&format!("{} {} loading", job.name, seg.name)));
            apply_side(io, lab, &job.base, false)?;
            if job.place_agents {
                let cam = (seg.camera)(0, job.warmup + job.frames);
                place_agents(io, AgentRuntime::focus_of(cam.eye, cam.forward()), &cam);
                lab.placed = true;
            }
            time_path(io, seg, job)?;
            hold_traffic(io, &(seg.camera)(0, job.warmup + job.frames));
        }
        for round in 0..if job.timing { job.rounds } else { 0 } {
            // each round turns the order round, so neither side always goes first.
            for new_side in [false, true, true, false].map(|n| n != (round % 2 == 1)) {
                lab.in_time()?;
                let side = if new_side { &job.new } else { &job.base };
                // two sets of pipelines: every run starts from passes built afresh, or one side alone would keep its history.
                let (ms, rebuilt) = apply_side(io, lab, side, lab.built(&job.base) != lab.built(&job.new))?;
                if !rebuilt.is_empty() {
                    rebuilds.push(json!({ "side": if new_side { "new" } else { "base" }, "ms": r3(ms), "passes": rebuilt }));
                }
                lab.status("running", Some(&format!("{} {} round {round} {}", job.name, seg.name, if new_side { "new" } else { "base" })));
                let run = time_path(io, seg, job)?;
                untimed += run.untimed;
                if run.late_loading {
                    lab.loading.insert(seg.name.to_string());
                }
                if round == 0 {
                    note_kit_room(io, lab, seg.name.to_string());
                }
                let m = run.typical();
                series[si].push(run.frames(if new_side { "new" } else { "base" }, round));
                drawn_by[si][usize::from(new_side)] = crate::flags::rendering_status(io.renderer);
                if new_side { runs[si].1.push(m) } else { runs[si].0.push(m) }
            }
        }
        for (ci, c) in job.captures.iter().enumerate().filter(|(_, c)| c.seg == s) {
            captures[ci] = Some(capture(io, lab, job, ci, c, out)?);
        }
    }
    for (ci, c) in job.captures.iter().enumerate() {
        if captures[ci].is_none() {
            captures[ci] = Some(capture(io, lab, job, ci, c, out)?);
        }
    }
    let serial_names: Vec<&str> = SERIAL.iter().map(|s| s.0).collect();
    let span_names: Vec<&str> = eo_render::lighting::PASSES.iter().map(|s| s.0).collect();
    let canary = |m: &Med| SERIAL.iter().zip(&m.0).filter(|((n, _), _)| *n == "sky_bloom" || *n == "ao").map(|(_, v)| v).sum::<f64>();
    let mut segments = serde_json::Map::new();
    for (si, &s) in job.segments.iter().enumerate().filter(|_| job.timing) {
        let (b, n) = &runs[si];
        let pick = |v: &[Med], f: fn(&Med) -> Vec<f64>| v.iter().map(f).collect::<Vec<_>>();
        let frame_b: Vec<Vec<f64>> = b.iter().map(|m| vec![m.3]).collect();
        let frame_n: Vec<Vec<f64>> = n.iter().map(|m| vec![m.3]).collect();
        let canary_b: Vec<Vec<f64>> = b.iter().map(|m| vec![canary(m)]).collect();
        let canary_n: Vec<Vec<f64>> = n.iter().map(|m| vec![canary(m)]).collect();
        let cpu = |v: &[Med]| v.iter().map(|m| vec![m.4]).collect::<Vec<_>>();
        segments.insert(job.seg(segs, s).name.to_string(), json!({
            "cpu_frame_ms": compare(&["main_thread"], &cpu(b), &cpu(n), Z_FRAME, |_| CPU_FLOOR_MS)["main_thread"],
            "frames_by_run": series[si],
            "rendering": { "base": drawn_by[si][0], "new": drawn_by[si][1] },
            "gpu_frame_ms": compare(&["cull_begin_to_post_end"], &frame_b, &frame_n, Z_FRAME, |f| (f * FLOOR.0).max(FLOOR.1))["cull_begin_to_post_end"],
            "gpu_serial_ms": compare(&serial_names, &pick(b, |m| m.0.clone()), &pick(n, |m| m.0.clone()), Z_PASS, |_| PASS_FLOOR_MS),
            "late_to_water_serial_ms": compare(&LATE_TO_WATER, &pick(b, |m| m.1.clone()), &pick(n, |m| m.1.clone()), Z_PASS, |_| PASS_FLOOR_MS),
            "lighting_passes_ms_OVERLAPPING_spans": compare(&span_names, &pick(b, |m| m.2.clone()), &pick(n, |m| m.2.clone()), Z_PASS, |_| PASS_FLOOR_MS),
            "canary_sky_bloom_plus_ao_ms": { "clean_ms": CANARY_CLEAN_MS, "runs": compare(&["canary"], &canary_b, &canary_n, Z_PASS, |_| PASS_FLOOR_MS)["canary"] },
        }));
    }
    // whole clips and shots files, a side at a time (the traffic rebuilt from its seed for each).
    let clip = job.clip.as_ref().map(|c| clip_file(io, job, c, out)).transpose()?;
    let mut evidence = vec![];
    for (kind, file) in [("clip", clip), ("shots", job.shots.clone())] {
        let Some(file) = file else { continue };
        lab.in_time()?;
        // Only the legacy route replaces the live simulation.
        lab.placed |= !isolated;
        for (tag, side) in [("base", &job.base), ("new", &job.new)] {
            if isolated { lab.in_time()?; }
            lab.status("running", Some(&format!("{} {kind} {tag}", job.name)));
            apply_side(io, lab, side, true)?;
            let dir = out.join(format!("{kind}-{tag}"));
            let mode = if kind == "clip" { super::shots::Mode::Clip(file.clone()) } else { super::shots::Mode::File(file.clone()) };
            // Match a fresh still on both sides. Settle pumps zero dt and
            // weather wind follows world_time_s only at the zero epoch.
            if kind == "shots" {
                io.props.set_clock(0.0);
                if eo_render::lab::toggle("shot_recut").as_deref() == Some("1") {
                    anyhow::ensure!(recut, "unexpected shot_recut override");
                    io.renderer.look.sky.lab_recut_shots();
                } else {
                    anyhow::ensure!(!recut, "missing shot_recut on {tag}");
                }
            }
            if side.toggles.contains_key("shot_cold_camera_banks") {
                let selected = eo_render::lab::toggle("shot_cold_camera_banks");
                anyhow::ensure!(selected.as_deref() == Some(if cold_banks { "1" } else { "0" }),
                    "shot_cold_camera_banks override missing or different on {tag}");
            }
            if side.toggles.contains_key("shot_agents") {
                let selected = eo_render::lab::toggle("shot_agents");
                anyhow::ensure!(selected.as_deref() == Some(if isolated { "1" } else { "0" }),
                    "shot_agents override missing or different on {tag}");
            }
            if let Some(cards) = &fixed {
                lab.in_time()?;
                let super::shots::Io {
                    ctx, renderer, world, models, props, agents, args, color, attach, resolve, targets,
                } = shots_io(io);
                agents.with_shot_agents(world, args, |agents| {
                    props.reset_shot_parking(agents.occupied_stalls());
                    super::shots::run_agent_shots(&mut super::shots::Io {
                        ctx, renderer, world, models, props, agents, args, color, attach, resolve, targets,
                    }, mode, &dir, cards)
                })?;
                lab.in_time()?;
            } else {
                super::shots::run(&mut shots_io(io), mode, &dir)?;
            }
            // The shot sidecar and its device receipts have all been saved.
            // Retire the base's camera feedback before selecting a new side;
            // the final side and any errors are handled before host restore.
            if cold_banks && tag == "base" {
                anyhow::ensure!(finish_cold_banks(io.renderer),
                    "cold camera bank teardown failed before switching sides");
            }
            evidence.push(json!({ "kind": kind, "side": tag, "dir": dir }));
        }
    }
    let mut code = serde_json::Map::new();
    #[cfg(feature = "engine")]
    for (tag, side) in [("base", &job.base), ("new", &job.new)] {
        if let (Some(c), Some(s)) = (side.code.as_deref(), &mut lab.swaps) {
            // (both sides from one folder: its marks hold both sides' calls and are taken once)
            let taken = (tag == "new" && job.base.code == job.new.code).then(|| code.get("base").cloned()).flatten();
            let taken = taken.unwrap_or_else(|| {
                let [called, built, not] = s.take_called(c);
                json!({ "called": called, "built_pipelines": built, "not_called": not })
            });
            code.insert(tag.to_string(), taken);
        }
    }
    #[cfg(eo_resident_host)]
    let replay = crate::play::resident::replay([job.base.code.as_deref(), job.new.code.as_deref()])?;
    #[cfg(not(eo_resident_host))]
    let replay = Value::Null;
    Ok(json!({
        "code": code, "resident_replay": replay,
        "name": job.name, "track": job.track, "host": if io.here.is_some() { "live game" } else { "bench" },
        "quality": io.args.quality.name(), "size": [io.color.width(), io.color.height()],
        "still_loading": lab.loading, "kit_room": lab.kit_room, "objects_dropped": lab.dropped, "objects_dropped_lists": lab.dropped_lists, "clips_and_shots": evidence,
        "base": job.base.json(), "new": job.new.json(),
        "order_per_segment_and_round": "one run not counted, then base new new base, the next round new base base new, and so on",
        "rounds": job.rounds, "frames": job.frames, "warmup": job.warmup, "in_flight": job.in_flight, "place_agents": job.place_agents, "moving": job.moving,
        "hour": io.renderer.look.time_of_day(), "weather": super::shots::weather_name(io.renderer.look.sky.options().weather),
        "gpu_wait_ms": gpu_wait_ms, "untimed_frames": untimed,
        "rebuilt_traced_passes": rebuilds,
        "built_for_size": eo_render::pipeline_threads::built_for_size(),
        "overlay_files_not_rebuilt": lab.ignored, "partly_applied": partly,
        "asset_warnings": swapped.warnings, "assets_swapped": lab.assets.report(), "agent_sets": lab.libraries.report(), "keep_new": job.keep_new,
        "how_to_read": "gpu_serial_ms and late_to_water_serial_ms are serial shares (end minus the previous pass's end): trust these. lighting_passes_ms_OVERLAPPING_spans are begin..end spans that overlap (a render pass's begin is its vertex stage): orientation only. A run's value is the mean of its frames without the top and bottom tenth; base/new are means over runs; proves_ms is the smallest change these runs can prove, clear says the delta is past it. canary over ~1.5 ms means other GPU work ran beside the job: compare the least frames of each pass in frames_by_run then. Captures: null_base_vs_base is this job's floor; new_vs_base must be inside it for class A.",
        "segments": segments,
        "captures": captures,
        "phase": 2,
        "memory": {
            "start": mem0,
            "end": memory(),
            "how_to_read": "pressure_level 1 normal, 2 warn, 4 critical (kern.memorystatus_vm_pressure_level); swapouts and decompressions rising during the job, or a level over 1, mean the machine was paging: rerun when it is quiet. lab_rss_gib / lab_peak_rss_gib: this process.",
        },
        "job_s": t.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jobs_hour_is_a_time_of_day() {
        assert_eq!(job_hour(&json!({})).unwrap(), None);
        assert_eq!(job_hour(&json!({"hour": 21.5})).unwrap(), Some(21.5));
        for bad in [json!({"hour": -1}), json!({"hour": 24.5}), json!({"hour": "night"}), json!({"hour": null})] {
            assert!(job_hour(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn live_reseed_tracks_actual_agent_placements() {
        let mut job = Job {
            response: None, name: "replay".into(), track: String::new(),
            base: Side::default(), new: Side::default(), segments: vec![0],
            frames: 32, warmup: 10, rounds: 4, captures: vec![], capture_frames: 48,
            exit_after: false, allow_ignored: false, in_flight: 2, held: vec![],
            timing: true, clip: None, shots: None, keep_new: false,
            hour: None, weather: None, place_agents: false, moving: false,
        };
        assert!(!job.reseeds_agents());
        job.place_agents = true;
        assert!(job.reseeds_agents());
        job.place_agents = false;
        job.moving = true;
        assert!(job.reseeds_agents());
        job.timing = false;
        assert!(!job.reseeds_agents());
        job.captures.push(Cap { seg: 0, frame: 0, eye: None, target: None, fov: None,
            place_agents: true, aim_car: None, label: None });
        assert!(job.reseeds_agents());
        job.captures.clear();
        job.clip = Some(json!({}));
        assert!(job.reseeds_agents());
        job.clip = None;
        job.shots = Some("city.shots.json".into());
        assert!(job.reseeds_agents());
    }

    #[test]
    fn shot_agents_admits_matched_live_stills_only() {
        fn job() -> Job {
            Job {
                response: None,
                name: "agent-test".into(), track: String::new(),
                base: Side::default(), new: Side::default(), segments: vec![0],
                frames: 32, warmup: 10, rounds: 4, captures: vec![], capture_frames: 48,
                exit_after: false, allow_ignored: false, in_flight: 2, held: vec![],
                timing: false, clip: None, shots: Some("city.shots.json".into()), keep_new: false,
                hour: None, weather: None, place_agents: false, moving: false,
            }
        }
        let mut j = job();
        let t = |v: &str| Side::parse(Some(&json!({"toggles":{"shot_agents":v}}))).unwrap();
        assert!(!j.isolated_agents(true).unwrap());
        j.base = t("1");
        assert!(j.isolated_agents(true).is_err());
        j.new = t("0");
        assert!(j.isolated_agents(true).is_err());
        j.base = t("0");
        assert!(!j.isolated_agents(true).unwrap());
        j.base = t("2");
        j.new = t("2");
        assert!(j.isolated_agents(true).is_err());
        j.base = t("1");
        j.new = t("1");
        j.new.dir = Some("wgsl-preview".into());
        assert!(j.isolated_agents(true).unwrap());
        assert!(j.isolated_agents(false).is_err());
        let mut request = json!({"shots":"city.shots.json","timing":false,"captures":[]});
        assert!(can_prepare_agents(&request, &j.base, &j.new, true));
        assert!(!can_prepare_agents(&request, &j.base, &j.new, false));
        request["captures"] = Value::Null;
        assert!(!can_prepare_agents(&request, &j.base, &j.new, true));
        request["captures"] = json!([]);
        j.timing = true;
        assert!(j.isolated_agents(true).is_err());
        j.timing = false;
        j.clip = Some(json!({}));
        assert!(j.isolated_agents(true).is_err());
        j.clip = None;
        j.new.cars.insert("car".into(), "car.glb".into());
        assert!(j.isolated_agents(true).is_err());
        assert!(!can_prepare_agents(&request, &j.base, &j.new, true));
        j.new.cars.clear();
        j.base.code = Some("code".into());
        assert!(j.isolated_agents(true).is_err());
        j.base.code = None;
        j.captures.push(Cap { seg: 0, frame: 0, eye: None, target: None, fov: None,
            place_agents: true, aim_car: None, label: None });
        assert!(j.isolated_agents(true).is_err());
    }

    #[test]
    fn shot_cold_camera_banks_requires_matching_isolated_paused_recuts() {
        let side = |banks: &str, agents: &str, recut: &str| Side::parse(Some(&json!({
            "toggles":{"shot_cold_camera_banks":banks,"shot_agents":agents,"shot_recut":recut}
        }))).unwrap();
        let off = side("0", "0", "0");
        let on = side("1", "1", "1");
        let no_isolate = side("1", "0", "1");
        let no_recut = side("1", "1", "0");
        let request = json!({"shots":"poses.json","timing":false,"captures":[]});
        assert!(can_prepare_cold_banks(&request, &off, &off, false));
        assert!(can_prepare_cold_banks(&request, &on, &on, true));
        assert!(!can_prepare_cold_banks(&request, &on, &on, false));
        assert!(!can_prepare_cold_banks(&request, &off, &on, true));
        assert!(!can_prepare_cold_banks(&request, &no_isolate, &no_isolate, true));
        assert!(!can_prepare_cold_banks(&request, &no_recut, &no_recut, true));
        let mut clip = request.clone();
        clip["clip"] = json!("clip.json");
        assert!(!can_prepare_cold_banks(&clip, &on, &on, true));
    }

    #[test]
    fn shot_recut_requires_matching_replay_requests() {
        let absent = Side::default();
        let toggle = |value: &str| Side::parse(Some(&json!({"toggles":{"shot_recut":value}}))).unwrap();
        let on = toggle("1");
        let off = toggle("0");
        assert!(!paired_shot_recut(&absent, &absent).unwrap());
        assert!(!paired_shot_recut(&off, &off).unwrap());
        assert!(paired_shot_recut(&on, &on).unwrap());
        assert!(paired_shot_recut(&absent, &on).is_err());
        assert!(paired_shot_recut(&on, &off).is_err());
        assert!(paired_shot_recut(&toggle("2"), &toggle("2")).is_err());
    }

    #[test]
    fn cpu_code_switches_without_invalidating_the_pipeline_set() {
        let dir = std::env::temp_dir().join(format!("eo-pipeline-key-{}-{}", std::process::id(), now_s()));
        let lab = Lab::new(&dir).unwrap();
        let mut side = Side { code: Some(dir.join("cpu")), reuse_pipelines: true, ..Side::default() };
        assert_eq!(lab.built(&side), lab.built(&Side::default()));
        assert_ne!(side, Side::default());
        side.dir = Some(dir.join("shader"));
        assert_ne!(lab.built(&side), lab.built(&Side::default()));
        side.dir = None;
        side.reuse_pipelines = false;
        assert_ne!(lab.built(&side), lab.built(&Side::default()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_verdict_stands_out_of_the_runs_scatter() {
        let clear = |b: &[f64], n: &[f64]| verdict(b, n, Z_FRAME, 0.1)["clear"].as_bool().unwrap();
        // the null job of 2026-12-16 that read "faster": one round proves nothing.
        assert!(!clear(&[23.626, 23.41], &[23.141, 23.029]));
        // null jobs of the same day, runs of 32 frames.
        assert!(!clear(&[28.306, 27.986, 28.854, 28.71, 29.145, 29.042], &[28.027, 28.03, 28.401, 28.766, 28.806, 28.57]));
        assert!(!clear(&[22.947, 23.096, 22.485, 22.255, 21.667, 22.089], &[22.35, 22.663, 22.314, 21.641, 22.342, 22.385]));
        // steady drift, no change: the order cancels it.
        let drift = |at: &[usize]| at.iter().map(|i| 23.0 - 0.1 * *i as f64).collect::<Vec<_>>();
        let v = verdict(&drift(&[0, 3, 5, 6]), &drift(&[1, 2, 4, 7]), Z_FRAME, 0.1);
        assert!(!v["clear"].as_bool().unwrap() && v["delta"].as_f64().unwrap().abs() < 1e-6, "{v}");
        // a real 1.5 ms among 0.3 ms of scatter; a change below the floor.
        assert!(clear(&[23.6, 23.4, 23.5, 23.3, 23.6, 23.4], &[22.0, 21.9, 22.1, 21.8, 22.0, 21.9]));
        assert!(!clear(&[23.0; 6], &[22.95; 6]));
        assert!((t_quantile(Z_FRAME, 14.0) - 2.977).abs() < 0.03 && (t_quantile(Z_FRAME, 6.0) - 3.707).abs() < 0.08);
        assert!(compare(&["a", "b"], &[vec![1.0, f64::NAN], vec![1.0, f64::NAN]], &[vec![1.0, 1.0], vec![1.0, 1.0]], Z_PASS, |_| 0.1).get("b").is_none());
    }

    #[test]
    fn a_small_change_is_found_among_the_repeats_noise() {
        let (w, h) = (320, 160);
        // noise of up to 6 of 255 that differs from picture to picture
        let noisy = |seed: u32| -> Vec<u8> {
            let mut s = seed;
            (0..w * h * 4).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); 100 + (s >> 24) as u8 % 7 }).collect()
        };
        let (b, b2, mut n) = (noisy(1), noisy(2), noisy(3));
        assert_eq!(local_change(w, h, &b, &b2, &n)["areas"], 0);
        // one 32 px square 12 levels brighter: 2 % of the picture.
        for y in 64..96 {
            for x in 160..192 {
                n[(y * w + x) * 4] += 12;
            }
        }
        let v = local_change(w, h, &b, &b2, &n);
        assert_eq!((v["areas"].as_u64(), &v["box"]), (Some(4), &json!([160, 64, 192, 96])), "{v}");
    }

    #[test]
    fn a_job_that_cannot_write_its_answer_leaves_the_running_queue() {
        let dir = std::env::temp_dir().join(format!("eo-lost-job-{}-{}", std::process::id(), now_s()));
        let lab = Lab::new(&dir).unwrap();
        let fail = |name: &str| {
            let entry = format!("123-{name}.json");
            let running = dir.join("running").join(&entry);
            write_json(&running, &json!({"name": name})).unwrap();
            lab.status("running", Some(name));
            lab.fail_unanswered(&dir.join("queue").join(&entry), &anyhow!("disk full"));
            assert!(!running.exists());
            assert!(dir.join("failed").join(entry).is_file());
            let status: Value = serde_json::from_slice(&std::fs::read(dir.join("status.json")).unwrap()).unwrap();
            assert_eq!(status["state"], "idle");
        };
        fail("retry");
        let result: Value = serde_json::from_slice(&std::fs::read(dir.join("out/retry/result.json")).unwrap()).unwrap();
        assert_eq!(result["name"], "retry");
        assert_eq!(result["status"], "failed");
        assert!(result["error"].as_str().unwrap().contains("disk full"));
        // A file in place of the output directory forces the fallback write to fail too.
        std::fs::write(dir.join("out/blocked"), b"").unwrap();
        fail("blocked");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_job_is_answered_under_its_own_name() {
        assert!(plain_name("ab-193658-066d") && plain_name("v1.2_x"));
        assert!(!plain_name("") && !plain_name("../out") && !plain_name(".hidden") && !plain_name("a b"));
    }
}

#[cfg(test)]
mod cpu_part_tests {
    use super::*;

    #[test]
    fn lab_cpu_parts_name_every_row() {
        let mut row = [0.0; CPU_PARTS.len()];
        row[2] = 4.5;
        let v = parts_json(&[row, [1.0; CPU_PARTS.len()]]);
        assert_eq!(v["crowd_and_traffic"], json!([4.5, 1.0]));
        assert_eq!(v.as_object().unwrap().len(), CPU_PARTS.len());
        let mut last = Instant::now();
        let first = last;
        assert!(lap(&mut last) >= 0.0 && last >= first);
    }
}
