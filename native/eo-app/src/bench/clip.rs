//! Moving clips along a camera path: `eo-app --clip FILE.json --out DIR`
//! renders every frame at 60 Hz of wall time (streaming, traffic, water and
//! clouds running, the temporal resolve in motion, as card 8 of the scene
//! cards does) and writes every `60 / fps`-th as `DIR/<name>/NNNN.png`, with
//! `DIR/<name>.json` recording each written frame's camera, the late frames
//! and the streaming state. It is how a level-of-detail switch, a thin
//! member's anti-aliasing or a tile boundary is judged in motion, which a
//! still cannot show.
//!
//! FILE.json is a clip or an array of clips:
//! `{"name", "seconds", "fps" (10), "time_of_day" (13), "fov" (degrees),
//! "day_of_year" (1-365), "sky" ("cloudless", "cirrus" or "fair_cumulus"),
//! "keys": [{"t" (seconds), "eye": [x, y, z], "look_at": [x, y, z]}, ...]}`
//! in game metres (x east, y up, z south). `day_of_year` and `sky` are read
//! and applied as a still's (shots.rs `day_and_sky`, `apply_day_and_sky`;
//! `--no-photo-date` ignores the date); without them the clip is drawn on the
//! game's date with the sky that date draws, as before. `weather` (a preset's
//! name, as `--weather` takes it, or `"schedule"`) and `world_time_s` (the
//! world clock at the first frame, else `--world-time`) set the weather; the
//! clock runs at 1 s a second through the clip, so a schedule's gusts and
//! fronts move as in play (the sea is re-planned when they move it, and the
//! water then runs as play runs it: a new plan eased in, no still's foam
//! warm-up). Without `weather` the clip is clear, as before. The eye and the target run
//! through the keys on a Catmull-Rom spline (uniform in key index, timed by
//! `t`), so the camera's speed is continuous through each key.
//! `hour_end` (with `time_of_day` as the start) moves the hour through the clip, eased at both
//! ends, so dusk falls and the lamps come on in one move; past 24 wraps to the next morning.
//! With `hour_step_at_s`, hold the initial hour until that time in seconds, then hold `hour_end`.
//! `"player_car"`, `"mount"` and `"track"` film the player's own car under the game's physics
//! (clip_drive.rs); `"hud": true` draws the game's HUD on the written frames (clip_hud.rs).
//! `"sound": true` writes `sound.wav` (48 kHz stereo float, as long as the frames) and
//! `sound.json` (each bank file heard, its source and licence) beside them.
//! A key may carry `f_number`, with `focus_m` (m) or without (the camera's aim, or the car): the
//! clip's own lens under the camera model, pulled between the keys (cine_post `lens_at`).
//! `water_clock` sets the sea's clock at the first frame (s; a still's `water_clock`), so that a chosen
//! wave passes in the shot.
//! `house_door_at_s` opens the furnished house's front door (`--beaver-house`) that many seconds in.
//! `"player"` plays the game itself and films it with play's camera (clip_foot.rs; the keys
//! then give only the lens and where the bench streams in).
//! `near` is the near plane (m), for a camera indoors. With `"walker": true`
//! the eye is a person's on foot (or the eye's height in metres, 1.7 without one): walk-in houses open round them and the front
//! door swings as they reach it, as in play. `"moves": [{"at_s": 40.8, "part":
//! "back_door", "open": true}]` then opens or shuts the nearest part of that id;
//! a move of `front_door` makes that door wait for its times.
//! With `"train_car":{"line":"BART","direction":0,"car":0}`, both vectors
//! are metres from that car's centre at rail height, +X to the right when
//! looking toward its nose (+Z), +Y up. Cars count from the front at zero.

mod layers;

use super::shots::{self, Io, WATER_CLOCK_S};
use super::{clip_drive, clip_foot, clip_hud};
use super::{read_color, write_png};
use anyhow::{Context, Result, anyhow, bail};
use eo_render::camera::Camera;
use eo_render::sky::WeatherMode;
use eo_sky::Kind;
use glam::DVec3;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

// Save the lens supplied to Renderer::update even on cameras without a
// cluster bank. This matrix precedes temporal jitter in the render pass.
fn record_camera_projection(record: &mut Value, cam: &Camera) {
    record["near"] = json!(cam.near);
    record["camera_projection"] = json!({
        "near": cam.near, "far": cam.far, "aspect": cam.aspect,
        "fov_y_deg": cam.fov_y_deg, "roll": cam.roll, "jitter": cam.jitter,
        "view_projection_columns": cam.view_proj().to_cols_array_2d(),
    });
}

struct Key {
    t: f64,
    eye: DVec3,
    at: DVec3,
    /// (`focus_m`, `f_number`) the lens at this key; without any, the camera's own focus.
    focus: Option<f64>,
    stop: Option<f64>,
}

#[derive(Deserialize, serde::Serialize)]
struct TrainCar {
    line: String,
    direction: u8,
    car: usize,
}

struct Clip {
    name: String,
    seconds: f64,
    fps: f64,
    hour: f64,
    /// (`hour_end`) The hour the clip ends at, eased from `hour`.
    hour_end: Option<f64>,
    hour_step_at_s: Option<f64>,
    /// (`flock`) a pigeon flock put down on the ground at (x, z) with this many birds; with
    /// `flush_at_s` the scare is beside it, on the camera's side.
    flock: Option<([f64; 2], u8)>,
    /// (`dog_walk`) a walker with a dog from one (x, z) toward another at m/s.
    dog_walk: Option<([f64; 2], [f64; 2], f64)>,
    /// (`player_car`, `mount`, `track`) The player's own car (clip_drive.rs).
    drive: Option<clip_drive::Spec>,
    /// (`player`) One person playing (clip_foot.rs).
    foot: Option<clip_foot::Spec>,
    /// (`hud`) The game's HUD over the written frames.
    hud: bool,
    /// (`sound`) `sound.wav` beside the frames: play's own audio on the clip's ticks.
    sound: bool,
    /// (`water_clock`) The sea's clock at the first frame, s.
    water_clock: Option<f64>,
    /// (`house_door_at_s`) When the furnished house's front door starts to open.
    house_door: Option<f64>,
    fov: f64,
    /// The day of the year the sun is placed on (`day_of_year`).
    day: Option<f64>,
    /// A clear day's sky (`sky`).
    sky: Option<eo_sky::clouds::SkyState>,
    /// The weather (`weather`; clear without it).
    weather: WeatherMode,
    /// The world clock at the first frame, s (`world_time_s`; `--world-time` without it).
    world_time: Option<f64>,
    /// Optional cut into the same railway timetable as a still's agent_sim_time_s.
    rail_time: Option<f64>,
    train_car: Option<TrainCar>,
    keys: Vec<Key>,
    /// (`ride`) A lift ride seen from the rider's eye: the lift's id, up from its bottom stop or down from its
    /// top, the seconds stood at the stop before interact; the keys are then the ride's (none needed).
    ride: Option<(String, bool, f64)>,
    /// (`flush_at_s`) Optional clip time (s) at which the camera eye acts as an on-foot player to flush nearby birds.
    flush_at_s: Option<f64>,
    /// (`track_creature`) Optional `"crow"` or `"pigeon"`: smoothly steers `look_at` to follow nearby / taking-off birds.
    track_creature: Option<String>,
    /// Optional authored IDs to observe in this clip's real LOD pass.
    track_models: Vec<String>,
    /// Imported placement IDs without the object/ prefix. The existing settings layer controls movement.
    track_plants: Vec<String>,
    secondary_layers: layers::Schedule,
    /// (`liquid_impulses`) Optional scripted moving fluid impulses (footsteps, tires, hulls) fed to `LiquidGpu` each 60 Hz frame.
    liquid_impulses: Vec<ScriptedImpulse>,
    /// (`anchor`) Optional named camera preset (`conservatory_wing`, `conservatory_dome`, `rustic_bridge`, `north_bank`).
    /// When set, key `eye`/`look_at` and impulse `from`/`to` act as world-metre offsets from that camera's `(eye, eye + fwd * 12)`.
    anchor: Option<String>,
    /// (`near`) The near plane (m).
    near: Option<f32>,
    /// (`walker`) The eye is a person's on foot, and what their hand opens or shuts on the way.
    walker: Option<f64>,
    population: Option<(usize, Option<usize>)>,
    moves: Vec<PartMove>,
}

#[derive(Deserialize)]
pub(super) struct PartMove {
    at_s: f64,
    part: String,
    #[serde(default = "yes")]
    open: bool,
}

/// A move of this name is the walk-in house's own front door: named once, it waits for its
/// times instead of swinging as it is reached.
const FRONT_DOOR: &str = "front_door";

fn yes() -> bool {
    true
}

/// `walker`: true for the bench's eye height, or a height in metres.
fn walker_eye(v: Option<&Value>) -> Result<Option<f64>> {
    match v {
        None | Some(Value::Null | Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(f64::from(crate::bench::EYE_HEIGHT_M))),
        Some(v) => v.as_f64().filter(|h| (0.3..=2.5).contains(h)).map(Some).ok_or_else(|| anyhow!("walker is true or an eye height of 0.3 to 2.5 m")),
    }
}

/// A still's `walker` (eye height) and `open` (what stands open), or None without a walker.
pub(super) fn still_walker(shot: &serde_json::Map<String, Value>) -> Result<Option<(f64, Vec<PartMove>)>> {
    let open: Vec<String> = shot.get("open").map(Vec::deserialize).transpose().context("open is a list of part ids")?.unwrap_or_default();
    let eye = walker_eye(shot.get("walker"))?;
    if eye.is_none() && !open.is_empty() {
        bail!("open needs \"walker\"");
    }
    Ok(eye.map(|h| (h, open.into_iter().map(|part| PartMove { at_s: 0.0, part, open: true }).collect())))
}

/// Waiting for a floor or door can take any number of upload ticks.
/// Keep draw stamps for the warm-up and recorded frames.
pub(super) fn submit_loading_tick(io: &Io, cam: &Camera) {
    io.renderer.update_streaming(&io.ctx.queue, cam);
    eo_render::pace::submit_tick(&io.ctx.device, &io.ctx.queue);
    let _ = io.ctx.device.poll(eo_render::wgpu::PollType::Poll);
}

/// No ground: the walker's height is the camera's.
struct NoGround;

impl eo_player::world::GroundProvider for NoGround {
    fn ground_y(&self, _x: f64, _z: f64) -> f64 {
        -1.0e4
    }
}

/// (`walker`) The person whose eye the camera is: play's own doors and parts, with no body to stop.
pub(super) struct Walker {
    cw: eo_player::CollisionWorld,
    player: eo_player::Player,
    doors: crate::kit_doors::KitDoors,
    hands: Option<crate::house_interact::HouseInteraction>,
    next: usize,
    eye_m: f64,
}

impl Walker {
    pub(super) fn new(world: &crate::World, eye: DVec3, eye_m: f64) -> Self {
        let empty = std::sync::Arc::new(eo_player::BuildingSet::empty());
        let mut doors = crate::kit_doors::KitDoors::default();
        doors.items = world.house_items.clone();
        Self {
            cw: eo_player::CollisionWorld::new(std::sync::Arc::new(NoGround), empty, 1),
            player: eo_player::Player::new(eye - DVec3::Y * eye_m, 0.0),
            doors,
            hands: crate::house_interact::for_world(world.stucco_house_dynamic.clone()),
            next: 0,
            eye_m,
        }
    }

    /// One frame before the models' pump: the feet under the eye, the doors round them.
    fn before(&mut self, io: &mut Io, cam: &Camera, t: f64, moves: &[PartMove]) {
        let feet = cam.eye.as_dvec3() - DVec3::Y * self.eye_m;
        self.player.character.teleport_feet(feet);
        // before the first house opens: its door would start to swing in the same frame
        self.doors.only_by_name |= moves.iter().any(|m| m.part == FRONT_DOOR);
        while let Some(m) = moves.get(self.next).filter(|m| m.at_s <= t) {
            self.next += 1;
            if !self.hands.as_mut().is_some_and(|h| h.ask(feet, &m.part, m.open)) && !(m.part == FRONT_DOOR && self.front_door(feet, m.open)) {
                eprintln!("clip: no part '{}' near the camera at {t:.1} s", m.part);
            }
        }
        if let Some(kit) = io.models.kit.as_ref() {
            self.doors.update(1.0 / 60.0, feet, &mut self.cw, kit);
            for e in self.doors.take_shops() {
                io.agents.open_shop(&e);
            }
            self.doors.upload(kit, io.renderer, &io.ctx.queue);
        }
        crate::house_items::before_pump(io.models.items.as_mut(), self.hands.as_ref(), feet, cam.forward(), true);
        io.models.set_open_doors(self.hands.as_ref(), Some(&self.doors));
    }

    /// (A still) What `moves` names stands open and everything else shut, once the items of the
    /// houses round the eye are in.
    pub(super) fn stand(&mut self, io: &mut Io, cam: &Camera, moves: &[PartMove], timeout_s: f64) -> Result<()> {
        self.run(io, cam, moves, timeout_s, true)
    }

    /// Shuts what `moves` and the walk opened, for the next clip or still.
    pub(super) fn leave(&mut self, io: &mut Io, cam: &Camera, moves: &[PartMove]) -> Result<()> {
        let shut: Vec<PartMove> = moves.iter().map(|m| PartMove { at_s: 0.0, part: m.part.clone(), open: false }).collect();
        self.next = 0;
        for e in self.doors.open_entries() {
            self.doors.set_front_door_open(e.building, false);
        }
        let done = self.run(io, cam, &shut, 10.0, false);
        io.models.set_open_doors(None, None);
        crate::house_items::forget_walker(io.models.items.as_mut());
        done
    }

    /// Steps the doors with the eye standing still until all are at rest.
    fn run(&mut self, io: &mut Io, cam: &Camera, moves: &[PartMove], timeout_s: f64, wait_for_items: bool) -> Result<()> {
        let end = Instant::now() + Duration::from_secs_f64(timeout_s);
        let mut at_rest = 0;
        self.doors.only_by_name = true;
        while at_rest < 30 {
            // the furniture alone: the rest of the city streams in and out while the eye stands,
            // and the caller settles it afterwards
            let arrived = !wait_for_items || io.models.furniture_in().is_none_or(|there| there && !self.doors.open_entries().is_empty());
            self.before(io, cam, if arrived { 0.0 } else { -1.0 }, moves);
            io.models.pump(io.ctx, io.renderer, io.world, cam)?;
            self.after(io);
            submit_loading_tick(io, cam);
            let moving = self.doors.moving() || self.hands.as_ref().is_some_and(|h| h.parts_moving());
            at_rest = if arrived && !moving { at_rest + 1 } else { 0 };
            if Instant::now() > end {
                eprintln!("walker: doors not at rest after {timeout_s:.0} s (houses open: {}, furniture in: {:?}, a door moving: {moving}): {}", self.doors.open_entries().len(), io.models.furniture_in(), io.models.unsettled());
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }

    /// Opens or shuts the front door nearest `feet`. False: no open house here.
    fn front_door(&mut self, feet: DVec3, open: bool) -> bool {
        let far = |e: &eo_render::enterable::KitEntry| crate::kit_doors::door_distance(e, feet);
        let Some(e) = self.doors.open_entries().into_iter().min_by(|a, b| far(a).total_cmp(&far(b))) else { return false };
        self.doors.set_front_door_open(e.building, open);
        true
    }

    fn after(&mut self, io: &mut Io) {
        crate::house_items::after_pump(io.models.items.as_mut(), self.hands.as_mut());
        if let Some(hi) = &mut self.hands {
            hi.step(1.0 / 60.0, &mut self.player, false, Some(&self.doors), &mut self.cw);
            self.doors.set_exit_moves(hi.exit_moves());
            hi.upload(io.renderer, &io.ctx.queue, io.models.stucco_house_light_base, io.models.shop_lights_generation);
        }
    }
}

struct ScriptedImpulse {
    from: DVec3,
    to: DVec3,
    t0: f64,
    t1: f64,
    radius: f32,
    strength: f32,
    stomp_mps: f32,
    stride_hz: f64,
}

impl ScriptedImpulse {
    fn emit_at(&self, t: f64, out: &mut Vec<eo_render::liquid::LiquidImpulse>) {
        if t < self.t0 || t > self.t1 {
            return;
        }
        let span = (self.t1 - self.t0).max(1e-6);
        let u = ((t - self.t0) / span).clamp(0.0, 1.0);
        let pos = self.from.lerp(self.to, u);
        let vel = (self.to - self.from) / span;
        let v3 = [vel.x as f32, -self.stomp_mps, vel.z as f32];
        if self.stride_hz > 0.0 {
            let phase = (t - self.t0) * self.stride_hz * std::f64::consts::TAU;
            let spd = vel.x.hypot(vel.z);
            let fwd = if spd > 1e-4 { [vel.x / spd, vel.z / spd] } else { [0.0, 1.0] };
            let right = [-fwd[1], fwd[0]];
            let step_l = (0.55 + 0.45 * phase.sin().max(0.0)) as f32;
            let step_r = (0.55 + 0.45 * (-phase.sin()).max(0.0)) as f32;
            let stride = 0.22 * (spd / 2.5).min(1.0) * phase.sin();
            for (side, pulse) in [(-1.0_f64, step_l), (1.0_f64, step_r)] {
                let ox = right[0] * (0.16 * side) + fwd[0] * (stride * side);
                let oz = right[1] * (0.16 * side) + fwd[1] * (stride * side);
                out.push(eo_render::liquid::LiquidImpulse::new(
                    [(pos.x + ox) as f32, pos.y as f32, (pos.z + oz) as f32],
                    self.radius,
                    v3,
                    self.strength * pulse,
                ));
            }
        } else {
            out.push(eo_render::liquid::LiquidImpulse::new(
                [pos.x as f32, pos.y as f32, pos.z as f32],
                self.radius,
                v3,
                self.strength,
            ));
        }
    }
}

/// `"flock": {"at": [x, z], "birds": n}`: world metres, 1 to 32 birds.
fn parse_flock(c: &Value) -> Result<Option<([f64; 2], u8)>> {
    let Some(v) = c.get("flock") else { return Ok(None) };
    let at: [f64; 2] = serde_json::from_value(v["at"].clone()).context("flock.at is [x, z]")?;
    let birds = v["birds"].as_u64().filter(|n| (1..=32).contains(n)).context("flock.birds is 1 to 32")?;
    Ok(Some((at, birds as u8)))
}

/// `"dog_walk": {"from": [x, z], "to": [x, z], "speed": m/s}` (speed 1.1 by default).
fn parse_dog_walk(c: &Value) -> Result<Option<([f64; 2], [f64; 2], f64)>> {
    let Some(v) = c.get("dog_walk") else { return Ok(None) };
    let point = |k: &str| serde_json::from_value::<[f64; 2]>(v[k].clone()).with_context(|| format!("dog_walk.{k} is [x, z]"));
    Ok(Some((point("from")?, point("to")?, v["speed"].as_f64().unwrap_or(1.1).clamp(0.0, 4.0))))
}

fn load(path: &Path) -> Result<Vec<Clip>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("{} does not parse", path.display()))?;
    parse(v).with_context(|| format!("clip file {}", path.display()))
}

fn tracked_names(c: &Value, field: &str, limit: usize) -> Result<Vec<String>> {
    let Some(raw) = c.get(field) else { return Ok(Vec::new()) };
    let ids = raw.as_array().with_context(|| format!("{field} must be an array of IDs"))?;
    anyhow::ensure!(ids.len() <= limit, "too many IDs in {field}");
    let mut names = Vec::new();
    for id in ids {
        let name = id.as_str().filter(|s| !s.trim().is_empty()).with_context(|| format!("invalid ID in {field}"))?;
        if field == "track_plants" {
            anyhow::ensure!(name.starts_with(crate::park_aaa_assets::motion::PREFIX), "expected imported placement ID {name}");
        }
        anyhow::ensure!(!names.iter().any(|s| s == name), "duplicate ID in {field}: {name}");
        names.push(name.to_owned());
    }
    Ok(names)
}

fn plant_index(plants: &[crate::park_aaa_assets::motion::Plant], id: &str) -> Result<usize> {
    let mut matches = plants.iter().enumerate().filter(|(_, p)| p.object == id);
    let (index, _) = matches.next().with_context(|| format!("unknown tracked plant {id}"))?;
    anyhow::ensure!(matches.next().is_none(), "ambiguous tracked plant {id}");
    Ok(index)
}

struct ModelTrack {
    index: usize,
    previous: Option<crate::models::ModelState>,
    changes: Vec<Value>,
}

impl ModelTrack {
    fn update(&mut self, tick: usize, state: crate::models::ModelState) {
        if self.previous != Some(state) {
            self.changes.push(json!({"sim_frame":tick, "state":format!("{state:?}")}));
            self.previous = Some(state);
        }
    }
}

struct ModelCapture {
    watch: eo_render::hlod::observer::Watch,
    tracks: Vec<ModelTrack>,
    plants: Vec<usize>,
}

impl ModelCapture {
    fn new(io: &Io, names: &[String], placements: &[String]) -> Result<Option<Self>> {
        if names.is_empty() && placements.is_empty() {
            return Ok(None);
        }
        let buildings = &io.world.authored.buildings;
        let mut groups = Vec::new();
        let mut tracks = Vec::new();
        for id in names {
            let mut matches = buildings.iter().enumerate().filter(|(_, b)| b.id == *id);
            let (index, b) = matches.next().with_context(|| format!("unknown tracked model {id}"))?;
            anyhow::ensure!(matches.next().is_none(), "ambiguous tracked model {id}");
            groups.push(b.group);
            tracks.push(ModelTrack { index, previous: None, changes: Vec::new() });
        }
        let mut plants = Vec::new();
        let mut plant_rows = Vec::new();
        for id in placements {
            let index = plant_index(&io.models.plant_motion.plants, id)?;
            let plant = &io.models.plant_motion.plants[index];
            for row in plant.rows.clone() {
                let row = u32::try_from(row)?;
                anyhow::ensure!(plant_rows.len() < eo_render::hlod::observer::MAX_PLANT_ROWS
                    && !plant_rows.contains(&row), "too many or overlapping tracked plant rows");
                plant_rows.push(row);
            }
            plants.push(index);
        }
        let watch = eo_render::hlod::observer::Watch::new_with_rows(
            io.ctx, io.renderer, io.models.hlod.as_ref(), &groups, &plant_rows,
        )?;
        Ok(Some(Self { watch, tracks, plants }))
    }

    fn report(&mut self, io: &Io, cam: &Camera) -> Result<Value> {
        let mut receipt = self.watch.read(io.ctx, io.renderer)?;
        let rows = receipt["models"].as_array_mut().context("missing tracked LOD results")?;
        anyhow::ensure!(rows.len() == self.tracks.len(), "missing tracked model");
        for (row, track) in rows.iter_mut().zip(&mut self.tracks) {
            let b = &io.world.authored.buildings[track.index];
            anyhow::ensure!(row["group"] == b.group, "tracked group changed for {}", b.id);
            row["id"] = json!(b.id);
            row["record"] = json!(b.record_key);
            row["source"] = json!(b.asset.url);
            row["revision"] = json!(b.asset.sha256);
            let state = io.models.model_state[track.index];
            row["state"] = json!(format!("{state:?}"));
            row["upload"] = if state == crate::models::ModelState::Resident && row["ready"] == true {
                io.models.tracked_upload(io.renderer, b).unwrap_or(Value::Null)
            } else {
                Value::Null
            };
            row["changes"] = Value::Array(std::mem::take(&mut track.changes));
        }
        receipt["view_gated"] = json!(io.models.model_gated);
        receipt["camera_view_proj"] = json!(cam.view_proj().to_cols_array_2d());
        Ok(receipt)
    }
}

fn parse(v: Value) -> Result<Vec<Clip>> {
    let list = match v {
        Value::Array(a) => a,
        o => vec![o],
    };
    let v3 = |k: &Value, name: &str| -> Result<DVec3> {
        let a = k.get(name).and_then(Value::as_array).ok_or_else(|| anyhow!("a key has no {name}"))?;
        let n = |i: usize| a.get(i).and_then(Value::as_f64).ok_or_else(|| anyhow!("{name}[{i}] is not a number"));
        Ok(DVec3::new(n(0)?, n(1)?, n(2)?))
    };
    let mut out = vec![];
    for c in list {
        let name = c.get("name").and_then(Value::as_str).ok_or_else(|| anyhow!("a clip has no name"))?.to_string();
        let ride = match c.get("ride") {
            None | Some(Value::Null) => None,
            Some(r) => Some((
                r.get("lift").and_then(Value::as_str).ok_or_else(|| anyhow!("clip {name}: a ride names no lift"))?.to_string(),
                r.get("up").and_then(Value::as_bool).unwrap_or(true),
                r.get("after_s").and_then(Value::as_f64).unwrap_or(1.0).max(0.0),
            )),
        };
        let mut keys = vec![];
        for k in c.get("keys").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let lens = |key: &str, lo: f64, hi: f64| match k.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v.as_f64().filter(|v| (lo..=hi).contains(v)).map(Some).ok_or_else(|| anyhow!("clip {name}: {key} is not {lo} to {hi}")),
            };
            let (focus, stop) = (lens("focus_m", 0.25, 1.0e5)?, lens("f_number", 1.0, 32.0)?);
            if focus.is_some() && stop.is_none() {
                bail!("clip {name}: a key with focus_m needs an f_number");
            }
            keys.push(Key { t: k.get("t").and_then(Value::as_f64).ok_or_else(|| anyhow!("clip {name}: a key has no t"))?, eye: v3(k, "eye")?, at: v3(k, "look_at")?, focus, stop });
        }
        if ride.is_some() && keys.is_empty() {
            // the ride's camera: placeholder keys (the frames are the rider's)
            keys = [0.0, 1.0].map(|t| Key { t, eye: DVec3::ZERO, at: DVec3::NEG_Z, focus: None, stop: None }).into();
        }
        if keys.len() < 2 || keys.windows(2).any(|w| w[1].t <= w[0].t) {
            bail!("clip {name}: give two or more keys in increasing t");
        }
        let f = |k: &str, d: f64| c.get(k).and_then(Value::as_f64).unwrap_or(d);
        let seconds = f("seconds", keys[keys.len() - 1].t);
        let (day, sky) = shots::day_and_sky(c.as_object().ok_or_else(|| anyhow!("clip {name} is not an object"))?, &format!("clip {name}"))?;
        let weather = match c.get("weather") {
            None | Some(Value::Null) => WeatherMode::Preset(Kind::Clear),
            Some(Value::String(w)) if w == "schedule" => WeatherMode::Schedule,
            Some(Value::String(w)) => WeatherMode::Preset(Kind::parse(w).ok_or_else(|| anyhow!("clip {name}: weather \"{w}\" is not a preset (clear, marine, overcast, fog, drizzle, rain, storm, ...) or \"schedule\""))?),
            Some(_) => bail!("clip {name}: weather is not a string"),
        };
        let world_time = match c.get("world_time_s") {
            None | Some(Value::Null) => None,
            Some(t) => Some(t.as_f64().filter(|t| (0.0..=1.0e9).contains(t)).ok_or_else(|| anyhow!("clip {name}: world_time_s is not 0 to 1e9 s"))?),
        };
        let train_car = match c.get("train_car") {
            None | Some(Value::Null) => None,
            Some(v @ Value::Object(_)) => {
                let target = TrainCar::deserialize(v).with_context(|| format!("clip {name}: invalid train_car"))?;
                if target.line.trim().is_empty() || target.direction > 1 {
                    bail!("clip {name}: train_car requires a service name and direction 0 or 1");
                }
                Some(target)
            }
            Some(_) => bail!("clip {name}: train_car must be an object with line, direction and car"),
        };
        let rail_time = match c.get("rail_time_s") {
            None | Some(Value::Null) => train_car.as_ref().map(|_| 0.0),
            Some(t) => Some(t.as_f64().filter(|t| (0.0..=1.0e9).contains(t)).ok_or_else(|| anyhow!("clip {name}: rail_time_s is not 0 to 1e9 s"))?),
        };
        let flush_at_s = match c.get("flush_at_s") {
            None | Some(Value::Null) => None,
            Some(t) => Some(t.as_f64().filter(|t| t.is_finite() && *t >= 0.0).ok_or_else(|| anyhow!("clip {name}: flush_at_s must be a non-negative number"))?),
        };
        let track_creature = match c.get("track_creature") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if matches!(s.as_str(), "crow" | "pigeon") => Some(s.clone()),
            Some(_) => bail!("clip {name}: track_creature must be \"crow\" or \"pigeon\""),
        };
        let mut liquid_impulses = vec![];
        if let Some(arr) = c.get("liquid_impulses") {
            let items = arr.as_array().ok_or_else(|| anyhow!("clip {name}: liquid_impulses must be an array"))?;
            for item in items {
                let from = v3(item, "from")?;
                let to = item.get("to").map(|_| v3(item, "to")).transpose()?.unwrap_or(from);
                let t0 = item.get("t0").and_then(Value::as_f64).unwrap_or(0.0);
                let t1 = item.get("t1").and_then(Value::as_f64).unwrap_or(seconds);
                if !(t0.is_finite() && t1.is_finite() && t1 >= t0) {
                    bail!("clip {name}: liquid_impulse t0..t1 invalid");
                }
                let radius = item.get("radius").and_then(Value::as_f64).unwrap_or(0.45) as f32;
                let strength = item.get("strength").and_then(Value::as_f64).unwrap_or(1.0) as f32;
                let stomp_mps = item.get("stomp_mps").and_then(Value::as_f64).unwrap_or(0.35) as f32;
                let stride_hz = item.get("stride_hz").and_then(Value::as_f64).unwrap_or(0.0);
                if !(radius > 0.0 && strength >= 0.0 && stomp_mps >= 0.0 && stride_hz >= 0.0) {
                    bail!("clip {name}: liquid_impulse parameters must be non-negative (radius > 0)");
                }
                liquid_impulses.push(ScriptedImpulse { from, to, t0, t1, radius, strength, stomp_mps, stride_hz });
            }
        }
        let anchor = match c.get("anchor") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if matches!(s.as_str(), "conservatory_wing" | "conservatory_dome" | "rustic_bridge" | "north_bank") => Some(s.clone()),
            Some(_) => bail!("clip {name}: anchor must be conservatory_wing, conservatory_dome, rustic_bridge, or north_bank"),
        };
        let near = shots::near_m(c.as_object().ok_or_else(|| anyhow!("clip {name} is not an object"))?, &format!("clip {name}"))?;
        let walker = walker_eye(c.get("walker")).with_context(|| format!("clip {name}"))?;
        let population = shots::walker_limits(c.as_object().context("clip needs an object")?, &format!("clip {name}"))?;
        let mut moves: Vec<PartMove> = c.get("moves").map(Vec::deserialize).transpose().with_context(|| format!("clip {name}: moves"))?.unwrap_or_default();
        if !moves.is_empty() && walker.is_none() {
            bail!("clip {name}: moves need \"walker\": true");
        }
        moves.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
        if train_car.is_some() && (ride.is_some() || anchor.is_some() || track_creature.is_some()) {
            bail!("clip {name}: train_car cannot be combined with ride, anchor or track_creature");
        }
        let hour_end = match c.get("hour_end") {
            None | Some(Value::Null) => None,
            Some(t) => Some(t.as_f64().filter(|t| (0.0..=48.0).contains(t)).ok_or_else(|| anyhow!("clip {name}: hour_end is not 0 to 48"))?),
        };
        let (flock, dog_walk) = (parse_flock(&c).with_context(|| format!("clip {name}"))?, parse_dog_walk(&c).with_context(|| format!("clip {name}"))?);
        let drive = clip_drive::parse(&c).with_context(|| format!("clip {name}"))?;
        if drive.is_some() && (ride.is_some() || anchor.is_some() || train_car.is_some() || walker.is_some() || track_creature.is_some()) {
            bail!("clip {name}: player_car cannot be combined with ride, anchor, train_car, walker or track_creature");
        }
        let foot = clip_foot::parse(&c).with_context(|| format!("clip {name}"))?;
        if foot.is_some() && (drive.is_some() || ride.is_some() || anchor.is_some() || train_car.is_some() || walker.is_some() || track_creature.is_some()) {
            bail!("clip {name}: player cannot be combined with player_car, ride, anchor, train_car, walker or track_creature");
        }
        let hud = match c.get("hud") {
            None | Some(Value::Null) => false,
            Some(v) => v.as_bool().ok_or_else(|| anyhow!("clip {name}: hud is true or false"))?,
        };
        let house_door = match c.get("house_door_at_s") {
            None | Some(Value::Null) => None,
            Some(t) => Some(t.as_f64().filter(|t| t.is_finite() && *t >= 0.0).ok_or_else(|| anyhow!("clip {name}: house_door_at_s is not 0 or more"))?),
        };
        let water_clock = match c.get("water_clock") {
            None => None,
            Some(t) => Some(t.as_f64().filter(|t| t.is_finite() && *t >= 0.0).ok_or_else(|| anyhow!("clip {name}: water_clock is not 0 or more"))?),
        };
        let seconds = seconds.clamp(0.1, 600.0);
        let fps = f("fps", 10.0).clamp(1.0, 60.0);
        let (frames, every) = cadence(seconds, fps);
        let hour_step_at_s = match c.get("hour_step_at_s") {
            None => None,
            Some(at) => {
                // Require saved frames on both sides, including at sparse capture rates.
                let last = (frames / every * every) as f64 / 60.0;
                let step = at.as_f64().filter(|&t| hour_end.is_some() && t > 0.0 && t <= last)
                    .ok_or_else(|| anyhow!("clip {name}: hour_step_at_s requires hour_end and saved frames before and after the change"))?;
                Some(step)
            }
        };
        let secondary_layers = layers::Schedule::parse(&c, frames, every)?;
        let track_models = tracked_names(&c, "track_models", eo_render::hlod::observer::MAX_MODELS)?;
        let track_plants = tracked_names(&c, "track_plants", eo_render::hlod::observer::MAX_PLANT_ROWS)?;
        out.push(Clip { secondary_layers, track_models, track_plants, water_clock, flock, dog_walk, house_door, hour_end, hour_step_at_s, drive, foot, hud, name, population, sound: c.get("sound").and_then(Value::as_bool).unwrap_or(false), seconds, fps, hour: f("time_of_day", 13.0), fov: f("fov", eo_render::camera::GAME_FOV_Y_DEG as f64), day, sky, weather, world_time, rail_time, train_car, keys, ride, flush_at_s, track_creature, liquid_impulses, anchor, near, walker, moves });
    }
    Ok(out)
}

/// The path at time `t`: Catmull-Rom through the keys (the end keys repeated).
fn sample(keys: &[Key], t: f64, pick: impl Fn(&Key) -> DVec3) -> DVec3 {
    let n = keys.len();
    let t = t.clamp(keys[0].t, keys[n - 1].t);
    let i = keys.partition_point(|k| k.t <= t).clamp(1, n - 1) - 1;
    let u = ((t - keys[i].t) / (keys[i + 1].t - keys[i].t)).clamp(0.0, 1.0);
    let p = |j: isize| pick(&keys[j.clamp(0, n as isize - 1) as usize]);
    let (p0, p1, p2, p3) = (p(i as isize - 1), p(i as isize), p(i as isize + 1), p(i as isize + 2));
    let (u2, u3) = (u * u, u * u * u);
    0.5 * ((2.0 * p1) + (p2 - p0) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 + (3.0 * p1 - p0 - 3.0 * p2 + p3) * u3)
}

fn camera_at(c: &Clip, t: f64, far: f32, aspect: f32, car: Option<eo_agents::GpuAgent>) -> Camera {
    let eye = sample(&c.keys, t, |k| k.eye);
    let at = sample(&c.keys, t, |k| k.at);
    let (eye, at) = if let Some(car) = car {
        let center = DVec3::from(car.pos.map(f64::from));
        let rot = glam::DQuat::from_array(car.rot.map(f64::from)).normalize();
        // The mesh has +X on the left when facing +Z. Camera keys use right.
        let world = |p: DVec3| center + rot * DVec3::new(-p.x, p.y, p.z);
        (world(eye), world(at))
    } else {
        (eye, at)
    };
    let d = (at - eye).normalize_or(DVec3::NEG_Z);
    let (yaw, pitch) = (d.x.atan2(-d.z), d.y.clamp(-0.999, 0.999).asin());
    shots::camera(eye, yaw, pitch, c.fov, far, aspect)
}

/// The camera the bench streams in at: the first clip's first frame.
pub fn first_camera(world: &crate::World, path: &Path, far: f32, aspect: f32) -> Result<Option<Camera>> {
    let clips = load(path)?;
    // This read precedes the shared city cook. A later clip may use a
    // placement from the very first frame, including a warm cache open.
    for name in clips.iter().filter(|c| shots::wanted(&c.name)).flat_map(|c| &c.track_plants) {
        let plant = &world.imported_plants[plant_index(&world.imported_plants, name)?];
        plant.track(&world.scene, &world.authored.materials);
    }
    Ok(opening_camera(&clips, far, aspect))
}

fn selected_uploads(clips: &[Clip], selected: impl Fn(&str) -> bool) -> BTreeSet<String> {
    clips.iter().filter(|c| selected(&c.name)).flat_map(|c| c.track_models.iter().cloned()).collect()
}

// A model requested in a later sequence can already be resident at the first
// settle. Collect the union before the first upload, in the existing plan read.
pub(super) fn opening(
    path: &Path, far: f32, aspect: f32,
    targets: Option<&mut BTreeSet<String>>,
) -> Result<Option<Camera>> {
    let clips = load(path)?;
    if let Some(targets) = targets {
        *targets = selected_uploads(&clips, shots::wanted);
    }
    Ok(opening_camera(&clips, far, aspect))
}

fn opening_camera(clips: &[Clip], far: f32, aspect: f32) -> Option<Camera> {
    // Trains load with the agent library, after this provisional stream-in.
    // Settle at the real first car pose in one() before any frame is written.
    clips.first().filter(|c| c.train_car.is_none())
        .map(|c| camera_at(c, c.keys[0].t, far.max(20000.0), aspect, None))
}

pub fn run(io: &mut Io, path: &PathBuf, dir: &Path, timeout: f64) -> Result<()> {
    let clips = load(path)?;
    std::fs::create_dir_all(dir)?;
    let far = io.args.far.max(20000.0);
    let locked = shots::capture_lock();
    for c in clips.iter().filter(|c| shots::wanted(&c.name)) {
        if locked && io.agents.opts.on {
            io.agents.lock_capture_feed(Some(Duration::from_secs_f64(shots::LOCK_FEED_WAIT_S)));
        }
        let result = one(io, c, dir, timeout, far, locked);
        if locked {
            if result.is_err() && let Some(gpu) = io.renderer.agents.get() {
                let _ = gpu.finish_primary_capture();
            }
            io.agents.lock_capture_feed(None);
        }
        if c.population.is_some() {
            io.agents.measure_capture_live_pose(false);
        }
        result?;
    }
    Ok(())
}

/// A failed GPU submission can leave the previous clip in the colour texture
/// even as the camera and the walker feed advance. Reject that measurement.
/// Only hold the first readback until a different image arrives.
#[derive(Default)]
struct CrowdFrames {
    first: Option<(glam::Vec3, f32, f32, Vec<u8>)>,
    moved: bool,
    changed: bool,
}

impl CrowdFrames {
    fn record(&mut self, eye: glam::Vec3, yaw: f32, pitch: f32, rgba: &[u8]) {
        if self.changed {
            return;
        }
        if let Some((pos, y, p, image)) = &self.first {
            self.moved |= (*pos, *y, *p) != (eye, yaw, pitch);
            if image != rgba {
                self.changed = true;
                self.first = None;
            }
        } else {
            self.first = Some((eye, yaw, pitch, rgba.to_vec()));
        }
    }

    fn check(&self, name: &str) -> Result<()> {
        anyhow::ensure!(!self.moved || self.changed, "clip {name}: identical walker images from a moving camera, check GPU validation");
        Ok(())
    }
}

#[derive(serde::Serialize)]
#[cfg_attr(test, derive(Default))]
struct CrowdFrameSample {
    frame: usize,
    simulation_step: u64,
    simulated_walkers: usize,
    feed_walker_slots: usize,
    active_high_detail_poses: Option<u32>,
    delayed_start_ms: f64,
    gpu_backpressure_wait_ms: f64,
    frame_work_to_submit_ms: f64,
    frame_service_to_submit_ms: f64,
    simulation_step_cpu_ms: f64,
    simulation_step_wall_ms: f64,
    agent_pump_ms: f64,
    agent_feed_catchup_ms: f64,
    feed_publication: Option<u64>,
    feed_build_ms: Option<f64>,
    live_pose_batch_ms: Option<f64>,
}

fn crowd_population_evidence(rows: &[CrowdFrameSample], cap: usize) -> Value {
    let complete = !rows.is_empty();
    let consecutive = rows.len() > 1 && rows.windows(2).all(|pair| {
        let (left, right) = (&pair[0], &pair[1]);
        left.frame + 1 == right.frame && left.simulation_step + 1 == right.simulation_step
    });
    json!({
        "all_frames_exact_sim_population":complete && rows.iter().all(|r| r.simulated_walkers == cap),
        "all_frames_exact_walker_slots":complete && rows.iter().all(|r| r.feed_walker_slots == cap),
        "advanced_one_fixed_step_per_sample":consecutive,
        "simulated_walkers_min":rows.iter().map(|r| r.simulated_walkers).min(),
        "simulated_walkers_max":rows.iter().map(|r| r.simulated_walkers).max(),
    })
}

fn crowd_memory(io: &Io) -> Value {
    let (resident, peak_resident, footprint) = super::process_memory();
    let allocator = io.ctx.device.generate_allocator_report();
    let gpu = io.renderer.agents.get();
    json!({
        "process": {
            "resident":(resident > 0).then_some(resident),
            "peak_resident":(peak_resident > 0).then_some(peak_resident),
            "private_bytes_or_physical_footprint":(footprint > 0).then_some(footprint),
        },
        "gpu": {
            "wgpu_allocated":allocator.as_ref().map(|a| a.total_allocated_bytes),
            "wgpu_reserved":allocator.as_ref().map(|a| a.total_reserved_bytes),
            "city_renderer_buffers_and_textures":io.renderer.bytes.total(),
            "agent_buffers_and_textures":gpu.map(|a| a.bytes),
            "of_which_high_detail_actor_buffers_and_textures":gpu.and_then(|a| a.hero()).map(|h| h.bytes),
        },
    })
}

// A clip can skip draws between PNGs. Keep cumulative state and the exact
// interval separate from the last page table and its delayed caster feedback.
fn clip_shadow_interval(previous: &mut Value, first: &mut usize, draw: usize, mut status: Value) -> Value {
    let totals = &status["totals"];
    let window = shots::shot_shadow_changes(previous, totals).map(|mut delta| {
        delta["first_sim_frame"] = (*first).into();
        delta["last_sim_frame"] = draw.into();
        delta["scope"] = "Draws since the previous image or clip warm-up. Depth samples count feedback accepted during this interval and can come from earlier draws.".into();
        delta
    });
    *previous = totals.clone();
    *first = draw + 1;
    status["interval"] = window.unwrap_or(Value::Null);
    status
}

// Both the voxel and paired-triangle controls use the same camera receipt.
fn observe_grove(args: &crate::Args, raw: &[String]) -> bool {
    crate::last_switch_in(raw, "cluster-view") == Some(true)
        && crate::last_switch_in(raw, "grove-voxels").is_some()
        && crate::groves_requested(args, raw)
}

// Both phases wait for draw i-2 before starting draw i. Keep only the two
// outstanding submissions, even for clips that run for many minutes.
fn wait_for_slot<T>(pending: &mut VecDeque<T>, wait: impl FnOnce(T) -> Result<()>) -> Result<()> {
    if pending.len() >= 2 {
        wait(pending.pop_front().unwrap())?;
    }
    Ok(())
}

fn clip_warmup<T>(mut draw: impl FnMut() -> T, mut wait: impl FnMut(T) -> Result<()>) -> Result<()> {
    let mut pending = VecDeque::with_capacity(2);
    for _ in 0..64 {
        wait_for_slot(&mut pending, &mut wait)?;
        pending.push_back(draw());
    }
    // Queue order means the last completion also covers the preceding draw.
    // Finish before starting the clip clock, without reading back a frame.
    wait(pending.pop_back().unwrap())
}

fn cadence(seconds: f64, fps: f64) -> (usize, usize) {
    ((seconds * 60.0).round() as usize, (60.0 / fps).round().max(1.0) as usize)
}

impl Clip {
    fn keyed_hour(&self, t: f64) -> Option<f64> {
        let end = self.hour_end?;
        Some(match self.hour_step_at_s {
            Some(at) if t < at => self.hour,
            Some(_) => end,
            None => eo_render::smooth_time::eased_hour(self.hour, end, t, self.seconds),
        })
    }
}

// A startup snapshot cannot identify a later draw. Include the submitted
// primary instances after interpolation and attachments for the saved tick.
fn locked_agent_pose(on: bool, current: bool, time: f64, upload: Option<(usize, &str)>) -> Result<Value> {
    if !on {
        return Ok(json!({"state": "disabled"}));
    }
    anyhow::ensure!(current && time.is_finite(), "agent publication is not current");
    let (count, digest) = upload.context("no primary agent upload for the saved tick")?;
    Ok(json!({
        "state": "submitted", "count": count, "sha256": digest,
        "sim_time_s": time, "feed_current": true,
    }))
}

fn one(io: &mut Io, c: &Clip, dir: &Path, timeout: f64, far: f32, locked: bool) -> Result<()> {
    let locked_agents = locked && io.agents.opts.on;
    let capture_grove = observe_grove(io.args, &std::env::args().collect::<Vec<_>>());
    let aspect = io.aspect();
    let (frames, every) = cadence(c.seconds, c.fps);
    let mut layers = c.secondary_layers.clone();
    let t0k = c.keys[0].t;
    let mut tracked = ModelCapture::new(io, &c.track_models, &c.track_plants)?;
    let world = io.world;
    // (`ride`) the lift and the ride at frame i: the rider stands `after_s` at the stop, then interacts
    let ride = match &c.ride {
        Some((id, up, after)) => {
            let i = world.lift_defs.iter().position(|l| &l.id == id).ok_or_else(|| anyhow!("clip {}: no lift {id} (lifts: {:?})", c.name, world.lift_defs.iter().map(|l| &l.id).collect::<Vec<_>>()))?;
            Some((i, *up, (after * 60.0).round() as usize))
        }
        None => None,
    };
    let ride_at = |i: usize| ride.map(|(l, up, lead)| (l, eo_player::lift::LiftRide { lift: l as u32, up, step: i.saturating_sub(lead) as u32 }));
    let anchor_base: Option<(DVec3, DVec3)> = c.anchor.as_deref().map(|kind| {
        let base_cam = match kind {
            "conservatory_wing" => crate::park::conservatory_wing_camera(world, aspect, far),
            "conservatory_dome" => crate::park::conservatory_interior_camera(world, aspect, far),
            "rustic_bridge" => crate::park::rustic_bridge_camera(world, aspect, far),
            _ => crate::park::north_bank_camera(world, aspect, far),
        };
        let eye = base_cam.eye.as_dvec3();
        let at = eye + base_cam.forward().as_dvec3() * 12.0;
        (eye, at)
    });
    let rail_at = |i: usize| c.rail_time.unwrap_or_default() + i as f64 / 60.0;
    // (`player_car`) the game's own world and car, settled before the first frame
    let mut drive = c.drive.clone().map(|spec| clip_drive::Drive::start(world, io.args, spec)).transpose().with_context(|| format!("clip {}", c.name))?;
    // the camera where the car puts it (`mount`, `track`), else where the keys do
    let held = |cam: Camera, drive: &Option<clip_drive::Drive>| -> Camera {
        let Some(d) = drive else { return cam };
        let (eye, at) = d.camera(cam.eye.as_dvec3(), cam.eye.as_dvec3() + cam.forward().as_dvec3() * 10.0);
        let dir = (at - eye).normalize_or(DVec3::NEG_Z);
        let mut out = shots::camera(eye, dir.x.atan2(-dir.z), dir.y.clamp(-0.999, 0.999).asin(), c.fov, far, aspect);
        out.near = cam.near;
        out
    };
    let cam_at = |i: usize, trains: Option<&crate::trains::Network>| -> Result<Camera> {
        let mut cam = match ride_at(i) {
            Some((l, r)) => {
                let def = &world.lift_defs[l];
                let r = eo_player::lift::LiftRide { step: r.step.min(eo_player::lift::ride_steps(def)), ..r };
                let (feet, yaw) = eo_player::lift::rider(def, r);
                let eye = feet + DVec3::Y * f64::from(crate::bench::EYE_HEIGHT_M);
                let d = DVec3::new(yaw.sin(), 0.0, yaw.cos());
                shots::camera(eye, d.x.atan2(-d.z), -0.06, c.fov, far, aspect)
            }
            None => match anchor_base {
                Some((base_eye, base_at)) => {
                    let t = t0k + i as f64 / 60.0;
                    let eye = base_eye + sample(&c.keys, t, |k| k.eye);
                    let at = base_at + sample(&c.keys, t, |k| k.at);
                    let d = (at - eye).normalize_or(DVec3::NEG_Z);
                    let (yaw, pitch) = (d.x.atan2(-d.z), d.y.clamp(-0.999, 0.999).asin());
                    shots::camera(eye, yaw, pitch, c.fov, far, aspect)
                }
                None => {
                    let car = if let Some(target) = &c.train_car {
                        let network = trains.with_context(|| format!("clip {}: train_car requires --subway --trains and agents", c.name))?;
                        Some(network.clip_car(&target.line, target.direction, target.car, rail_at(i), rail_at(frames))
                            .with_context(|| format!("clip {}: train_car", c.name))?)
                    } else {
                        None
                    };
                    camera_at(c, t0k + i as f64 / 60.0, far, aspect, car)
                }
            },
        };
        if let Some(near) = c.near {
            cam.near = near;
        }
        crate::ocean_habitat::dive_lens(world, &mut cam);
        Ok(cam)
    };
    // (`player`) the game played: settled where it starts, its camera the clip's
    // (`player`: the walkers react to a body that bumps them, as in play; put back after)
    let npc_interact = io.agents.npc_interact;
    io.agents.npc_interact |= c.foot.is_some();
    let mut foot = c.foot.clone().map(|spec| clip_foot::Foot::start(world, io.args, spec, f64::from(aspect))).transpose().with_context(|| format!("clip {}", c.name))?;
    let cam0 = held(cam_at(0, io.agents.trains.as_ref())?, &drive);
    let cam0 = match &mut foot {
        Some(f) => {
            io.settle(&f.camera(far), timeout)?;
            f.settle(io, timeout).with_context(|| format!("clip {}", c.name))?;
            f.camera(far)
        }
        None => cam0,
    };
    io.renderer.look.sky.car_fx.set(&io.ctx.device, glam::Mat4::IDENTITY, &[]); // none left from a clip that failed
    // (`focus_m`, `f_number`) the clip's lens; a key without a distance focuses the car, or the aim
    let marks: Vec<(f64, Option<f64>, f64)> = c.keys.iter().filter_map(|k| k.stop.map(|f| (k.t, k.focus, f))).collect();
    let lens_at = |t: f64, cam: &Camera, drive: &Option<clip_drive::Drive>| {
        let aim = match drive {
            Some(d) => d.distance(cam.eye.as_dvec3()),
            None => sample(&c.keys, t, |k| k.at).distance(cam.eye.as_dvec3()),
        };
        eo_render::cine_post::lens_at(&marks, t, aim)
    };
    // (`player`) the same lens, focused on the body seen or on what is ahead
    let foot_lens = |t: f64, f: &clip_foot::Foot, cam: &Camera| eo_render::cine_post::lens_at(&marks, t, f.distance(cam.eye.as_dvec3()));
    let narrow = |l: Option<(f64, f64)>| l.map(|(m, f)| (m as f32, f as f32));
    io.renderer.look.set_clip_lens(narrow(match &foot {
        Some(f) => foot_lens(t0k, f, &cam0),
        None => lens_at(t0k, &cam0, &drive),
    }));
    let seq = dir.join(&c.name);
    std::fs::create_dir_all(&seq)?;
    eprintln!("clip: {}: {frames} frames at 60 Hz, writing every {every}", c.name);
    // the clip's date and sky (a still's, shots.rs); absent, the state is left as it is (the game's date)
    if (c.day.is_some() || c.sky.is_some()) && shots::apply_day_and_sky(c.day, c.sky, None, &io.renderer.look.sky.weather()) {
        // a new date or sky at the same hour: make the look frame again (`set_look` sets the hour back)
        io.renderer.look.set_time_of_day(c.hour + 1e-9);
    }
    io.set_look(c.hour, c.weather);
    let base = c.world_time.unwrap_or(io.args.look.sky.world_time_s);
    io.renderer.look.sky.set_clock(base, 0.0); // the clip's weather while it settles
    let focus = crate::agents::AgentRuntime::focus_of(cam0.eye, cam0.forward());
    // Set the requested pose before temporal history is warmed. Frame
    // indices then drive the same display-time override as still cameras.
    io.agents.rail_view_time = c.rail_time;
    if let Some(d) = &mut drive {
        d.draw(&mut io.agents);
        io.agents.hide_near = d.clear.clone();
    }
    if let Some(f) = &mut foot {
        f.draw(&mut io.agents);
    }
    let agents = if let Some((_, pool)) = c.population {
        let report = io.place_agents_after(focus, &cam0, shots::AGENT_STEPS, None, shots::Subject::MovingCrowd, pool);
        anyhow::ensure!(report["ready"] == true && report["sync_capture"] == true && report["feed_late_steps"] == 0,
            "clip {}: walker_cap needs synchronized agents: {report}", c.name);
        report
    } else {
        shots::CLIP_SYNC.store(true, std::sync::atomic::Ordering::Relaxed);
        let report = io.place_agents(focus, &cam0);
        shots::CLIP_SYNC.store(false, std::sync::atomic::Ordering::Relaxed);
        report
    };
    if locked_agents {
        anyhow::ensure!(agents["on"] == true && agents["ready"] == true && agents["sync_capture"] == true
            && agents["feed_late_steps"] == 0 && io.agents.capture_feed_current(),
            "clip {}: locked agent placement did not finish: {agents}", c.name);
    }
    io.agents.set_fauna_player(None);
    let settle = io.settle(&cam0, timeout)?;
    let mut available = None;
    let mut crowd_frames = CrowdFrames::default();
    if let Some((cap, _)) = c.population {
        anyhow::ensure!(settle["settled"] == true && io.people_drawable() && !io.agents.cut_pending(),
            "clip {}: walker_cap needs a settled view", c.name);
        // Some simulation ticks span more than one clip frame. Apply the cap
        // to the initial snapshot as well as to each newly published tick.
        io.agents.repost_feed_for_camera(io.ctx, io.renderer, focus, &cam0, |fr| {
            available = Some(shots::cap_walkers(fr, cam0.eye, cap));
        });
        anyhow::ensure!(io.agents.feed_caught_up() && available.is_some(),
            "clip {}: missing initial walker feed", c.name);
    }
    // (`flock`, `dog_walk`) put down, and a moment for them to reach the drawn list
    io.agents.set_fauna_staged(c.flock);
    io.agents.set_clip_dog(c.dog_walk, 0.0, focus);
    for step in 0..30 {
        io.agents.pump_for_view(io.ctx, io.renderer, focus, 1.0 / 60.0, Some(&cam0));
        anyhow::ensure!(!locked_agents || io.agents.capture_feed_current(),
            "clip {}: agent feed missed locked warm-up step {step}", c.name);
    }
    // the feed works on its own thread: thirty pumps in a row can pass before
    // a birds' first tick is drawn, and the first frame had none. Wait for them.
    if c.flock.is_some() {
        let birds: Vec<u32> = io.agents.lib.as_deref().map_or_else(Vec::new, |lib| {
            [eo_agents::creatures::PIGEON_CLOSED.name, eo_agents::creatures::PIGEON_OPEN.name].iter().filter_map(|n| lib.creature(n).map(|m| m.model)).collect()
        });
        let waited = Instant::now();
        while !birds.is_empty() && waited.elapsed().as_secs_f64() < 5.0 && !(io.agents.feed_caught_up() && io.agents.snapshot().iter().any(|a| birds.contains(&a.model))) {
            std::thread::sleep(Duration::from_millis(2));
            io.agents.pump_for_view(io.ctx, io.renderer, focus, 0.0, Some(&cam0));
        }
    }
    let track_models: Option<(Option<u32>, Option<u32>)> = c.track_creature.as_deref().and_then(|which| {
        let lib = io.agents.lib.as_deref()?;
        let (closed, open) = match which {
            "crow" => (eo_agents::creatures::CROW_CLOSED.name, eo_agents::creatures::CROW_OPEN.name),
            _ => (eo_agents::creatures::PIGEON_CLOSED.name, eo_agents::creatures::PIGEON_OPEN.name),
        };
        Some((lib.creature(closed).map(|m| m.model), lib.creature(open).map(|m| m.model)))
    });
    let mut tracked_at: Option<DVec3> = None;
    // Start the shot's meter after streaming, as for still captures. Allow the
    // scene reading and the camera's one-second cut response to settle at the
    // first pose without advancing the clip clock or the simulation.
    // Streaming updates advance the sky's frame counter even when the
    // clip clock is stopped. Start jitter, grain and finish like a still.
    if locked {
        io.renderer.look.align_frame_phase(super::CAPTURE_PHASE_PERIOD);
    }
    io.renderer.look.sky.snap_adaptation();
    io.renderer.look.sky.set_clock(base, 1.0 / 60.0);
    let ctx = io.ctx;
    let wait = |index| {
        ctx.device.poll(eo_render::wgpu::PollType::Wait { submission_index: Some(index), timeout: None })
            .map(|_| ()).map_err(|e| anyhow!("{e}"))
    };
    clip_warmup(
        || super::draw(ctx, io.renderer, io.attach, io.resolve, &io.targets.depth, &cam0),
        wait,
    )?;
    let (w, h) = (io.color.width(), io.color.height());
    let (tx, rx) = std::sync::mpsc::sync_channel::<(PathBuf, Vec<u8>)>(8);
    let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
    let writers: Vec<_> = (0..if super::lab::Host::requested() { 12 } else { 4 })
        .map(|_| {
            let rx = rx.clone();
            std::thread::spawn(move || -> Result<()> {
                loop {
                    let job = rx.lock().map_err(|_| anyhow!("writer lock"))?.recv();
                    let Ok((p, rgba)) = job else { return Ok(()) };
                    write_png(&p, w, h, &rgba)?;
                }
            })
        })
        .collect();
    let mut hud = if c.hud { Some(clip_hud::Hud::start(io.ctx, world, io.args, w, h)?) } else { None };
    let interaction_key = hud.as_ref().map_or_else(
        || eo_ui::settings::PlayerSettings::default().interaction_key(),
        clip_hud::Hud::interaction_key,
    );
    let mut sound = c.sound.then(|| crate::audio::AudioRuntime::for_clip(world, io.args)).transpose().with_context(|| format!("clip {}", c.name))?;
    // under a schedule the sea is re-planned as the weather moves: the water
    // as play runs it then (a new plan eased in, no foam rebuilt from nothing;
    // a still's `set_always`, put back after). A fixed weather's clip is never
    // re-planned and runs as before.
    let water = io.renderer.water.get().filter(|_| matches!(c.weather, WeatherMode::Schedule));
    if let Some(w) = water {
        w.set_always(false);
    }
    let crowd_start_memory = c.population.map(|_| crowd_memory(io));
    let mut crowd_work = Vec::new();
    let mut last_measured_crowd = None;
    let mut timed_readbacks = 0;
    if c.population.is_some() {
        io.agents.measure_capture_live_pose(true);
    }
    let view_t0 = super::view_bench::clock();
    // (`--film-shutter`) the blur's shutter is half a written frame
    eo_render::motion_blur::set_drawn_per_written(every as u32);
    let t0 = Instant::now();
    let mut subs = VecDeque::with_capacity(2);
    let (mut records, mut late_max) = (vec![], 0f64);
    let first_bound = io.renderer.frame_bounds().map_or(0, |m| m.frame);
    let mut bank_sources = std::collections::BTreeMap::new();
    let mut liquid_imps = Vec::with_capacity(eo_render::liquid::MAX_IMPULSES);
    let drs_on = io.renderer.look.drs_active();
    let mut drs_perf = (drs_on || eo_render::perf_log::enabled()).then(|| {
        let mut p = crate::perf_log::LivePerfTracker::new(io.ctx);
        p.set_drs_active(drs_on);
        p
    });
    // Keep dynamic resolution in charge of its own stream. At a fixed size
    // the clip can also report the frames being measured by the live logger.
    let mut samples = (c.population.is_some() && !drs_on && io.ctx.timestamps
        && shots::CrowdSamples::complete(frames + 1)).then(|| shots::CrowdSamples::new(io.ctx));
    let live_target = (samples.is_some() && drs_perf.is_some()).then(|| shots::CrowdSamples::live_target(io.ctx));
    let mut walker = c.walker.map(|eye_m| Walker::new(world, cam0.eye.as_dvec3(), eye_m));
    // (`house_door_at_s`) the furnished house's front door, swung with nobody's collision near it
    let mut house_door = match c.house_door {
        Some(at) => {
            let house = world.house.as_ref().filter(|_| !world.house_door_rest.is_empty()).with_context(|| format!("clip {}: house_door_at_s needs --beaver-house", c.name))?;
            let mut cw = eo_player::CollisionWorld::new(std::sync::Arc::new(eo_player::ElevationGround(std::sync::Arc::new(world.elevation.clone()))), std::sync::Arc::new(eo_player::BuildingSet::empty()), 1);
            let door = crate::house::Door::from_rest(house, world.house_door_rest.clone(), &mut cw);
            Some((at, door, cw))
        }
        None => None,
    };
    // who the camera path walks into or right up to is left out for the whole clip
    let path = (0..=frames).map(|i| cam_at(i, io.agents.trains.as_ref()).map(|cam| (cam.eye, cam.forward()))).collect::<Result<Vec<_>>>()?;
    // (`player`: nobody is left out; the player meets whoever is there)
    io.agents.shot_crowd = foot.is_none().then(|| eo_agents::attached::ShotCrowd::new(path));
    let mut previous_pages = io.renderer.virtual_shadow_stats()["totals"].take();
    let mut first_draw = 0;
    for i in 0..=frames {
        let due = t0 + Duration::from_secs_f64(i as f64 / 60.0);
        let now = Instant::now();
        if due > now {
            std::thread::sleep(due - now);
        }
        let start = Instant::now();
        let late = start.saturating_duration_since(due).as_secs_f64() * 1e3;
        late_max = late_max.max(late);
        let sampled_crowd = c.population.is_some() && shots::CrowdSamples::complete(frames + 1)
            && shots::CrowdSamples::slot(i).is_some();
        let last_measured_crowd_frame = sampled_crowd && shots::CrowdSamples::complete(i + 1);
        wait_for_slot(&mut subs, wait)?;
        let work_started = sampled_crowd.then(Instant::now);
        let clip_t = i as f64 / 60.0;
        if let Some(d) = &mut drive {
            if i > 0 {
                d.step(clip_t);
            }
            d.draw(&mut io.agents);
            io.agents.hide_near = d.clear.clone();
        }
        if let Some(hour) = c.keyed_hour(clip_t) {
            io.renderer.look.set_time_of_day_smooth(hour);
        }
        let mut cam = held(cam_at(i, io.agents.trains.as_ref())?, &drive);
        if let Some(f) = &mut foot {
            if i > 0 {
                f.rail_s = c.rail_time.is_some().then(|| rail_at(i));
                f.step(Some(io), Some(world), None, None);
                if let Some(trouble) = f.trouble() {
                    bail!("clip {}: the take failed: {trouble}", c.name);
                }
            }
            f.draw(&mut io.agents);
            cam = f.camera(far);
        }
        if c.rail_time.is_some() {
            // On foot the body's step has set the trains' clock, with what a `cut` put it ahead. Set
            // again here without that, the train ridden was drawn a minute behind the body in it.
            if i == 0 || foot.is_none() || !eo_player::train_cab::on() {
                io.agents.rail_view_time = Some(rail_at(i));
            }
            if let Some((id, at)) = foot.as_ref().and_then(|f| f.rides()) {
                let drawn = io.agents.trains.as_ref().zip(io.agents.rail_view_time).and_then(|(n, t)| n.car_by_id(id, t));
                anyhow::ensure!(drawn.is_some_and(|car| car.origin.distance(at) < 0.5), "clip {}: at {clip_t:.1} s the train ridden is not where it is drawn", c.name);
            }
            crate::subway_life::sync_capture_faregates(
                &io.ctx.queue, io.renderer, &world.hero_faregate_leaves, &world.hero_faregate_beacons, io.agents.rail_view_time,
            io.agents.daily_walkers(),
                None,
            );
        }
        io.agents.set_clip_dog(c.dog_walk, clip_t, focus);
        if let Some(flush_t) = c.flush_at_s {
            if clip_t >= flush_t {
                let eye = cam.eye.as_dvec3();
                let scare = c.flock.map_or(eye.to_array(), |(at, _)| {
                    let (dx, dz) = (eye.x - at[0], eye.z - at[1]);
                    let len = dx.hypot(dz).max(0.01);
                    [at[0] + dx / len, eye.y, at[1] + dz / len]
                });
                io.agents.set_fauna_player(Some(scare));
            } else {
                io.agents.set_fauna_player(None);
            }
        }
        if let Some((closed_m, open_m)) = track_models {
            let scripted_at = sample(&c.keys, t0k + clip_t, |k| k.at);
            let eye_d = DVec3::new(cam.eye.x as f64, cam.eye.y as f64, cam.eye.z as f64);
            let snap = io.agents.snapshot();
            let allow_air = c.flush_at_s.is_none_or(|ft| clip_t >= ft);
            // Once flush begins, track the nearest airborne (open-wing) bird cluster launching
            // from the flock; before flush, keep framing the ground/perched birds smoothly.
            let mut best_air: Option<(f64, DVec3)> = None;
            let mut best_ground: Option<(f64, DVec3)> = None;
            for a in &snap {
                let p = DVec3::new(a.pos[0] as f64, a.pos[1] as f64 + 0.16, a.pos[2] as f64);
                let d_eye = p.distance(eye_d);
                if allow_air && open_m == Some(a.model) && d_eye < 38.0 {
                    if best_air.is_none_or(|(bd, _)| d_eye < bd) {
                        best_air = Some((d_eye, p));
                    }
                } else if closed_m == Some(a.model) {
                    let d_ref = p.distance(scripted_at);
                    if d_ref < 8.0 && best_ground.is_none_or(|(bd, _)| d_ref < bd) {
                        best_ground = Some((d_ref, p));
                    }
                }
            }
            let desired = if let Some((_, lead)) = best_air {
                // Average flying birds within 8 m of the nearest airborne bird so a flushing flock stays centered.
                let (mut sum, mut n) = (DVec3::ZERO, 0usize);
                for a in &snap {
                    if open_m == Some(a.model) {
                        let p = DVec3::new(a.pos[0] as f64, a.pos[1] as f64 + 0.16, a.pos[2] as f64);
                        if p.distance(lead) < 8.0 {
                            sum += p;
                            n += 1;
                        }
                    }
                }
                if n > 0 { sum / n as f64 } else { lead }
            } else if let Some((_, p)) = best_ground {
                scripted_at.lerp(p, 0.45)
            } else {
                scripted_at
            };
            let cur = match tracked_at {
                Some(prev) => prev.lerp(desired, if best_air.is_some() { 0.12 } else { 0.05 }),
                None => desired,
            };
            tracked_at = Some(cur);
            let dir = (cur - eye_d).normalize_or(DVec3::NEG_Z);
            cam.yaw = dir.x.atan2(-dir.z) as f32;
            cam.pitch = dir.y.clamp(-0.999, 0.999).asin() as f32;
        }
        // (`ride`) the car and its doors where the ride has them (lifts.rs), the doors closing after it
        if let (Some((l, r)), Some(cars)) = (ride_at(i), world.lift_cars.as_ref()) {
            let def = &world.lift_defs[l];
            let on = (r.step < eo_player::lift::ride_steps(def)).then(|| (l, eo_player::lift::car_state(def, r)));
            let writes = cars.lock().map_err(|_| anyhow!("the lift cars' lock"))?.update(on, 1.0 / 60.0);
            for (at, v) in writes {
                io.renderer.write_vertices(&io.ctx.queue, at, &v);
            }
        }
        // (`--ferry-architecture`) Live 4-face Ferry Building clock hands synced to clip `time_of_day`
        if let Some(clock) = world.ferry_clock.as_ref()
            && let Ok(mut clock) = clock.lock()
            && let Some((at, v)) = clock.update(io.renderer.look.time_of_day())
        {
            io.renderer.write_vertices(&io.ctx.queue, at, &v);
        }
        let lens = match &foot {
            Some(f) => foot_lens(t0k + clip_t, f, &cam),
            None => lens_at(t0k + clip_t, &cam, &drive),
        };
        io.renderer.look.set_clip_lens(narrow(lens));
        if let Some((at, door, cw)) = &mut house_door {
            door.swing(clip_t >= *at);
            if door.advance(1.0 / 60.0, DVec3::splat(1.0e7), cw) {
                door.upload(io.renderer, &io.ctx.queue);
            }
        }
        io.renderer.observe_view(&cam, Some(view_t0 + i as f64 / 60.0));
        if let Some(d) = &drive {
            d.draw_effects(io.ctx, io.renderer, &cam);
        }
        io.models.set_camera(cam.eye);
        if let Some(w) = &mut walker {
            w.before(io, &cam, clip_t, &c.moves);
        }
        if let Some(f) = &mut foot {
            f.before_pump(io, &cam);
        }
        let pf = io.models.pump(io.ctx, io.renderer, io.world, &cam)?;
        if let Some(w) = &mut walker {
            w.after(io);
        }
        if let Some(f) = &mut foot {
            f.after_pump(io);
            f.present(&cam, interaction_key);
        }
        if io.props.on {
            io.props.pump(io.ctx, io.renderer, &mut io.models.uploads, cam.eye, Some(io.agents.sim_time), 1.0 / 60.0);
            io.agents.parked = io.props.parked_agents(io.agents.lib.as_deref(), cam.eye).to_vec();
            if let Some(d) = &drive {
                d.unpark(&mut io.agents.parked);
            }
        }
        if let Some((cap, _)) = c.population {
            io.agents.walker_selection = Some(crate::agents::WalkerSelection { eye: cam.eye, cap, available });
        }
        if locked_agents && i % every == 0 {
            io.renderer.agents.get().context("locked agents have no GPU buffers")?.begin_primary_capture();
        }
        let agent_stats = io.agents.pump_for_view(io.ctx, io.renderer, crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward()), 1.0 / 60.0, Some(&cam));
        // Check every step, including unsaved ones. A second zero-dt upload
        // on slow builds would change the interpolation clock for that arm.
        anyhow::ensure!(!locked_agents || io.agents.capture_feed_current(),
            "clip {}: agent feed missed locked frame {i}", c.name);
        // what the body and the car meet must not depend on how long a frame took to write:
        // the feed's build of this step is taken, and the streets' parked cars are all in
        if drive.is_some() || foot.is_some() {
            if !io.feed_step(crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward()), &cam) {
                bail!("clip {}: the traffic's feed did not keep up at {clip_t:.2} s", c.name);
            }
            let wait = Instant::now();
            while io.props.on && !io.props.settled() && wait.elapsed().as_secs_f64() < 60.0 {
                io.props.pump(io.ctx, io.renderer, &mut io.models.uploads, cam.eye, Some(io.agents.sim_time), 0.0);
                io.models.pump(io.ctx, io.renderer, io.world, &cam)?;
                std::thread::sleep(Duration::from_millis(1));
            }
            if io.props.on {
                io.agents.parked = io.props.parked_agents(io.agents.lib.as_deref(), cam.eye).to_vec();
                if let Some(d) = &drive {
                    d.unpark(&mut io.agents.parked);
                }
            }
        }
        if let Some((audio, track)) = &mut sound {
            // the camera listens, as in play; the body is the clip's own
            let contacts = foot.as_ref().map(|f| f.contacts());
            let body = match (&mut foot, &mut drive) {
                (Some(f), _) => Some(f.heard(audio)),
                (None, Some(d)) => Some(d.heard(audio)),
                _ => None,
            };
            let mut input = crate::audio::FrameIn::camera(&cam, 1.0 / 60.0, &mut io.agents, io.renderer, &world.elevation);
            input.player = body;
            input.contacts = contacts;
            audio.frame(input);
            track.tick();
        }
        if let Some(wt) = io.renderer.water.get() {
            wt.set_time(c.water_clock.unwrap_or(WATER_CLOCK_S) + i as f64 / 60.0);
        }
        let feed_started = sampled_crowd.then(Instant::now);
        if c.population.is_some() {
            let focus = crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward());
            let caught_up = io.feed_step(focus, &cam) && !io.agents.cut_pending();
            available = io.agents.walker_selection.take().and_then(|s| s.available);
            anyhow::ensure!(caught_up && available.is_some(), "clip {}: walker feed missed frame {i}", c.name);
        }
        let agent_feed_catchup_ms = feed_started.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        if io.renderer.look.options.liquid_physics {
            liquid_imps.clear();
            if !c.liquid_impulses.is_empty() {
                let off = anchor_base.map_or(DVec3::ZERO, |(e, _)| e);
                for imp in &c.liquid_impulses {
                    let shifted = ScriptedImpulse { from: imp.from + off, to: imp.to + off, ..*imp };
                    shifted.emit_at(clip_t, &mut liquid_imps);
                }
                liquid_imps.truncate(eo_render::liquid::MAX_IMPULSES);
            }
            if let Some(park) = &io.world.park {
                park.append_waterfowl_impulses(
                    cam.eye,
                    io.agents.sim_time,
                    &mut liquid_imps,
                    eo_render::liquid::MAX_IMPULSES,
                );
            }
            let weather = io.renderer.look.sky.weather();
            let wetness = weather.wetness.max(weather.puddle_fill) as f32;
            let shore = io.world.water.as_deref().map(|w| &w.field);
            io.agents.append_liquid_impulses(
                cam.eye,
                wetness,
                shore,
                &mut liquid_imps,
                eo_render::liquid::MAX_IMPULSES,
            );
            io.renderer.set_liquid_impulses(&liquid_imps);
        }
        let drs_fg = if let Some(p) = drs_perf.as_mut() {
            let fg = p.frame_begin(&io.ctx.device);
            if let Some(gpu_ms) = p.take_last_gpu_ms() {
                io.renderer.observe_drs_gpu_ms(gpu_ms);
            }
            if drs_on {
                let _ = eo_render::hitch::take();
            }
            Some(fg)
        } else {
            None
        };
        let sample = samples.as_mut().zip(shots::CrowdSamples::slot(i));
        if let Some(draw) = &io.renderer.cluster_draw {
            draw.request_clip_visibility_reference(i % every == 0);
        }
        let started = sample.as_ref().map(|_| Instant::now());
        io.renderer.update(&io.ctx.queue, &cam);
        if i % every == 0 && io.renderer.light_samples.get().is_some() {
            io.renderer.prepare_clustered_light_candidate(io.ctx, [w, h]);
        }
        let requests = if i % every == 0 { layers.prepare(io.renderer, i)? } else { Vec::new() };
        // Keep changes from the simulation ticks between saved images.
        if let Some(sample) = &mut tracked {
            for track in &mut sample.tracks {
                track.update(i, io.models.model_state[track.index]);
            }
        }
        let mut enc = io.ctx.device.create_command_encoder(&Default::default());
        let hero_draw_calls;
        let mut city_bin_draw = Value::Null;
        let mut lumen_sample = None;
        {
            let ts = match (drs_perf.as_mut(), drs_fg.as_ref()) {
                (Some(p), Some(fg)) => p.gpu_ts_begin(io.renderer, fg),
                _ => None,
            }.or_else(|| sample.as_ref().map(|(rec, index)| rec.mark(*index)));
            let mut encode = || {
                let mut draw = || {
                    let mut camera = || io.renderer.encode(&mut enc, io.attach, io.resolve, &io.targets.depth, ts);
                    if i % every == 0 {
                        city_bin_draw = eo_render::city_bins::capture_camera(camera);
                    } else {
                        camera();
                    }
                };
                if i % every == 0 && let Some(sample) = &mut tracked {
                    sample.watch.capture(draw);
                } else {
                    draw();
                }
            };
            hero_draw_calls = if last_measured_crowd_frame {
                // Keep the actual frame's depth until its post-submit receipt.
                io.renderer.set_keep_depth(true);
                let calls = eo_render::people_hero::capture_hero_camera_draws(encode);
                io.renderer.set_keep_depth(false);
                Some(calls)
            } else if i % every == 0 && eo_render::rt_scene::lumen_evidence::enabled() {
                lumen_sample = Some(eo_render::rt_scene::lumen_evidence::Candidate::sample(
                    io.renderer, i, encode,
                ));
                None
            } else {
                encode();
                None
            };
            if let (Some(target), Some((_, index)), Some(mark)) = (&live_target, sample.as_ref(), ts) {
                shots::CrowdSamples::copy_live(&mut enc, target, *index, mark);
            }
        }
        if i % every == 0 && let Some(sample) = &tracked {
            sample.watch.copy(io.renderer, &mut enc);
        }
        if i % every == 0 && let Some(samples) = io.renderer.light_samples.get() {
            samples.capture_clip_di(&mut enc, io.renderer);
        }
        if let Some(p) = drs_perf.as_mut() {
            p.gpu_ts_resolve(&mut enc, io.renderer);
        }
        let pending_layers = layers::copy(io.ctx, &mut enc, requests)?;
        subs.push_back(eo_render::pace::submit(&io.ctx.queue, [enc.finish()]));
        let lumen = lumen_sample.map(|saved| saved.read_cards(io.ctx, i)).transpose()?;
        if let (Some((rec, index)), Some(start)) = (sample, started) {
            rec.submitted(index, start);
        }
        if let Some(work_started) = work_started {
            let submitted = Instant::now();
            let (simulation_step, simulation_timing) = {
                let sim = io.agents.sim.as_mut().context("moving walker capture requires local simulation")?.latest();
                (sim.steps, sim.timing)
            };
            let feed_timing = io.agents.capture_feed_timing();
            let hero = io.renderer.agents.get().and_then(|a| a.hero());
            crowd_work.push(CrowdFrameSample {
                frame: i,
                simulation_step,
                simulated_walkers: available.context("missing walker feed")?,
                feed_walker_slots: io.agents.capture_walker_slots().len(),
                active_high_detail_poses: hero.map(|h| h.active_count()),
                delayed_start_ms: late,
                gpu_backpressure_wait_ms: (work_started - start).as_secs_f64() * 1e3,
                frame_work_to_submit_ms: (submitted - work_started).as_secs_f64() * 1e3,
                frame_service_to_submit_ms: (submitted - start).as_secs_f64() * 1e3,
                simulation_step_cpu_ms: simulation_timing.cpu_ns as f64 / 1e6,
                simulation_step_wall_ms: simulation_timing.wall_ns as f64 / 1e6,
                agent_pump_ms: agent_stats.cpu_ms,
                agent_feed_catchup_ms,
                feed_publication: feed_timing.map(|(seq, _, _)| seq),
                feed_build_ms: feed_timing.map(|(_, ms, _)| ms),
                live_pose_batch_ms: feed_timing.map(|(_, _, ms)| ms),
            });
            if last_measured_crowd_frame {
                let (cap, _) = c.population.context("missing walker population request")?;
                let mut receipt = shots::crowd_receipt(io, &cam, cap, available.context("missing walker feed")?)?;
                receipt["frame"] = json!(i);
                receipt["sim_time_s"] = json!(io.agents.sim_time);
                receipt["gpu"] = shots::crowd_commands(io, hero_draw_calls, Some(&cam))?;
                last_measured_crowd = Some(receipt);
            } else if i % every == 0 {
                timed_readbacks += 1;
            }
        }
        let drs_hitch = drs_on.then(eo_render::hitch::take);
        if let (Some(p), Some(fg)) = (drs_perf.as_mut(), drs_fg) {
            p.record_render_work(io.renderer, &fg);
            p.frame_end(io.renderer, cam.eye, fg);
        }
        if i % every == 0 {
            let n = i / every;
            let rgba = read_color(io.ctx, io.color)?;
            let rgba = match &mut hud {
                Some(hud) => {
                    let car = drive.as_ref().map(|d| d.state());
                    let (at, heading, kmh) = match (&foot, car) {
                        (Some(f), _) => f.hud(),
                        (None, Some((at, heading, kmh))) => (at, heading, Some(kmh)),
                        (None, None) => ([f64::from(cam.eye.x), f64::from(cam.eye.z)], f64::from(cam.yaw), None),
                    };
                    hud.over(io.ctx, &rgba, at, heading, io.renderer.look.time_of_day(), kmh, foot.as_ref().is_some_and(|f| f.first_person()), foot.as_ref().map(|f| f.selection()))?
                }
                None => rgba,
            };
            if c.population.is_some() {
                crowd_frames.record(cam.eye, cam.yaw, cam.pitch, &rgba);
            }
            tx.send((seq.join(format!("{n:04}.png")), rgba)).map_err(|_| anyhow!("the PNG writers stopped"))?;
            let mut record = json!({
                "frame": n, "file": format!("{}/{n:04}.png", c.name), "sim_frame": i, "t_s": i as f64 / 60.0,
                "eye": cam.eye.to_array(), "yaw_rad": cam.yaw, "pitch_rad": cam.pitch,
                "uploads_pending": io.models.uploads.pending(), "streaming_settled": io.models.settled(), "bytes_uploaded": pf.bytes, "late_ms": late,
            });
            if let Some((focus_m, f_number)) = lens {
                record["lens"] = json!({ "focus_m": focus_m, "f_number": f_number });
            }
            // The simulation can advance the sun even without a keyed time.
            record["time_of_day"] = json!(io.renderer.look.time_of_day());
            record["sun_sim_time_s"] = json!(io.agents.sim_time);
            if locked {
                let sky = &io.renderer.look.sky;
                record["camera_phase"] = json!({
                    "period": super::CAPTURE_PHASE_PERIOD,
                    "frame": sky.frame_index() % super::CAPTURE_PHASE_PERIOD,
                    "jitter_ndc": sky.jitter(),
                });
                let upload = io.renderer.agents.get().filter(|_| locked_agents).and_then(|gpu| gpu.finish_primary_capture());
                record["agent_pose"] = locked_agent_pose(
                    io.agents.opts.on, io.agents.capture_feed_current(), io.agents.sim_time,
                    upload.as_ref().map(|(count, sha)| (*count, sha.as_str())),
                ).with_context(|| format!("clip {}: agent pose for frame {i}", c.name))?;
            }
            if let Some((at, heading, kmh)) = drive.as_ref().map(|d| d.state()) {
                record["player_car"] = json!({ "at": at, "heading_deg": heading.to_degrees().rem_euclid(360.0), "kmh": kmh });
            }
            if let Some(f) = &foot {
                record["player"] = f.record();
                // Same per-draw readback as the live inspector. The camera
                // sample carries its own age and palette, unlike the current
                // shadow counters. Keep it even for an ordinary-path control.
                record["posed_page_cull"] = io.renderer.posed_page_cull_status();
                if std::env::var("EO_RT_PLAYER_WITNESS").is_ok_and(|s| s == "1") {
                    record["player_trace_sample"] = io.renderer.agents.get()
                        .filter(|a| a.enabled() && io.renderer.trace_camera_supported())
                        .and_then(|a| a.player_trace_sample())
                        .unwrap_or_else(|| json!({"state":"unavailable","skeletal":null,
                            "reason":if eo_render::rt_match::skin() { "player_or_trace_probe_unavailable" }
                                     else { "scene_skin_disabled" }}));
                }
                record["agent_velocity_available"] = json!(
                    io.renderer.agents.get().is_some_and(|a| a.has_live_velocity())
                );
            }
            if let Some((cap, _)) = c.population {
                let mut receipt = shots::crowd_receipt(io, &cam, cap, available.context("missing walker feed")?)?;
                receipt["sim_time_s"] = json!(io.agents.sim_time);
                receipt["gpu"] = shots::crowd_commands(io, hero_draw_calls, None)?;
                record["crowd"] = receipt;
            }
            if let Some(tr) = &drs_hitch {
                let st = io.renderer.drs_stats();
                let act = io.renderer.drs_active_size();
                record["drs"] = json!({
                    "scale": st.scale,
                    "active_size": [act.0, act.1],
                    "ema_gpu_ms": st.ema_gpu_ms,
                    "budget_ms": st.budget_ms,
                    "changes": st.changes,
                    "bind_group_created": tr.marks[eo_render::hitch::Mark::BindGroupCreated as usize],
                    "resource_created": tr.marks[eo_render::hitch::Mark::ResourceCreated as usize],
                });
            }
            if let Some(sample) = &mut tracked {
                record["tracked_models"] = sample.report(io, &cam)?;
                if !sample.plants.is_empty() {
                    let placements = sample.plants.iter().map(|&i| {
                        io.models.plant_motion.report(i).context("missing tracked plant upload")
                    }).collect::<Result<Vec<_>>>()?;
                    record["tracked_plants"] = Value::Array(placements);
                }
            }
            record_camera_projection(&mut record, &cam);
            record["city_bin_draw"] = city_bin_draw;
            record["sun_cutout_shadows"] = io.renderer.look.sun_cutout_status();
            record["virtual_shadow_maps"] = clip_shadow_interval(
                &mut previous_pages, &mut first_draw, i, io.renderer.virtual_shadow_stats(),
            );
            let rows = io.renderer.cluster_draw.as_ref().and_then(|draw| draw.capture_materials(io.ctx));
            if let Some(mut c) = crate::cluster_scene::stats(io.renderer) {
                if let Some(rows) = rows {
                    rows.attach(&mut c);
                }
                if let Some(draw) = &io.renderer.cluster_draw
                    && let Some(sources) = draw.clip_bank_sources(&mut bank_sources)
                {
                    c["bank_sources"] = sources;
                    c["clip_planes"] = json!(eo_render::camera::frustum_planes(cam.view_proj()).map(|p| p.to_array()));
                }
                if let Some(views) = io.renderer.secondary_clip_views(first_bound) {
                    c["secondary_views"] = views;
                }
                record["cluster_geometry"] = c;
            }
            // Read the existing dispatch and owner counters after the saved
            // draw. Regional frames do not update the city prop clock.
            if capture_grove && io.renderer.planet_scene().is_none() {
                record["nanite_foliage"] = json!({
                    "props": io.renderer.props.get().and_then(|p| p.foliage_diagnostics()),
                });
            }
            if let Some(c) = io.renderer.city_clusters_status() {
                record["city_clusters"] = c; // (`--city-clusters`) what it drew, not only that it was asked for
            }
            if let Some(evidence) = lumen {
                record["lumen_evidence"] = evidence;
                record["lumen"] = crate::flags::lumen::state(io.renderer);
                record["lumen_denoiser"] = io.renderer.reflection_filter_status();
                if let Some(scene) = io.renderer.view_rt_scene() {
                    record["moved_ray_structures"] = scene.moved_status();
                    record["rt_scene"] = json!(scene.stats().room());
                }
            }
            if let Some(c) = io.renderer.radiance_cache() {
                record["radiance_cache"] = c.stats().json(c.target_bytes());
            }
            if let Some(samples) = io.renderer.light_samples.get() {
                record["light_samples"] = samples.read(io.ctx)?;
                record["restir_receivers"] = io.renderer.restir_receiver_report();
                record["lighting_state"] = io.renderer.look.sky.lighting_state();
                record["light_sources"] = super::light_sources(&io.renderer.look);
                record["drawn_exposure"] = json!(io.renderer.look.sky.drawn_exposure());
            }
            layers.save(io.ctx, &seq, &mut record, pending_layers)?;
            records.push(record);
        }
    }
    io.ctx.device.poll(eo_render::wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    drop(tx);
    for wr in writers {
        wr.join().map_err(|_| anyhow!("a PNG writer panicked"))??;
    }
    if let Some((audio, track)) = sound {
        // as long as the written frames play: each stands for `every` ticks
        let ticks = (frames / every + 1) * every;
        let samples = track.finish(ticks);
        eo_audio::track::write_wav(&seq.join("sound.wav"), &samples)?;
        std::fs::write(seq.join("sound.json"), serde_json::to_vec_pretty(&audio.heard())?)?;
        let peak = samples.iter().fold(0f32, |m, s| m.max(s.abs()));
        eprintln!("clip: {}: sound.wav {:.3} s, peak {peak:.3}", c.name, ticks as f64 / 60.0);
    }
    eo_render::motion_blur::set_drawn_per_written(1);
    io.agents.leave_player();
    io.agents.set_fauna_player(None);
    io.agents.set_fauna_staged(None);
    io.agents.set_clip_dog(None, 0.0, focus);
    io.agents.rail_view_time = None;
    if let Some(f) = &foot {
        if let Err(e) = f.finished() {
            eprintln!("clip {}: {e}", c.name);
        }
        io.models.set_open_doors(None, None);
        crate::house_items::forget_walker(io.models.items.as_mut());
    }
    io.agents.npc_interact = npc_interact;
    if drive.is_some() {
        io.agents.hide_near.clear();
        io.renderer.look.sky.car_fx.set(&io.ctx.device, glam::Mat4::IDENTITY, &[]);
    }
    io.renderer.look.set_clip_lens(None);
    // shut again for the next clip or still
    if let Some((_, door, cw)) = &mut house_door {
        door.swing(false);
        if door.advance(10.0, DVec3::splat(1.0e7), cw) {
            door.upload(io.renderer, &io.ctx.queue);
        }
    }
    if c.rail_time.is_some() {
        crate::subway_life::sync_capture_faregates(
            &io.ctx.queue, io.renderer, &world.hero_faregate_leaves, &world.hero_faregate_beacons, None,
            None,
            None,
        );
    }
    if io.renderer.look.options.liquid_physics {
        io.renderer.set_liquid_impulses(&[]);
    }
    super::view_bench::set_clock(view_t0 + frames as f64 / 60.0);
    io.renderer.look.sky.set_clock(base, 0.0);
    if let Some(w) = water {
        w.set_always(true);
    }
    let achieved_fps = frames as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    // the next clip or still finds the doors shut and its own houses
    if let Some(w) = &mut walker {
        let last = cam_at(frames, io.agents.trains.as_ref())?;
        w.leave(io, &last, &c.moves)?;
    }
    let mut m = shots::common_json(io, "clip");
    layers.finish(&mut m);
    m.insert("name".into(), json!(c.name));
    m.insert(
        "sequence".into(),
        json!({
            "seconds": c.seconds, "sim_fps": 60, "written_fps": 60.0 / every as f64, "written_frames": records.len(), "fov_deg": c.fov,
            "keys": c.keys.iter().map(|k| json!({ "t": k.t, "eye": k.eye.to_array(), "look_at": k.at.to_array() })).collect::<Vec<_>>(),
            "pacing": "every frame waits for its 1/60 s slot of wall time; the camera is placed by the frame index; streaming, traffic, props, water and clouds run as in play",
            "latest_start_ms": late_max, "achieved_fps": achieved_fps,
        }),
    );
    m.insert("time_of_day".into(), json!(c.hour));
    m.insert("sun_clock".into(), json!(if c.hour_end.is_some() { "keyed" }
        else if io.renderer.look.options.lighting.smooth_time { "simulation" }
        else { "fixed" }));
    m.insert("day_of_year".into(), json!(eo_look::sun::day_of_year()));
    m.insert("sky_state_input".into(), json!(c.sky.map(|k| k.name())));
    m.insert(
        "weather".into(),
        json!(match c.weather {
            WeatherMode::Preset(k) => k.name().to_string(),
            WeatherMode::Schedule => "schedule".to_string(),
        }),
    );
    m.insert("world_time_s".into(), json!(base));
    if let Some(start) = c.rail_time {
        m.insert("rail_time_s".into(), json!(start));
    }
    if let Some(target) = &c.train_car {
        m.insert("train_car".into(), json!(target));
    }
    m.insert("sky".into(), super::sky_shots::describe(io.renderer));
    if let Some((cap, pool)) = c.population {
        crowd_frames.check(&c.name)?;
        let adapter = io.ctx.adapter.get_info();
        let mut timing = Value::Null;
        if let Some(samples) = samples {
            timing = match live_target {
                Some(target) => samples.read_live(io.ctx, &target)?,
                None => samples.read(io.ctx)?,
            };
            timing["mode"] = json!("moving simulation and clip camera, readback excluded");
        }
        m.insert("crowd".into(), json!({
            "walker_cap":cap, "walker_pool":pool, "timing":timing,
            "adapter":{"name":adapter.name,"backend":format!("{:?}", adapter.backend)},
            "live_timestamps":drs_perf.is_some(), "timestamps_supported":io.ctx.timestamps, "dynamic_resolution":drs_on,
            "measured_frames":crowd_work,
            "measured_frame_draw_and_identity_receipt":last_measured_crowd,
            "measured_population":crowd_population_evidence(&crowd_work, cap),
            "readbacks_before_the_last_measured_frame":timed_readbacks,
            "memory_bytes":{ "before_clip":crowd_start_memory, "after_clip":crowd_memory(io) },
        }));
        m.insert("rendering_at_clip_end".into(), crate::flags::rendering_status(io.renderer));
    }
    m.insert("agents".into(), agents);
    m.insert("settle_at_start".into(), settle);
    m.insert("frames".into(), json!(records));
    let mp = dir.join(format!("{}.json", c.name));
    std::fs::write(&mp, serde_json::to_string_pretty(&Value::Object(m))?)?;
    println!("wrote {} frames to {} and {} ({achieved_fps:.1} Hz achieved)", records.len(), seq.display(), mp.display());
    Ok(())
}

#[cfg(test)]
mod tests {

    use super::*;

    const KEYS: &str = r#""keys": [{"t": 0, "eye": [0, 2, 0], "look_at": [0, 2, -1]}, {"t": 1, "eye": [0, 2, 0], "look_at": [1, 2, -1]}]"#;

    #[test]
    fn locked_agent_pose_distinguishes_disabled_from_missing_or_stale_uploads() {
        assert_eq!(locked_agent_pose(false, false, 0.0, None).unwrap(), json!({"state": "disabled"}));
        let sha = "a".repeat(64);
        let active = Some((12, sha.as_str()));
        assert!(locked_agent_pose(true, false, 0.5, active).is_err());
        assert!(locked_agent_pose(true, true, 0.5, None).is_err());
        assert!(locked_agent_pose(true, true, f64::NAN, active).is_err());
        assert_eq!(locked_agent_pose(true, true, 0.5, active).unwrap(), json!({
            "state": "submitted", "count": 12, "sha256": sha, "sim_time_s": 0.5, "feed_current": true,
        }));
    }

    #[test]
    fn clip_warmup_limits_the_queue_and_drains_before_sampling() {
        use std::cell::Cell;
        let submitted = Cell::new(0);
        let completed = Cell::new(0);
        let mut peak = 0;
        clip_warmup(
            || {
                let index = submitted.get() + 1;
                submitted.set(index);
                peak = peak.max(index - completed.get());
                index
            },
            |index| {
                assert!(index > completed.get() && index <= submitted.get());
                completed.set(index);
                Ok(())
            },
        ).unwrap();
        assert_eq!((submitted.get(), completed.get(), peak), (64, 64, 2));
    }

    #[test]
    fn ordinary_clip_saves_the_lens_for_each_camera_without_geometry_feedback() {
        let mut cam = Camera::new(glam::Vec3::new(1., 2., -3.), 0.3, 0.1, 1.6);
        let mut frame = json!({});
        record_camera_projection(&mut frame, &cam);
        let initial = frame["camera_projection"]["view_projection_columns"].clone();
        cam.near = 0.075;
        cam.far = 600.;
        cam.fov_y_deg = 68.;
        cam.jitter = [0.01, -0.02];
        cam.roll = 0.1;
        record_camera_projection(&mut frame, &cam);
        let lens = &frame["camera_projection"];
        assert_eq!(frame["near"], json!(cam.near));
        assert_eq!(frame["near"], lens["near"]);
        assert_eq!(lens["far"], json!(cam.far));
        assert_eq!(lens["jitter"], json!(cam.jitter));
        assert_eq!(lens["roll"], json!(cam.roll));
        assert_eq!(lens["fov_y_deg"], json!(cam.fov_y_deg));
        assert_eq!(lens["aspect"], json!(cam.aspect));
        assert_ne!(lens["view_projection_columns"], initial);
        let matrix: [[f32; 4]; 4] =
            serde_json::from_value(lens["view_projection_columns"].clone()).unwrap();
        assert_eq!(glam::Mat4::from_cols_array_2d(&matrix), cam.view_proj());
    }

    #[test]
    fn clip_warmup_stops_on_a_failed_wait_including_the_final_drain() {
        for (failed, expected_draws) in [(1, 2), (64, 64)] {
            let mut submitted = 0;
            let result = clip_warmup(
                || {
                    submitted += 1;
                    submitted
                },
                |index| {
                    anyhow::ensure!(index != failed, "submission failed");
                    Ok(())
                },
            );
            assert!(result.is_err());
            assert_eq!(submitted, expected_draws);
        }
    }

    #[test]
    fn keyed_hour_changes_on_the_requested_tick_and_keeps_both_holds() {
        let route = |extra: &str| {
            let s = format!(r#"[{{"name":"sun","time_of_day":14,"fps":10,{extra}{KEYS}}}]"#);
            parse(serde_json::from_str(&s).unwrap()).map(|mut clips| clips.pop().unwrap())
        };
        let step = route(r#""hour_end":20,"hour_step_at_s":0.5,"#).unwrap();
        for tick in 0..=60 {
            assert_eq!(step.keyed_hour(tick as f64 / 60.0), Some(if tick < 30 { 14.0 } else { 20.0 }));
        }
        assert_eq!(route(r#""hour_end":20,"#).unwrap().keyed_hour(0.5), Some(17.0));
        assert_eq!(route("").unwrap().keyed_hour(0.5), None);
        for bad in [r#""hour_step_at_s":0.5,"#, r#""hour_end":20,"hour_step_at_s":0,"#,
                    r#""hour_end":20,"hour_step_at_s":true,"#,
                    r#""hour_end":20,"seconds":0.55,"hour_step_at_s":0.54,"#] {
            assert!(route(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn grove_clip_evidence_requires_explicit_matched_controls() {
        let mut flags = vec!["--play-look", "--nanite-pages", "--nanite-lod",
            "--nanite-foliage", "--grove-trees", "--nanite-groves", "--cluster-view"];
        let active = |flags: &[&str]| {
            let raw: Vec<_> = flags.iter().map(|s| s.to_string()).collect();
            observe_grove(&crate::parse_args_from(&raw).unwrap(), &raw)
        };
        assert!(!active(&flags));
        flags.push("--no-grove-voxels");
        assert!(active(&flags));
        flags.push("--grove-voxels");
        assert!(active(&flags));
        flags.push("--no-cluster-view");
        assert!(!active(&flags));
        flags.extend(["--cluster-view", "--no-nanite-groves"]);
        assert!(!active(&flags));
    }

    #[test]
    fn tracked_model_input_is_explicit_unique_and_bounded() {
        let mut clip = json!({
            "name":"lod", "keys":[
                {"t":0, "eye":[0,2,0], "look_at":[0,2,-1]},
                {"t":1, "eye":[0,2,0], "look_at":[1,2,-1]}
            ]
        });
        assert!(parse(clip.clone()).unwrap()[0].track_models.is_empty());
        clip["track_models"] = json!(["first", "next"]);
        assert_eq!(parse(clip.clone()).unwrap()[0].track_models, ["first", "next"]);
        let many = (0..=eo_render::hlod::observer::MAX_MODELS).map(|n| n.to_string()).collect::<Vec<_>>();
        for bad in [json!(many), json!("first"), json!([""]), json!([null]), json!(["first", "first"])] {
            clip["track_models"] = bad;
            assert!(parse(clip.clone()).is_err());
        }
    }

    #[test]
    fn tracked_plant_clip_addresses_unique_imported_placements_only() {
        let (_, _, plants) = crate::park_aaa_assets::motion::test_plant();
        let id = &plants[0].object;
        let mut clip = json!({"name":"wind", "keys":[
            {"t":0,"eye":[0,2,0],"look_at":[0,2,-1]},
            {"t":1,"eye":[0,2,0],"look_at":[0,2,-1]}
        ]});
        assert!(parse(clip.clone()).unwrap()[0].track_plants.is_empty());
        clip["track_plants"] = json!([id]);
        let clips = parse(clip.clone()).unwrap();
        assert!(clips[0].track_models.is_empty());
        assert_eq!(plant_index(&plants, &clips[0].track_plants[0]).unwrap(), 0);
        assert!(plant_index(&plants, &plants[0].asset).is_err());
        let many = (0..=eo_render::hlod::observer::MAX_PLANT_ROWS).map(|n| format!("{id}-{n}")).collect::<Vec<_>>();
        for bad in [json!(many), json!(id), json!([format!("object/{id}")]), json!([""]), json!([null]), json!([id,id])] {
            clip["track_plants"] = bad;
            assert!(parse(clip.clone()).is_err());
        }
    }

    #[test]
    fn tracked_model_uploads_include_later_selected_views_once() {
        let keys = json!([
            {"t":0, "eye":[0,2,0], "look_at":[0,2,-1]},
            {"t":1, "eye":[0,2,0], "look_at":[1,2,-1]}
        ]);
        let clips = parse(json!([
            {"name":"approach", "keys":keys},
            {"name":"inside", "keys":keys, "track_models":["a","b"]},
            {"name":"exit", "keys":keys, "track_models":["a"]},
            {"name":"other", "keys":keys, "track_models":["c"]}
        ])).unwrap();
        assert_eq!(selected_uploads(&clips, |name| name != "other"), BTreeSet::from(["a".into(), "b".into()]));
        assert!(selected_uploads(&clips, |name| name == "approach").is_empty());
    }

    #[test]
    fn tracked_model_changes_keep_intermediate_ticks_and_drop_noops() {
        use crate::models::ModelState::*;
        let mut track = ModelTrack { index: 0, previous: None, changes: Vec::new() };
        for (tick, state) in [Absent, Requested, Requested, Queued, Resident, Resident, Absent].into_iter().enumerate() {
            track.update(tick, state);
        }
        assert_eq!(std::mem::take(&mut track.changes), vec![
            json!({"sim_frame":0, "state":"Absent"}),
            json!({"sim_frame":1, "state":"Requested"}),
            json!({"sim_frame":3, "state":"Queued"}),
            json!({"sim_frame":4, "state":"Resident"}),
            json!({"sim_frame":6, "state":"Absent"}),
        ]);
        track.update(7, Absent);
        assert!(track.changes.is_empty());
    }

    #[test]
    fn moving_walkers_reject_a_stale_frame_but_allow_a_static_clip() {
        let mut frames = CrowdFrames::default();
        let rgba = [61, 53, 46, 255];
        for _ in 0..3 {
            frames.record(glam::Vec3::ZERO, 0., 0., &rgba);
        }
        frames.check("fixed").unwrap();
        frames.record(glam::Vec3::ZERO, 0.2, 0., &rgba);
        assert!(frames.check("pan").is_err());
        frames.record(glam::Vec3::X, 0.2, 0., &[65, 60, 53, 255]);
        frames.check("moving").unwrap();
    }

    #[test]
    fn moving_walkers_share_the_still_population_limits() {
        let mut clip: Value = serde_json::from_str(&format!(r#"{{"name":"crowd",{KEYS}}}"#)).unwrap();
        assert_eq!(parse(clip.clone()).unwrap()[0].population, None);
        clip["walker_pool"] = json!(640);
        assert!(parse(clip.clone()).is_err());
        for cap in [0, 10, 50, 100, 500] {
            clip["walker_cap"] = json!(cap);
            assert_eq!(parse(clip.clone()).unwrap()[0].population, Some((cap, Some(640))));
        }
        for bad in [json!(641), json!(-1), json!(2.5)] {
            clip["walker_cap"] = bad;
            assert!(parse(clip.clone()).is_err());
        }
        assert!(!shots::CrowdSamples::complete(1));
        assert!(shots::CrowdSamples::complete(61));
    }

    #[test]
    fn clip_shadow_intervals_follow_saved_draws_and_do_not_bridge_a_reset() {
        let stats = |plans: u64| json!({
            "active":true, "totals":{
                "plans":plans, "requested":2*plans, "mapped":plans, "unmapped":plans,
                "allocations":0, "invalidated":0, "evicted":0, "static_redraws":0,
                "static_reuse":plans, "posed_redraws":plans, "receipts":plans/2, "held":1,
                "depth_samples":{"stride":8,"candidates":plans*3,"mapped":plans*2,"misses":plans,
                    "overflow":0,"clipmap_address_reads":plans*3,"clipmap_repeated_reads":0}
            }
        });
        let mut previous = stats(9)["totals"].take();
        let mut first = 0;
        let mut save = |i, state| clip_shadow_interval(&mut previous, &mut first, i, state);
        let initial = save(0, stats(10));
        assert_eq!(initial["interval"]["plans"], 1);
        assert_eq!(initial["interval"]["first_sim_frame"], 0);
        let next = save(6, stats(16));
        assert_eq!(next["interval"]["first_sim_frame"], 1);
        assert_eq!(next["interval"]["last_sim_frame"], 6);
        assert_eq!(next["interval"]["static_reuse"], 6);
        assert_eq!(next["interval"]["receipts"], 3);
        assert_eq!(next["interval"]["depth_samples"]["misses"], 6);
        assert_eq!(next["totals"]["plans"], 16);
        assert!(save(12, stats(4))["interval"].is_null());
        let disabled = save(18, json!({"active":false, "allocated":false, "fallback_reason":"disabled"}));
        assert!(disabled["interval"].is_null());
        assert_eq!(disabled["fallback_reason"], "disabled");
        assert!(save(24, stats(16))["interval"].is_null());
        assert_eq!(save(30, stats(22))["interval"]["first_sim_frame"], 25);
    }

    #[test]
    fn crowd_evidence_distinguishes_sim_count_feed_count_and_tick_progress() {
        let sample = |frame, simulation_step, simulated_walkers, feed_walker_slots| CrowdFrameSample {
            frame,
            simulation_step,
            simulated_walkers,
            feed_walker_slots,
            ..Default::default()
        };
        let empty = crowd_population_evidence(&[], 0);
        assert_eq!(empty["all_frames_exact_sim_population"], false);
        assert_eq!(empty["advanced_one_fixed_step_per_sample"], false);

        let capped = [sample(16, 337, 50, 10), sample(17, 338, 50, 10)];
        let report = crowd_population_evidence(&capped, 10);
        assert_eq!(report["all_frames_exact_sim_population"], false);
        assert_eq!(report["all_frames_exact_walker_slots"], true);
        assert_eq!(report["advanced_one_fixed_step_per_sample"], true);
        assert_eq!(report["simulated_walkers_min"], 50);
        assert_eq!(report["simulated_walkers_max"], 50);

        let missed = [sample(16, 337, 10, 10), sample(17, 337, 10, 9)];
        let report = crowd_population_evidence(&missed, 10);
        assert_eq!(report["all_frames_exact_sim_population"], true);
        assert_eq!(report["all_frames_exact_walker_slots"], false);
        assert_eq!(report["advanced_one_fixed_step_per_sample"], false);
    }

    #[test]
    fn train_clip_requires_an_unambiguous_car_and_clock() {
        let mut spec: Value = serde_json::from_str(&format!(r#"{{"name":"ride",{KEYS}}}"#)).unwrap();
        spec["train_car"] = json!({"line":"BART", "direction":0, "car":5});
        let clip = parse(spec.clone()).unwrap().remove(0);
        assert_eq!(clip.rail_time, Some(0.0));
        assert_eq!(json!(clip.train_car), spec["train_car"]);
        spec["rail_time_s"] = json!(63.5);
        assert_eq!(parse(spec.clone()).unwrap()[0].rail_time, Some(63.5));
        for field in ["line", "direction", "car"] {
            let mut bad = spec.clone();
            bad["train_car"].as_object_mut().unwrap().remove(field);
            assert!(parse(bad).is_err(), "missing {field}");
        }
        for (field, value) in [("line", json!(" ")), ("direction", json!(2)), ("car", json!(-1)), ("car", json!(0.5))] {
            let mut bad = spec.clone();
            bad["train_car"][field] = value;
            assert!(parse(bad).is_err(), "invalid {field}");
        }
        spec["anchor"] = json!("north_bank");
        assert!(parse(spec).is_err());
    }

    #[test]
    fn train_clip_follows_the_cab_with_right_positive_keys_even_in_reverse() {
        let c = parse(json!({
            "name": "window", "train_car": {"line":"BART", "direction":0, "car":0},
            "keys": [
                {"t":0, "eye":[0.25, 2, 0], "look_at":[0.25, 2, 4]},
                {"t":1, "eye":[0.75, 2, 2], "look_at":[0.75, 2, 6]}
            ]
        })).unwrap().remove(0);
        for (yaw, sign) in [(0.0, 1.0), (std::f32::consts::PI, -1.0)] {
            let car = eo_agents::GpuAgent {
                pos: [10., 5., -20.],
                rot: glam::Quat::from_rotation_y(yaw).to_array(),
                ..Default::default()
            };
            let cam = camera_at(&c, 0.5, 1000., 1., Some(car));
            assert!(cam.eye.distance(glam::Vec3::new(10. - 0.5 * sign, 7., -20. + sign)) < 1e-5);
            assert!(cam.forward().distance(glam::Vec3::Z * sign) < 1e-5);
            assert!(cam.right().distance(glam::Vec3::NEG_X * sign) < 1e-5);
        }
    }

    #[test]
    fn train_clip_can_cut_to_arrival_independently_of_weather() {
        let v: Value = serde_json::from_str(&format!(r#"[{{"name":"one","rail_time_s":4.4,"world_time_s":7200,{KEYS}}},{{"name":"two",{KEYS}}}]"#)).unwrap();
        let c = parse(v).unwrap();
        assert_eq!((c[0].rail_time, c[0].world_time), (Some(4.4), Some(7200.)));
        assert!(c[1].rail_time.is_none());
        for t in [json!(-1.), json!("morning"), json!(1e10)] {
            let v: Value = serde_json::from_str(&format!(r#"[{{"name":"bad","rail_time_s":{t},{KEYS}}}]"#)).unwrap();
            assert!(parse(v).is_err());
        }
    }

    #[test]
    fn a_walkers_clip_lists_what_it_opens_in_order_and_may_draw_nearer() {
        let v: Value = serde_json::from_str(&format!(
            r#"{{"name": "home", "near": 0.075, "walker": 1.59, "moves": [{{"at_s": 40.8, "part": "back_door"}}, {{"at_s": 3, "part": "tap", "open": false}}], {KEYS}}}"#
        )).unwrap();
        let c = parse(v).unwrap().remove(0);
        assert_eq!((c.near, c.walker), (Some(0.075), Some(1.59)));
        assert_eq!(c.moves.iter().map(|m| (m.part.as_str(), m.open)).collect::<Vec<_>>(), [("tap", false), ("back_door", true)]);
        for bad in [r#""near": 0"#, r#""near": 2"#, r#""walker": 9"#, r#""moves": [{"at_s": 1, "part": "tap"}]"#, r#""walker": true, "moves": [{"part": "tap"}]"#] {
            let v: Value = serde_json::from_str(&format!(r#"{{"name": "a", {bad}, {KEYS}}}"#)).unwrap();
            assert!(parse(v).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_clip_names_its_day_and_its_sky() {
        let v: Value = serde_json::from_str(&format!(r#"[{{"name": "a", "day_of_year": 148, "sky": "cloudless", {KEYS}}}, {{"name": "b", {KEYS}}}]"#)).unwrap();
        let c = parse(v).unwrap();
        assert_eq!((c[0].day, c[0].sky), (Some(148.0), Some(eo_sky::clouds::SkyState::Cloudless)));
        // without the keys nothing is set: the clip is drawn as before
        assert_eq!((c[1].day, c[1].sky), (None, None));
        // a clip is clear unless it names its weather
        assert!(matches!(c[1].weather, WeatherMode::Preset(Kind::Clear)) && c[1].world_time.is_none());
        let v: Value = serde_json::from_str(&format!(r#"[{{"name": "a", "weather": "schedule", "world_time_s": 8100, {KEYS}}}, {{"name": "b", "weather": "storm", {KEYS}}}, {{"name": "c", "weather": "marine", {KEYS}}}]"#)).unwrap();
        let c = parse(v).unwrap();
        assert!(matches!(c[0].weather, WeatherMode::Schedule) && c[0].world_time == Some(8100.0));
        assert!(matches!(c[1].weather, WeatherMode::Preset(Kind::Storm)));
        assert!(matches!(c[2].weather, WeatherMode::Preset(Kind::Marine)));
        for bad in [r#""day_of_year": 0"#, r#""day_of_year": "may""#, r#""sky": "storm""#, r#""sky": 3"#, r#""weather": "hail""#, r#""weather": 2"#, r#""world_time_s": -1"#, r#""flush_at_s": -1"#, r#""track_creature": "eagle""#] {
            let v: Value = serde_json::from_str(&format!(r#"{{"name": "a", {bad}, {KEYS}}}"#)).unwrap();
            assert!(parse(v).is_err(), "{bad}");
        }
        let v: Value = serde_json::from_str(&format!(r#"{{"name": "b", "flush_at_s": 2.5, "track_creature": "crow", {KEYS}}}"#)).unwrap();
        let c = parse(v).unwrap();
        assert_eq!(c[0].flush_at_s, Some(2.5));
        assert_eq!(c[0].track_creature.as_deref(), Some("crow"));
        let v: Value = serde_json::from_str(&format!(
            r#"{{"name": "lq", "liquid_impulses": [{{"from": [1, 0, 2], "to": [5, 0, 2], "t0": 0.5, "t1": 2.5, "radius": 0.4, "strength": 1.0, "stride_hz": 2.0}}], {KEYS}}}"#
        )).unwrap();
        let c = parse(v).unwrap();
        assert_eq!(c[0].liquid_impulses.len(), 1);
        let mut out = vec![];
        c[0].liquid_impulses[0].emit_at(1.5, &mut out);
        assert_eq!(out.len(), 2, "stride_hz > 0 emits alternating left/right foot impulses");
        assert!((out[0].pos_r[0] - 3.0).abs() < 0.3 && (out[0].vel_s[0] - 2.0).abs() < 1e-4);
    }
}
