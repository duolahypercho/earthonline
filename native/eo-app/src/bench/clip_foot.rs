//! A clip's `"player"`: one person playing. The body, the doors, the stairs, the car
//! and the camera are `--play`'s own; only the inputs are data, played at 60 Hz:
//!
//! ```json
//! "player": {"at": [x, z], "y": 42.9, "heading": 90, "pitch": -4,
//!   "car": {"at": [x, z], "heading": 0, "model": "sedan", "seated": false, "speed_kmh": 0},
//!   "steps": [
//!     {"do": "wait", "s": 1.5},
//!     {"do": "turn", "heading": 180, "pitch": -2, "s": 2},
//!     {"do": "walk", "to": [x, z], "pace": 0.6},
//!     {"do": "use"},
//!     {"do": "car"},
//!     {"do": "drive", "path": [[x, z], [x, z]], "kmh": 40}]}
//! ```
//!
//! The steps run in order: `walk` ends when the body is there (or has stood still for a
//! second and a half, which is printed), `turn` when its time is up, `use` is the E key,
//! `car` the F key (ends when the body is in or out of the car), `ticket` what finishing
//! the station's ticket machine does (a Clipper card with $20; the machine's own screen is
//! not drawn), `drive` when the car is
//! at the path's end. A drive keeps to the traffic's right-hand lane along its points, behind
//! the car ahead and behind the stop line at a light that is not green; touching a car fails. `heading` is a compass bearing (0 north, 90 east), `pitch` in
//! degrees, up positive. On foot the view is play's first person (F5); `{"do": "view",
//! "third": true}` takes the chase view for what follows (the car's camera is its own).
//! A leading view step selects the lens before settling and costs no simulation tick.
//! A walk that stands still fails the job. After the last step the player stands. The body meets traffic,
//! people and trains, and the prompts are play's (on the frame with `"hud": true`).
//! With `--train-boarding` a `walk` through an open door boards, `{"do": "ride",
//! "stops": 1}` stays until the car stands with its doors open that many stops on, and
//! a `walk` gets out. `rail_time_s` on the clip fixes the timetable's clock.

use anyhow::{Context, Result, anyhow, ensure};
use eo_player::routes::DrivePilot;
use eo_player::vehicle::{VehicleConfig, VehicleModel};
use eo_player::world as pworld;
use eo_player::{CameraView, CollisionWorld, Mode, Player, StepInput};
use eo_render::camera::Camera;
use glam::DVec3;
use serde::Deserialize;
use serde_json::{Value, json};

use super::shots::Io;
use crate::interaction::{Focus, Interaction, Selection, Target, HOLD_SECONDS};
use crate::subway_life::{BenchSitInput, BenchSitPhase, BenchSitStep};
use crate::{Args, World};

const DT: f64 = 1.0 / 60.0;
/// A walk is done this near its point, m.
const THERE_M: f64 = 0.28;
/// The turn of the look: a critically damped spring of this rate (1/s), no faster than this (rad/s).
const TURN_K: f64 = 4.5;
const TURN_MAX: f64 = 1.0; // about 60 degrees a second: faster smears the picture

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    at: [f64; 2],
    y: Option<f64>,
    heading: f64,
    #[serde(default)]
    pitch: f64,
    car: Option<Parked>,
    steps: Vec<Step>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parked {
    at: [f64; 2],
    heading: f64,
    model: Option<String>,
    /// The take starts in its driver's seat (a take that goes on from a drive).
    #[serde(default)]
    seated: bool,
    /// Its speed at the first frame, when seated.
    #[serde(default)]
    speed_kmh: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum View {
    First,
    Third,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
enum Step {
    Wait { s: f64 },
    Turn { heading: f64, #[serde(default)] pitch: f64, s: f64 },
    /// `pitch`: where one looks on the way, degrees up (down a stair: at the steps).
    Walk { to: [f64; 2], #[serde(default = "pace")] pace: f64, view: Option<View>, #[serde(default)] jog: bool, pitch: Option<f64> },
    Use {},
    Car {},
    Ticket {},
    View { third: bool },
    Drive { path: Vec<[f64; 2]>, #[serde(default = "kmh")] kmh: f64 },
    Ride { stops: u32 },
    /// The rail clock put this much ahead: a join, made in the tunnel's dark.
    Cut { ahead_s: f64 },
}

fn pace() -> f64 {
    0.6
}
fn kmh() -> f64 {
    40.0
}

/// `player`, or None without one.
pub(super) fn parse(c: &Value) -> Result<Option<Spec>> {
    let Some(v) = c.get("player").filter(|v| !v.is_null()) else { return Ok(None) };
    let spec = Spec::deserialize(v).context("player")?;
    ensure!(!spec.steps.is_empty(), "player needs steps");
    for s in &spec.steps {
        match s {
            Step::Wait { s } | Step::Turn { s, .. } => ensure!((0.0..=600.0).contains(s), "player: s is 0 to 600"),
            Step::Walk { pace, .. } => ensure!((0.1..=1.0).contains(pace), "player: pace is 0.1 to 1"),
            Step::Drive { path, kmh } => ensure!(path.len() >= 2 && (1.0..=200.0).contains(kmh), "player: a drive needs two points and 1 to 200 km/h"),
            Step::Use {} | Step::Car {} | Step::Ticket {} | Step::View { .. } | Step::Cut { .. } => {}
            Step::Ride { stops } => ensure!((1..=10).contains(stops), "player: stops is 1 to 10"),
        }
    }
    if let Some(car) = &spec.car {
        super::clip_drive::model(car.model.as_deref())?;
    }
    Ok(Some(spec))
}

impl Spec {
    fn initial_view(&self) -> (bool, usize) {
        match self.steps.first() {
            Some(Step::View { third }) => (*third, 1),
            _ => (false, 0),
        }
    }
}

/// The most a calm driver brakes, m/s2, and the room left standing behind a car or a line, m.
const EASE_BRAKE: f64 = 1.8;
const STAND_M: f64 = 1.5;

/// The pilot's keys held back for what is `gap` metres ahead of the bumper at `speed` m/s.
fn hold_back(input: &mut StepInput, speed: f64, gap: f64) {
    let allowed = (2.0 * EASE_BRAKE * (gap - STAND_M).max(0.0)).sqrt();
    if speed > allowed - 0.5 {
        input.throttle = 0.0;
        input.keyboard_forward = false;
        input.brake = if gap <= STAND_M { 1.0 } else { ((speed - allowed + 0.5) / 2.5).clamp(0.05, 1.0) };
        input.handbrake = gap <= STAND_M && speed.abs() < 0.3;
    }
}

/// How far the path `ahead_m` on bends from the car's heading `yaw` (rad, positive left as
/// the yaw counts).
fn bend_ahead(path: &[[f64; 2]], from: [f64; 2], yaw: f64, ahead_m: f64) -> f64 {
    let Some(&far) = path.iter().find(|p| along_path(path, from, **p).is_some_and(|(a, _)| a >= ahead_m)) else { return 0.0 };
    let (dx, dz) = (far[0] - from[0], far[1] - from[1]);
    turned(yaw, dx.atan2(dz))
}

/// Where `at` lies from a car at `from` following `path`: (metres ahead along it, metres off it).
fn along_path(path: &[[f64; 2]], from: [f64; 2], at: [f64; 2]) -> Option<(f64, f64)> {
    let station = |p: [f64; 2]| {
        let (mut best, mut run) = ((f64::INFINITY, 0.0), 0.0);
        for (k, w) in path.windows(2).enumerate() {
            let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
            let len = dx.hypot(dz);
            if len > 1e-6 {
                // the first and last legs run on past their ends
                let lo = if k == 0 { f64::NEG_INFINITY } else { 0.0 };
                let hi = if k + 2 == path.len() { f64::INFINITY } else { 1.0 };
                let u = (((p[0] - w[0][0]) * dx + (p[1] - w[0][1]) * dz) / (len * len)).clamp(lo, hi);
                let off = (w[0][0] + u * dx - p[0]).hypot(w[0][1] + u * dz - p[1]);
                if off < best.0 {
                    best = (off, run + u * len);
                }
            }
            run += len;
        }
        best.0.is_finite().then_some(best)
    };
    let (mine, theirs) = (station(from)?, station(at)?);
    Some((theirs.1 - mine.1, theirs.0))
}

/// Compass heading (deg) to the player's yaw (forward = (sin yaw, cos yaw)).
fn yaw_of(compass_deg: f64) -> f64 {
    std::f64::consts::PI - compass_deg.to_radians()
}

fn turned(from: f64, to: f64) -> f64 {
    let d = to - from;
    d.sin().atan2(d.cos())
}

/// One step of a critically damped spring toward an error: the new rate.
fn spring(rate: f64, error: f64) -> f64 {
    (rate + (TURN_K * TURN_K * error - 2.0 * TURN_K * rate) * DT).clamp(-TURN_MAX, TURN_MAX)
}

pub(super) struct Foot {
    spec: Spec,
    cw: CollisionWorld,
    player: Player,
    visual: crate::agents::PlayerVisual,
    doors: crate::kit_doors::KitDoors,
    hands: Option<crate::house_interact::HouseInteraction>,
    subway: Option<crate::subway_life::SubwayLife>,
    access: crate::car_access::CarAccess,
    /// The traffic, people and moving solids the body meets, as play holds them.
    traffic: eo_player::traffic::TrafficBodies,
    people: eo_player::people_contact::PeopleBodies,
    solids: eo_player::moving_solids::MovingSolids,
    impacts: eo_player::impacts::Impacts,
    /// Resolve once after the camera and streamed handles settle. Both the
    /// written HUD and the next scripted press use this selection.
    selection: Selection,
    interaction: Interaction,
    bench: BenchSitStep,
    /// Walks that stood still and steps that could not be played.
    troubles: Vec<String>,
    /// On foot: the chase view instead of the eye.
    third: bool,
    /// (`ride`) The stops the car has made under this step, and whether it has left the last.
    ridden: (u32, bool),
    /// (`car`) F was pressed in this step.
    pressed: bool,
    /// The keys the last frame played.
    keys: StepInput,
    /// The room ahead of the car, m: to the car in front or to a red light's line.
    gap: Option<f64>,
    /// Each drive step's lane route, by the step's place.
    lanes: std::collections::HashMap<usize, super::clip_lane::LaneRoute>,
    /// The stop sign stood at and for how long.
    waited: (usize, f64),
    /// (`cut`) How far the rail clock has been put ahead.
    skip_s: f64,
    /// The clip's `rail_time_s` at this frame.
    pub(super) rail_s: Option<f64>,
    pilot: Option<DrivePilot>,
    view: CameraView,
    step: usize,
    /// Seconds spent in this step, and where the body was a moment ago in it.
    step_s: f64,
    mark: (f64, DVec3),
    goal: (f64, f64),
    rate: (f64, f64),
    pitch: f64,
    aspect: f64,
}

/// The traffic's lanes in the tiles round a drive's points.
fn lanes_round(source: &eo_sim::native::NativeSource, intent: &[[f64; 2]]) -> eo_sim::network::Network {
    let mut tiles: Vec<eo_sim::TileKey> = intent.windows(2).flat_map(|w| {
        let n = ((w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) / 100.0).ceil().max(1.0) as usize;
        (0..=n).flat_map(move |i| {
            let u = i as f64 / n as f64;
            source.resident_tiles(w[0][0] + (w[1][0] - w[0][0]) * u, w[0][1] + (w[1][1] - w[0][1]) * u, 120.0)
        })
    }).collect();
    tiles.sort();
    tiles.dedup();
    let mut net = source.new_network();
    eo_sim::native::add_tiles(&mut net, source, &tiles);
    net
}

impl Foot {
    pub(super) fn start(world: &World, args: &Args, spec: Spec, aspect: f64) -> Result<Self> {
        let (mut cw, _door) = crate::play::collision_world(world, 2, args.landmark_access)?;
        // (lockstep: tiles arrive in the same step every run; the late solids, poles among them,
        // stay in, as in play, and the clip waits for them each frame)
        cw.lockstep = true;
        let subway = if eo_landmarks::features::subway() {
            Some(crate::subway_life::SubwayLife::new(world, &mut cw).context("player: the station")?)
        } else {
            None
        };
        let mut hands = crate::house_interact::for_world(world.stucco_house_dynamic.clone());
        let mut doors = crate::kit_doors::KitDoors::default();
        doors.items = world.house_items.clone();
        if let Some(sh) = &world.stucco_house {
            doors.set_extra_boxes(sh.building, &sh.colliders);
            if hands.is_some() {
                doors.set_manual_only(sh.building, true);
            }
        }
        if !eo_render::kit::enterable_houses() {
            hands = None;
        }
        let visual = crate::agents::PlayerVisual::with_paint(&args.game);
        let street = world.street.as_ref().map(|s| s.world.clone());
        let mut foot = Self::new(spec, cw, &world.elevation, subway, hands, doors, visual, aspect);
        foot.take_lanes(&world.paths, street.as_ref(), world.structures.as_ref())?;
        Ok(foot)
    }

    /// Each drive step's points made the traffic's right-hand lane along them.
    fn take_lanes(&mut self, paths: &eo_data::DataPaths, street: Option<&std::sync::Arc<eo_street::StreetWorld>>, structures: Option<&std::sync::Arc<eo_structures::StructureWorld>>) -> Result<()> {
        let drives: Vec<(usize, Vec<[f64; 2]>)> = self.spec.steps.iter().enumerate().filter_map(|(k, s)| match s {
            Step::Drive { path, .. } => Some((k, path.clone())),
            _ => None,
        }).collect();
        if drives.is_empty() {
            return Ok(());
        }
        let levels = structures.map(|s| s.way_levels().clone()).unwrap_or_default();
        let source = crate::agents::street_traffic_source(paths, street, structures, levels)?;
        for (k, intent) in drives {
            let net = lanes_round(&source, &intent);
            let route = super::clip_lane::route(net, &intent).with_context(|| format!("player: step {k}"))?;
            if let Some(Step::Drive { path, .. }) = self.spec.steps.get_mut(k) {
                *path = route.path.clone();
            }
            self.lanes.insert(k, route);
        }
        Ok(())
    }

    /// The player put where the clip says, in a collision world already made.
    #[allow(clippy::too_many_arguments)]
    fn new(spec: Spec, mut cw: CollisionWorld, elevation: &eo_data::ElevationGrid, subway: Option<crate::subway_life::SubwayLife>, hands: Option<crate::house_interact::HouseInteraction>, doors: crate::kit_doors::KitDoors, visual: crate::agents::PlayerVisual, aspect: f64) -> Self {
        let y = spec.y.unwrap_or_else(|| elevation.ground(spec.at[0], spec.at[1]));
        let mut start = DVec3::new(spec.at[0], y, spec.at[1]);
        cw.load_blocking(start, pworld::LOAD_RADIUS_M);
        if spec.y.is_none() {
            start.y = cw.arrival_y(start.x, start.z);
        }
        // a finger over the floor: feet set exactly on it stick in it
        start.y += 0.05;
        let yaw = yaw_of(spec.heading);
        let mut player = Player::new(start, yaw);
        player.slides_past_people = true;
        // play's own camera settings: the close third-person camera, the weighted drive camera
        player.on_foot_cam.close_follow = true;
        player.head_bob_on = true;
        player.camera_feel = eo_player::camera::feel::FeelSwitches { on: true, no_shake: true };
        player.step_blend = crate::agents::PLAYER_INTERP.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(car) = &spec.car {
            let model = super::clip_drive::model(car.model.as_deref()).unwrap_or(VehicleModel::Sedan);
            let config = VehicleConfig { model, ..Default::default() };
            cw.load_blocking(DVec3::new(car.at[0], start.y, car.at[1]), 96.0);
            cw.step_physics(); // what was just loaded is met by the placing
            let at = player.free_car_spot(&cw, config, car.at[0], car.at[1], yaw_of(car.heading)).unwrap_or_else(|| DVec3::new(car.at[0], cw.surface_beside(start, car.at[0], car.at[1]), car.at[1]));
            player.spawn_config = config;
            let slot = player.spawn_vehicle_with_config(&mut cw, config, at, yaw_of(car.heading));
            if car.seated {
                player.enter_vehicle(slot);
                for _ in 0..60 {
                    player.fixed_step(&mut cw, &StepInput { handbrake: true, ..Default::default() });
                }
                if car.speed_kmh > 0.0 {
                    player.vehicles[slot].launch(&mut cw, car.speed_kmh / 3.6);
                }
            }
        }
        let pitch = -spec.pitch.to_radians();
        player.pitch = pitch;
        let view = CameraView { eye: start + DVec3::Y * f64::from(crate::bench::EYE_HEIGHT_M), forward: DVec3::new(yaw.sin(), 0.0, yaw.cos()), fov_deg: f64::from(eo_render::camera::GAME_FOV_Y_DEG), body_visible: false, roll: 0.0 };
        let (third, step) = spec.initial_view();
        Self { spec, cw, player, visual, doors, hands, subway, access: Default::default(), traffic: Default::default(), people: Default::default(), solids: Default::default(), impacts: Default::default(), selection: Default::default(), interaction: Default::default(), bench: Default::default(), troubles: vec![], third, skip_s: 0.0, gap: None, lanes: Default::default(), waited: (usize::MAX, 0.0), ridden: (0, false), pressed: false, keys: Default::default(), rail_s: None, pilot: None, view, step, step_s: 0.0, mark: (0.0, start), goal: (yaw, pitch), rate: (0.0, 0.0), pitch, aspect }
    }

    /// The body held at its start while the houses round it open (a seated one stays seated).
    fn stand_at(&mut self, at: DVec3) {
        if self.player.mode == Mode::OnFoot {
            self.player.character.teleport_feet(at);
        }
    }

    /// Before the first frame: the house the body stands in opened and its floor solid, the
    /// body stood on it, the camera at rest behind or in it.
    pub(super) fn settle(&mut self, io: &mut Io, timeout_s: f64) -> Result<()> {
        // the streets' parked cars stand down where the player's car is put
        for car in &self.player.vehicles {
            let p = car.datum(&self.cw);
            io.props.stand_down(p.x, p.z, car.yaw(&self.cw), car.spec.length, car.spec.width);
        }
        self.settle_frames(timeout_s.min(180.0), |foot, at| {
            let cam = foot.camera(io.args.far);
            foot.before_pump(io, &cam);
            // play's own doors open the house; until its kit city is in there is none to open
            if let Some(kit) = io.models.kit.as_ref() {
                foot.doors.update(DT, at, &mut foot.cw, kit);
            }
            io.models.pump(io.ctx, io.renderer, io.world, &cam)?;
            foot.after_pump(io);
            io.renderer.update(&io.ctx.queue, &cam);
            eo_render::pace::submit_tick(&io.ctx.device, &io.ctx.queue);
            let _ = io.ctx.device.poll(eo_render::wgpu::PollType::Poll);
            std::thread::sleep(std::time::Duration::from_millis(2));
            Ok(io.models.kit.is_some() && io.models.furniture_in().is_none_or(|there| there))
        })?;
        for _ in 0..120 {
            self.frame_camera(io.world);
        }
        Ok(())
    }

    /// The wait itself, a frame of loading at a time (`frame`: false until what it loads is
    /// in), with the body held: done when the floor under the start is solid and the doors
    /// rest, then the body is let onto it. Refuses, saying what never came.
    fn settle_frames(&mut self, timeout_s: f64, mut frame: impl FnMut(&mut Self, DVec3) -> Result<bool>) -> Result<()> {
        let at = DVec3::new(self.spec.at[0], self.player.position(&self.cw).y + 0.05, self.spec.at[1]);
        // on foot over the ground: a house's floor, a deck
        let raised = self.player.mode == Mode::OnFoot && at.y > self.ground_at(at) + 0.6;
        let end = std::time::Instant::now() + std::time::Duration::from_secs_f64(timeout_s);
        let mut at_rest = 0;
        while at_rest < 30 {
            self.stand_at(at);
            let loaded = frame(self, at)?;
            let moving = self.doors.moving() || self.hands.as_ref().is_some_and(|h| h.parts_moving());
            let floor = !raised || self.doors.floor_ready;
            at_rest = if loaded && floor && !moving { at_rest + 1 } else { 0 };
            if std::time::Instant::now() > end {
                ensure!(floor, "player: the floor under {at:?} never came in {timeout_s:.0} s (houses open: {}, kit loaded: {loaded})", self.doors.open_entries().len());
                eprintln!("player: the start not at rest after {timeout_s:.0} s (houses open: {}, loaded: {loaded}, a door moving: {moving})", self.doors.open_entries().len());
                break;
            }
        }
        self.stand_at(at);
        for _ in 0..30 {
            self.player.fixed_step(&mut self.cw, &StepInput { handbrake: true, ..Default::default() });
        }
        let feet = self.player.position(&self.cw);
        ensure!((feet.y - at.y).abs() < 1.0, "player: nothing to stand on at {at:?} (fell to {:.2}; houses open: {})", feet.y, self.doors.open_entries().len());
        Ok(())
    }

    fn ground_at(&self, at: DVec3) -> f64 {
        self.cw.ground.ground_y(at.x, at.z)
    }

    /// One frame of play, in the order play takes it: the doors and hands, the station, the
    /// bodies met, the body or the car, the camera and the prompt. `io` is the game's; a test
    /// has none and opens its houses itself (`houses`).
    pub(super) fn step(&mut self, mut io: Option<&mut Io>, world: Option<&World>, houses: Option<&mut dyn FnMut(&mut crate::kit_doors::KitDoors, DVec3, &mut CollisionWorld)>, rail: Option<&crate::trains::Network>) {
        self.cw.ensure_step_tiles(self.player.position(&self.cw));
        self.gap = None;
        if let Some(io) = io.as_deref() {
            self.look_ahead(io);
        }
        let mut input = self.input();
        let pressed = input.interact || input.vehicle_toggle;
        let action = self.interaction.input(pressed, pressed, DT, HOLD_SECONDS)
            .filter(|t| !input.vehicle_toggle || matches!(t, Target::Mount(_) | Target::Ride));
        input.interact = action == Some(Target::Lift);
        input.vehicle_toggle = match action {
            Some(Target::Ride) => self.player.mode != Mode::OnFoot || self.access.is_active(),
            Some(Target::Mount(mount)) if self.player.mode == Mode::OnFoot => {
                self.player.mount_target = Some(mount);
                true
            }
            Some(Target::Part(i, k)) if self.player.mode == Mode::OnFoot => {
                self.player.mount_target = Some(eo_player::player::MountTarget::Car(i));
                self.access.selected_part = Some((i, k));
                true
            }
            _ => false,
        };
        let feet = self.player.position(&self.cw);
        if self.player.mode == Mode::OnFoot {
            if let Some(io) = io.as_deref_mut() {
                if let Some(kit) = io.models.kit.as_ref() {
                    self.doors.update(DT, feet, &mut self.cw, kit);
                    for e in self.doors.take_shops() {
                        io.agents.open_shop(&e);
                    }
                }
            } else if let Some(open) = houses {
                open(&mut self.doors, feet, &mut self.cw);
            }
        }
        if let Some(hi) = &mut self.hands {
            if let Some(Target::House(target)) = action && self.player.mode == Mode::OnFoot {
                hi.trigger(target, &mut self.player, Some(&mut self.doors), &mut self.cw);
            }
            hi.step(DT, &mut self.player, input.move_y > 0.1, Some(&self.doors), &mut self.cw);
            self.doors.set_exit_moves(hi.exit_moves());
        }
        if let Some(subway) = &mut self.subway {
            let on_foot = self.player.mode == Mode::OnFoot && !self.access.is_active();
            subway.set_walkers(io.as_deref().and_then(|io| io.agents.daily_walkers()));
            let standing = on_foot && self.player.lift.is_none() && subway.bench_sit_phase() == BenchSitPhase::Standing;
            let done = subway.step(DT, feet, standing, standing && action == Some(Target::Transit), &mut self.cw);
            self.bench = subway.step_bench_sit(DT, BenchSitInput {
                feet,
                look_yaw: self.player.yaw,
                facing_yaw: self.player.facing_yaw,
                interact: action == Some(Target::Bench),
                eligible: on_foot && self.player.lift.is_none() && !self.player.in_lift_cab(&self.cw)
                    && !self.player.is_swimming(&self.cw),
            });
            self.visual.set_bench_sit(self.bench.visual_pose, self.bench.camera_drop_m);
            if let Some(yaw) = self.bench.look_yaw_override { self.player.yaw = yaw; }
            if let Some(yaw) = self.bench.facing_yaw_override { self.player.facing_yaw = yaw; }
            if let Some(at) = self.bench.feet_override {
                self.player.character.teleport_feet(at);
                self.player.ground_speed = 0.0;
            }
            if let Some(io) = io.as_deref_mut() {
                for (at, verts) in done.door_writes {
                    io.renderer.write_vertices(&io.ctx.queue, at, &verts);
                }
            }
        }
        if self.bench.controls_locked || self.doors.swinging() || self.hands.as_ref().is_some_and(|h| h.is_seated()) {
            (input.move_x, input.move_y) = (0.0, 0.0);
        }
        // traffic, people, dogs and trains are solid to the body, as in play
        if let Some(io) = io.as_deref_mut() {
            let props = io.props.on.then_some(&*io.props);
            io.agents.sync_local_bodies(&mut self.traffic, &mut self.people, &self.player, &mut self.cw, true, true, true, props);
            let near = self.player.position(&self.cw);
            io.agents.sync_moving_solids(&mut self.solids, &mut self.cw, near, DT);
        }
        // (`--train-boarding`) the cars where this frame draws them; the body aboard goes along
        if eo_player::train_cab::on() {
            let near = self.player.position(&self.cw);
            let yaw = self.player.yaw;
            let cars = match io.as_deref_mut() {
                Some(io) => {
                    let (time, cars) = match self.rail_s {
                        Some(t) => (t + self.skip_s, io.agents.trains.as_ref().map_or_else(Vec::new, |n| n.cars_about(near, t + self.skip_s))),
                        None => io.agents.train_cars(near),
                    };
                    io.agents.rail_view_time = Some(time);
                    cars
                }
                None => rail.zip(self.rail_s).map_or_else(Vec::new, |(n, t)| n.cars_about(near, t + self.skip_s)),
            };
            // the car ridden is followed wherever it is (a `cut` moves it far down the line)
            let mut cars = cars;
            if let Some(id) = self.player.aboard.as_ref().map(|a| a.car.id)
                && !cars.iter().any(|c| c.id == id)
                && let Some(t) = self.rail_s
                && let Some(car) = io.as_deref().map_or(rail, |io| io.agents.trains.as_ref()).and_then(|n| n.car_by_id(id, t + self.skip_s))
            {
                cars.push(car);
            }
            self.player.set_train_cars(cars);
            // the look goes with the car through its curves
            let turned_by = self.player.yaw - yaw;
            self.goal.0 += turned_by;
            if let Some(io) = io.as_deref_mut() {
                io.agents.give_way_at = self.player.aboard.as_ref().map(|a| a.feet().as_vec3());
            }
        }
        self.keys = input;
        let lib = io.as_deref().and_then(|io| io.agents.lib.as_deref());
        let entry = io.as_deref().is_none_or(|io| io.args.vehicle_entry);
        let (access, visual) = (&mut self.access, &self.visual);
        self.impacts.advance(&mut self.player, &mut self.cw, input, DT, |player, cw, input, dt| {
            if self.bench.controls_locked { return; }
            if entry {
                access.advance_all(player, cw, lib, visual, input, dt);
            } else {
                player.advance(cw, &input, dt);
            }
        });
        if let Some(io) = io.as_deref_mut() {
            io.agents.publish_physical_poses(&self.cw, self.player.step_alpha());
            io.agents.publish_cyclists(&self.solids, &self.cw);
            io.agents.set_traffic_obstacle(&self.player, &self.cw); // (the crowd and the traffic meet them, as in play)
            let at = self.player.position(&self.cw);
            io.agents.drain_player_bumps(&mut self.cw, at);
        }
        self.cw.pump(self.player.position(&self.cw));
        self.step_s += DT;
        if let Some(world) = world {
            self.frame_camera(world);
        }
    }

    /// (`drive`) The room ahead: to the nearest car in the way (moving or standing) and to the
    /// line of a red light. A car overlapping the player's is a touch, and fails the take.
    fn look_ahead(&mut self, io: &Io) {
        let (Mode::Driving(i), Some(Step::Drive { path, .. })) = (self.player.mode, self.spec.steps.get(self.step)) else { return };
        let car = &self.player.vehicles[i];
        let me = car.datum(&self.cw);
        let yaw = car.yaw(&self.cw);
        let (len, wide) = (car.spec.length, car.spec.width);
        let own = eo_props::parking_rules::vehicle_footprint(len, wide, me.x, me.z, yaw, -0.05);
        let Some(lib) = io.agents.lib.as_deref() else { return };
        let mut room = f64::INFINITY;
        let moving = io.agents.snapshot();
        for a in moving.iter().chain(io.agents.parked.iter()) {
            if lib.models.get(a.model as usize).is_none_or(|m| m.class != eo_agents::CLASS_VEHICLE) {
                continue;
            }
            let at = [f64::from(a.pos[0]), f64::from(a.pos[2])];
            if (at[0] - me.x).hypot(at[1] - me.z) > 60.0 || (f64::from(a.pos[1]) - me.y).abs() > 4.0 {
                continue;
            }
            let q = glam::Quat::from_array(a.rot) * glam::Vec3::Z;
            let theirs = eo_props::parking_rules::vehicle_footprint(4.6, 1.85, at[0], at[1], f64::from(q.x).atan2(f64::from(q.z)), -0.1);
            if eo_props::parking_rules::quads_overlap(&own, &theirs) {
                self.troubles.push(format!("step {}: the car touched another at ({:.1}, {:.1})", self.step, at[0], at[1]));
            }
            if let Some((ahead, off)) = along_path(path, [me.x, me.z], at)
                && ahead > 0.0
                && off < wide * 0.5 + 1.1
            {
                room = room.min(ahead - len * 0.5 - 2.4);
            }
        }
        // the next light or stop sign of the lane
        let speed = car.forward_speed(&self.cw).max(0.0);
        if let Some(route) = self.lanes.get(&self.step)
            && let Some((at, _)) = along_path(&route.path, route.path[0], [me.x, me.z])
            && let Some(stop) = route.room(at, len, speed, io.agents.sim_time, &mut self.waited, DT)
        {
            room = room.min(stop.max(0.0) + STAND_M);
        }
        self.gap = room.is_finite().then_some(room);
    }

    /// The step's keys, moving on when a step is done.
    fn input(&mut self) -> StepInput {
        let mut input = StepInput::default();
        let feet = self.player.position(&self.cw);
        let driving = matches!(self.player.mode, Mode::Driving(_));
        let mut done = false;
        match self.spec.steps.get(self.step) {
            None => {
                if driving {
                    input.brake = 1.0;
                    input.handbrake = true;
                }
            }
            Some(Step::Wait { s }) => {
                done = self.step_s >= *s;
                input.handbrake = driving;
            }
            Some(Step::Turn { heading, pitch, s }) => {
                self.goal = (yaw_of(*heading), -pitch.to_radians());
                done = self.step_s >= *s;
                input.handbrake = driving;
            }
            Some(Step::Walk { to, pace, view, jog, pitch }) => {
                input.sprint = *jog;
                if let Some(pitch) = pitch {
                    self.goal.1 = -pitch.to_radians();
                }
                if let Some(view) = view {
                    self.third = matches!(view, View::Third);
                }
                let (dx, dz) = (to[0] - feet.x, to[1] - feet.z);
                let left = dx.hypot(dz);
                let mut boxed = false;
                if left > THERE_M {
                    // round people as a person goes: a look 3.5 m ahead (never past the point)
                    let way = glam::DVec2::new(dx, dz) / left;
                    let people = eo_player::people_contact::people_about(&self.cw, feet, 4.0);
                    let (bend, slow) = eo_player::people_contact::steer_round(way, &people, left.min(3.5));
                    // (a step aside only where the body fits: between a fare gate's cabinets it goes on
                    // straight, or it is pushed into one and held there)
                    boxed = bend != 0.0 && !room_ahead(&self.cw, feet, dx.atan2(dz) - bend);
                    let bend = if boxed { 0.0 } else { bend };
                    // (yaw counts x toward z backwards: a bend to the right is a smaller yaw)
                    self.goal = (dx.atan2(dz) - bend, self.goal.1);
                    let off = turned(self.player.yaw, self.goal.0);
                    input.move_y = pace * slow * off.cos().max(0.0).powi(2);
                }
                done = left <= THERE_M;
                // (a swinging door holds the body still, and so does turning round, or someone in the
                // only way through, for whom one waits a little: not stuck)
                if self.doors.swinging() || turned(self.player.yaw, self.goal.0).abs() > 1.0 || boxed && self.step_s < 20.0 {
                    self.mark = (self.step_s, feet);
                }
                if self.step_s - self.mark.0 > 1.5 {
                    let held = feet.distance(self.mark.1) < 0.1;
                    if held && matches!(self.spec.steps.get(self.step + 1), Some(Step::Car {})) && self.beside_car(feet) {
                        done = true; // the walk to the car ends at the car, wherever it was put
                    } else if held {
                        let trouble = format!("step {} stuck at ({:.2}, {:.2}, {:.2}), {left:.2} m short, held by {}", self.step, feet.x, feet.y, feet.z, self.cw.in_the_way(feet, DVec3::new(dx / left, 0.0, dz / left)));
                        eprintln!("player: {trouble}");
                        self.troubles.push(trouble);
                        done = true;
                    }
                    self.mark = (self.step_s, feet);
                }
            }
            Some(Step::Use {}) => {
                input.interact = true;
                done = true;
            }
            Some(Step::View { third }) => {
                self.third = *third;
                done = true;
            }
            Some(Step::Cut { ahead_s }) => {
                self.skip_s += *ahead_s;
                done = true;
            }
            Some(Step::Ticket {}) => {
                match &mut self.subway {
                    Some(subway) => subway.credit_clipper(2000, true),
                    None => self.troubles.push(format!("step {}: no station for a ticket", self.step)),
                }
                done = true;
            }
            Some(Step::Car {}) => {
                input.vehicle_toggle = !std::mem::replace(&mut self.pressed, true);
                done = self.step_s > 0.5 && !self.access.is_active();
            }
            Some(Step::Ride { stops }) => match &self.player.aboard {
                Some(a) => {
                    if a.car.speed.abs() > 0.5 {
                        self.ridden.1 = true;
                    } else if self.ridden.1 && a.car.open_side() != 0.0 {
                        self.ridden = (self.ridden.0 + 1, false);
                    }
                    done = self.ridden.0 >= *stops;
                    if self.step_s > 600.0 {
                        self.troubles.push(format!("step {}: no stop in ten minutes", self.step));
                        done = true;
                    }
                }
                None => {
                    self.troubles.push(format!("step {}: ride without being aboard", self.step));
                    done = true;
                }
            },
            Some(Step::Drive { path, kmh }) => {
                let pilot = self.pilot.get_or_insert_with(|| DrivePilot::new(path.clone(), kmh / 3.6));
                input = pilot.input(&self.player, &self.cw);
                if let (Mode::Driving(i), Some(gap)) = (self.player.mode, self.gap) {
                    hold_back(&mut input, self.player.vehicles[i].forward_speed(&self.cw), gap);
                }
                if let Mode::Driving(i) = self.player.mode {
                    let car = &self.player.vehicles[i];
                    let me = car.datum(&self.cw);
                    let turn = bend_ahead(path, [me.x, me.z], car.yaw(&self.cw), 28.0);
                    let want = if turn.abs() > 0.5 { turn.signum() * 0.32 } else { 0.0 };
                    let at = self.player.drive_cam.orbit_yaw;
                    self.player.drive_cam.orbit_yaw = at + (want - at) * (1.0 - (-2.0 * DT).exp());
                }
                let end = path[path.len() - 1];
                done = !driving || (end[0] - feet.x).hypot(end[1] - feet.z) < 6.0 || self.step_s > 600.0;
                if !driving {
                    self.troubles.push(format!("step {}: drive without a car", self.step));
                }
            }
        }
        if done {
            self.step += 1;
            self.step_s = 0.0;
            self.mark = (0.0, feet);
            self.pilot = None;
            self.ridden = (0, false);
            self.pressed = false;
        }
        // the look: the body's own yaw on foot; the car has its own camera
        if !matches!(self.player.mode, Mode::Driving(_)) && !self.access.is_active() {
            self.rate.0 = spring(self.rate.0, turned(self.player.yaw, self.goal.0));
            self.rate.1 = spring(self.rate.1, self.goal.1 - self.pitch);
            self.player.yaw += self.rate.0 * DT;
            self.pitch += self.rate.1 * DT;
            self.player.pitch = self.pitch;
        } else {
            self.goal = (self.player.yaw, 0.0);
            self.rate = (0.0, 0.0);
        }
        input
    }

    fn frame_camera(&mut self, world: &World) {
        let feet = self.player.position(&self.cw);
        let kit_room = self.doors.room_at(self.player.character.feet());
        let ceiling = self.subway.as_ref().and_then(|s| s.ceiling_y_at(feet));
        self.view = crate::play::player_view_ext(&mut self.player, &self.cw, world, !self.third, !self.third, ceiling, kit_room && !self.third, DT, self.aspect);
        if self.bench.camera_drop_m > 1e-4 {
            let drop = self.bench.camera_drop_m * if self.third { 0.72 } else { 1.0 };
            self.view.eye.y = (self.view.eye.y - drop).max(feet.y + if self.third { 0.65 } else { 0.55 });
            if !self.third { self.view.eye += self.bench.eye_seat_offset; }
        } else if let Some(hi) = &self.hands {
            let drop = hi.camera_drop_m();
            if drop > 1e-4 {
                self.view.eye.y = (self.view.eye.y - drop).max(feet.y + 0.55);
            }
        }
    }

    /// Play's camera for this frame.
    pub(super) fn contacts(&self) -> [bool; 2] {
        self.visual.foot_contacts()
    }

    /// (a clip's sound) the body and the world it walks, and this step's knocks given to it.
    pub(super) fn heard(&mut self, audio: &mut crate::audio::AudioRuntime) -> (&Player, &CollisionWorld) {
        audio.note_impacts(&self.impacts);
        audio.note_breaks(&self.cw.breakaway.take_events());
        (&self.player, &self.cw)
    }

    pub(super) fn camera(&self, far: f32) -> Camera {
        crate::play::to_camera(&self.view, self.aspect as f32, far)
    }

    /// The doors' and furniture's side of play, before the models' pump.
    pub(super) fn before_pump(&mut self, io: &mut Io, cam: &Camera) {
        let feet = self.player.position(&self.cw);
        crate::house_items::before_pump(io.models.items.as_mut(), self.hands.as_ref(), feet, cam.forward(), self.player.mode == Mode::OnFoot);
        io.models.set_open_doors(self.hands.as_ref(), Some(&self.doors));
    }

    pub(super) fn after_pump(&mut self, io: &mut Io) {
        crate::house_items::after_pump(io.models.items.as_mut(), self.hands.as_mut());
        if let Some(kit) = io.models.kit.as_ref() {
            self.doors.upload(kit, io.renderer, &io.ctx.queue);
        }
        if let Some(hi) = &mut self.hands {
            self.visual.house_action = hi.player_action_pose();
            hi.upload(io.renderer, &io.ctx.queue, io.models.stucco_house_light_base, io.models.shop_lights_generation);
        }
        self.visual.stair_treads = self.doors.stair_tread_frame(self.player.drawn_feet(), self.player.facing_yaw);
    }

    /// The body and the cars handed to the renderer.
    pub(super) fn draw(&mut self, agents: &mut crate::agents::AgentRuntime) {
        agents.fit_player_vehicles(&mut self.visual, &mut self.player, &mut self.cw);
        let boarding = self.access.boarding.as_ref().and_then(|entry| entry.frame(&self.player, &self.cw));
        agents.set_player_entry(&mut self.visual, &self.player, &self.cw, self.view.body_visible, DT, boarding.as_ref());
        agents.publish_damage(&self.cw.damage.book);
    }

    /// How far the lens focuses without a `focus_m`: the body seen, else what is ahead.
    pub(super) fn distance(&self, eye: DVec3) -> f64 {
        if self.view.body_visible {
            (self.player.drawn_feet() + DVec3::Y * 1.3).distance(eye)
        } else {
            let filter = eo_player::character::Character::filter();
            self.cw.sphere_cast(eye, self.view.forward, 60.0, 0.02, filter, None).map_or(60.0, |(hit, _)| hit.max(0.5))
        }
    }

    /// Where the player is, for the frame's record.
    pub(super) fn record(&self) -> Value {
        let feet = self.player.position(&self.cw);
        let mode = match self.player.mode {
            Mode::OnFoot => "foot",
            Mode::Driving(_) => "car",
            Mode::Cycling(_) => "bicycle",
            Mode::Boating(_) => "boat",
        };
        json!({ "feet": feet.to_array(), "step": self.step, "mode": mode, "body": self.view.body_visible, "prompt": self.selection.prompt, "aboard": self.player.aboard.is_some() })
    }

    pub(super) fn present(&mut self, camera: &Camera, key: &str) {
        let mut selection = self.resolve(camera);
        self.interaction.present(&mut selection, key, HOLD_SECONDS);
        self.selection = selection;
    }

    fn resolve(&self, camera: &Camera) -> Selection {
        let player = &self.player;
        if player.mode != Mode::OnFoot || self.access.is_active() {
            return Selection { target: Some(Target::Ride), ..Selection::default() };
        }
        if self.hands.as_ref().is_some_and(|h| h.is_seated()) {
            return Selection {
                target: Some(Target::House(crate::house_interact::InteractTarget::StandUp)),
                prompt: Some(("F".into(), "Stand up".into())),
                ..Selection::default()
            };
        }
        if self.bench.controls_locked {
            let mut selection = Selection::default();
            if self.subway.as_ref().is_some_and(|sl| sl.bench_sit_phase() == BenchSitPhase::Seated) {
                selection.target = Some(Target::Bench);
                selection.prompt = Some(("F".into(), "Stand up".into()));
            }
            return selection;
        }
        let mut focus = Focus::new(camera, player, &self.cw);
        if let Some(prompt) = focus.lifts(player) {
            return Selection { target: Some(Target::Lift), prompt: Some(prompt), ..Selection::default() };
        }
        if let Some(prompt) = self.subway.as_ref().and_then(|s| focus.transit(s)) {
            return Selection { prompt: Some(prompt), ..Selection::default() };
        }
        focus.mounts(player, &self.access, |_| true);
        if let Some(hands) = &self.hands {
            hands.offer(player.position(&self.cw), &mut focus);
        }
        focus.finish()
    }

    pub(super) fn first_person(&self) -> bool {
        !self.third
    }

    pub(super) fn selection(&self) -> &Selection {
        &self.selection
    }

    /// Where the HUD stands: (x, z), heading (compass rad) and the car's speed (km/h).
    pub(super) fn hud(&self) -> ([f64; 2], f64, Option<f64>) {
        let p = self.player.position(&self.cw);
        let kmh = match self.player.mode {
            Mode::Driving(i) => Some(self.player.vehicles[i].forward_speed(&self.cw).abs() * 3.6),
            _ => None,
        };
        // (the compass turns with the picture: in a car the body's own look stands still)
        ([p.x, p.z], f64::from(self.camera(1000.0).yaw), kmh)
    }

    /// The rail car the body is in, and where it takes it to be.
    pub(super) fn rides(&self) -> Option<(u64, DVec3)> {
        self.player.aboard.as_ref().map(|a| (a.car.id, a.car.origin))
    }

    /// The first walk that stood still or step that could not be played.
    pub(super) fn trouble(&self) -> Option<&str> {
        self.troubles.first().map(String::as_str)
    }

    /// Every step the clip asked for is done.
    /// A car of the player's stands within an arm's length of the body.
    fn beside_car(&self, feet: DVec3) -> bool {
        self.player.vehicles.iter().any(|c| {
            let p = c.datum(&self.cw);
            (p.x - feet.x).hypot(p.z - feet.z) < 2.6 && (p.y - feet.y).abs() < 1.5
        })
    }

    pub(super) fn finished(&self) -> Result<()> {
        if self.step < self.spec.steps.len() {
            return Err(anyhow!("player: the clip ended in step {} of {}", self.step, self.spec.steps.len()));
        }
        Ok(())
    }
}

/// Is there a clear metre for a body at `feet` that goes at `yaw`: nothing solid at its hips or
/// its chest, people aside.
fn room_ahead(cw: &CollisionWorld, feet: DVec3, yaw: f64) -> bool {
    use eo_player::world::layer;
    let way = DVec3::new(yaw.sin(), 0.0, yaw.cos());
    [0.6, 1.1].into_iter().all(|h| cw.sphere_cast(feet + DVec3::Y * h, way, 1.0, 0.24, layer::WORLD | layer::STREET | layer::VEHICLE, None).is_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_player_reads_its_steps_and_refuses_what_it_cannot_play() {
        let c = json!({"player": {"at": [1, 2], "heading": 90, "steps": [
            {"do": "wait", "s": 1}, {"do": "turn", "heading": 180, "s": 2}, {"do": "walk", "to": [3, 4]}, {"do": "use"}, {"do": "car"},
            {"do": "drive", "path": [[0, 0], [10, 0]]}]}});
        assert_eq!(parse(&c).unwrap().unwrap().steps.len(), 6);
        assert!(parse(&json!({})).unwrap().is_none());
        for bad in [json!([]), json!([{"do": "fly"}]), json!([{"do": "walk", "to": [0, 0], "pace": 3}])] {
            assert!(parse(&json!({"player": {"at": [0, 0], "heading": 0, "steps": bad}})).is_err());
        }
    }

    #[test]
    fn initial_view_does_not_delay_the_walk_or_skip_later_view_changes() {
        let mut c = json!({"player": {"at": [1, 2], "heading": 90, "steps": [
            {"do":"view","third":true}, {"do":"wait","s":1}, {"do":"view","third":false}]}});
        let spec = parse(&c).unwrap().unwrap();
        assert_eq!(spec.initial_view(), (true, 1));
        c["player"]["steps"].as_array_mut().unwrap().remove(0);
        assert_eq!(parse(&c).unwrap().unwrap().initial_view(), (false, 0));
    }

    #[test]
    fn f4_the_driver_stops_short_of_what_is_ahead() {
        let path = [[0.0, 0.0], [100.0, 0.0]];
        let (ahead, off) = along_path(&path, [10.0, 0.5], [40.0, -1.0]).unwrap();
        assert!((ahead - 30.0).abs() < 1e-9 && (off - 1.0).abs() < 1e-9);
        assert!(along_path(&path, [10.0, 0.0], [2.0, 0.0]).unwrap().0 < 0.0, "behind");
        // a car that obeys the held-back keys comes to rest short of a wall 40 m on
        let (mut x, mut v) = (0.0_f64, 12.5_f64);
        for _ in 0..1200 {
            let mut input = StepInput { throttle: 0.6, ..Default::default() };
            hold_back(&mut input, v, 40.0 - x);
            v = (v + (input.throttle * 3.0 - input.brake * 8.0) * DT).max(0.0);
            x += v * DT;
        }
        assert!(x < 40.0 - 0.3 && x > 34.0 && v < 0.3, "at {x:.1} m, {v:.2} m/s");
    }

    #[test]
    fn the_look_turns_the_short_way_and_settles_without_passing() {
        assert!((turned(3.0, -3.0) - 0.283).abs() < 0.01);
        let (mut at, mut rate, goal) = (0.0_f64, 0.0_f64, 1.5_f64);
        for _ in 0..240 {
            rate = spring(rate, turned(at, goal));
            at += rate * DT;
            assert!(at <= goal + 1e-3, "passed the goal: {at}");
        }
        assert!((at - goal).abs() < 0.01, "not there after 4 s: {at}");
    }

    /// The city as a walk needs it, without the renderer: the kit's buildings and the streets.
    pub(super) struct Cpu {
        pub paths: eo_data::DataPaths,
        pub city: std::sync::Arc<eo_data::City>,
        pub elevation: eo_data::ElevationGrid,
        pub kc: std::sync::Arc<eo_kit::city::KitCity>,
        pub sw: std::sync::Arc<eo_street::StreetWorld>,
    }

    /// The play look's houses, the walk-in home asked for.
    pub(super) fn play_houses() {
        eo_kit::archetypes::stucco_row::set_variety(false);
        eo_kit::archetypes::stucco_row::set_storey_heights(true);
        eo_kit::elevation::set_real_doors(true);
        eo_street::grounding::set_front_walk_floor(true);
        eo_street::grounding::set_front_yards(true);
        eo_kit::pipeline::set_row_front_floor(true);
        eo_render::enterable::set_house_plans(true);
        eo_render::enterable::set_house_interior_detail(true);
        eo_kit::house_plans::set_doelger_blueprint(true);
        eo_render::kit::set_enterable_houses(true);
        eo_kit::house_plans::set_asked_plan(Some(HOME));
    }

    pub(super) const HOME: &str = "walk-in-stucco-home";

    impl Cpu {
        pub(super) fn load() -> Cpu {
            use std::sync::Arc;
            play_houses();
            let paths = eo_data::DataPaths::discover().unwrap();
            let city = Arc::new(eo_data::City::load(&paths).unwrap());
            let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
            let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
            let kc = Arc::new(eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions()));
            let o = eo_street::StreetOptions::load().unwrap();
            let lift = o.open_ground_lift;
            let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
            let sw = Arc::new(eo_street::StreetWorld::build(o, eo_street::StreetCity::load().unwrap(), eo_street::Terrain { grid: Arc::new(elevation.clone()), carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
            Cpu { paths, city, elevation, kc, sw }
        }
    }

    /// Where the walk-in home stands near downtown: `-- --ignored --nocapture f4_scan_homes`.
    #[test]
    #[ignore = "a survey, run by hand"]
    fn f4_scan_homes() {
        let cpu = Cpu::load();
        let near = |b: usize| {
            let p = &cpu.kc.records[b].polygon;
            let n = p.len().max(1) as f64;
            let c = p.iter().fold([0.0, 0.0], |a, q| [a[0] + q.x / n, a[1] + q.z / n]);
            ((c[0] - 900.0).hypot(c[1] + 1550.0), c)
        };
        let mut list: Vec<(f64, usize, [f64; 2])> = (0..cpu.kc.records.len())
            .filter(|&b| !cpu.kc.excluded.contains(&b) && (90.0..220.0).contains(&cpu.kc.records[b].footprint_area))
            .map(|b| (near(b).0, b, near(b).1))
            .filter(|h| h.0 < 4500.0)
            .collect();
        list.sort_by(|a, b| a.0.total_cmp(&b.0));
        eprintln!("{} footprints within 4.5 km", list.len());
        let began = std::time::Instant::now();
        let found = std::sync::Mutex::new(vec![]);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= list.len() || began.elapsed().as_secs() > 25 || found.lock().unwrap().len() >= 40 {
                        break;
                    }
                    let (far, b, _) = list[i];
                    let Some(e) = eo_render::enterable::kit_entry(&cpu.kc, &cpu.sw, b as u32) else { continue };
                    if e.interior.template.is_some_and(|t| t.starts_with(HOME)) {
                        let d = &e.door;
                        let out = d.basis.n;
                        let compass = out[0].atan2(-out[1]).to_degrees().rem_euclid(360.0);
                        found.lock().unwrap().push((far, cpu.kc.records[b].id.clone(), e.mouth, compass, e.floor, e.sill));
                    }
                });
            }
        });
        let mut found = found.into_inner().unwrap();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        eprintln!("looked at {} in {} s", next.load(std::sync::atomic::Ordering::Relaxed), began.elapsed().as_secs());
        for f in found.iter().take(40) {
            eprintln!("{:6.0} m {} mouth ({:.1}, {:.1}) front {:.0} deg floor {:.2} sill {:.2}", f.0, f.1, f.2[0], f.2[1], f.3, f.4, f.5);
        }
    }

    /// Every `player` clip of the files in `F4_CLIPS` (`:` between them) played with the real
    /// body and collision, no renderer: `-- --ignored f4_walk`. Fails on a stuck walk or a
    /// step the clip ended before. Not in it: traffic, parked cars, poles, and people but for
    /// those `F4_PEOPLE` names.
    #[test]
    #[ignore = "walks the files in F4_CLIPS"]
    fn f4_walk() {
        use eo_player::world::{BuildingSet, GroundProvider};
        use std::sync::Arc;
        let files = std::env::var("F4_CLIPS").expect("F4_CLIPS");
        eo_net::game::set_subway(true); // (with the stairwells open in the street)
        eo_landmarks::features::set_ferry_architecture(true);
        eo_landmarks::features::set_ferry_interior(true);
        eo_player::train_cab::accepts("--train-boarding");
        let cpu = Cpu::load();
        let lift = eo_assets::placement::PlacementConstants::load().unwrap().construction_lift_m;
        let mut materials = eo_render::authored::MaterialTable::new();
        let items = crate::house_items::HouseItems::load(&cpu.paths.repo_root, eo_kit::house_plans::all(), Some(HOME), &mut materials).map(Arc::new);
        // the trains as the game loads them, where a clip has a rail clock
        crate::subway_life::init_capture_layout(&cpu.elevation);
        let mut lib = eo_agents::library::Library::default();
        let rail = eo_player::train_cab::on().then(|| crate::trains::Network::load(&mut lib, &cpu.paths.repo_root, None, eo_agents::feed::Ground::Street(cpu.sw.clone())).unwrap());
        let claims = eo_landmarks::set::claimed_records_with(eo_landmarks::set::Options::default());
        let drawn = {
            let ca = eo_data::standards::CaStandards::load(&cpu.paths).unwrap();
            let opts = eo_landmarks::set::Options { access: true, ..Default::default() };
            let mut set = eo_landmarks::LandmarkSet::build_with(&cpu.paths.repo_root, &|x: f64, z: f64| cpu.elevation.sample(x, z), &ca, opts).unwrap();
            let (sw, walk) = (&cpu.sw, cpu.sw.o.footway_lift);
            let _ = set.add_ferry_building_stitched(&|x, z| sw.ground(x, z) + walk, &|x, z| sw.paved_hard_at(x, z), &|x0, z0, x1, z1| sw.sidewalk_clip_segments_in_bbox(x0, z0, x1, z1), &|x, z| sw.carpet_y(x, z));
            set
        };
        // the landmarks' own floors and paving, as play takes them (the hall, the arcade, the quays)
        let paving = crate::agents::footway_decks(&drawn.structures);
        // every drawn face of the landmarks, and whose: a body that goes through one is walking
        // through a thing the camera sees, solid or not
        let faces: Vec<(String, [[f64; 3]; 3])> = {
            let of = |name: &str, m: &eo_landmarks::geometry::Frozen| -> Vec<(String, [[f64; 3]; 3])> {
                m.indices.chunks_exact(3).map(|t| (name.to_string(), [0, 1, 2].map(|c| { let i = t[c] as usize * 3; [0, 1, 2].map(|k| f64::from(m.positions[i + k])) }))).collect()
            };
            drawn.structures.iter().flat_map(|s| of(&s.name, &s.mesh)).collect()
        };
        // (upright faces between the knee and the chest, within a hand of the body's middle)
        let through = |feet: DVec3| {
            let mut out = std::collections::BTreeSet::<String>::new();
            for (name, t) in &faces {
                let crosses = |k: usize, lo: f64, hi: f64| t.iter().any(|v| v[k] > lo) && t.iter().any(|v| v[k] < hi);
                if crosses(0, feet.x - 0.1, feet.x + 0.1) && crosses(2, feet.z - 0.1, feet.z + 0.1) && crosses(1, feet.y + 0.5, feet.y + 1.3) {
                    let (u, v) = (DVec3::from_array(t[1]) - DVec3::from_array(t[0]), DVec3::from_array(t[2]) - DVec3::from_array(t[0]));
                    let n = u.cross(v).normalize_or_zero();
                    if n.y.abs() < 0.5 && (feet + DVec3::Y - DVec3::from_array(t[0])).dot(n).abs() < 0.1 {
                        out.insert(name.clone());
                    }
                }
            }
            out
        };
        // (`F4_MAP="x0,z0,x1,z1,floor"`) the landmarks' faces at a body's height over a floor, a
        // quarter of a metre a letter, north up: where there is room to walk
        if let Ok(m) = std::env::var("F4_MAP") {
            let v: Vec<f64> = m.split(',').map(|x| x.parse().unwrap()).collect();
            let (nx, nz) = (((v[2] - v[0]) * 4.0) as usize, ((v[3] - v[1]) * 4.0) as usize);
            let mut map = vec![vec!['.'; nx]; nz];
            for (_, t) in &faces {
                let [a, b, c] = t.map(DVec3::from_array);
                let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
                if hi.y < v[4] + 0.4 || lo.y > v[4] + 1.7 || hi.x < v[0] || lo.x > v[2] || hi.z < v[1] || lo.z > v[3] {
                    continue;
                }
                let n = ((hi - lo).length() / 0.1).ceil().max(1.0) as usize;
                for i in 0..=n {
                    for j in 0..=n - i {
                        let p = a + (b - a) * (i as f64 / n as f64) + (c - a) * (j as f64 / n as f64);
                        let (x, z) = (((p.x - v[0]) * 4.0).floor(), ((p.z - v[1]) * 4.0).floor());
                        if p.y > v[4] + 0.4 && p.y < v[4] + 1.7 && x >= 0.0 && z >= 0.0 && (x as usize) < nx && (z as usize) < nz {
                            map[z as usize][x as usize] = '#';
                        }
                    }
                }
            }
            for (i, row) in map.iter().enumerate() {
                eprintln!("MAP {:8.2} {}", v[1] + i as f64 * 0.25, row.iter().collect::<String>());
            }
        }
        // (`F4_FACES="x,z,reach,y0,y1"`) the landmarks' faces about a point between two heights:
        // what holds a body there, by name
        if let Ok(q) = std::env::var("F4_FACES") {
            let v: Vec<f64> = q.split(',').map(|x| x.parse().unwrap()).collect();
            for (name, t) in &faces {
                let [a, b, c] = t.map(DVec3::from_array);
                let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
                if lo.x < v[0] + v[2] && hi.x > v[0] - v[2] && lo.z < v[1] + v[2] && hi.z > v[1] - v[2] && lo.y < v[4] && hi.y > v[3] {
                    let n = (b - a).cross(c - a).normalize_or_zero();
                    eprintln!("FACE {name} facing ({:.2}, {:.2}, {:.2}): {a:.2} {b:.2} {c:.2}", n.x, n.y, n.z);
                }
            }
        }
        let walls = Arc::new(crate::solids::landmark_solids(&drawn, &Default::default()));
        let mut troubles = vec![];
        // (`F4_PEOPLE="x,z;x,z"`) people who stand there, whom the walk goes round
        let stand: Vec<glam::DVec2> = std::env::var("F4_PEOPLE").map_or_else(|_| vec![], |p| {
            p.split(';').map(|q| { let (x, z) = q.split_once(',').unwrap(); glam::DVec2::new(x.parse().unwrap(), z.parse().unwrap()) }).collect()
        });
        for f in &eo_landmarks::subway_deck::build(eo_landmarks::subway::station(crate::station::STATION).unwrap(), eo_landmarks::subway::dimensions().unwrap(), &|x, z| cpu.elevation.sample(x, z).unwrap_or(0.0)).map(|b| crate::subway_life::build_roster_from_station(&b, eo_landmarks::subway::dimensions().unwrap())).unwrap().concourse.fare_lines {
            eprintln!("tvms {}: {:?}", f.id, f.tvms.iter().map(|t| (t.center, t.front_dir)).collect::<Vec<_>>());
        }
        for file in files.split(':') {
            let clips: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
            // (`F4_FPS=12,30`) each clip once a rate, writing every 60/fps-th frame as the lab does:
            // the same take must end in the same place
            let rates: Vec<Option<f64>> = std::env::var("F4_FPS").map_or_else(|_| vec![None], |r| r.split(',').map(|x| x.parse().ok()).collect());
            let mut ends: std::collections::HashMap<String, DVec3> = Default::default();
            for (clip, rate) in clips.iter().flat_map(|c| rates.iter().map(move |r| (c, *r))) {
                let every = (60.0 / rate.unwrap_or(60.0)).round() as usize;
                let Some(spec) = parse(clip).unwrap() else { continue };
                let mut decks = eo_net::game::landmark_decks(&cpu.elevation);
                decks.parts.push(eo_player::world::DeckPart { name: "landmark paving".into(), walk: paving.iter().map(|t| t.map(|p| p.map(f64::from))).collect(), ..Default::default() });
                // the landmarks' own walls for their footprints, and the kit's houses, as play has them
                let mut buildings = BuildingSet::from_city(&cpu.city, lift).with_separate_prisms(true);
                crate::solids::drop_claimed_prisms(&cpu.city, &claims, &walls, &mut buildings);
                let claimed = cpu.city.buildings.iter().enumerate().filter(|(_, b)| claims.contains(b.id.trim_start_matches("sf-building-"))).map(|(i, _)| i).collect();
                let city = Arc::new(std::sync::OnceLock::from(cpu.kc.clone()));
                let kit = crate::solids::KitSolids::new(city, cpu.sw.clone(), Arc::new(claimed), eo_player::solids::kit_prisms(), eo_player::solids::kit_part_colliders());
                let buildings = buildings.with_solids(vec![walls.clone(), Arc::new(kit)]);
                let buildings = Arc::new(buildings.with_decks(decks));
                let ground: Arc<dyn GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(cpu.sw.clone(), None));
                let mut cw = CollisionWorld::new(ground, buildings, 2);
                cw.lockstep = true;
                cw.buildings.late_gate.store(false, std::sync::atomic::Ordering::Relaxed);
                let subway = {
                    let built = eo_landmarks::subway_deck::build(
                        eo_landmarks::subway::station(crate::station::STATION).unwrap(),
                        eo_landmarks::subway::dimensions().unwrap(),
                        &|x, z| cpu.elevation.sample(x, z).unwrap_or(0.0),
                    )
                    .unwrap();
                    let roster = crate::subway_life::build_roster_from_station(&built, eo_landmarks::subway::dimensions().unwrap());
                    crate::subway_life::SubwayLife::from_parts(roster, Vec::new(), &mut cw)
                };
                let mut doors = crate::kit_doors::KitDoors::default();
                doors.items = items.clone();
                let hands = crate::house_interact::for_world(None);
                let visual = crate::agents::PlayerVisual::with_paint(&Default::default());
                let (ax, az) = (spec.at[0], spec.at[1]);
                let round: Vec<u32> = (0..cpu.kc.records.len() as u32)
                    .filter(|&b| !claims.contains(cpu.city.buildings[b as usize].id.trim_start_matches("sf-building-"))) // (as `KitSet::houses_in`)
                    .filter(|&b| cpu.kc.records[b as usize].polygon.first().is_some_and(|p| (p.x - ax).hypot(p.z - az) < 250.0))
                    .collect();
                let mut foot = Foot::new(spec, cw, &cpu.elevation, Some(subway), hands, doors, visual, 2.39);
                if let Err(e) = foot.take_lanes(&cpu.paths, Some(&cpu.sw), None) {
                    troubles.push(format!("{}: {e:#}", clip["name"].as_str().unwrap()));
                    continue;
                }
                for (k, r) in &foot.lanes {
                    eprintln!("lane step {k}: {} points from {:.1?} to {:.1?}, lines {:.1?}", r.path.len(), r.path[0], r.path[r.path.len() - 1], r.lines);
                }
                let mut open = |doors: &mut crate::kit_doors::KitDoors, feet: DVec3, cw: &mut CollisionWorld| doors.update_round(DT, feet, cw, &cpu.kc, &cpu.sw, &round);
                // as the lab loads: the kit city is not there at first, then the doors plan and
                // open the houses a frame at a time; the clip's own wait holds the body meanwhile
                let mut frames = 0;
                let waited = foot.settle_frames(180.0, |foot, at| {
                    frames += 1;
                    if frames > 40 {
                        open(&mut foot.doors, at, &mut foot.cw);
                    }
                    Ok(frames > 40)
                });
                if let Err(e) = waited {
                    troubles.push(format!("{}: {e}", clip["name"].as_str().unwrap()));
                    continue;
                }
                eprintln!("{}: settled in {frames} frames", clip["name"].as_str().unwrap());
                let seconds = clip["seconds"].as_f64().unwrap();
                let name = clip["name"].as_str().unwrap();
                let began = std::time::Instant::now();
                let mut step = 0;
                let mut met: Vec<(DVec3, std::collections::BTreeSet<String>)> = vec![];
                let mut looked = DVec3::ZERO;
                // a third of a second of the player's back gone from the picture (a pole passed takes less)
                const IN_HEAD_FRAMES: usize = 20;
                let mut in_head = 0;
                let mut in_wall = 0;
                for i in 0..(seconds * 60.0) as usize {
                    foot.rail_s = clip["rail_time_s"].as_f64().map(|t| t + i as f64 / 60.0);
                    if !stand.is_empty() {
                        let feet = foot.player.position(&foot.cw);
                        let people = stand.iter().zip(1..).map(|(p, id)| {
                            let at = [p.x as f32, feet.y as f32, p.y as f32];
                            eo_player::people_contact::WalkerTarget { id, model: 1, feet: at, drawn: at, scale: 1.0, heading: 0.0, phase: 0.0, stride_m: 1.2, speed: 0.0 }
                        });
                        eo_player::people_contact::WalkingBodies::sync_with_focus(&mut foot.cw, people, Some(feet));
                    }
                    foot.step(None, None, Some(&mut open), rail.as_ref());
                    if rate.is_some() && i % every == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(2)); // a frame being written
                    }
                    let f = foot.player.position(&foot.cw);
                    // the view as the clip draws it
                    let ceiling = foot.subway.as_ref().and_then(|s| s.ceiling_y_at(f));
                    let kit_room = foot.doors.room_at(foot.player.character.feet());
                    foot.view = crate::play::walk_view(&mut foot.player, &foot.cw, kit_room && !foot.third, !foot.third, ceiling, None, DT, foot.aspect);
                    foot.present(&foot.camera(1000.0), eo_ui::settings::PlayerSettings::default().interaction_key());
                    let on_foot = matches!(foot.player.mode, Mode::OnFoot);
                    // (0: the walk's camera; a home, a train and the way through their doors are seen by the body's own eye)
                    let own_eye = foot.player.view_blend.unwrap_or(0.0);
                    // (from behind the body the lens may look past a post: the rig's own rays keep it out of
                    // walls there. Close in, with no body drawn, nothing solid belongs before the head)
                    if on_foot && (own_eye > 0.0 || !foot.view.body_visible) {
                        let head = foot.player.drawn_feet() + DVec3::Y * f64::from(crate::bench::EYE_HEIGHT_M);
                        let way = foot.view.eye - head;
                        let solid = pworld::layer::WORLD | pworld::layer::STREET;
                        if way.length() > 0.05 && foot.cw.lens_ray(head, way.normalize(), way.length(), solid, None).is_some() {
                            in_wall += 1;
                            if in_wall == 1 {
                                troubles.push(format!("{name}: the lens is in a wall at {:.1} s, ({:.2}, {:.2}, {:.2})", i as f64 / 60.0, foot.view.eye.x, foot.view.eye.y, foot.view.eye.z));
                            }
                        }
                    }
                    // (what stands behind pushes the lens into the head)
                    let crushed = on_foot && own_eye <= 0.0 && !foot.view.body_visible;
                    in_head = if crushed { in_head + 1 } else { 0 };
                    if in_head == IN_HEAD_FRAMES {
                        troubles.push(format!("{name}: the lens stays in the head at {:.1} s, ({:.2}, {:.2}, {:.2})", i as f64 / 60.0, f.x, f.y, f.z));
                    }
                    if matches!(foot.player.mode, Mode::OnFoot) && foot.player.aboard.is_none() && f.distance(looked) > 0.12 {
                        looked = f;
                        let names = through(f);
                        if !names.is_empty() && met.last().is_none_or(|(_, n)| *n != names) {
                            met.push((f, names));
                        }
                    }
                    if let Some(a) = foot.player.aboard.as_ref().filter(|_| foot.step != step) {
                        // the doorways as they stand now, 1.2 m outside: where a walk out goes
                        let side = a.car.open_side();
                        let outs: Vec<String> = a.car.shell.doors.iter().filter(|d| d.side == side).map(|d| { let p = a.car.to_world(DVec3::new(side * (a.car.shell.half_width + 1.2), a.car.shell.floor, d.middle())); let q = a.car.to_world(DVec3::new(0.0, a.car.shell.floor, d.middle())); format!("in ({:.2}, {:.2}) out ({:.2}, {:.2}, {:.2})", q.x, q.z, p.x, p.y, p.z) }).collect();
                        eprintln!("{name}    at step {} aboard, doors: {}", foot.step, outs.join("; "));
                    }
                    if i % 60 == 40 && i < 400 {
                        eprintln!("{name}    dbg keys y {:.2} feet {:?} v {:.2} momentum ({:.2}, {:.2}) ground {:.2} arrival {:.2}", foot.keys.move_y, foot.player.character.feet(), foot.player.character.vertical_velocity, foot.player.momentum.vx, foot.player.momentum.vz, cpu.elevation.ground(f64::from(foot.player.character.feet().x), foot.player.character.feet().z), foot.cw.arrival_y(foot.player.character.feet().x, foot.player.character.feet().z));
                        let at = foot.player.position(&foot.cw);
                        let round: Vec<String> = (0..8).map(|k| { let a = f64::from(k) * std::f64::consts::FRAC_PI_4; let d = DVec3::new(a.sin(), 0.0, a.cos()); let far = foot.cw.sphere_cast(at + DVec3::Y * 1.0, d, 5.0, 0.3, eo_player::character::Character::filter(), None).map_or(5.0, |(h, _)| h); format!("{:.0}:{far:.2}", a.to_degrees()) }).collect();
                        eprintln!("{name}    dbg yaw {:.0} goal {:.0} grounded {} resident {} swimming {} underground {} speed {:.2} step_s {:.2} ticks {} clear {}", foot.player.yaw.to_degrees(), foot.goal.0.to_degrees(), foot.player.character.grounded, foot.cw.is_resident(at.x, at.z), foot.player.is_swimming(&foot.cw), foot.cw.is_underground(at.x, at.z, at.y), foot.player.ground_speed, foot.step_s, foot.player.ticks, round.join(" "));
                    }
                    if foot.step != step || i % 120 == 0 {
                        step = foot.step;
                        eprintln!("{name} {:6.2} s step {step:2} at ({:.2}, {:.2}, {:.2}) {}{}", i as f64 / 60.0, f.x, f.y, f.z, foot.record()["mode"], foot.selection.prompt.as_ref().map_or(String::new(), |p| format!(" [{} {}]", p.0, p.1)));
                        if let Some(car) = foot.player.vehicles.first().filter(|_| !matches!(foot.player.mode, Mode::Driving(_))) {
                            let p = car.datum(&foot.cw);
                            eprintln!("    car at ({:.2}, {:.2}, {:.2})", p.x, p.y, p.z);
                        }
                        if let Some(a) = &foot.player.aboard {
                            eprintln!("    aboard, car speed {:.1} doors {:.2} at car ({:.2}, {:.2})", a.car.speed, a.car.doors, a.local.x, a.local.z);
                        }
                    }
                }
                troubles.extend(foot.troubles.iter().map(|t| format!("{name}: {t}")));
                for (at, names) in &met {
                    troubles.push(format!("{name}: goes through {names:?} at ({:.2}, {:.2}, {:.2})", at.x, at.y, at.z));
                }
                if let Err(e) = foot.finished() {
                    troubles.push(format!("{name}: {e}"));
                }
                let end = foot.player.position(&foot.cw);
                if let Some(rate) = rate {
                    eprintln!("{name}: at {rate} frames a second ends at ({:.4}, {:.4}, {:.4})", end.x, end.y, end.z);
                    if let Some(first) = ends.insert(name.to_string(), end)
                        && first.distance(end) > 1e-6
                    {
                        troubles.push(format!("{name}: {rate} frames a second ends {:.4} m from the first rate", first.distance(end)));
                    }
                }
                eprintln!("{name}: walked in {:.0} s", began.elapsed().as_secs_f64());
            }
        }
        assert!(troubles.is_empty(), "{troubles:#?}");
    }

    /// The lanes the drives of `F4_CLIPS` take in the street world the game makes (the street
    /// plan's lanes, the bridges' levels and decks), and where they end:
    /// `-- --ignored --nocapture f4_lanes`.
    #[test]
    #[ignore = "routes the files in F4_CLIPS"]
    fn f4_lanes() {
        let cpu = Cpu::load();
        crate::agents::set_traffic_street_plan(true);
        let standards = eo_data::standards::CaStandards::load(&cpu.paths).unwrap();
        let decks = std::sync::Arc::new(eo_structures::StructureWorld::build(&cpu.sw, &cpu.city, &standards, eo_landmarks::LandmarksJs::get(), Default::default()).unwrap());
        let mut troubles = vec![];
        for file in std::env::var("F4_CLIPS").expect("F4_CLIPS").split(':') {
            let clips: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
            for clip in &clips {
                let Some(spec) = parse(clip).unwrap() else { continue };
                for (name, structures) in [("the streets alone", None), ("with the bridges", Some(&decks))] {
                    for (k, step) in spec.steps.iter().enumerate() {
                        let Step::Drive { path, .. } = step else { continue };
                        let levels = structures.map(|s| s.way_levels().clone()).unwrap_or_default();
                        let source = crate::agents::street_traffic_source(&cpu.paths, Some(&cpu.sw), structures, levels).unwrap();
                        match super::super::clip_lane::route(lanes_round(&source, path), path) {
                            Ok(r) => eprintln!("{} step {k}, {name}: {} points to {:.1?}, lines {:.0?}: {:.1?}", clip["name"], r.path.len(), r.path[r.path.len() - 1], r.lines, r.path),
                            Err(e) => troubles.push(format!("{} step {k}, {name}: {e:#}", clip["name"])),
                        }
                    }
                }
            }
        }
        assert!(troubles.is_empty(), "{troubles:#?}");
    }

    /// The walked surface along lines: `F4_PROBE="x0,z0,x1,z1;..."`, `-- --ignored f4_probe`.
    #[test]
    #[ignore = "a survey, run by hand"]
    fn f4_probe() {
        use eo_player::world::{BuildingSet, GroundProvider};
        use std::sync::Arc;
        let cpu = Cpu::load();
        let lift = eo_assets::placement::PlacementConstants::load().unwrap().construction_lift_m;
        let ground: Arc<dyn GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(cpu.sw.clone(), None));
        let mut cw = CollisionWorld::new(ground, Arc::new(BuildingSet::from_city(&cpu.city, lift).with_separate_prisms(true)), 2);
        for line in std::env::var("F4_PROBE").expect("F4_PROBE").split(';') {
            let v: Vec<f64> = line.split(',').map(|x| x.parse().unwrap()).collect();
            let (a, b) = (glam::DVec2::new(v[0], v[1]), glam::DVec2::new(v[2], v[3]));
            cw.load_blocking(DVec3::new(a.x, 0.0, a.y), 160.0);
            let n = (a.distance(b) / 0.5).ceil() as usize;
            let row: Vec<String> = (0..=n).map(|i| { let p = a.lerp(b, i as f64 / n as f64); format!("({:.1},{:.1}) {:.2}{}", p.x, p.y, cw.arrival_y(p.x, p.y), if cpu.sw.paved_heights(p.x, p.y).is_empty() { "" } else { "p" }) }).collect();
            eprintln!("probe {line}: {}", row.join(" | "));
        }
    }

    /// Where the plan of the home `F4_HOME` stands: `-- --ignored f4_home`.
    #[test]
    #[ignore = "a survey, run by hand"]
    fn f4_home() {
        let cpu = Cpu::load();
        let want = std::env::var("F4_HOME").expect("F4_HOME");
        for id in want.split(',') {
            let b = cpu.kc.records.iter().position(|r| r.id == id).unwrap();
            let e = eo_render::enterable::kit_entry(&cpu.kc, &cpu.sw, b as u32).unwrap();
            let pose = e.interior.plan_pose.as_ref().unwrap();
            let at = |x: f64, y: f64| { let q = pose.to_world(1, [x, y, 0.0]); format!("({:.3}, {:.3}, {:.3})", q[0], q[1], q[2]) };
            eprintln!("home {id} template {:?} mirror {} floor {:.2} sill {:.2}: O {} X {} Y {} mouth ({:.2}, {:.2})", e.interior.template, pose.mirror, e.floor, e.sill, at(0.0, 0.0), at(10.0, 0.0), at(0.0, 10.0), e.mouth[0], e.mouth[1]);
        }
    }

    /// Where Embarcadero's stairs, escalators, lifts and gates are: `-- --ignored f4_station`.
    #[test]
    #[ignore = "a survey, run by hand"]
    fn f4_station() {
        eo_landmarks::features::set_subway(true);
        eo_player::train_cab::accepts("--train-boarding");
        let paths = eo_data::DataPaths::discover().unwrap();
        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let (spawn, yaw) = crate::play::embarcadero_spawn(&elevation).unwrap();
        let dims = eo_landmarks::subway::dimensions().unwrap();
        let built = eo_landmarks::subway_deck::build(eo_landmarks::subway::station(crate::station::STATION).unwrap(), dims, &|x, z| elevation.sample(x, z).unwrap_or(0.0)).unwrap();
        eprintln!("spawn ({:.2}, {:.2}, {:.2}) yaw {:.3}; levels {:?}", spawn.x, spawn.y, spawn.z, yaw, built.level_y);
        for w in &built.wells {
            eprintln!("well at ({:.1}, {:.1}) down ({:.3}, {:.3}) top {:.2}", w.p[0], w.p[1], w.u[0], w.u[1], w.top_y);
        }
        for c in &built.deck.conveyors {
            let at = |s: f64| (c.p[0] + c.u[0] * s - c.u[1] * c.x, c.p[1] + c.u[1] * s + c.u[0] * c.x);
            eprintln!("escalator top {:.1?} {:.2} foot {:.1?} {:.2}", at(c.s_top), c.top_y, at(c.s_foot), c.floor_y);
        }
        let roster = crate::subway_life::build_roster_from_station(&built, dims);
        let mut cw = CollisionWorld::new(std::sync::Arc::new(eo_player::ElevationGround(std::sync::Arc::new(elevation.clone()))), std::sync::Arc::new(eo_player::BuildingSet::empty().with_decks(eo_net::game::decks_of(&eo_landmarks::access::AccessSet { decks: vec![built.deck.clone()] }))), 1);
        let gates: Vec<String> = roster.concourse.fare_lines.iter().flat_map(|l| &l.gates).map(|g| format!("{} ({:.1}, {:.1}) paid ({:.2}, {:.2})", g.id, g.center[0], g.center[1], g.paid_dir[0], g.paid_dir[1])).collect();
        eprintln!("gates: {}", gates.join("; "));
        let _life = crate::subway_life::SubwayLife::from_parts(roster, Vec::new(), &mut cw);
        crate::subway_life::init_capture_layout(&elevation);
        let mut lib = eo_agents::library::Library::default();
        let rail = crate::trains::Network::load(&mut lib, &paths.repo_root, None, eo_agents::feed::Ground::Flat).unwrap();
        for r in eo_landmarks::trains::routes().unwrap().iter().filter(|r| r.line == "N" || r.line == "T") {
            let names: Vec<&str> = r.stops.iter().map(|s| s.name.as_str()).collect();
            if let Some(i) = names.iter().position(|n| *n == "Embarcadero") {
                eprintln!("route {} {}: ..{:?}", r.line, r.direction, &names[i..(i + 4).min(names.len())]);
            }
        }
        // the dwells at the Muni platform: every car there with its doors open
        let near: Vec<f64> = std::env::var("F4_NEAR").map_or(vec![1960.0, -1625.0], |v| v.split(',').map(|x| x.parse().unwrap()).collect());
        let near = DVec3::new(near[0], built.level_y[&-2], near[1]);
        let mut last = 0u64;
        for k in 0..2400 {
            let t = f64::from(k) * 0.5;
            let cars = rail.cars_about(near, t);
            let open: Vec<_> = cars.iter().filter(|c| c.open_side() != 0.0 && c.speed == 0.0).collect();
            if let Some(c) = open.first().filter(|c| c.id >> 8 != last) {
                last = c.id >> 8;
                for c in &open {
                    let side = c.open_side();
                    let doors: Vec<String> = c.shell.doors.iter().filter(|d| d.side == side).map(|d| { let p = c.to_world(DVec3::new(side * (c.shell.half_width + 0.8), c.shell.floor, d.middle())); let q = c.to_world(DVec3::new(0.0, c.shell.floor, d.middle())); format!("out ({:.2}, {:.2}, {:.2}) in ({:.2}, {:.2})", p.x, p.y, p.z, q.x, q.z) }).collect();
                    eprintln!("dwell t {t:.1} car {:x} route {} origin ({:.1}, {:.1}, {:.1}) heading {:.2}: {}", c.id, c.id >> 48, c.origin.x, c.origin.y, c.origin.z, c.heading(), doors.join("; "));
                }
            }
        }
        for (i, shaft) in cw.buildings.decks.shafts().iter().enumerate() {
            for (k, st) in shaft.stops.iter().enumerate() {
                eprintln!("lift {i} stop {k} feet ({:.2}, {:.2}, {:.2}) yaw {:.3}", st.feet.x, st.feet.y, st.feet.z, st.yaw);
            }
        }
    }

    /// A bare body walking from `F4_AT="x,z;..."` with and without the landmarks' decks.
    #[test]
    #[ignore = "a survey, run by hand"]
    fn f4_try() {
        use eo_player::world::{BuildingSet, GroundProvider};
        use std::sync::Arc;
        eo_landmarks::features::set_subway(true);
        let cpu = Cpu::load();
        let lift = eo_assets::placement::PlacementConstants::load().unwrap().construction_lift_m;
        for at in std::env::var("F4_AT").expect("F4_AT").split(';') {
            let v: Vec<f64> = at.split(',').map(|x| x.parse().unwrap()).collect();
            for (name, decks, houses) in [("bare", false, false), ("decks", true, false)] {
                let mut b = BuildingSet::from_city(&cpu.city, lift).with_separate_prisms(true);
                if decks {
                    b = b.with_decks(eo_net::game::landmark_decks(&cpu.elevation));
                }
                let _ = houses;
                let ground: Arc<dyn GroundProvider> = Arc::new(eo_player::street_ground::StreetGround::new(cpu.sw.clone(), None));
                let mut cw = CollisionWorld::new(ground.clone(), Arc::new(b), 2);
                cw.lockstep = true;
                cw.load_blocking(DVec3::new(v[0], 0.0, v[1]), 96.0);
                let y = cw.arrival_y(v[0], v[1]);
                for yaw in [0.0, 1.57, 3.14, 4.71] {
                    let mut p = Player::new(DVec3::new(v[0], y + 0.05, v[1]), yaw);
                    for i in 0..180 {
                        cw.ensure_step_tiles(p.position(&cw));
                        p.fixed_step(&mut cw, &StepInput { move_y: if i < 30 { 0.0 } else { 0.6 }, ..Default::default() });
                    }
                    let f = p.character.feet();
                    eprintln!("try {at} {name} yaw {yaw}: y0 {y:.2} to ({:.2}, {:.2}, {:.2}) moved {:.2} grounded {} water {:?}", f.x, f.y, f.z, (f.x - v[0]).hypot(f.z - v[1]), p.character.grounded, cw.ground.water_column(f.x, f.z), );
                }
            }
        }
    }
}
