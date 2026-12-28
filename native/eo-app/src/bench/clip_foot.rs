//! A clip's `"player"`: one person playing. The body, the doors, the stairs, the car
//! and the camera are `--play`'s own; only the inputs are data, played at 60 Hz:
//!
//! ```json
//! "player": {"at": [x, z], "y": 42.9, "heading": 90, "pitch": -4,
//!   "car": {"at": [x, z], "heading": 0, "model": "sedan"},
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
//! `car` the F key (ends when the body is in or out of the car), `drive` when the car is
//! at the path's end. `heading` is a compass bearing (0 north, 90 east), `pitch` in
//! degrees, up positive. After the last step the player stands.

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
use crate::{Args, World};

const DT: f64 = 1.0 / 60.0;
/// A walk is done this near its point, m.
const THERE_M: f64 = 0.28;
/// The turn of the look: a critically damped spring of this rate (1/s), no faster than this (rad/s).
const TURN_K: f64 = 4.5;
const TURN_MAX: f64 = 1.9;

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
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
enum Step {
    Wait { s: f64 },
    Turn { heading: f64, #[serde(default)] pitch: f64, s: f64 },
    Walk { to: [f64; 2], #[serde(default = "pace")] pace: f64 },
    Use {},
    Car {},
    Drive { path: Vec<[f64; 2]>, #[serde(default = "kmh")] kmh: f64 },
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
            Step::Use {} | Step::Car {} => {}
        }
    }
    if let Some(car) = &spec.car {
        super::clip_drive::model(car.model.as_deref())?;
    }
    Ok(Some(spec))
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
    pilot: Option<DrivePilot>,
    view: CameraView,
    ray: Option<(DVec3, DVec3)>,
    step: usize,
    /// Seconds spent in this step, and where the body was a moment ago in it.
    step_s: f64,
    mark: (f64, DVec3),
    goal: (f64, f64),
    rate: (f64, f64),
    pitch: f64,
    aspect: f64,
}

impl Foot {
    pub(super) fn start(world: &World, args: &Args, spec: Spec, aspect: f64) -> Result<Self> {
        let (mut cw, _door) = crate::play::collision_world(world, 2, args.landmark_access)?;
        cw.lockstep = true;
        cw.buildings.late_gate.store(false, std::sync::atomic::Ordering::Relaxed);
        let subway = if eo_landmarks::features::subway() {
            Some(crate::subway_life::SubwayLife::new(world, &mut cw).context("player: the station")?)
        } else {
            None
        };
        let y = spec.y.unwrap_or_else(|| world.elevation.ground(spec.at[0], spec.at[1]));
        let mut start = DVec3::new(spec.at[0], y, spec.at[1]);
        cw.load_blocking(start, pworld::LOAD_RADIUS_M);
        if spec.y.is_none() {
            start.y = cw.arrival_y(start.x, start.z);
        }
        let yaw = yaw_of(spec.heading);
        let mut player = Player::new(start, yaw);
        // play's own camera settings: the close third-person camera, the weighted drive camera
        player.on_foot_cam.close_follow = true;
        player.camera_feel = eo_player::camera::feel::FeelSwitches { on: true, no_shake: true };
        player.step_blend = crate::agents::PLAYER_INTERP.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(car) = &spec.car {
            let config = VehicleConfig { model: super::clip_drive::model(car.model.as_deref())?, ..Default::default() };
            let at = DVec3::new(car.at[0], cw.surface_beside(start, car.at[0], car.at[1]), car.at[1]);
            cw.load_blocking(at, 96.0);
            player.spawn_config = config;
            player.spawn_vehicle_with_config(&mut cw, config, at, yaw_of(car.heading));
        } else {
            player.spawn_config = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
        }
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
        let pitch = -spec.pitch.to_radians();
        player.pitch = pitch;
        let view = CameraView { eye: start + DVec3::Y * f64::from(crate::bench::EYE_HEIGHT_M), forward: DVec3::new(yaw.sin(), 0.0, yaw.cos()), fov_deg: f64::from(eo_render::camera::GAME_FOV_Y_DEG), body_visible: false, roll: 0.0 };
        let visual = crate::agents::PlayerVisual::with_paint(&args.game);
        Ok(Self { spec, cw, player, visual, doors, hands, subway, access: Default::default(), pilot: None, view, ray: None, step: 0, step_s: 0.0, mark: (0.0, start), goal: (yaw, pitch), rate: (0.0, 0.0), pitch, aspect })
    }

    /// Before the first frame: the house the body stands in opened and its floor solid, the
    /// body stood on it, the camera at rest behind or in it.
    pub(super) fn settle(&mut self, io: &mut Io, timeout_s: f64) -> Result<()> {
        let at = DVec3::new(self.spec.at[0], self.player.position(&self.cw).y, self.spec.at[1]);
        let end = std::time::Instant::now() + std::time::Duration::from_secs_f64(timeout_s);
        let mut at_rest = 0;
        while at_rest < 30 {
            self.player.character.teleport_feet(at);
            let cam = self.camera(io.args.far);
            let arrived = io.models.furniture_in().is_none_or(|there| there);
            self.before_pump(io, &cam);
            io.models.pump(io.ctx, io.renderer, io.world, &cam)?;
            self.after_pump(io);
            io.renderer.update(&io.ctx.queue, &cam);
            eo_render::pace::submit_tick(&io.ctx.device, &io.ctx.queue);
            let _ = io.ctx.device.poll(eo_render::wgpu::PollType::Poll);
            let moving = self.doors.moving() || self.hands.as_ref().is_some_and(|h| h.parts_moving());
            at_rest = if io.models.kit.is_some() && arrived && !moving { at_rest + 1 } else { 0 };
            if std::time::Instant::now() > end {
                eprintln!("player: the start not at rest after {timeout_s:.0} s (houses open: {}, furniture in: {:?})", self.doors.open_entries().len(), io.models.furniture_in());
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        self.player.character.teleport_feet(at);
        for _ in 0..30 {
            self.player.fixed_step(&mut self.cw, &StepInput::default());
        }
        let feet = self.player.position(&self.cw);
        ensure!((feet.y - at.y).abs() < 1.0, "player: nothing to stand on at {at:?} (fell to {:.2})", feet.y);
        for _ in 0..120 {
            self.frame_camera(io.world);
        }
        Ok(())
    }

    /// One frame of play: the step's input, the doors and hands, the body or the car, the camera.
    pub(super) fn step(&mut self, io: &mut Io) -> Result<()> {
        self.cw.ensure_step_tiles(self.player.position(&self.cw));
        let input = self.input();
        let mut interact = input.interact;
        let feet = self.player.position(&self.cw);
        if let Some(kit) = io.models.kit.as_ref() {
            if self.player.mode == Mode::OnFoot {
                self.doors.update(DT, feet, &mut self.cw, kit);
                for e in self.doors.take_shops() {
                    io.agents.open_shop(&e);
                }
            }
        }
        if let Some(hi) = &mut self.hands {
            if interact && self.player.mode == Mode::OnFoot {
                if let Some((eye, forward)) = self.ray
                    && let Some((target, _)) = hi.hovered_target(eye, forward, feet, false)
                    && hi.trigger(target, &mut self.player, Some(&mut self.doors), &mut self.cw)
                {
                    interact = false;
                }
            }
            hi.step(DT, &mut self.player, input.move_y > 0.1, Some(&self.doors), &mut self.cw);
            self.doors.set_exit_moves(hi.exit_moves());
        }
        if let Some(subway) = &mut self.subway {
            let on_foot = self.player.mode == Mode::OnFoot && !self.access.is_active();
            subway.set_walkers(io.agents.daily_walkers());
            let done = subway.step(DT, feet, on_foot, interact && on_foot, &mut self.cw);
            interact &= !done.consumed_interact;
            for (at, verts) in done.door_writes {
                io.renderer.write_vertices(&io.ctx.queue, at, &verts);
            }
        }
        let mut input = StepInput { interact, ..input };
        if self.doors.swinging() || self.hands.as_ref().is_some_and(|h| h.is_seated()) {
            (input.move_x, input.move_y) = (0.0, 0.0);
        }
        if io.args.vehicle_entry {
            self.access.advance_all(&mut self.player, &mut self.cw, io.agents.lib.as_deref(), &self.visual, input, DT);
        } else {
            self.player.advance(&mut self.cw, &input, DT);
        }
        self.cw.pump(self.player.position(&self.cw));
        self.step_s += DT;
        self.frame_camera(io.world);
        Ok(())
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
            Some(Step::Walk { to, pace }) => {
                let (dx, dz) = (to[0] - feet.x, to[1] - feet.z);
                let left = dx.hypot(dz);
                if left > THERE_M {
                    self.goal = (dx.atan2(dz), 0.0);
                    let off = turned(self.player.yaw, self.goal.0);
                    input.move_y = pace * off.cos().max(0.0).powi(2);
                }
                done = left <= THERE_M;
                // (a swinging door holds the body still: not stuck)
                if self.doors.swinging() {
                    self.mark = (self.step_s, feet);
                }
                if self.step_s - self.mark.0 > 1.5 {
                    if feet.distance(self.mark.1) < 0.1 {
                        eprintln!("player: step {} stuck at ({:.2}, {:.2}, {:.2}), {left:.2} m short", self.step, feet.x, feet.y, feet.z);
                        done = true;
                    }
                    self.mark = (self.step_s, feet);
                }
            }
            Some(Step::Use {}) => {
                input.interact = true;
                done = true;
            }
            Some(Step::Car {}) => {
                input.vehicle_toggle = self.step_s == 0.0;
                done = self.step_s > 0.5 && !self.access.is_active();
            }
            Some(Step::Drive { path, kmh }) => {
                let pilot = self.pilot.get_or_insert_with(|| DrivePilot::new(path.clone(), kmh / 3.6));
                input = pilot.input(&self.player, &self.cw);
                let end = path[path.len() - 1];
                done = !driving || (end[0] - feet.x).hypot(end[1] - feet.z) < 6.0 || self.step_s > 600.0;
                if !driving {
                    eprintln!("player: step {}: drive without a car", self.step);
                }
            }
        }
        if done {
            self.step += 1;
            self.step_s = 0.0;
            self.mark = (0.0, feet);
            self.pilot = None;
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
        self.view = crate::play::player_view_ext(&mut self.player, &self.cw, world, true, false, ceiling, kit_room, DT, self.aspect);
        if let Some(hi) = &self.hands {
            let drop = hi.camera_drop_m();
            if drop > 1e-4 {
                self.view.eye.y = (self.view.eye.y - drop).max(feet.y + 0.55);
            }
        }
    }

    /// Play's camera for this frame.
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
        let cam = self.camera(io.args.far);
        self.ray = Some((cam.eye.as_dvec3(), cam.forward().as_dvec3()));
        if let Some(hi) = &mut self.hands {
            self.visual.house_action = hi.player_action_pose();
            hi.upload(io.renderer, &io.ctx.queue, io.models.stucco_house_light_base, io.models.shop_lights_generation);
        }
        self.visual.stair_treads = self.doors.stair_tread_frame(self.player.drawn_feet(), self.player.facing_yaw);
    }

    /// The body and the cars handed to the renderer.
    pub(super) fn draw(&mut self, agents: &mut crate::agents::AgentRuntime) {
        agents.fit_player_vehicles(&mut self.visual, &mut self.player, &mut self.cw);
        let transfer = agents.lib.as_ref().and_then(|lib| lib.test_player.as_ref()).and_then(|body| self.access.frame(&self.player, &self.cw, body));
        let boarding = self.access.boarding.as_ref().and_then(|entry| entry.frame(&self.player, &self.cw));
        agents.set_player_entry(&mut self.visual, &self.player, &self.cw, self.view.body_visible, DT, transfer.as_ref(), boarding.as_ref());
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
        json!({ "feet": feet.to_array(), "step": self.step, "mode": mode, "body": self.view.body_visible })
    }

    /// Every step the clip asked for is done.
    pub(super) fn finished(&self) -> Result<()> {
        if self.step < self.spec.steps.len() {
            return Err(anyhow!("player: the clip ended in step {} of {}", self.step, self.spec.steps.len()));
        }
        Ok(())
    }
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
}
