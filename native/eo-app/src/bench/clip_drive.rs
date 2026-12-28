//! A clip's `"player_car"`: the player's own car, driven by the game's own physics while the
//! clip's camera films it. The collision world, the car (suspension, tyres, skids, crash
//! damage) and its drawing are `--play`'s; only the inputs are data:
//!
//! ```json
//! "player_car": {"at": [x, z], "heading": 90, "model": "metro-sport", "speed_kmh": 0,
//!   "path": [[x, z], ...], "path_kmh": 70,
//!   "drive": [{"t": 0, "throttle": 1, "steer": 0, "brake": 0, "handbrake": false}],
//!   "obstacles": [{"at": [x, z], "heading": 0, "model": "sedan"}], "clear_m": 25},
//! "mount": {"offset": [right, up, ahead], "look": [right, up, ahead], "lag_s": 0.25},
//! "track": {"up": 0.8, "lag_s": 0.15}
//! ```
//!
//! `heading` is a compass bearing (0 north, 90 east). With `path` play's own `DrivePilot` holds the
//! road at `path_kmh`; with `drive` each entry's inputs hold from its `t` (s) on (`steer` -1..1,
//! left positive). `speed_kmh` is the speed the car already has at the first frame. `obstacles`
//! are parked cars the physics knows: a crash bends both under `--car-damage --crash-crumple`.
//! Simulated traffic within `clear_m` of the car's way is not drawn (0: all drawn), and street-parked
//! cars within `clear_parked_m` of it (never less than two half widths: what the car would pass
//! through). The camera:
//! `mount` rides with the car (offsets in the car's right, up and ahead, its heading eased over
//! `lag_s`); `track` stands where the clip's `keys` put it and looks at the car; without either
//! the keys are used as they are.

use anyhow::{Context, Result, anyhow, ensure};
use eo_player::routes::DrivePilot;
use eo_player::vehicle::{VehicleConfig, VehicleModel};
use eo_player::world as pworld;
use eo_player::{CollisionWorld, Mode, Player, StepInput};
use glam::DVec3;
use serde::Deserialize;
use serde_json::Value;

use crate::{Args, World};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Car {
    at: [f64; 2],
    heading: f64,
    model: Option<String>,
    #[serde(default)]
    speed_kmh: f64,
    #[serde(default)]
    path: Vec<[f64; 2]>,
    #[serde(default = "path_kmh")]
    path_kmh: f64,
    #[serde(default)]
    drive: Vec<Step>,
    #[serde(default)]
    obstacles: Vec<Parked>,
    #[serde(default = "clear_m")]
    clear_m: f32,
    #[serde(default)]
    clear_parked_m: f64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Step {
    t: f64,
    throttle: f64,
    brake: f64,
    steer: f64,
    handbrake: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parked {
    at: [f64; 2],
    heading: f64,
    model: Option<String>,
    /// Its paint as `#rrggbb` (sRGB, the game's own car paint); absent, the model's factory colour.
    paint: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Mount {
    offset: [f64; 3],
    look: [f64; 3],
    #[serde(default)]
    lag_s: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Track {
    #[serde(default = "track_up")]
    up: f64,
    #[serde(default)]
    lag_s: f64,
}

fn path_kmh() -> f64 {
    50.0
}
fn clear_m() -> f32 {
    25.0
}
fn track_up() -> f64 {
    0.8
}

/// The clip's car and how the camera holds it.
#[derive(Clone, Debug)]
pub(super) struct Spec {
    car: Car,
    mount: Option<Mount>,
    track: Option<Track>,
}

fn part<T: serde::de::DeserializeOwned>(c: &Value, key: &str) -> Result<Option<T>> {
    match c.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => T::deserialize(v).map(Some).with_context(|| key.to_string()),
    }
}

/// `player_car` with its camera, or None without one.
pub(super) fn parse(c: &Value) -> Result<Option<Spec>> {
    let (car, mount, track) = (part::<Car>(c, "player_car")?, part::<Mount>(c, "mount")?, part::<Track>(c, "track")?);
    let Some(car) = car else {
        ensure!(mount.is_none() && track.is_none(), "mount and track need player_car");
        return Ok(None);
    };
    ensure!(mount.is_none() || track.is_none(), "give mount or track, not both");
    ensure!(car.path.is_empty() || car.drive.is_empty(), "player_car takes a path or a drive, not both");
    ensure!(car.path.len() != 1, "player_car path needs two points or more");
    ensure!((0.0..=200.0).contains(&car.speed_kmh) && (1.0..=200.0).contains(&car.path_kmh), "player_car speeds are 0 to 200 km/h");
    ensure!(car.drive.windows(2).all(|w| w[1].t > w[0].t), "player_car drive is in increasing t");
    model(car.model.as_deref())?;
    for p in &car.obstacles {
        model(p.model.as_deref())?;
        ensure!(
            p.paint.as_deref().is_none_or(|h| h.len() == 7 && h.starts_with('#') && u32::from_str_radix(&h[1..], 16).is_ok()),
            "player_car obstacle paint is \"#rrggbb\""
        );
    }
    Ok(Some(Spec { car, mount, track }))
}

pub(super) fn model(name: Option<&str>) -> Result<VehicleModel> {
    Ok(match name.unwrap_or("sedan") {
        "sedan" => VehicleModel::Sedan,
        "hatchback" => VehicleModel::Hatchback,
        "delivery-van" => VehicleModel::DeliveryVan,
        "emerald-luxe" => VehicleModel::EmeraldLuxe,
        "metro-sport" => VehicleModel::MetroSport,
        other => return Err(anyhow!("player car model \"{other}\" is not sedan, hatchback, delivery-van, emerald-luxe or metro-sport")),
    })
}

/// A compass bearing as the physics' yaw (forward = (sin yaw, 0, cos yaw), +z south).
fn yaw_of(compass_deg: f64) -> f64 {
    std::f64::consts::PI - compass_deg.to_radians()
}

/// The inputs of `drive` in force at `t`.
fn input_at(drive: &[Step], t: f64) -> StepInput {
    let s = drive.iter().rev().find(|s| s.t <= t + 1e-9).copied().unwrap_or_default();
    StepInput { throttle: s.throttle, brake: s.brake, steer: s.steer, handbrake: s.handbrake, analog_steer: true, ..Default::default() }
}

/// A point `[right, up, ahead]` of a car at `at` heading `yaw`.
fn beside(at: DVec3, yaw: f64, o: [f64; 3]) -> DVec3 {
    let ahead = DVec3::new(yaw.sin(), 0.0, yaw.cos());
    let right = DVec3::new(-yaw.cos(), 0.0, yaw.sin());
    at + right * o[0] + DVec3::Y * o[1] + ahead * o[2]
}

/// Two cars' half widths, m.
const HALF_WIDTHS_M: f64 = 2.4;

/// Whether a car at `p` stands within `reach_m` of the way.
fn in_the_way(way: &[[f64; 2]], p: [f64; 2], reach_m: f64) -> bool {
    let p = glam::DVec2::from(p);
    way.windows(2).any(|w| {
        let (a, b) = (glam::DVec2::from(w[0]), glam::DVec2::from(w[1]));
        let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-9)).clamp(0.0, 1.0);
        p.distance(a.lerp(b, t)) < reach_m
    })
}

/// The share of the way an eased value goes in one frame of a `lag_s` time constant.
fn follow(lag_s: f64) -> f64 {
    if lag_s <= 0.0 { 1.0 } else { 1.0 - (-eo_player::tuning::FIXED_STEP_S / lag_s).exp() }
}

pub(super) struct Drive {
    pub(super) spec: Spec,
    cw: CollisionWorld,
    player: Player,
    visual: crate::agents::PlayerVisual,
    pilot: Option<DrivePilot>,
    car: usize,
    /// The eased heading of `mount` and the eased aim of `track`.
    yaw: f64,
    aim: DVec3,
    /// Where the simulation's traffic is not drawn.
    pub(super) clear: Vec<([f32; 3], f32)>,
    /// What the physics struck in this step, and what the eye sees of the drive
    /// (eo-player `car_fx`; both idle without their switches).
    impacts: eo_player::impacts::Impacts,
    fx: eo_player::car_fx::CarFx,
    street: Option<std::sync::Arc<eo_street::StreetWorld>>,
    /// The line the car takes: its start and path (with listed inputs, straight on from the start).
    way: Vec<[f64; 2]>,
}

impl Drive {
    /// Play's own collision world, the car spawned and entered as `drive_player` does, settled.
    pub(super) fn start(world: &World, args: &Args, spec: Spec) -> Result<Self> {
        let c = &spec.car;
        let (mut cw, _door) = crate::play::collision_world(world, 2, args.landmark_access)?;
        cw.lockstep = true;
        cw.buildings.late_gate.store(false, std::sync::atomic::Ordering::Relaxed);
        let mut start = DVec3::new(c.at[0], world.elevation.ground(c.at[0], c.at[1]), c.at[1]);
        cw.load_blocking(start, pworld::LOAD_RADIUS_M);
        start.y = cw.arrival_y(start.x, start.z);
        let yaw = yaw_of(c.heading);
        let mut player = Player::new(start, yaw);
        player.spawn_config = VehicleConfig { model: model(c.model.as_deref())?, ..Default::default() };
        let car = player.spawn_vehicle(&mut cw, start.x, start.z, yaw);
        let mut paints = vec![];
        for p in &c.obstacles {
            let y = cw.surface_beside(start, p.at[0], p.at[1]);
            let config = VehicleConfig { model: model(p.model.as_deref())?, ..Default::default() };
            cw.load_blocking(DVec3::new(p.at[0], y, p.at[1]), 96.0);
            let k = player.spawn_vehicle_with_config(&mut cw, config, DVec3::new(p.at[0], y, p.at[1]), yaw_of(p.heading));
            paints.extend(p.paint.clone().map(|paint| (k, config.model, paint)));
        }
        // in the driver's seat, a second on the handbrake to settle
        player.enter_vehicle(car);
        for _ in 0..60 {
            player.fixed_step(&mut cw, &StepInput { handbrake: true, ..Default::default() });
        }
        ensure!(matches!(player.mode, Mode::Driving(i) if i == car), "player_car: could not enter the car at {:?}", c.at);
        if c.speed_kmh > 0.0 {
            player.vehicles[car].launch(&mut cw, c.speed_kmh / 3.6);
        }
        let pilot = (!c.path.is_empty()).then(|| DrivePilot::new(c.path.clone(), c.path_kmh / 3.6));
        let mut way = vec![c.at];
        if c.path.is_empty() {
            let h = c.heading.to_radians();
            way.push([c.at[0] + 200.0 * h.sin(), c.at[1] - 200.0 * h.cos()]);
        } else {
            way.extend_from_slice(&c.path);
        }
        let clear = if c.clear_m > 0.0 {
            let mut list = vec![];
            for w in way.windows(2) {
                let (a, b) = (glam::DVec2::from(w[0]), glam::DVec2::from(w[1]));
                let n = (a.distance(b) / f64::from(c.clear_m)).ceil().max(1.0) as usize;
                for k in 0..=n {
                    let p = a.lerp(b, k as f64 / n as f64);
                    list.push(([p.x as f32, world.elevation.ground(p.x, p.y) as f32, p.y as f32], c.clear_m));
                }
            }
            list
        } else {
            vec![]
        };
        let mut visual = crate::agents::PlayerVisual::with_paint(&args.game);
        for (k, model, paint) in paints {
            visual.set_vehicle_override(k, model.body().into(), paint);
        }
        let at = player.drawn_vehicle_datum(car, &cw);
        let street = world.street.as_ref().map(|s| s.world.clone());
        let mut drive = Self { spec, cw, player, visual, pilot, car, yaw, aim: at, clear, impacts: Default::default(), fx: Default::default(), street, way };
        drive.aim = at + DVec3::Y * drive.spec.track.map_or(0.0, |t| t.up);
        Ok(drive)
    }

    /// One fixed step (1/60 s) of the car, at clip time `t`.
    pub(super) fn step(&mut self, t: f64) {
        self.cw.ensure_step_tiles(self.player.position(&self.cw));
        let input = match &mut self.pilot {
            Some(p) => p.input(&self.player, &self.cw),
            None => input_at(&self.spec.car.drive, t),
        };
        if eo_player::car_fx::wants_hits() {
            // the same one step, with its contacts read
            self.impacts.advance(&mut self.player, &mut self.cw, input, eo_player::tuning::FIXED_STEP_S, |player, cw, input, _| player.fixed_step(cw, &input));
        } else {
            self.player.fixed_step(&mut self.cw, &input);
        }
        let street = self.street.as_deref();
        let car = self.player.vehicles.get(self.car);
        self.fx.frame(&self.cw, car, &self.impacts, |x, z| street.is_some_and(|s| s.paved_heights(x, z).is_empty()), glam::Vec3::ZERO, eo_player::tuning::FIXED_STEP_S);
        let yaw = self.player.vehicles[self.car].yaw(&self.cw);
        let turn = (yaw - self.yaw).sin().atan2((yaw - self.yaw).cos());
        self.yaw += turn * follow(self.spec.mount.map_or(0.0, |m| m.lag_s));
        if let Some(track) = self.spec.track {
            let want = self.player.drawn_vehicle_datum(self.car, &self.cw) + DVec3::Y * track.up;
            self.aim = self.aim.lerp(want, follow(track.lag_s));
        }
    }

    /// (a clip's sound) the driver and the world, and this step's knocks given to it.
    pub(super) fn heard(&mut self, audio: &mut crate::audio::AudioRuntime) -> (&Player, &CollisionWorld) {
        audio.note_impacts(&self.impacts);
        audio.note_breaks(&self.cw.breakaway.take_events());
        (&self.player, &self.cw)
    }

    /// The camera's eye and aim where the clip's car says, from the keys' own (`eye`, `at`).
    pub(super) fn camera(&self, eye: DVec3, at: DVec3) -> (DVec3, DVec3) {
        let car = self.player.drawn_vehicle_datum(self.car, &self.cw);
        match (self.spec.mount, self.spec.track) {
            (Some(m), _) => (beside(car, self.yaw, m.offset), beside(car, self.yaw, m.look)),
            (_, Some(_)) => (eye, self.aim),
            _ => (eye, at),
        }
    }

    /// Street-parked cars standing in the car's way are taken off the list: they are not solid in
    /// this world (late solids stay out of a lockstep one), so the car would be seen to pass
    /// through them. Those along the kerb stay.
    pub(super) fn unpark(&self, parked: &mut Vec<eo_agents::GpuAgent>) {
        let reach = self.spec.car.clear_parked_m.max(HALF_WIDTHS_M);
        parked.retain(|a| !in_the_way(&self.way, [f64::from(a.pos[0]), f64::from(a.pos[2])], reach));
    }

    /// The car (and the parked ones) handed to the renderer, with their damage, for this frame.
    pub(super) fn draw(&mut self, agents: &mut crate::agents::AgentRuntime) {
        // the collision box trimmed to the drawn body, as play fits it
        agents.fit_player_vehicles(&mut self.visual, &mut self.player, &mut self.cw);
        agents.set_player(&mut self.visual, &self.player, &self.cw, true, eo_player::tuning::FIXED_STEP_S);
        agents.publish_damage(&self.cw.damage.book);
    }

    /// The effects' quads for the frame `cam` is about to see.
    pub(super) fn draw_effects(&self, ctx: &eo_render::GpuContext, renderer: &eo_render::Renderer, cam: &eo_render::camera::Camera) {
        crate::agents::draw_car_fx(&self.fx, ctx, renderer, cam);
    }

    /// How far the car is from `eye` (the lens's focus without a `focus_m`).
    pub(super) fn distance(&self, eye: DVec3) -> f64 {
        (self.player.drawn_vehicle_datum(self.car, &self.cw) + DVec3::Y * 0.8).distance(eye)
    }

    /// (x, z), compass heading (rad) and speed (km/h): the HUD's and the record's.
    pub(super) fn state(&self) -> ([f64; 2], f64, f64) {
        let car = &self.player.vehicles[self.car];
        let p = car.datum(&self.cw);
        let yaw = car.yaw(&self.cw);
        ([p.x, p.z], yaw.sin().atan2(-yaw.cos()), car.forward_speed(&self.cw).abs() * 3.6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_clip_without_a_car_has_none_and_a_camera_alone_is_refused() {
        assert!(parse(&json!({"name": "a"})).unwrap().is_none());
        assert!(parse(&json!({"mount": {"offset": [0, 2, -5], "look": [0, 1, 5]}})).is_err());
        let car = |extra: Value| {
            let mut c = json!({"player_car": {"at": [1, 2], "heading": 90}});
            c["player_car"].as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            parse(&c)
        };
        assert!(car(json!({})).unwrap().is_some());
        assert!(car(json!({"model": "metro-sport", "path": [[0, 0], [9, 0]], "path_kmh": 70})).is_ok());
        for bad in [json!({"model": "tank"}), json!({"path": [[0, 0]]}), json!({"speed_kmh": 900}), json!({"wheels": 3}), json!({"path": [[0, 0], [9, 0]], "drive": [{"t": 0}]})] {
            assert!(car(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn only_a_car_in_the_way_is_in_the_way() {
        let way = [[0.0, 0.0], [100.0, 0.0]];
        assert!(in_the_way(&way, [50.0, 1.5], HALF_WIDTHS_M));
        assert!(!in_the_way(&way, [50.0, 3.0], HALF_WIDTHS_M) && !in_the_way(&way, [110.0, 0.0], HALF_WIDTHS_M));
    }

    #[test]
    fn headings_offsets_and_inputs_keep_their_hands() {
        // compass 90 is east (+x); a driver heading east has south (+z) on the right
        let yaw = yaw_of(90.0);
        assert!((yaw.sin() - 1.0).abs() < 1e-9 && yaw.cos().abs() < 1e-9);
        let p = beside(DVec3::ZERO, yaw, [2.0, 1.0, -5.0]);
        assert!(p.distance(DVec3::new(-5.0, 1.0, 2.0)) < 1e-9, "{p}");
        let drive = [Step { t: 0.5, throttle: 1.0, ..Default::default() }, Step { t: 2.0, brake: 1.0, steer: -0.5, ..Default::default() }];
        assert_eq!(input_at(&drive, 0.0).throttle, 0.0);
        assert_eq!(input_at(&drive, 1.0).throttle, 1.0);
        let late = input_at(&drive, 2.5);
        assert_eq!((late.throttle, late.brake, late.steer, late.analog_steer), (0.0, 1.0, -0.5, true));
    }
}
