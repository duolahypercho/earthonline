//! The player: on foot, driving or piloting a boat, stepped at the fixed 60 Hz of the JS
//! physics clock, with the walk camera or the drive camera on top.
//!
//! On foot this is the per-step body of main.js's walk update: the stick
//! through the camera yaw (nine-way), the walk / run / sprint tiers and the
//! sprint build (`PLAYER_SPRINT_*`), crouch/aim speed, momentum, the swept
//! capsule, momentum settle, facing. Driving uses each car's steering,
//! transmission and suspension. Enter/exit uses the vehicle interaction range and the
//! door station of the entry layout.
//!
//! Everything here is deterministic for a given input sequence: fixed step,
//! no wall-clock reads, Rapier with `enhanced-determinism`. A server can run
//! `fixed_step` with the same inputs and get the same body.

use glam::{DQuat, DVec3};
use rapier3d::prelude::*;

use crate::camera::{self, CameraPose, CameraProbe, DriveCamera, DriveCameraVehicle, OnFootCamera, OnFootInput, ProbeHit};
use crate::character::{Character, JumpStart};
use crate::input::{Action, InputFrame};
use crate::momentum::{self, Momentum};
use crate::tuning::{self, speed};
use crate::vehicle::{Vehicle, VehicleConfig};
use crate::world::{CollisionWorld, layer};

mod boat;
pub use boat::BoardingTarget;

/// One fixed step's commands (what a network peer would send).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default)]
pub struct StepInput {
    /// x right, y forward; keyboard gives -1/0/1 per axis, a stick its curve.
    pub move_x: f64,
    pub move_y: f64,
    pub sprint: bool,
    pub crouch: bool,
    pub jump: bool,
    pub aim: bool,
    pub vehicle_toggle: bool,
    #[serde(default)]
    pub shift_direction: bool,
    /// Held keyboard direction requests. The fixed step resolves braking and range.
    #[serde(default)]
    pub keyboard_forward: bool,
    #[serde(default)]
    pub keyboard_reverse: bool,
    pub throttle: f64,
    pub brake: f64,
    /// Positive left.
    pub steer: f64,
    pub analog_steer: bool,
    /// Gamepad sticks and triggers need driver assists. Route followers send
    /// steering rack and service brake commands directly.
    #[serde(default)]
    pub gamepad: bool,
    pub handbrake: bool,
    pub look_behind: bool,
    /// A tap of the interact action: ride a landmark lift from its stop (lift.rs).
    pub interact: bool,
    /// Direct floor selection tap inside an interactive elevator cab (`0` = none, `1..=3` = floor 1..3).
    #[serde(default)]
    pub lift_floor: u8,
}

impl StepInput {
    pub fn from_frame(f: &InputFrame) -> Self {
        Self {
            move_x: f.move_x,
            move_y: f.move_y,
            sprint: f.held(Action::Sprint),
            crouch: f.held(Action::Crouch),
            jump: f.tapped(Action::Jump),
            aim: f.held(Action::Aim),
            vehicle_toggle: f.tapped(Action::VehicleToggle),
            shift_direction: f.tapped(Action::ShiftDirection),
            keyboard_forward: f.held(Action::WalkForward),
            keyboard_reverse: f.held(Action::WalkBackward),
            throttle: f.throttle,
            brake: f.brake,
            steer: f.steer,
            gamepad: f.gamepad,
            analog_steer: f.analog_steer || (f.steer.abs() > 0.0 && f.steer.abs() < 0.999),
            handbrake: f.held(Action::Handbrake),
            look_behind: f.held(Action::LookBehind),
            interact: f.tapped(Action::Interact),
            lift_floor: 0,
        }
    }
}

/// What the on-foot Jump input did (`Player::jump_counts`): play's counters of GA1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JumpCounts {
    /// Drawn frames whose input asked for a Jump tap (not a swimmer's held rise).
    pub inputs: u64,
    /// Of those, frames that ran no fixed step (any frame shorter than 1/60 s can).
    pub inputs_on_stepless_frames: u64,
    /// (`latch_taps`) Of those, taps held for the next step.
    pub latched_on_stepless_frames: u64,
    /// (`latch_taps`) Steps that took a tap held from an earlier frame.
    pub taken_from_latch: u64,
    /// Jumps the body started (the character left the ground on a Jump).
    pub jumps_started: u64,
    /// (`Character::jump_assist`) Of those, jumps started in the coyote window after walking
    /// off the ground, and jumps started on landing from a press held in the jump buffer.
    pub coyote_jumps: u64,
    pub buffered_jumps: u64,
}

/// `Player::state` (plain data).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerState {
    pub character: crate::character::CharacterState,
    /// vx, vz, ax, az.
    pub momentum: [f64; 4],
    pub momentum_last: Option<(f64, f64)>,
    pub plant_yaw: Option<f64>,
    pub yaw: f64,
    pub pitch: f64,
    pub facing_yaw: f64,
    pub sprint_held_s: f64,
    pub sprint: f64,
    pub ground_speed: f64,
    /// The car being driven (index into `vehicles`). Local boat helms belong
    /// to the harbour and are outside the portable player snapshot.
    pub driving: Option<u32>,
    pub ticks: u64,
    pub vehicles: Vec<crate::vehicle::VehicleState>,
    /// A landmark lift ride in progress (`landing_doors == false`).
    pub lift: Option<crate::lift::LiftRide>,
    /// Interactive station elevator shaft states (`landing_doors == true`).
    pub lift_shafts: Vec<crate::lift::ShaftState>,
    /// Interactive shaft index whose cab/threshold currently supports the player (`None` when outside).
    pub active_lift_shaft: Option<u8>,
    /// The swimmer (swim.rs; default unless a `--swim-*` switch is on).
    pub swim: crate::swim::SwimState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    OnFoot,
    Driving(usize),
    /// Local helms use the stable index in the harbour fleet.
    Boating(usize),
    /// Locally ridden bicycle, including mounting and stepping off.
    Cycling(usize),
}

/// What the renderer needs.
#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    pub eye: DVec3,
    pub forward: DVec3,
    pub fov_deg: f64,
    /// False when the boom is crushed into the body (reads as first person).
    pub body_visible: bool,
    /// Radians about the view axis (eo-render `Camera::roll`: right side down);
    /// 0 but for a swimmer's head on the waves (`--swim-waves`).
    pub roll: f64,
}

/// What the walk's lens may not pass through.
const LENS_MEETS: rapier3d::geometry::Group = layer::WORLD.union(layer::STREET).union(layer::VEHICLE).union(layer::BOAT);

impl CameraView {
    /// From this view, the walk's, to the body's own eye at `s` (0 to 1), as a threshold or the
    /// first-person key moves the lens. It never leaves the head's side of a wall: the straight way
    /// between the two went through the frame beside a door, and the picture was the wall's inside.
    pub fn toward_eye(self, own: CameraView, s: f64, world: &CollisionWorld) -> CameraView {
        if s >= 1.0 {
            return own;
        }
        let way = self.eye.lerp(own.eye, s) - own.eye;
        let far = way.length();
        let clear = if far < 1e-3 {
            0.0
        } else {
            world.lens_cast(own.eye, way / far, far, crate::camera::on_foot::SWEEP_RADIUS, LENS_MEETS, None).map_or(far, |(t, _)| t.min(far))
        };
        CameraView {
            eye: own.eye + way.normalize_or_zero() * clear,
            forward: self.forward.lerp(own.forward, s).normalize_or(own.forward),
            fov_deg: self.fov_deg + (own.fov_deg - self.fov_deg) * s,
            body_visible: self.body_visible && s < 0.65 && clear > crate::camera::on_foot::MIN_VISIBLE_DISTANCE,
            ..self
        }
    }
}

/// The camera probe against the collision world.
pub struct WorldProbe<'a> {
    pub world: &'a CollisionWorld,
    pub exclude: Option<RigidBodyHandle>,
    pub filter: Group,
}

impl CameraProbe for WorldProbe<'_> {
    fn probe(&mut self, origin: DVec3, direction: DVec3, max_distance: f64, radius: Option<f64>) -> Option<ProbeHit> {
        if !(max_distance > 0.0) {
            return None;
        }
        match radius {
            Some(r) => self.world.lens_cast(origin, direction, max_distance, r, self.filter, self.exclude).map(|(d, v)| ProbeHit { distance: d, soft: v }),
            None => self.world.lens_ray(origin, direction, max_distance, self.filter, self.exclude).map(|h| ProbeHit { distance: h.distance, soft: h.vehicle }),
        }
    }
}

/// Camera probe wrapper used during active elevator rides: when the cab doors are open
/// (`door_open > 0.5`), passes cleanly through the static shaft `door_face` barrier wall
/// strictly inside the open doorway aperture while keeping doorway piers, headers and all
/// other world geometry solid.
struct LiftDoorwayProbe<'a> {
    inner: WorldProbe<'a>,
    enclosure: Option<camera::CameraEnclosure>,
}

impl CameraProbe for LiftDoorwayProbe<'_> {
    fn probe(&mut self, origin: DVec3, direction: DVec3, max_distance: f64, radius: Option<f64>) -> Option<ProbeHit> {
        let Some(enc) = self.enclosure.filter(|e| e.door_open > 0.5) else {
            return self.inner.probe(origin, direction, max_distance, radius);
        };
        let mut cur_origin = origin;
        let mut rem = max_distance;
        let mut acc = 0.0;
        let r = radius.unwrap_or(0.0);
        for _ in 0..3 {
            let hit = self.inner.probe(cur_origin, direction, rem, radius)?;
            if hit.soft || !hit.distance.is_finite() {
                return Some(ProbeHit { distance: acc + hit.distance, soft: hit.soft });
            }
            let surface_pt = cur_origin + direction * (hit.distance + r);
            let local = enc.to_local(surface_pt);
            let on_open_doorway = (local.z - enc.half_depth).abs() <= 0.24
                && local.x.abs() <= enc.door_half_width
                && local.y >= -0.25
                && local.y <= enc.door_height;
            if !on_open_doorway {
                return Some(ProbeHit { distance: acc + hit.distance, soft: false });
            }
            let advance = hit.distance + r + 0.06;
            if advance >= rem {
                return None;
            }
            acc += advance;
            cur_origin += direction * advance;
            rem -= advance;
        }
        None
    }
}

/// One-use local checkpoint for an explicitly guarded, stationary on-foot
/// motion trial. This is not a portable or externally constructible state.
#[must_use]
pub struct OnFootAnchor {
    scope: std::sync::Arc<()>,
    character: crate::character::CharacterState,
    feet: DVec3,
    momentum: Momentum,
    yaw: f64,
    pitch: f64,
    facing_yaw: f64,
    sprint_held_s: f64,
    sprint: f64,
    ground_speed: f64,
    camera: OnFootCamera,
    camera_distance: f64,
    shake: camera::feel::Shake,
}

pub struct Player {
    /// The level velocity at which to step out of a swinging leaf's way, while no move key is held.
    pub give_way: DVec3,
    /// The last step could not: a wall, furniture or a drop.
    pub give_way_stuck: bool,
    /// A film's walker slides round someone it presses against. A player stops at them.
    pub slides_past_people: bool,
    pub character: Character,
    pub momentum: Momentum,
    /// Camera yaw, the JS convention: forward = (sin yaw, 0, cos yaw).
    pub yaw: f64,
    /// Positive looks down (the JS walk pitch).
    pub pitch: f64,
    pub facing_yaw: f64,
    pub sprint_held_s: f64,
    pub sprint: f64,
    pub ground_speed: f64,
    pub on_foot_cam: OnFootCamera,
    pub drive_cam: DriveCamera,
    /// (`--car-head-motion`) the driver's head on the car's motion.
    pub driver_head: camera::head::DriverHead,
    pub vehicles: Vec<Vehicle>,
    pub bicycles: Vec<crate::bicycle::Bicycle>,
    /// (`--walk-in-vehicles`, walk_in.rs) the vehicle walked in, and its doors.
    pub walk_in: crate::walk_in::WalkIn,
    pub(crate) bicycle_transfer: Option<crate::bicycle::Transfer>,
    pub spawn_config: VehicleConfig,
    pub mode: Mode,
    pub ticks: u64,
    /// A landmark lift ride in progress (`landing_doors == false`, lift.rs).
    pub lift: Option<crate::lift::LiftRide>,
    /// Interactive station elevator shaft states (`landing_doors == true`), aligned with `world.buildings.decks.shafts()`.
    pub lift_shafts: Vec<crate::lift::ShaftState>,
    /// Interactive shaft index whose cab/threshold currently supports the player (`None` when outside).
    pub active_lift_shaft: Option<u8>,
    /// Interactive shaft index whose cab/threshold currently supports the player (`None` when outside).
    /// (`--train-boarding`) the train cars about, as drawn this frame, and the one the body is in.
    train_cars: Vec<crate::train_cab::CarPose>,
    pub aboard: Option<crate::train_cab::Aboard>,
    /// Active weather physics conditions (default dry & calm).
    pub weather: crate::weather::WeatherPhysics,
    /// The swimming switches (`--swim-*`; all off: the swim as before) and
    /// what they read: the drawn sea and its clock (`--swim-waves`,
    /// `--swim-surge`), the surf's push (`--swim-surge`), the Golden Gate's
    /// tidal current now (m/s, + flood; `--swim-current`), set by the app.
    pub swim_options: crate::swim::SwimOptions,
    pub swim_water: Option<crate::swim::SwimWater>,
    pub swim_surge: Option<std::sync::Arc<dyn crate::swim::Surge>>,
    pub tide_mps: f64,
    /// The weather's share of a storm (0..1) for the surf's height (`--swim-surge`).
    pub swim_storm: f64,
    /// (`--swim-rocks`) the habitat's stones near the body as colliders.
    pub swim_rocks: Option<crate::swim::SwimRocks>,
    /// The swimmer between steps, and what its last step read of the water.
    pub swim: crate::swim::SwimState,
    pub swim_reading: crate::swim::Reading,
    pub(crate) swim_cam: crate::swim::SwimCamera,
    accumulator: f64,
    pub(crate) pending_vehicle_toggle: bool,
    /// Set only on a targeted tap. Survives frames without a fixed step.
    pub mount_target: Option<MountTarget>,
    pub(crate) pending_direction_shift: bool,
    /// (`latch_taps`) Jump, interact and lift-floor taps that arrived on a drawn frame with no
    /// fixed step, held for the next step.
    pending_jump: bool,
    pending_interact: bool,
    pending_lift_floor: u8,
    /// (eo-app `--latch-taps`; off: as before) Keep a Jump, interact or lift-floor tap until a
    /// fixed step runs, as the vehicle toggle is kept. Off, a tap on a drawn frame that runs no
    /// fixed step (any frame shorter than 1/60 s, so most frames above 60 fps) is dropped.
    pub latch_taps: bool,
    /// What the Jump input did, counted for play's `play-counters.json` (always counted).
    pub jump_counts: JumpCounts,
    pub(crate) last_camera_distance: f64,
    /// (eo-app `--no-player-interp` / `--no-motion-interp` leave it off: the newest step, as before)
    /// Draw the body and the cars at the frame's time: between their poses before and after the
    /// newest fixed step, by the part of a step the accumulator holds (`drawn_feet`,
    /// `drawn_vehicle_pose`; the cameras read them). Physics is unchanged. Off by default.
    pub step_blend: bool,
    blend: StepPoses,
    on_foot_trial: Option<std::sync::Arc<()>>,
    /// (eo-app `--camera-feel`, `--no-camera-shake`; off: the cameras as before, bit for bit)
    /// The drive camera's heading lag, lens spring and look-ahead (`DriveCamera::pose_feel`),
    /// and trauma shake on every camera, fed by the steps' hard landings and vehicle impacts.
    pub camera_feel: camera::feel::FeelSwitches,
    /// Where the lens is between the chase view and the eye (`camera::view_blend`); the host's.
    pub view_blend: Option<f64>,
    /// The walking head in first person, and where the feet were for it (the host's).
    pub head_bob: camera::HeadBob,
    pub head_bob_feet: Option<DVec3>,
    /// The head moves with the steps in first person (play; `--no-head-bob`).
    pub head_bob_on: bool,
    drive_feel: camera::feel::DriveFeel,
    drive_feel_body: Option<RigidBodyHandle>,
    shake: camera::feel::Shake,
}

/// (`camera_feel`) What a fixed step started from, for the trauma it adds.
#[derive(Clone, Copy, Debug)]
struct JoltStart {
    mode: Mode,
    body: Option<RigidBodyHandle>,
    velocity: DVec3,
    position: DVec3,
    grounded: bool,
    vertical_velocity: f64,
    /// Carried or floating (a lift ride, swimming): its landings are not falls.
    held: bool,
    /// The driven car's suspension lengths at its newest ray cast (NaN: off the ground), up to 8 wheels.
    wheels: [f64; 8],
}

/// (`Player::step_blend`) The poses before the newest fixed step.
#[derive(Clone, Debug, Default)]
struct StepPoses {
    /// `Player::ticks` when they were taken (the step after them ends at `tick + 1`).
    tick: u64,
    feet: Option<DVec3>,
    vehicles: Vec<(DVec3, DQuat)>,
}

/// (`Player::step_blend`) A body that moved further in one step than this was placed, not
/// driven (a teleport, a reset, entering or leaving a car): it is drawn where it is now.
const BLEND_JUMP_M: f64 = 3.0;
const BLEND_JUMP_RAD: f64 = 0.6;

/// Metres to the right at which the road steps up onto a kerb (`height`: the surface that
/// far to the right), found within 12 m.
fn kerb_right(height: impl Fn(f64) -> f64) -> Option<f64> {
    (6..240).map(|k| f64::from(k) * 0.05).find(|&s| (0.06..0.35).contains(&(height(s) - height(s - 0.1))))
}

impl Player {
    pub fn new(feet: DVec3, yaw: f64) -> Self {
        Self {
            give_way: DVec3::ZERO,
            give_way_stuck: false,
            character: Character::new(feet),
            momentum: Momentum::default(),
            yaw,
            pitch: 0.0,
            facing_yaw: yaw,
            sprint_held_s: 0.0,
            sprint: 0.0,
            ground_speed: 0.0,
            on_foot_cam: OnFootCamera::default(),
            drive_cam: DriveCamera::default(),
            driver_head: Default::default(),
            vehicles: vec![],
            bicycles: vec![],
            walk_in: Default::default(),
            bicycle_transfer: None,
            spawn_config: VehicleConfig::default(),
            mode: Mode::OnFoot,
            ticks: 0,
            lift: None,
            lift_shafts: Vec::new(),
            active_lift_shaft: None,
            slides_past_people: false,
            train_cars: Vec::new(),
            aboard: None,
            weather: crate::weather::WeatherPhysics::default(),
            swim_options: Default::default(),
            swim_water: None,
            swim_surge: None,
            tide_mps: 0.0,
            swim_storm: 0.0,
            swim_rocks: None,
            swim: Default::default(),
            swim_reading: Default::default(),
            swim_cam: Default::default(),
            accumulator: 0.0,
            pending_vehicle_toggle: false,
            mount_target: None,
            pending_direction_shift: false,
            pending_jump: false,
            pending_interact: false,
            pending_lift_floor: 0,
            latch_taps: false,
            jump_counts: JumpCounts::default(),
            last_camera_distance: camera::on_foot::walk_distance(), // walk_distance()
            step_blend: false,
            blend: StepPoses::default(),
            on_foot_trial: None,
            camera_feel: Default::default(),
            view_blend: None,
            head_bob: Default::default(),
            head_bob_feet: None,
            head_bob_on: false,
            drive_feel: Default::default(),
            drive_feel_body: None,
            shake: Default::default(),
        }
    }

    /// (`camera_feel`) The shake's trauma at the newest step, 0..1 (0 with the shake off).
    pub fn camera_trauma(&self) -> f64 {
        self.shake.trauma()
    }

    /// (`camera_feel`) The drive camera's springs (its heading lag, `DriveCamera::pose_feel`).
    pub fn drive_feel(&self) -> &camera::feel::DriveFeel {
        &self.drive_feel
    }

    /// (`camera_feel`) What this step starts from, for `jolt_trauma`.
    fn jolt_start(&self, world: &CollisionWorld) -> JoltStart {
        let body = match self.mode {
            Mode::OnFoot => None,
            Mode::Driving(i) => self.vehicles.get(i).map(|v| v.body),
            Mode::Cycling(i) => self.bicycles.get(i).map(|b| b.body),
            Mode::Boating(_) => self.piloted_boat(world).map(|b| b.body),
        };
        JoltStart {
            mode: self.mode,
            body,
            velocity: body.and_then(|b| world.physics.bodies.get(b)).map_or(DVec3::ZERO, |b| DVec3::from_array(b.linvel().to_array().map(f64::from))),
            position: self.position(world),
            grounded: self.character.grounded,
            vertical_velocity: self.character.vertical_velocity,
            held: self.lift.is_some() || self.active_lift_shaft.is_some() || self.is_swimming(world),
            wheels: self.wheel_lengths(),
        }
    }

    /// (`camera_feel`) The driven car's suspension lengths (NaN: a wheel off the ground or absent).
    fn wheel_lengths(&self) -> [f64; 8] {
        let mut out = [f64::NAN; 8];
        if let Mode::Driving(i) = self.mode
            && let Some(v) = self.vehicles.get(i)
        {
            for (o, w) in out.iter_mut().zip(v.controller.wheels()) {
                let r = w.raycast_info();
                if r.is_in_contact {
                    *o = f64::from(r.suspension_length);
                }
            }
        }
        out
    }

    /// (`camera_feel`) The trauma the step from `start` added: a hard landing on foot
    /// (`feel::landing_trauma`), the controlled vehicle's sudden speed change
    /// (`feel::impact_trauma`: a collision, a landing on its wheels), or a car's wheel struck up
    /// or dropped (`feel::kerb_trauma`: a kerb, a pothole). None when the step changed what the
    /// player controls (boarding, leaving) or placed the body.
    fn jolt_trauma(&self, world: &CollisionWorld, start: JoltStart) -> f64 {
        let dt = tuning::FIXED_STEP_S;
        if self.mode != start.mode {
            return 0.0;
        }
        match self.mode {
            Mode::OnFoot => {
                if start.grounded || !self.character.grounded || start.held || self.lift.is_some() || self.active_lift_shaft.is_some() || self.is_swimming(world) {
                    return 0.0;
                }
                // the speed it met the floor at: the step's start plus the gravity it took
                camera::feel::landing_trauma(tuning::GRAVITY_MPS2 * dt - start.vertical_velocity)
            }
            Mode::Driving(_) | Mode::Cycling(_) | Mode::Boating(_) => {
                let Some(body) = start.body.and_then(|b| world.physics.bodies.get(b)) else { return 0.0 };
                let velocity = DVec3::from_array(body.linvel().to_array().map(f64::from));
                let moved = self.position(world) - start.position;
                if (moved - (start.velocity + velocity) * (0.5 * dt)).length() > BLEND_JUMP_M {
                    return 0.0; // placed (a reset, a recovery), not driven
                }
                let kerb = match self.mode {
                    Mode::Driving(i) => {
                        let step = start.wheels.iter().zip(self.wheel_lengths()).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(a, b)| (b - a).abs()).fold(0.0, f64::max);
                        let v = &self.vehicles[i];
                        camera::feel::kerb_trauma(camera::feel::wheel_strike_speed(step, v.spec.wheel_radius, v.forward_speed(world), dt))
                    }
                    _ => 0.0,
                };
                camera::feel::impact_trauma(start.velocity, velocity, dt) + kerb
            }
        }
    }

    /// The drive camera at the frame's time: its return to centre and look-behind run on the
    /// fixed steps, so between them (a picture faster than 60 a second) they are carried on by
    /// the accumulator's part of a step instead of moving in jumps (`step_blend`; off: as kept).
    pub fn drawn_drive_cam(&self) -> DriveCamera {
        let mut cam = self.drive_cam.clone();
        if self.step_blend {
            cam.update(self.accumulator.clamp(0.0, tuning::FIXED_STEP_S), cam.look_behind);
        }
        cam
    }

    /// The driver's head at the frame's time, as the car is drawn.
    pub fn drawn_driver_head(&self) -> camera::head::HeadPose {
        self.driver_head.drawn(self.step_alpha())
    }

    /// (`step_blend`) The part of a fixed step the accumulator holds past the newest step, 0..1:
    /// the frame is drawn that far from the poses before the newest step to the poses after it
    /// (up to a step behind the physics). None with `step_blend` off.
    pub fn step_alpha(&self) -> Option<f64> {
        self.step_blend.then(|| (self.accumulator / tuning::FIXED_STEP_S).clamp(0.0, 1.0))
    }

    /// `step_alpha`, when the poses before the newest step were taken right before it.
    fn blend_alpha(&self) -> Option<f64> {
        self.step_alpha().filter(|_| self.blend.feet.is_some() && self.ticks == self.blend.tick.wrapping_add(1))
    }

    /// (`--train-boarding`) The cars about the body, posed as this frame draws
    /// them. Once a frame, before the steps. A body aboard goes with its car,
    /// and turns as it turns; a car not in the list keeps its last pose.
    pub fn set_train_cars(&mut self, cars: Vec<crate::train_cab::CarPose>) {
        if let Some(a) = &mut self.aboard
            && let Some(car) = cars.iter().find(|c| c.id == a.car.id)
        {
            let turn = (car.heading() - a.car.heading() + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
            a.car = car.clone();
            self.yaw += turn;
            self.facing_yaw += turn;
            let (s, c) = turn.sin_cos();
            (self.momentum.vx, self.momentum.vz) = (self.momentum.vx * c + self.momentum.vz * s, self.momentum.vz * c - self.momentum.vx * s);
            let feet = a.feet();
            self.character.teleport_feet(feet);
        }
        self.train_cars = cars;
    }

    /// (`--train-boarding`) The walk of a body aboard, in its car's frame.
    fn walk_in_train(&mut self, lx: f64, lz: f64, m: f64, dx: f64, dz: f64, aim: bool, dt: f64) -> Option<crate::character::FloorStep> {
        let a = self.aboard.as_mut()?;
        let on = a.step(DVec3::new(dx, 0.0, dz), dt);
        let (feet, relative) = (a.feet(), a.car.rotation * (a.local - a.before));
        if !on {
            self.aboard = None;
        }
        self.character.teleport_feet(feet);
        self.character.vertical_velocity = 0.0;
        self.character.support_velocity = DVec3::ZERO;
        self.character.grounded = true;
        self.finish_walk_locomotion(relative, feet, lx, lz, m, dx, dz, false, aim, dt);
        None
    }

    /// The feet drawn at the frame's time (`step_blend`; off: the feet).
    pub fn drawn_feet(&self) -> DVec3 {
        // aboard, between the steps' places in the car, on the car as drawn
        if let Some(a) = &self.aboard {
            let t = self.step_alpha().unwrap_or(1.0);
            return a.car.to_world(a.before.lerp(a.local, t));
        }
        let now = self.character.feet();
        // The trial presents one exact fixed-step pose per accepted frame.
        // Keep the ordinary shared interpolation clock for the vehicles.
        if self.on_foot_trial.is_some() {
            return now;
        }
        match (self.blend_alpha(), self.blend.feet) {
            (Some(a), Some(before)) if before.distance(now) < BLEND_JUMP_M => before.lerp(now, a),
            _ => now,
        }
    }

    /// Car `i`'s body pose drawn at the frame's time (`step_blend`; off: `Vehicle::pose`).
    pub fn drawn_vehicle_pose(&self, i: usize, world: &CollisionWorld) -> (DVec3, DQuat) {
        let (p, r) = self.vehicles[i].pose(world);
        match (self.blend_alpha(), self.blend.vehicles.get(i)) {
            (Some(a), Some(&(bp, br))) if bp.distance(p) < BLEND_JUMP_M && br.angle_between(r) < BLEND_JUMP_RAD => (bp.lerp(p, a), br.slerp(r, a)),
            _ => (p, r),
        }
    }

    /// Car `i`'s road datum drawn at the frame's time (`step_blend`; off: `Vehicle::datum`).
    pub fn drawn_vehicle_datum(&self, i: usize, world: &CollisionWorld) -> DVec3 {
        let (p, r) = self.drawn_vehicle_pose(i, world);
        p - r * DVec3::new(0.0, self.vehicles[i].spec.height / 2.0, 0.0)
    }

    /// Update the weather physics applied during `fixed_step` (wet grip,
    /// standing puddles and wind forces).
    pub fn set_weather(&mut self, weather: crate::weather::WeatherPhysics) {
        self.weather = weather;
    }

    /// The drawn sea the swimmer floats on (`--swim-waves`, `--swim-surge`) at
    /// the water's clock `clock` (s): a new sea starts at the clock; the same
    /// sea keeps its own clock, advanced a fixed step each step, unless it is
    /// more than 0.1 s from the water's (as the moored boats keep theirs).
    pub fn set_swim_water(&mut self, sea: std::sync::Arc<crate::harbour::Sea>, clock: f64) {
        match &mut self.swim_water {
            Some(w) if std::sync::Arc::ptr_eq(&w.sea, &sea) => {
                if (w.time - clock).abs() > 0.1 {
                    w.time = clock;
                }
            }
            // a new sea (a new plan) takes over once its grids about now are built (its
            // read never waits then), the old one carrying the body meanwhile
            Some(_) => {
                let f = self.character.feet();
                if sea.try_sample(f.x, f.z, clock).is_some() {
                    self.swim_water = Some(crate::swim::SwimWater { sea, time: clock });
                }
            }
            None => self.swim_water = Some(crate::swim::SwimWater { sea, time: clock }),
        }
    }

    /// Park beside the walker, following the supporting floor to the requested spot.
    pub fn spawn_vehicle(&mut self, world: &mut CollisionWorld, x: f64, z: f64, yaw: f64) -> usize {
        let y = world.surface_beside(self.character.feet(), x, z);
        self.spawn_vehicle_on(world, DVec3::new(x, y, z), yaw)
    }

    /// Where a car of `config` put at (x, z) heading `yaw` can stand: the first spot along that
    /// heading, from the one asked outward to 24 m each way, whose body, tilted with the road,
    /// meets no wall, tree or car. None: no such spot; the caller keeps the one asked.
    /// (Parked cars of the streets stand down for the player's car and are not looked at.)
    /// What was just loaded is met only after a physics step (`step_physics`).
    pub fn free_car_spot(&self, world: &CollisionWorld, config: VehicleConfig, x: f64, z: f64, yaw: f64) -> Option<DVec3> {
        let spec = config.spec();
        let from = self.character.feet();
        // over the kerbs and the road's own roll
        const UNDER_M: f64 = 0.45;
        let half_y = ((spec.height - UNDER_M) * 0.5).max(0.2);
        let body = Cuboid::new(Vector::new((spec.width * 0.5 + 0.15) as f32, half_y as f32, (spec.length * 0.5 + 0.25) as f32));
        let filter = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, layer::WORLD | layer::VEHICLE, InteractionTestMode::And));
        // parked: the right-hand wheels a hand's width from the right-hand kerb, where there is one
        let right = (-yaw.cos(), yaw.sin());
        let kerb_at = |px: f64, pz: f64| kerb_right(|s| world.surface_beside(from, px + right.0 * s, pz + right.1 * s));
        /// Tyre's outer half width past the wheel's middle, and the gap kept to the kerb, m.
        const TYRE_M: f64 = 0.11;
        const KERB_GAP_M: f64 = 0.22;
        (0..=24).flat_map(|k| if k == 0 { vec![0.0] } else { vec![f64::from(k), -f64::from(k)] }).find_map(|along| {
            let (mut px, mut pz) = (x + yaw.sin() * along, z + yaw.cos() * along);
            if let Some(kerb) = kerb_at(px, pz) {
                // (the step is found 0.05 to 0.1 m past the kerb's face)
                let over = kerb - 0.07 - (spec.track_front * 0.5 + TYRE_M + KERB_GAP_M);
                px += right.0 * over;
                pz += right.1 * over;
            }
            let y = world.surface_beside(from, px, pz);
            if !y.is_finite() || (y - from.y).abs() > 4.0 {
                return None;
            }
            let datum = DVec3::new(px, y, pz);
            let (_, rot) = spec.ground_pose(world, datum, yaw);
            let centre = datum + rot * DVec3::new(0.0, UNDER_M + half_y, 0.0);
            let pose = Pose::from_parts(Vector::new(centre.x as f32, centre.y as f32, centre.z as f32), rapier3d::math::Rotation::from_array(rot.as_quat().to_array()));
            world.physics.intersect_shape(pose, &body, filter).next().is_none().then_some(datum)
        })
    }

    /// Place a sedan on the surface nearest below `from` (x, reference
    /// height, z): `CollisionWorld::surface_below` (`surface_y` on one level).
    pub fn spawn_vehicle_below(&mut self, world: &mut CollisionWorld, from: DVec3, yaw: f64) -> usize {
        let y = world.surface_below(from.x, from.z, from.y);
        self.spawn_vehicle_on(world, DVec3::new(from.x, y, from.z), yaw)
    }

    fn spawn_vehicle_on(&mut self, world: &mut CollisionWorld, datum: DVec3, yaw: f64) -> usize {
        let v = Vehicle::spawn(world, self.spawn_config.spec(), datum, yaw);
        self.vehicles.push(v);
        self.vehicles.len() - 1
    }

    /// (`--npc-interact`) Spawn a vehicle with `config` at `datum` and `yaw` (a car the
    /// player took from the simulation, its body class kept).
    pub fn spawn_vehicle_with_config(&mut self, world: &mut CollisionWorld, config: VehicleConfig, datum: DVec3, yaw: f64) -> usize {
        let v = Vehicle::spawn(world, config.spec(), datum, yaw);
        self.vehicles.push(v);
        self.vehicles.len() - 1
    }

    /// Take the player's last car out of the world with its crash record. Its index names a car
    /// everywhere, so only the last can go. False when there is none or the player sits in it.
    pub fn remove_last_vehicle(&mut self, world: &mut CollisionWorld) -> bool {
        let Some(last) = self.vehicles.len().checked_sub(1).filter(|&i| self.mode != Mode::Driving(i)) else { return false };
        let car = self.vehicles.remove(last);
        world.physics.remove_body(car.body);
        world.damage.forget_player_car(last);
        true
    }

    /// Take every car but `i` out of the world, with their bodies and crash records; `i` becomes
    /// the player's only car, index 0, and stays sat in if it was. How many went.
    pub fn keep_only(&mut self, world: &mut CollisionWorld, i: usize) -> usize {
        let len = self.vehicles.len();
        if i >= len {
            return 0;
        }
        for (k, car) in self.vehicles.iter().enumerate() {
            if k != i {
                world.physics.remove_body(car.body);
            }
        }
        world.damage.keep_only_player_car(i, len);
        let car = self.vehicles.swap_remove(i);
        self.vehicles = vec![car];
        if self.mode == Mode::Driving(i) {
            self.mode = Mode::Driving(0);
        }
        len - 1
    }

    /// The feet (on foot, and the body in the seat when driving): what the app's feeds read.
    pub fn position_now(&self) -> DVec3 {
        self.character.feet()
    }

    /// The feet on foot, the road datum when driving, or the hull waterline.
    pub fn position(&self, world: &CollisionWorld) -> DVec3 {
        match self.mode {
            Mode::OnFoot => self.character.feet(),
            Mode::Driving(i) => self.vehicles[i].datum(world),
            Mode::Cycling(i) => self.bicycles[i].datum,
            Mode::Boating(_) => self.piloted_boat(world).map_or(self.character.feet(), |boat| boat.position),
        }
    }

    /// Look input (applied per drawn frame, as the JS does).
    pub fn look(&mut self, look_yaw: f64, look_pitch: f64) {
        match self.mode {
            Mode::OnFoot => {
                self.yaw = (self.yaw + look_yaw).sin().atan2((self.yaw + look_yaw).cos());
                self.pitch = (self.pitch + look_pitch).clamp(camera::WALK_PITCH_MIN, camera::WALK_PITCH_MAX);
            }
            Mode::Driving(_) | Mode::Boating(_) | Mode::Cycling(_) => self.drive_cam.apply_look(look_yaw, look_pitch),
        }
    }

    /// Advance by a drawn frame's time: whole fixed steps, the remainder kept.
    /// Taps (jump, vehicle toggle) act on the first step only. Returns steps run.
    pub fn advance(&mut self, world: &mut CollisionWorld, input: &StepInput, frame_dt: f64) -> usize {
        self.accumulator += frame_dt.clamp(0.0, 0.25);
        let mut n = 0;
        self.pending_vehicle_toggle |= input.vehicle_toggle;
        self.pending_direction_shift |= input.shift_direction && matches!(self.mode, Mode::Driving(_));
        let mut i = *input;
        // (`latch_taps`) a swimmer's Jump is held, not tapped (eo-app ORs the held key into it
        // while swimming): it rises on every step it is down and is not latched, so a release
        // never leaves a rise step behind
        let swimming = input.jump && self.is_swimming(world);
        let latched_before = self.pending_jump;
        if self.latch_taps {
            // (`latch_taps`) a tap waits for the next step; the first step takes it
            self.pending_jump |= input.jump && !swimming;
            self.pending_interact |= input.interact;
            if input.lift_floor != 0 {
                self.pending_lift_floor = input.lift_floor;
            }
        }
        let mut first = true;
        while self.accumulator >= tuning::FIXED_STEP_S - 1e-9 {
            self.accumulator -= tuning::FIXED_STEP_S;
            i.vehicle_toggle = std::mem::take(&mut self.pending_vehicle_toggle);
            i.shift_direction = std::mem::take(&mut self.pending_direction_shift);
            if self.latch_taps && first {
                let from_latch = std::mem::take(&mut self.pending_jump);
                self.jump_counts.taken_from_latch += u64::from(from_latch && latched_before);
                i.jump |= from_latch;
                i.interact |= std::mem::take(&mut self.pending_interact);
                let floor = std::mem::take(&mut self.pending_lift_floor);
                if i.lift_floor == 0 {
                    i.lift_floor = floor;
                }
            }
            first = false;
            self.fixed_step(world, &i);
            i.jump = i.jump && input.jump && self.is_swimming(world);
            i.interact = false;
            i.lift_floor = 0;
            n += 1;
        }
        if !self.pending_vehicle_toggle { self.mount_target = None; }
        if input.jump && !swimming {
            self.jump_counts.inputs += 1;
            self.jump_counts.inputs_on_stepless_frames += u64::from(n == 0);
            self.jump_counts.latched_on_stepless_frames += u64::from(n == 0 && self.pending_jump);
        }
        n
    }

    /// Discard local input when play loses focus or controls change hands.
    pub fn clear_pending_taps(&mut self) {
        self.clear_vehicle_toggle();
        self.pending_direction_shift = false;
        self.clear_latched_taps();
    }

    /// Cancel a deferred F press when a local animation handles the action.
    pub fn clear_vehicle_toggle(&mut self) {
        self.pending_vehicle_toggle = false;
        self.mount_target = None;
    }

    /// (`latch_taps`) Drop latched Jump, interact and lift-floor taps (pause, photo mode, a
    /// local animation taking the body).
    pub fn clear_latched_taps(&mut self) {
        self.pending_jump = false;
        self.pending_interact = false;
        self.pending_lift_floor = 0;
        // (`Character::jump_assist`) a Jump held for a landing is a kept tap too
        self.character.clear_jump_buffer();
    }

    /// Whether an owner has armed a local on-foot motion trial. During the
    /// trial the actor's drawable feet come from the newest fixed step.
    pub fn on_foot_trial_active(&self) -> bool {
        self.on_foot_trial.is_some()
    }

    /// The caller must hold the offscreen, paused, exclusively controlled city
    /// view. Independently require a clear standing capsule on fixed support.
    fn trial_footing(world: &CollisionWorld, feet: DVec3, center: DVec3) -> bool {
        let reach = tuning::capsule::CONTROLLER_OFFSET_M + tuning::kerb::GROUND_CONTACT_TOLERANCE_M;
        if !feet.is_finite() || !center.is_finite()
            || world.ground.water_column(feet.x, feet.z).is_some_and(|(_, surface)| surface >= feet.y)
        {
            return false;
        }
        let Some(hit) = world.raycast(
            feet + DVec3::Y * reach, DVec3::NEG_Y, 2.0 * reach, Character::filter(), None,
        ) else { return false };
        let Some(floor) = world.physics.colliders.get(hit.collider) else { return false };
        if !hit.distance.is_finite() || hit.distance < 0.0 || hit.distance > 2.0 * reach
            || !hit.normal.is_finite() || !hit.point.is_finite()
            || hit.normal.y < tuning::capsule::MAX_SLOPE_DEGREES.to_radians().cos()
            || !floor.collision_groups().memberships.intersects(layer::WORLD | layer::STREET)
            || floor.parent().is_some_and(|parent|
                !world.physics.bodies.get(parent).is_some_and(|body| body.is_fixed()))
        {
            return false;
        }
        let shape = Capsule::new_y(tuning::capsule::HALF_HEIGHT_M as f32, tuning::capsule::RADIUS_M as f32);
        let pose = Pose::from_translation(Vector::new(center.x as f32, center.y as f32, center.z as f32));
        let filter = QueryFilter::default().groups(InteractionGroups::new(
            Group::ALL, Character::filter(), InteractionTestMode::And,
        ));
        world.physics.intersect_shape(pose, &shape, filter).next().is_none()
    }

    fn trial_on_foot(&self) -> bool {
        let support = self.character.support_velocity;
        self.mode == Mode::OnFoot && self.lift.is_none()
            && support.is_finite() && support.length() <= 1e-6
            && self.active_lift_shaft.is_none()
            && self.swim == crate::swim::SwimState::default()
            && self.character.grounded && !self.character.crouched
    }

    /// Save the owner's local actor and establish a deterministic idle pose
    /// without resetting the world's ticks, accumulator, contacts or vehicles.
    /// Use the returned anchor once to finish the trial.
    pub fn arm_on_foot_trial(&mut self, world: &CollisionWorld) -> Option<OnFootAnchor> {
        let state = self.character.state();
        let feet = self.character.feet();
        if self.on_foot_trial.is_some() || !self.trial_on_foot()
            || self.has_pending_local_taps() || self.is_swimming(world)
            || state.half_height != tuning::capsule::HALF_HEIGHT_M
            || ![self.yaw, self.pitch, self.facing_yaw, self.last_camera_distance]
                .into_iter().all(f64::is_finite)
            || self.last_camera_distance <= 0.0
            || ![self.momentum.vx, self.momentum.vz, state.vertical_velocity,
                self.ground_speed, self.sprint, self.sprint_held_s]
                .into_iter().all(|v| v.is_finite() && v.abs() <= 1e-3)
            || ![self.momentum.ax, self.momentum.az].into_iter()
                .all(|v| v.is_finite() && v.abs() <= 1e-2)
            || !Self::trial_footing(world, feet, self.character.position)
        {
            return None;
        }
        let scope = std::sync::Arc::new(());
        let anchor = OnFootAnchor {
            scope: scope.clone(),
            character: state, feet, momentum: self.momentum.clone(),
            yaw: self.yaw, pitch: self.pitch, facing_yaw: self.facing_yaw,
            sprint_held_s: self.sprint_held_s, sprint: self.sprint,
            ground_speed: self.ground_speed,
            camera: self.on_foot_cam.clone(), camera_distance: self.last_camera_distance,
            shake: self.shake,
        };
        self.character.stand_at(feet);
        let mut normalized = self.character.state();
        // Preserve exact stored coordinates instead of doing a feet/center
        // floating-point round trip. Only the local transient state resets.
        normalized.position = state.position;
        normalized.grounded = true;
        normalized.coyote_steps = 0;
        normalized.jump_buffer_steps = 0;
        self.character.set_state(&normalized);
        self.momentum.reset();
        self.facing_yaw = self.yaw;
        self.sprint_held_s = 0.0;
        self.sprint = 0.0;
        self.ground_speed = 0.0;
        let close_follow = self.on_foot_cam.close_follow;
        self.on_foot_cam = OnFootCamera::default();
        self.on_foot_cam.close_follow = close_follow;
        self.last_camera_distance = camera::on_foot::walk_distance();
        self.shake = Default::default();
        self.on_foot_trial = Some(scope);
        Some(anchor)
    }

    /// Consume the checkpoint, after pausing the trial. If the anchor is now
    /// occupied, unsupported, or outside the requested short-walk radius,
    /// return to the ordinary controller at its current position.
    pub fn restore_on_foot_trial(&mut self, world: &CollisionWorld, anchor: OnFootAnchor) -> bool {
        if !self.on_foot_trial.as_ref().is_some_and(|scope| std::sync::Arc::ptr_eq(scope, &anchor.scope)) {
            return false;
        }
        self.on_foot_trial = None;
        let distance = self.character.feet().distance(anchor.feet);
        if !self.trial_on_foot() || self.has_pending_local_taps() || self.is_swimming(world)
            || !distance.is_finite() || distance > 3.0
            || !Self::trial_footing(world, anchor.feet, DVec3::from_array(anchor.character.position))
        {
            return false;
        }
        self.character.stand_at(anchor.feet);
        self.character.set_state(&anchor.character);
        self.momentum = anchor.momentum;
        self.yaw = anchor.yaw;
        self.pitch = anchor.pitch;
        self.facing_yaw = anchor.facing_yaw;
        self.sprint_held_s = anchor.sprint_held_s;
        self.sprint = anchor.sprint;
        self.ground_speed = anchor.ground_speed;
        self.on_foot_cam = anchor.camera;
        self.last_camera_distance = anchor.camera_distance;
        self.shake = anchor.shake;
        // Do not interpolate the restored body from its later position.
        // Retain the shared step stamp and vehicle interpolation poses.
        if let Some(feet) = &mut self.blend.feet {
            *feet = anchor.feet;
        }
        true
    }

    /// End a trial without moving the player (for a rejected checkpoint or
    /// lost owner). Ordinary interpolation resumes immediately.
    pub fn cancel_on_foot_trial(&mut self) {
        self.on_foot_trial = None;
    }

    /// Time drawn but not yet stepped, seconds (less than one fixed step between frames).
    pub fn accumulator_s(&self) -> f64 {
        self.accumulator
    }

    /// (`latch_taps`) Whether a Jump tap waits for the next fixed step.
    pub fn jump_latched(&self) -> bool {
        self.pending_jump
    }

    /// Any local tap the next fixed step can still consume, including a
    /// jump the character buffered before landing. This does not drain input.
    pub fn has_pending_local_taps(&self) -> bool {
        self.pending_vehicle_toggle
            || self.pending_direction_shift
            || self.pending_jump
            || self.pending_interact
            || self.pending_lift_floor != 0
            || self.character.state().jump_buffer_steps > 0
    }

    /// One 1/60 s step of the player and the physics world.
    pub fn fixed_step(&mut self, world: &mut CollisionWorld, input: &StepInput) {
        if self.step_blend {
            // (`step_blend`) the poses this step starts from
            self.blend.tick = self.ticks;
            self.blend.feet = Some(self.character.feet());
            self.blend.vehicles.clear();
            self.blend.vehicles.extend(self.vehicles.iter().map(|v| v.pose(world)));
        }
        let dt = tuning::FIXED_STEP_S;
        let previous = world.water_motion.take();
        if self.swim_options.rigid_bodies || self.swim_options.motion {
            let mut water = previous.unwrap_or_default();
            water.advance(self, world, dt);
            world.water_motion = Some(water);
        }
        // (`camera_feel` with the shake) the trauma this step adds, measured across it
        let jolt = self.camera_feel.shaking().then(|| self.jolt_start(world));
        self.fixed_step_inner(world, input, dt);
        if let Some(start) = jolt {
            self.shake.decay(dt);
            let trauma = self.jolt_trauma(world, start);
            self.shake.add(trauma);
        }
        // the swimmer's sea clock moves on with the step (swim.rs)
        if let Some(w) = &mut self.swim_water {
            w.time += dt;
        }
        // (`--swim-rocks`) the drawn stones near a body in the water, for the steps that follow
        if let Some(rocks) = &mut self.swim_rocks {
            let feet = self.character.feet();
            let near = self.swim_options.rocks && self.mode == Mode::OnFoot && world.ground.water_column(feet.x, feet.z).is_some();
            rocks.stream(&mut world.physics, feet, near);
        }
    }

    fn fixed_step_inner(&mut self, world: &mut CollisionWorld, input: &StepInput, dt: f64) {
        if !world.lockstep {
            let start = self.position(world);
            let (end, radius) = match self.mode {
                Mode::OnFoot => {
                    let vel = DVec3::new(
                        self.character.support_velocity.x + self.momentum.vx,
                        self.character.support_velocity.y + self.character.vertical_velocity,
                        self.character.support_velocity.z + self.momentum.vz,
                    );
                    (
                        start + vel * dt,
                        tuning::capsule::RADIUS_M + speed::SPRINT_MPS * dt,
                    )
                }
                Mode::Driving(i) => {
                    let car = &self.vehicles[i];
                    let velocity = world.physics.bodies[car.body].linvel().to_array().map(f64::from);
                    (
                        start + DVec3::from_array(velocity) * dt,
                        car.spec.length.hypot(car.spec.width) * 0.5,
                    )
                }
                Mode::Cycling(i) => {
                    let bike = &self.bicycles[i];
                    let velocity = world.physics.bodies[bike.body].linvel().to_array().map(f64::from);
                    (start + DVec3::from_array(velocity) * dt, crate::bicycle::FRONT_AXLE_Z + crate::bicycle::WHEEL_RADIUS)
                }
                Mode::Boating(_) => self.piloted_boat(world).map_or(
                    (start, tuning::capsule::RADIUS_M),
                    |boat| (start + boat.velocity * dt, boat.hull.loa.hypot(boat.hull.beam) * 0.5),
                ),
            };
            world.prepare_support(start, end, radius);
        }
        for (i, bike) in self.bicycles.iter().enumerate() {
            if self.mode != Mode::Cycling(i) { bike.stream_parked(world); }
        }
        // Interactive free-walk station elevators (`landing_doors == true`): zero forced boarding,
        // zero locked controls! Pressing E outside calls the cab & opens doors while keeping normal
        // WASD; inside the cab, 1/2/3 or E selects a destination floor while keeping full WASD.
        self.ensure_lift_shafts(world);
        let handled_interactive_lift = self.step_interactive_lifts(world, input);
        // Legacy tower lifts (`landing_doors == false`, e.g. Coit / Salesforce / Transamerica):
        // interact at a stop starts the automated LiftRide between bottom and top.
        if !handled_interactive_lift && input.interact && self.mode == Mode::OnFoot {
            let decks = &world.buildings.decks;
            match self.lift {
                None => {
                    if let Some((i, up)) = Self::tower_stop_near(decks, self.character.feet()) {
                        self.lift = Some(crate::lift::LiftRide { lift: i as u32, up, step: 0 });
                        self.momentum.reset();
                    }
                }
                Some(r) => {
                    if let Some(other) = crate::lift::retarget(&decks.lifts, r) {
                        self.lift = Some(other);
                    }
                }
            }
        }
        if let Some(mut r) = self.lift {
            r.step += 1;
            let mut done = true;
            if let Some(l) = world.buildings.decks.lifts.get(r.lift as usize) {
                let (feet, facing_yaw) = crate::lift::body(world, l, r, self.character.feet(), self.facing_yaw);
                self.character.teleport_feet(feet);
                self.facing_yaw = facing_yaw;
                done = r.step >= crate::lift::ride_steps(l);
            }
            self.momentum.reset();
            self.sprint_held_s = 0.0;
            self.sprint = 0.0;
            self.ground_speed = 0.0;
            self.lift = (!done).then_some(r);
            for v in &mut self.vehicles {
                v.park_with_weather(world, &self.weather);
            }
            world.damage.name_player_cars(&world.physics, &self.vehicles);
            world.step_physics();
            for bike in &mut self.bicycles { bike.sync(world); }
            self.ticks += 1;
            return;
        }
        if input.vehicle_toggle {
            match self.mode {
                Mode::OnFoot => {
                    if !self.try_board_boat(world) && self.aboard_boat(world).is_none() && !self.try_mount_bicycle(world) {
                        self.try_enter(world);
                    }
                }
                Mode::Driving(_) => {
                    self.try_exit(world);
                }
                Mode::Cycling(i) => self.try_leave_bicycle(world, i),
                Mode::Boating(_) => {
                    self.try_leave_boat(world);
                }
            }
        }
        let mut floor = None;
        if self.swim_options.stateful() && self.mode == Mode::OnFoot {
            crate::swim::update_active(self, world);
        }
        match self.mode {
            Mode::OnFoot => {
                if self.riding() {
                    // (`--walk-in-vehicles`) walked in the vehicle's frame, after the physics
                } else if self.is_swimming(world) {
                    self.swim_step(world, input, dt);
                } else {
                    floor = self.walk_step(world, input, dt);
                    self.character.apply_pedestrian_pushes(world); // (`--npc-interact`; nothing queued without it)
                }
                for v in &mut self.vehicles {
                    v.park_with_weather(world, &self.weather);
                }
            }
            Mode::Driving(i) => {
                world.damage.follow_crashes(&mut self.vehicles);
                let wx = self.weather;
                for (k, v) in self.vehicles.iter_mut().enumerate() {
                    if k == i {
                        let (throttle, brake) = match (input.keyboard_forward, input.keyboard_reverse) {
                            (true, true) => (0.0, 1.0),
                            (false, false) => {
                                if input.shift_direction && !input.vehicle_toggle {
                                    v.toggle_drive_direction(world);
                                }
                                if input.gamepad {
                                    v.pad_pedals(world, input.throttle, input.brake)
                                } else {
                                    (input.throttle, input.brake)
                                }
                            }
                            _ if input.brake > 0.0 => (0.0, input.brake),
                            _ => v.keyboard_pedals(world, input.keyboard_reverse),
                        };
                        let steer = if input.gamepad && input.analog_steer {
                            input.steer * v.steering_limit(world, true)
                        } else {
                            input.steer
                        };
                        v.pre_step_with_weather(world, steer, throttle, brake, input.handbrake, input.analog_steer, &wx);
                        v.drive_instruments(world);
                    } else {
                        v.park_with_weather(world, &wx);
                    }
                }
            }
            Mode::Cycling(i) => {
                for v in &mut self.vehicles { v.park_with_weather(world, &self.weather); }
                self.cycle_step(world, input, i);
            }
            Mode::Boating(i) => {
                for v in &mut self.vehicles {
                    v.park_with_weather(world, &self.weather);
                }
                self.steer_boat(world, input, i);
            }
        }
        world.damage.name_player_cars(&world.physics, &self.vehicles);
        world.step_physics();
        for bike in &mut self.bicycles { bike.sync(world); }
        if let Some(floor) = floor { floor.finish(&mut self.character, world); }
        self.walk_in_step(world, input, dt);
        match self.mode {
            Mode::Driving(i) => {
                // The body rides in the seat.
                let d = self.vehicles[i].datum(world);
                self.character.teleport_feet(d);
                self.momentum.reset();
                self.drive_cam.update(dt, input.look_behind);
                if camera::head::motion() {
                    let b = &world.physics.bodies[self.vehicles[i].body];
                    let (v, w) = (b.linvel(), b.angvel());
                    let motion = camera::head::CarMotion {
                        car: i,
                        velocity: DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z)),
                        rotation: self.vehicles[i].pose(world).1,
                        spin: DVec3::new(f64::from(w.x), f64::from(w.y), f64::from(w.z)),
                    };
                    self.driver_head.step(&motion, &camera::head::tune(), dt);
                }
            }
            Mode::Boating(_) => self.follow_boat(world, dt, input.look_behind),
            Mode::Cycling(i) => self.follow_bicycle(world, i, input.look_behind),
            Mode::OnFoot => self.driver_head.reset(),
        }
        self.ticks += 1;
    }

    pub fn is_swimming(&self, world: &CollisionWorld) -> bool {
        if self.swim_options.stateful() {
            // (`--swim-*`) kept from step to step (swim.rs `update_active`)
            return self.mode == Mode::OnFoot && self.lift.is_none() && self.swim.active;
        }
        let feet = self.character.feet();
        self.mode == Mode::OnFoot && self.lift.is_none() && world.ground.water_column(feet.x, feet.z)
            .is_some_and(|(floor, surface)| surface - floor > 1.22 && feet.y <= surface - 1.09 && feet.y >= floor - 0.35)
            && self.aboard_boat(world).is_none()
    }

    fn swim_step(&mut self, world: &CollisionWorld, input: &StepInput, dt: f64) {
        let feet = self.character.feet();
        if self.swim_options.stateful() {
            crate::swim::step(self, world, input, dt);
            self.momentum.reset();
            self.sprint_held_s = 0.;
            self.sprint = 0.;
            self.ground_speed = self.character.feet().distance(feet) / dt;
            let v = self.swim.stroke;
            let heading = if self.swim_options.motion && v.x.hypot(v.z) > 0.2 { v.x.atan2(v.z) } else { self.yaw };
            let turn = heading - self.facing_yaw;
            self.facing_yaw = if self.swim_options.motion {
                self.facing_yaw + turn.sin().atan2(turn.cos()).clamp(-4.0 * dt, 4.0 * dt)
            } else { heading };
            return;
        }
        let (x, z) = momentum::stick_world(input.move_x, input.move_y * self.pitch.cos(), self.yaw);
        let vertical = f64::from(input.jump as u8) - f64::from(input.crouch as u8) - input.move_y * self.pitch.sin();
        let speed = if input.sprint { 2.3 } else { 1.35 };
        let mut delta = DVec3::new(x, vertical, z).clamp_length_max(1.) * speed * dt;
        if let Some((floor, surface)) = world.ground.water_column(feet.x + delta.x, feet.z + delta.z) {
            delta.y = (feet.y + delta.y).clamp(floor + 0.03, (surface - 1.10).max(floor + 0.03)) - feet.y;
        }
        self.character.swim(world, delta, dt);
        self.momentum.reset();
        self.sprint_held_s = 0.;
        self.sprint = 0.;
        self.ground_speed = self.character.feet().distance(feet) / dt;
        self.facing_yaw = self.yaw;
    }

    fn walk_step(&mut self, world: &CollisionWorld, input: &StepInput, dt: f64) -> Option<crate::character::FloorStep> {
        let (mut lx, mut lz) = momentum::stick_world(input.move_x, input.move_y, self.yaw);
        let m = lx.hypot(lz);
        if m > 1.0 {
            lx /= m;
            lz /= m;
        }
        // pressed against someone, a film's walk slides round them instead of sticking
        let push = lx.hypot(lz);
        if self.slides_past_people && push > 0.05 {
            let people = crate::people_contact::people_about(world, self.character.feet(), 1.0);
            let way = crate::people_contact::slide_past(glam::DVec2::new(lx, lz) / push, &people);
            (lx, lz) = (way.x * push, way.y * push);
        }
        let _ = self.character.set_crouched(world, input.crouch);
        let crouched = self.character.crouched;
        let sprint_forward = lx * self.yaw.sin() + lz * self.yaw.cos();
        let eligible = input.sprint && !crouched && !input.aim && sprint_forward > speed::SPRINT_MIN_FORWARD && self.ground_speed > speed::RUN_MPS * 0.8;
        self.sprint_held_s = if eligible { self.sprint_held_s + dt } else { 0.0 };
        let blend = ((self.sprint_held_s - speed::SPRINT_BUILD_S) / speed::SPRINT_RAMP_S).clamp(0.0, 1.0);
        self.sprint = blend * blend * (3.0 - 2.0 * blend);
        let target_speed = if crouched || input.aim {
            speed::CROUCH_AIM_MPS
        } else if input.sprint {
            speed::RUN_MPS + (speed::SPRINT_MPS - speed::RUN_MPS) * self.sprint
        } else {
            speed::WALK_MPS
        };
        let before = self.character.feet();
        // Slow the walk on an open house's stair ramp. A hillside can have
        // the same pitch, but its continuous ground has no tread cadence.
        let stair_pace = if self.character.grounded && !input.sprint && !crouched && !input.aim
            && world.open_at(before.x, before.z).is_some()
        {
            world
                .raycast(before + DVec3::Y * 0.18, DVec3::NEG_Y, 0.42, crate::world::layer::WORLD | crate::world::layer::STREET, None)
                .filter(|h| h.normal.y < 0.848 && h.normal.y >= 0.70)
                .map_or(1.0, |h| {
                    let t = ((0.848 - h.normal.y) / (0.848 - 0.814)).clamp(0.0, 1.0);
                    1.0 - t * 0.5625
                })
        } else {
            1.0
        };
        let (wx_speed_scale, wx_push_x, wx_push_z) = self.weather.on_foot_modifiers(before.x, before.z, lx, lz);
        let (eff_speed, water) = if self.swim_options.motion {
            crate::swim::wade(self, world, before, target_speed * stair_pace * wx_speed_scale)
        } else { (target_speed * stair_pace * wx_speed_scale, DVec3::ZERO) };
        let (mut dx, mut dz) = self.momentum.step(lx * eff_speed + wx_push_x + water.x, lz * eff_speed + wx_push_z + water.z, dt, input.aim || crouched, before.x, before.z);
        // (`Character::jump_assist`; off, a Jump only from the ground as before)
        if let Some(start) = self.character.jump_step(input.jump && !crouched, speed::JUMP_MPS) {
            self.jump_counts.jumps_started += 1;
            self.jump_counts.coyote_jumps += u64::from(start == JumpStart::Coyote);
            self.jump_counts.buffered_jumps += u64::from(start == JumpStart::Buffered);
        }
        // Interactive station elevator free-walk: either walking inside/across an active cab floor,
        // or approaching from outside with closed-door safety barriers and open-doorway entry.
        if let Some(shaft_idx) = self.active_lift_shaft {
            return self.walk_in_lift_cab(world, shaft_idx as usize, before, lx, lz, m, dx, dz, input.aim, dt);
        }
        let shafts = world.buildings.decks.shafts();
        if !shafts.is_empty() && self.lift_shafts.len() == shafts.len() {
            // Check open-doorway entry (with subtle doorway-jamb funnel when actively walking inward).
            for (i, def) in shafts.iter().enumerate() {
                let st = self.lift_shafts[i];
                if !def.is_doorway_passable(&st, st.stop as usize) {
                    continue;
                }
                let car = st.car_state(def);
                let lb = crate::lift::to_cab_local(car.centre, car.yaw, before);
                if lb.y < -0.45 || lb.y > crate::lift::CAR_DOOR_H_M + 0.2 {
                    continue;
                }
                let (_, dlz) = crate::lift::delta_to_cab_local(car.yaw, dx, dz);
                let door_pass = crate::lift::door_pass_half_width();
                if lb.z >= crate::lift::cab_z_sill()
                    && lb.z <= crate::lift::cab_z_outside_closed() + 0.35
                    && dlz < -1e-4
                    && lb.x.abs() > door_pass
                    && lb.x.abs() <= crate::lift::CAR_DOOR_M * 0.5 + 0.06
                {
                    let nudge = (-dlz * 0.85).min(lb.x.abs() - door_pass);
                    let (ndx, ndz) = crate::lift::delta_from_cab_local(car.yaw, -lb.x.signum() * nudge, 0.0);
                    dx += ndx;
                    dz += ndz;
                }
                let (dlx2, dlz2) = crate::lift::delta_to_cab_local(car.yaw, dx, dz);
                let next_lx = lb.x + dlx2;
                let next_lz = lb.z + dlz2;
                if lb.z >= crate::lift::cab_z_sill() - 0.1
                    && next_lz <= crate::lift::cab_threshold_enter_z()
                    && next_lx.abs() <= door_pass + 0.08
                {
                    self.active_lift_shaft = Some(i as u8);
                    return self.walk_in_lift_cab(world, i, before, lx, lz, m, dx, dz, input.aim, dt);
                }
            }
            // Enforce closed-door safety barrier BEFORE Rapier sweeps so the player can never clip
            // through closed doors or step into an empty shaft.
            let target = DVec3::new(before.x + dx, before.y, before.z + dz);
            let mut clamped = target;
            for (i, def) in shafts.iter().enumerate() {
                clamped = def.clamp_outside_closed_doors(&self.lift_shafts[i], clamped);
            }
            dx = clamped.x - before.x;
            dz = clamped.z - before.z;
        }
        // (`--train-boarding`) aboard the walk is the car's; an open doorway walked into takes a body in
        if self.aboard.is_none() && !self.train_cars.is_empty() {
            self.aboard = crate::train_cab::board(&self.train_cars, before, DVec3::new(dx, 0.0, dz));
        }
        if self.aboard.is_some() {
            return self.walk_in_train(lx, lz, m, dx, dz, input.aim, dt);
        }
        // a running escalator under a grounded body carries it along its belt, up or down the incline with it;
        // the walker's own stride on it is what is left
        let belt = if self.character.grounded { self.character.ride(world, world.buildings.decks.belt_velocity(before) * dt) } else { DVec3::ZERO };
        // a step back from a leaf goes through the same sweep; any move key takes over, and never off a drop
        let mut back = DVec3::ZERO;
        self.give_way_stuck = false;
        if self.give_way != DVec3::ZERO && input.move_x == 0.0 && input.move_y == 0.0 && self.character.grounded {
            let step = self.give_way.clamp_length_max(crate::world::GIVE_WAY_MPS) * dt;
            let feet = self.character.feet();
            let ahead = feet + step + self.give_way.normalize_or_zero() * 0.2 + DVec3::Y * 0.4;
            if world.raycast(ahead, DVec3::NEG_Y, 0.75, crate::world::layer::WORLD | crate::world::layer::STREET, None).is_some() {
                back = step;
                (dx, dz) = (dx + step.x, dz + step.z);
            } else {
                self.give_way_stuck = true;
            }
        }
        let (result, floor) = self.character.step_before_physics(world, dx, dz, true);
        if back != DVec3::ZERO && result.moved.dot(back) < 0.25 * back.length_squared() {
            self.give_way_stuck = true;
        }
        if !shafts.is_empty() && self.lift_shafts.len() == shafts.len() {
            let cur = self.character.feet();
            let mut safe = cur;
            for (i, def) in shafts.iter().enumerate() {
                safe = def.clamp_outside_closed_doors(&self.lift_shafts[i], safe);
            }
            if (safe - cur).length_squared() > 1e-10 {
                self.character.position.x += safe.x - cur.x;
                self.character.position.z += safe.z - cur.z;
            }
        }
        if !self.train_cars.is_empty() {
            let at = self.character.feet();
            let clear = crate::train_cab::keep_out(&self.train_cars, at, tuning::capsule::RADIUS_M);
            if (clear - at).length_squared() > 1e-10 {
                self.character.position += clear - at;
            }
        }
        let after = self.character.feet();
        let relative = after - before - result.support_motion - belt;
        self.finish_walk_locomotion(relative, after, lx, lz, m, dx, dz, belt.length_squared() > 1e-8, input.aim, dt);
        floor
    }

    fn finish_walk_locomotion(
        &mut self,
        relative: DVec3,
        after: DVec3,
        lx: f64,
        lz: f64,
        m: f64,
        dx: f64,
        dz: f64,
        on_belt: bool,
        aim: bool,
        dt: f64,
    ) {
        self.momentum.settle(relative.x, relative.z, dt, after.x, after.z);
        let moved = relative.x.hypot(relative.z);
        let has_move_input = m > 1e-4;
        let has_cmd = dx.hypot(dz) > 1e-5;
        self.ground_speed = if !has_cmd && moved <= 0.08 * dt { 0.0 } else { moved / dt };
        let travel = if has_move_input {
            Some(if has_cmd { dx.atan2(dz) } else { lx.atan2(lz) })
        } else if has_cmd {
            Some(dx.atan2(dz))
        } else {
            None
        };
        let travel = self.momentum.plant_yaw.or(travel);
        // When standing still on a running escalator without WASD, smoothly face the player's
        // look direction (`self.yaw`) so tiny balustrade/slope residuals never spin the body away.
        // Everywhere else (platforms, stairs, lobbies, lift cabs), facing stays strictly locked
        // to movement input and never snaps from passive collision/depenetration residuals.
        let (target_travel, max_rate) = if on_belt && travel.is_none() && !aim {
            (Some(self.yaw), speed::STANDING_TURN_RATE_RAD_PER_S)
        } else if travel.is_none() && !aim {
            (None, speed::STANDING_TURN_RATE_RAD_PER_S)
        } else if self.momentum.plant_yaw.is_some() && !aim {
            (travel, momentum::c::PLANT_TURN_RAD_PER_S)
        } else {
            (travel, f64::INFINITY)
        };
        self.facing_yaw = momentum::facing_yaw(self.facing_yaw, self.yaw, target_travel, aim, dt, max_rate);
    }

    /// Free WASD walking inside an interactive elevator cab (or across its open doorway sill):
    /// full walking, sprinting, crouching, jumping, and 360° camera look bounded cleanly by the
    /// 3 cab walls (and closed front doors while moving) with zero forced motion or ejection.
    #[allow(clippy::too_many_arguments)]
    fn walk_in_lift_cab(
        &mut self,
        world: &CollisionWorld,
        shaft_idx: usize,
        before: DVec3,
        lx: f64,
        lz: f64,
        m: f64,
        dx: f64,
        dz: f64,
        aim: bool,
        dt: f64,
    ) -> Option<crate::character::FloorStep> {
        let Some(def) = world.buildings.decks.shafts().get(shaft_idx) else {
            self.active_lift_shaft = None;
            return None;
        };
        let st = self.shaft_state_for(world.buildings.decks.shafts(), shaft_idx);
        let car = st.car_state(def);
        let doorway_open = def.is_doorway_passable(&st, st.stop as usize);

        let local_before = crate::lift::to_cab_local(car.centre, car.yaw, before);
        let (dlx, dlz) = crate::lift::delta_to_cab_local(car.yaw, dx, dz);
        let x_lim = crate::lift::cab_half_width();
        let z_back = crate::lift::cab_z_back();
        let z_front_shut = crate::lift::cab_z_front_closed();
        let door_pass = crate::lift::door_pass_half_width();

        let mut nx = (local_before.x + dlx).clamp(-x_lim, x_lim);
        let mut nz = (local_before.z + dlz).max(z_back);

        if doorway_open {
            if local_before.z <= z_front_shut + 0.02 {
                // Inside cab walking toward the open front doorway: slide gently past the jamb bevel
                // if brushing the open doorway edge while actively pushing forward (`dlz > 0`).
                if nx.abs() > door_pass && nz > z_front_shut {
                    if dlz > 1e-4 && nx.abs() <= crate::lift::CAR_DOOR_M * 0.5 + 0.06 {
                        let nudge = (dlz * 0.85).min(nx.abs() - door_pass);
                        nx -= nx.signum() * nudge;
                    }
                    if nx.abs() > door_pass + 1e-4 {
                        nz = z_front_shut;
                    }
                }
            } else {
                // Straddling the open doorway passage: stay inside the 1.10 m doorway aperture.
                nx = nx.clamp(-door_pass, door_pass);
            }
        } else {
            // Doors closed, moving, or closing to depart: smoothly bring front bound in from the
            // interior lip to `z_front_shut` as `car.doors` shuts, never snapping a rider inside.
            let door_frac = (car.doors / crate::lift::DOOR_PASS_MIN).clamp(0.0, 1.0);
            let z_front_now = z_front_shut + (crate::lift::cab_interior_z() - z_front_shut) * door_frac;
            nz = nz.min(z_front_now);
        }

        // Vertical gravity & jump relative to the moving cab floor (`car.centre.y`), capped below cab ceiling.
        let cab_floor_y = car.centre.y;
        let max_feet_y = car.centre.y
            + (crate::lift::CAR_HEIGHT_M - 2.0 * self.character.half_extent_y() - tuning::capsule::CONTROLLER_OFFSET_M - 0.04)
                .max(0.05);
        self.character.vertical_velocity -= tuning::GRAVITY_MPS2 * dt;
        let mut ny = before.y + self.character.vertical_velocity * dt;
        if ny <= cab_floor_y {
            ny = cab_floor_y;
            self.character.vertical_velocity = 0.0;
            self.character.grounded = true;
        } else {
            if ny > max_feet_y {
                ny = max_feet_y;
                self.character.vertical_velocity = self.character.vertical_velocity.min(0.0);
            }
            self.character.grounded = false;
        }

        let after = crate::lift::from_cab_local(car.centre, car.yaw, DVec3::new(nx, ny - car.centre.y, nz));
        self.character.position = DVec3::new(
            after.x,
            after.y + self.character.half_extent_y() + tuning::capsule::CONTROLLER_OFFSET_M,
            after.z,
        );
        // Vertical carry is applied directly via `cab_dy`, so keep `support_velocity` zero to avoid double-counting jumps.
        self.character.support_velocity = DVec3::ZERO;

        if doorway_open && nz > crate::lift::cab_threshold_exit_z() {
            self.active_lift_shaft = None;
        }

        let relative = after - before;
        self.finish_walk_locomotion(relative, after, lx, lz, m, dx, dz, false, aim, dt);
        None
    }

    fn ensure_lift_shafts(&mut self, world: &CollisionWorld) {
        let defs = world.buildings.decks.shafts();
        if self.lift_shafts.len() != defs.len() {
            self.lift_shafts = defs.iter().map(crate::lift::ShaftState::at_initial).collect();
            self.active_lift_shaft = None;
        }
    }

    fn shaft_state_for(&self, defs: &[crate::lift::ShaftDef], i: usize) -> crate::lift::ShaftState {
        self.lift_shafts.get(i).copied().unwrap_or_else(|| crate::lift::ShaftState::at_initial(&defs[i]))
    }

    /// Nearest tower lift (`landing_doors == false`) stop in reach of `feet`.
    fn tower_stop_near(decks: &crate::world::Decks, feet: DVec3) -> Option<(usize, bool)> {
        let mut best: Option<(usize, bool, f64)> = None;
        for (i, l) in decks.lifts.iter().enumerate() {
            if decks.lift_has_landing_doors(i) {
                continue;
            }
            for (stop, up) in [(l.bottom, true), (l.top, false)] {
                let d = (feet.x - stop.x).hypot(feet.z - stop.z);
                if d <= crate::lift::REACH_M && (feet.y - stop.y).abs() <= crate::lift::RISE_M && best.is_none_or(|b| d < b.2) {
                    best = Some((i, up, d));
                }
            }
        }
        best.map(|b| (b.0, b.1))
    }

    /// Nearest interactive station shaft landing within call reach of `feet`.
    fn nearest_shaft_stop(defs: &[crate::lift::ShaftDef], feet: DVec3) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize, f64)> = None;
        for (i, def) in defs.iter().enumerate() {
            if let Some(stop_idx) = def.stop_near(feet) {
                let st = &def.stops[stop_idx];
                let d = (feet.x - st.feet.x).hypot(feet.z - st.feet.z);
                if best.is_none_or(|b| d < b.2) {
                    best = Some((i, stop_idx, d));
                }
            }
        }
        best.map(|b| (b.0, b.1))
    }

    /// Step all interactive station elevator shafts (1 fixed tick at 60 Hz): dispatch outside calls
    /// (`E`) and inside floor selection (`1..=3` or `E`), advance doors & vertical travel, and carry
    /// the player's vertical position smoothly when standing inside a moving cab.
    /// Returns `true` if `input.interact` was consumed by an interactive station elevator.
    fn step_interactive_lifts(&mut self, world: &CollisionWorld, input: &StepInput) -> bool {
        let defs = world.buildings.decks.shafts();
        if defs.is_empty() || self.lift_shafts.len() != defs.len() {
            return false;
        }
        let feet = self.character.feet();
        // Self-healing sync on `active_lift_shaft` (handles external teleports or spawns inside a cab).
        if self.mode != Mode::OnFoot || self.lift.is_some() {
            self.active_lift_shaft = None;
        } else if let Some(s) = self.active_lift_shaft {
            let idx = s as usize;
            if let Some(def) = defs.get(idx) {
                let car = self.lift_shafts[idx].car_state(def);
                let l = crate::lift::to_cab_local(car.centre, car.yaw, feet);
                if l.x.abs() > crate::lift::CAR_WIDTH_M
                    || l.z < -crate::lift::CAR_DEPTH_M
                    || l.z > crate::lift::cab_threshold_exit_z() + 0.5
                    || l.y < -1.0
                    || l.y > crate::lift::CAR_HEIGHT_M + 1.0
                {
                    self.active_lift_shaft = None;
                }
            } else {
                self.active_lift_shaft = None;
            }
        } else {
            for (i, def) in defs.iter().enumerate() {
                let car = self.lift_shafts[i].car_state(def);
                if def.is_in_cab_interior(car, feet) {
                    self.active_lift_shaft = Some(i as u8);
                    break;
                }
            }
        }

        let mut handled_interact = false;
        if self.mode == Mode::OnFoot && self.lift.is_none() {
            if let Some((s, _)) = self.active_shaft_cab(world) {
                if input.lift_floor >= 1 {
                    let dest = (input.lift_floor - 1) as usize;
                    self.lift_shafts[s].select_floor(&defs[s], dest);
                } else if input.interact {
                    self.lift_shafts[s].quick_ride(&defs[s]);
                    handled_interact = true;
                }
            } else if input.interact {
                if let Some((s, stop_idx)) = Self::nearest_shaft_stop(defs, feet) {
                    self.lift_shafts[s].call_from_landing(&defs[s], stop_idx);
                    handled_interact = true;
                }
            }
        }

        let prev_active_y = self
            .active_lift_shaft
            .and_then(|s| defs.get(s as usize).map(|def| self.lift_shafts[s as usize].car_state(def).centre.y));

        for (i, def) in defs.iter().enumerate() {
            let car = self.lift_shafts[i].car_state(def);
            let rider_inside = self.mode == Mode::OnFoot && self.lift.is_none() && def.is_in_cab_interior(car, feet);
            let doorway_occupied = self.mode == Mode::OnFoot && self.lift.is_none() && def.is_in_doorway_curtain(car, feet);
            self.lift_shafts[i].step(def, rider_inside, doorway_occupied);
        }

        if let (Some(s), Some(prev_y)) = (self.active_lift_shaft, prev_active_y) {
            if let Some(def) = defs.get(s as usize) {
                let next_y = self.lift_shafts[s as usize].car_state(def).centre.y;
                let cab_dy = next_y - prev_y;
                if cab_dy.abs() > 1e-12 {
                    self.character.position.y += cab_dy;
                }
            }
        }

        handled_interact
    }

    /// everything a fixed step reads and writes (not the cameras): a
    /// server sends it, a client rewinds to it and replays its inputs.
    pub fn state(&self, world: &CollisionWorld) -> PlayerState {
        let m = &self.momentum;
        PlayerState {
            character: self.character.state(),
            momentum: [m.vx, m.vz, m.ax, m.az],
            momentum_last: m.last,
            plant_yaw: m.plant_yaw,
            yaw: self.yaw,
            pitch: self.pitch,
            facing_yaw: self.facing_yaw,
            sprint_held_s: self.sprint_held_s,
            sprint: self.sprint,
            ground_speed: self.ground_speed,
            driving: match self.mode {
                Mode::OnFoot | Mode::Boating(_) | Mode::Cycling(_) => None,
                Mode::Driving(i) => Some(i as u32),
            },
            ticks: self.ticks,
            vehicles: self.vehicles.iter().map(|v| v.state(world)).collect(),
            lift: self.lift,
            lift_shafts: self.lift_shafts.clone(),
            active_lift_shaft: self.active_lift_shaft,
            swim: self.swim,
        }
    }

    /// put the player back in a state `state` returned (the vehicles
    /// must be the same cars, spawned in the same order).
    pub fn set_state(&mut self, world: &mut CollisionWorld, s: &PlayerState) {
        self.release_boat(world);
        self.release_bicycle(world);
        self.clear_pending_taps();
        self.character.set_state(&s.character);
        self.momentum = Momentum { vx: s.momentum[0], vz: s.momentum[1], ax: s.momentum[2], az: s.momentum[3], last: s.momentum_last, plant_yaw: s.plant_yaw };
        self.yaw = s.yaw;
        self.pitch = s.pitch;
        self.facing_yaw = s.facing_yaw;
        self.sprint_held_s = s.sprint_held_s;
        self.sprint = s.sprint;
        self.ground_speed = s.ground_speed;
        let mode = match s.driving {
            Some(i) if (i as usize) < self.vehicles.len() => Mode::Driving(i as usize),
            _ => Mode::OnFoot,
        };
        if mode != self.mode {
            match mode {
                Mode::Driving(_) | Mode::Boating(_) | Mode::Cycling(_) => self.drive_cam = DriveCamera::default(),
                Mode::OnFoot => self.on_foot_cam.seed(self.character.feet(), self.last_camera_distance),
            }
        }
        self.mode = mode;
        self.ticks = s.ticks;
        self.lift = s.lift;
        self.lift_shafts = s.lift_shafts.clone();
        self.active_lift_shaft = s.active_lift_shaft;
        self.swim = s.swim;
        for (v, vs) in self.vehicles.iter_mut().zip(&s.vehicles) {
            v.set_state(world, vs);
        }
    }

    /// The lift prompt: on foot at a tower lift's stop (`landing_doors == false`), not riding.
    pub fn lift_prompt(&self, world: &CollisionWorld) -> Option<crate::lift::LiftPrompt> {
        if self.lift.is_some() || self.mode != Mode::OnFoot {
            return None;
        }
        let decks = &world.buildings.decks;
        Self::tower_stop_near(decks, self.character.feet()).map(|(i, up)| crate::lift::prompt(&decks.lifts, i, up))
    }

    /// In the car while the body is not yet in: the other floor interact would choose (lift.rs `retarget`), and
    /// the floor this ride goes to (legacy tower lifts only).
    pub fn lift_choice(&self, world: &CollisionWorld) -> Option<(crate::lift::LiftPrompt, crate::lift::LiftPrompt)> {
        let r = self.lift?;
        let lifts = &world.buildings.decks.lifts;
        let other = crate::lift::retarget(lifts, r)?;
        Some((crate::lift::prompt(lifts, other.lift as usize, other.up), crate::lift::prompt(lifts, r.lift as usize, r.up)))
    }

    /// Interactive shaft index and live `CarState` when the player stands inside a station elevator cab.
    pub fn active_shaft_cab(&self, world: &CollisionWorld) -> Option<(usize, crate::lift::CarState)> {
        if self.mode != Mode::OnFoot || self.lift.is_some() {
            return None;
        }
        let defs = world.buildings.decks.shafts();
        let feet = self.character.feet();
        if let Some(s) = self.active_lift_shaft {
            let i = s as usize;
            if let Some(def) = defs.get(i) {
                let car = self.shaft_state_for(defs, i).car_state(def);
                if def.is_in_cab_interior(car, feet) {
                    return Some((i, car));
                }
            }
        }
        for (i, def) in defs.iter().enumerate() {
            let car = self.shaft_state_for(defs, i).car_state(def);
            if def.is_in_cab_interior(car, feet) {
                return Some((i, car));
            }
        }
        None
    }

    /// True when the player is physically inside an interactive station elevator cab.
    pub fn in_lift_cab(&self, world: &CollisionWorld) -> bool {
        self.active_shaft_cab(world).is_some()
    }

    /// Contextual HUD state for interactive station elevators (`landing_doors == true`),
    /// both outside at a landing (call / arriving / walk in) and inside the cab (floor selection / riding).
    pub fn lift_hud(&self, world: &CollisionWorld) -> Option<crate::lift::LiftHud> {
        if self.mode != Mode::OnFoot || self.lift.is_some() {
            return None;
        }
        let defs = world.buildings.decks.shafts();
        if defs.is_empty() {
            return None;
        }
        if let Some((s, _)) = self.active_shaft_cab(world) {
            let def = &defs[s];
            let st = self.shaft_state_for(defs, s);
            let stops: Vec<String> = def.stops.iter().map(|x| x.name.clone()).collect();
            let target_name = def.stops.get(st.target as usize).map(|x| x.name.clone()).unwrap_or_default();
            return Some(match st.phase {
                crate::lift::ShaftPhase::Moving | crate::lift::ShaftPhase::Settling => {
                    crate::lift::LiftHud::Riding { shaft: s, target_name }
                }
                crate::lift::ShaftPhase::Closing if st.target != st.stop => {
                    crate::lift::LiftHud::DoorsClosing { shaft: s, target_name, stops }
                }
                _ => crate::lift::LiftHud::SelectFloor {
                    shaft: s,
                    current_stop: st.stop as usize,
                    stops,
                },
            });
        }
        let (s, stop_idx) = Self::nearest_shaft_stop(defs, self.character.feet())?;
        let st = self.shaft_state_for(defs, s);
        Some(match st.phase {
            crate::lift::ShaftPhase::Opening | crate::lift::ShaftPhase::Open if st.stop as usize == stop_idx => {
                crate::lift::LiftHud::Board { shaft: s, stop: stop_idx }
            }
            crate::lift::ShaftPhase::Moving | crate::lift::ShaftPhase::Settling if st.target as usize == stop_idx => {
                crate::lift::LiftHud::Arriving { shaft: s, stop: stop_idx }
            }
            crate::lift::ShaftPhase::Closing if st.target as usize == stop_idx && st.stop as usize != stop_idx => {
                crate::lift::LiftHud::Arriving { shaft: s, stop: stop_idx }
            }
            _ => crate::lift::LiftHud::Call { shaft: s, stop: stop_idx },
        })
    }

    /// Live `CarState` of every interactive station shaft (`(primary_lift_index, CarState)`),
    /// for syncing `LiftVisuals::update_all`.
    pub fn lift_shaft_cars(&self, world: &CollisionWorld) -> Vec<(usize, crate::lift::CarState)> {
        let defs = world.buildings.decks.shafts();
        defs.iter()
            .enumerate()
            .map(|(i, def)| (def.lift_index, self.shaft_state_for(defs, i).car_state(def)))
            .collect()
    }

    /// The car of a legacy tower `LiftRide` in progress (`landing_doors == false`).
    pub fn lift_ride_car(&self, world: &CollisionWorld) -> Option<(usize, crate::lift::CarState)> {
        let r = self.lift?;
        world.buildings.decks.lifts.get(r.lift as usize).map(|l| (r.lift as usize, crate::lift::car_state(l, r)))
    }

    /// The active lift car for the player: either a legacy tower `LiftRide` or the interactive
    /// station cab the player is currently inside or crossing through.
    pub fn lift_car(&self, world: &CollisionWorld) -> Option<(usize, crate::lift::CarState)> {
        if let Some(ride) = self.lift_ride_car(world) {
            return Some(ride);
        }
        let defs = world.buildings.decks.shafts();
        if let Some(s) = self.active_lift_shaft {
            if let Some(def) = defs.get(s as usize) {
                return Some((def.lift_index, self.shaft_state_for(defs, s as usize).car_state(def)));
            }
        }
        self.active_shaft_cab(world).map(|(i, car)| (defs[i].lift_index, car))
    }

    /// Active or nearby open lift cab enclosure for `walk_camera` (`CameraEnclosure` + `LiftDoorwayProbe`).
    fn lift_camera_enclosure(&self, world: &CollisionWorld) -> Option<camera::CameraEnclosure> {
        if let Some((_, car)) = self.lift_car(world) {
            return Some(camera::CameraEnclosure::lift_car(car));
        }
        let defs = world.buildings.decks.shafts();
        if let Some((s, stop_idx)) = Self::nearest_shaft_stop(defs, self.character.feet()) {
            let def = &defs[s];
            let st = self.shaft_state_for(defs, s);
            if st.stop as usize == stop_idx && !matches!(st.phase, crate::lift::ShaftPhase::Moving | crate::lift::ShaftPhase::Settling) {
                let car = st.car_state(def);
                if car.doors > 0.5 {
                    return Some(camera::CameraEnclosure::lift_car(car));
                }
            }
        }
        None
    }

    /// The screen's darkness of a lift ride this step (0 clear, 1 black).
    pub fn lift_fade(&self) -> f64 {
        crate::lift::fade(self.lift)
    }

    /// Test shoulder clearance between the cabin and the walker or exit station.
    fn vehicle_path_clear(world: &CollisionWorld, v: &Vehicle, center: DVec3) -> bool {
        let cabin = v.pose(world).0;
        let path = center - cabin;
        let length = path.length();
        length <= f64::EPSILON || world.sphere_cast(cabin, path / length, length,
            tuning::capsule::RADIUS_M, Character::filter(), Some(v.body)).is_none()
    }

    /// Distance to a car the walker can reach from their current position.
    fn entry_distance(&self, world: &CollisionWorld, v: &Vehicle) -> Option<f64> {
        let feet = self.character.feet();
        let (p, r) = v.pose(world);
        let local = r.inverse() * (feet - p);
        let dx = (local.x.abs() - v.spec.width / 2.0).max(0.0);
        let dz = (local.z.abs() - v.spec.length / 2.0).max(0.0);
        let distance = dx.hypot(dz);
        let vertical = (feet.y - v.datum(world).y).abs();
        (distance <= tuning::VEHICLE_INTERACT_RANGE_M && vertical <= 3.0
            && Self::vehicle_path_clear(world, v, self.character.position)).then_some(distance)
    }

    /// The player's car: the one it drives, else the nearest of its own.
    pub fn own_car(&self, world: &CollisionWorld) -> Option<usize> {
        if let Mode::Driving(i) = self.mode {
            return Some(i);
        }
        let at = self.position(world);
        let far = |v: &Vehicle| v.datum(world).distance_squared(at);
        self.vehicles.iter().enumerate().min_by(|a, b| far(a.1).total_cmp(&far(b.1))).map(|(i, _)| i)
    }

    /// Reachable landing for the current outside lift action.
    pub fn lift_anchor(&self, world: &CollisionWorld) -> Option<DVec3> {
        if self.lift.is_some() || self.active_shaft_cab(world).is_some() { return None; }
        let decks = &world.buildings.decks;
        let feet = self.character.feet();
        let defs = decks.shafts();
        let at = if let Some((s, i)) = Self::nearest_shaft_stop(defs, feet) {
            defs[s].stops[i].feet
        } else {
            let (i, up) = Self::tower_stop_near(decks, feet)?;
            if up { decks.lifts[i].bottom } else { decks.lifts[i].top }
        };
        Some(at + DVec3::Y * 1.15)
    }

    /// The nearest car with a clear path to the walker.
    pub fn nearby_vehicle(&self, world: &CollisionWorld) -> Option<usize> {
        if let Some(target) = self.mount_target {
            let MountTarget::Car(i) = target else { return None };
            return self.in_reach(world, i).then_some(i);
        }
        self.vehicles.iter().enumerate()
            .filter_map(|(i, v)| self.entry_distance(world, v).map(|d| (i, d)))
            .min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
    }

    /// Whether the walker stands at car `i` with a clear path to it, whichever other is nearer.
    pub fn in_reach(&self, world: &CollisionWorld, i: usize) -> bool {
        self.vehicles.get(i).is_some_and(|v| self.entry_distance(world, v).is_some())
    }

    /// At the end of an entry animation the walker and the selected car may have moved.
    pub fn finish_entry(&mut self, world: &CollisionWorld, i: usize) -> bool {
        if self.mode != Mode::OnFoot || self.vehicles.get(i).and_then(|v| self.entry_distance(world, v)).is_none() {
            return false;
        }
        self.enter_vehicle(i);
        true
    }

    /// Enter the nearest car within the interaction range.
    pub fn try_enter(&mut self, world: &CollisionWorld) -> bool {
        let Some(i) = self.nearby_vehicle(world) else { return false };
        self.enter_vehicle(i);
        true
    }

    /// Take control of the car selected at the start of a local entry animation.
    pub fn enter_vehicle(&mut self, i: usize) {
        self.clear_pending_taps();
        self.mode = Mode::Driving(i);
        self.drive_cam = DriveCamera::default();
        self.momentum.reset();
    }

    /// Find clear standing room at a vehicle door station, on the actual walkable surface.
    pub fn vehicle_footing(&self, world: &CollisionWorld, i: usize, at: DVec3) -> Option<DVec3> {
        let v = self.vehicles.get(i)?;
        let up = v.pose(world).1 * DVec3::Y;
        let walkable = tuning::capsule::MAX_SLOPE_DEGREES.to_radians().cos();
        if up.y < walkable {
            return None;
        }
        // Extend the sill plane to the door on a pitched or banked road.
        let sill = v.datum(world) + up * v.spec.sill_y;
        let sill_y = sill.y - (up.x * (at.x - sill.x) + up.z * (at.z - sill.z)) / up.y;
        let step = tuning::capsule::MAX_STEP_HEIGHT_M;
        let origin = DVec3::new(at.x, sill_y + step, at.z);
        let reach = 2.0 * step + v.spec.sill_y / up.y + tuning::kerb::GROUND_CONTACT_TOLERANCE_M;
        let hit = world.raycast(origin, DVec3::NEG_Y, reach, layer::WORLD | layer::STREET | layer::BOAT, Some(v.body))?;
        let floor = &world.physics.colliders[hit.collider];
        if hit.normal.y < walkable || !(floor.collision_groups().memberships.intersects(layer::STREET | layer::BOAT)
            || floor.shape().as_heightfield().is_some()) {
            return None;
        }
        // The side of the rounded sole reaches a slope before its lowest point does.
        let feet = hit.point + DVec3::Y * tuning::capsule::RADIUS_M * (1.0 / hit.normal.y - 1.0);
        let center = Character::new(feet).position;
        if !Self::vehicle_path_clear(world, v, center) {
            return None;
        }
        let shape = Capsule::new_y(tuning::capsule::HALF_HEIGHT_M as f32, tuning::capsule::RADIUS_M as f32);
        let pose = Pose::from_translation(Vector::new(center.x as f32, center.y as f32 + tuning::kerb::GROUND_CONTACT_TOLERANCE_M as f32, center.z as f32));
        let f = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, Character::filter(), InteractionTestMode::And));
        world.physics.intersect_shape(pose, &shape, f).next().is_none().then_some(feet)
    }

    pub(crate) fn leave_vehicle(&mut self, feet: DVec3, yaw: f64) {
        self.clear_pending_taps();
        self.lift = None;
        self.active_lift_shaft = None;
        self.swim = Default::default();
        self.swim_reading = Default::default();
        self.swim_cam = Default::default();
        self.character.stand_at(feet);
        self.momentum.reset();
        self.sprint_held_s = 0.0;
        self.sprint = 0.0;
        self.ground_speed = 0.0;
        self.mode = Mode::OnFoot;
        self.yaw = yaw;
        self.facing_yaw = yaw;
        self.pitch = 0.0;
        self.on_foot_cam.seed(feet, self.last_camera_distance);
    }

    /// Return controls to the walker at an animated exit point after rechecking it.
    pub fn exit_vehicle_at(&mut self, world: &CollisionWorld, i: usize, at: DVec3, yaw: f64) -> bool {
        if self.mode != Mode::Driving(i) {
            return false;
        }
        let Some(feet) = self.vehicle_footing(world, i, at) else { return false };
        self.leave_vehicle(feet, yaw);
        self.facing_yaw = yaw;
        self.ground_speed = 0.0;
        true
    }

    /// Leave the car at the driver's (left) door station, else the right, else behind it.
    pub fn try_exit(&mut self, world: &CollisionWorld) -> bool {
        let Mode::Driving(i) = self.mode else { return false };
        let v = &self.vehicles[i];
        let (p, _) = v.pose(world);
        let yaw = v.yaw(world);
        let flat = DQuat::from_rotation_y(yaw);
        let side = v.spec.width / 2.0 + tuning::DOOR_STATION_OUTSET_M;
        let candidates = [DVec3::new(side, 0.0, 0.0), DVec3::new(-side, 0.0, 0.0), DVec3::new(0.0, 0.0, -(v.spec.length / 2.0 + 0.8))];
        for local in candidates {
            if let Some(feet) = self.vehicle_footing(world, i, p + flat * local) {
                self.leave_vehicle(feet, yaw);
                return true;
            }
        }
        false
    }

    /// The camera for this drawn frame (advances the camera filters by `frame_dt`).
    pub fn camera(&mut self, world: &CollisionWorld, frame_dt: f64, aspect: f64) -> CameraView {
        self.camera_with_bounds(world, frame_dt, aspect, false, None)
    }

    /// Like [`Self::camera`], with optional interior over-the-shoulder mode and ceiling soffit bound
    /// (e.g. underground transit stations so third-person stays tight and never clips beams or ceilings).
    pub fn camera_with_bounds(&mut self, world: &CollisionWorld, frame_dt: f64, aspect: f64, interior: bool, ceiling_y: Option<f64>) -> CameraView {
        let swimming = self.is_swimming(world);
        if !self.swim_options.entry {
            return self.rig_camera(world, swimming, frame_dt, aspect, interior, ceiling_y);
        }
        // (`--swim-entry`) the walk's rig starts afresh at the feet when the body walks out of the
        // water (its filters held the place it walked in at), and the views blend across the change
        if !swimming && self.swim_cam.was_swimming() && self.mode == Mode::OnFoot {
            self.on_foot_cam.seed(self.character.feet(), self.last_camera_distance);
        }
        let view = self.rig_camera(world, swimming, frame_dt, aspect, interior, ceiling_y);
        let mut cam = std::mem::take(&mut self.swim_cam);
        let out = cam.apply(swimming, view, frame_dt);
        self.swim_cam = cam;
        out
    }

    fn rig_camera(&mut self, world: &CollisionWorld, swimming: bool, frame_dt: f64, aspect: f64, interior: bool, ceiling_y: Option<f64>) -> CameraView {
        let view = self.rig_camera_unshaken(world, swimming, frame_dt, aspect, interior, ceiling_y);
        if !self.camera_feel.on {
            return view;
        }
        if !matches!(self.mode, Mode::Driving(_) | Mode::Cycling(_) | Mode::Boating(_)) {
            // the drive camera's springs start afresh at the next vehicle
            self.drive_feel_body = None;
        }
        if !self.camera_feel.shaking() {
            return view;
        }
        // (`--camera-feel`) the shake at the frame's time: the newest step's trauma less the
        // accumulator's part of a step, on the clock of steps plus that part, so a frame drawn
        // at the same moment shakes alike at any frame rate
        let since = self.accumulator;
        let off = self.shake.offset(since, self.ticks as f64 * tuning::FIXED_STEP_S + since);
        let (forward, roll) = off.apply(view.forward, view.roll);
        CameraView { forward, roll, ..view }
    }

    fn rig_camera_unshaken(&mut self, world: &CollisionWorld, swimming: bool, frame_dt: f64, aspect: f64, interior: bool, ceiling_y: Option<f64>) -> CameraView {
        if swimming {
            if self.swim_options.motion {
                let mut view = self.walk_camera(world, frame_dt, interior, ceiling_y);
                view.roll = self.swim.tilt[1] * 0.35;
                return view;
            }
            return crate::swim::view(self);
        }
        match self.mode {
            Mode::OnFoot => self.walk_camera(world, frame_dt, interior, ceiling_y),
            Mode::Driving(i) => {
                // (`step_blend`) the car where it is drawn this frame
                let (_, rot) = self.drawn_vehicle_pose(i, world);
                let datum = self.drawn_vehicle_datum(i, world);
                let v = &self.vehicles[i];
                let cv = DriveCameraVehicle { length_m: v.spec.length, width_m: v.spec.width, height_m: v.spec.height, datum, rotation: rot };
                self.chase_camera(world, cv, v.body, v.forward_speed(world), frame_dt, aspect)
            }
            Mode::Cycling(i) => {
                let bike = &self.bicycles[i];
                let cv = DriveCameraVehicle {
                    length_m: crate::bicycle::WHEELBASE + 2.0 * crate::bicycle::WHEEL_RADIUS, width_m: 0.65, height_m: 1.8,
                    datum: bike.datum, rotation: bike.rotation(),
                };
                self.chase_camera(world, cv, bike.body, bike.speed, frame_dt, aspect)
            }
            Mode::Boating(_) => {
                let Some(boat) = self.piloted_boat(world) else { return self.walk_camera(world, frame_dt, interior, ceiling_y) };
                let cv = DriveCameraVehicle {
                    length_m: boat.hull.loa,
                    width_m: boat.hull.beam,
                    height_m: 2.0 * boat.hull.freeboard(),
                    datum: boat.position,
                    rotation: boat.rotation,
                };
                let mut view = self.chase_camera(world, cv, boat.body, boat.forward_speed(), frame_dt, aspect);
                view.body_visible = false;
                view
            }
        }
    }

    fn walk_camera(&mut self, world: &CollisionWorld, frame_dt: f64, interior: bool, ceiling_y: Option<f64>) -> CameraView {
        let feet = self.drawn_feet(); // (`step_blend`) where the body is drawn this frame
        let enclosure = self.lift_camera_enclosure(world);
        let in_cab = enclosure.is_some_and(|enc| enc.contains_feet(feet));
        let eff_ceiling = match (ceiling_y, enclosure) {
            (Some(cy), Some(enc)) if in_cab => Some(cy.min(enc.centre.y + enc.height)),
            (None, Some(enc)) if in_cab => Some(enc.centre.y + enc.height),
            (cy, _) => cy,
        };
        let mut probe = LiftDoorwayProbe {
            inner: WorldProbe { world, exclude: None, filter: LENS_MEETS },
            enclosure,
        };
        // The door threshold controls when to enter first person. The
        // shoulder rig needs indoor clearance on both sides of that threshold.
        let shoulder = feet + DVec3::Y * self.on_foot_cam.shoulder_height();
        let enclosed = self.on_foot_cam.close_follow && world.in_open_shell(shoulder);
        let pose: CameraPose = self.on_foot_cam.update(
            &OnFootInput {
                feet,
                yaw: self.yaw,
                pitch: self.pitch,
                speed: self.ground_speed,
                aiming: false,
                crouched: self.character.crouched,
                cover_lift: 0.0,
                shoulder_side: 1.0,
                in_cover: false,
                interior: interior || in_cab || enclosed,
                ceiling_y: eff_ceiling,
                enclosure,
                delta: frame_dt,
            },
            &mut probe,
        );
        self.last_camera_distance = pose.boom;
        CameraView { eye: pose.position, forward: (pose.target - pose.position).normalize_or(DVec3::Z), fov_deg: pose.fov_deg, body_visible: pose.body_visible, roll: 0.0 }
    }

    fn chase_camera(
        &mut self,
        world: &CollisionWorld,
        vehicle: DriveCameraVehicle,
        body: RigidBodyHandle,
        speed: f64,
        frame_dt: f64,
        aspect: f64,
    ) -> CameraView {
        let yaw = self.drive_cam.chase_yaw(vehicle.rotation);
        let drawn = self.drawn_drive_cam();
        let pose = if self.camera_feel.on {
            // (`--camera-feel`) the boom trails, the lens springs, the aim leads
            if self.drive_feel_body != Some(body) {
                self.drive_feel.reset();
                self.drive_feel_body = Some(body);
            }
            self.drive_feel.breathe = true;
            drawn.pose_feel(&mut self.drive_feel, vehicle.datum, yaw, speed, Some(&vehicle), aspect, frame_dt)
        } else {
            drawn.pose(vehicle.datum, yaw, speed, Some(&vehicle), aspect)
        };
        // other vehicles hold the lens off as walls do (its own body left out)
        let mut probe = WorldProbe { world, exclude: Some(body), filter: layer::WORLD | layer::STREET | layer::BOAT | layer::VEHICLE };
        let lens = camera::resolve_camera_collision(&mut probe, pose.pivot, pose.position, camera::drive::MIN_STANDOFF, true);
        let full = (pose.position - pose.pivot).length();
        let mut eye = lens.position;
        if full > 0.0 {
            let reach = self.drive_cam.ease_reach(lens.distance / full, frame_dt);
            if reach < 1.0 {
                eye = pose.pivot + (pose.position - pose.pivot) * reach;
            }
            self.drive_cam.note_pull_in(reach, frame_dt);
        }
        self.last_camera_distance = (eye - vehicle.datum).length();
        CameraView { eye, forward: pose.look_dir, fov_deg: pose.fov_deg, body_visible: true, roll: 0.0 }
    }
}

#[cfg(test)]
#[path = "player/onfoot_trial_tests.rs"]
mod onfoot_trial_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{BuildingSet, DeckOpening, DeckPart, Decks, GroundProvider, SurfaceMesh, TileKey, UndergroundRegion};
    use std::sync::Arc;

    struct FlatGround;
    impl GroundProvider for FlatGround {
        fn ground_y(&self, _x: f64, _z: f64) -> f64 {
            0.0
        }
        fn surface_tile(&self, _key: TileKey) -> Option<SurfaceMesh> {
            None
        }
    }

    #[test]
    fn shoulder_view_uses_the_shell_only_between_floor_and_roof() {
        let mut world = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty()), 1);
        let ring = [[-4., -4.], [4., -4.], [4., 4.], [-4., 4.]];
        let floor = [[[-4., 0., -4.], [4., 0., -4.], [4., 0., 4.]]];
        let wall = [[[-4., 0., 4.], [4., 0., 4.], [4., 3., 4.]]];
        world.open_building(1, &ring, &floor, &wall);
        let view = |cw: &CollisionWorld, feet| {
            let mut player = Player::new(feet, 0.);
            player.on_foot_cam.close_follow = true;
            player.camera(cw, 1. / 60., 16. / 9.)
        };
        let inside = view(&world, DVec3::ZERO);
        assert!(inside.body_visible);
        assert_eq!(inside.fov_deg, camera::on_foot::INTERIOR_WALK_FOV);
        for at in [DVec3::Y * 3., -DVec3::Y * 3., DVec3::X * 5.] {
            assert_eq!(view(&world, at).fov_deg, camera::on_foot::WALK_FOV);
        }
        world.close_building(1);
        assert_eq!(view(&world, DVec3::ZERO).fov_deg, camera::on_foot::WALK_FOV);
    }

    /// Out of a room by a door 0.9 m wide, the walk's lens round the corner behind the wall: on the
    /// whole way from the eye to it the lens stays on the head's side, with no wall within its own
    /// size. It went straight through the frame, and the picture was the inside of the wall.
    #[test]
    fn the_lens_leaves_the_eye_without_a_wall_in_the_way() {
        let mut cw = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 40.0);
        // the wall the door is in, along x at z 0, 0.2 m thick; the opening is x -0.45 to 0.45
        for side in [-1.0, 1.0] {
            let jamb = ColliderBuilder::cuboid(1.5, 1.5, 0.1).translation(Vector::new(side * 1.95, 1.5, 0.0)).collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And));
            cw.physics.insert_collider(jamb, None);
        }
        cw.step_physics();
        let own = CameraView { eye: DVec3::new(0.0, 1.62, 0.15), forward: DVec3::Z, fov_deg: 60.0, body_visible: false, roll: 0.0 };
        let walk = CameraView { eye: DVec3::new(-1.4, 1.7, -1.0), body_visible: true, ..own };
        let in_wall = |p: DVec3| p.z.abs() < 0.1 + 0.1 && p.x.abs() > 0.45 - 0.1;
        assert!((0..=100).any(|k| in_wall(walk.eye.lerp(own.eye, k as f64 / 100.0))), "the straight way meets the frame");
        let mut out = 0f64;
        for k in 0..=100 {
            let v = walk.toward_eye(own, k as f64 / 100.0, &cw);
            assert!(!in_wall(v.eye), "at {k}: {}", v.eye);
            assert!(!v.body_visible || v.eye.distance(own.eye) > camera::on_foot::MIN_VISIBLE_DISTANCE, "at {k}: inside the head");
            out = out.max(v.eye.distance(own.eye));
        }
        assert!(out > 0.2, "and it does leave: {out}");
        // with nothing in the way it goes the whole way
        let free = CameraView { eye: DVec3::new(0.0, 1.7, 2.4), ..walk };
        assert!((free.toward_eye(own, 0.0, &cw).eye - free.eye).length() < 1e-9);
        assert_eq!(free.toward_eye(own, 1.0, &cw).eye, own.eye);
        let eye = CameraView { fov_deg: 50., ..own };
        assert_eq!(free.toward_eye(eye, 0.5, &cw).fov_deg, 55.);
    }

    #[test]
    fn a_car_is_put_along_the_right_hand_kerb() {
        // the road at 0, the walk 15 cm up from 3.2 m to the right; a ramp is no kerb
        let kerb = kerb_right(|s| if s >= 3.2 { 0.15 } else { 0.0 }).expect("a kerb");
        assert!((3.2..3.31).contains(&kerb), "{kerb}");
        assert_eq!(kerb_right(|s| s * 0.05), None);
        assert_eq!(kerb_right(|s| if s >= 3.2 { 1.0 } else { 0.0 }), None, "a wall is no kerb");
    }

    #[test]
    fn a_car_is_put_clear_of_a_wall_along_its_heading() {
        use crate::world::{BuildingSet, CollisionWorld, GroundProvider};
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 {
                0.0
            }
        }
        let mut cw = CollisionWorld::new(std::sync::Arc::new(Flat), std::sync::Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 64.0);
        let p = Player::new(DVec3::ZERO, 0.0);
        let config = VehicleConfig::default();
        let open = p.free_car_spot(&cw, config, 4.0, 0.0, 0.0).expect("open ground");
        assert!((open - DVec3::new(4.0, 0.0, 0.0)).length() < 0.05, "kept where asked: {open}");
        let wall = ColliderBuilder::cuboid(2.0, 2.0, 1.0).translation(Vector::new(4.0, 2.0, 0.0)).collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And));
        cw.physics.insert_collider(wall, None);
        cw.step_physics();
        let moved = p.free_car_spot(&cw, config, 4.0, 0.0, 0.0).expect("room along the road");
        let half = config.spec().length * 0.5;
        assert!((moved.x - 4.0).abs() < 1e-6 && moved.z.abs() > 1.0 + half, "still on the line, off the wall: {moved}");
    }

    #[test]
    fn pending_local_taps_cover_the_gap_before_a_step_and_the_jump_buffer() {
        let mut world = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 40.);
        let mut p = Player::new(DVec3::ZERO, 0.);
        p.fixed_step(&mut world, &StepInput::default());
        assert!(!p.has_pending_local_taps());
        p.latch_taps = true;
        for input in [
            StepInput { vehicle_toggle: true, ..Default::default() },
            StepInput { interact: true, ..Default::default() },
            StepInput { lift_floor: 2, ..Default::default() },
            StepInput { jump: true, ..Default::default() },
        ] {
            assert_eq!(p.advance(&mut world, &input, 0.), 0);
            assert!(p.has_pending_local_taps());
            assert!(p.has_pending_local_taps(), "observation consumed a tap");
            p.clear_pending_taps();
            assert!(!p.has_pending_local_taps());
        }

        p.character.jump_assist = true;
        assert!(p.character.jump_step(true, 0.).is_none());
        assert!(!p.jump_latched() && p.has_pending_local_taps());
        assert!(p.character.jump_step(false, 4.).is_some());
        assert!(!p.has_pending_local_taps());

        let car = p.spawn_vehicle(&mut world, -6., 0., 0.);
        p.enter_vehicle(car);
        let reverse = StepInput { shift_direction: true, ..Default::default() };
        assert_eq!(p.advance(&mut world, &reverse, 0.), 0);
        assert!(p.has_pending_local_taps());
        p.clear_pending_taps();
        assert!(!p.has_pending_local_taps());
    }

    #[test]
    fn advance_keeps_a_jump_tap_and_uses_the_latest_held_controls() {
        let mut world = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 40.0);
        let mut p = Player::new(DVec3::ZERO, 0.0);
        p.latch_taps = true;
        let dt = tuning::FIXED_STEP_S;
        let idle = StepInput::default();
        p.fixed_step(&mut world, &idle);
        assert!(p.character.grounded);
        let start = p.state(&world);
        let tap = StepInput { jump: true, crouch: true, ..idle };
        let walk = StepInput { move_y: 1.0, ..idle };
        assert_eq!(p.advance(&mut world, &tap, 0.25 * dt), 0);
        assert_eq!(p.advance(&mut world, &walk, 2.75 * dt), 3);
        assert!(p.character.vertical_velocity > 0.0);
        let jumped = p.state(&world);

        p.set_state(&mut world, &start);
        p.fixed_step(&mut world, &StepInput { jump: true, ..walk });
        p.fixed_step(&mut world, &walk);
        p.fixed_step(&mut world, &walk);
        assert_eq!(p.state(&world), jumped);

        assert_eq!(p.advance(&mut world, &tap, 0.5 * dt), 0);
        p.set_state(&mut world, &start);
        assert_eq!(p.advance(&mut world, &idle, 0.5 * dt), 1);
        assert!(p.character.grounded, "a rewind replayed a stale jump");
    }

    #[test]
    fn advance_uses_swim_up_only_while_held() {
        struct Water;
        impl GroundProvider for Water {
            fn ground_y(&self, _: f64, _: f64) -> f64 { -5.0 }
            fn water_column(&self, _: f64, _: f64) -> Option<(f64, f64)> { Some((-5.0, 0.0)) }
        }
        let mut world = CollisionWorld::new(Arc::new(Water), Arc::new(BuildingSet::empty()), 1);
        let feet = DVec3::Y * -3.0;
        world.load_blocking(feet, 40.0);
        let mut p = Player::new(feet, 0.0);
        p.latch_taps = true;
        let dt = tuning::FIXED_STEP_S;
        let up = StepInput { jump: true, ..Default::default() };
        assert_eq!(p.advance(&mut world, &up, 0.5 * dt), 0);
        assert_eq!(p.advance(&mut world, &StepInput::default(), 0.5 * dt), 1);
        assert!((p.character.feet().y - feet.y).abs() < 1e-6);
        assert_eq!(p.advance(&mut world, &up, 3.0 * dt), 3);
        assert!((p.character.feet().y - feet.y - 3.0 * 1.35 * dt).abs() < 1e-6);
    }

    #[test]
    fn standing_on_escalator_never_spins_facing_yaw_from_belt_residuals() {
        let depth = 5.0;
        let tan = 30.0_f64.to_radians().tan();
        let run = depth / tan;
        let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
        let mut walk = vec![];
        // Flat top, 30 deg incline, flat bottom landing
        walk.extend(q([-0.61, 0.0, -1.2], [0.61, 0.0, -1.2], [0.61, 0.0, 0.0], [-0.61, 0.0, 0.0]));
        walk.extend(q([-0.61, 0.0, 0.0], [0.61, 0.0, 0.0], [0.61, -depth, run], [-0.61, -depth, run]));
        walk.extend(q([-2.5, -depth, run], [2.5, -depth, run], [2.5, -depth, run + 4.0], [-2.5, -depth, run + 4.0]));
        // Narrow 1.22 m escalator balustrade walls at x = +/-0.61 m
        let mut barrier = vec![];
        for x in [-0.61, 0.61] {
            barrier.extend(q([x, -depth - 0.2, -1.2], [x, -depth - 0.2, run + 1.2], [x, 2.0, run + 1.2], [x, 2.0, -1.2]));
        }
        let conveyor = eo_landmarks::access::Conveyor {
            p: [0.0, -1.2],
            u: [0.0, 1.0],
            x: 0.0,
            half: 0.61,
            s0: 0.0,
            s1: run + 2.4,
            s_top: 1.2,
            s_foot: 1.2 + run,
            top_y: 0.0,
            floor_y: -depth,
            tan,
            pitch: 0.4,
            speed: -0.5, // UP
        };
        let decks = Decks {
            parts: vec![DeckPart { name: "esc".into(), walk, barrier, ..Default::default() }],
            openings: vec![DeckOpening { ring: vec![[-0.8, -1.4], [0.8, -1.4], [0.8, run + 0.5], [-0.8, run + 0.5]], floor_y: -depth }],
            underground: vec![UndergroundRegion { ring: vec![[-3.0, -2.0], [3.0, -2.0], [3.0, run + 5.0], [-3.0, run + 5.0]], y0: -depth - 1.0, y1: 2.0 }],
            conveyors: vec![conveyor],
            ..Default::default()
        };
        let mut cw = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty().with_decks(decks)), 1);
        cw.load_blocking(DVec3::new(0.0, 0.0, run * 0.5), 60.0);

        // Stand slightly off-center (x = 0.23 m, right beside the +0.61 m balustrade with 0.35 m capsule)
        // facing straight up the escalator (-Z => yaw = PI).
        let up_yaw = std::f64::consts::PI;
        let mut p = Player::new(DVec3::new(0.23, -depth + 0.05, run + 0.5), up_yaw);
        for _ in 0..20 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        let y_start = p.character.feet().y;
        for step in 0..300 {
            p.fixed_step(&mut cw, &StepInput::default());
            let err = (p.facing_yaw - p.yaw).sin().atan2((p.facing_yaw - p.yaw).cos()).abs();
            assert!(
                err < 0.02,
                "tick {step}: standing on running escalator spun facing_yaw={:.3} away from yaw={:.3} (err={err:.3})",
                p.facing_yaw,
                p.yaw
            );
            assert!(
                p.ground_speed < 0.08,
                "tick {step}: stationary escalator rider triggered ground_speed={:.3} m/s",
                p.ground_speed
            );
        }
        assert!(p.character.feet().y - y_start > 1.0, "player should ride smoothly up the escalator");

        // Turning camera look while standing still on the escalator smoothly aligns facing_yaw with yaw.
        p.look(0.45, 0.0);
        let desired_yaw = p.yaw;
        for _ in 0..60 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        let align_err = (p.facing_yaw - desired_yaw).sin().atan2((p.facing_yaw - desired_yaw).cos()).abs();
        assert!(align_err < 0.02, "facing_yaw={:.3} should smoothly track look yaw={:.3}", p.facing_yaw, desired_yaw);
    }

    #[test]
    fn elevator_ride_clamps_3rd_person_camera_inside_cab_and_locks_facing() {
        use crate::world::LiftDef;
        let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
        let y_bot = -14.39;
        let y_top = -3.85;
        let half_depth = eo_landmarks::access::CAR_DEPTH_M * 0.5;
        let sill = eo_landmarks::access::CAR_SILL_M;
        let mut walk = vec![];
        // Bottom BART & top Concourse lobbies outside the elevator doorway (+Z from shaft center).
        for y in [y_bot, y_top] {
            walk.extend(q([-4.0, y, half_depth], [4.0, y, half_depth], [4.0, y, half_depth + 6.0], [-4.0, y, half_depth + 6.0]));
        }
        // Full-height 2.4 x 2.4 m enclosed glass shaft walls (including solid door_face at z = +half_depth,
        // matching `subway_deck.rs` lift_cores collision).
        let mut barrier = vec![];
        let shaft = [[-1.2, -1.6], [1.2, -1.6], [1.2, half_depth], [-1.2, half_depth]];
        for k in 0..4 {
            let (a, b) = (shaft[k], shaft[(k + 1) % 4]);
            barrier.extend(q([a[0], y_bot - 0.2, a[1]], [b[0], y_bot - 0.2, b[1]], [b[0], y_top + 4.5, b[1]], [a[0], y_top + 4.5, a[1]]));
        }
        let lift_def = LiftDef {
            id: "test-station-lift".into(),
            name: "concourse".into(),
            bottom_name: "regional rail platform".into(),
            bottom: DVec3::new(0.0, y_bot, half_depth + sill),
            bottom_yaw: 0.0,
            top: DVec3::new(0.0, y_top, half_depth + sill),
            top_yaw: 0.0,
            speed: 1.5,
            accel: 1.0,
        };
        let decks = Decks {
            parts: vec![DeckPart { name: "lift-station".into(), walk, barrier, ..Default::default() }],
            underground: vec![UndergroundRegion { ring: vec![[-5.0, -3.0], [5.0, -3.0], [5.0, 8.0], [-5.0, 8.0]], y0: y_bot - 1.0, y1: 2.0 }],
            lifts: vec![lift_def.clone()],
            ..Default::default()
        };
        let mut cw = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty().with_decks(decks)), 1);
        cw.load_blocking(lift_def.bottom, 40.0);

        let dt = tuning::FIXED_STEP_S;
        let mut p = Player::new(lift_def.bottom + DVec3::Y * 0.05, 0.0);
        for _ in 0..20 {
            p.fixed_step(&mut cw, &StepInput::default());
            let _ = p.camera_with_bounds(&cw, dt, 16.0 / 9.0, true, Some(y_bot + 3.80));
        }

        // Start lift ride and continuously pan mouse 360 deg + test pitch sweeps during travel.
        p.fixed_step(&mut cw, &StepInput { interact: true, ..Default::default() });
        assert!(p.lift.is_some());
        let ph = crate::lift::phases(&lift_def);
        let mut checked_travel = 0usize;
        let mut prev_eye_y = p.camera_with_bounds(&cw, dt, 16.0 / 9.0, true, Some(y_bot + 3.80)).eye.y;
        let mut prev_feet_y = p.character.feet().y;

        while let Some(r) = p.lift {
            // Smoothly pan mouse 360 deg and sweep pitch continuously across [-0.80, +0.85] rad
            // during travel to verify wall/ceiling clamping, smooth vertical motion & locked facing.
            if r.step > ph.board && r.step < ph.travel {
                p.look(0.035, 0.0);
                p.pitch = 0.85 * ((r.step - ph.board) as f64 * 0.025).sin();
            } else {
                p.pitch *= 0.90;
            }
            p.fixed_step(&mut cw, &StepInput::default());
            let feet = p.character.feet();
            let ceil = Some(feet.y + 3.80);
            let view = p.camera_with_bounds(&cw, dt, 16.0 / 9.0, true, ceil);

            if let Some((_, car)) = p.lift_car(&cw) {
                let enc = camera::CameraEnclosure::lift_car(car);
                if r.step >= ph.close && r.step <= ph.settle {
                    checked_travel += 1;
                    // Body facing stays locked strictly to the elevator doors (yaw = 0.0), never spinning with mouse look!
                    let face_err = (p.facing_yaw - lift_def.bottom_yaw).sin().atan2((p.facing_yaw - lift_def.bottom_yaw).cos()).abs();
                    assert!(face_err < 1e-4, "step {}: elevator rider facing_yaw={:.3} drifted from door yaw 0.0", r.step, p.facing_yaw);

                    // Camera stays strictly inside the 2.0 x 1.6 x 2.35 m cab box with wall & ceiling clearance!
                    let lp = enc.to_local(view.eye);
                    assert!(lp.x.abs() <= enc.half_width - camera::on_foot::CAB_WALL_PAD_M + 1e-5, "step {}: eye clipped side wall lx={:.3}", r.step, lp.x);
                    assert!(lp.z >= -enc.half_depth + camera::on_foot::CAB_WALL_PAD_M - 1e-5 && lp.z <= enc.half_depth - camera::on_foot::CAB_DOOR_INSET_M - camera::on_foot::CAB_WALL_PAD_M + 1e-5, "step {}: eye clipped door/back wall lz={:.3}", r.step, lp.z);
                    assert!(lp.y >= camera::on_foot::CAB_FLOOR_PAD_M - 1e-5 && lp.y <= enc.height - camera::on_foot::CAB_CEILING_PAD_M + 1e-5, "step {}: eye clipped cab floor/ceiling ly={:.3}", r.step, lp.y);

                    // Zero abrupt vertical jump when accelerating/decelerating vertically.
                    if r.step > ph.close + 2 {
                        let rel_dy = (view.eye.y - prev_eye_y) - (feet.y - prev_feet_y);
                        assert!(rel_dy.abs() < 0.08, "step {}: vertical eye snap rel_dy={rel_dy:.4} m", r.step);
                    }
                }
            }
            prev_eye_y = view.eye.y;
            prev_feet_y = feet.y;
        }
        assert!(checked_travel > 200, "expected full vertical travel checks, ran {checked_travel}");
        assert!((p.character.feet().y - y_top).abs() < 0.35, "arrived at top concourse");

        // After exiting onto the concourse, camera recovers smoothly to full interior third-person.
        p.pitch = 0.0;
        p.yaw = 0.0;
        let mut after_view = p.camera_with_bounds(&cw, dt, 16.0 / 9.0, true, Some(y_top + 4.0));
        for _ in 0..90 {
            p.fixed_step(&mut cw, &StepInput::default());
            after_view = p.camera_with_bounds(&cw, dt, 16.0 / 9.0, true, Some(y_top + 4.0));
        }
        assert!(after_view.body_visible, "concourse after lift exit must stay in 3rd-person");
        let dist = (after_view.eye - p.character.feet()).length();
        assert!(dist > 1.0 && dist < 3.0, "post-exit camera should smoothly expand to interior range, got {dist:.2} m");
    }

    #[test]
    fn standing_and_walking_on_platform_locks_facing_strictly_to_movement_input() {
        let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
        let y = -14.39;
        let walk = q([-3.0, y, -10.0], [3.0, y, -10.0], [3.0, y, 10.0], [-3.0, y, 10.0]).to_vec();
        // Solid wall along x = +0.55 m (player capsule radius 0.35 m brushes against it while walking +Z).
        let barrier = q([0.55, y - 0.2, -10.0], [0.55, y - 0.2, 10.0], [0.55, y + 3.0, 10.0], [0.55, y + 3.0, -10.0]).to_vec();
        let decks = Decks {
            parts: vec![DeckPart { name: "platform".into(), walk, barrier, ..Default::default() }],
            underground: vec![UndergroundRegion { ring: vec![[-4.0, -11.0], [4.0, -11.0], [4.0, 11.0], [-4.0, 11.0]], y0: y - 1.0, y1: 2.0 }],
            ..Default::default()
        };
        let mut cw = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty().with_decks(decks)), 1);
        cw.load_blocking(DVec3::new(0.0, y, 0.0), 40.0);

        // Start right beside the wall facing straight along the platform (+Z => yaw = 0.0).
        let mut p = Player::new(DVec3::new(0.22, y + 0.05, 0.0), 0.0);
        for _ in 0..30 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        // 1. Standing still near the wall while panning camera yaw toward the tracks (-X / +X):
        //    facing_yaw must stay locked to 0.0 (zero passive depenetration snap!).
        for step in 0..60 {
            p.look(0.04, 0.0);
            p.fixed_step(&mut cw, &StepInput::default());
            let err = p.facing_yaw.sin().atan2(p.facing_yaw.cos()).abs();
            assert!(err < 1e-4, "idle step {step}: facing_yaw={:.4} drifted without movement input", p.facing_yaw);
        }
        // 2. Walking forward along +Z (yaw = 0.0) while pressed against the wall:
        //    facing_yaw stays locked to movement input (0.0), never deflected by the wall normal.
        p.yaw = 0.0;
        for step in 0..90 {
            p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
            let err = p.facing_yaw.sin().atan2(p.facing_yaw.cos()).abs();
            assert!(err < 0.02, "walk step {step}: facing_yaw={:.4} deflected from +Z input", p.facing_yaw);
        }
    }

    /// Build a synthetic 3-stop Embarcadero-style station shaft (`landing_doors == true`)
    /// with open `CAR_DOOR_M x CAR_DOOR_H_M` (`1.10 x 2.13 m`) static collision doorways at
    /// Concourse (`-3.85`), Muni (`-9.13`), and BART (`-14.39`) and an empty interior hoistway.
    fn make_interactive_three_stop_station() -> (CollisionWorld, [f64; 3]) {
        use crate::world::LiftDef;
        let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
        let ys = [-3.85, -9.13, -14.39]; // Concourse (0), Muni (1), BART (2)
        let half_depth = crate::lift::CAR_DEPTH_M * 0.5;
        let sill = crate::lift::SILL_M;
        let dw = crate::lift::CAR_DOOR_M * 0.5;
        let dh = crate::lift::CAR_DOOR_H_M;
        let mut walk = vec![];
        // Lobby floors outside the shaft doorway (`z >= +half_depth`), empty hoistway inside (`z < +half_depth`).
        for &y in &ys {
            walk.extend(q([-4.0, y, half_depth], [4.0, y, half_depth], [4.0, y, half_depth + 6.0], [-4.0, y, half_depth + 6.0]));
        }
        // Shaft pit floor below BART.
        walk.extend(q([-1.25, ys[2] - 0.5, -1.2], [1.25, ys[2] - 0.5, half_depth], [1.25, ys[2] - 0.5, half_depth], [-1.25, ys[2] - 0.5, -1.2]));

        let mut barrier = vec![];
        let (y_min, y_max) = (ys[2] - 0.5, ys[0] + 4.5);
        // 3 solid shaft walls: left, back, right.
        for (a, b) in [([-1.25, half_depth], [-1.25, -1.2]), ([-1.25, -1.2], [1.25, -1.2]), ([1.25, -1.2], [1.25, half_depth])] {
            barrier.extend(q([a[0], y_min, a[1]], [b[0], y_min, b[1]], [b[0], y_max, b[1]], [a[0], y_max, a[1]]));
        }
        // Front `door_face` wall at `z = +half_depth` with `1.10 m x 2.13 m` open doorways at each landing.
        barrier.extend(q([-1.25, y_min, half_depth], [-dw, y_min, half_depth], [-dw, y_max, half_depth], [-1.25, y_max, half_depth]));
        barrier.extend(q([dw, y_min, half_depth], [1.25, y_min, half_depth], [1.25, y_max, half_depth], [dw, y_max, half_depth]));
        let mut cur_y = y_min;
        for &y in ys.iter().rev() {
            if y > cur_y {
                barrier.extend(q([-dw, cur_y, half_depth], [dw, cur_y, half_depth], [dw, y, half_depth], [-dw, y, half_depth]));
            }
            cur_y = y + dh;
        }
        barrier.extend(q([-dw, cur_y, half_depth], [dw, cur_y, half_depth], [dw, y_max, half_depth], [-dw, y_max, half_depth]));

        let stop = |y: f64| DVec3::new(0.0, y, half_depth + sill);
        let mk_lift = |id: &str, bottom_name: &str, bot_y: f64, name: &str, top_y: f64| LiftDef {
            id: id.into(),
            name: name.into(),
            bottom_name: bottom_name.into(),
            bottom: stop(bot_y),
            bottom_yaw: 0.0,
            top: stop(top_y),
            top_yaw: 0.0,
            speed: 1.5,
            accel: 1.0,
        };
        // First lift bottom = Muni (-9.13), so shaft initially parks at Muni (stop index 1).
        let lifts = vec![
            mk_lift("emb-muni-conc", "light rail platform", ys[1], "concourse", ys[0]),
            mk_lift("emb-bart-muni", "regional rail platform", ys[2], "light rail platform", ys[1]),
            mk_lift("emb-bart-conc", "regional rail platform", ys[2], "concourse", ys[0]),
        ];
        let decks = Decks {
            parts: vec![DeckPart { name: "interactive-station".into(), walk, barrier, ..Default::default() }],
            underground: vec![UndergroundRegion { ring: vec![[-5.0, -3.0], [5.0, -3.0], [5.0, 8.0], [-5.0, 8.0]], y0: ys[2] - 2.0, y1: 2.0 }],
            lifts,
            lift_landing_doors: vec![true, true, true],
            ..Default::default()
        };
        let mut cw = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty().with_decks(decks)), 1);
        cw.load_blocking(stop(ys[0]), 40.0);
        (cw, ys)
    }

    #[test]
    fn advance_buffers_interact_and_the_latest_lift_floor_tap() {
        let (mut world, ys) = make_interactive_three_stop_station();
        let mut p = Player::new(DVec3::Y * ys[1], 0.0);
        p.latch_taps = true;
        let idle = StepInput::default();
        let dt = tuning::FIXED_STEP_S;
        p.fixed_step(&mut world, &idle);
        assert!(p.in_lift_cab(&world));
        let start = p.state(&world);
        let interact = StepInput { interact: true, ..idle };
        assert_eq!(p.advance(&mut world, &interact, 0.5 * dt), 0);
        assert_eq!(p.advance(&mut world, &idle, 0.5 * dt), 1);
        assert_eq!(p.lift_shafts[0].target, 2);

        p.set_state(&mut world, &start);
        let floor = |lift_floor| StepInput { lift_floor, ..idle };
        assert_eq!(p.advance(&mut world, &floor(3), 0.25 * dt), 0);
        assert_eq!(p.advance(&mut world, &floor(1), 0.25 * dt), 0);
        assert_eq!(p.advance(&mut world, &idle, 0.5 * dt), 1);
        assert_eq!(p.lift_shafts[0].target, 0);

        p.set_state(&mut world, &start);
        p.advance(&mut world, &interact, 0.25 * dt);
        p.advance(&mut world, &floor(1), 0.25 * dt);
        p.clear_pending_taps();
        assert_eq!(p.advance(&mut world, &idle, 0.5 * dt), 1);
        assert_eq!(p.lift_shafts[0].phase, crate::lift::ShaftPhase::Idle);
    }

    #[test]
    fn interactive_elevator_outside_call_never_pushes_player_and_allows_walking_away() {
        let (mut cw, ys) = make_interactive_three_stop_station();
        let half_depth = crate::lift::CAR_DEPTH_M * 0.5;
        let wait_spot = DVec3::new(0.0, ys[0], half_depth + crate::lift::SILL_M);
        let mut p = Player::new(wait_spot + DVec3::Y * 0.05, std::f64::consts::PI);
        for _ in 0..20 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        assert_eq!(p.lift_hud(&cw), Some(crate::lift::LiftHud::Call { shaft: 0, stop: 0 }));
        assert!(p.lift_prompt(&cw).is_none(), "station elevator uses interactive lift_hud, not legacy tower prompt");

        let pos_before_call = p.character.feet();
        let face_before_call = p.facing_yaw;

        // 1. Pressing E outside calls the cab from Muni (-9.13) up to Concourse (-3.85) WITHOUT pushing the player!
        p.fixed_step(&mut cw, &StepInput { interact: true, ..Default::default() });
        assert!(p.lift.is_none(), "station elevator must never hijack into automated LiftRide");
        assert!(!p.in_lift_cab(&cw));
        assert_eq!(p.lift_hud(&cw), Some(crate::lift::LiftHud::Arriving { shaft: 0, stop: 0 }));

        // Wait for cab to travel up from Muni, settle, and open doors at Concourse while standing idle.
        for tick in 0..600 {
            p.fixed_step(&mut cw, &StepInput::default());
            let moved = (p.character.feet() - pos_before_call).length();
            assert!(moved < 0.02, "tick {tick}: calling elevator pushed player by {moved:.4} m");
            assert!((p.facing_yaw - face_before_call).abs() < 1e-4, "tick {tick}: calling elevator rotated player");
            if p.lift_shafts[0].phase == crate::lift::ShaftPhase::Open {
                break;
            }
        }
        assert_eq!(p.lift_shafts[0].stop, 0, "cab should have arrived at Concourse");
        assert_eq!(p.lift_shafts[0].phase, crate::lift::ShaftPhase::Open, "doors should be fully open");
        assert_eq!(p.lift_hud(&cw), Some(crate::lift::LiftHud::Board { shaft: 0, stop: 0 }));
        assert!(!p.in_lift_cab(&cw), "player must remain outside until they decide to walk in");

        // 2. Player decides NOT to board: turns away (+Z) and walks away freely!
        p.yaw = 0.0;
        for _ in 0..90 {
            p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(p.character.feet().z > wait_spot.z + 1.5, "player should walk away freely, z={:.2}", p.character.feet().z);
        assert!(p.lift_hud(&cw).is_none());

        // 3. After empty DWELL_S (7.0 s) + CLOSE_S (2.0 s), doors smoothly close back to Idle.
        for _ in 0..620 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        assert_eq!(p.lift_shafts[0].phase, crate::lift::ShaftPhase::Idle);
        let (_, car) = p.lift_shaft_cars(&cw)[0];
        assert!(car.doors < 1e-6, "doors should be shut after dwell expires, got {}", car.doors);
    }

    #[test]
    fn closed_landing_doors_block_sprinting_and_jumping_into_empty_shaft() {
        let (mut cw, ys) = make_interactive_three_stop_station();
        let half_depth = crate::lift::CAR_DEPTH_M * 0.5;
        let wait_spot = DVec3::new(0.0, ys[0], half_depth + crate::lift::SILL_M);
        // Face straight toward the closed Concourse doorway (-Z => yaw = PI) while cab is down at Muni!
        let mut p = Player::new(wait_spot + DVec3::Y * 0.05, std::f64::consts::PI);
        for _ in 0..20 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        for tick in 0..180 {
            let input = StepInput { move_y: 1.0, sprint: true, jump: tick % 45 == 10, ..Default::default() };
            p.fixed_step(&mut cw, &input);
            let f = p.character.feet();
            assert!(
                f.z >= crate::lift::cab_z_outside_closed() - 1e-3,
                "tick {tick}: player clipped through closed landing doors to z={:.3} (min {:.3})",
                f.z,
                crate::lift::cab_z_outside_closed()
            );
            assert!(f.y >= ys[0] - 0.05, "tick {tick}: player fell into empty shaft y={:.3}", f.y);
            assert!(!p.in_lift_cab(&cw));
        }
    }

    #[test]
    fn interactive_elevator_free_walk_in_out_and_voluntary_floor_ride() {
        let (mut cw, ys) = make_interactive_three_stop_station();
        let half_depth = crate::lift::CAR_DEPTH_M * 0.5;
        let wait_spot = DVec3::new(0.0, ys[0], half_depth + crate::lift::SILL_M);
        let dt = tuning::FIXED_STEP_S;
        let mut p = Player::new(wait_spot + DVec3::Y * 0.05, std::f64::consts::PI);
        for _ in 0..20 {
            p.fixed_step(&mut cw, &StepInput::default());
        }

        // 1. Call cab to Concourse and wait for open doors.
        p.fixed_step(&mut cw, &StepInput { interact: true, ..Default::default() });
        while p.lift_shafts[0].phase != crate::lift::ShaftPhase::Open {
            p.fixed_step(&mut cw, &StepInput::default());
        }

        // 2. Walk straight inside the open cab with WASD (facing -Z => yaw = PI).
        for _ in 0..110 {
            p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(p.in_lift_cab(&cw), "walking through open doors must enter cab, feet={:?}", p.character.feet());
        assert!((p.character.feet().y - ys[0]).abs() < 0.03, "must stand smoothly on cab floor");
        assert!(matches!(p.lift_hud(&cw), Some(crate::lift::LiftHud::SelectFloor { current_stop: 0, ref stops, .. }) if stops.len() == 3));

        // 3. Move freely left/right inside cab walls and verify doors stay open > 10 s while inside!
        let mut min_x = p.character.feet().x;
        let mut max_x = p.character.feet().x;
        for _ in 0..45 {
            p.fixed_step(&mut cw, &StepInput { move_x: 1.0, ..Default::default() });
            min_x = min_x.min(p.character.feet().x);
            max_x = max_x.max(p.character.feet().x);
        }
        for _ in 0..90 {
            p.fixed_step(&mut cw, &StepInput { move_x: -1.0, ..Default::default() });
            min_x = min_x.min(p.character.feet().x);
            max_x = max_x.max(p.character.feet().x);
        }
        assert!(max_x - min_x > 0.75, "player must be able to walk freely side-to-side inside cab (span {:.2} m)", max_x - min_x);
        assert!(min_x >= -crate::lift::cab_half_width() - 1e-4 && max_x <= crate::lift::cab_half_width() + 1e-4);
        // Recenter X and wait 660 ticks (11 s > DWELL_S = 7 s): doors must stay open while inside!
        for _ in 0..35 {
            p.fixed_step(&mut cw, &StepInput { move_x: 1.0, ..Default::default() });
        }
        for _ in 0..660 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        assert_eq!(p.lift_shafts[0].phase, crate::lift::ShaftPhase::Open, "doors must stay open while player stands inside deciding");

        // 4. Walk back OUT before pressing any floor, then walk back IN again!
        p.yaw = 0.0; // facing +Z out of the cab
        for _ in 0..120 {
            p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(!p.in_lift_cab(&cw) && p.active_lift_shaft.is_none(), "player must walk cleanly back out, feet={:?}", p.character.feet());
        assert!((p.character.feet().y - ys[0]).abs() < 0.05);

        // Walk back in to ride down to BART (floor 3 => lift_floor = 3).
        p.yaw = std::f64::consts::PI;
        for _ in 0..120 {
            p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(p.in_lift_cab(&cw));

        // 5. Select floor 3 (BART, -14.39): doors close, cab descends while player walks freely & pans camera 360°!
        p.fixed_step(&mut cw, &StepInput { lift_floor: 3, ..Default::default() });
        assert_eq!(p.lift_shafts[0].phase, crate::lift::ShaftPhase::Closing);
        assert_eq!(p.lift_shafts[0].target, 2);

        let mut moving_ticks = 0usize;
        let mut travel_min_x = f64::INFINITY;
        let mut travel_max_x = f64::NEG_INFINITY;
        let mut prev_eye_y = p.camera_with_bounds(&cw, dt, 16.0 / 9.0, true, Some(ys[0] + 3.8)).eye.y;
        let mut prev_feet_y = p.character.feet().y;

        for step_i in 0..1200 {
            let phase_before = p.lift_shafts[0].phase;
            let input = if phase_before == crate::lift::ShaftPhase::Moving {
                p.look(0.03, 0.0);
                p.pitch = 0.60 * (moving_ticks as f64 * 0.03).sin();
                StepInput { move_x: if (moving_ticks / 40) % 2 == 0 { 1.0 } else { -1.0 }, ..Default::default() }
            } else {
                p.pitch = 0.0;
                StepInput::default()
            };
            p.fixed_step(&mut cw, &input);
            let feet = p.character.feet();
            let view = p.camera_with_bounds(&cw, dt, 16.0 / 9.0, true, Some(feet.y + 3.8));
            if p.lift_shafts[0].phase == crate::lift::ShaftPhase::Moving {
                moving_ticks += 1;
                travel_min_x = travel_min_x.min(feet.x);
                travel_max_x = travel_max_x.max(feet.x);
                let (_, car) = p.lift_car(&cw).expect("cab car state while riding");
                assert!((feet.y - car.centre.y).abs() < 0.03, "step {step_i}: feet drifted off moving cab floor");
                assert!(feet.z <= crate::lift::cab_z_front_closed() + 1e-4, "step {step_i}: clipped closed front doors during travel");
                let enc = camera::CameraEnclosure::lift_car(car);
                let lp = enc.to_local(view.eye);
                let (x_lim, z_back, z_front, y_min, y_max) = enc.inner_bounds();
                assert!(
                    lp.x.abs() <= x_lim + 1e-4 && lp.z >= z_back - 1e-4 && lp.z <= z_front + 1e-4 && lp.y >= y_min - 1e-4 && lp.y <= y_max + 1e-4,
                    "step {step_i}: camera clipped cab walls during free-walk travel: lp={lp:?}"
                );
                if moving_ticks > 3 {
                    let rel_dy = (view.eye.y - prev_eye_y) - (feet.y - prev_feet_y);
                    assert!(rel_dy.abs() < 0.08, "step {step_i}: vertical camera snap rel_dy={rel_dy:.4}");
                }
            }
            prev_eye_y = view.eye.y;
            prev_feet_y = feet.y;
            if p.lift_shafts[0].stop == 2 && p.lift_shafts[0].phase == crate::lift::ShaftPhase::Open {
                break;
            }
        }
        assert!(moving_ticks > 200, "expected smooth vertical travel, ran {moving_ticks} moving ticks");
        assert!(travel_max_x - travel_min_x > 0.5, "player must keep free WASD walking inside moving cab (span {:.2} m)", travel_max_x - travel_min_x);
        assert!((p.character.feet().y - ys[2]).abs() < 0.03, "arrived smoothly at BART y={:.2}, got {:.2}", ys[2], p.character.feet().y);

        // 6. Arrival must NEVER force-eject the player! Idle 180 ticks -> still inside cab with open doors!
        let arrival_feet = p.character.feet();
        for _ in 0..180 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        assert!(p.in_lift_cab(&cw), "arrival must not force-eject player from cab");
        assert!((p.character.feet() - arrival_feet).length() < 0.02);
        assert_eq!(p.lift_shafts[0].phase, crate::lift::ShaftPhase::Open);

        // 7. Quick-ride E inside cab rides to next floor (from stop 2 BART -> stop 0 Concourse) cleanly!
        p.fixed_step(&mut cw, &StepInput { interact: true, ..Default::default() });
        assert_eq!(p.lift_shafts[0].phase, crate::lift::ShaftPhase::Closing);
        assert_eq!(p.lift_shafts[0].target, 0, "E quick-ride wraps from BART (2) to Concourse (0)");
    }
}

/// The exact mount chosen by the game, independent of which vehicle is closest on a later tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountTarget {
    Car(usize),
    Bicycle(usize),
    Boat(usize),
}
