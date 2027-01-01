//! Fly mode in `--play`: O toggles it.
//!
//! A free camera leaves the player where they stand and flies anywhere,
//! through anything (no collision), as the windowed fly-through does
//! (window.rs). Unlike photo mode the world runs on: traffic, people, the
//! clock and the weather keep moving, and the simulation's focus, the
//! streamed models and the sound follow the camera. The player holds still
//! where they were left (a car held on its brakes); collision stays streamed
//! around the player, and leaving fly mode returns to the player's camera.
//!
//! Keys in fly mode: mouse look (click the window to capture the mouse);
//! W A S D fly along the view, E or Space up, Q down, Shift faster, Ctrl
//! slower, the wheel the cruising speed; T teleports the player to the
//! spot below the camera (`landing`, `teleport`) and ends fly mode there;
//! `[` `]` `\` and K step the clock and the weather as on foot; O or Esc
//! back to the player.
//!
//! `--no-fly-mode` takes it away (O does nothing; the game as before).

use crate::play::resident::abi::FlyInput;
use eo_player::input::{InputSettings, MOUSE_PITCH_RAD_PER_PX, MOUSE_YAW_RAD_PER_PX};
use eo_player::world::{CollisionWorld, layer};
use eo_player::{Mode, Player, tuning};
use eo_render::camera::Camera;
use glam::DVec3;
use std::collections::HashSet;

/// The key that enters and leaves fly mode (unbound in the game's map, eo-player `input.rs`).
pub const TOGGLE: winit::keyboard::KeyCode = winit::keyboard::KeyCode::KeyO;
/// In fly mode: teleport the player to the spot below the camera (unbound in the game's map).
pub const TELEPORT: winit::keyboard::KeyCode = winit::keyboard::KeyCode::KeyT;
/// How far below the camera a teleport looks for somewhere to stand (m).
pub const LANDING_PROBE_M: f64 = 3000.0;
/// A building's collision over a landing spot within this (m) means the camera
/// is inside or under it: no landing there (decks, on the street layer, may be overhead).
pub const COVER_PROBE_M: f64 = 80.0;
/// Deep enough to swim: `Player::is_swimming`'s water column (m).
pub const SWIM_DEPTH_M: f64 = 1.22;
/// A swimmer's feet below the still water on landing in the sea (m): deeper
/// than the 1.09 m `Player::is_swimming` asks for, so the body swims at once.
pub const SWIM_FEET_M: f64 = 1.2;
/// The cruising speed on entering (m/s): the windowed fly-through's (window.rs).
pub const START_SPEED_M_S: f64 = 12.0;
/// The wheel's range for the cruising speed (m/s).
pub const SPEED_MIN_M_S: f64 = 1.0;
pub const SPEED_MAX_M_S: f64 = 400.0;
/// One wheel notch scales the cruising speed by this.
pub const WHEEL_STEP: f64 = 1.25;
/// Shift and Ctrl: the fly-through's multipliers (window.rs).
pub const FAST: f64 = 5.0;
pub const SLOW: f64 = 0.2;
/// The view's pitch limit (radians), as photo mode and the fly-through.
pub const PITCH_LIMIT: f64 = 1.5;

/// Whether fly mode exists in this run (`--no-fly-mode`: none of it).
pub fn enabled() -> bool {
    enabled_in(std::env::args())
}

pub(crate) fn enabled_in(args: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    !args.into_iter().any(|a| a.as_ref() == "--no-fly-mode")
}

pub struct FlyMode {
    pub on: bool,
    pub eye: DVec3,
    /// Renderer convention: yaw 0 north (-z), toward east positive; pitch up positive (radians).
    pub yaw: f64,
    pub pitch: f64,
    /// The game camera's field of view on entering, kept while flying.
    pub fov_y_deg: f32,
    /// The cruising speed (the wheel); Shift and Ctrl scale it while held.
    pub speed_m_s: f64,
}

impl Default for FlyMode {
    fn default() -> Self {
        Self { on: false, eye: DVec3::ZERO, yaw: 0.0, pitch: 0.0, fov_y_deg: eo_render::camera::GAME_FOV_Y_DEG, speed_m_s: START_SPEED_M_S }
    }
}

impl FlyMode {
    /// Hold the revised lens for one submission. Undo and clearing a live
    /// override must go back to the lens inherited when flight started.
    pub(crate) fn with_lens(&self, fov_y_deg: f32) -> Self {
        Self { fov_y_deg, ..*self }
    }

    /// Enter at the game camera's pose and lens (the cruising speed is kept from the last flight).
    pub fn enter(&mut self, cam: &Camera) {
        self.on = true;
        self.eye = cam.eye.as_dvec3();
        self.yaw = f64::from(cam.yaw).rem_euclid(std::f64::consts::TAU);
        self.pitch = f64::from(cam.pitch).clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.fov_y_deg = cam.fov_y_deg;
    }

    pub fn leave(&mut self) {
        self.on = false;
    }

    /// The view direction (unit).
    pub fn forward(&self) -> DVec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        DVec3::new(sy * cp, sp, -cy * cp)
    }

    /// The speed the held keys fly at now (m/s).
    pub fn speed_now(&self, held: &HashSet<String>) -> f64 {
        let k = |c: &str| held.contains(c);
        let mut s = self.speed_m_s;
        if k("ShiftLeft") || k("ShiftRight") {
            s *= FAST;
        }
        if k("ControlLeft") || k("ControlRight") {
            s *= SLOW;
        }
        s
    }

    /// One frame: look by the mouse (the player's look settings), fly by the held keys.
    pub fn step(&mut self, held: &HashSet<String>, mouse: [f64; 2], dt: f64, look: &InputSettings) {
        let invert = if look.invert_y { -1.0 } else { 1.0 };
        let delta = [
            mouse[0] * MOUSE_YAW_RAD_PER_PX * look.look_x,
            -(mouse[1] * MOUSE_PITCH_RAD_PER_PX * look.look_y * invert),
        ];
        self.step_with_look(held, delta, dt);
    }

    /// One frame using relative yaw and pitch in radians, from either mouse
    /// motion or the live planet controller. The same camera applies the limits.
    pub(crate) fn step_with_look(&mut self, held: &HashSet<String>, delta: [f64; 2], dt: f64) {
        let k = |c: &str| held.contains(c);
        let axis = |a: bool, b: bool| (a as i32 - b as i32) as f64;
        let input = FlyInput {
            eye: self.eye.to_array(),
            yaw: self.yaw,
            pitch: self.pitch,
            yaw_delta: delta[0],
            pitch_delta: delta[1],
            pitch_limit: PITCH_LIMIT,
            axes: [
                axis(k("KeyW") || k("ArrowUp"), k("KeyS") || k("ArrowDown")),
                axis(k("KeyD") || k("ArrowRight"), k("KeyA") || k("ArrowLeft")),
                axis(k("KeyE") || k("Space"), k("KeyQ")),
            ],
            speed: self.speed_now(held),
            dt,
        };
        let pose = crate::play::resident::fly(&input);
        self.eye = DVec3::from_array(pose.eye);
        self.yaw = pose.yaw;
        self.pitch = pose.pitch;
    }

    /// The wheel: the cruising speed (a 25 % step a notch).
    pub fn wheel(&mut self, notches: f64) {
        self.speed_m_s = (self.speed_m_s * WHEEL_STEP.powf(notches)).clamp(SPEED_MIN_M_S, SPEED_MAX_M_S);
    }

    /// The renderer's camera.
    pub fn camera(&self, aspect: f32, far: f32) -> Camera {
        Camera { fov_y_deg: self.fov_y_deg, far, ..Camera::new(self.eye.as_vec3(), self.yaw as f32, self.pitch as f32, aspect) }
    }

    /// The camera's heading as the player's yaw (atan2(dx, dz): 0 faces +z): a
    /// teleported player faces the way the camera looked.
    pub fn heading(&self) -> f64 {
        let f = self.forward();
        f.x.atan2(f.z)
    }
}

/// Where a teleport from the camera at `eye` stands the player (the feet), or
/// why it cannot. The collision tiles there are made resident first (the
/// frame waits for any still to be cooked). The player lands on the first
/// thing straight below the camera that the body could stand on: a roof, a
/// deck, a street, the ground. Over the sea (deeper than `SWIM_DEPTH_M`, with
/// nothing to stand on above the water) the player swims: at the surface, or
/// with the camera underwater, at its depth. With the camera under the ground
/// the player stands on the surface a map arrival takes there. Refused: a
/// slope steeper than the body can stand on, a spot inside or under a
/// building, or one with no room for the body.
pub fn landing(cw: &mut CollisionWorld, eye: DVec3) -> Result<DVec3, &'static str> {
    let (x, z) = (eye.x, eye.z);
    let ground = cw.ground.ground_y(x, z);
    cw.ensure_step_tiles(DVec3::new(x, ground, z));
    cw.physics.detect_collisions(&(), &()); // the broad phase over the tiles just made resident, so the probes meet them
    let solid = layer::WORLD | layer::STREET;
    let below = cw.raycast(eye, DVec3::NEG_Y, LANDING_PROBE_M, solid, None);
    if let Some((floor, surface)) = cw.ground.water_column(x, z).filter(|(floor, surface)| surface - floor > SWIM_DEPTH_M)
        && below.as_ref().is_none_or(|hit| hit.point.y < surface)
    {
        let y = (eye.y - f64::from(crate::bench::EYE_HEIGHT_M)).min(surface - SWIM_FEET_M).max(floor + 0.1);
        return Ok(DVec3::new(x, y, z));
    }
    let walkable = tuning::capsule::MAX_SLOPE_DEGREES.to_radians().cos();
    let feet = match below {
        Some(hit) if hit.normal.y < walkable => return Err("too steep to stand on"),
        Some(hit) => hit.point,
        None => DVec3::new(x, cw.arrival_y(x, z), z),
    };
    let up = feet + DVec3::Y * 0.05;
    if cw.raycast(up, DVec3::Y, COVER_PROBE_M, layer::WORLD, None).is_some() {
        return Err("inside or under a building");
    }
    let body = 2.0 * (tuning::capsule::HALF_HEIGHT_M + tuning::capsule::RADIUS_M) + 0.1;
    if cw.raycast(up, DVec3::Y, body, solid, None).is_some() {
        return Err("no room to stand");
    }
    Ok(feet)
}

/// Stand the player at `feet` facing `yaw`: still, on foot and off any lift,
/// as an online fast-travel arrival (eo-net `arrival_state`), but on the
/// surface `landing` found, and with the cars left where they were (parked
/// beside the player, as the arrival puts them, they could land in a wall);
/// the one driven is held on its brakes.
pub fn teleport(player: &mut Player, cw: &mut CollisionWorld, feet: DVec3, yaw: f64) {
    let mut cars = player.state(cw).vehicles;
    if let Mode::Driving(i) = player.mode
        && let Some(car) = cars.get_mut(i)
    {
        car.controls = [0.0; 3];
        car.handbrake = true;
        car.linvel = [0.0; 3];
        car.angvel = [0.0; 3];
    }
    let mut s = eo_net::game::arrival_state(player, cw, feet.x, feet.z, yaw);
    s.character.position = eo_player::character::Character::new(feet).position.to_array();
    s.vehicles = cars;
    player.set_state(cw, &s);
    cw.pump(feet);
}

/// The named street nearest (x, z), for the teleport's notice.
pub fn nearest_street(city: &eo_data::City, x: f64, z: f64) -> Option<&str> {
    nearest_road(city, x, z, |r| !r.name.trim().is_empty()).map(|(r, _, _)| r.name.as_str())
}

/// The road nearest (x, z) of those `keep` takes: the road, the nearest point on it and the distance (m).
pub fn nearest_road<'a>(city: &'a eo_data::City, x: f64, z: f64, keep: impl Fn(&eo_data::Road) -> bool) -> Option<(&'a eo_data::Road, glam::DVec2, f64)> {
    let here = glam::DVec2::new(x, z);
    let mut best: Option<(&eo_data::Road, glam::DVec2, f64)> = None;
    for road in city.roads.iter().filter(|r| keep(r)) {
        for seg in road.points64.windows(2) {
            let a = glam::DVec2::from_array(seg[0]);
            let ab = glam::DVec2::from_array(seg[1]) - a;
            let t = ((here - a).dot(ab) / ab.length_squared().max(f64::EPSILON)).clamp(0.0, 1.0);
            let p = a + t * ab;
            let d = here.distance(p);
            if best.is_none_or(|b| d < b.2) {
                best = Some((road, p, d));
            }
        }
    }
    best
}

/// The pause map's teleport snaps to a mapped street or path within this of the click (m).
pub const MAP_SNAP_M: f64 = 40.0;
/// A map teleport looks down from this far over the ground (m): over every roof and tower.
pub const MAP_DROP_M: f64 = 1000.0;

/// Where a teleport to the pause map's pin at (x, z) stands the player: on the
/// mapped street or path nearest the pin within `MAP_SNAP_M` (not a freeway or
/// its ramps, nor a road in a tunnel), else at the pin itself, landing as fly
/// mode's teleport does from high over that point (`landing`: the street, or a
/// deck over it; at the pin, the ground, a roof, or the sea to swim in).
pub fn map_landing(cw: &mut CollisionWorld, city: &eo_data::City, x: f64, z: f64) -> Result<DVec3, &'static str> {
    let (tx, tz) = match nearest_road(city, x, z, walkable_road) {
        Some((_, p, d)) if d <= MAP_SNAP_M => (p.x, p.y),
        _ => (x, z),
    };
    let top = cw.ground.ground_y(tx, tz).max(0.0) + MAP_DROP_M;
    landing(cw, DVec3::new(tx, top, tz))
}

/// A road a map teleport may stand the player on: a mapped street or path, not
/// a freeway or its ramps, nor a road in a tunnel (`map_landing`, map_pois.rs).
pub fn walkable_road(r: &eo_data::Road) -> bool {
    !r.tunnel && !matches!(r.highway.as_str(), "motorway" | "motorway_link" | "trunk" | "trunk_link")
}

/// Whether the pause map teleports in this run (`--no-map-teleport`: the map as before).
pub fn map_teleport_enabled() -> bool {
    map_teleport_in(std::env::args())
}

pub(crate) fn map_teleport_in(args: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    !args.into_iter().any(|a| a.as_ref() == "--no-map-teleport")
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    const DT: f64 = 0.5;

    fn keys(k: &[&str]) -> HashSet<String> {
        k.iter().map(|s| (*s).to_string()).collect()
    }

    fn flying() -> FlyMode {
        let mut f = FlyMode::default();
        f.enter(&Camera { fov_y_deg: 58.0, ..Camera::new(Vec3::new(10.0, 2.0, -5.0), 0.0, 0.0, 16.0 / 9.0) });
        f
    }

    #[test]
    fn it_starts_at_the_game_cameras_pose_and_lens() {
        let mut f = FlyMode::default();
        assert!(!f.on);
        let game = Camera { fov_y_deg: 58.0, ..Camera::new(Vec3::new(10.0, 2.0, -5.0), 0.7, -0.2, 16.0 / 9.0) };
        f.enter(&game);
        assert!(f.on);
        let cam = f.camera(16.0 / 9.0, 9000.0);
        assert!((cam.eye - game.eye).length() < 1e-5 && (cam.yaw - 0.7).abs() < 1e-6 && (cam.pitch + 0.2).abs() < 1e-6);
        assert_eq!((cam.fov_y_deg, cam.far), (58.0, 9000.0));
        assert!((cam.forward() - game.forward()).length() < 1e-5, "the same view");
        f.leave();
        assert!(!f.on);
    }

    #[test]
    fn a_live_lens_changes_only_the_submitted_flight_projection() {
        let fly = flying();
        let submitted = |f: &FlyMode| f.camera(16. / 9., 80_000_000.);
        let before = submitted(&fly);
        let edited = submitted(&fly.with_lens(62.));
        assert_eq!(edited.fov_y_deg, 62.);
        assert_ne!(before.view_proj(), edited.view_proj());
        assert_eq!((edited.eye, edited.forward(), edited.far), (before.eye, before.forward(), before.far));
        assert_eq!(submitted(&fly).view_proj(), before.view_proj());
    }

    #[test]
    fn nothing_held_holds_the_camera_still() {
        let mut f = flying();
        let eye = f.eye;
        f.step(&keys(&[]), [0.0, 0.0], DT, &InputSettings::default());
        assert_eq!(f.eye, eye);
    }

    #[test]
    fn w_flies_along_the_view_at_the_cruising_speed_through_anything() {
        let mut f = flying();
        f.pitch = -0.5; // looking down: W dives along the view (no ground, no collision)
        let (eye, fwd) = (f.eye, f.forward());
        f.step(&keys(&["KeyW"]), [0.0, 0.0], DT, &InputSettings::default());
        assert!((f.eye - (eye + fwd * START_SPEED_M_S * DT)).length() < 1e-9, "{:?}", f.eye);
        assert!(f.eye.y < eye.y);
        // A D strafe level, at right angles to the view.
        let eye = f.eye;
        f.step(&keys(&["KeyD"]), [0.0, 0.0], DT, &InputSettings::default());
        let d = f.eye - eye;
        assert!(d.y.abs() < 1e-12 && d.dot(fwd).abs() < 1e-9 && (d.length() - START_SPEED_M_S * DT).abs() < 1e-9);
        assert!(d.x > 0.0, "yaw 0 looks north (-z): right is east (+x)");
    }

    #[test]
    fn e_and_space_rise_and_q_sinks_whatever_the_pitch() {
        for key in ["KeyE", "Space"] {
            let mut f = flying();
            f.pitch = 0.9;
            let eye = f.eye;
            f.step(&keys(&[key]), [0.0, 0.0], DT, &InputSettings::default());
            assert!((f.eye - (eye + DVec3::Y * START_SPEED_M_S * DT)).length() < 1e-9, "{key}");
        }
        let mut f = flying();
        let eye = f.eye;
        f.step(&keys(&["KeyQ"]), [0.0, 0.0], DT, &InputSettings::default());
        assert!((f.eye - (eye - DVec3::Y * START_SPEED_M_S * DT)).length() < 1e-9);
    }

    #[test]
    fn diagonals_fly_no_faster_than_straight() {
        let mut f = flying();
        let eye = f.eye;
        f.step(&keys(&["KeyW", "KeyD", "KeyE"]), [0.0, 0.0], DT, &InputSettings::default());
        assert!(((f.eye - eye).length() - START_SPEED_M_S * DT).abs() < 1e-9);
    }

    #[test]
    fn flight_preserves_pose_and_speed_across_mixed_inputs() {
        let mut f = flying();
        let look = InputSettings { look_x: 1.2, look_y: 0.8, invert_y: true, ..Default::default() };
        let start = f.eye;
        f.wheel(1.);
        f.step(&keys(&["ArrowUp", "KeyA", "Space", "ShiftRight"]), [123., 65.], DT, &look);
        assert_eq!(f.yaw, 123. * MOUSE_YAW_RAD_PER_PX * look.look_x);
        assert_eq!(f.pitch, 65. * MOUSE_PITCH_RAD_PER_PX * look.look_y);
        let (sy, cy) = f.yaw.sin_cos();
        let direction = (f.forward() - DVec3::new(cy, 0., sy) + DVec3::Y).normalize();
        let expected = start + direction * (START_SPEED_M_S * WHEEL_STEP * FAST) * DT;
        assert!((f.eye - expected).length() < 1e-12);
        let eye = f.eye;
        f.step(&keys(&["KeyW", "ArrowDown", "KeyQ", "KeyE"]), [0.; 2], DT, &look);
        assert_eq!(f.eye, eye);
        assert_eq!(f.speed_m_s, START_SPEED_M_S * WHEEL_STEP);
    }

    #[test]
    fn shift_and_ctrl_scale_the_speed_and_the_wheel_sets_it_within_its_range() {
        let f = flying();
        assert_eq!(f.speed_now(&keys(&["ShiftLeft"])), START_SPEED_M_S * FAST);
        assert_eq!(f.speed_now(&keys(&["ControlRight"])), START_SPEED_M_S * SLOW);
        let mut f = flying();
        f.wheel(2.0);
        assert!((f.speed_m_s - START_SPEED_M_S * WHEEL_STEP * WHEEL_STEP).abs() < 1e-9);
        f.wheel(-2.0);
        assert!((f.speed_m_s - START_SPEED_M_S).abs() < 1e-9);
        f.wheel(100.0);
        assert_eq!(f.speed_m_s, SPEED_MAX_M_S);
        f.wheel(-100.0);
        assert_eq!(f.speed_m_s, SPEED_MIN_M_S);
        // the cruising speed is kept for the next flight.
        let mut f = flying();
        f.wheel(3.0);
        let s = f.speed_m_s;
        f.leave();
        f.enter(&Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0));
        assert_eq!(f.speed_m_s, s);
    }

    #[test]
    fn the_mouse_turns_the_view_with_the_players_look_settings() {
        let mut f = flying();
        f.step(&keys(&[]), [100.0, 0.0], DT, &InputSettings::default());
        assert!((f.yaw - 100.0 * MOUSE_YAW_RAD_PER_PX).abs() < 1e-12, "right turns east");
        let pitch = f.pitch;
        f.step(&keys(&[]), [0.0, 100.0], DT, &InputSettings::default());
        assert!(f.pitch < pitch, "the mouse down looks down");
        let mut f = flying();
        f.step(&keys(&[]), [0.0, 100.0], DT, &InputSettings { invert_y: true, ..Default::default() });
        assert!(f.pitch > 0.0, "inverted: down looks up");
        let mut f = flying();
        f.step(&keys(&[]), [0.0, -1e6], DT, &InputSettings::default());
        assert_eq!(f.pitch, PITCH_LIMIT);
        f.step(&keys(&[]), [0.0, 1e6], DT, &InputSettings::default());
        assert_eq!(f.pitch, -PITCH_LIMIT);
    }

    #[test]
    fn a_teleported_player_faces_the_way_the_camera_looked() {
        let mut f = flying();
        for (yaw, toward) in [(0.0, DVec3::NEG_Z), (std::f64::consts::FRAC_PI_2, DVec3::X), (std::f64::consts::PI, DVec3::Z)] {
            f.yaw = yaw;
            f.pitch = -1.2; // looking steeply down: the heading still follows the yaw
            let h = f.heading();
            // the player's facing for a yaw (`spawn_car_ahead`: ahead is (sin, cos)).
            let ahead = DVec3::new(h.sin(), 0.0, h.cos());
            assert!((ahead - toward).length() < 1e-9, "yaw {yaw}: {ahead:?}");
        }
    }

    #[test]
    fn only_the_switch_takes_it_away() {
        // the test binary's command line has no `--no-fly-mode`.
        assert!(enabled());
    }
}
