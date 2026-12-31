//! Camera rigs, ported from the JS game:
//!
//! * the on-foot shoulder camera, `updateOnFootCamera` (src/player/on-foot-camera.js,
//!   `on-foot-shoulder-camera-v9-over-head-wall-aware`): boom, rest tilt, run and
//!   sprint pull-back, shoulder offset with the walled-shoulder swap, five-rail
//!   plus swept-ball wall probe, anti-crush rise, swing round occluders, back-to-
//!   the-wall swing, whiskers, curb-step pivot filter, body-cull hysteresis;
//! * the drive orbit and pose, `createDriveCameraState` / `applyDriveLook` /
//!   `updateDriveCamera` / `driveCameraPose` / `liftedAim` / `resolveCameraCollision`
//!   (src/citygen/player-camera-rig.js) with `vehicleCameraSizing` and
//!   `fitVehicleCameraDistance` (src/player/drive-camera-framing.js).
//!
//! Not ported: the drive camera's dynamics layer (src/player/drive-camera-dynamics.js,
//! heading lag, speed pull-back, shake, look-ahead) and its obstruction recovery
//! (drive-camera-obstruction.js); the swept near-plane box is a ray here. `--camera-feel`
//! (eo-app, off by default) adds a dynamics layer of its own, not the JS one: heading lag, a
//! lens spring and look-ahead (`DriveCamera::pose_feel`) and trauma shake for every camera
//! (`feel`); off, the cameras are the port's, bit for bit.
//!
//! The JS has no separate first-person mode: when the boom is crushed below
//! `bodyCullDistance` the avatar is dropped and the view reads as first person
//! (`bodyVisible`). That flag is carried through.
//!
//! Probes are a trait so the same code runs against the Rapier world or an
//! analytic scene (the JS oracle test). All arithmetic is f64 as in the JS.

use glam::DVec3;

#[derive(Clone, Copy, Debug)]
pub struct ProbeHit {
    pub distance: f64,
    /// A traffic body (soft obstruction), not a wall.
    pub soft: bool,
}

/// `probe({ origin, direction, maxDistance, radius })`.
pub trait CameraProbe {
    fn probe(&mut self, origin: DVec3, direction: DVec3, max_distance: f64, radius: Option<f64>) -> Option<ProbeHit>;
}

fn clamp(v: f64, a: f64, b: f64) -> f64 {
    v.max(a).min(b)
}
fn damp(a: f64, b: f64, rate: f64, dt: f64) -> f64 {
    a + (b - a) * (1.0 - (-rate * dt).exp())
}

/// `ON_FOOT_CAMERA`.
pub mod on_foot {
    const WALK_DISTANCE_M: f64 = 4.43;
    const PIVOT_HEIGHT_M: f64 = 1.43;
    const WALK_LENS_HEIGHT_M: f64 = 2.5;
    pub const WALK_DISTANCE: f64 = WALK_DISTANCE_M;
    pub const RUN_DISTANCE: f64 = 4.83;
    // At 50° vertical and 16:9, half a metre of shoulders fills 14% of the width.
    // Keep the same rest pitch. Running gives the player a view of the ground again.
    pub const CLOSE_WALK_M: f64 = 2.9;
    pub const CLOSE_RUN_M: f64 = 3.3;
    /// The close camera outdoors: the lens about at the shoulders (its elevation over the pivot,
    /// rad), this far to the side (m) and aimed this much over the line to the pivot (m), so the
    /// body stands on the left third, low in the picture.
    pub const CLOSE_ELEVATION: f64 = 0.04;
    pub const CLOSE_SHOULDER: f64 = 0.9;
    pub const CLOSE_AIM_UP: f64 = 0.22;
    pub const AIM_DISTANCE: f64 = 2.2;
    pub const COVER_DISTANCE: f64 = 3.0;
    pub const WALK_FOV: f64 = 50.0;
    pub const RUN_FOV: f64 = 53.0;
    pub const AIM_FOV: f64 = 42.0;
    pub const SPRINT_FROM_MPS: f64 = 5.8;
    pub const SPRINT_FULL_MPS: f64 = 7.2;
    pub const SPRINT_FOV_KICK: f64 = 5.0;
    pub const SPRINT_DISTANCE_ADD: f64 = 0.4;
    pub const SPRINT_RATE: f64 = 3.0;
    pub const PIVOT_HEIGHT: f64 = PIVOT_HEIGHT_M;
    pub const PIVOT_SLACK: f64 = 0.28;
    pub fn rest_elevation() -> f64 {
        if eo_data::groundscale::low_camera() {
            return ((LOW_LENS_HEIGHT_M - PIVOT_HEIGHT_M) / LOW_WALK_DISTANCE_M).asin();
        }
        ((WALK_LENS_HEIGHT_M - PIVOT_HEIGHT_M) / WALK_DISTANCE_M).asin()
    }
    // the lower on-foot camera (the street-size choice (d)): the lens at
    // 1.9 m instead of 2.5 m (7.1 degrees over the pivot instead of 14.0), the boom
    // 3.8 m walking / 4.2 m running instead of 4.43 / 4.83: the default (groundscale::low_camera); `--default-camera` gives the JS values above.
    const LOW_LENS_HEIGHT_M: f64 = 1.9;
    const LOW_WALK_DISTANCE_M: f64 = 3.8;
    const LOW_RUN_DISTANCE_M: f64 = 4.2;
    pub fn walk_distance() -> f64 {
        if eo_data::groundscale::low_camera() { LOW_WALK_DISTANCE_M } else { WALK_DISTANCE }
    }
    pub fn run_distance() -> f64 {
        if eo_data::groundscale::low_camera() { LOW_RUN_DISTANCE_M } else { RUN_DISTANCE }
    }
    pub const ELEVATION_MIN: f64 = -1.25;
    pub const ELEVATION_MAX: f64 = 1.15;
    pub const SHOULDER: f64 = 0.5;
    pub const AIM_SHOULDER: f64 = 0.7;
    pub const AIM_RISE: f64 = 0.5;
    pub const RADIUS: f64 = 0.22;
    pub const CLEARANCE: f64 = 0.16;
    pub const RECOVER_RATE: f64 = 4.0;
    pub const RISE_STEPS: [f64; 3] = [0.1, 0.22, 0.45];
    pub const RISE_TARGET: f64 = 0.75;
    pub const RISE_RATE: f64 = 6.0;
    pub const RISE_MIN_GAIN_M: f64 = 0.6;
    pub const MIN_DISTANCE: f64 = 0.35;
    /// The lens stays this far off a wall nearer than `MIN_DISTANCE`: more than the picture's near
    /// plane (0.075 m), so the wall is never cut open.
    pub const WALL_KEEP_M: f64 = 0.1;
    pub const BODY_CULL_DISTANCE: f64 = 0.95;
    pub const BODY_REVEAL_DISTANCE: f64 = 1.18;
    pub const SOFT_IGNORE_DISTANCE: f64 = 0.34;
    pub const SOFT_MIN_DISTANCE: f64 = 1.35;
    pub const HANDOVER_SECONDS: f64 = 0.55;
    pub const HANDOVER_RATE: f64 = 7.0;
    pub const HANDOVER_MAX_STEP_M: f64 = 0.75;
    pub const AIM_IN_BOOM_MPS: f64 = 15.0;
    pub const SWING_STEPS: [f64; 2] = [0.4, 0.75];
    pub const SWING_COST_PER_RAD: f64 = 0.55;
    pub const SWING_RATE: f64 = 6.0;
    pub const SWING_RETURN_RATE: f64 = 2.2;
    pub const MIN_VISIBLE_DISTANCE: f64 = 0.7;
    pub const WALL_SWING_STEPS: [f64; 3] = [1.25, 1.42, 1.57];
    pub const WALL_SWING_ENTER_M: f64 = 0.95;
    pub const WALL_SWING_REACH: f64 = 0.6;
    pub const SWEEP_RADIUS: f64 = 0.16;
    pub const WALL_SENSE_M: f64 = 1.25;
    pub const SWAP_MARGIN_M: f64 = 0.45;
    pub const SWAP_RELEASE_M: f64 = 0.6;
    pub const SWAP_RATE: f64 = 3.2;
    pub const WHISKER_M: f64 = 1.0;
    pub const WHISKER_MAX_PUSH_M: f64 = 0.75;
    pub const WHISKER_RATE: f64 = 7.0;
    pub const FOLLOW_RATE: f64 = 20.0;
    // Interior third-person mode (e.g. underground subway stations): tighter over-the-shoulder
    // boom, slightly wider FOV, gentler elevation, no upward anti-crush ceiling push, no 90 deg
    // corridor camera whip, stable shoulder side, tamed whisker, and hard ceiling soffit clearance.
    pub const INTERIOR_WALK_DISTANCE: f64 = 2.25;
    pub const INTERIOR_RUN_DISTANCE: f64 = 2.55;
    pub const INTERIOR_SHOULDER: f64 = 0.24;
    pub const INTERIOR_LENS_HEIGHT_M: f64 = 1.66;
    pub const INTERIOR_WALK_FOV: f64 = 56.0;
    pub const INTERIOR_RUN_FOV: f64 = 59.0;
    pub const INTERIOR_RATE: f64 = 5.0;
    pub const INTERIOR_WHISKER_M: f64 = 0.45;
    pub const INTERIOR_WHISKER_MAX_PUSH_M: f64 = 0.16;
    pub const INTERIOR_RECOVER_RATE: f64 = 3.2;
    pub const INTERIOR_BODY_CULL_DISTANCE: f64 = 0.48;
    pub const INTERIOR_BODY_REVEAL_DISTANCE: f64 = 0.58;
    pub const CEILING_CLEARANCE_M: f64 = 0.34;
    /// How long before a rail stands behind a sinking rider the lens starts to lift over it, s (the
    /// lift is nearly up in two of `RISE_RATE`'s time constants), and the most it looks ahead, m.
    pub const STEP_OVER_AHEAD_S: f64 = 0.4;
    pub const STEP_OVER_AHEAD_M: f64 = 0.8;
    pub fn interior_rest_elevation() -> f64 {
        ((INTERIOR_LENS_HEIGHT_M - PIVOT_HEIGHT_M) / INTERIOR_WALK_DISTANCE).asin()
    }
    // Enclosed vertical-lift cab third-person mode (e.g. Embarcadero 2.0 x 1.6 x 2.35 m cab):
    // tight shoulder framing strictly inside cab walls/doors/ceiling, wider FOV, moving-frame
    // vertical tracking (zero accel lag/snap), disabled swing/rise/whisker, and close-quarters
    // body-cull hysteresis so 3rd-person stays smooth and flicker-free across 360 deg yaw.
    pub const CAB_DISTANCE: f64 = 0.82;
    pub const CAB_SHOULDER: f64 = 0.20;
    pub const CAB_LENS_HEIGHT_M: f64 = 1.54;
    pub const CAB_FOV: f64 = 60.0;
    pub const CAB_RATE: f64 = 7.0;
    pub const CAB_WALL_PAD_M: f64 = 0.14;
    pub const CAB_DOOR_INSET_M: f64 = 0.03;
    pub const CAB_CEILING_PAD_M: f64 = 0.26;
    pub const CAB_FLOOR_PAD_M: f64 = 0.35;
    pub const CAB_MIN_DISTANCE: f64 = 0.22;
    pub const CAB_BODY_CULL_DISTANCE: f64 = 0.45;
    pub const CAB_BODY_REVEAL_DISTANCE: f64 = 0.54;
    pub fn cab_rest_elevation() -> f64 {
        ((CAB_LENS_HEIGHT_M - PIVOT_HEIGHT_M) / CAB_DISTANCE).asin()
    }
}

/// Oriented moving cabin enclosure (e.g. an elevator cab) that bounds the on-foot
/// third-person camera strictly inside its inner walls, doors, floor and ceiling.
#[derive(Clone, Copy, Debug)]
pub struct CameraEnclosure {
    /// World position of the cabin floor center (e.g. `lift::CarState::centre`).
    pub centre: DVec3,
    /// Yaw the cabin doors face (`forward = (sin yaw, 0, cos yaw)`).
    pub yaw: f64,
    /// Inner half-width across the cabin (`CAR_WIDTH_M * 0.5`).
    pub half_width: f64,
    /// Inner half-depth along the cabin (`CAR_DEPTH_M * 0.5`).
    pub half_depth: f64,
    /// Inner ceiling height above `centre.y` (`CAR_HEIGHT_M`).
    pub height: f64,
    /// Front door openness (`0.0` shut .. `1.0` open). While open during boarding/exiting,
    /// the camera can glide smoothly through the doorway aperture (`door_half_width x door_height`).
    pub door_open: f64,
    /// Half-width of the front doorway aperture (`CAR_DOOR_M * 0.5`).
    pub door_half_width: f64,
    /// Height of the front doorway aperture (`CAR_DOOR_H_M`).
    pub door_height: f64,
}

impl CameraEnclosure {
    /// Standard passenger elevator cab enclosure around `car` (`eo_landmarks::access::CAR_*`).
    pub fn lift_car(car: crate::lift::CarState) -> Self {
        Self {
            centre: car.centre,
            yaw: car.yaw,
            half_width: eo_landmarks::access::CAR_WIDTH_M * 0.5,
            half_depth: eo_landmarks::access::CAR_DEPTH_M * 0.5,
            height: eo_landmarks::access::CAR_HEIGHT_M,
            door_open: car.doors,
            door_half_width: eo_landmarks::access::CAR_DOOR_M * 0.5,
            door_height: eo_landmarks::access::CAR_DOOR_H_M,
        }
    }

    /// World point `p` in cab-local coordinates `(right, up, forward)` relative to `centre`.
    #[inline]
    pub fn to_local(&self, p: DVec3) -> DVec3 {
        let d = p - self.centre;
        let (s, c) = self.yaw.sin_cos();
        DVec3::new(-c * d.x + s * d.z, d.y, s * d.x + c * d.z)
    }

    /// Cab-local `(right, up, forward)` point back to world coordinates.
    #[inline]
    pub fn to_world(&self, local: DVec3) -> DVec3 {
        let (s, c) = self.yaw.sin_cos();
        DVec3::new(
            self.centre.x - c * local.x + s * local.z,
            self.centre.y + local.y,
            self.centre.z + s * local.x + c * local.z,
        )
    }

    /// World direction vector in cab-local `(right, up, forward)` coordinates.
    #[inline]
    pub fn dir_to_local(&self, dir: DVec3) -> DVec3 {
        let (s, c) = self.yaw.sin_cos();
        DVec3::new(-c * dir.x + s * dir.z, dir.y, s * dir.x + c * dir.z)
    }

    /// True when `feet` stand inside (or on the immediate threshold of) this cab.
    #[inline]
    pub fn contains_feet(&self, feet: DVec3) -> bool {
        let l = self.to_local(feet);
        l.x.abs() <= self.half_width + 0.05
            && l.z >= -self.half_depth - 0.05
            && l.z <= self.half_depth + 0.15
            && l.y >= -0.35
            && l.y <= self.height + 0.25
    }

    #[inline]
    pub fn inner_bounds(&self) -> (f64, f64, f64, f64, f64) {
        use on_foot as c;
        let x_lim = (self.half_width - c::CAB_WALL_PAD_M).max(0.15);
        let z_back = -(self.half_depth - c::CAB_WALL_PAD_M).max(0.15);
        let z_front = (self.half_depth - c::CAB_DOOR_INSET_M - c::CAB_WALL_PAD_M).max(0.15);
        let y_min = c::CAB_FLOOR_PAD_M;
        let y_max = (self.height - c::CAB_CEILING_PAD_M).max(y_min + 0.4);
        (x_lim, z_back, z_front, y_min, y_max)
    }

    #[inline]
    fn doorway_open_at(&self, local_x: f64, local_y: f64) -> bool {
        use on_foot as c;
        self.door_open > 0.65
            && local_x.abs() <= (self.door_half_width - c::CAB_WALL_PAD_M).max(0.10)
            && local_y >= c::CAB_FLOOR_PAD_M
            && local_y <= (self.door_height - c::CAB_CEILING_PAD_M).max(c::CAB_FLOOR_PAD_M + 0.3)
    }

    /// Clamp a camera pivot inside the cab so ray bounds always start cleanly inside.
    fn clamp_pivot(&self, pivot: DVec3) -> DVec3 {
        let (x_lim, z_back, z_front, y_min, y_max) = self.inner_bounds();
        let mut lp = self.to_local(pivot);
        let x_pad = (x_lim - 0.06).max(0.05);
        lp.x = clamp(lp.x, -x_pad, x_pad);
        lp.y = clamp(lp.y, y_min + 0.06, (y_max - 0.06).max(y_min + 0.06));
        if self.door_open <= 0.65 {
            lp.z = clamp(lp.z, z_back + 0.06, (z_front - 0.06).max(z_back + 0.06));
        } else {
            lp.z = clamp(lp.z, z_back + 0.06, self.half_depth + 0.25);
        }
        self.to_world(lp)
    }

    /// Maximum ray distance from `origin` along unit `dir` before hitting any padded inner
    /// cab wall, closed door, floor or ceiling. Returns `None` if clear up to `max_dist`.
    fn ray_limit(&self, origin: DVec3, dir: DVec3, max_dist: f64) -> Option<f64> {
        let (x_lim, z_back, z_front, y_min, y_max) = self.inner_bounds();
        let o = self.to_local(origin);
        let d = self.dir_to_local(dir);
        let mut best = max_dist;
        let mut hit = false;
        let doors_open = self.door_open > 0.65;

        // Check front door face first so we know if the ray exits cleanly through the open doorway.
        let mut exits_doorway_at: Option<f64> = None;
        if d.z > 1e-6 && o.z <= z_front + 0.05 {
            let t = ((z_front - o.z) / d.z).max(0.0);
            if t < best {
                let hx = o.x + d.x * t;
                let hy = o.y + d.y * t;
                if self.doorway_open_at(hx, hy) {
                    exits_doorway_at = Some(t);
                } else {
                    best = t;
                    hit = true;
                }
            }
        }

        let mut consider = |t: f64| {
            let t = t.max(0.0);
            if t >= best {
                return;
            }
            if doors_open {
                let hz = o.z + d.z * t;
                if exits_doorway_at.is_some_and(|td| t > td + 1e-4) || hz > z_front + 0.05 {
                    return;
                }
            }
            best = t;
            hit = true;
        };

        if d.x > 1e-6 {
            consider((x_lim - o.x) / d.x);
        } else if d.x < -1e-6 {
            consider((-x_lim - o.x) / d.x);
        }
        if d.z < -1e-6 && o.z >= z_back - 0.05 {
            consider((z_back - o.z) / d.z);
        }
        if d.y > 1e-6 {
            consider((y_max - o.y) / d.y);
        } else if d.y < -1e-6 {
            consider((y_min - o.y) / d.y);
        }
        hit.then_some(best)
    }

    /// Belt-and-suspenders final position clamp inside the cab (permits lobby positions reached
    /// cleanly through the open doorway aperture during boarding/exiting).
    fn clamp_position(&self, pivot: DVec3, pos: DVec3) -> DVec3 {
        let (x_lim, z_back, z_front, y_min, y_max) = self.inner_bounds();
        let mut lp = self.to_local(pos);
        if self.door_open > 0.65 && lp.z > z_front + 1e-4 {
            let lo = self.to_local(pivot);
            if lo.z > z_front {
                return pos;
            }
            let dz = lp.z - lo.z;
            if dz > 1e-6 {
                let f = ((z_front - lo.z) / dz).clamp(0.0, 1.0);
                let cx = lo.x + (lp.x - lo.x) * f;
                let cy = lo.y + (lp.y - lo.y) * f;
                if self.doorway_open_at(cx, cy) {
                    return pos;
                }
            }
        }
        lp.x = clamp(lp.x, -x_lim, x_lim);
        lp.z = clamp(lp.z, z_back, z_front);
        lp.y = clamp(lp.y, y_min, y_max);
        self.to_world(lp)
    }
}

/// The head of a walking person: up and down twice a stride, side to side once, in metres.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeadBob {
    /// Steps taken (a whole one a footfall).
    steps: f64,
    /// How much of the movement is on, 0..1: none standing, less on stairs.
    on: f64,
}

/// A step's length (m), and the head's rise and sway either side of rest (m).
const STEP_M: f64 = 0.72;
const BOB_UP_M: f64 = 0.01;
const BOB_SIDE_M: f64 = 0.01;

impl HeadBob {
    /// The frame's (up, right) offset of the eye for a body covering `speed` m/s across the
    /// ground and `climb` m/s up or down.
    pub fn step(&mut self, speed: f64, climb: f64, dt: f64) -> (f64, f64) {
        // A tentative step should not trigger a full stride's sway.
        // Reach full amplitude at two steps per second.
        let walking = ((speed - 0.25) / (2.0 * STEP_M - 0.25)).clamp(0., 1.);
        let want = walking * if climb.abs() > 0.25 { 0.45 } else { 1.0 };
        self.on += (want - self.on) * (1.0 - (-6.0 * dt).exp());
        self.steps += speed.min(3.0) * dt / STEP_M;
        let turn = std::f64::consts::PI * self.steps;
        (-BOB_UP_M * (2.0 * turn).cos() * self.on, BOB_SIDE_M * turn.sin() * self.on)
    }
}

/// How long the lens takes between the chase view and the eye (s).
pub const VIEW_BLEND_S: f64 = 0.55;

/// The way from the chase view (0) to the eye (1), eased: a room's threshold moves the lens
/// there instead of cutting. `state` is None until the first call, which is at its view at once.
pub fn view_blend(state: &mut Option<f64>, eye: bool, dt: f64) -> f64 {
    let want = f64::from(u8::from(eye));
    let at = state.map_or(want, |at| at + (want - at).clamp(-dt / VIEW_BLEND_S, dt / VIEW_BLEND_S));
    *state = Some(at);
    at * at * (3.0 - 2.0 * at)
}

/// `to`, or the last place on the way there from `from` that is `keep` metres short of a wall.
fn short_of_wall(probe: &mut dyn CameraProbe, from: DVec3, to: DVec3, keep: f64) -> DVec3 {
    let way = to - from;
    let far = way.length();
    if far < 1e-3 {
        return to;
    }
    match probe.probe(from, way / far, far, None) {
        Some(h) if h.distance.is_finite() && !h.soft && h.distance < far => from + way / far * (h.distance - keep).max(0.0),
        _ => to,
    }
}

/// Persistent filter state of the on-foot rig (the JS `state` object).
#[derive(Clone, Debug, Default)]
pub struct OnFootCamera {
    /// Closer outdoor composition for the local player. Replay and remote rigs opt in separately.
    pub close_follow: bool,
    last_yaw: Option<f64>,
    turn_shift: f64,
    feet: Option<DVec3>,
    crouch: f64,
    cover_lift: f64,
    aim: f64,
    run: f64,
    sprint: Option<f64>,
    interior: f64,
    enclosure: f64,
    height: f64,
    follow: (f64, f64),
    /// The way the feet go, m/s, smoothed over the steps of a stair.
    drift: DVec3,
    rise: f64,
    boom: Option<f64>,
    handover: f64,
    cover: Option<f64>,
    auto_side: Option<f64>,
    auto_swap: bool,
    shoulder_side: Option<f64>,
    swing: f64,
    whisker: Option<f64>,
    body_visible: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct OnFootInput {
    pub feet: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub speed: f64,
    pub aiming: bool,
    pub crouched: bool,
    pub cover_lift: f64,
    pub shoulder_side: f64,
    pub in_cover: bool,
    /// Tighter over-the-shoulder boom and wider FOV for enclosed transit interiors.
    pub interior: bool,
    /// Optional ceiling/soffit elevation (world metres) above the player; camera keeps
    /// `on_foot::CEILING_CLEARANCE_M` below it so beams and ceilings never clip the lens.
    pub ceiling_y: Option<f64>,
    /// Optional oriented cabin enclosure (e.g. a moving elevator cab) bounding the camera
    /// strictly inside its walls, doors, floor and ceiling with moving-frame vertical tracking.
    pub enclosure: Option<CameraEnclosure>,
    pub delta: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CameraPose {
    pub position: DVec3,
    pub target: DVec3,
    pub pivot: DVec3,
    pub fov_deg: f64,
    pub boom: f64,
    pub blocked: bool,
    pub body_visible: bool,
    pub swing: f64,
    pub rise: f64,
    pub whisker: f64,
    pub shoulder_side: f64,
}

#[derive(Clone, Copy)]
struct Reach {
    allowed: f64,
    blocked: bool,
    soft_blocked: bool,
    hard_blocked: bool,
}

impl OnFootCamera {
    /// Shoulder height above the drawn feet, including the filtered crouch transition.
    pub fn shoulder_height(&self) -> f64 {
        on_foot::PIVOT_HEIGHT - 0.38 * self.crouch
    }

    /// `seedOnFootCamera`: hand the walk rig the lens distance it already has
    /// (the drive -> walk handover).
    pub fn seed(&mut self, feet: DVec3, distance: f64) {
        use on_foot as c;
        if !(distance.is_finite() && distance > 0.0) {
            return;
        }
        self.feet = Some(feet);
        self.last_yaw = None;
        self.turn_shift = 0.0;
        self.height = feet.y + c::PIVOT_HEIGHT;
        self.follow = (feet.x, feet.z);
        self.rise = 0.0;
        self.aim = 0.0;
        self.run = 0.0;
        let b = clamp(distance, c::MIN_DISTANCE, c::walk_distance() * 3.0); // walk_distance()
        self.boom = Some(b);
        self.body_visible = Some(b > c::BODY_CULL_DISTANCE);
        self.handover = c::HANDOVER_SECONDS;
    }

    /// `updateOnFootCamera`.
    pub fn update(&mut self, i: &OnFootInput, probe: &mut dyn CameraProbe) -> CameraPose {
        use on_foot as c;
        let dt = clamp(i.delta, 0.0, 0.1);
        let feet = i.feet;
        let yaw = i.yaw;
        let prev_feet = self.feet;
        let teleported = match prev_feet {
            None => true,
            Some(f) => (feet - f).length() > 8.0,
        };
        let active_enc = i.enclosure.filter(|enc| enc.contains_feet(feet));
        let enc_target = if active_enc.is_some() { 1.0 } else { 0.0 };
        self.enclosure = if teleported { enc_target } else { damp(self.enclosure, enc_target, c::CAB_RATE, dt) };
        let enc_blend = self.enclosure;
        self.crouch = if teleported { if i.crouched { 1.0 } else { 0.0 } } else { damp(self.crouch, if i.crouched { 1.0 } else { 0.0 }, 14.0, dt) };
        let lift = clamp(i.cover_lift, 0.0, 0.5);
        self.cover_lift = if teleported { lift } else { damp(self.cover_lift, lift, 8.0, dt) };
        let pivot_height = self.shoulder_height() + self.cover_lift;
        let interior_target = if i.interior { 1.0 } else { 0.0 };
        self.interior = if teleported { interior_target } else { damp(self.interior, interior_target, c::INTERIOR_RATE, dt) };
        let interior = self.interior;
        let (walk_m, run_m) = if self.close_follow { (c::CLOSE_WALK_M, c::CLOSE_RUN_M) } else { (c::walk_distance(), c::run_distance()) };
        let base_walk_dist = {
            let d = walk_m + (c::INTERIOR_WALK_DISTANCE - walk_m) * interior;
            d + (c::CAB_DISTANCE - d) * enc_blend
        };
        let base_run_dist = {
            let d = run_m + (c::INTERIOR_RUN_DISTANCE - run_m) * interior;
            d + (c::CAB_DISTANCE - d) * enc_blend
        };
        let base_shoulder = {
            let s = c::SHOULDER + (c::INTERIOR_SHOULDER - c::SHOULDER) * interior;
            s + (c::CAB_SHOULDER - s) * enc_blend
        };
        let base_rest_elev = {
            let e = c::rest_elevation() + (c::interior_rest_elevation() - c::rest_elevation()) * interior;
            e + (c::cab_rest_elevation() - e) * enc_blend
        };
        if teleported {
            self.aim = if i.aiming { 1.0 } else { 0.0 };
            self.run = 0.0;
            self.height = feet.y + pivot_height;
            self.follow = (feet.x, feet.z);
            self.rise = 0.0;
            self.boom = None;
            self.handover = 0.0;
        }
        let in_cover = if i.in_cover { 1.0 } else { 0.0 };
        self.cover = Some(match self.cover {
            Some(cv) if !teleported => damp(cv, in_cover, 5.0, dt),
            _ => in_cover,
        });
        let cover = self.cover.unwrap();
        let in_interior = i.interior || interior > 0.5 || active_enc.is_some() || enc_blend > 0.25;
        let owns_side = !i.in_cover && !i.aiming && self.aim < 0.5 && !in_interior;
        let mut auto_side = match self.auto_side {
            Some(s) if !teleported => s,
            _ => 1.0,
        };
        if owns_side {
            let mut room_on = |sign: f64| {
                let dir = DVec3::new(-yaw.cos() * sign, 0.0, yaw.sin() * sign);
                let mut room = f64::INFINITY;
                for back in [0.0, base_walk_dist * 0.85] {
                    let origin = DVec3::new(feet.x - yaw.sin() * back, feet.y + pivot_height, feet.z - yaw.cos() * back);
                    if let Some(h) = probe.probe(origin, dir, c::WALL_SENSE_M + c::SWAP_RELEASE_M + 0.5, None) {
                        if h.distance.is_finite() && !h.soft {
                            room = room.min(h.distance);
                        }
                    }
                }
                room
            };
            let right_room = room_on(1.0);
            let left_room = room_on(-1.0);
            if auto_side > 0.0 {
                if right_room < c::WALL_SENSE_M && left_room > right_room + c::SWAP_MARGIN_M {
                    auto_side = -1.0;
                }
            } else if right_room >= c::WALL_SENSE_M + c::SWAP_RELEASE_M || right_room > left_room + c::SWAP_RELEASE_M {
                auto_side = 1.0;
            }
        } else {
            auto_side = 1.0;
        }
        self.auto_side = Some(auto_side);
        let side_target = (if i.shoulder_side < 0.0 { -1.0 } else { 1.0 }) * auto_side;
        if auto_side < 0.0 {
            self.auto_swap = true;
        } else if self.auto_swap && (self.shoulder_side.unwrap_or(1.0) - side_target).abs() < 0.02 {
            self.auto_swap = false;
        }
        self.shoulder_side = Some(match self.shoulder_side {
            Some(s) if !teleported => damp(s, side_target, if self.auto_swap && !i.in_cover { c::SWAP_RATE } else { 6.0 }, dt),
            _ => side_target,
        });
        let shoulder_side = self.shoulder_side.unwrap();
        self.feet = Some(feet);
        self.aim = damp(self.aim, if i.aiming { 1.0 } else { 0.0 }, if i.aiming { 12.0 } else { 9.0 }, dt);
        let run_target = if i.aiming { 0.0 } else { clamp((i.speed - 2.0) / 3.6, 0.0, 1.0) };
        // Releasing sprint brings both distance terms in at once. Ease the
        // longer outdoor return before the probes so a wall still stops it immediately.
        let returning = self.close_follow && !in_interior && !i.aiming && run_target < self.run;
        self.run = damp(self.run, run_target, if returning { c::SPRINT_RATE } else { 5.0 }, dt);
        let sprint_target = if i.aiming { 0.0 } else { clamp((i.speed - c::SPRINT_FROM_MPS) / (c::SPRINT_FULL_MPS - c::SPRINT_FROM_MPS), 0.0, 1.0) };
        self.sprint = Some(match self.sprint {
            Some(s) if !teleported => damp(s, sprint_target, if i.aiming { 12.0 } else { c::SPRINT_RATE }, dt),
            _ => 0.0,
        });
        let sprint = self.sprint.unwrap();
        if !teleported && active_enc.is_some() {
            // Track vertical elevator cab displacement in the moving cab reference frame so
            // acceleration/deceleration never lags, snaps against PIVOT_SLACK, or drifts into the roof.
            let dy = prev_feet.map_or(0.0, |f| feet.y - f.y);
            self.height += dy;
        }
        self.height = clamp(damp(self.height, feet.y + pivot_height, 14.0, dt), feet.y + pivot_height - c::PIVOT_SLACK, feet.y + pivot_height + c::PIVOT_SLACK);
        let velocity = prev_feet.filter(|_| !teleported && dt > 0.0).map_or(DVec3::ZERO, |f| (feet - f) / dt);
        self.drift = if teleported { DVec3::ZERO } else { self.drift.lerp(velocity, 1.0 - (-8.0 * dt).exp()) };
        // Move the pivot a little into the turn before probing walls. Mouse look still
        // controls the view direction immediately. A hard cut never carries the old turn.
        let close = if self.close_follow { (1.0 - interior) * (1.0 - enc_blend) * (1.0 - self.aim) * (1.0 - cover) } else { 0.0 };
        let turn = if teleported || dt == 0.0 { 0.0 } else { wrap_angle(yaw - self.last_yaw.unwrap_or(yaw)) / dt };
        if close > 0.0 && !teleported && dt > 0.0 {
            // At most ~3% of the screen, even on a fast mouse flick.
            self.turn_shift = damp(self.turn_shift, -0.11 * (turn / 2.0).clamp(-1.0, 1.0), 8.0, dt);
        } else if teleported || close == 0.0 {
            self.turn_shift = 0.0;
        }
        self.last_yaw = Some(yaw);
        let follow_rate = c::FOLLOW_RATE - close * (1.0 - self.run) * 8.0;
        self.follow = (damp(self.follow.0, feet.x, follow_rate, dt), damp(self.follow.1, feet.z, follow_rate, dt));
        let right = DVec3::new(-yaw.cos(), 0.0, yaw.sin());
        let side_sign = if shoulder_side < 0.0 { -1.0 } else { 1.0 };
        let out = base_shoulder + (c::CLOSE_SHOULDER - base_shoulder) * close;
        let shoulder = (out + self.aim * c::AIM_SHOULDER + side_sign * self.turn_shift * close) * shoulder_side.abs();
        let lateral = right * side_sign;
        let sealed_cab = active_enc.is_some_and(|enc| enc.door_open <= 0.65);
        let mut pivot = DVec3::new(self.follow.0, self.height, self.follow.1);
        let mut side_distance = shoulder;
        if shoulder > 1e-3 {
            if !sealed_cab {
                if let Some(h) = probe.probe(pivot, lateral, shoulder + c::RADIUS, None) {
                    if h.distance.is_finite() {
                        side_distance = clamp(h.distance - c::RADIUS, 0.0, shoulder);
                    }
                }
            }
            if let Some(enc) = active_enc {
                if let Some(lim) = enc.ray_limit(pivot, lateral, side_distance + c::CAB_MIN_DISTANCE) {
                    side_distance = side_distance.min((lim - c::CAB_MIN_DISTANCE).max(0.0));
                }
            }
        }
        pivot.x += lateral.x * side_distance;
        pivot.z += lateral.z * side_distance;
        pivot.y += self.aim * c::AIM_RISE;
        // `follow` trails the body: round a corner the shoulder was still behind the wall
        pivot = short_of_wall(probe, DVec3::new(feet.x, pivot.y, feet.z), pivot, c::RADIUS);
        if let Some(enc) = active_enc {
            pivot = enc.clamp_pivot(pivot);
        }
        // (the close camera outdoors rides at the shoulders)
        let base_rest_elev = base_rest_elev + (c::CLOSE_ELEVATION - base_rest_elev) * close;
        let rest = clamp(i.pitch + base_rest_elev * (1.0 - self.aim), c::ELEVATION_MIN, c::ELEVATION_MAX);
        let walk_distance = base_walk_dist + (c::COVER_DISTANCE.min(base_walk_dist) - base_walk_dist) * cover;
        let free_distance = walk_distance + (base_run_dist - walk_distance) * self.run + c::SPRINT_DISTANCE_ADD * sprint * (1.0 - 0.5 * interior) * (1.0 - enc_blend);
        let desired = free_distance + (c::AIM_DISTANCE - free_distance) * self.aim;
        let max_eye_y = i.ceiling_y.map(|ceil| ceil - c::CEILING_CLEARANCE_M);
        let min_dist = if active_enc.is_some() { c::CAB_MIN_DISTANCE } else { c::MIN_DISTANCE };
        let arm_for = |angle: f64, swing: f64| DVec3::new(-(yaw + swing).sin() * angle.cos(), angle.sin(), -(yaw + swing).cos() * angle.cos());
        let mut reach = |arm: DVec3, from: DVec3| -> Reach {
            let mut r = Reach { allowed: desired, blocked: false, soft_blocked: false, hard_blocked: false };
            if let Some(enc) = active_enc {
                if let Some(t_enc) = enc.ray_limit(from, arm, r.allowed) {
                    let clamped = t_enc.max(min_dist);
                    if clamped < r.allowed {
                        r.allowed = clamped;
                        r.blocked = true;
                        r.hard_blocked = true;
                    }
                }
            }
            if let Some(ceil_cap) = max_eye_y {
                if arm.y > 1e-4 {
                    let t_ceil = ((ceil_cap - from.y) / arm.y).max(min_dist);
                    if t_ceil < r.allowed {
                        r.allowed = t_ceil;
                        r.blocked = true;
                        r.hard_blocked = true;
                    }
                }
            }
            // Inside a sealed moving elevator cab (`door_open <= 0.65`), `enc.ray_limit` already
            // bounds the camera strictly inside all 6 padded inner cab faces; skip external world
            // probes so intermediate landing doorway headers/spandrels outside the shaft never jolt the boom.
            if sealed_cab {
                return r;
            }
            let flat = arm.x.hypot(arm.z);
            let flat = if flat == 0.0 { 1.0 } else { flat };
            let (rail_x, rail_z) = (-arm.z / flat, arm.x / flat);
            for (lat, vert) in [(0.0, 0.0), (-c::RADIUS, 0.0), (c::RADIUS, 0.0), (0.0, -c::RADIUS), (0.0, c::RADIUS)] {
                let origin = DVec3::new(from.x + rail_x * lat, from.y + vert, from.z + rail_z * lat);
                let Some(h) = probe.probe(origin, arm, desired + c::CLEARANCE, None) else { continue };
                if !h.distance.is_finite() || h.distance >= desired + c::CLEARANCE {
                    continue;
                }
                if h.soft {
                    if h.distance <= c::SOFT_IGNORE_DISTANCE {
                        continue;
                    }
                    let floor = c::SOFT_MIN_DISTANCE.max(min_dist);
                    let short = h.distance - c::CLEARANCE;
                    r.allowed = r.allowed.min(if short >= floor { short } else { min_dist.max(short) });
                    r.blocked = true;
                    r.soft_blocked = true;
                    continue;
                }
                r.allowed = r.allowed.min(min_dist.max(h.distance - c::CLEARANCE));
                if lat == 0.0 && vert == 0.0 {
                    // the least distance is no reason to go through the wall
                    r.allowed = r.allowed.min((h.distance - c::WALL_KEEP_M).max(0.0));
                }
                r.blocked = true;
                r.hard_blocked = true;
            }
            if let Some(s) = probe.probe(from, arm, desired + c::CLEARANCE, Some(c::SWEEP_RADIUS)) {
                if s.distance.is_finite() && s.distance < desired + c::CLEARANCE && !s.soft {
                    r.allowed = r.allowed.min(min_dist.max(s.distance + c::SWEEP_RADIUS - c::CLEARANCE));
                    r.blocked = true;
                    r.hard_blocked = true;
                }
            }
            r
        };
        let mut best = reach(arm_for(rest, 0.0), pivot);
        let mut rise = 0.0;
        let aiming_against_car = self.aim >= 0.5 && best.soft_blocked && !best.hard_blocked;
        // When the player intentionally tilts up to look at the sky, sun or tall
        // buildings (`rest < 0`), the downward camera boom hits the sidewalk behind
        // them. Never force `rise` to push their gaze back down toward the horizon,
        // and do not swing yaw sideways when the obstruction is just the ground.
        let looking_up = rest < 0.0;
        let ground_clear = if rest < -1e-4 {
            ((pivot.y - feet.y - c::RADIUS).max(0.1) / (-rest.sin())) - c::CLEARANCE
        } else {
            f64::INFINITY
        };
        let ground_hit = looking_up && best.allowed >= ground_clear - 0.35;
        let allow_rise = interior < 0.5 && max_eye_y.is_none() && active_enc.is_none() && enc_blend < 0.25;
        // Indoors the lens lifts only over what it can clear, a stair's or an escalator's rail that
        // climbs behind the shoulder, and only under the ceiling (`reach`); a wall behind gains nothing.
        let allow_step_over = !allow_rise && active_enc.is_none() && enc_blend < 0.25;
        // On a way down it lifts before the rail stands in the way: it looks from where the rider
        // will be by the time the lens is up.
        let ahead = if self.drift.y < -0.05 { (self.drift * c::STEP_OVER_AHEAD_S).clamp_length_max(c::STEP_OVER_AHEAD_M) } else { DVec3::ZERO };
        if allow_step_over && !looking_up && self.aim < 0.5 {
            let from = pivot + ahead;
            let level = reach(arm_for(rest, 0.0), from).allowed;
            let mut most = level;
            for step in c::RISE_STEPS {
                if most >= desired * c::RISE_TARGET {
                    break;
                }
                let angle = clamp(rest + step, c::ELEVATION_MIN, c::ELEVATION_MAX);
                let lifted = reach(arm_for(angle, 0.0), from).allowed;
                if lifted > most && lifted - level >= c::RISE_MIN_GAIN_M {
                    (most, rise) = (lifted, angle - rest);
                }
            }
            if rise > 0.0 {
                best = reach(arm_for(rest + rise, 0.0), pivot);
            }
        }
        if best.blocked && best.allowed < desired * c::RISE_TARGET && !aiming_against_car && !looking_up && allow_rise {
            let at_eye = best.allowed;
            let gain_needed = if at_eye >= c::BODY_REVEAL_DISTANCE { c::RISE_MIN_GAIN_M } else { 0.0 };
            for step in c::RISE_STEPS {
                let angle = clamp(rest + step, c::ELEVATION_MIN, c::ELEVATION_MAX);
                let lifted = reach(arm_for(angle, 0.0), pivot);
                if lifted.allowed > best.allowed && lifted.allowed - at_eye >= gain_needed {
                    best = lifted;
                    rise = angle - rest;
                }
                if best.allowed >= desired * c::RISE_TARGET {
                    break;
                }
            }
        }
        let allow_swing = !in_interior;
        let mut swing = 0.0;
        if best.blocked && best.allowed < desired * c::RISE_TARGET && self.aim < 0.5 && !ground_hit && allow_swing {
            let current = self.swing;
            let preferred = if current != 0.0 { current.signum() } else { 1.0 };
            let mut score = best.allowed;
            let lifts: &[f64] = if looking_up || !allow_rise { &[0.0] } else { &[0.0, c::RISE_STEPS[0], c::RISE_STEPS[1], c::RISE_STEPS[2]] };
            for step in c::SWING_STEPS {
                for sign in [preferred, -preferred] {
                    let offset = sign * step;
                    for &lift in lifts {
                        let angle = clamp(rest + lift, c::ELEVATION_MIN, c::ELEVATION_MAX);
                        let trial = reach(arm_for(angle, offset), pivot);
                        if trial.allowed < desired * c::RISE_TARGET {
                            continue;
                        }
                        let value = trial.allowed - c::SWING_COST_PER_RAD * step;
                        if value > score + 1e-3 {
                            score = value;
                            best = trial;
                            swing = offset;
                            rise = angle - rest;
                        }
                    }
                }
                if best.allowed >= desired * c::RISE_TARGET {
                    break;
                }
            }
            if best.allowed < c::WALL_SWING_ENTER_M {
                let mut wall_score = best.allowed;
                for step in c::WALL_SWING_STEPS {
                    for sign in [preferred, -preferred] {
                        let offset = sign * step;
                        let trial = reach(arm_for(rest, offset), pivot);
                        if trial.allowed < desired * c::WALL_SWING_REACH {
                            continue;
                        }
                        let value = trial.allowed - c::SWING_COST_PER_RAD * step;
                        if value > wall_score + 1e-3 {
                            wall_score = value;
                            best = trial;
                            swing = offset;
                            rise = 0.0;
                        }
                    }
                    if swing != 0.0 && swing.abs() == step {
                        break;
                    }
                }
            }
        }
        let swing_target = swing;
        let prior_swing = self.swing;
        self.swing = if teleported {
            swing_target
        } else {
            damp(prior_swing, swing_target, if i.aiming || !allow_swing { 14.0 } else if swing_target.abs() >= prior_swing.abs() { c::SWING_RATE } else { c::SWING_RETURN_RATE }, dt)
        };
        if self.swing.abs() < 1e-4 {
            self.swing = 0.0;
        }
        self.rise = damp(self.rise, rise, c::RISE_RATE, dt);
        let elevation = clamp(rest + self.rise, c::ELEVATION_MIN, c::ELEVATION_MAX);
        let back = arm_for(elevation, self.swing);
        let r = if self.rise == rise && self.swing == swing { best } else { reach(back, pivot) };
        let (allowed, blocked, soft_blocked) = (r.allowed, r.blocked, r.soft_blocked);
        let handover = (self.handover - dt).max(0.0);
        self.handover = handover;
        let recover_rate = c::RECOVER_RATE + (c::INTERIOR_RECOVER_RATE - c::RECOVER_RATE) * interior;
        let mut boom = match self.boom {
            None => allowed,
            Some(b) if handover > 0.0 => {
                let next = damp(b, allowed, c::HANDOVER_RATE, dt);
                let stepped = b + clamp(next - b, -c::HANDOVER_MAX_STEP_M, c::HANDOVER_MAX_STEP_M);
                if r.hard_blocked { stepped.min(allowed) } else { stepped }
            }
            Some(b) if i.aiming && !blocked && !soft_blocked && allowed < b => allowed.max(b - c::AIM_IN_BOOM_MPS * dt),
            Some(b) => {
                if allowed < b {
                    allowed
                } else {
                    damp(b, allowed, recover_rate, dt)
                }
            }
        };
        // A jamb can cross the orbit in one frame. Sweep upcoming
        // shoulder rays, spreading the pull-in over the time to contact.
        // Never delay a real hit, rotate the view, or anticipate a body cut.
        if self.close_follow && in_interior && active_enc.is_none() && !i.aiming && !i.in_cover
            && let Some(prior) = self.boom
            && turn.abs() * c::STEP_OVER_AHEAD_S * prior > c::SWEEP_RADIUS
        {
            let horizon = c::STEP_OVER_AHEAD_S.min(c::SWING_STEPS[0] / turn.abs());
            let samples = ((desired * turn.abs() * horizon) / (2.0 * c::SWEEP_RADIUS)).ceil().max(1.) as usize;
            let interval = horizon / samples as f64;
            for n in 1..=samples {
                let t = interval * n as f64;
                let angle = turn * t;
                let shifted = DVec3::new(-(yaw + angle).cos(), 0., (yaw + angle).sin());
                let from = pivot + (shifted - right) * (side_sign * side_distance) + self.drift * t;
                let dir = arm_for(elevation, self.swing + angle);
                if let Some(hit) = probe.probe(from, dir, desired + c::CLEARANCE, Some(c::SWEEP_RADIUS))
                    && !hit.soft && hit.distance.is_finite()
                {
                    let target = (hit.distance - c::CLEARANCE).max(c::INTERIOR_BODY_REVEAL_DISTANCE);
                    if target < boom || target < prior {
                        // Contact can begin immediately after the previous
                        // sample. Budget the approach to that side of the gap.
                        let time = (t - interval).max(dt);
                        let rate = (desired - c::INTERIOR_BODY_REVEAL_DISTANCE) / horizon;
                        boom = boom.min(prior - ((prior - target) / time).clamp(0., rate) * dt);
                    }
                }
            }
        }
        self.boom = Some(boom);
        let mut position = pivot + back * boom;
        let mut target = pivot - back * 8.0;
        // (the close camera looks over the body, not at it: the aim is 8 m on)
        target.y += c::CLOSE_AIM_UP * 8.0 / free_distance.max(1.0) * close;
        let whisker_weight = if active_enc.is_some() || enc_blend > 0.25 {
            0.0
        } else {
            (1.0 - self.aim) * (1.0 - cover)
        };
        let mut whisker_target = 0.0;
        let lens_yaw = yaw + self.swing;
        let lens_right = DVec3::new(-lens_yaw.cos(), 0.0, lens_yaw.sin());
        let whisker_m = c::WHISKER_M + (c::INTERIOR_WHISKER_M - c::WHISKER_M) * interior;
        let whisker_max = c::WHISKER_MAX_PUSH_M + (c::INTERIOR_WHISKER_MAX_PUSH_M - c::WHISKER_MAX_PUSH_M) * interior;
        if whisker_weight > 1e-3 {
            let reach_m = whisker_m + whisker_max + c::RADIUS;
            let mut room_along = |sign: f64| match probe.probe(position, lens_right * sign, reach_m, None) {
                Some(h) if h.distance.is_finite() && !h.soft => h.distance,
                _ => f64::INFINITY,
            };
            let d_r = room_along(1.0);
            let d_l = room_along(-1.0);
            if d_r < whisker_m && d_r <= d_l {
                whisker_target = -(whisker_m - d_r).min((d_l - d_r) / 2.0);
            } else if d_l < whisker_m && d_l < d_r {
                whisker_target = (whisker_m - d_l).min((d_r - d_l) / 2.0);
            }
            whisker_target = clamp(whisker_target, -whisker_max, whisker_max) * whisker_weight;
            if whisker_target.abs() > 1e-3 {
                let pushed = DVec3::new(position.x + lens_right.x * whisker_target, position.y, position.z + lens_right.z * whisker_target);
                let o = pushed - pivot;
                let length = o.length();
                if length > 1e-3 {
                    if let Some(s) = probe.probe(pivot, o / length, length, None) {
                        if s.distance.is_finite() && !s.soft && s.distance < length - 0.05 {
                            whisker_target = 0.0;
                        }
                    }
                }
            }
        }
        self.whisker = Some(match self.whisker {
            Some(w) if !teleported => damp(w, whisker_target, c::WHISKER_RATE, dt),
            _ => whisker_target,
        });
        let mut whisker = self.whisker.unwrap();
        if whisker.abs() < 1e-4 {
            whisker = 0.0;
        }
        self.whisker = Some(whisker);
        if whisker != 0.0 {
            position.x += lens_right.x * whisker;
            position.z += lens_right.z * whisker;
            target.x += lens_right.x * whisker;
            target.z += lens_right.z * whisker;
        }
        if let Some(enc) = active_enc {
            let clamped = enc.clamp_position(pivot, position);
            let shift = clamped - position;
            if shift.length_squared() > 1e-12 {
                position = clamped;
                target += shift;
            }
        }
        if let Some(ceil_cap) = max_eye_y {
            if position.y > ceil_cap {
                let drop = position.y - ceil_cap;
                position.y = ceil_cap;
                target.y -= drop * 0.35;
            }
        }
        let walk_fov = {
            let f = c::WALK_FOV + (c::INTERIOR_WALK_FOV - c::WALK_FOV) * interior;
            f + (c::CAB_FOV - f) * enc_blend
        };
        let run_fov = {
            let f = c::RUN_FOV + (c::INTERIOR_RUN_FOV - c::RUN_FOV) * interior;
            f + (c::CAB_FOV - f) * enc_blend
        };
        let free_fov = walk_fov + (run_fov - walk_fov) * self.run + c::SPRINT_FOV_KICK * sprint;
        let outdoor_cull = c::BODY_CULL_DISTANCE.min(c::MIN_VISIBLE_DISTANCE);
        let outdoor_reveal = c::BODY_REVEAL_DISTANCE.min(c::MIN_VISIBLE_DISTANCE + 0.23);
        let base_cull = outdoor_cull + (c::INTERIOR_BODY_CULL_DISTANCE - outdoor_cull) * interior;
        let base_reveal = outdoor_reveal + (c::INTERIOR_BODY_REVEAL_DISTANCE - outdoor_reveal) * interior;
        let cull_at = if active_enc.is_some() {
            c::CAB_BODY_CULL_DISTANCE
        } else {
            base_cull + (c::CAB_BODY_CULL_DISTANCE - base_cull) * enc_blend
        };
        let reveal_at = if active_enc.is_some() {
            c::CAB_BODY_REVEAL_DISTANCE
        } else {
            base_reveal + (c::CAB_BODY_REVEAL_DISTANCE - base_reveal) * enc_blend
        };
        let bv = match self.body_visible {
            None => boom > cull_at,
            Some(true) if boom < cull_at => false,
            Some(false) if boom > reveal_at => true,
            Some(v) => v,
        };
        self.body_visible = Some(bv);
        CameraPose {
            position,
            target,
            pivot,
            fov_deg: free_fov + (c::AIM_FOV - free_fov) * self.aim,
            boom,
            blocked,
            body_visible: bv,
            swing: self.swing,
            rise: self.rise,
            whisker,
            shoulder_side,
        }
    }
}

/// `WALK_PITCH_LIMITS` (player-camera-rig.js): up is negative.
pub const WALK_PITCH_MIN: f64 = -1.32;
pub const WALK_PITCH_MAX: f64 = 0.95;

/// `DRIVE_CAMERA` (player-camera-rig.js).
pub mod drive {
    pub const DISTANCE: f64 = 4.9;
    pub const HEIGHT: f64 = 1.7;
    pub const LOOK_AHEAD: f64 = 8.0;
    pub const TARGET_AHEAD: f64 = 4.0;
    pub const FRAME_ANGLE: f64 = 0.05;
    pub const PULL_IN_LIFT_RATE: f64 = 8.0;
    pub const MIN_STANDOFF: f64 = 3.2;
    pub const REST_FOV: f64 = 55.0;
    pub const FAST_FOV: f64 = 59.0;
    pub const FAST_FOV_AT_MPS: f64 = 28.0;
    pub const DEFAULT_PITCH: f64 = 0.16;
    /// A head turns about 150 degrees each way with the shoulders (an estimate).
    pub const HEAD_YAW_MAX: f64 = 2.6;
    /// The boom's return after a wall (1/s): about a second (an estimate).
    pub const REACH_OUT_RATE: f64 = 3.0;
    /// Under this up (cos 70 degrees, past any street or lean) the heading is held.
    pub const HEADING_HOLD_UP_Y: f64 = 0.35;
    pub const PITCH_MIN: f64 = -0.60;
    pub const PITCH_MAX: f64 = 0.9;
    pub const RECENTRE_DELAY_SEC: f64 = 1.5;
    pub const RECENTRE_RESPONSIVENESS: f64 = 4.5;
    pub const LOOK_BEHIND_RESPONSIVENESS: f64 = 14.0;
    /// `CAMERA_COLLISION`.
    pub const COLLISION_PADDING: f64 = 0.35;
    pub const COLLISION_MIN_DISTANCE: f64 = 1.1;
    /// `VEHICLE_CAMERA_SIZING` (drive-camera-framing.js).
    pub const ROOF_HEIGHT_SCALE: f64 = 1.5;
    pub const TALL_ROOF_HEIGHT_SCALE: f64 = 1.7;
    pub const TALL_BLEND_M: f64 = 0.8;
    pub const REFERENCE_HEIGHT_M: f64 = 1.8;
    pub const LIFT_REDUCTION_RAD_PER_M: f64 = 0.06;
    pub const MINIMUM_FRAME_ANGLE_RAD: f64 = 0.06;
    /// `DRIVE_CAMERA_FRAMING`.
    pub const FRAME_LIMIT: f64 = 0.92;
    pub const MINIMUM_DEPTH_M: f64 = 0.15;
    pub const SEARCH_STEPS: usize = 16;
    // the lower drive camera (the street-size choice (d)): rest height
    // 1.3 m (not 1.7), boom 4.6 m (not 4.9), pitch 0.10 rad (not 0.16), the roof
    // clearance 1.25 / 1.45 x the body height (not 1.5 / 1.7): about 1.8 m over the
    // road behind a sedan instead of about 2.2 m: the default; `--default-camera` gives the JS values above.
    fn low() -> bool {
        eo_data::groundscale::low_camera()
    }
    pub fn height() -> f64 {
        if low() { 1.3 } else { HEIGHT }
    }
    pub fn distance() -> f64 {
        if low() { 4.6 } else { DISTANCE }
    }
    pub fn default_pitch() -> f64 {
        if low() { 0.10 } else { DEFAULT_PITCH }
    }
    pub fn roof_height_scale() -> f64 {
        if low() { 1.25 } else { ROOF_HEIGHT_SCALE }
    }
    pub fn tall_roof_height_scale() -> f64 {
        if low() { 1.45 } else { TALL_ROOF_HEIGHT_SCALE }
    }
}

fn wrap_angle(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

/// `createDriveCameraState`.
#[derive(Clone, Debug)]
pub struct DriveCamera {
    pub orbit_yaw: f64,
    pub pitch: f64,
    pub idle_sec: f64,
    pub look_behind: bool,
    pub lift_scale: f64,
    /// The most the look turns each way (rad). PI: all round (the chase view); the driver's
    /// view holds `drive::HEAD_YAW_MAX`, so a turn past PI never flips to the other side.
    pub yaw_limit: f64,
    /// The share of the chase boom in use: pulled in at once, let out again slowly.
    pub reach: f64,
    /// The last heading of a vehicle that stood well enough on its wheels to have one.
    pub held_yaw: Option<f64>,
}

impl Default for DriveCamera {
    fn default() -> Self {
        Self { orbit_yaw: 0.0, pitch: drive::default_pitch(), idle_sec: drive::RECENTRE_DELAY_SEC, look_behind: false, lift_scale: 1.0, yaw_limit: std::f64::consts::PI, reach: 1.0, held_yaw: None } // default_pitch()
    }
}

/// The vehicle as the drive camera sees it.
#[derive(Clone, Copy, Debug)]
pub struct DriveCameraVehicle {
    pub length_m: f64,
    pub width_m: f64,
    pub height_m: f64,
    /// Road datum (the body spans y = 0..height above it) and attitude.
    pub datum: DVec3,
    pub rotation: glam::DQuat,
}

#[derive(Clone, Copy, Debug)]
pub struct DrivePose {
    pub pivot: DVec3,
    pub position: DVec3,
    pub look_dir: DVec3,
    pub fov_deg: f64,
    pub framing_distance: Option<f64>,
}

/// `liftedAim`.
pub fn lifted_aim(position: DVec3, pivot: DVec3, lift: f64) -> DVec3 {
    let d = pivot - position;
    let horizontal = d.x.hypot(d.z);
    if !(horizontal > 1e-6) {
        return DVec3::new(0.0, if d.y >= 0.0 { 1.0 } else { -1.0 }, 0.0);
    }
    let aim = (-d.y).atan2(horizontal) - lift;
    let cos = aim.cos();
    DVec3::new(d.x / horizontal * cos, -aim.sin(), d.z / horizontal * cos)
}

/// `vehicleCameraSizing`: (heightOffsetM, frameAngleRad).
pub fn vehicle_camera_sizing(height_m: f64) -> (f64, f64) {
    use drive as d;
    let rest_height = d::height() + d::default_pitch().sin() * d::distance() * 0.6; // height(), default_pitch(), distance()
    let tall = ((height_m - d::REFERENCE_HEIGHT_M) / d::TALL_BLEND_M).clamp(0.0, 1.0);
    let roof_scale = d::roof_height_scale() + (d::tall_roof_height_scale() - d::roof_height_scale()) * tall;
    (
        (height_m * roof_scale - rest_height).max(0.0),
        d::MINIMUM_FRAME_ANGLE_RAD.max(d::FRAME_ANGLE - (height_m - d::REFERENCE_HEIGHT_M).max(0.0) * d::LIFT_REDUCTION_RAD_PER_M),
    )
}

impl DriveCamera {
    /// `noteDriveCameraPullIn`.
    pub fn note_pull_in(&mut self, kept_share: f64, delta: f64) {
        if !(delta > 0.0) || !kept_share.is_finite() {
            return;
        }
        self.lift_scale = damp(self.lift_scale, clamp(kept_share, 0.0, 1.0), drive::PULL_IN_LIFT_RATE, delta);
    }

    /// The boom's share this frame, `clear` the share free of walls now: it comes in at once
    /// (never inside a wall) and goes out again at `drive::REACH_OUT_RATE`, so a lamp post
    /// or a trunk passing behind the car does not throw the lens back and forth.
    pub fn ease_reach(&mut self, clear: f64, delta: f64) -> f64 {
        self.reach = clamp(clear, 0.0, 1.0).min(damp(self.reach, 1.0, drive::REACH_OUT_RATE, delta.max(0.0)));
        self.reach
    }

    /// The heading the chase boom hangs from: the vehicle's, held while it is on its side, its
    /// nose or its roof, where the heading of its forward axis swings or reverses.
    pub fn chase_yaw(&mut self, rotation: glam::DQuat) -> f64 {
        let (up, ahead) = (rotation * DVec3::Y, rotation * DVec3::Z);
        let yaw = ahead.x.atan2(ahead.z);
        match self.held_yaw {
            Some(held) if up.y < drive::HEADING_HOLD_UP_Y || ahead.x.hypot(ahead.z) < drive::HEADING_HOLD_UP_Y => held,
            _ => {
                self.held_yaw = Some(yaw);
                yaw
            }
        }
    }

    /// `applyDriveLook`.
    pub fn apply_look(&mut self, look_yaw: f64, look_pitch: f64) {
        if look_yaw == 0.0 && look_pitch == 0.0 {
            return;
        }
        let yaw = self.orbit_yaw + look_yaw;
        self.orbit_yaw = if self.yaw_limit < std::f64::consts::PI { clamp(yaw, -self.yaw_limit, self.yaw_limit) } else { wrap_angle(yaw) };
        self.pitch = clamp(self.pitch + look_pitch, drive::PITCH_MIN, drive::PITCH_MAX);
        self.idle_sec = 0.0;
    }

    /// `updateDriveCamera`.
    pub fn update(&mut self, delta: f64, look_behind: bool) {
        let step = delta.max(0.0);
        self.look_behind = look_behind;
        let damp_r = |cur: f64, tgt: f64, resp: f64| cur + (tgt - cur) * (1.0 - (-resp * step).exp());
        if look_behind {
            // (from the seat, with `--car-head-motion`, over the cabin side shoulder)
            let rest = if head::motion() && self.yaw_limit < std::f64::consts::PI { -1.0 } else { 1.0 };
            let s = if self.orbit_yaw == 0.0 { rest } else { self.orbit_yaw.signum() };
            self.orbit_yaw = wrap_angle(damp_r(self.orbit_yaw, self.yaw_limit.min(std::f64::consts::PI) * s, drive::LOOK_BEHIND_RESPONSIVENESS));
            self.idle_sec = 0.0;
            return;
        }
        self.idle_sec += step;
        if self.idle_sec >= drive::RECENTRE_DELAY_SEC {
            self.orbit_yaw = wrap_angle(damp_r(self.orbit_yaw, 0.0, drive::RECENTRE_RESPONSIVENESS));
            self.pitch = damp_r(self.pitch, drive::default_pitch(), drive::RECENTRE_RESPONSIVENESS); // default_pitch()
            if self.orbit_yaw.abs() < 1e-4 {
                self.orbit_yaw = 0.0;
            }
        }
    }

    /// `driveCameraPose` for a chassis at road datum `(x, y, z)` heading `yaw`.
    pub fn pose(&self, datum: DVec3, yaw: f64, speed: f64, vehicle: Option<&DriveCameraVehicle>, aspect: f64) -> DrivePose {
        self.pose_at(datum, yaw, None, speed, vehicle, aspect).0
    }

    /// `pose` with the boom at heading `yaw` and the lens aimed at `aim` (None: the pivot, as
    /// `driveCameraPose`); also the aim's lift (radians) the look direction carries.
    fn pose_at(&self, datum: DVec3, yaw: f64, aim: Option<DVec3>, speed: f64, vehicle: Option<&DriveCameraVehicle>, aspect: f64) -> (DrivePose, f64) {
        use drive as d;
        let (height_offset, frame_angle) = vehicle.map(|v| vehicle_camera_sizing(v.height_m)).unwrap_or((0.0, d::FRAME_ANGLE));
        let pitch = clamp(self.pitch, d::PITCH_MIN, d::PITCH_MAX);
        let orbit = yaw + self.orbit_yaw;
        let pivot = DVec3::new(datum.x, datum.y + 1.2, datum.z);
        let target = aim.unwrap_or(pivot);
        let lift = clamp(frame_angle, 0.0, d::FRAME_ANGLE) * clamp(self.lift_scale, 0.0, 1.0);
        // Looking up past the old -0.12 rad floor keeps the boom safely off the road
        // and adds the remaining upward tilt to the aim so the noon sun and skyline are visible.
        let sky_lift = (-0.12 - pitch).max(0.0) * 0.85;
        let pose_at = |distance: f64| {
            let horizontal = pitch.cos() * distance;
            let position = DVec3::new(
                datum.x - orbit.sin() * horizontal,
                (datum.y + d::height() + pitch.sin() * d::distance() * 0.6 + height_offset.max(0.0)).max(datum.y + 0.55), // height(), distance()
                datum.z - orbit.cos() * horizontal,
            );
            (position, lifted_aim(position, target, lift + sky_lift))
        };
        let framing = vehicle.and_then(|v| fit_vehicle_camera_distance(d::distance(), v, aspect, d::REST_FOV, &pose_at)); // distance()
        let (position, look_dir) = pose_at(framing.unwrap_or(d::distance()));
        let fov = d::REST_FOV + (d::FAST_FOV - d::REST_FOV) * clamp(speed.abs() / d::FAST_FOV_AT_MPS, 0.0, 1.0);
        (DrivePose { pivot, position, look_dir, fov_deg: fov, framing_distance: framing }, lift + sky_lift)
    }

    /// (`--camera-feel`) `pose` with the dynamics layer the port left out: the boom trails the
    /// vehicle's heading (`feel::HEADING_OMEGA`), hangs from an anchor that rides a critically
    /// damped spring to the datum (`feel::ANCHOR_OMEGA`), and the aim leads ahead of the vehicle
    /// by speed and into its turn (`feel::lead`). `feel` carries the springs from frame to frame;
    /// `dt` is the drawn frame's time. The first call (or one after a placement) gives `pose`'s
    /// lens with the aim's lead.
    #[allow(clippy::too_many_arguments)]
    pub fn pose_feel(&self, feel: &mut feel::DriveFeel, datum: DVec3, yaw: f64, speed: f64, vehicle: Option<&DriveCameraVehicle>, aspect: f64, dt: f64) -> DrivePose {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        // a body that moved further than its speed explains was placed, not driven (player.rs
        // `BLEND_JUMP_M`): the springs start afresh where it is
        let placed = !feel.live || (datum - feel.datum).length() > feel::PLACED_M + speed.abs() * dt;
        if placed {
            feel.heading = yaw;
            feel.heading_target = yaw;
            feel.heading_rate = 0.0;
        } else {
            let target = feel.heading_target + wrap_angle(yaw - feel.heading_target);
            let omega = if feel.breathe { feel::BREATHE_HEADING_OMEGA } else { feel::HEADING_OMEGA };
            (feel.heading, feel.heading_rate) = feel::critically_damped(feel.heading, feel.heading_rate, feel.heading_target, target, omega, dt, false);
            feel.heading_target = target;
            if feel.heading_target.abs() > 64.0 * std::f64::consts::PI {
                // keep the unwrapped angles small; the spring only reads their difference
                let turns = std::f64::consts::TAU * (feel.heading_target / std::f64::consts::TAU).round();
                feel.heading -= turns;
                feel.heading_target -= turns;
            }
        }
        let lead = feel::lead(speed, feel.heading_rate);
        let pivot = DVec3::new(datum.x, datum.y + 1.2, datum.z);
        let aim_heading = yaw + lead.turn;
        let aim = pivot + DVec3::new(aim_heading.sin(), 0.0, aim_heading.cos()) * lead.ahead;
        let (desired, lift) = self.pose_at(datum, feel.heading, Some(aim), speed, vehicle, aspect);
        if placed {
            // moving off at the vehicle's speed (its forward speed: a placed body has no history)
            feel.anchor = datum;
            feel.anchor_vel = DVec3::new(yaw.sin(), 0.0, yaw.cos()) * speed;
        } else {
            (feel.anchor, feel.anchor_vel) = feel::critically_damped(feel.anchor, feel.anchor_vel, feel.datum, datum, feel::ANCHOR_OMEGA, dt, true);
            let off = feel.anchor - datum;
            let len = off.length();
            if len > feel::MAX_TRAIL_M {
                // held at the leash: the part of its speed that pulls it further away is spent
                let n = off / len;
                feel.anchor = datum + n * feel::MAX_TRAIL_M;
                feel.anchor_vel -= n * feel.anchor_vel.dot(n).max(0.0);
            }
        }
        feel.datum = datum;
        feel.live = true;
        if placed {
            (feel.slow, feel.slow_rate) = (speed.abs(), 0.0);
        } else {
            (feel.slow, feel.slow_rate) = feel::critically_damped(feel.slow, feel.slow_rate, feel.last_speed.abs(), speed.abs(), feel::BREATHE_OMEGA, dt, false);
        }
        feel.last_speed = speed;
        // the boom hangs from the sprung anchor; the lens keeps `pose`'s floor over the road
        let mut eye = desired.position + (feel.anchor - datum);
        // longer or shorter along the ground, its height held
        let long = 1.0 + feel.stretch();
        eye.x = datum.x + (eye.x - datum.x) * long;
        eye.z = datum.z + (eye.z - datum.z) * long;
        let position = DVec3::new(eye.x, eye.y.max(datum.y + 0.55), eye.z);
        DrivePose { pivot, position, look_dir: lifted_aim(position, aim, lift), fov_deg: desired.fov_deg, framing_distance: desired.framing_distance }
    }
}

/// (`--camera-feel`, `--no-camera-shake`; eo-app) The drive camera's dynamics layer (heading
/// lag, lens spring, look-ahead; `DriveCamera::pose_feel`) and trauma screen shake for every
/// camera. Off, nothing here runs and the cameras are as before, bit for bit.
pub mod feel {
    use super::drive;
    use glam::{DQuat, DVec3};

    /// What a run turns on.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct FeelSwitches {
        /// `--camera-feel`: the drive camera's lag and lead, and the shake.
        pub on: bool,
        /// `--no-camera-shake` (a comfort choice): the lag and lead without the shake.
        pub no_shake: bool,
    }

    impl FeelSwitches {
        /// Whether the shake runs (and the steps measure the trauma that feeds it).
        pub fn shaking(&self) -> bool {
            self.on && !self.no_shake
        }
    }

    /// The boom's heading follows the vehicle's through a critically damped spring (damping
    /// ratio 1, the quickest return that never overshoots a step: T. Lowe, "Critically Damped
    /// Ease-In/Ease-Out Smoothing", Game Programming Gems 4, 2004). At omega = 6 rad/s a step
    /// settles to 2 % in 5.83 / omega = 0.97 s, and a steady turn of r rad/s trails by 2 r / omega
    /// (a 0.5 rad/s corner: 9.5 degrees), so the car turns on screen before the view follows.
    pub const HEADING_OMEGA: f64 = 6.0;
    /// The boom hangs from an anchor that rides a critically damped spring to the vehicle's
    /// datum, the form that also follows the datum's own velocity (Lowe 2004), so a steady speed
    /// leaves no gap: the lens trails by a / omega^2 while the vehicle accelerates (4 m/s^2:
    /// 6 cm), eases bumps and kerbs out of the view, and runs on toward the car for a moment when
    /// it stops dead (a speed change dv peaks at dv / (e omega)), then settles back without
    /// crossing. The boom's turn is the heading spring's alone, so the lag never overshoots. At
    /// omega = 8 rad/s a disturbance settles to 2 % in 0.73 s.
    pub const ANCHOR_OMEGA: f64 = 8.0;
    /// The anchor strays at most this far from the datum (a crash's run-on), so the framing and
    /// the collision ray, which assume the lens on its boom, still hold.
    pub const MAX_TRAIL_M: f64 = 0.6;
    /// A datum that moved further than its speed explains by this much in a frame was placed (a
    /// reset, a teleport), not driven: player.rs `BLEND_JUMP_M`.
    pub const PLACED_M: f64 = 3.0;
    /// The lead's turn is held within this (a yaw rate over a near-zero speed).
    pub const MAX_LEAD_TURN_RAD: f64 = 0.5;

    /// One step of `dt` seconds of a critically damped spring (damping ratio 1, natural frequency
    /// `omega`) at `x` moving at `v`, toward a target that moves linearly from `target0` to
    /// `target1` over the step: x'' = omega^2 (T - x) + 2 omega (k T' - x'), with k = 1 when
    /// `follow_velocity` (no lag at a steady target speed) and 0 otherwise (a steady target speed
    /// u trails by 2 u / omega). The exact solution, not an integration step, so any partition of
    /// the same time into frames lands on the same state for the same target path (to the
    /// target's curvature within a frame): the camera moves alike at 30, 60 and 144 fps.
    pub fn critically_damped<T>(x: T, v: T, target0: T, target1: T, omega: f64, dt: f64, follow_velocity: bool) -> (T, T)
    where
        T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<f64, Output = T>,
    {
        if !(dt > 0.0) {
            return (x, v);
        }
        let u = (target1 - target0) * (1.0 / dt);
        // e = x - T obeys e'' + 2 omega e' + omega^2 e = -2 omega (1 - k) u: its steady part e_p is
        // -2 (1 - k) u / omega, and h = e - e_p decays as (h0 + (h0' + omega h0) t) e^(-omega t)
        let ep = if follow_velocity { u * 0.0 } else { u * (-2.0 / omega) };
        let h0 = x - target0 - ep;
        let hd0 = v - u;
        let b = hd0 + h0 * omega;
        let decay = (-omega * dt).exp();
        let h = (h0 + b * dt) * decay;
        let hd = (hd0 - b * (omega * dt)) * decay;
        (target1 + ep + h, u + hd)
    }

    /// The drive camera's springs between frames (`DriveCamera::pose_feel`).
    #[derive(Clone, Debug, Default)]
    pub struct DriveFeel {
        pub(super) live: bool,
        pub(super) datum: DVec3,
        /// The boom's heading (radians, unwrapped), its rate, and the vehicle heading it follows.
        pub(super) heading: f64,
        pub(super) heading_rate: f64,
        pub(super) heading_target: f64,
        /// The point the boom hangs from (the datum through its spring) and its velocity.
        pub(super) anchor: DVec3,
        pub(super) anchor_vel: DVec3,
        /// Whether the car runs ahead of the lens under power and comes back toward it under the
        /// brakes (`stretch`), and the turn follows a quarter second behind.
        pub breathe: bool,
        /// The speed through its spring, its rate, and the speed of the frame before.
        pub(super) slow: f64,
        pub(super) slow_rate: f64,
        pub(super) last_speed: f64,
    }

    /// The speed spring (rad/s): it trails a steady acceleration a by 2 a / omega m/s, so a launch
    /// at 4 m/s^2 opens the boom by a tenth, and it settles in about a second.
    pub const BREATHE_OMEGA: f64 = 4.0;
    /// The boom's growth per m/s the car has run ahead of the spring, and its bounds: 8 to 12 %
    /// on a launch and as much closer under hard braking (the owner's reference, Forza Horizon's
    /// chase view; judged by eye there, not measured).
    pub const BREATHE_PER_MPS: f64 = 0.05;
    pub const BREATHE_NEAR: f64 = -0.10;
    pub const BREATHE_FAR: f64 = 0.12;
    /// The heading spring while the camera breathes: a steady turn trails by 2 / omega, 0.27 s.
    pub const BREATHE_HEADING_OMEGA: f64 = 7.5;

    impl DriveFeel {
        /// The share the boom is longer (shorter: negative) than at a steady speed.
        pub fn stretch(&self) -> f64 {
            if self.breathe { ((self.last_speed.abs() - self.slow) * BREATHE_PER_MPS).clamp(BREATHE_NEAR, BREATHE_FAR) } else { 0.0 }
        }
        /// Forget the springs: the next pose starts afresh (a new vehicle, back on foot).
        pub fn reset(&mut self) {
            *self = Self::default();
        }
        /// The boom's heading (radians, unwrapped: compare by difference).
        pub fn heading(&self) -> f64 {
            self.heading
        }
        /// The boom's turn rate (rad/s), the vehicle's yaw rate once it settles.
        pub fn heading_rate(&self) -> f64 {
            self.heading_rate
        }
    }

    /// Where the aim leads: `ahead` metres ahead of the pivot, turned `turn` radians off the
    /// vehicle's heading (positive: toward +yaw, a left turn).
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Lead {
        pub ahead: f64,
        pub turn: f64,
    }

    /// The aim's lead at `speed` (m/s, forward positive) and yaw rate `yaw_rate` (rad/s): the
    /// JS rig's `TARGET_AHEAD` (4 m) at its fast-lens speed `FAST_FOV_AT_MPS` (28 m/s) and over,
    /// in proportion below it, none at rest or in reverse; turned to the chord of the path
    /// `LOOK_AHEAD` (8 m) ahead: on an arc of curvature k = yaw rate / speed that chord leaves
    /// the heading at k * L / 2.
    pub fn lead(speed: f64, yaw_rate: f64) -> Lead {
        let share = (speed / drive::FAST_FOV_AT_MPS).clamp(0.0, 1.0);
        if !(share > 0.0) {
            return Lead::default();
        }
        let curvature = if yaw_rate.is_finite() { yaw_rate / speed.max(1.0) } else { 0.0 };
        Lead { ahead: drive::TARGET_AHEAD * share, turn: (curvature * drive::LOOK_AHEAD * 0.5).clamp(-MAX_LEAD_TURN_RAD, MAX_LEAD_TURN_RAD) }
    }

    /// Trauma shake (S. Eiserloh, "Math for Game Programmers: Juicing Your Cameras With Math",
    /// GDC 2016): events add trauma (0..1, held at 1), trauma falls linearly with time, and the
    /// view turns by shake = trauma^2 times a largest angle on each axis, each axis on its own
    /// smooth noise so the lens wanders rather than jitters, and a small knock barely shows
    /// while a big one does. Rotation only: the lens stays where the collision ray put it.
    /// Full trauma is gone in 1 / 1.25 = 0.8 s (the shake, trauma^2, falls to a quarter in 0.4 s).
    pub const TRAUMA_DECAY_PER_S: f64 = 1.25;
    /// The largest turns at full trauma (radians): yaw and pitch 2.5 degrees, roll 3.5 degrees.
    pub const MAX_YAW_RAD: f64 = 2.5 * std::f64::consts::PI / 180.0;
    pub const MAX_PITCH_RAD: f64 = 2.5 * std::f64::consts::PI / 180.0;
    pub const MAX_ROLL_RAD: f64 = 3.5 * std::f64::consts::PI / 180.0;
    /// Noise lattice points per second on each axis (the shake's pace).
    pub const NOISE_HZ: f64 = 14.0;

    /// A body meets the floor at sqrt(2 g h) after a fall of h. No trauma up to a 1 m drop
    /// (4.4 m/s; the 0.37 m standing jump lands at 2.7 m/s, so plain jumps and kerbs never
    /// shake), full trauma from a 6.1 m (20 ft) drop, the fall height US field triage takes as
    /// a sign of severe injury in an adult (CDC, "Guidelines for Field Triage of Injured
    /// Patients", MMWR 61 (RR-1), 2012), linear in the drop height (the energy) between.
    pub const LANDING_FREE_DROP_M: f64 = 1.0;
    pub const LANDING_FULL_DROP_M: f64 = 6.1;
    /// A vehicle's speed change in one step past what its tyres and brakes can give is a
    /// collision. The allowance, 2 g, is above the most the vehicles reach on their own (the
    /// sedan's 1.3 tyre friction and its 16 m/s^2 traction ceiling, vehicle.rs; measured in
    /// tests/camera_feel.rs), so braking, launching and sliding never shake.
    pub const TYRE_ALLOWANCE_G: f64 = 2.0;
    /// Trauma reaches full at a 40 km/h (11.1 m/s) speed change in a collision: the top speed of
    /// the unbelted rigid-barrier crash test of US FMVSS No. 208 (49 CFR 571.208, 20-25 mph).
    pub const CRASH_FULL_DV_MPS: f64 = 40.0 / 3.6;
    /// Vertical jolts (a landing on the wheels): a vertical speed change of the body in one step
    /// past 1 g of it adds trauma, full at the speed of a 0.5 m drop (3.1 m/s, sqrt(2 g h)),
    /// scaled by a quarter so jolts give a small extra shake, not a crash's.
    pub const JOLT_ALLOWANCE_G: f64 = 1.0;
    pub const JOLT_FULL_DROP_M: f64 = 0.5;
    pub const JOLT_SHARE: f64 = 0.25;
    /// A kerb or a pothole struck: the suspension soaks most of it before the body moves (a
    /// standard kerb mounted at 7 m/s changes the sedan's vertical speed by 0.11 m/s in a step,
    /// tests/camera_feel.rs), so it is read at the wheel, as the speed the wheel is pushed up or
    /// dropped against the body. A tyre of radius r rolling up a step of height d at speed v
    /// climbs it over sqrt(2 r d - d^2) of road, so the wheel moves d in that distance over v
    /// (or the step's time, if longer). Below `WHEEL_FREE_MPS` (above the most the wheels move
    /// when the car launches, brakes, slides or settles: measured in tests/camera_feel.rs)
    /// nothing; full jolt (times `JOLT_SHARE`) at the speed of a 0.5 m drop.
    pub const WHEEL_FREE_MPS: f64 = 1.0;

    /// The trauma of a landing at `speed` m/s downward.
    pub fn landing_trauma(speed: f64) -> f64 {
        let g = crate::tuning::GRAVITY_MPS2;
        let drop = speed.max(0.0).powi(2) / (2.0 * g);
        ((drop - LANDING_FREE_DROP_M) / (LANDING_FULL_DROP_M - LANDING_FREE_DROP_M)).clamp(0.0, 1.0)
    }

    /// The trauma of a vehicle's velocity going from `before` to `after` in one step of `dt` s.
    pub fn impact_trauma(before: DVec3, after: DVec3, dt: f64) -> f64 {
        let g = crate::tuning::GRAVITY_MPS2;
        let dv = after - before;
        let crash = (dv.x.hypot(dv.z) - TYRE_ALLOWANCE_G * g * dt).max(0.0) / CRASH_FULL_DV_MPS;
        let jolt = (dv.y.abs() - JOLT_ALLOWANCE_G * g * dt).max(0.0) / (2.0 * g * JOLT_FULL_DROP_M).sqrt();
        (crash + JOLT_SHARE * jolt.min(1.0)).clamp(0.0, 1.0)
    }

    /// The speed (m/s) a wheel of radius `wheel_radius` is pushed up or dropped against the body
    /// when its suspension changes by `step_m` in one step of `dt` s at forward speed `speed`.
    pub fn wheel_strike_speed(step_m: f64, wheel_radius: f64, speed: f64, dt: f64) -> f64 {
        let d = step_m.abs().min(wheel_radius);
        if !(d > 0.0) || !(dt > 0.0) {
            return 0.0;
        }
        let climb_m = (2.0 * wheel_radius * d - d * d).max(0.0).sqrt();
        d / (climb_m / speed.abs().max(1e-6)).max(dt)
    }

    /// The trauma of a wheel striking at `strike_mps` (`wheel_strike_speed`).
    pub fn kerb_trauma(strike_mps: f64) -> f64 {
        let full = (2.0 * crate::tuning::GRAVITY_MPS2 * JOLT_FULL_DROP_M).sqrt();
        JOLT_SHARE * ((strike_mps - WHEEL_FREE_MPS) / (full - WHEEL_FREE_MPS)).clamp(0.0, 1.0)
    }

    /// Trauma between steps.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Shake {
        trauma: f64,
    }

    impl Shake {
        /// Trauma at the newest step, 0..1.
        pub fn trauma(&self) -> f64 {
            self.trauma
        }
        /// An event's trauma (the total held at 1).
        pub fn add(&mut self, amount: f64) {
            if amount.is_finite() && amount > 0.0 {
                self.trauma = (self.trauma + amount).min(1.0);
            }
        }
        /// `dt` seconds pass (linear fall: any split of the same time gives the same trauma).
        pub fn decay(&mut self, dt: f64) {
            self.trauma = (self.trauma - TRAUMA_DECAY_PER_S * dt.max(0.0)).max(0.0);
        }
        /// The view's turn `since` seconds after the newest step, at clock `time` (seconds): a
        /// pure function of the two, so a frame drawn at the same moment shakes alike at any
        /// frame rate. Zero once the trauma is gone.
        pub fn offset(&self, since: f64, time: f64) -> ShakeOffset {
            let trauma = (self.trauma - TRAUMA_DECAY_PER_S * since.max(0.0)).max(0.0);
            if !(trauma > 0.0) {
                return ShakeOffset::default();
            }
            let shake = trauma * trauma;
            let x = time * NOISE_HZ;
            ShakeOffset { yaw: MAX_YAW_RAD * shake * noise(x, 1), pitch: MAX_PITCH_RAD * shake * noise(x, 2), roll: MAX_ROLL_RAD * shake * noise(x, 3) }
        }
    }

    /// A shake's turn of the view (radians): yaw about the world's up (toward +yaw), pitch about
    /// the view's right (up positive), roll about the view axis (eo-render `Camera::roll`).
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct ShakeOffset {
        pub yaw: f64,
        pub pitch: f64,
        pub roll: f64,
    }

    impl ShakeOffset {
        pub fn is_zero(&self) -> bool {
            self.yaw == 0.0 && self.pitch == 0.0 && self.roll == 0.0
        }
        /// The view direction `forward` and roll turned by the shake (unchanged when it is zero).
        pub fn apply(&self, forward: DVec3, roll: f64) -> (DVec3, f64) {
            if self.is_zero() {
                return (forward, roll);
            }
            let right = forward.cross(DVec3::Y).normalize_or(DVec3::X);
            let turned = DQuat::from_axis_angle(DVec3::Y, self.yaw) * (DQuat::from_axis_angle(right, self.pitch) * forward);
            (turned.normalize_or(forward), roll + self.roll)
        }
    }

    /// The low-bias 32-bit integer hash of C. Wellons ("Prospecting for Hash Functions", 2018).
    fn hash(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^ (x >> 16)
    }

    /// 1-D gradient noise (K. Perlin, "Improving Noise", SIGGRAPH 2002): a random slope in -1..1
    /// at each integer, blended with the quintic fade 6t^5 - 15t^4 + 10t^3; scaled to -1..1 and
    /// zero at the integers. `seed` picks an independent stream.
    pub fn noise(x: f64, seed: u32) -> f64 {
        let i = x.floor();
        let t = x - i;
        let slope = |k: f64| {
            let h = hash((k as i64 as u32) ^ hash(seed.wrapping_mul(0x9e37_79b9)));
            f64::from(h) / f64::from(u32::MAX) * 2.0 - 1.0
        };
        let (n0, n1) = (slope(i) * t, slope(i + 1.0) * (t - 1.0));
        let fade = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        2.0 * (n0 + (n1 - n0) * fade)
    }
}

/// `fitVehicleCameraDistance`: the boom that fits the body envelope in frame.
pub fn fit_vehicle_camera_distance(distance: f64, v: &DriveCameraVehicle, aspect: f64, fov_deg: f64, pose_at: &dyn Fn(f64) -> (DVec3, DVec3)) -> Option<f64> {
    use drive as d;
    let q = v.rotation.normalize();
    let mut corners = Vec::with_capacity(8);
    for x in [-v.width_m / 2.0, v.width_m / 2.0] {
        for y in [0.0, v.height_m] {
            for z in [-v.length_m / 2.0, v.length_m / 2.0] {
                corners.push(v.datum + q * DVec3::new(x, y, z));
            }
        }
    }
    let tangent = (fov_deg * std::f64::consts::PI / 360.0).tan();
    let project = |dist: f64| -> Option<bool> {
        let (position, forward) = pose_at(dist);
        let fl = forward.length();
        let horizontal = forward.x.hypot(forward.z);
        if fl < 1e-9 || horizontal < 1e-9 {
            return None;
        }
        let f = forward / fl;
        let right = DVec3::new(-forward.z / horizontal, 0.0, forward.x / horizontal);
        let up = DVec3::new(-right.z * f.y, right.z * f.x - right.x * f.z, right.x * f.y);
        let (mut mx, mut my) = (0.0f64, 0.0f64);
        for c in &corners {
            let delta = *c - position;
            let depth = delta.dot(f);
            if depth <= d::MINIMUM_DEPTH_M {
                return Some(false);
            }
            mx = mx.max((delta.dot(right) / (depth * tangent * aspect)).abs());
            my = my.max((delta.dot(up) / (depth * tangent)).abs());
        }
        Some(mx <= d::FRAME_LIMIT && my <= d::FRAME_LIMIT)
    };
    let before = project(distance)?;
    if before {
        return Some(distance);
    }
    let max_d = (distance * 3.0).max((v.length_m * v.length_m + v.width_m * v.width_m + v.height_m * v.height_m).sqrt() * 3.0);
    if project(max_d) != Some(true) {
        return Some(distance);
    }
    let (mut low, mut high) = (distance, max_d);
    for _ in 0..d::SEARCH_STEPS {
        let mid = (low + high) / 2.0;
        if project(mid) == Some(true) {
            high = mid;
        } else {
            low = mid;
        }
    }
    Some(high)
}

#[derive(Clone, Copy, Debug)]
pub struct ResolvedLens {
    pub position: DVec3,
    pub blocked: bool,
    pub distance: f64,
}

/// `resolveCameraCollision` (the ray path; the volume recovery is not ported).
pub fn resolve_camera_collision(probe: &mut dyn CameraProbe, pivot: DVec3, desired: DVec3, min_distance: f64, hard_occlusion: bool) -> ResolvedLens {
    let d = desired - pivot;
    let length = d.length();
    if !(length > 1e-6) {
        return ResolvedLens { position: desired, blocked: false, distance: length };
    }
    let dir = d / length;
    let padding = drive::COLLISION_PADDING;
    let hit = probe.probe(pivot, dir, length + padding, None);
    match hit {
        Some(h) if h.distance.is_finite() && h.distance < length + padding => {
            let distance = clamp(h.distance - padding, if hard_occlusion { 0.0 } else { min_distance }, length);
            ResolvedLens { position: pivot + dir * distance, blocked: true, distance }
        }
        _ => ResolvedLens { position: desired, blocked: false, distance: length },
    }
}

#[cfg(test)]
mod wall_tests {
    use super::*;

    /// A wall across the way at `z`.
    struct Wall(f64);
    impl CameraProbe for Wall {
        fn probe(&mut self, origin: DVec3, direction: DVec3, max: f64, _radius: Option<f64>) -> Option<ProbeHit> {
            let t = (self.0 - origin.z) / direction.z;
            (t >= 0.0 && t <= max).then_some(ProbeHit { distance: t, soft: false })
        }
    }

    #[test]
    fn a_wall_right_behind_keeps_the_lens_in_front_of_it() {
        let (pivot, desired) = (DVec3::new(0.0, 1.4, 0.0), DVec3::new(0.0, 1.9, -4.0));
        for behind in [0.3, 0.6, 1.5, 3.0] {
            let lens = resolve_camera_collision(&mut Wall(-behind), pivot, desired, drive::MIN_STANDOFF, true);
            assert!(lens.blocked && lens.position.z > -behind, "{behind}: {}", lens.position);
        }
    }
}

/// The driver's head on the car's own motion (`--car-head-motion`; eo-app play/drive_eye.rs
/// draws it). It runs on the physics' fixed steps and is drawn between the last two, as the
/// car is, so the eye takes the same path at any frame rate.
pub mod head {
    use glam::{DQuat, DVec3};
    use std::sync::atomic::{AtomicBool, Ordering};

    static MOTION: AtomicBool = AtomicBool::new(false);
    static FLOW: AtomicBool = AtomicBool::new(false);
    static TUNE: std::sync::Mutex<Option<Tune>> = std::sync::Mutex::new(None);

    /// The live numbers the steps run on (the app sets them from `car/cockpit`).
    pub fn set_tune(tune: Tune) {
        *TUNE.lock().unwrap_or_else(|e| e.into_inner()) = Some(tune);
    }
    pub fn tune() -> Tune {
        TUNE.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or_default()
    }

    /// (`--car-head-motion`) The head leans, nods, settles and looks into the turn.
    pub fn set_motion(on: bool) {
        MOTION.store(on, Ordering::Relaxed);
    }
    pub fn motion() -> bool {
        MOTION.load(Ordering::Relaxed)
    }
    /// (`--car-eye-flow`) The first person view goes through the door into the seat and out.
    pub fn set_flow(on: bool) {
        FLOW.store(on, Ordering::Relaxed);
    }
    pub fn flow() -> bool {
        FLOW.load(Ordering::Relaxed)
    }

    /// The live numbers (`car/cockpit`).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Tune {
        /// The comfort setting: 0 is a steady head, 1 the shipped motion.
        pub strength: f64,
        /// Metres the head gives per m/s^2.
        pub give_m_per_mps2: f64,
        /// Degrees the eyes lead into a turn per rad/s of the car's turning.
        pub look_deg_per_radps: f64,
        /// Degrees of nod per g of braking.
        pub nod_deg_per_g: f64,
        /// Degrees of lean into a corner per g.
        pub lean_deg_per_g: f64,
    }

    impl Default for Tune {
        fn default() -> Self {
            Self { strength: 1.0, give_m_per_mps2: 0.004, look_deg_per_radps: 12.0, nod_deg_per_g: 1.4, lean_deg_per_g: 1.8 }
        }
    }

    /// The head's give from rest, in the body frame (x left, z ahead); angles in radians:
    /// yaw to the left, pitch down, roll with the right side down.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct HeadPose {
        pub offset: DVec3,
        pub yaw: f64,
        pub pitch: f64,
        pub roll: f64,
    }

    impl HeadPose {
        pub fn lerp(self, to: Self, a: f64) -> Self {
            let mix = |x: f64, y: f64| x + (y - x) * a;
            Self { offset: self.offset.lerp(to.offset, a), yaw: mix(self.yaw, to.yaw), pitch: mix(self.pitch, to.pitch), roll: mix(self.roll, to.roll) }
        }
    }

    /// The car's motion after a step: world velocity of its body, its attitude, its turning.
    #[derive(Clone, Copy, Debug)]
    pub struct CarMotion {
        pub car: usize,
        pub velocity: DVec3,
        pub rotation: DQuat,
        pub spin: DVec3,
    }

    /// The most the head gives (m): flat and up.
    pub const MAX_M: f64 = 0.035;
    pub const MAX_UP_M: f64 = 0.022;
    const LOOK_MAX_RAD: f64 = 0.14;
    /// The most acceleration that reaches the head (m/s^2): a crash or a placed car must not throw it.
    const MAX_MPS2: f64 = 15.0;
    /// The contact solver's step-to-step noise is taken off the acceleration (s).
    const ACCEL_TAU_S: f64 = 0.06;
    /// The neck as a spring (rad/s): flat without overshoot, up and down a little under so it
    /// settles over a bump.
    const OMEGA: f64 = 9.4;
    const UP_OMEGA: f64 = 14.0;
    const UP_ZETA: f64 = 0.6;
    const LOOK_OMEGA: f64 = 4.0;
    const TILT_OMEGA: f64 = 7.0;

    fn spring(x: &mut f64, v: &mut f64, target: f64, omega: f64, zeta: f64, dt: f64) {
        for _ in 0..2 {
            let h = dt * 0.5;
            *v += (omega * omega * (target - *x) - 2.0 * zeta * omega * *v) * h;
            *x += *v * h;
        }
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct DriverHead {
        last: Option<(usize, DVec3)>,
        accel: DVec3,
        at: DVec3,
        speed: DVec3,
        /// yaw, pitch, roll and their rates, at strength 1
        angle: DVec3,
        rate: DVec3,
        before: HeadPose,
        now: HeadPose,
    }

    impl DriverHead {
        pub fn reset(&mut self) {
            *self = Self::default();
        }

        /// One fixed step of `dt` seconds.
        pub fn step(&mut self, m: &CarMotion, tune: &Tune, dt: f64) {
            let Some((_, was)) = self.last.replace((m.car, m.velocity)).filter(|l| l.0 == m.car) else {
                let last = self.last;
                self.reset();
                self.last = last;
                return;
            };
            let back = m.rotation.inverse();
            let accel = (back * ((m.velocity - was) / dt)).clamp(DVec3::splat(-MAX_MPS2), DVec3::splat(MAX_MPS2));
            self.accel = self.accel.lerp(accel, 1.0 - (-dt / ACCEL_TAU_S).exp());
            let give = tune.give_m_per_mps2;
            let flat = DVec3::new(-self.accel.x, 0.0, -self.accel.z) * give;
            let flat = flat.clamp_length_max(MAX_M);
            let up = (-self.accel.y * give * 1.6).clamp(-MAX_UP_M, MAX_UP_M);
            spring(&mut self.at.x, &mut self.speed.x, flat.x, OMEGA, 1.0, dt);
            spring(&mut self.at.z, &mut self.speed.z, flat.z, OMEGA, 1.0, dt);
            spring(&mut self.at.y, &mut self.speed.y, up, UP_OMEGA, UP_ZETA, dt);
            // the eyes lead into a turn only while the car goes forward
            let ahead = (back * m.velocity).z;
            let going = ((ahead - 1.0) / 3.0).clamp(0.0, 1.0);
            let turning = (back * m.spin).y;
            let look = (turning * tune.look_deg_per_radps.to_radians()).clamp(-LOOK_MAX_RAD, LOOK_MAX_RAD) * going;
            let g = (self.accel / 9.81).clamp(DVec3::splat(-1.2), DVec3::splat(1.2));
            let nod = -g.z * tune.nod_deg_per_g.to_radians();
            // turning left (+x) the head leans left: its left side down
            let lean = -g.x * tune.lean_deg_per_g.to_radians();
            spring(&mut self.angle.x, &mut self.rate.x, look, LOOK_OMEGA, 1.0, dt);
            spring(&mut self.angle.y, &mut self.rate.y, nod, TILT_OMEGA, 1.0, dt);
            spring(&mut self.angle.z, &mut self.rate.z, lean, TILT_OMEGA, 1.0, dt);
            let s = tune.strength.clamp(0.0, 1.5);
            self.before = self.now;
            self.now = HeadPose { offset: self.at.clamp_length_max(MAX_M) * s, yaw: self.angle.x * s, pitch: self.angle.y * s, roll: self.angle.z * s };
        }

        /// The head `alpha` of the way from the step before to the newest (None: the newest).
        pub fn drawn(&self, alpha: Option<f64>) -> HeadPose {
            alpha.map_or(self.now, |a| self.before.lerp(self.now, a.clamp(0.0, 1.0)))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const STEP: f64 = 1.0 / 60.0;

        /// A drive: pull away, a left bend, hard braking over a sharp bump, stop.
        fn motion(tick: u64, state: &mut (f64, f64)) -> CarMotion {
            let t = tick as f64 * STEP;
            let accel = if t < 4.0 { 4.0 } else if t > 8.0 && state.0 > 0.0 { -8.0 } else { 0.0 };
            let turn = if (4.5..7.5).contains(&t) { 0.4 } else { 0.0 };
            state.0 = (state.0 + accel * STEP).max(0.0);
            state.1 += turn * STEP;
            let rotation = DQuat::from_rotation_y(state.1);
            let bump = if (9.0..9.1).contains(&t) { 0.5 } else { 0.0 };
            CarMotion { car: 0, velocity: rotation * DVec3::new(0.0, bump, state.0), rotation, spin: DVec3::new(0.0, turn, 0.0) }
        }

        /// The drawn head at every frame of `fps` over 12 s, the steps run as the game runs them.
        fn path(fps: u64, tune: Tune) -> Vec<HeadPose> {
            let (mut head, mut state, mut tick) = (DriverHead::default(), (0.0, 0.0), 0);
            (0..12 * fps)
                .map(|frame| {
                    let due = (frame + 1) * 60 / fps;
                    while tick < due {
                        head.step(&motion(tick, &mut state), &tune, STEP);
                        tick += 1;
                    }
                    let over = ((frame + 1) * 60 % fps) as f64 / fps as f64;
                    head.drawn(Some(over))
                })
                .collect()
        }

        #[test]
        fn the_eye_takes_the_same_path_at_30_60_and_120_frames_a_second() {
            let tune = Tune::default();
            let (a, b, c) = (path(30, tune), path(60, tune), path(120, tune));
            for (k, at) in a.iter().enumerate() {
                assert_eq!(*at, b[2 * k + 1], "30 and 60 at {k}");
                assert_eq!(*at, c[4 * k + 3], "30 and 120 at {k}");
            }
        }

        #[test]
        fn no_frame_moves_the_eye_more_than_the_cars_motion_explains() {
            for fps in [30u64, 60, 120] {
                let p = path(fps, Tune::default());
                let dt = 1.0 / fps as f64;
                for w in p.windows(2) {
                    // under 10 cm/s of head and 15 deg/s of look: nothing jumps
                    assert!((w[1].offset - w[0].offset).length() < 0.16 * dt + 1e-9, "{fps}: {:?} {:?}", w[0], w[1]);
                    for (x, y) in [(w[0].yaw, w[1].yaw), (w[0].pitch, w[1].pitch), (w[0].roll, w[1].roll)] {
                        assert!((y - x).abs() < 0.3 * dt, "{fps}: {x} {y}");
                    }
                }
            }
        }

        #[test]
        fn braking_carries_the_head_forward_and_down_and_a_bend_leans_and_looks_into_it() {
            let p = path(60, Tune::default());
            let bend = p[6 * 60 + 30];
            assert!(bend.yaw > 0.05 && bend.roll < -0.008 && bend.offset.x < -0.008, "{bend:?}");
            let braking = p[8 * 60 + 40];
            assert!(braking.offset.z > 0.02 && braking.pitch > 0.012, "{braking:?}");
            let launch = p[2 * 60];
            assert!(launch.offset.z < -0.012 && launch.pitch < -0.006, "{launch:?}");
        }

        #[test]
        fn a_bump_settles_and_the_comfort_setting_at_nothing_holds_the_head_still() {
            let p = path(60, Tune::default());
            let ys: Vec<f64> = p[9 * 60..11 * 60].iter().map(|h| h.offset.y).collect();
            assert!(ys.iter().any(|y| *y < -0.004) && ys.iter().any(|y| *y > 0.0005), "up and down once");
            assert!(ys[ys.len() - 1].abs() < 5e-4);
            assert!(path(60, Tune { strength: 0.0, ..Tune::default() }).iter().all(|h| *h == HeadPose::default()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_look_stops_at_its_limit_and_never_flips() {
        let mut cam = DriveCamera { yaw_limit: drive::HEAD_YAW_MAX, ..DriveCamera::default() };
        for _ in 0..100 {
            cam.apply_look(0.7, 0.0);
            assert_eq!(cam.orbit_yaw.signum(), 1.0);
        }
        assert_eq!(cam.orbit_yaw, drive::HEAD_YAW_MAX);
        cam.update(0.5, true);
        assert!(cam.orbit_yaw > 2.5 && cam.orbit_yaw <= drive::HEAD_YAW_MAX);
    }

    #[test]
    fn the_boom_comes_in_at_once_and_goes_out_alike_at_any_frame_rate() {
        let run = |hz: f64| {
            let mut cam = DriveCamera::default();
            assert_eq!(cam.ease_reach(0.4, 1.0 / hz), 0.4);
            (0..hz as usize).map(|_| cam.ease_reach(1.0, 1.0 / hz)).last().unwrap()
        };
        assert!((run(30.0) - run(120.0)).abs() < 1e-9);
        assert!(run(60.0) > 0.95 && run(60.0) < 1.0);
    }

    #[test]
    fn a_rolled_over_car_keeps_the_boom_where_it_was() {
        let mut cam = DriveCamera::default();
        let road = glam::DQuat::from_rotation_y(0.4);
        assert!((cam.chase_yaw(road) - 0.4).abs() < 1e-9);
        // over its nose onto its roof: the forward axis now points back
        for turn in [1.4, 2.2, std::f64::consts::PI] {
            assert!((cam.chase_yaw(road * glam::DQuat::from_rotation_x(turn)) - 0.4).abs() < 1e-9);
        }
    }

    struct FlatGround {
        y: f64,
        wall_z: Option<f64>,
    }

    impl CameraProbe for FlatGround {
        fn probe(&mut self, origin: DVec3, direction: DVec3, max_distance: f64, _radius: Option<f64>) -> Option<ProbeHit> {
            let mut best = f64::INFINITY;
            if direction.y < -1e-6 && origin.y > self.y {
                let t = (self.y - origin.y) / direction.y;
                if t >= 0.0 && t <= max_distance {
                    best = best.min(t);
                }
            }
            if let Some(wz) = self.wall_z {
                if direction.z.abs() > 1e-6 {
                    let t = (wz - origin.z) / direction.z;
                    if t >= 0.0 && t <= max_distance {
                        best = best.min(t);
                    }
                }
            }
            best.is_finite().then_some(ProbeHit { distance: best, soft: false })
        }
    }

    #[test]
    fn close_camera_opens_up_with_speed_and_returns_to_walking() {
        let mut ground = FlatGround { y: 0.0, wall_z: None };
        for hz in [30, 60, 120] {
            let mut camera = OnFootCamera { close_follow: true, ..Default::default() };
            let mut input = OnFootInput { delta: 1.0 / f64::from(hz), shoulder_side: 1.0, ..Default::default() };
            let walk = camera.update(&input, &mut ground);
            let forward = (walk.target - walk.position).normalize();
            let width = 0.5 / (2.0 * walk.boom * (walk.fov_deg * 0.5).to_radians().tan() * 16.0 / 9.0);
            assert!((0.095..0.115).contains(&width) && walk.body_visible && walk.fov_deg == 50.0, "{width}");
            // the lens at the shoulders, looking about level
            assert!((walk.position.y - (on_foot::PIVOT_HEIGHT + on_foot::CLOSE_WALK_M * on_foot::CLOSE_ELEVATION.sin())).abs() < 0.02, "{}", walk.position.y);
            assert!(forward.y.abs() < 0.05, "{forward}");
            let mut last = walk;
            for (speed, distance) in [(5.6, 3.3), (7.2, 3.7), (0.0, 2.9)] {
                for _ in 0..hz * 3 {
                    input.speed = speed;
                    input.feet.z += speed * input.delta;
                    let pose = camera.update(&input, &mut ground);
                    assert!((pose.boom - last.boom).abs() < 5.0 * input.delta);
                    assert!(pose.body_visible && !pose.blocked);
                    last = pose;
                }
                assert!((last.boom - distance).abs() < 0.005, "{hz} Hz, {speed} m/s: {last:?}");
            }
        }
    }

    #[test]
    fn shoulder_turn_approaches_a_jamb_without_a_snap_or_delayed_look() {
        struct Jamb;
        impl CameraProbe for Jamb {
            fn probe(&mut self, _: DVec3, dir: DVec3, far: f64, _: Option<f64>) -> Option<ProbeHit> {
                (dir.x < -0.5 && dir.z < -0.5 && far >= 1.1).then_some(ProbeHit { distance: 1.1, soft: false })
            }
        }
        for hz in [30, 60, 120] {
            let mut rig = OnFootCamera { close_follow: true, ..Default::default() };
            let mut prev = on_foot::INTERIOR_WALK_DISTANCE;
            for frame in 0..hz {
                let yaw = frame as f64 / hz as f64;
                let pose = rig.update(&OnFootInput { yaw, interior: true, delta: 1. / hz as f64, ..Default::default() }, &mut Jamb);
                let view = pose.target - pose.position;
                assert!((view.x.atan2(view.z) - yaw).abs() < 1e-6);
                assert!((prev - pose.boom).abs() < 5. / hz as f64, "at {frame}/{hz}: {prev} -> {}", pose.boom);
                if yaw > 0.55 { assert!(pose.boom < 1.1); }
                prev = pose.boom;
            }
        }
    }

    #[test]
    fn close_camera_leads_the_turn_without_delaying_look_or_clipping() {
        let mut ground = FlatGround { y: 0.0, wall_z: None };
        let mut camera = OnFootCamera { close_follow: true, ..Default::default() };
        let mut input = OnFootInput { yaw: 3.0, delta: 1.0 / 60.0, shoulder_side: 1.0, ..Default::default() };
        camera.update(&input, &mut ground);
        for _ in 0..24 {
            input.yaw = wrap_angle(input.yaw + 2.0 * input.delta);
            let pose = camera.update(&input, &mut ground);
            let forward = pose.target - pose.position;
            assert!(wrap_angle(forward.x.atan2(forward.z) - input.yaw).abs() < 1e-6);
            assert!((0.789..0.9).contains(&pose.pivot.with_y(0.0).length()));
        }
        for _ in 0..60 {
            camera.update(&input, &mut ground);
        }
        let settled = camera.update(&input, &mut ground);
        assert!((settled.pivot.with_y(0.0).length() - on_foot::CLOSE_SHOULDER).abs() < 0.001);
        input.yaw = 0.0;
        input.feet.x = 20.0;
        let cut = camera.update(&input, &mut ground);
        assert!((cut.pivot.x - (20.0 - on_foot::CLOSE_SHOULDER)).abs() < 1e-6);
        ground.wall_z = Some(-1.5);
        let blocked = camera.update(&input, &mut ground);
        assert!(blocked.position.z > -1.5, "{blocked:?}");
        input.interior = true;
        input.feet.x = 40.0;
        ground.wall_z = None;
        let inside = camera.update(&input, &mut ground);
        let previous = OnFootCamera::default().update(&input, &mut ground);
        assert_eq!(inside.position, previous.position);
        assert_eq!(inside.fov_deg, previous.fov_deg);
    }

    #[test]
    fn looking_up_on_foot_is_not_pushed_down_by_the_ground() {
        let mut cam = OnFootCamera::default();
        let mut ground = FlatGround { y: 0.0, wall_z: None };
        let input = OnFootInput {
            feet: DVec3::ZERO,
            yaw: 0.0,
            pitch: WALK_PITCH_MIN,
            delta: 1.0 / 60.0,
            shoulder_side: 1.0,
            ..Default::default()
        };
        let mut pose = cam.update(&input, &mut ground);
        for _ in 0..120 {
            pose = cam.update(&input, &mut ground);
        }
        let fwd = (pose.target - pose.position).normalize();
        let look_up_deg = fwd.y.asin().to_degrees();
        assert_eq!(pose.rise, 0.0, "ground hit while looking up must not trigger anti-crush rise");
        assert!(pose.position.y > 0.25, "camera lens stays cleanly above the ground: y={}", pose.position.y);
        // Noon sun in SF (~52 deg) must lie well inside the camera's upward gaze.
        assert!(look_up_deg > 65.0, "expected upward look > 65 deg, got {look_up_deg:.1} deg");
    }

    /// Through a door in a wall, at every slant and with a turn just past the frame, the lens is
    /// never on the other side of the wall from the body: neither the shoulder, which trails round
    /// the corner, nor the least distance behind it goes through (it did: the picture was the brown
    /// face of the wall beside a home's front door, then its black inside).
    #[test]
    fn no_wall_comes_between_the_body_and_the_lens_at_a_door() {
        /// Boxes, low and high corners.
        struct Boxes(Vec<(DVec3, DVec3)>);
        impl CameraProbe for Boxes {
            fn probe(&mut self, from: DVec3, dir: DVec3, max: f64, radius: Option<f64>) -> Option<ProbeHit> {
                let grow = DVec3::splat(radius.unwrap_or(0.0));
                let met = self.0.iter().filter_map(|(lo, hi)| {
                    let (a, b) = ((*lo - grow - from) / dir, (*hi + grow - from) / dir);
                    let (enter, leave) = (a.min(b).max_element(), a.max(b).min_element());
                    (leave >= enter.max(0.0) && enter <= max).then_some(enter.max(0.0))
                });
                met.min_by(f64::total_cmp).map(|distance| ProbeHit { distance, soft: false })
            }
        }
        // the wall is 0.2 m thick, along x at z 0, the opening 1 m wide
        let wall = |x0: f64, x1: f64| (DVec3::new(x0, 0.0, -0.1), DVec3::new(x1, 3.0, 0.1));
        let mut probe = Boxes(vec![wall(-4.0, -0.5), wall(0.5, 4.0)]);
        let dt = 1.0 / 60.0;
        let mut steps = 0;
        for slant in [-0.5, -0.25, 0.0, 0.25, 0.5] {
            for (turn, close) in [(-1.2, true), (0.0, true), (1.2, true), (-1.2, false), (0.0, false), (1.2, false)] {
                let mut camera = OnFootCamera { close_follow: close, ..Default::default() };
                let way = DVec3::new(f64::sin(slant), 0.0, f64::cos(slant));
                for k in -90..90 {
                    // (0.3 m clear of the frame, as the body's own size keeps it)
                    let mut feet = way * (f64::from(k) * dt * 1.4);
                    if feet.z.abs() < 0.4 {
                        feet.x = feet.x.clamp(-0.2, 0.2);
                    }
                    let input = OnFootInput { feet, yaw: slant + if k > 12 { turn * (f64::from(k - 12) / 20.0).min(1.0) } else { 0.0 }, speed: 1.4, delta: dt, ..Default::default() };
                    let pose = camera.update(&input, &mut probe);
                    let head = DVec3::new(feet.x, pose.pivot.y, feet.z);
                    for (what, from, to) in [("shoulder", head, pose.pivot), ("lens", pose.pivot, pose.position)] {
                        let far = (to - from).length();
                        let hit = (far > 1e-6).then(|| probe.probe(from, (to - from) / far, far, None)).flatten();
                        assert!(hit.is_none(), "slant {slant} turn {turn} close {close} step {k}: the {what} is behind the wall, {from:.2} to {to:.2}");
                    }
                    steps += 1;
                }
            }
        }
        assert_eq!(steps, 5 * 6 * 180);
    }

    #[test]
    fn horizontal_wall_behind_player_still_triggers_rise() {
        let mut cam = OnFootCamera::default();
        // Low wall behind player at z = -1.2 (player faces +Z, boom points -Z).
        struct LowWall;
        impl CameraProbe for LowWall {
            fn probe(&mut self, origin: DVec3, direction: DVec3, max_distance: f64, _radius: Option<f64>) -> Option<ProbeHit> {
                if direction.z < -1e-6 {
                    let t = (-1.2 - origin.z) / direction.z;
                    let hit_y = origin.y + direction.y * t;
                    if t >= 0.0 && t <= max_distance && hit_y < 2.0 {
                        return Some(ProbeHit { distance: t, soft: false });
                    }
                }
                None
            }
        }
        let mut wall = LowWall;
        let input = OnFootInput {
            feet: DVec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            delta: 1.0 / 60.0,
            shoulder_side: 1.0,
            ..Default::default()
        };
        let mut pose = cam.update(&input, &mut wall);
        for _ in 0..120 {
            pose = cam.update(&input, &mut wall);
        }
        assert!(pose.rise > 0.05, "horizontal obstacle behind player should still lift the boom");
    }

    #[test]
    fn looking_up_while_driving_tilts_into_sky_above_ground() {
        let mut dc = DriveCamera::default();
        dc.pitch = drive::PITCH_MIN;
        let pose = dc.pose(DVec3::ZERO, 0.0, 0.0, None, 16.0 / 9.0);
        let look_up_deg = pose.look_dir.y.asin().to_degrees();
        assert!(pose.position.y >= 0.54, "drive lens must stay above road: y={}", pose.position.y);
        // With 55 deg vertical FOV (+/- 27.5 deg), look_up_deg >= 28 deg frames the 52 deg noon sun.
        assert!(look_up_deg >= 28.0, "expected drive upward look >= 28 deg, got {look_up_deg:.1} deg");
    }

    #[test]
    fn interior_mode_tightens_boom_widens_fov_and_respects_ceiling_cap() {
        struct EmptyProbe;
        impl CameraProbe for EmptyProbe {
            fn probe(&mut self, _o: DVec3, _d: DVec3, _m: f64, _r: Option<f64>) -> Option<ProbeHit> {
                None
            }
        }
        let mut cam = OnFootCamera::default();
        let mut probe = EmptyProbe;
        let ceil_y = 3.15;
        let input = OnFootInput {
            feet: DVec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            shoulder_side: 1.0,
            interior: true,
            ceiling_y: Some(ceil_y),
            delta: 1.0 / 60.0,
            ..Default::default()
        };
        let pose = cam.update(&input, &mut probe);
        assert!(pose.body_visible, "open interior concourse must show character in 3rd-person");
        assert!(
            (pose.boom - on_foot::INTERIOR_WALK_DISTANCE).abs() < 0.05,
            "interior boom should tighten to ~{:.2} m, got {:.2} m",
            on_foot::INTERIOR_WALK_DISTANCE,
            pose.boom
        );
        assert!(pose.fov_deg >= 55.5, "interior FOV should widen to ~56 deg, got {:.1}", pose.fov_deg);
        assert!(
            pose.position.y <= ceil_y - on_foot::CEILING_CLEARANCE_M + 1e-6,
            "camera y={:.3} exceeded ceiling cap {:.3}",
            pose.position.y,
            ceil_y - on_foot::CEILING_CLEARANCE_M
        );
        // Pitching steeply downward raises the rear boom toward the ceiling; ceiling_y must hold hard.
        let steep = OnFootInput { pitch: 0.95, ..input };
        let mut pose_steep = pose;
        for _ in 0..90 {
            pose_steep = cam.update(&steep, &mut probe);
            assert!(
                pose_steep.position.y <= ceil_y - on_foot::CEILING_CLEARANCE_M + 1e-6,
                "steep downward look clipped ceiling: y={:.3} > {:.3}",
                pose_steep.position.y,
                ceil_y - on_foot::CEILING_CLEARANCE_M
            );
        }
        assert!(pose_steep.rise.abs() < 1e-6, "interior camera must never trigger upward anti-crush rise");
    }

    #[test]
    fn interior_escalator_corridor_never_whips_or_swaps_shoulder() {
        // Narrow 1.4 m parallel escalator balustrade corridor (x = +/-0.70 m) plus an obstacle wall
        // behind the player at z = -0.80 m (inside WALL_SWING_ENTER_M = 0.95 m).
        struct EscalatorCorridor {
            half_w: f64,
            back_wall_z: Option<f64>,
        }
        impl CameraProbe for EscalatorCorridor {
            fn probe(&mut self, origin: DVec3, direction: DVec3, max_distance: f64, radius: Option<f64>) -> Option<ProbeHit> {
                let pad = radius.unwrap_or(0.0);
                let mut best = f64::INFINITY;
                for &wx in &[-self.half_w, self.half_w] {
                    if direction.x.abs() > 1e-6 {
                        let target = if wx > 0.0 { wx - pad } else { wx + pad };
                        let t = (target - origin.x) / direction.x;
                        if t >= 0.0 && t <= max_distance {
                            best = best.min(t);
                        }
                    }
                }
                if let Some(wz) = self.back_wall_z {
                    if direction.z < -1e-6 {
                        let t = (wz + pad - origin.z) / direction.z;
                        if t >= 0.0 && t <= max_distance {
                            best = best.min(t);
                        }
                    }
                }
                best.is_finite().then_some(ProbeHit { distance: best, soft: false })
            }
        }

        let mut cam = OnFootCamera::default();
        let mut corridor = EscalatorCorridor { half_w: 0.70, back_wall_z: Some(-0.80) };
        let yaw = 0.18;
        let input = OnFootInput {
            feet: DVec3::new(0.20, 0.0, 0.0), // off-center near the right balustrade wall
            yaw,
            pitch: 0.15,
            shoulder_side: 1.0,
            interior: true,
            ceiling_y: Some(3.2),
            delta: 1.0 / 60.0,
            ..Default::default()
        };
        let mut pose = cam.update(&input, &mut corridor);
        for _ in 0..120 {
            pose = cam.update(&input, &mut corridor);
            assert_eq!(pose.swing, 0.0, "interior corridor must never trigger sideways SWING/WALL_SWING whip");
            assert!(
                (pose.shoulder_side - 1.0).abs() < 1e-6,
                "interior corridor must not ping-pong auto_side shoulder: {}",
                pose.shoulder_side
            );
            assert!(
                pose.whisker.abs() <= on_foot::INTERIOR_WHISKER_MAX_PUSH_M + 1e-6,
                "interior whisker push {} exceeded cap",
                pose.whisker
            );
            // Horizontal camera view direction must stay strictly aligned with player look yaw.
            let fwd = pose.target - pose.position;
            let cam_yaw = fwd.x.atan2(fwd.z);
            let err = (cam_yaw - yaw).sin().atan2((cam_yaw - yaw).cos()).abs();
            assert!(err < 1e-5, "camera look yaw {cam_yaw:.4} diverged from player yaw {yaw:.4}");
        }
        let pulled_boom = pose.boom;
        assert!(pulled_boom < 1.2, "rear wall at -0.80 m should pull boom smoothly straight in, got {pulled_boom:.2} m");

        // Once the rear wall clears, boom recovers smoothly toward INTERIOR_WALK_DISTANCE without snapping.
        corridor.back_wall_z = None;
        let open_input = OnFootInput { feet: DVec3::ZERO, yaw: 0.0, pitch: 0.0, ..input };
        let next = cam.update(&open_input, &mut corridor);
        assert!(
            next.boom > pulled_boom && next.boom < pulled_boom + 0.20,
            "boom recovery should be smooth, jumped from {pulled_boom:.3} to {:.3}",
            next.boom
        );
        for _ in 0..120 {
            pose = cam.update(&open_input, &mut corridor);
            assert_eq!(pose.swing, 0.0);
        }
        assert!(
            (pose.boom - on_foot::INTERIOR_WALK_DISTANCE).abs() < 0.08,
            "boom should recover to ~{:.2} m, got {:.2} m",
            on_foot::INTERIOR_WALK_DISTANCE,
            pose.boom
        );
    }

    /// Down a 30-degree escalator between its handrails, from the landing on: the rail that climbs
    /// behind the rider's shoulder blocks a level boom, and the lens fell into the head for it.
    #[test]
    fn the_lens_stays_behind_a_rider_on_an_escalator() {
        const RAIL_M: f64 = 1.05;
        fn flight(z: f64) -> f64 {
            -z.clamp(0.0, 9.0) * 30f64.to_radians().tan()
        }
        struct Escalator;
        impl CameraProbe for Escalator {
            fn probe(&mut self, o: DVec3, d: DVec3, max: f64, radius: Option<f64>) -> Option<ProbeHit> {
                let pad = radius.unwrap_or(0.0);
                let solid = |p: DVec3| {
                    let f = flight(p.z);
                    let rail = (-0.5..9.5).contains(&p.z) && (0.5 - pad..=0.75 + pad).contains(&p.x.abs()) && p.y < f + RAIL_M + pad;
                    p.y < f + pad || rail
                };
                (0..=(max / 0.01) as usize).map(|k| k as f64 * 0.01).find(|t| solid(o + d * *t)).map(|distance| ProbeHit { distance, soft: false })
            }
        }
        let ceiling = 3.0;
        for off in [-0.12, 0.0, 0.12] {
            let mut cam = OnFootCamera::default();
            let (mut shortest, mut last, mut quickest) = (f64::MAX, None::<f64>, 0f64);
            for frame in 0..60 * 9 {
                let z = -2.5 + frame as f64 / 60.0 * 1.3;
                let input = OnFootInput { feet: DVec3::new(off, flight(z), z), pitch: 0.05, speed: 1.3, shoulder_side: 1.0, interior: true, ceiling_y: Some(ceiling), delta: 1.0 / 60.0, ..Default::default() };
                let pose = cam.update(&input, &mut Escalator);
                assert!(pose.body_visible, "{off} m off the middle at {z:.2}: the lens is in the head, boom {:.2}", pose.boom);
                assert!(pose.position.y <= ceiling - on_foot::CEILING_CLEARANCE_M + 1e-6);
                shortest = shortest.min(pose.boom);
                quickest = quickest.max(last.map_or(0.0, |b| b - pose.boom));
                last = Some(pose.boom);
            }
            assert!(shortest > 0.95, "{off} m off the middle: the boom falls to {shortest:.2} m");
            assert!(quickest < 0.35, "{off} m off the middle: the boom jumps by {quickest:.2} m");
        }
    }

    #[test]
    fn elevator_cab_enclosure_clamps_360_yaw_and_steep_pitch_strictly_inside_cab() {
        // Simulates the Embarcadero glass hoistway (~2.4 x 2.4 m outer shaft) containing
        // the moving 2.0 x 1.6 x 2.35 m passenger cab oriented along a diagonal Market St yaw.
        struct OuterShaftProbe {
            centre: DVec3,
            yaw: f64,
            half_shaft: f64,
        }
        impl CameraProbe for OuterShaftProbe {
            fn probe(&mut self, origin: DVec3, direction: DVec3, max_distance: f64, radius: Option<f64>) -> Option<ProbeHit> {
                let pad = radius.unwrap_or(0.0);
                let (s, c) = self.yaw.sin_cos();
                let d = origin - self.centre;
                let (ox, oz) = (-c * d.x + s * d.z, s * d.x + c * d.z);
                let (dx, dz) = (-c * direction.x + s * direction.z, s * direction.x + c * direction.z);
                let lim = self.half_shaft - pad;
                let mut best = f64::INFINITY;
                for (o, v) in [(ox, dx), (oz, dz)] {
                    if v > 1e-6 {
                        let t = (lim - o) / v;
                        if t >= 0.0 && t <= max_distance { best = best.min(t); }
                    } else if v < -1e-6 {
                        let t = (-lim - o) / v;
                        if t >= 0.0 && t <= max_distance { best = best.min(t); }
                    }
                }
                best.is_finite().then_some(ProbeHit { distance: best, soft: false })
            }
        }

        let cab_yaw = 0.78;
        let centre = DVec3::new(1986.7, -9.13, -1649.2);
        let car = crate::lift::CarState { centre, yaw: cab_yaw, doors: 0.0, speed: 0.0 };
        let enc = CameraEnclosure::lift_car(car);
        let (x_lim, z_back, z_front, y_min, y_max) = enc.inner_bounds();

        let mut cam = OnFootCamera::default();
        let mut probe = OuterShaftProbe { centre, yaw: cab_yaw, half_shaft: 1.22 };

        for yi in 0..24 {
            let yaw = cab_yaw + (yi as f64) * std::f64::consts::TAU / 24.0;
            // Level look across all 360 degrees: stays strictly inside cab & flicker-free 3rd-person.
            let level = OnFootInput {
                feet: centre + DVec3::Y * 0.02,
                yaw,
                pitch: 0.0,
                shoulder_side: 1.0,
                interior: true,
                ceiling_y: Some(centre.y + enc.height),
                enclosure: Some(enc),
                delta: 1.0 / 60.0,
                ..Default::default()
            };
            let mut pose = cam.update(&level, &mut probe);
            for _ in 0..20 {
                pose = cam.update(&level, &mut probe);
            }
            let lp = enc.to_local(pose.position);
            assert!(lp.x.abs() <= x_lim + 1e-6, "yaw {yi}: clipped side wall lx={:.3} > {x_lim:.3}", lp.x);
            assert!(lp.z >= z_back - 1e-6 && lp.z <= z_front + 1e-6, "yaw {yi}: clipped front/back wall lz={:.3} not in [{z_back:.3}, {z_front:.3}]", lp.z);
            assert!(lp.y >= y_min - 1e-6 && lp.y <= y_max + 1e-6, "yaw {yi}: clipped floor/ceiling ly={:.3} not in [{y_min:.3}, {y_max:.3}]", lp.y);
            assert_eq!(pose.swing, 0.0, "cab must never whip swing");
            assert_eq!(pose.rise, 0.0, "cab must never trigger upward anti-crush rise");
            assert_eq!(pose.whisker, 0.0, "cab must not jitter laterally with whisker");
            assert!(pose.body_visible, "level 360 look in 2.0x1.6m cab should keep 3rd-person body visible (boom={:.3})", pose.boom);

            // Steep pitch sweep (straight up to straight down): never clips floor, ceiling, or walls!
            for &pitch in &[WALK_PITCH_MIN, -0.6, 0.45, WALK_PITCH_MAX] {
                let pitched = OnFootInput { pitch, ..level };
                let p = cam.update(&pitched, &mut probe);
                let lp = enc.to_local(p.position);
                assert!(lp.x.abs() <= x_lim + 1e-6, "yaw {yi} pitch {pitch}: clipped side wall lx={:.3}", lp.x);
                assert!(lp.z >= z_back - 1e-6 && lp.z <= z_front + 1e-6, "yaw {yi} pitch {pitch}: clipped door/back lz={:.3}", lp.z);
                assert!(lp.y >= y_min - 1e-6 && lp.y <= y_max + 1e-6, "yaw {yi} pitch {pitch}: clipped cab ceiling/floor ly={:.3}", lp.y);
            }
        }
    }

    #[test]
    fn elevator_cab_tracks_vertical_acceleration_smoothly_and_transitions_doorway() {
        struct OpenProbe;
        impl CameraProbe for OpenProbe {
            fn probe(&mut self, _o: DVec3, _d: DVec3, _m: f64, _r: Option<f64>) -> Option<ProbeHit> {
                None
            }
        }
        let mut cam = OnFootCamera::default();
        let mut probe = OpenProbe;
        let dt = 1.0 / 60.0;
        let y0 = -14.39;
        let y1 = -3.85;
        let travel = crate::lift::Travel::new(y1 - y0, 1.8, 1.2);

        // 1. Standing in lobby outside elevator doorway: normal interior 3rd-person boom.
        let mut car = crate::lift::CarState { centre: DVec3::new(0.0, y0, 0.0), yaw: 0.0, doors: 1.0, speed: 0.0 };
        let lobby_feet = DVec3::new(0.0, y0, eo_landmarks::access::CAR_DEPTH_M * 0.5 + eo_landmarks::access::CAR_SILL_M);
        let mut pose = cam.update(
            &OnFootInput {
                feet: lobby_feet,
                yaw: 0.0,
                pitch: 0.0,
                shoulder_side: 1.0,
                interior: true,
                ceiling_y: Some(y0 + 3.80),
                enclosure: Some(CameraEnclosure::lift_car(car)),
                delta: dt,
                ..Default::default()
            },
            &mut probe,
        );
        assert!(pose.boom > 1.8, "lobby start should have full interior boom, got {:.2}", pose.boom);

        // 2. Step smoothly into the cab through the open doorway (doors = 1.0) -> boom pulls in smoothly.
        for k in 1..=84 {
            let t = k as f64 / 84.0;
            let feet = lobby_feet.lerp(DVec3::new(0.0, y0 + 0.02, 0.0), t);
            pose = cam.update(
                &OnFootInput {
                    feet,
                    yaw: 0.0,
                    pitch: 0.0,
                    shoulder_side: 1.0,
                    interior: true,
                    ceiling_y: Some(y0 + eo_landmarks::access::CAR_HEIGHT_M),
                    enclosure: Some(CameraEnclosure::lift_car(car)),
                    delta: dt,
                    ..Default::default()
                },
                &mut probe,
            );
        }

        // 3. Doors close and cab accelerates vertically across 10.54 m (BART -> Concourse).
        car.doors = 0.0;
        let total_steps = (travel.duration() / dt).ceil() as usize;
        let mut prev_eye_y = pose.position.y;
        let mut prev_feet_y = y0 + 0.02;
        for step in 1..=total_steps {
            let t = (step as f64 * dt).min(travel.duration());
            let y = y0 + travel.at(t);
            car.centre.y = y;
            car.speed = travel.speed(t);
            let enc = CameraEnclosure::lift_car(car);
            let feet = DVec3::new(0.0, y + 0.02, 0.0);
            pose = cam.update(
                &OnFootInput {
                    feet,
                    yaw: 0.0,
                    pitch: 0.0,
                    shoulder_side: 1.0,
                    interior: true,
                    ceiling_y: Some(y + enc.height),
                    enclosure: Some(enc),
                    delta: dt,
                    ..Default::default()
                },
                &mut probe,
            );
            let lp = enc.to_local(pose.position);
            let (x_lim, z_back, z_front, y_min, y_max) = enc.inner_bounds();
            assert!(lp.x.abs() <= x_lim + 1e-6 && lp.z >= z_back - 1e-6 && lp.z <= z_front + 1e-6 && lp.y >= y_min - 1e-6 && lp.y <= y_max + 1e-6, "step {step}: camera escaped moving cab: {lp:?}");
            // Moving-frame vertical tracking: pivot tracks feet.y + PIVOT_HEIGHT with negligible lag & zero snap.
            let pivot_err = ((pose.pivot.y - feet.y) - on_foot::PIVOT_HEIGHT).abs();
            assert!(pivot_err < 0.015, "step {step}: vertical pivot lag/snap err={pivot_err:.4} m");
            let eye_dy = (pose.position.y - prev_eye_y) - (feet.y - prev_feet_y);
            assert!(eye_dy.abs() < 0.05, "step {step}: jerky relative vertical eye jump {eye_dy:.4} m");
            prev_eye_y = pose.position.y;
            prev_feet_y = feet.y;
        }

        // 4. Doors open and player steps out onto Concourse -> boom expands smoothly without snap.
        car.doors = 1.0;
        let exit_target = DVec3::new(0.0, y1, eo_landmarks::access::CAR_DEPTH_M * 0.5 + eo_landmarks::access::CAR_SILL_M);
        let cab_boom = pose.boom;
        for k in 1..=90 {
            let t = (k as f64 / 72.0).clamp(0.0, 1.0);
            let feet = DVec3::new(0.0, y1 + 0.02, 0.0).lerp(exit_target, t);
            let next = cam.update(
                &OnFootInput {
                    feet,
                    yaw: 0.0,
                    pitch: 0.0,
                    shoulder_side: 1.0,
                    interior: true,
                    ceiling_y: Some(y1 + 4.0),
                    enclosure: (k <= 72).then(|| CameraEnclosure::lift_car(car)),
                    delta: dt,
                    ..Default::default()
                },
                &mut probe,
            );
            assert!((next.boom - pose.boom).abs() < 0.15, "exit step {k}: sudden boom jump {:.3} -> {:.3}", pose.boom, next.boom);
            pose = next;
        }
        assert!(pose.boom > cab_boom + 0.5, "camera should smoothly expand back toward interior boom after exit (from {cab_boom:.2} to {:.2})", pose.boom);
    }

    /// `DriveCamera::pose` as it was before `pose_at` and `pose_feel` (copied verbatim from
    /// origin/main 1f224e743): the `--camera-feel`-off camera must stay this, bit for bit.
    fn legacy_pose(dc: &DriveCamera, datum: DVec3, yaw: f64, speed: f64, vehicle: Option<&DriveCameraVehicle>, aspect: f64) -> DrivePose {
        use drive as d;
        let (height_offset, frame_angle) = vehicle.map(|v| vehicle_camera_sizing(v.height_m)).unwrap_or((0.0, d::FRAME_ANGLE));
        let pitch = clamp(dc.pitch, d::PITCH_MIN, d::PITCH_MAX);
        let orbit = yaw + dc.orbit_yaw;
        let pivot = DVec3::new(datum.x, datum.y + 1.2, datum.z);
        let lift = clamp(frame_angle, 0.0, d::FRAME_ANGLE) * clamp(dc.lift_scale, 0.0, 1.0);
        let sky_lift = (-0.12 - pitch).max(0.0) * 0.85;
        let pose_at = |distance: f64| {
            let horizontal = pitch.cos() * distance;
            let position = DVec3::new(
                datum.x - orbit.sin() * horizontal,
                (datum.y + d::height() + pitch.sin() * d::distance() * 0.6 + height_offset.max(0.0)).max(datum.y + 0.55),
                datum.z - orbit.cos() * horizontal,
            );
            (position, lifted_aim(position, pivot, lift + sky_lift))
        };
        let framing = vehicle.and_then(|v| fit_vehicle_camera_distance(d::distance(), v, aspect, d::REST_FOV, &pose_at));
        let (position, look_dir) = pose_at(framing.unwrap_or(d::distance()));
        let fov = d::REST_FOV + (d::FAST_FOV - d::REST_FOV) * clamp(speed.abs() / d::FAST_FOV_AT_MPS, 0.0, 1.0);
        DrivePose { pivot, position, look_dir, fov_deg: fov, framing_distance: framing }
    }

    fn sedan_at(datum: DVec3, yaw: f64) -> DriveCameraVehicle {
        DriveCameraVehicle { length_m: 4.85, width_m: 1.84, height_m: 1.45, datum, rotation: glam::DQuat::from_rotation_y(yaw) }
    }

    fn bits(p: &DrivePose) -> [u64; 11] {
        [
            p.pivot.x, p.pivot.y, p.pivot.z, p.position.x, p.position.y, p.position.z, p.look_dir.x, p.look_dir.y, p.look_dir.z, p.fov_deg,
            p.framing_distance.unwrap_or(f64::NAN),
        ]
        .map(f64::to_bits)
    }

    /// The camera with `--camera-feel` off is the port's `driveCameraPose`, bit for bit, over
    /// headings, speeds, look offsets, pull-ins and vehicles of every height.
    #[test]
    fn walking_head_recovers_quietly_and_sway_tracks_pace() {
        let peak = |speed, hz| {
            let mut head = HeadBob::default();
            let mut high = 0.0_f64;
            for _ in 0..hz * 4 {
                let (up, side) = head.step(speed, 0., 1. / hz as f64);
                high = high.max(up.abs()).max(side.abs());
            }
            for _ in 0..hz { head.step(0., 0., 1. / hz as f64); }
            let (up, side) = head.step(0., 0., 1. / hz as f64);
            assert!(up.hypot(side) < 0.00005);
            high
        };
        assert_eq!(peak(0., 60), 0.);
        for hz in [30, 60, 120] {
            assert!(peak(0.3, hz) < 0.001);
            assert!(peak(1.5, hz) > 0.009);
        }
    }

    #[test]
    fn the_view_blend_starts_at_its_view_and_moves_without_a_cut() {
        let mut state = None;
        assert_eq!(view_blend(&mut state, false, 1.0 / 60.0), 0.0, "the first frame is at its view");
        let mut last = 0.0;
        for _ in 0..40 {
            let at = view_blend(&mut state, true, 1.0 / 60.0);
            assert!(at >= last && at - last < 0.06, "a jump: {last} to {at}");
            last = at;
        }
        assert_eq!(last, 1.0);
        assert_eq!(view_blend(&mut state, false, 0.0), 1.0, "no time, no move");
        assert_eq!(view_blend(&mut None, true, 0.0), 1.0);
    }

    #[test]
    fn camera_feel_off_drive_pose_is_the_legacy_pose_bit_for_bit() {
        let mut n = 0;
        for &(pitch, orbit, lift) in &[(drive::default_pitch(), 0.0, 1.0), (drive::PITCH_MIN, 0.7, 0.4), (drive::PITCH_MAX, -2.9, 0.0), (-0.3, 3.1, 0.93)] {
            let dc = DriveCamera { orbit_yaw: orbit, pitch, lift_scale: lift, ..DriveCamera::default() };
            for k in 0..24 {
                let yaw = -3.2 + k as f64 * 0.29;
                let datum = DVec3::new(1987.25 * (k as f64 * 0.37).sin(), -9.13 + k as f64 * 3.7, -1649.5 + k as f64 * 11.0);
                for &speed in &[0.0, -6.0, 7.5, 28.0, 61.0] {
                    for height in [None, Some(1.45), Some(2.4), Some(3.3)] {
                        let v = height.map(|h| DriveCameraVehicle { height_m: h, length_m: 4.0 + h, ..sedan_at(datum, yaw) });
                        let want = legacy_pose(&dc, datum, yaw, speed, v.as_ref(), 16.0 / 9.0);
                        let got = dc.pose(datum, yaw, speed, v.as_ref(), 16.0 / 9.0);
                        assert_eq!(bits(&got), bits(&want), "yaw {yaw} speed {speed} height {height:?} pitch {pitch}");
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 4 * 24 * 5 * 4);
    }

    /// The boom's heading (from the vehicle to the lens, as seen from above).
    fn boom_heading(datum: DVec3, eye: DVec3) -> f64 {
        (datum.x - eye.x).atan2(datum.z - eye.z)
    }

    /// (`--camera-feel`) A 90 degree turn of a car at rest in one frame: the boom keeps its old
    /// heading at first (lag), turns most of the way within half a second, settles to 2 % (1.8
    /// degrees) within 1.25 s and to 0.1 degree within 2.5 s, and never swings past the car's new
    /// heading by more than 0.05 degree. The lens and its aim end where the plain pose puts them.
    #[test]
    fn camera_feel_heading_lag_trails_a_90_degree_turn_then_settles() {
        let dc = DriveCamera::default();
        let mut feel = feel::DriveFeel::default();
        let datum = DVec3::new(12.0, 3.0, -40.0);
        let dt = 1.0 / 60.0;
        let first = dc.pose_feel(&mut feel, datum, 0.0, 0.0, Some(&sedan_at(datum, 0.0)), 16.0 / 9.0, dt);
        assert_eq!(bits(&first), bits(&dc.pose(datum, 0.0, 0.0, Some(&sedan_at(datum, 0.0)), 16.0 / 9.0)), "the first frame (and at rest) is the plain pose");
        let turn = std::f64::consts::FRAC_PI_2;
        let v = sedan_at(datum, turn);
        let (mut peak, mut settled_2pct, mut settled_fine) = (f64::MIN, None, None);
        let mut at = Vec::new();
        let mut last = first;
        for f in 1..=240 {
            let t = f as f64 * dt;
            let p = dc.pose_feel(&mut feel, datum, turn, 0.0, Some(&v), 16.0 / 9.0, dt);
            let h = boom_heading(datum, p.position);
            peak = peak.max(h);
            let err = (turn - h).abs();
            if err > 0.02 * turn {
                settled_2pct = None;
            } else if settled_2pct.is_none() {
                settled_2pct = Some(t);
            }
            if err > 0.1f64.to_radians() {
                settled_fine = None;
            } else if settled_fine.is_none() {
                settled_fine = Some(t);
            }
            at.push((t, h));
            last = p;
        }
        let deg = |r: f64| r.to_degrees();
        let h_at = |t: f64| at.iter().find(|(s, _)| (s - t).abs() < 1e-9).map(|&(_, h)| h).unwrap();
        eprintln!("90 deg turn: boom at 1/60 s {:.2} deg, 0.25 s {:.1}, 0.5 s {:.1}, 1 s {:.2}; 2 % at {settled_2pct:?} s, 0.1 deg at {settled_fine:?} s, peak {:.3}", deg(h_at(dt)), deg(h_at(0.25)), deg(h_at(0.5)), deg(h_at(1.0)), deg(peak));
        assert!(deg(h_at(dt)) < 2.0, "lags at first: {:.2} deg after one frame", deg(h_at(dt)));
        assert!(deg(h_at(0.25)) < 60.0, "still trailing at 0.25 s: {:.1} deg", deg(h_at(0.25)));
        assert!(deg(h_at(0.5)) > 45.0, "most of the way at 0.5 s: {:.1} deg", deg(h_at(0.5)));
        assert!(settled_2pct.is_some_and(|t| t <= 1.25), "2 % settle at {settled_2pct:?} s");
        assert!(settled_fine.is_some_and(|t| t <= 2.5), "0.1 degree settle at {settled_fine:?} s");
        assert!(deg(peak - turn) < 0.05, "overshoot {:.3} deg", deg(peak - turn));
        let plain = dc.pose(datum, turn, 0.0, Some(&v), 16.0 / 9.0);
        assert!(last.position.distance(plain.position) < 1e-3, "settles on the plain lens: {:?} vs {:?}", last.position, plain.position);
        assert!(last.look_dir.angle_between(plain.look_dir) < 1e-3);
    }

    /// (`--camera-feel`) The aim leads ahead of the vehicle by speed (none at rest or in reverse,
    /// growing to `TARGET_AHEAD` at `FAST_FOV_AT_MPS`) and turns into a turn.
    #[test]
    fn camera_feel_lead_grows_with_speed_and_is_zero_at_rest() {
        assert_eq!(feel::lead(0.0, 0.4), feel::Lead::default(), "none at rest, even turning");
        assert_eq!(feel::lead(-8.0, 0.4), feel::Lead::default(), "none in reverse");
        let mut last = 0.0;
        for s in [2.0, 5.0, 10.0, 20.0, 28.0] {
            let l = feel::lead(s, 0.0);
            assert!(l.ahead > last, "{s} m/s: {} m", l.ahead);
            assert_eq!(l.turn, 0.0);
            last = l.ahead;
        }
        assert_eq!(feel::lead(40.0, 0.0).ahead, drive::TARGET_AHEAD, "held at TARGET_AHEAD past the fast-lens speed");
        let left = feel::lead(15.0, 0.4);
        assert!(left.turn > 0.0 && feel::lead(15.0, -0.4).turn == -left.turn, "into the turn: {left:?}");
        assert!((left.turn - 0.4 / 15.0 * drive::LOOK_AHEAD / 2.0).abs() < 1e-12, "the chord {} m ahead", drive::LOOK_AHEAD);

        // on the pose: the look tilts toward the road ahead by more as the speed grows, and the
        // first frame at rest aims exactly where the plain pose does
        let dc = DriveCamera::default();
        let datum = DVec3::new(-3.0, 1.0, 7.0);
        let v = sedan_at(datum, 0.4);
        let plain = dc.pose(datum, 0.4, 0.0, Some(&v), 16.0 / 9.0);
        let mut last_angle = -1.0;
        for s in [0.0, 5.0, 12.0, 28.0] {
            let p = dc.pose_feel(&mut feel::DriveFeel::default(), datum, 0.4, s, Some(&v), 16.0 / 9.0, 1.0 / 60.0);
            let angle = p.look_dir.angle_between(plain.look_dir);
            if s == 0.0 {
                assert_eq!(angle, 0.0);
            } else {
                assert!(angle > last_angle + 1e-4 && p.look_dir.y > plain.look_dir.y, "{s} m/s: {angle} rad");
            }
            last_angle = angle;
        }
    }

    /// (`breathe`) A launch at 4 m/s^2, a steady stretch, a stop at 8 m/s^2, rest, then a bend:
    /// the boom grows under power and shortens under the brakes, the view widens with speed,
    /// the turn follows a quarter second behind, nothing moves at rest, and 30 and 120 frames a
    /// second see the same.
    #[test]
    fn the_chase_camera_breathes_with_the_car() {
        // (time, along, speed, yaw)
        let path = |t: f64| -> (f64, f64, f64) {
            let (launch, cruise, brake) = (7.0, 3.0, 3.5);
            if t < launch {
                (2.0 * t * t, 4.0 * t, 0.0)
            } else if t < launch + cruise {
                (98.0 + 28.0 * (t - launch), 28.0, 0.0)
            } else if t < launch + cruise + brake {
                let b = t - launch - cruise;
                (182.0 + 28.0 * b - 4.0 * b * b, 28.0 - 8.0 * b, 0.0)
            } else if t < 17.0 {
                (231.0, 0.0, 0.0)
            } else {
                (231.0, 0.0, 0.5 * (t - 17.0))
            }
        };
        let dc = DriveCamera::default();
        let run = |fps: f64| -> Vec<(f64, f64, f64, f64)> {
            let mut feel = feel::DriveFeel { breathe: true, ..Default::default() };
            let mut plain = feel::DriveFeel::default(); // the same camera without the breathing
            (0..=(20.0 * fps) as usize)
                .map(|f| {
                    let t = f as f64 / fps;
                    let (along, speed, yaw) = path(t);
                    let datum = DVec3::new(0.0, 0.0, along);
                    let v = sedan_at(datum, yaw);
                    let p = dc.pose_feel(&mut feel, datum, yaw, speed, Some(&v), 16.0 / 9.0, 1.0 / fps);
                    let q = dc.pose_feel(&mut plain, datum, yaw, speed, Some(&v), 16.0 / 9.0, 1.0 / fps);
                    let far = |e: DVec3| DVec3::new(e.x - datum.x, 0.0, e.z - datum.z).length();
                    (far(p.position) / far(q.position), p.fov_deg, (yaw - feel.heading()) / 0.5, p.position.z)
                })
                .collect()
        };
        let (a, b) = (run(30.0), run(120.0));
        let at = |t: f64| b[(t * 120.0) as usize];
        let (launch, cruise, braking, rest, bend) = (at(3.0), at(9.9), at(11.5), at(16.5), at(19.5));
        assert!((1.08..=1.13).contains(&launch.0), "launch {}", launch.0);
        assert!((cruise.0 - 1.0).abs() < 0.01 && (3.0..=6.0).contains(&(cruise.1 - at(0.0).1)), "cruise {} {}", cruise.0, cruise.1);
        assert!((0.86..=0.93).contains(&braking.0), "braking {}", braking.0);
        assert!((rest.0 - 1.0).abs() < 2e-3 && (at(16.0).3 - rest.3).abs() < 2e-3, "still at rest {} {}", at(16.0).3, rest.3);
        assert!((0.2..=0.3).contains(&bend.2), "the turn follows {} s behind", bend.2);
        for k in 0..a.len() {
            assert!((a[k].0 - b[4 * k].0).abs() < 0.01 && (a[k].3 - b[4 * k].3).abs() < 0.05, "30 and 120 at {k}: {:?} {:?}", a[k], b[4 * k]);
        }
    }

    /// The drive camera's springs land on the same lens at the same moment whatever the frame
    /// rate: a car swinging through 90 degrees in 0.3 s while it accelerates, then along a steady
    /// curve over a wavy road, drawn at 30, 60 and 144 fps, sampled every 1/6 s (a whole number
    /// of frames at each).
    #[test]
    fn camera_feel_drive_camera_is_frame_rate_independent() {
        let path = |t: f64| -> (DVec3, f64, f64) {
            // 4 m/s, then from 0.5 s 3 m/s^2 up to 22 m/s; the heading swings 90 degrees between
            // 0.5 s and 0.8 s (smoothstep), then turns at 0.35 rad/s
            let speed = (4.0 + 3.0 * (t - 0.5).max(0.0)).min(22.0);
            let dist = 4.0 * t + 1.5 * (t - 0.5).max(0.0).powi(2);
            let s = ((t - 0.5) / 0.3).clamp(0.0, 1.0);
            let yaw = std::f64::consts::FRAC_PI_2 * s * s * (3.0 - 2.0 * s) + 0.35 * (t - 0.8).max(0.0);
            (DVec3::new(3.0 * (0.4 * t).sin() + 0.5 * t * t, 0.2 * (2.0 * t).sin(), dist), yaw, speed)
        };
        let dc = DriveCamera::default();
        let run = |fps: f64| -> Vec<(DVec3, DVec3)> {
            let mut feel = feel::DriveFeel::default();
            let frames = (4.0 * fps).round() as usize;
            let per_sample = (fps / 6.0).round() as usize;
            let mut out = Vec::new();
            for f in 0..=frames {
                let t = f as f64 / fps;
                let (datum, yaw, speed) = path(t);
                let p = dc.pose_feel(&mut feel, datum, yaw, speed, Some(&sedan_at(datum, yaw)), 16.0 / 9.0, 1.0 / fps);
                if f % per_sample == 0 {
                    out.push((p.position, p.look_dir));
                }
            }
            out
        };
        let (a, b, c) = (run(30.0), run(60.0), run(144.0));
        assert_eq!((a.len(), b.len(), c.len()), (25, 25, 25));
        let (mut worst_m, mut worst_deg) = (0.0f64, 0.0f64);
        for i in 0..a.len() {
            for (other, fps) in [(&a, 30), (&c, 144)] {
                let d = other[i].0.distance(b[i].0);
                let ang = other[i].1.angle_between(b[i].1).to_degrees();
                worst_m = worst_m.max(d);
                worst_deg = worst_deg.max(ang);
                assert!(d < 0.03 && ang < 0.3, "sample {i} ({} s) at {fps} fps: lens {d:.4} m, aim {ang:.3} deg from 60 fps", i as f64 / 6.0);
            }
        }
        eprintln!("30/144 fps vs 60 fps over 4 s: lens within {worst_m:.4} m, aim within {worst_deg:.4} deg");
        // and it is not trivially still: the springs moved the lens off the plain pose mid-turn
        let (datum, yaw, speed) = path(1.0);
        let plain = dc.pose(datum, yaw, speed, Some(&sedan_at(datum, yaw)), 16.0 / 9.0);
        assert!(b[6].0.distance(plain.position) > 0.5, "at 1 s the lens trails the plain one: {:.3} m", b[6].0.distance(plain.position));
    }

    /// (`--camera-feel`) The boom's anchor keeps up with a steady speed (no gap), trails a little
    /// while the car accelerates, and when the car stops dead runs on toward it (at most
    /// `MAX_TRAIL_M`), then settles back.
    #[test]
    fn camera_feel_anchor_keeps_up_at_speed_and_runs_on_at_a_dead_stop() {
        let dc = DriveCamera::default();
        let mut feel = feel::DriveFeel::default();
        let dt = 1.0 / 60.0;
        let yaw: f64 = 0.3;
        let fwd = DVec3::new(yaw.sin(), 0.0, yaw.cos());
        let mut datum = DVec3::new(5.0, 0.0, 5.0);
        let gap = |feel: &mut feel::DriveFeel, datum: DVec3, speed: f64| {
            let p = dc.pose_feel(feel, datum, yaw, speed, Some(&sedan_at(datum, yaw)), 16.0 / 9.0, dt);
            let plain = dc.pose_at(datum, yaw, Some(p.pivot + fwd * feel::lead(speed, 0.0).ahead), speed, Some(&sedan_at(datum, yaw)), 16.0 / 9.0).0;
            (p.position - plain.position).dot(fwd)
        };
        // 15 m/s steady from the first frame: no gap at all
        for _ in 0..120 {
            datum += fwd * 15.0 * dt;
            let g = gap(&mut feel, datum, 15.0);
            assert!(g.abs() < 1e-9, "steady speed leaves a gap of {g} m");
        }
        // 4 m/s^2 for 2 s: it trails by about a / omega^2
        let mut speed = 15.0;
        let mut trail = 0.0;
        for _ in 0..120 {
            speed += 4.0 * dt;
            datum += fwd * speed * dt;
            trail = gap(&mut feel, datum, speed);
        }
        let want = -4.0 / feel::ANCHOR_OMEGA.powi(2);
        assert!((trail - want).abs() < 0.01, "accelerating trail {trail:.4} m, a/omega^2 = {want:.4}");
        // a dead stop in one frame: the lens runs on toward the car, held at the leash, then back
        let (mut most, mut back_at) = (0.0f64, None);
        for f in 1..=120 {
            let g = gap(&mut feel, datum, 0.0);
            most = most.max(g);
            if back_at.is_none() && f > 5 && g.abs() < 0.01 {
                back_at = Some(f as f64 * dt);
            }
            assert!(g > -1e-9, "frame {f}: settles back without crossing behind ({g} m)");
        }
        assert!((most - feel::MAX_TRAIL_M).abs() < 1e-9, "runs on {most:.3} m, held at {} m", feel::MAX_TRAIL_M);
        assert!(back_at.is_some_and(|t| t < 1.2), "back within 1 cm at {back_at:?} s");
    }

    /// The exact spring step equals a fine integration of its equation, and splitting a time into
    /// frames does not change where it lands for a steadily moving target.
    #[test]
    fn camera_feel_critically_damped_step_is_exact() {
        for follow in [false, true] {
            let (omega, total) = (6.0, 0.7);
            let (t0, u) = (2.0, -3.0);
            let (mut x, mut v) = (5.0f64, 1.5f64);
            let n = 70_000;
            let h = total / n as f64;
            let k = if follow { 1.0 } else { 0.0 };
            for i in 0..n {
                let target = t0 + u * (i as f64 * h);
                let a = omega * omega * (target - x) + 2.0 * omega * (k * u - v);
                v += a * h;
                x += v * h;
            }
            let (ex, ev) = feel::critically_damped(5.0, 1.5, t0, t0 + u * total, omega, total, follow);
            assert!((ex - x).abs() < 1e-3 && (ev - v).abs() < 1e-3, "follow {follow}: exact ({ex}, {ev}) vs integrated ({x}, {v})");
            let (mut sx, mut sv) = (5.0, 1.5);
            for i in 0..7 {
                let a = t0 + u * (i as f64 * 0.1);
                (sx, sv) = feel::critically_damped(sx, sv, a, a + u * 0.1, omega, 0.1, follow);
            }
            assert!((sx - ex).abs() < 1e-12 && (sv - ev).abs() < 1e-12, "follow {follow}: split ({sx}, {sv}) vs whole ({ex}, {ev})");
        }
    }

    /// (`--camera-feel`) Trauma shake: an impact's trauma shakes the view, falls linearly to zero in
    /// 1 / `TRAUMA_DECAY_PER_S` s (any split of the time alike) and leaves no offset after; the
    /// shake is trauma^2 (half the trauma, a quarter of the turn); `--no-camera-shake` turns it off.
    #[test]
    fn camera_feel_trauma_shake_decays_to_zero() {
        let mut s = feel::Shake::default();
        assert!(s.offset(0.0, 3.21).is_zero(), "no trauma, no shake");
        s.add(0.8);
        s.add(0.5);
        assert_eq!(s.trauma(), 1.0, "held at 1");
        let mut split = s;
        for _ in 0..6 {
            split.decay(0.1);
        }
        let mut whole = s;
        whole.decay(0.6);
        assert!((split.trauma() - whole.trauma()).abs() < 1e-12 && (whole.trauma() - 0.25).abs() < 1e-12);
        // the largest roll it reaches in the first 0.1 s, then the same moments at half the trauma
        let peak = |sh: &feel::Shake| (0..100).map(|i| sh.offset(0.0, i as f64 * 1e-3).roll.abs()).fold(0.0f64, f64::max);
        let full = peak(&s);
        assert!(full > 0.2 * feel::MAX_ROLL_RAD && full <= feel::MAX_ROLL_RAD, "full trauma rolls up to {full} rad");
        let mut half = feel::Shake::default();
        half.add(0.5);
        assert!((peak(&half) - 0.25 * full).abs() < 1e-12, "shake = trauma^2");
        assert!(!s.offset(0.79, 0.79).is_zero(), "still shaking just before 0.8 s");
        for since in [0.8, 0.81, 2.0] {
            assert!(s.offset(since, since).is_zero(), "gone at {since} s");
        }
        whole.decay(0.2);
        assert_eq!(whole.trauma(), 0.0);
        assert!(whole.offset(0.0, 1.0).is_zero());
        let (fwd, roll) = whole.offset(0.0, 1.0).apply(DVec3::new(0.3, -0.1, 0.9).normalize(), 0.0);
        assert_eq!((fwd, roll), (DVec3::new(0.3, -0.1, 0.9).normalize(), 0.0), "a zero shake leaves the view bit for bit");
        // the switches
        assert!(!feel::FeelSwitches::default().shaking(), "off unless --camera-feel");
        assert!(feel::FeelSwitches { on: true, no_shake: false }.shaking());
        assert!(!feel::FeelSwitches { on: true, no_shake: true }.shaking(), "--no-camera-shake");
    }

    /// The trauma sources' scales: a 1 m drop on foot is free and 6.1 m full; a crash's trauma
    /// grows with the speed lost past the tyres' 2 g and is full at 40 km/h; a wheel struck is a
    /// quarter at most, nothing below its free speed, and faster at speed and on a taller step.
    #[test]
    fn camera_feel_trauma_sources_scale() {
        let g = crate::tuning::GRAVITY_MPS2;
        let drop = |h: f64| (2.0 * g * h).sqrt();
        assert_eq!(feel::landing_trauma(drop(0.99)), 0.0);
        assert!((feel::landing_trauma(drop(6.1)) - 1.0).abs() < 1e-9 && feel::landing_trauma(drop(20.0)) == 1.0);
        let dt = 1.0 / 60.0;
        let v = DVec3::new(0.0, 0.0, 15.0);
        assert_eq!(feel::impact_trauma(v, v - DVec3::new(0.0, 0.0, 2.0 * g * dt * 0.99), dt), 0.0, "tyre braking is free");
        let (a, b) = (feel::impact_trauma(v, v * 0.7, dt), feel::impact_trauma(v, v * 0.3, dt));
        assert!(0.0 < a && a < b && b <= 1.0, "{a} < {b}");
        assert_eq!(feel::impact_trauma(v, DVec3::ZERO - v, dt), 1.0);
        let r = 0.33;
        let (slow, fast) = (feel::wheel_strike_speed(0.15, r, 3.0, dt), feel::wheel_strike_speed(0.15, r, 9.0, dt));
        assert!(slow < fast && feel::wheel_strike_speed(0.05, r, 9.0, dt) < fast);
        assert_eq!(feel::wheel_strike_speed(0.0, r, 9.0, dt), 0.0);
        assert_eq!(feel::kerb_trauma(feel::WHEEL_FREE_MPS * 0.99), 0.0);
        assert!(feel::kerb_trauma(fast) > 0.0 && feel::kerb_trauma(100.0) == feel::JOLT_SHARE);
    }

    /// The shake's noise is smooth (no jump between nearby moments), stays in -1..1, and its
    /// streams differ.
    #[test]
    fn camera_feel_noise_is_smooth_and_bounded() {
        let mut prev = feel::noise(0.0, 1);
        let mut max_step = 0.0f64;
        let mut same = 0;
        for i in 1..20_000 {
            let x = i as f64 * 1e-3;
            let n = feel::noise(x, 1);
            assert!((-1.0..=1.0).contains(&n), "{x}: {n}");
            max_step = max_step.max((n - prev).abs());
            prev = n;
            same += usize::from((feel::noise(x, 2) - n).abs() < 1e-9);
        }
        assert!(max_step < 0.01, "a 1 ms step moves the noise at most {max_step}");
        assert!(same < 100, "streams 1 and 2 match at {same} points");
    }

    /// The shake's turn: yaw about the world's up, pitch up about the view's right, roll added.
    #[test]
    fn camera_feel_shake_offset_turns_the_view() {
        let f = DVec3::Z;
        let (yawed, _) = feel::ShakeOffset { yaw: 0.1, ..Default::default() }.apply(f, 0.0);
        assert!((yawed - DVec3::new(0.1f64.sin(), 0.0, 0.1f64.cos())).length() < 1e-12, "{yawed}");
        let (pitched, _) = feel::ShakeOffset { pitch: 0.1, ..Default::default() }.apply(f, 0.0);
        assert!((pitched - DVec3::new(0.0, 0.1f64.sin(), 0.1f64.cos())).length() < 1e-12, "{pitched}");
        let (same, rolled) = feel::ShakeOffset { roll: 0.05, ..Default::default() }.apply(f, 0.02);
        assert_eq!(same, f);
        assert!((rolled - 0.07).abs() < 1e-15);
    }

    #[test]
    fn handover_never_clips_through_hard_wall() {
        let mut cam = OnFootCamera::default();
        let mut wall = FlatGround { y: 0.0, wall_z: Some(-0.75) };
        cam.seed(DVec3::ZERO, 3.5);
        let pose = cam.update(
            &OnFootInput {
                feet: DVec3::ZERO,
                yaw: 0.0,
                pitch: 0.0,
                shoulder_side: 1.0,
                interior: true,
                delta: 1.0 / 60.0,
                ..Default::default()
            },
            &mut wall,
        );
        assert!(
            pose.position.z > -0.75 + on_foot::CLEARANCE - 0.02,
            "seeded handover clipped past hard wall at z=-0.75: pos.z={:.3}",
            pose.position.z
        );
    }
}
