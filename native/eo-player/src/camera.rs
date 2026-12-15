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
//! (drive-camera-obstruction.js); the swept near-plane box is a ray here.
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
    pub const CLOSE_WALK_M: f64 = 2.15;
    pub const CLOSE_RUN_M: f64 = 3.05;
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
        // Move the pivot a little into the turn before probing walls. Mouse look still
        // controls the view direction immediately. A hard cut never carries the old turn.
        let close = if self.close_follow { (1.0 - interior) * (1.0 - enc_blend) * (1.0 - self.aim) * (1.0 - cover) } else { 0.0 };
        if close > 0.0 && !teleported && dt > 0.0 {
            let turn = wrap_angle(yaw - self.last_yaw.unwrap_or(yaw)) / dt;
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
        let shoulder = (base_shoulder + self.aim * c::AIM_SHOULDER + side_sign * self.turn_shift * close) * shoulder_side.abs();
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
        if let Some(enc) = active_enc {
            pivot = enc.clamp_pivot(pivot);
        }
        let rest = clamp(i.pitch + base_rest_elev * (1.0 - self.aim), c::ELEVATION_MIN, c::ELEVATION_MAX);
        let walk_distance = base_walk_dist + (c::COVER_DISTANCE.min(base_walk_dist) - base_walk_dist) * cover;
        let free_distance = walk_distance + (base_run_dist - walk_distance) * self.run + c::SPRINT_DISTANCE_ADD * sprint * (1.0 - 0.5 * interior) * (1.0 - enc_blend);
        let desired = free_distance + (c::AIM_DISTANCE - free_distance) * self.aim;
        let max_eye_y = i.ceiling_y.map(|ceil| ceil - c::CEILING_CLEARANCE_M);
        let min_dist = if active_enc.is_some() { c::CAB_MIN_DISTANCE } else { c::MIN_DISTANCE };
        let arm_for = |angle: f64, swing: f64| DVec3::new(-(yaw + swing).sin() * angle.cos(), angle.sin(), -(yaw + swing).cos() * angle.cos());
        let mut reach = |arm: DVec3| -> Reach {
            let mut r = Reach { allowed: desired, blocked: false, soft_blocked: false, hard_blocked: false };
            if let Some(enc) = active_enc {
                if let Some(t_enc) = enc.ray_limit(pivot, arm, r.allowed) {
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
                    let t_ceil = ((ceil_cap - pivot.y) / arm.y).max(min_dist);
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
                let origin = DVec3::new(pivot.x + rail_x * lat, pivot.y + vert, pivot.z + rail_z * lat);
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
                r.blocked = true;
                r.hard_blocked = true;
            }
            if let Some(s) = probe.probe(pivot, arm, desired + c::CLEARANCE, Some(c::SWEEP_RADIUS)) {
                if s.distance.is_finite() && s.distance < desired + c::CLEARANCE && !s.soft {
                    r.allowed = r.allowed.min(min_dist.max(s.distance + c::SWEEP_RADIUS - c::CLEARANCE));
                    r.blocked = true;
                    r.hard_blocked = true;
                }
            }
            r
        };
        let mut best = reach(arm_for(rest, 0.0));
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
        if best.blocked && best.allowed < desired * c::RISE_TARGET && !aiming_against_car && !looking_up && allow_rise {
            let at_eye = best.allowed;
            let gain_needed = if at_eye >= c::BODY_REVEAL_DISTANCE { c::RISE_MIN_GAIN_M } else { 0.0 };
            for step in c::RISE_STEPS {
                let angle = clamp(rest + step, c::ELEVATION_MIN, c::ELEVATION_MAX);
                let lifted = reach(arm_for(angle, 0.0));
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
                        let trial = reach(arm_for(angle, offset));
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
                        let trial = reach(arm_for(rest, offset));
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
        let r = if self.rise == rise && self.swing == swing { best } else { reach(back) };
        let (allowed, blocked, soft_blocked) = (r.allowed, r.blocked, r.soft_blocked);
        let handover = (self.handover - dt).max(0.0);
        self.handover = handover;
        let recover_rate = c::RECOVER_RATE + (c::INTERIOR_RECOVER_RATE - c::RECOVER_RATE) * interior;
        let boom = match self.boom {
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
        self.boom = Some(boom);
        let mut position = pivot + back * boom;
        let mut target = pivot - back * 8.0;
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
}

impl Default for DriveCamera {
    fn default() -> Self {
        Self { orbit_yaw: 0.0, pitch: drive::default_pitch(), idle_sec: drive::RECENTRE_DELAY_SEC, look_behind: false, lift_scale: 1.0 } // default_pitch()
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

    /// `applyDriveLook`.
    pub fn apply_look(&mut self, look_yaw: f64, look_pitch: f64) {
        if look_yaw == 0.0 && look_pitch == 0.0 {
            return;
        }
        self.orbit_yaw = wrap_angle(self.orbit_yaw + look_yaw);
        self.pitch = clamp(self.pitch + look_pitch, drive::PITCH_MIN, drive::PITCH_MAX);
        self.idle_sec = 0.0;
    }

    /// `updateDriveCamera`.
    pub fn update(&mut self, delta: f64, look_behind: bool) {
        let step = delta.max(0.0);
        self.look_behind = look_behind;
        let damp_r = |cur: f64, tgt: f64, resp: f64| cur + (tgt - cur) * (1.0 - (-resp * step).exp());
        if look_behind {
            let s = if self.orbit_yaw == 0.0 { 1.0 } else { self.orbit_yaw.signum() };
            self.orbit_yaw = wrap_angle(damp_r(self.orbit_yaw, std::f64::consts::PI * s, drive::LOOK_BEHIND_RESPONSIVENESS));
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
        use drive as d;
        let (height_offset, frame_angle) = vehicle.map(|v| vehicle_camera_sizing(v.height_m)).unwrap_or((0.0, d::FRAME_ANGLE));
        let pitch = clamp(self.pitch, d::PITCH_MIN, d::PITCH_MAX);
        let orbit = yaw + self.orbit_yaw;
        let pivot = DVec3::new(datum.x, datum.y + 1.2, datum.z);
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
            (position, lifted_aim(position, pivot, lift + sky_lift))
        };
        let framing = vehicle.and_then(|v| fit_vehicle_camera_distance(d::distance(), v, aspect, d::REST_FOV, &pose_at)); // distance()
        let (position, look_dir) = pose_at(framing.unwrap_or(d::distance()));
        let fov = d::REST_FOV + (d::FAST_FOV - d::REST_FOV) * clamp(speed.abs() / d::FAST_FOV_AT_MPS, 0.0, 1.0);
        DrivePose { pivot, position, look_dir, fov_deg: fov, framing_distance: framing }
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
mod tests {
    use super::*;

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
            assert!((0.135..0.145).contains(&width) && walk.body_visible && walk.fov_deg == 50.0);
            assert!((walk.position.y - 1.70).abs() < 0.02);
            assert!((forward.y + on_foot::rest_elevation().sin()).abs() < 1e-6);
            let mut last = walk;
            for (speed, distance) in [(5.6, 3.05), (7.2, 3.45), (0.0, 2.15)] {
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
            assert!((0.389..0.5).contains(&pose.pivot.with_y(0.0).length()));
        }
        for _ in 0..60 {
            camera.update(&input, &mut ground);
        }
        let settled = camera.update(&input, &mut ground);
        assert!((settled.pivot.with_y(0.0).length() - 0.5).abs() < 0.001);
        input.yaw = 0.0;
        input.feet.x = 20.0;
        let cut = camera.update(&input, &mut ground);
        assert!((cut.pivot.x - 19.5).abs() < 1e-6);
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
