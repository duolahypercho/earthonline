//! (`--car-pull-out`) Pulling a driver out of a car as one continuous motion:
//! open, grab, (struggle), pull, stumble and recover, get in, close. Pure and
//! deterministic: `PullOut::at(t)` is the whole scene at second `t`, so the
//! same code is played by the game and measured by the tests here.
//!
//! Space: the car's body frame in world-scale metres, +x left, +y up, +z nose,
//! ground y = 0 (as vehicle profiles). The script starts with the player at
//! `station()`, after the walk up to the car. Nothing here names a car: all
//! points come from the seat, the handle and hinge, the roof and the width.

use crate::library::Library;
use crate::occupants::{self, HANDLE_SETBACK, HANDLE_STANDOFF, Posture, settling, smooth};
use crate::pose_pool::{self as pp, BipPose};
use crate::{GpuAgent, wheel_grip};
use glam::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);
/// `--car-pull-out` / `--no-car-pull-out`.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    // the simulation's half: the pulled driver's stagger
    eo_sim::crime::pull_out::set_enabled(on);
}
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The car's side of it, measured from its model or profile.
#[derive(Clone, Copy, Debug)]
pub struct DoorSpec {
    /// +1 the seat is on the car's left (+x), -1 on its right.
    pub side: f32,
    pub hinge: Vec3,
    pub handle: Vec3,
    pub seat: Vec3,
    pub roof_y: f32,
    pub half_width: f32,
    pub open_rad: f32,
}

/// What the driver does about the door (chosen from who they are, by the caller).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resist {
    GiveUp,
    HoldOn,
    FightBack,
    Locked,
    DrivesOff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Open,
    Grab,
    Struggle,
    Pull,
    Stumble,
    Enter,
    Done,
    /// Locked, driven off, or cancelled before the driver left the seat.
    Aborted,
}

/// What a hand is going for, so the drawn arm can be solved to what is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Aim {
    /// A fixed mark in car space: the handle, the inner pull, the wheel.
    Point(Vec3),
    /// The driver's nearer upper arm.
    Arm,
    /// The driver's collar.
    Collar,
}

pub const LEFT: usize = 0;
pub const RIGHT: usize = 1;

#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub pelvis: Vec3,
    pub head: Vec3,
    /// Radians about +y, 0 = facing the nose.
    pub yaw: f32,
    pub hands: [Vec3; 2],
    pub feet: [Vec3; 2],
    /// What each hand holds, where that thing is now.
    pub holds: [Option<Vec3>; 2],
    /// What each hand is reaching for and how far the reach has got (0..=1).
    pub aim: [Option<(Aim, f32)>; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Scene {
    pub stage: Stage,
    pub player: Body,
    pub driver: Body,
    pub door: f32,
    /// The pose ladder of the existing car entry, 0 standing outside, 1 seated.
    pub driver_entry: f32,
    pub player_entry: f32,
    /// How hard the player hauls at this moment, 0 to 1: at a driver who holds on, or a locked door.
    pub heave: f32,
    /// How far that tips the driver out of the seat, radians about the car's nose.
    pub tilt: f32,
}

impl Scene {
    /// The drawn driver's turn in the car, tipped toward the door as they are hauled at.
    pub fn driver_turn(&self) -> Quat {
        Quat::from_rotation_z(self.tilt) * Quat::from_rotation_y(self.driver.yaw)
    }
}

/// The fixed timetable, seconds. A struggle pushes everything after `PULL` back.
const OPEN: f32 = 0.0;
const GRAB: f32 = 0.55;
/// Hands on, a short brace, then the weight goes back.
const PULL: f32 = 0.8;
/// The driver is past the door, off balance.
const STUMBLE: f32 = 1.6;
/// The player starts in while the driver is still finding their feet.
const ENTER: f32 = 1.8;
/// Seated, the door shut.
const SIT: f32 = 4.05;
/// The driver has their balance back this long after `STUMBLE`.
const RECOVER_S: f32 = 0.9;
/// The entry ladder's phase the player holds while pulling: leaning to the
/// latch with both feet down (the right knee starts up past 0.21).
const STANDING: f32 = 0.15;
/// One heave: how far the driver tips over in the seat (rad), how far down the entry's ladder it
/// takes them (they lean to the door and an arm goes out), and how far the player throws their
/// back into it (rad).
const TILT: f32 = 0.17;
const LOOSE: f32 = 0.10;
const HAUL: f32 = 0.22;
const SHOULDER_UP: f32 = 0.82;
const SHOULDER_OUT: f32 = 0.18;
pub const ARM_M: f32 = 0.74;
pub const BODY_RADIUS_M: f32 = 0.12;

#[derive(Clone, Copy, Debug)]
pub struct PullOut {
    pub door: DoorSpec,
    pub resist: Resist,
    cancel: Option<f32>,
    /// Where the chosen landing is from the usual one, door side +x.
    shift: Vec3,
}

/// Hermite path through timed points, at rest at both ends and at holds.
fn path(t: f32, keys: &[(f32, Vec3)]) -> Vec3 {
    let n = keys.len();
    if t <= keys[0].0 {
        return keys[0].1;
    }
    if t >= keys[n - 1].0 {
        return keys[n - 1].1;
    }
    let i = keys.windows(2).position(|w| t < w[1].0).unwrap_or(n - 2);
    let (a, b) = (keys[i], keys[i + 1]);
    let tangent = |k: usize| {
        if k == 0 || k == n - 1 || keys[k].1 == keys[k - 1].1 || keys[k].1 == keys[k + 1].1 {
            Vec3::ZERO
        } else {
            (keys[k + 1].1 - keys[k - 1].1) / (keys[k + 1].0 - keys[k - 1].0)
        }
    };
    let h = b.0 - a.0;
    let u = (t - a.0) / h;
    let (u2, u3) = (u * u, u * u * u);
    a.1 * (2.0 * u3 - 3.0 * u2 + 1.0)
        + tangent(i) * h * (u3 - 2.0 * u2 + u)
        + b.1 * (-2.0 * u3 + 3.0 * u2)
        + tangent(i + 1) * h * (u3 - u2)
}

/// A foot that only moves during its steps `(from_s, to_s, mark, lift_m)`.
fn foot(t: f32, start: Vec3, steps: &[(f32, f32, Vec3, f32)]) -> Vec3 {
    let mut at = start;
    for &(t0, t1, to, lift) in steps {
        if t >= t1 {
            at = to;
        } else {
            if t > t0 {
                // Up first, across, then down: a shoe never drags.
                let u = (t - t0) / (t1 - t0);
                let flat = at.lerp(to, smooth(0.12, 0.88, u));
                return flat + Vec3::Y * ((PI * u).sin().max(0.0).powf(0.8) * lift);
            }
            break;
        }
    }
    at
}

fn forward(yaw: f32) -> Vec3 {
    Vec3::new(yaw.sin(), 0.0, yaw.cos())
}
fn left(yaw: f32) -> Vec3 {
    Vec3::new(yaw.cos(), 0.0, -yaw.sin())
}

impl Body {
    pub fn shoulder(&self, hand: usize) -> Vec3 {
        let sign = if hand == LEFT { 1.0 } else { -1.0 };
        self.pelvis.lerp(self.head, SHOULDER_UP) + left(self.yaw) * (sign * SHOULDER_OUT)
    }
    fn rest(&self, hand: usize) -> Vec3 {
        let sign = if hand == LEFT { 1.0 } else { -1.0 };
        self.shoulder(hand) + Vec3::new(0.0, -0.60, 0.0) + left(self.yaw) * (sign * 0.06)
    }
    /// Reach for `target` over `[t0, t1]`, hold until `t2`, let go by `t3`.
    fn reach(&mut self, hand: usize, t: f32, [t0, t1, t2, t3]: [f32; 4], target: Vec3, aim: Aim) {
        let w = smooth(t0, t1, t) * (1.0 - smooth(t2, t3, t));
        // An arm does not stretch: short of the target it only reaches for it.
        let shoulder = self.shoulder(hand);
        let at = shoulder + (target - shoulder).clamp_length_max(ARM_M - 0.01);
        if w > 0.0 {
            self.hands[hand] = self.hands[hand].lerp(at, w);
            self.aim[hand] = Some((aim, w));
        }
        if t >= t1 && t <= t2 {
            self.hands[hand] = at;
            self.holds[hand] = (at.distance_squared(target) < 1e-6).then_some(target);
            self.aim[hand] = Some((aim, 1.0));
        }
    }
}

impl PullOut {
    pub fn new(door: DoorSpec, resist: Resist) -> Self {
        Self { door, resist, cancel: None, shift: Vec3::ZERO }
    }

    /// The front door on the other side of the car, a mirror of this one, for a walker who stands
    /// there and only tries it.
    pub fn far_door(self) -> Self {
        let over = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
        let d = self.door;
        Self::new(DoorSpec { side: -d.side, hinge: over(d.hinge), handle: over(d.handle), seat: over(d.seat), ..d }, self.resist)
    }

    /// The same door, tried and not opened.
    pub fn locked(self) -> Self {
        Self::new(self.door, Resist::Locked)
    }

    fn struggle_s(&self) -> f32 {
        match self.resist {
            Resist::HoldOn => 1.2,
            Resist::FightBack => 1.6,
            _ => 0.0,
        }
    }

    /// Where the player must be standing when the script starts.
    pub fn station(&self) -> Vec3 {
        self.world(self.base_station())
    }
    fn base_station(&self) -> Vec3 {
        // In the mirrored frame where the door is on +x.
        let h = self.base(self.door.handle);
        Vec3::new(h.x + HANDLE_STANDOFF, 0.0, h.z - HANDLE_SETBACK)
    }
    /// Where the driver ends up, on both feet.
    pub fn landing(&self) -> Vec3 {
        let h = self.base(self.door.handle);
        let s = self.base(self.door.seat);
        self.world(Vec3::new(h.x + 0.26, 0.0, s.z - 1.20) + self.shift)
    }

    /// Puts the driver down on the first spot `clear` says can be walked to
    /// from the door: behind, farther out, farther back, or close along the
    /// car's side. `None` when there is nowhere to put them.
    pub fn choose_landing(&mut self, clear: impl Fn(Vec3, Vec3) -> bool) -> Option<Vec3> {
        let v = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        for shift in [v(0.0, 0.0), v(0.45, 0.1), v(0.0, -0.6), v(-0.08, -0.55), v(0.5, -0.5), v(-0.08, 0.25)] {
            self.shift = shift;
            if clear(self.station(), self.landing()) {
                return Some(self.landing());
            }
        }
        self.shift = Vec3::ZERO;
        None
    }

    /// The body's root and turn at `phase` of the get-in, by the one way in
    /// (`occupants::entry_path`), door on +x. It starts on the station's own
    /// feet and joins that way as the step begins.
    fn entry_root(&self, phase: f32) -> (Vec3, f32) {
        let (station, seat) = (self.base_station(), self.base(self.door.seat));
        let (at, yaw) = occupants::entry_path(station, seat, 1.0, 1.0, phase);
        let (first, _) = occupants::entry_path(station, seat, 1.0, 1.0, STANDING);
        (at + (station - first) * (1.0 - smooth(STANDING, 0.30, phase)), yaw)
    }

    fn base(&self, p: Vec3) -> Vec3 {
        Vec3::new(p.x * self.door.side, p.y, p.z)
    }
    fn world(&self, p: Vec3) -> Vec3 {
        self.base(p)
    }

    /// A point fixed on the door leaf, given closed, after opening by `f`.
    pub fn on_door(&self, closed: Vec3, f: f32) -> Vec3 {
        let turn = Quat::from_rotation_y(-self.door.side * self.door.open_rad * f);
        self.door.hinge + turn * (closed - self.door.hinge)
    }

    /// The second the driver's first foot is on the road: from here they are
    /// out whatever the player does.
    pub fn commit_s(&self) -> f32 {
        PULL + self.struggle_s() + 0.55
    }
    /// The second the driver is on their own feet again and theirs to react.
    pub fn driver_free_s(&self) -> f32 {
        STUMBLE + self.struggle_s() + RECOVER_S
    }
    pub fn length_s(&self) -> f32 {
        match self.resist {
            Resist::Locked => 2.1,
            Resist::DrivesOff => 1.8,
            _ => SIT + self.struggle_s(),
        }
    }

    /// How far the car has pulled away (m, along its nose) when it drives off.
    pub fn car_ahead_m(&self, t: f32) -> f32 {
        if self.resist != Resist::DrivesOff {
            return 0.0;
        }
        let s = (t - 0.70).max(0.0);
        1.6 * s * s
    }

    /// The player lets go at second `t`. Before `commit_s` everything runs
    /// back the way it came; after it the driver still gets out and the
    /// player stays on foot.
    pub fn cancel(&mut self, t: f32) {
        if self.cancel.is_none() && t < ENTER + 0.45 + self.struggle_s() {
            self.cancel = Some(t);
        }
    }
    /// The second the scene is over.
    pub fn end_s(&self) -> f32 {
        match self.cancel {
            Some(c) if c < self.commit_s() => 2.0 * c,
            Some(c) => c.max(self.driver_free_s()),
            None => self.length_s(),
        }
    }

    pub fn at(&self, t: f32) -> Scene {
        let commit = self.commit_s();
        match self.cancel {
            Some(c) if c < commit && t > c => {
                let mut scene = self.play((2.0 * c - t).max(0.0));
                if t >= 2.0 * c {
                    scene.stage = Stage::Aborted;
                }
                scene
            }
            Some(c) if c >= commit => {
                // The driver finishes coming out; the player stays back.
                let mut scene = self.play_as(t.min(self.end_s()), true);
                if t >= self.end_s() {
                    scene.stage = Stage::Done;
                }
                scene
            }
            _ => self.play(t),
        }
    }

    fn play(&self, t: f32) -> Scene {
        self.play_as(t, false)
    }

    /// `back`: the player gave up after the driver was past saving.
    fn play_as(&self, t: f32, back: bool) -> Scene {
        let d = &self.door;
        let extra = self.struggle_s();
        let locked = self.resist == Resist::Locked;
        let stays = matches!(self.resist, Resist::Locked | Resist::DrivesOff);
        let (seat, handle) = (self.base(d.seat), self.base(d.handle));
        let station = self.base_station();
        // After the struggle the rest of the timetable is the same.
        let u = if t < PULL { t } else if t < PULL + extra { PULL } else { t - extra };
        // A door that never opens: nobody moves past the reach for the handle.
        let u = if stays { u.min(0.30) } else { u };
        let struggle = if extra > 0.0 && t > PULL && t < PULL + extra {
            let pulls = if self.resist == Resist::FightBack { 3.0 } else { 2.0 };
            (PI * pulls * (t - PULL) / extra).sin().powi(2)
        } else {
            0.0
        };
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);

        let door = if stays {
            0.0
        } else {
            let close = 1.0 - smooth(SIT - 0.62, SIT - 0.12, u);
            smooth(0.20, 0.60, u) * close
        };

        // ---- the driver ----
        let floor = (seat.y - 0.24).max(0.12);
        let pelvis_in = v(seat.x, seat.y + occupants::CAR_HIP_M, seat.z);
        let out = handle.x + 0.22;
        let landing = self.base(self.landing());
        let mut driver_pelvis = path(u, &[
            (PULL, pelvis_in),
            (PULL + 0.25, v(seat.x + 0.22, seat.y + occupants::CAR_HIP_M + 0.05, seat.z + 0.02)),
            (PULL + 0.60, v(out - 0.12, (seat.y + 0.22).max(0.66), seat.z + 0.02)),
            (STUMBLE, v(out + 0.04, 0.80, seat.z - 0.15)),
            (STUMBLE + 0.35, v(out + 0.06, 0.70, seat.z - 0.70) + self.shift * 0.4),
            (STUMBLE + 0.90, v(landing.x, 0.93, landing.z)),
        ]);
        driver_pelvis += v(0.07 * struggle, 0.0, 0.0);
        let spine = path(u, &[
            (PULL, v(0.0, 0.60, -0.05)),
            (PULL + 0.25, v(0.20, 0.55, 0.0)),
            (PULL + 0.60, v(0.30, 0.48, 0.0)),
            (STUMBLE, v(0.12, 0.48, -0.35)),
            (STUMBLE + 0.35, v(0.0, 0.40, -0.45)),
            (STUMBLE + RECOVER_S, v(0.0, 0.67, 0.0)),
        ]) + v(0.05 * struggle, 0.0, 0.0);
        // Drawn with the car entry's ladder: out as far as its bent reach for
        // the latch, held there while off balance, then upright.
        // The driver turns as their second leg clears the sill. Spreading that
        // turn across the step keeps the held shoulder moving with the player.
        let driver_entry = 0.60 * (1.0 - smooth(PULL, STUMBLE, u)) + 0.18 * (1.0 - smooth(STUMBLE, PULL + 1.05, u))
            + 0.22 * (1.0 - smooth(STUMBLE + 0.45, STUMBLE + RECOVER_S, u)) - LOOSE * struggle;
        // As the ladder faces (ahead seated, the car when out), flung toward
        // the rear, then round to whoever did it.
        // Below 0.40 the ladder turns them half round to face into the car,
        // which a pulled driver does not: they keep facing out and carry on
        // round to the rear, never back through the front.
        let ladder = self.entry_root(driver_entry.max(0.40)).1;
        // Complete the turn away from the seat before swinging both arms
        // back for balance. Overlapping both turns whips the outer hand.
        let rear = smooth(STUMBLE - 0.1, STUMBLE + 0.25, u);
        let face_back = smooth(STUMBLE + 0.35, STUMBLE + RECOVER_S, u);
        let driver_yaw = (ladder + FRAC_PI_2 * rear) * (1.0 - face_back);
        let seated_feet = [v(seat.x + 0.12, floor, seat.z + 0.52), v(seat.x - 0.12, floor, seat.z + 0.52)];
        let sill_z = seat.z + 0.05;
        // A high floor is already above the sill; a low one needs the knee up.
        let kick = (0.50 - floor * 0.45).max(0.14);
        let driver_feet = [
            foot(u, seated_feet[LEFT], &[
                (PULL, PULL + 0.55, v(out + 0.14, 0.0, sill_z + 0.14), kick),
                (PULL + 0.60, STUMBLE + 0.15, v(out + 0.16, 0.0, sill_z - 0.52) + self.shift * 0.2, 0.07),
                (STUMBLE + 0.40, STUMBLE + 0.90, v(landing.x + 0.16, 0.0, landing.z), 0.06),
            ]),
            foot(u, seated_feet[RIGHT], &[
                (PULL + 0.30, PULL + 0.85, v(out + 0.02, 0.0, sill_z - 0.18), kick + 0.04),
                (STUMBLE + 0.10, STUMBLE + 0.45, v(out - 0.02, 0.0, sill_z - 0.95) + self.shift * 0.25, 0.07),
                (STUMBLE + 0.55, STUMBLE + RECOVER_S, v(landing.x - 0.14, 0.0, landing.z), 0.05),
            ]),
        ];
        let mut driver = Body {
            pelvis: driver_pelvis,
            head: driver_pelvis + spine,
            yaw: driver_yaw,
            hands: [Vec3::ZERO; 2],
            feet: driver_feet,
            holds: [None; 2],
            aim: [None; 2],
        };
        // Seated, both hands are on the wheel; a giver-up lifts them early.
        let wheel = [v(seat.x + 0.17, seat.y + 0.46, seat.z + 0.42), v(seat.x - 0.17, seat.y + 0.46, seat.z + 0.42)];
        let free_at = if self.resist == Resist::GiveUp { GRAB - 0.2 } else { PULL + 0.15 + extra };
        for hand in [LEFT, RIGHT] {
            let grip = smooth(free_at, free_at + 0.3, t);
            driver.hands[hand] = wheel[hand].lerp(driver.rest(hand), grip);
            if !stays && t <= free_at || stays {
                driver.hands[hand] = wheel[hand];
                driver.holds[hand] = Some(wheel[hand]);
            }
            // Out of the seat: arms thrown out to catch balance.
            let flail = smooth(STUMBLE - 0.3, STUMBLE, u) * (1.0 - smooth(STUMBLE + 0.6, STUMBLE + RECOVER_S, u));
            let side = if hand == LEFT { 1.0 } else { -1.0 };
            driver.hands[hand] += (left(driver.yaw) * (side * 0.30) + v(0.0, 0.22, 0.0)) * flail;
        }

        // ---- the player ----
        // A high seat puts the driver's arm above the player: stand closer in.
        let close_in = 0.045 * ((seat.y - 0.6) / 0.4).clamp(0.0, 1.0);
        let grab_at = v(handle.x + 0.26 - close_in, 0.0, seat.z + 0.04);
        // Out of the driver's way while they pass to the rear.
        let aside = v(handle.x + 0.86, 0.0, seat.z + 0.02);
        // A giving-up player stays where the pull left them.
        let p = if back { u.min(ENTER) } else { u };
        let step_in = ENTER + 0.45;
        let entry_t = smooth(0.0, 1.0, ((p - step_in) / (SIT - step_in)).clamp(0.0, 1.0));
        let player_entry = STANDING + (1.0 - STANDING) * entry_t;
        let entering = p > step_in && !stays;
        let sit = settling(player_entry);
        let (way_in, way_yaw) = self.entry_root(player_entry);
        let player_yaw = if entering { way_yaw } else { -FRAC_PI_2 };
        let stand = |p: Vec3| p + v(0.0, 0.92, 0.0);
        let station_pelvis = stand(station);
        let mut pelvis = path(p, &[
            (OPEN, station_pelvis),
            (GRAB - 0.10, station_pelvis),
            (PULL - 0.08, v(grab_at.x, 0.84, grab_at.z)),
            (PULL + 0.08, v(grab_at.x, 0.84, grab_at.z)),
            (PULL + 0.65, v(aside.x, 0.86, aside.z)),
            (ENTER, v(aside.x, 0.90, aside.z)),
            (step_in, station_pelvis),
        ]) + v(0.06 * struggle, -0.04 * struggle, 0.0);
        let mut spine = path(p, &[
            (OPEN, v(0.0, 0.67, 0.0)),
            (0.25, v(-0.12, 0.58, 0.10)),
            (0.55, v(-0.05, 0.62, 0.08)),
            (PULL - 0.08, v(-0.40, 0.48, 0.0)),
            (PULL + 0.08, v(-0.40, 0.48, 0.0)),
            (PULL + 0.55, v(0.12, 0.62, 0.0)),
            (ENTER, v(0.0, 0.67, 0.0)),
        ]) + v(0.12 * struggle, 0.0, 0.0);
        if entering {
            // Ducking under a low roof dips the hips; a seat above the standing
            // hip (a van) is climbed to, and dipping would pass through it.
            let low = ((0.92 - seat.y) / 0.4).clamp(0.0, 1.0);
            let up = 0.92 * (1.0 - sit) + (seat.y + occupants::CAR_HIP_M) * sit;
            pelvis = v(way_in.x, up - 0.075 * 4.0 * sit * (1.0 - sit) * low, way_in.z);
            let duck = smooth(0.32, 0.45, player_entry) * (1.0 - smooth(0.68, 0.86, player_entry));
            spine = v(0.0, 0.67 - 0.07 * sit, 0.0).lerp(v(0.14, 0.40, 0.10), duck);
        }
        // The near (left) foot plants first, the right follows; both stay put
        // under the pull and lift only to walk.
        let st = |p: Vec3, z: f32| v(p.x, 0.0, p.z + z);
        let player_start = [st(station, 0.13), st(station, -0.13)];
        let mut player_feet = [
            foot(p, player_start[LEFT], &[
                (GRAB - 0.15, PULL - 0.12, st(grab_at, 0.22), 0.07),
                (PULL + 0.12, PULL + 0.50, st(aside, 0.16), 0.08),
                (ENTER, ENTER + 0.32, st(station, 0.13), 0.08),
            ]),
            foot(p, player_start[RIGHT], &[
                (GRAB - 0.05, PULL - 0.05, st(grab_at, -0.22), 0.07),
                (PULL + 0.30, PULL + 0.65, st(aside, -0.20), 0.08),
                (ENTER + 0.13, step_in, st(station, -0.13), 0.08),
            ]),
        ];
        if entering {
            let lift = [(0.52, 0.82, 0.24), (0.32, 0.61, 0.28)];
            for foot in [LEFT, RIGHT] {
                let (a, b, high) = lift[foot];
                let step = smooth(a, b, player_entry);
                let inside = seated_feet[foot];
                player_feet[foot] = player_feet[foot].lerp(inside, step) + v(0.0, 4.0 * step * (1.0 - step) * high, 0.0);
            }
        }
        let mut player = Body {
            pelvis,
            head: pelvis + spine,
            yaw: player_yaw,
            hands: [Vec3::ZERO; 2],
            feet: player_feet,
            holds: [None; 2],
            aim: [None; 2],
        };
        player.hands = [player.rest(LEFT), player.rest(RIGHT)];
        if entering {
            for hand in [LEFT, RIGHT] {
                let w = smooth(0.80, 1.0, player_entry);
                player.hands[hand] = player.hands[hand].lerp(wheel[hand], w);
                if player_entry >= 1.0 {
                    player.holds[hand] = Some(wheel[hand]);
                }
            }
        }

        // ---- what the hands hold ----
        let handle_base = handle;
        let door_base = |p: Vec3, f: f32| {
            let turn = Quat::from_rotation_y(-d.open_rad * f);
            let hinge = v(d.hinge.x * d.side, d.hinge.y, d.hinge.z);
            hinge + turn * (p - hinge)
        };
        let mut heave = struggle;
        if locked {
            // Two hard yanks on a door that does not give.
            let yank = if t > 0.35 && t < 1.55 { (PI * (t - 0.35) / 0.6).sin().powi(2) } else { 0.0 };
            heave = yank;
            player.pelvis.x += 0.05 * yank;
            player.head.x += 0.09 * yank;
            player.reach(LEFT, t, [0.02, 0.30, 1.60, 1.95], handle_base, Aim::Point(handle_base));
        } else {
            let grip = door_base(handle_base, door);
            // A car about to pull away is let go of before it moves.
            let times = if self.resist == Resist::DrivesOff { [0.02, 0.30, 0.45, 0.68] } else { [0.02, 0.22, 0.30, GRAB - 0.01] };
            player.reach(LEFT, t, times, grip, Aim::Point(grip));
        }
        if !stays {
            let arm = driver.shoulder(LEFT) - v(0.0, 0.10, 0.0);
            let collar = driver.pelvis.lerp(driver.head, 0.72) + forward(driver.yaw) * 0.10;
            // Let go once their weight is past the sill; further out the drawn
            // arms can no longer meet them.
            let release = PULL + 0.28 + extra;
            player.reach(LEFT, t, [GRAB, PULL - 0.04, release, release + 0.3], arm, Aim::Arm);
            player.reach(RIGHT, t, [GRAB, PULL, release, release + 0.3], collar, Aim::Collar);
            if self.resist == Resist::FightBack {
                // A hand planted on the player's chest, pushing.
                let chest = player.pelvis.lerp(player.head, 0.70) + forward(player.yaw) * 0.10;
                driver.holds[LEFT] = None;
                driver.reach(LEFT, t, [GRAB + 0.1, PULL + 0.1, PULL + extra - 0.2, PULL + extra + 0.15], chest, Aim::Point(chest));
            }
            // The inside pull, once the player is nearly in.
            let inner = handle_base.lerp(self.base(d.hinge), 0.60) + v(-0.14, -0.04, 0.0);
            let close = SIT + extra;
            if entering {
                let pull = door_base(inner, door);
                player.reach(LEFT, t, [close - 0.95, close - 0.62, close - 0.42, close - 0.2], pull, Aim::Point(pull));
                // Drawn by the entry ladder's own reach for it.
                player.aim[LEFT] = None;
            }
        }

        let stage = if t >= self.length_s() {
            if stays { Stage::Aborted } else { Stage::Done }
        } else if t < GRAB {
            Stage::Open
        } else if stays {
            Stage::Grab
        } else if t < PULL {
            Stage::Grab
        } else if t < PULL + extra {
            Stage::Struggle
        } else if u < STUMBLE {
            Stage::Pull
        } else if p < ENTER || back {
            Stage::Stumble
        } else {
            Stage::Enter
        };
        let mut scene = Scene {
            stage,
            player,
            driver,
            door,
            driver_entry: if stays { 1.0 } else { driver_entry },
            player_entry: if entering { player_entry } else { STANDING * smooth(0.0, 0.5, t) },
            heave,
            tilt: -d.side * TILT * struggle,
        };
        for body in [&mut scene.player, &mut scene.driver] {
            self.mirror(body);
        }
        scene
    }

    /// Where the drawn bodies' roots go (car space): on the ground between the
    /// feet while standing, carried to the cushion as the entry pose settles.
    /// The pose itself is the car entry ladder at `*_entry`.
    pub fn roots(&self, scene: &Scene) -> [Vec3; 2] {
        let player = if scene.player_entry > STANDING {
            self.world(self.entry_root(scene.player_entry).0)
        } else {
            scene.player.feet[0].lerp(scene.player.feet[1], 0.5).with_y(0.0)
        };
        // The driver leaves the seat for their own two feet, not the player's mark.
        let sit = settling(scene.driver_entry);
        let mid = scene.driver.feet[0].lerp(scene.driver.feet[1], 0.5).with_y(0.0);
        let driver = mid.lerp(self.door.seat, sit) + occupants::sill_offset(sit);
        *LIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Live { aim: scene.player.aim, player, yaw: scene.player.yaw, heave: scene.heave });
        [player, driver]
    }

    /// From the frame with the door on +x to the car's own.
    fn mirror(&self, body: &mut Body) {
        if self.door.side > 0.0 {
            return;
        }
        body.pelvis = self.world(body.pelvis);
        body.head = self.world(body.head);
        body.yaw = -body.yaw;
        for p in body.hands.iter_mut().chain(body.feet.iter_mut()) {
            *p = self.world(*p);
        }
        for h in body.holds.iter_mut().flatten() {
            *h = self.world(*h);
        }
        body.hands.swap(LEFT, RIGHT);
        body.feet.swap(LEFT, RIGHT);
        body.holds.swap(LEFT, RIGHT);
        for (aim, _) in body.aim.iter_mut().flatten() {
            if let Aim::Point(p) = aim {
                *p = self.world(*p);
            }
        }
        body.aim.swap(LEFT, RIGHT);
    }
}

/// The last frame [`PullOut::roots`] placed, for the arm solve: what the
/// player's hands go for and where the player was put, all in car space.
#[derive(Clone, Copy)]
struct Live {
    aim: [Option<(Aim, f32)>; 2],
    player: Vec3,
    yaw: f32,
    heave: f32,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

/// What the last arm solve did with the drawn player, for their own eye. All in the body's frame,
/// world scale.
#[derive(Clone, Copy, Debug)]
pub struct Reached {
    /// The head joint (place, turn) before and after: reaching in after a driver bends the whole body.
    head: [(Vec3, Quat); 2],
    /// What one looks at meanwhile: the driver held, or the handle.
    pub at: Vec3,
    /// How far the reach has got, 0 to 1.
    pub share: f32,
}

static REACHED: Mutex<Option<Reached>> = Mutex::new(None);

/// The reach of the last body drawn; `None` while the hands go for nothing.
pub fn reached() -> Option<Reached> {
    *REACHED.lock().unwrap_or_else(|e| e.into_inner())
}

impl Reached {
    /// A reach for `at` that leaves the head where it is.
    pub fn upright(at: Vec3, share: f32) -> Self {
        Self { head: [(Vec3::ZERO, Quat::IDENTITY); 2], at, share }
    }

    /// How far the reach carried `point` of the head (from its joint, in its frame) from the body's
    /// own pose (m). The eye rides on it: at the pose alone, one looks down on one's own back.
    pub fn lean(&self, point: Vec3) -> Vec3 {
        let [(from, before), (to, after)] = self.head;
        (to + after * point) - (from + before * point)
    }
}

/// The joints of a drawn person in the world, or `None` when not measurable.
fn joints(lib: &Library, person: &GpuAgent, bind: &[[f32; 3]]) -> Option<BipPose> {
    let mesh = lib.meshes.get(*lib.models.get(person.model as usize)?.meshes.first()? as usize)?;
    Some(pp::sample_baked_slot(lib, mesh.pad[0] as usize, mesh.pad[1] as usize, person.clip as usize, person.clip_phase, bind))
}

/// How far into a car the player's arms are, 0 to under 1: on a driver, as far as that driver
/// (`within`) still sits in it. The person carries it below 0 in `steer` (agents_draw.wgsl `ag_reaching`).
fn reaching_in(aim: &[Option<(Aim, f32)>; 2], within: f32) -> f32 {
    let held = aim.iter().flatten().filter(|(a, _)| matches!(a, Aim::Arm | Aim::Collar)).map(|&(_, weight)| weight);
    held.fold(0.0f32, f32::max).clamp(0.0, 1.0) * within.clamp(0.0, 0.999)
}

/// Solves the drawn player's arms to what they hold in the frame last placed by
/// [`PullOut::roots`]: `person` (drawn, posed) becomes the live rig's body and
/// `rows` its palette; `driver` is the drawn driver with their posture. Returns
/// how far each palm that should be on something is from it (m); `None` entries
/// reach for nothing or only part of the way.
pub fn hands(lib: &Library, person: &mut GpuAgent, driver: Option<(GpuAgent, Posture)>, rows: &mut Vec<[f32; 4]>) -> [Option<f32>; 2] {
    let none = [None; 2];
    *REACHED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let Some(live) = LIVE.lock().unwrap_or_else(|e| e.into_inner()).take() else { return none };
    if live.aim.iter().all(Option::is_none) || person.model != lib.meta.player_model {
        return none;
    }
    let Some((model, rig_joints, bind)) = lib.hero_locomotion.as_ref().map(|h| (h.model, h.joints as usize, &h.bind))
        .or_else(|| lib.player_live_rig.as_ref().map(|r| (r.model, r.joints as usize, &r.bind))) else { return none };
    let Some(mut pose) = joints(lib, person, bind) else { return none };
    let (at, turn, scale) = (Vec3::from_array(person.pos), Quat::from_array(person.rot), person.scale);
    let local = |world: Vec3| turn.inverse() * (world - at) / scale;
    // The car's place follows from where the player was put in it.
    let car = turn * Quat::from_rotation_y(-live.yaw);
    let datum = at - car * live.player;
    person.steer = -reaching_in(&live.aim, driver.map_or(0.0, |(_, posture)| posture.within()));
    let driver = driver.and_then(|(mut body, posture)| {
        posture.apply(lib, &mut body);
        let bind = pp::live_bind(lib, body.model)?;
        let pose = joints(lib, &body, bind)?;
        Some((pose, Vec3::from_array(body.pos), Quat::from_array(body.rot), body.scale))
    });
    let targets: [Option<(Vec3, f32)>; 2] = std::array::from_fn(|hand| {
        let (aim, weight) = live.aim[hand]?;
        let point = match aim {
            Aim::Point(p) => local(datum + car * p),
            Aim::Arm | Aim::Collar => {
                let (their, pos, rot, size) = driver.as_ref()?;
                let world = |j: usize| *pos + *rot * (their.pos[j] * *size);
                if aim == Aim::Collar {
                    local(world(pp::J_NECK).lerp(world(pp::J_SPINE2), 0.4) + *rot * Vec3::Z * 0.09)
                } else {
                    let me = pose.pos[if hand == RIGHT { pp::J_R_UARM } else { pp::J_L_UARM }];
                    [(pp::J_L_UARM, pp::J_L_FARM), (pp::J_R_UARM, pp::J_R_FARM), (pp::J_L_FARM, pp::J_L_HAND), (pp::J_R_FARM, pp::J_R_HAND)]
                        .into_iter()
                        .flat_map(|(a, b)| [0.2, 0.6, 0.95].map(|k| local(world(a).lerp(world(b), k))))
                        .min_by(|a, b| a.distance_squared(me).total_cmp(&b.distance_squared(me)))?
                }
            }
        };
        Some((point, weight))
    });
    // One looks at the person held, else at what the farther hand goes for.
    let share = |hand: usize| targets[hand].map_or(0.0, |(_, weight)| weight);
    let first = if share(RIGHT) > share(LEFT) { RIGHT } else { LEFT };
    let at = match (live.aim[first], &driver) {
        (Some((Aim::Arm | Aim::Collar, _)), Some((their, pos, rot, size))) => local(*pos + *rot * (their.pos[pp::J_NECK] * *size)),
        _ => targets[first].map_or(Vec3::ZERO, |(point, _)| point),
    };
    // The script's hands are named for the character's own left and right.
    let arm = |right: bool| if right { (pp::J_R_UARM, pp::J_R_FARM, pp::J_R_HAND, pp::J_R_FINGER2) } else { (pp::J_L_UARM, pp::J_L_FARM, pp::J_L_HAND, pp::J_L_FINGER2) };
    let goals: [Option<(Vec3, f32)>; 2] = std::array::from_fn(|hand| {
        let (point, weight) = targets[hand]?;
        let (_, _, wrist, middle) = arm(hand == RIGHT);
        Some((pose.pos[wrist].lerp(pose.pos[middle], 0.75).lerp(point, weight), weight))
    });
    let head = |pose: &BipPose| (pose.pos[pp::J_HEAD] * scale, pose.dq[pp::J_HEAD]);
    let before = head(&pose);
    // The back goes into it; the arms below stay on what they hold.
    pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_x(-HAUL * live.heave));
    let mut faces = [Vec3::NEG_Y; 2];
    // Twice over both: leaning for one arm moves the other's shoulder.
    for _ in 0..2 {
        for hand in [LEFT, RIGHT] {
            let Some((goal, _)) = goals[hand] else { continue };
            let (upper, fore, _, _) = arm(hand == RIGHT);
            let mut fingers = (goal - pose.pos[upper]).normalize_or(Vec3::Z);
            for _ in 0..2 {
                let face = (Vec3::NEG_Y - fingers * Vec3::NEG_Y.dot(fingers)).normalize_or(Vec3::X);
                faces[hand] = face;
                wheel_grip::reach(&mut pose, hand == RIGHT, goal, fingers, face);
                // The fingers then run on from the forearm, not from the shoulder.
                let (_, _, wrist, _) = arm(hand == RIGHT);
                fingers = fingers.lerp((pose.pos[wrist] - pose.pos[fore]).normalize_or(fingers), 0.6).normalize_or(fingers);
            }
        }
    }
    let off = std::array::from_fn(|hand| {
        let (goal, weight) = goals[hand]?;
        let (_, _, wrist, middle) = arm(hand == RIGHT);
        let palm = pose.pos[wrist].lerp(pose.pos[middle], 0.75) + faces[hand] * wheel_grip::PALM_HALF_M;
        (weight >= 1.0).then(|| palm.distance(goal) * scale)
    });
    *REACHED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Reached { head: [before, head(&pose)], at: at * scale, share: share(first) });
    rows.clear();
    crate::hero_locomotion::write_skin_rows_exact(&pose, bind, rig_joints, rows);
    person.model = model;
    off
}

#[cfg(test)]
#[path = "pull_out_tests.rs"]
mod tests;
