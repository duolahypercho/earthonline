//! (`--car-pull-out`) Pulling a driver out of a car as one continuous motion:
//! open, grab, (struggle), pull, stumble and recover, get in, close. Pure and
//! deterministic: `PullOut::at(t)` is the whole scene at second `t`, so the
//! same code is played by the game and measured by the tests here.
//!
//! Space: the car's body frame in world-scale metres, +x left, +y up, +z nose,
//! ground y = 0 (as vehicle profiles). The script starts with the player at
//! `station()`, after the walk up to the car. Nothing here names a car: all
//! points come from the seat, the handle and hinge, the roof and the width.

use crate::occupants::{self, HANDLE_SETBACK, HANDLE_STANDOFF, settling, smooth};
use glam::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);
/// `--car-pull-out` / `--no-car-pull-out`.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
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
}

/// The fixed timetable, seconds. A struggle pushes everything after `PULL` back.
const OPEN: f32 = 0.0;
const GRAB: f32 = 0.95;
const PULL: f32 = 1.45;
const STUMBLE: f32 = 2.55;
const ENTER: f32 = 3.45;
const SIT: f32 = 5.25;
const SHOULDER_UP: f32 = 0.82;
const SHOULDER_OUT: f32 = 0.18;
pub const ARM_M: f32 = 0.74;
pub const BODY_RADIUS_M: f32 = 0.12;

#[derive(Clone, Copy, Debug)]
pub struct PullOut {
    pub door: DoorSpec,
    pub resist: Resist,
    cancel: Option<f32>,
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

/// The dip under the roof while crossing the sill: the car entry's, but less
/// far back, so a player pushing in past an open door stays clear of the pillar.
fn crossing(sit: f32) -> Vec3 {
    let cross = 4.0 * sit * (1.0 - sit);
    Vec3::new(0.0, -0.075 * cross, -0.06 * cross)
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
                return flat + Vec3::Y * ((PI * u).sin().max(0.0).sqrt() * lift);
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
    fn reach(&mut self, hand: usize, t: f32, [t0, t1, t2, t3]: [f32; 4], target: Vec3) {
        let w = smooth(t0, t1, t) * (1.0 - smooth(t2, t3, t));
        // An arm does not stretch: short of the target it only reaches for it.
        let shoulder = self.shoulder(hand);
        let at = shoulder + (target - shoulder).clamp_length_max(ARM_M - 0.01);
        if w > 0.0 {
            self.hands[hand] = self.hands[hand].lerp(at, w);
        }
        if t >= t1 && t <= t2 {
            self.hands[hand] = at;
            self.holds[hand] = (at.distance_squared(target) < 1e-6).then_some(target);
        }
    }
}

impl PullOut {
    pub fn new(door: DoorSpec, resist: Resist) -> Self {
        Self { door, resist, cancel: None }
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
        self.world(Vec3::new(h.x + 0.26, 0.0, s.z - 1.20))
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

    /// The second after which the driver is out whatever the player does.
    pub fn commit_s(&self) -> f32 {
        PULL + self.struggle_s() + 0.35
    }
    pub fn length_s(&self) -> f32 {
        match self.resist {
            Resist::Locked => 2.1,
            Resist::DrivesOff => 0.9,
            _ => SIT + self.struggle_s(),
        }
    }

    /// The player lets go at second `t`. Before `commit_s` everything runs
    /// back the way it came; after it the driver still gets out and the
    /// player stays on foot.
    pub fn cancel(&mut self, t: f32) {
        if self.cancel.is_none() && t < ENTER + self.struggle_s() {
            self.cancel = Some(t);
        }
    }
    /// The second the scene is over.
    pub fn end_s(&self) -> f32 {
        match self.cancel {
            Some(c) if c < self.commit_s() => 2.0 * c,
            Some(_) => ENTER + self.struggle_s(),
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
                let enter = ENTER + self.struggle_s();
                let mut scene = self.play(t.min(enter));
                if t >= enter {
                    scene.stage = Stage::Done;
                }
                scene
            }
            _ => self.play(t),
        }
    }

    fn play(&self, t: f32) -> Scene {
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
            smooth(0.30, 1.0, u) * close
        };

        // ---- the driver ----
        let floor = (seat.y - 0.24).max(0.12);
        let pelvis_in = v(seat.x, seat.y + 0.10, seat.z);
        let out = handle.x + 0.22;
        let landing = self.base(self.landing());
        let mut driver_pelvis = path(u, &[
            (PULL, pelvis_in),
            (PULL + 0.45, v(seat.x + 0.34, seat.y + 0.17, seat.z + 0.02)),
            (PULL + 0.80, v(out - 0.12, (seat.y + 0.22).max(0.66), seat.z + 0.02)),
            (STUMBLE, v(out + 0.04, 0.84, seat.z - 0.08)),
            (STUMBLE + 0.45, v(out + 0.06, 0.80, seat.z - 0.70)),
            (ENTER + 0.35, v(landing.x, 0.93, landing.z)),
        ]);
        driver_pelvis += v(0.07 * struggle, 0.0, 0.0);
        let spine = path(u, &[
            (PULL, v(0.0, 0.60, -0.05)),
            (PULL + 0.45, v(0.10, 0.56, 0.0)),
            (PULL + 0.80, v(0.28, 0.50, 0.0)),
            (STUMBLE, v(0.14, 0.62, -0.12)),
            (STUMBLE + 0.45, v(0.0, 0.55, -0.36)),
            (ENTER + 0.35, v(0.0, 0.67, 0.0)),
        ]) + v(0.05 * struggle, 0.0, 0.0);
        let turned = smooth(PULL, PULL + 0.55, u) * FRAC_PI_2;
        let back = smooth(STUMBLE, STUMBLE + 0.7, u);
        // Facing out of the door, then back toward who did it (+z).
        let driver_yaw = turned * (1.0 - back);
        let seated_feet = [v(seat.x + 0.12, floor, seat.z + 0.52), v(seat.x - 0.12, floor, seat.z + 0.52)];
        let sill_z = seat.z + 0.05;
        // A high floor is already above the sill; a low one needs the knee up.
        let kick = (0.50 - floor * 0.45).max(0.14);
        let driver_feet = [
            foot(u, seated_feet[LEFT], &[
                (PULL, PULL + 0.64, v(out + 0.14, 0.0, sill_z + 0.14), kick),
                (STUMBLE + 0.10, STUMBLE + 0.40, v(out + 0.16, 0.0, sill_z - 0.52), 0.07),
                (STUMBLE + 0.75, ENTER + 0.20, v(landing.x + 0.16, 0.0, landing.z), 0.06),
            ]),
            foot(u, seated_feet[RIGHT], &[
                (PULL + 0.40, PULL + 1.14, v(out + 0.02, 0.0, sill_z - 0.18), kick + 0.04),
                (STUMBLE + 0.42, STUMBLE + 0.72, v(out - 0.02, 0.0, sill_z - 0.95), 0.07),
                (ENTER + 0.22, ENTER + 0.48, v(landing.x - 0.14, 0.0, landing.z), 0.05),
            ]),
        ];
        let mut driver = Body {
            pelvis: driver_pelvis,
            head: driver_pelvis + spine,
            yaw: driver_yaw,
            hands: [Vec3::ZERO; 2],
            feet: driver_feet,
            holds: [None; 2],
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
            let flail = smooth(STUMBLE, STUMBLE + 0.25, u) * (1.0 - smooth(STUMBLE + 0.6, ENTER + 0.2, u));
            let side = if hand == LEFT { 1.0 } else { -1.0 };
            driver.hands[hand] += (left(driver.yaw) * (side * 0.30) + v(0.0, 0.22, 0.0)) * flail;
        }

        // ---- the player ----
        let grab_at = v(handle.x + 0.40, 0.0, seat.z + 0.04);
        // Out of the driver's way while they pass to the rear.
        let aside = v(handle.x + 0.86, 0.0, seat.z + 0.02);
        let entry_t = smooth(0.0, 1.0, ((u - ENTER - 0.35) / (SIT - ENTER - 0.35)).clamp(0.0, 1.0));
        let player_entry = 0.32 + 0.68 * entry_t;
        let entering = u > ENTER + 0.35 && !stays;
        let sit = settling(player_entry);
        let player_yaw = -FRAC_PI_2 * (1.0 - if entering { sit } else { 0.0 });
        let stand = |p: Vec3| p + v(0.0, 0.92, 0.0);
        let station_pelvis = stand(station);
        let mut pelvis = path(u, &[
            (OPEN, station_pelvis),
            (GRAB - 0.10, station_pelvis),
            (PULL - 0.08, v(grab_at.x, 0.84, grab_at.z)),
            (PULL, v(grab_at.x, 0.84, grab_at.z)),
            (PULL + 0.45, v(grab_at.x + 0.26, 0.86, grab_at.z)),
            (STUMBLE - 0.15, v(aside.x, 0.90, aside.z)),
            (STUMBLE + 0.55, v(aside.x, 0.92, aside.z)),
            (ENTER + 0.35, station_pelvis),
        ]) + v(0.06 * struggle, -0.04 * struggle, 0.0);
        let mut spine = path(u, &[
            (OPEN, v(0.0, 0.67, 0.0)),
            (0.25, v(-0.12, 0.58, 0.10)),
            (0.55, v(-0.05, 0.62, 0.08)),
            (GRAB - 0.10, v(0.0, 0.67, 0.0)),
            (PULL - 0.08, v(-0.40, 0.48, 0.0)),
            (PULL, v(-0.40, 0.48, 0.0)),
            (PULL + 0.45, v(-0.30, 0.56, 0.0)),
            (STUMBLE - 0.15, v(-0.10, 0.66, 0.0)),
            (ENTER + 0.35, v(0.0, 0.67, 0.0)),
        ]) + v(0.12 * struggle, 0.0, 0.0);
        if entering {
            let from = station_pelvis;
            let to = v(seat.x, seat.y + 0.10, seat.z);
            pelvis = from.lerp(to, sit) + crossing(sit);
            let duck = smooth(0.32, 0.45, player_entry) * (1.0 - smooth(0.68, 0.86, player_entry));
            spine = v(0.0, 0.67 - 0.07 * sit, 0.0).lerp(v(0.14, 0.40, 0.10), duck);
        }
        // The near (left) foot plants first, the right follows; both stay put
        // under the pull and lift only to walk.
        let st = |p: Vec3, z: f32| v(p.x, 0.0, p.z + z);
        let player_start = [st(station, 0.13), st(station, -0.13)];
        let mut player_feet = [
            foot(u, player_start[LEFT], &[
                (GRAB - 0.05, PULL - 0.20, st(grab_at, 0.22), 0.07),
                (PULL + 0.20, PULL + 0.55, st(aside, 0.16), 0.08),
                (STUMBLE + 0.55, STUMBLE + 0.85, st(station, 0.13), 0.08),
            ]),
            foot(u, player_start[RIGHT], &[
                (GRAB + 0.10, PULL - 0.08, st(grab_at, -0.22), 0.07),
                (PULL + 0.55, PULL + 0.90, st(aside, -0.20), 0.08),
                (STUMBLE + 0.82, ENTER + 0.30, st(station, -0.13), 0.08),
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
        if locked {
            // Two hard yanks on a door that does not give.
            let yank = if t > 0.35 && t < 1.55 { (PI * (t - 0.35) / 0.6).sin().powi(2) } else { 0.0 };
            player.pelvis.x += 0.05 * yank;
            player.head.x += 0.09 * yank;
            player.reach(LEFT, t, [0.02, 0.30, 1.60, 1.95], handle_base);
        } else {
            player.reach(LEFT, t, [0.02, 0.30, 0.55, 0.85], door_base(handle_base, door));
        }
        if !stays {
            let arm = driver.shoulder(LEFT) - v(0.0, 0.10, 0.0);
            let collar = driver.pelvis.lerp(driver.head, 0.72) + forward(driver.yaw) * 0.10;
            let release = STUMBLE - 0.35 + extra;
            player.reach(LEFT, t, [GRAB, PULL - 0.04, release, release + 0.3], arm);
            player.reach(RIGHT, t, [GRAB + 0.1, PULL, release - 0.15, release + 0.15], collar);
            if self.resist == Resist::FightBack {
                // A hand planted on the player's chest, pushing.
                let chest = player.pelvis.lerp(player.head, 0.70) + forward(player.yaw) * 0.10;
                driver.holds[LEFT] = None;
                driver.reach(LEFT, t, [GRAB + 0.2, PULL + 0.05, PULL + extra - 0.2, PULL + extra + 0.15], chest);
            }
            // The inside pull, once the player is nearly in.
            let inner = handle_base.lerp(self.base(d.hinge), 0.60) + v(-0.14, -0.04, 0.0);
            let close = SIT + extra;
            if entering {
                player.reach(LEFT, t, [close - 0.95, close - 0.62, close - 0.42, close - 0.2], door_base(inner, door));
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
        } else if u < ENTER {
            Stage::Stumble
        } else {
            Stage::Enter
        };
        let driver_entry = 1.0 - smooth(PULL, STUMBLE, u);
        let mut scene = Scene {
            stage,
            player,
            driver,
            door,
            driver_entry: if stays { 1.0 } else { driver_entry },
            player_entry: if entering { player_entry } else { 0.32 * smooth(0.0, 0.5, t) },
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
        let root = |body: &Body, entry: f32| {
            let mid = body.feet[0].lerp(body.feet[1], 0.5).with_y(0.0);
            let sit = settling(entry);
            let outside = if sit > 0.0 { self.station().lerp(self.door.seat, sit) } else { mid };
            outside
        };
        let sit = settling(scene.player_entry);
        let player = root(&scene.player, scene.player_entry) + crossing(sit);
        // The driver leaves the seat for their own two feet, not the player's mark.
        let sit = settling(scene.driver_entry);
        let mid = scene.driver.feet[0].lerp(scene.driver.feet[1], 0.5).with_y(0.0);
        let driver = mid.lerp(self.door.seat, sit) + occupants::sill_offset(sit);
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
    }
}

#[cfg(test)]
#[path = "pull_out_tests.rs"]
mod tests;
