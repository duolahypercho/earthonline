//! Lifts: a ride in the car between a lift's two stops (`world::LiftDef`,
//! from eo-landmarks access.rs through the host), as a passenger lift runs.
//!
//! On foot within reach of a stop, the interact action (`Action::Interact`,
//! E; the pad's Y) calls the car, which waits at the stop: its doors open
//! (`OPEN_S`), the body steps in to the car's middle and turns to face the
//! doors (`BOARD_S`), the doors close (`CLOSE_S`), the car travels to the
//! other stop on its rated speed and acceleration with the acceleration
//! eased in and out (`Travel`: no jolt), settles (`SETTLE_S`), the doors
//! open (`OPEN_S`) and the body steps out onto the stop (`EXIT_S`). Until the
//! body is in, interact again chooses another lift that serves the same
//! stop (a station's lift with three floors is three lifts: `retarget`).
//!
//! The ride is counted in fixed steps and reads no clock; the body is held
//! to the ride (the stick ignored) and moved every step. The ride is part of
//! the player's state, so a server runs it from the same input on the same
//! step, a correction carries it, and a rewind replays it (eo-net
//! `wire::write_player_state`).

use glam::DVec3;

use crate::world::{CollisionWorld, LiftDef};

/// The player's fixed step, s.
const STEP_S: f64 = 1.0 / 60.0;
/// A passenger lift's doors open in this, and close in `CLOSE_S`; a person steps in or out in `BOARD_S` and
/// `EXIT_S`; the car settles level before its doors open in `SETTLE_S` (INFERRED: the trade's door times for a
/// 1.1 m centre-opening door, about 1.5 s open and 2 s close).
pub const OPEN_S: f64 = 1.5;
pub const BOARD_S: f64 = 1.4;
pub const CLOSE_S: f64 = 2.0;
pub const SETTLE_S: f64 = 0.5;
pub const EXIT_S: f64 = 1.2;
/// The car stands behind its stop: the doors' line this far behind the stop's feet, the car's floor this deep
/// inside it (eo-landmarks access.rs, which draws it).
pub const SILL_M: f64 = eo_landmarks::access::CAR_SILL_M;
pub const CAR_DEPTH_M: f64 = eo_landmarks::access::CAR_DEPTH_M;
/// A stop's reach: horizontal distance and height from its feet (eo-landmarks `STOP_REACH_M`, `STOP_RISE_M`).
pub const REACH_M: f64 = 1.8;
pub const RISE_M: f64 = 2.0;
/// Coming down to a stop on the ground, the body is let go this far over the higher of the stop and the ground
/// provider's height, and settles onto what is there.
pub const DROP_M: f64 = 0.25;
/// Two lifts serve one stop when their stops are this close (a station's lift with three floors).
const SAME_STOP_M: f64 = 0.3;

/// A ride in progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiftRide {
    /// Index into the world's lifts.
    pub lift: u32,
    /// Riding up (from the bottom stop).
    pub up: bool,
    /// Steps since it started.
    pub step: u32,
}

/// What the interface says near a stop, or in the car while its doors are open (another floor to choose).
#[derive(Clone, Debug, PartialEq)]
pub struct LiftPrompt {
    /// The floor the ride goes to.
    pub to: String,
    pub up: bool,
}

fn steps(s: f64) -> u32 {
    (s / STEP_S).round() as u32
}

/// The car's travel between two stops `distance` apart at `speed` (m/s, rated) and `accel` (m/s², the
/// acceleration's peak): the speed eases up over a ramp (a smoothstep: its acceleration a smooth bell, never a
/// jolt), cruises, and eases down; a short ride never reaches the rated speed.
#[derive(Clone, Copy, Debug)]
pub struct Travel {
    distance: f64,
    v: f64,
    ramp: f64,
    cruise: f64,
}

impl Travel {
    pub fn new(distance: f64, speed: f64, accel: f64) -> Self {
        let distance = distance.max(0.0);
        // a smoothstep speed ramp of T seconds peaks at 1.5 v / T: T = 1.5 v / a, covering v T / 2
        let mut v = speed.max(0.05);
        let a = accel.max(0.05);
        if 1.5 * v * v / a > distance {
            v = (distance * a / 1.5).sqrt().max(1e-6);
        }
        let ramp = 1.5 * v / a;
        let cruise = ((distance - v * ramp) / v).max(0.0);
        Self { distance, v, ramp, cruise }
    }

    /// The travel's duration, s.
    pub fn duration(&self) -> f64 {
        if self.distance <= 1e-9 { 0.0 } else { 2.0 * self.ramp + self.cruise }
    }

    /// The distance gone at `t` seconds.
    pub fn at(&self, t: f64) -> f64 {
        if self.distance <= 1e-9 {
            return 0.0;
        }
        let (v, r) = (self.v, self.ramp);
        let ease = |x: f64| x * x * x - x * x * x * x * 0.5; // the smoothstep's integral
        let t = t.clamp(0.0, self.duration());
        let s = if t < r {
            v * r * ease(t / r)
        } else if t < r + self.cruise {
            v * r * 0.5 + v * (t - r)
        } else {
            let x = (t - r - self.cruise) / r;
            v * r * 0.5 + v * self.cruise + v * r * (x - ease(x))
        };
        s.min(self.distance)
    }

    /// The speed at `t`, m/s.
    pub fn speed(&self, t: f64) -> f64 {
        if self.distance <= 1e-9 || t <= 0.0 || t >= self.duration() {
            return 0.0;
        }
        let (v, r) = (self.v, self.ramp);
        let smooth = |x: f64| x * x * (3.0 - 2.0 * x);
        if t < r {
            v * smooth(t / r)
        } else if t < r + self.cruise {
            v
        } else {
            v * (1.0 - smooth((t - r - self.cruise) / r))
        }
    }
}

/// The steps each phase of a ride ends on.
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    pub open: u32,
    pub board: u32,
    pub close: u32,
    pub travel: u32,
    pub settle: u32,
    pub open2: u32,
    pub exit: u32,
}

/// Forward from a yaw (the player's convention: (sin yaw, 0, cos yaw)).
fn forward(yaw: f64) -> DVec3 {
    DVec3::new(yaw.sin(), 0.0, yaw.cos())
}

/// The car's floor middle at a stop (`top`: the top stop): behind the stop, its doors facing the stop's way.
pub fn car_at(l: &LiftDef, top: bool) -> DVec3 {
    let (feet, yaw) = if top { (l.top, l.top_yaw) } else { (l.bottom, l.bottom_yaw) };
    feet - forward(yaw) * (SILL_M + CAR_DEPTH_M * 0.5)
}

/// The car's travel on a ride on `l`.
pub fn travel(l: &LiftDef) -> Travel {
    Travel::new((car_at(l, true) - car_at(l, false)).length(), l.speed, l.accel)
}

/// The steps each phase of a ride on `l` ends on.
pub fn phases(l: &LiftDef) -> Phases {
    let open = steps(OPEN_S);
    let board = open + steps(BOARD_S);
    let close = board + steps(CLOSE_S);
    let travel = close + steps(travel(l).duration()).max(1);
    let settle = travel + steps(SETTLE_S);
    let open2 = settle + steps(OPEN_S);
    let exit = open2 + steps(EXIT_S);
    Phases { open, board, close, travel, settle, open2, exit }
}

/// The steps a ride on `l` takes.
pub fn ride_steps(l: &LiftDef) -> u32 {
    phases(l).exit
}

/// The lift whose stop `feet` stand at, and whether it goes up from there:
/// the nearest stop in reach, first lift first on a tie.
pub fn stop_near(lifts: &[LiftDef], feet: DVec3) -> Option<(usize, bool)> {
    let mut best: Option<(usize, bool, f64)> = None;
    for (i, l) in lifts.iter().enumerate() {
        for (stop, up) in [(l.bottom, true), (l.top, false)] {
            let d = (feet.x - stop.x).hypot(feet.z - stop.z);
            if d <= REACH_M && (feet.y - stop.y).abs() <= RISE_M && best.is_none_or(|b| d < b.2) {
                best = Some((i, up, d));
            }
        }
    }
    best.map(|b| (b.0, b.1))
}

/// The floor a ride on lift `i` from its bottom (`up`) or its top goes to.
pub fn prompt(lifts: &[LiftDef], i: usize, up: bool) -> LiftPrompt {
    let l = &lifts[i];
    LiftPrompt { to: if up { l.name.clone() } else { l.bottom_name.clone() }, up }
}

/// While the body is not yet in the car, another lift serving the stop the ride leaves (the next in the list
/// after this one, round), and the way it goes from there.
pub fn retarget(lifts: &[LiftDef], ride: LiftRide) -> Option<LiftRide> {
    let l = lifts.get(ride.lift as usize)?;
    if ride.step >= phases(l).board {
        return None;
    }
    let from = if ride.up { l.bottom } else { l.top };
    let n = lifts.len();
    (1..n).map(|k| (ride.lift as usize + k) % n).find_map(|j| {
        let m = &lifts[j];
        if (m.bottom - from).length() <= SAME_STOP_M {
            Some(LiftRide { lift: j as u32, up: true, step: ride.step })
        } else if (m.top - from).length() <= SAME_STOP_M {
            Some(LiftRide { lift: j as u32, up: false, step: ride.step })
        } else {
            None
        }
    })
}

/// Where a ride leaves the body (feet) and the yaw it faces.
pub fn arrival(world: &CollisionWorld, l: &LiftDef, up: bool) -> (DVec3, f64) {
    if up {
        (l.top + DVec3::Y * 0.02, l.top_yaw)
    } else {
        let g = world.ground.ground_y(l.bottom.x, l.bottom.z);
        (DVec3::new(l.bottom.x, l.bottom.y.max(g) + DROP_M, l.bottom.z), l.bottom_yaw)
    }
}

/// The car on a ride at its step: where its floor's middle is, the way its doors face, how far its doors are
/// open (0 shut, 1 open) and its speed (m/s, up positive).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarState {
    pub centre: DVec3,
    pub yaw: f64,
    pub doors: f64,
    pub speed: f64,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The car of `l` on `ride` at its step.
pub fn car_state(l: &LiftDef, ride: LiftRide) -> CarState {
    let p = phases(l);
    let (from, to) = (car_at(l, !ride.up), car_at(l, ride.up));
    let (from_yaw, to_yaw) = if ride.up { (l.bottom_yaw, l.top_yaw) } else { (l.top_yaw, l.bottom_yaw) };
    let s = ride.step;
    let frac = |a: u32, b: u32| if b > a { s.saturating_sub(a) as f64 / (b - a) as f64 } else { 1.0 };
    if s < p.close {
        let doors = if s < p.open { smooth(frac(0, p.open)) } else if s < p.board { 1.0 } else { 1.0 - smooth(frac(p.board, p.close)) };
        CarState { centre: from, yaw: from_yaw, doors, speed: 0.0 }
    } else if s < p.travel {
        let tr = travel(l);
        let dir = (to - from).normalize_or_zero();
        let t = (s - p.close) as f64 * STEP_S;
        CarState { centre: from + dir * tr.at(t), yaw: from_yaw, doors: 0.0, speed: tr.speed(t) * dir.y.signum() }
    } else {
        let doors = if s < p.settle { 0.0 } else if s < p.open2 { smooth(frac(p.settle, p.open2)) } else { 1.0 };
        CarState { centre: to, yaw: to_yaw, doors, speed: 0.0 }
    }
}

/// The shortest turn from `a` to `b`.
fn turn(a: f64, b: f64) -> f64 {
    let d = (b - a).rem_euclid(std::f64::consts::TAU);
    if d > std::f64::consts::PI { d - std::f64::consts::TAU } else { d }
}

/// The body on `ride` after its step: where its feet go and the yaw it faces, from where they were (`feet`,
/// `yaw`): held while the doors open, stepping in (a share of the way left each step, so it ends in the car's
/// middle facing its doors), carried with the car, turning to the doors as they open, stepping out onto the stop.
pub fn body(world: &CollisionWorld, l: &LiftDef, ride: LiftRide, feet: DVec3, yaw: f64) -> (DVec3, f64) {
    let p = phases(l);
    let s = ride.step;
    let car = car_state(l, ride).centre + DVec3::Y * 0.02;
    let toward = |target: DVec3, target_yaw: f64, end: u32| {
        let left = (end + 1 - s) as f64;
        (feet + (target - feet) / left, yaw + turn(yaw, target_yaw) / left)
    };
    if s <= p.open {
        (feet, yaw)
    } else if s <= p.board {
        toward(car, if ride.up { l.bottom_yaw } else { l.top_yaw }, p.board)
    } else if s <= p.travel {
        (car, yaw)
    } else if s <= p.open2 {
        toward(car, if ride.up { l.top_yaw } else { l.bottom_yaw }, p.open2)
    } else if s < p.exit {
        let (out, out_yaw) = arrival(world, l, ride.up);
        toward(out, out_yaw, p.exit)
    } else {
        arrival(world, l, ride.up)
    }
}

/// The rider on `ride` without a world (a host's camera on a ride, eo-app's clip bench): at the stop while the
/// doors open, stepping in on an eased path, carried, turning to the doors as they open, stepping out onto the
/// stop; the play step's own path (`body`) eases from wherever the body stands.
pub fn rider(l: &LiftDef, ride: LiftRide) -> (DVec3, f64) {
    let p = phases(l);
    let s = ride.step;
    let car = car_state(l, ride).centre;
    let (from, from_yaw) = if ride.up { (l.bottom, l.bottom_yaw) } else { (l.top, l.top_yaw) };
    let (to, to_yaw) = if ride.up { (l.top, l.top_yaw) } else { (l.bottom, l.bottom_yaw) };
    let frac = |a: u32, b: u32| smooth(if b > a { s.saturating_sub(a) as f64 / (b - a) as f64 } else { 1.0 });
    // facing the doors from the stop, the car's way in (the stop's yaw turned round)
    let facing_in = from_yaw + std::f64::consts::PI;
    if s <= p.open {
        (from, facing_in)
    } else if s <= p.board {
        let x = frac(p.open, p.board);
        (from + (car - from) * x, facing_in + turn(facing_in, from_yaw) * x)
    } else if s <= p.settle {
        (car, from_yaw)
    } else if s <= p.open2 {
        (car, from_yaw + turn(from_yaw, to_yaw) * frac(p.settle, p.open2))
    } else {
        (car + (to - car) * frac(p.open2, p.exit), to_yaw)
    }
}

/// The screen's darkness on a ride: none (the ride is seen from the car). Kept for the hosts' fade.
pub fn fade(_ride: Option<LiftRide>) -> f64 {
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_travel_eases_in_and_out_within_its_rated_speed_and_acceleration() {
        for (d, v, a) in [(13.2, 0.75, 0.6), (2.0, 1.0, 1.0), (180.0, 6.0, 1.0)] {
            let tr = Travel::new(d, v, a);
            let n = (tr.duration() / STEP_S).ceil() as usize;
            let (mut last_s, mut last_v) = (0.0, 0.0);
            for k in 1..=n {
                let t = k as f64 * STEP_S;
                let (s, sp) = (tr.at(t), tr.speed(t));
                assert!(s >= last_s - 1e-9 && sp <= v + 1e-9, "{d} m: at {t:.2} s {s:.3} m {sp:.3} m/s");
                assert!((sp - last_v).abs() / STEP_S <= a * 1.02, "{d} m: {:.3} m/s² at {t:.2} s", (sp - last_v) / STEP_S);
                (last_s, last_v) = (s, sp);
            }
            assert!((tr.at(tr.duration()) - d).abs() < 1e-9 && tr.speed(tr.duration()) == 0.0);
            // the speed is the distance's slope
            let t = tr.duration() * 0.37;
            assert!(((tr.at(t + 1e-4) - tr.at(t - 1e-4)) / 2e-4 - tr.speed(t)).abs() < 1e-3);
        }
        // a long ride cruises at its rated speed: 180 m at 6 m/s takes the cruise and the two ramps
        let tr = Travel::new(180.0, 6.0, 1.0);
        assert!((tr.duration() - (180.0 / 6.0 + 1.5 * 6.0 / 1.0)).abs() < 1e-9, "{}", tr.duration());
    }
}
