//! (`--train-boarding`, off by default) A standing train is walked into, ridden
//! and walked out of. No key: a body that walks through an open doorway is
//! aboard.
//!
//! - A car's inside is read off its own mesh ([`CarShell::from_triangles`]):
//!   the doorways and the floor from the door leaves, the walls from the leaves'
//!   plane, seats and partitions from whatever the mesh has between knee and
//!   chest.
//! - Aboard, the body's place is kept in the car's frame and the world sees it
//!   through the pose the car is drawn with that frame ([`CarPose`]), so it
//!   stays put through curves and slopes and cannot shake against the car.
//! - Doors that close on a body in a doorway move it wholly in or wholly out.
//!
//! The pattern is the lift cab's (`lift.rs`): no physics body, no forces.

use glam::{DQuat, DVec3, Vec3};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);
pub const SWITCHES: [&str; 2] = ["--train-boarding", "--no-train-boarding"];

/// Handles the switch; false: not this module's.
pub fn accepts(arg: &str) -> bool {
    if !SWITCHES.contains(&arg) {
        return false;
    }
    ON.store(arg == SWITCHES[0], Ordering::Relaxed);
    true
}

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The body's half width in a car, m: people turn their shoulders in an aisle,
/// so less than the street capsule's 0.35.
pub const BODY_R: f64 = 0.2;
/// Doors this far open (0..1) let a body through.
pub const PASS: f32 = 0.8;
/// How fast closing doors move a body clear, m/s.
const CLEAR_MPS: f64 = 1.5;
/// How far outside the leaves' plane the doorway still takes a body in (the
/// platform's gap and the sill), m.
const REACH_OUT_M: f64 = 0.5;
/// The leaves' plane to the inner wall, m.
pub const WALL_M: f64 = 0.1;
/// Grid cell of the inside, m.
const CELL_M: f64 = 0.06;
/// What stands between these heights over the floor blocks a body.
const BLOCK_LOW_M: f32 = 0.35;
const BLOCK_HIGH_M: f32 = 1.2;

/// One doorway: along the car, and on which side (+1: local +x).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Doorway {
    pub z0: f64,
    pub z1: f64,
    pub side: f64,
}

impl Doorway {
    pub fn middle(&self) -> f64 {
        0.5 * (self.z0 + self.z1)
    }
}

/// A car as a body meets it, in the car's frame (+z along, y = 0 the railhead).
#[derive(Debug, Default)]
pub struct CarShell {
    /// The door leaves' plane, either side.
    pub half_width: f64,
    pub half_length: f64,
    pub floor: f64,
    /// The leaves' foot: under the floor where a plug door covers steps.
    pub sill: f64,
    pub doors: Vec<Doorway>,
    nx: usize,
    nz: usize,
    blocked: Vec<bool>,
}

impl CarShell {
    /// From a car's triangles and, for each, whether it is a door leaf. None:
    /// no leaves, so no way in.
    pub fn from_triangles(triangles: impl IntoIterator<Item = ([Vec3; 3], bool)>) -> Option<Self> {
        let (mut leaves, mut rest) = (vec![], vec![]);
        for (t, leaf) in triangles {
            if leaf { leaves.push(t) } else { rest.push(t) }
        }
        let all = leaves.iter().flatten();
        let half_width = f64::from(all.clone().map(|v| v.x.abs()).fold(0.0, f32::max));
        let sill = all.map(|v| v.y).fold(f32::INFINITY, f32::min);
        if leaves.is_empty() || half_width < 0.5 {
            return None;
        }
        let floor = f64::from(floor_of(&rest, sill, half_width as f32));
        let ends = rest.iter().flatten().map(|v| v.z.abs()).fold(0.0, f32::max);
        let half_length = f64::from(ends) - 0.25;
        let mut doors = vec![];
        for side in [1.0f64, -1.0] {
            let mut spans: Vec<(f64, f64)> = leaves
                .iter()
                .filter(|t| f64::from(t[0].x) * side > 0.0)
                .map(|t| (f64::from(t[0].z.min(t[1].z).min(t[2].z)), f64::from(t[0].z.max(t[1].z).max(t[2].z))))
                .collect();
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut merged: Vec<(f64, f64)> = vec![];
            for (a, b) in spans {
                match merged.last_mut() {
                    Some(m) if a <= m.1 + 0.08 => m.1 = m.1.max(b),
                    _ => merged.push((a, b)),
                }
            }
            doors.extend(merged.into_iter().filter(|(a, b)| b - a > 2.0 * BODY_R).map(|(z0, z1)| Doorway { z0, z1, side }));
        }
        let nx = ((2.0 * half_width) / CELL_M).ceil() as usize;
        let nz = ((2.0 * half_length) / CELL_M).ceil() as usize;
        let mut shell = Self { half_width, half_length, floor, sill: f64::from(sill), doors, nx, nz, blocked: vec![false; nx * nz] };
        let (low, high) = (floor as f32 + BLOCK_LOW_M, floor as f32 + BLOCK_HIGH_M);
        for t in &rest {
            if t.iter().all(|v| v.y < low) || t.iter().all(|v| v.y > high) {
                continue;
            }
            let longest = (t[1] - t[0]).length().max((t[2] - t[0]).length()).max((t[2] - t[1]).length());
            let n = ((f64::from(longest) / (0.5 * CELL_M)).ceil() as usize).clamp(1, 600);
            for i in 0..=n {
                for j in 0..=n - i {
                    let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                    let p = t[0] + (t[1] - t[0]) * u + (t[2] - t[0]) * v;
                    if p.y >= low && p.y <= high && let Some(k) = shell.cell(p.x.into(), p.z.into()) {
                        shell.blocked[k] = true;
                    }
                }
            }
        }
        // the step inside each doorway is clear
        for d in shell.doors.clone() {
            let mut z = d.z0 + 0.05;
            while z < d.z1 - 0.05 {
                let mut x = half_width - 0.45;
                while x < half_width {
                    if let Some(k) = shell.cell(x * d.side, z) {
                        shell.blocked[k] = false;
                    }
                    x += 0.5 * CELL_M;
                }
                z += 0.5 * CELL_M;
            }
        }
        Some(shell)
    }

    fn cell(&self, x: f64, z: f64) -> Option<usize> {
        let i = ((x + self.half_width) / CELL_M).floor();
        let k = ((z + self.half_length) / CELL_M).floor();
        (i >= 0.0 && k >= 0.0 && (i as usize) < self.nx && (k as usize) < self.nz).then(|| k as usize * self.nx + i as usize)
    }

    /// The doorway a body at (x, z) stands square to on the open side `open`.
    pub fn doorway(&self, x: f64, z: f64, open: f64) -> Option<&Doorway> {
        self.doors.iter().find(|d| d.side == open && x * d.side > 0.0 && z >= d.z0 + BODY_R * 0.6 && z <= d.z1 - BODY_R * 0.6)
    }

    /// Whether a body may stand at (x, z) aboard, the doors of side `open`
    /// open (0: all shut).
    pub fn stands(&self, x: f64, z: f64, open: f64) -> bool {
        if self.doorway(x, z, open).is_some() && x * open > self.half_width - WALL_M - BODY_R - 0.05 {
            return x * open <= self.half_width + REACH_OUT_M;
        }
        if x.abs() > self.half_width - WALL_M - BODY_R || z.abs() > self.half_length - BODY_R {
            return false;
        }
        [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)]
            .iter()
            .all(|(dx, dz)| self.cell(x + dx * BODY_R, z + dz * BODY_R).is_none_or(|k| !self.blocked[k]))
    }

    /// The clear floor nearest the middle of doorway `d`, inside it.
    pub fn inside_of(&self, d: &Doorway) -> (f64, f64) {
        ((self.half_width - WALL_M - BODY_R - 0.08) * d.side, d.middle())
    }
}

/// A car as it is drawn this frame.
#[derive(Clone, Debug)]
pub struct CarPose {
    pub id: u64,
    pub shell: Arc<CarShell>,
    /// The drawn instance's place and turn.
    pub origin: DVec3,
    pub rotation: DQuat,
    /// How far the doors stand open, 0..1, signed by the local side they are on.
    pub doors: f32,
    pub speed: f32,
}

impl CarPose {
    pub fn to_local(&self, p: DVec3) -> DVec3 {
        self.rotation.inverse() * (p - self.origin)
    }

    pub fn to_world(&self, p: DVec3) -> DVec3 {
        self.origin + self.rotation * p
    }

    pub fn heading(&self) -> f64 {
        let f = self.rotation * DVec3::Z;
        f.x.atan2(f.z)
    }

    /// The side whose doors let a body through (0: none).
    pub fn open_side(&self) -> f64 {
        if self.doors.abs() >= PASS { f64::from(self.doors.signum()) } else { 0.0 }
    }
}

/// The body aboard a car, in the car's frame.
#[derive(Clone, Debug)]
pub struct Aboard {
    pub car: CarPose,
    pub local: DVec3,
    /// Before the newest step, for drawing between steps.
    pub before: DVec3,
}

impl Aboard {
    pub fn feet(&self) -> DVec3 {
        self.car.to_world(self.local)
    }

    /// One step: `wish` is the walk this step would take on the street (world,
    /// level). Returns false once the body has stepped off.
    pub fn step(&mut self, wish: DVec3, dt: f64) -> bool {
        self.before = self.local;
        let shell = self.car.shell.clone();
        let d = self.car.rotation.inverse() * wish;
        let open = self.car.open_side();
        let (x, z) = (self.local.x, self.local.z);
        self.local.y = shell.floor;
        // doors closing on a body in the doorway: wholly in or wholly out
        let clear = shell.half_width - WALL_M - BODY_R;
        if open == 0.0 && x.abs() > clear {
            let out = x.abs() > shell.half_width && self.car.speed.abs() < 0.05;
            let goal = if out { shell.half_width + BODY_R + 0.05 } else { clear - 0.02 };
            let step = (goal - x.abs()).clamp(-CLEAR_MPS * dt, CLEAR_MPS * dt);
            self.local.x = x.signum() * (x.abs() + step);
            return !(out && self.local.x.abs() >= goal - 1e-6);
        }
        // whole move, else along the wall
        for (nx, nz) in [(x + d.x, z + d.z), (x, z + d.z), (x + d.x, z)] {
            if shell.stands(nx, nz, open) || !shell.stands(x, z, open) {
                (self.local.x, self.local.z) = (nx.clamp(-shell.half_width - REACH_OUT_M, shell.half_width + REACH_OUT_M), nz);
                break;
            }
        }
        // past the leaves' plane and still going out: off the train
        !(open != 0.0 && self.local.x * open > shell.half_width + 0.25 && d.x * open > 0.0)
    }
}

/// A body on the street or platform that walks into an open doorway this step
/// (`wish`: its world move). `radius`: its street capsule's.
pub fn board(cars: &[CarPose], feet: DVec3, wish: DVec3) -> Option<Aboard> {
    cars.iter().find_map(|car| {
        let open = car.open_side();
        if open == 0.0 {
            return None;
        }
        let shell = &car.shell;
        let p = car.to_local(feet);
        let d = car.rotation.inverse() * wish;
        let out = p.x * open;
        let inward = d.x * open < -1e-5;
        // from a platform at the floor, or from the street at a car's steps
        (inward && p.y > shell.sill - 0.45 && p.y < shell.floor + 0.45 && out > shell.half_width - 0.1 && out < shell.half_width + REACH_OUT_M + BODY_R && shell.doorway(p.x, p.z, open).is_some())
            .then(|| {
                let local = DVec3::new(p.x, shell.floor, p.z);
                Aboard { car: car.clone(), local, before: local }
            })
    })
}

/// A body outside keeps out of every car's sides and ends; the way in is
/// [`board`]. Returns the feet pushed clear.
pub fn keep_out(cars: &[CarPose], feet: DVec3, radius: f64) -> DVec3 {
    let mut at = feet;
    for car in cars {
        let shell = &car.shell;
        let mut p = car.to_local(at);
        if p.y < shell.floor - 1.2 || p.y > shell.floor + 2.0 {
            continue;
        }
        let (wide, long) = (shell.half_width + radius, shell.half_length + 0.25 + radius);
        if p.x.abs() >= wide || p.z.abs() >= long {
            continue;
        }
        // in an open doorway the body may come up to the step
        if shell.doorway(p.x, p.z, car.open_side()).is_some() && p.x.abs() > shell.half_width - 0.1 {
            continue;
        }
        if wide - p.x.abs() <= long - p.z.abs() {
            p.x = wide * if p.x < 0.0 { -1.0 } else { 1.0 };
        } else {
            p.z = long * if p.z < 0.0 { -1.0 } else { 1.0 };
        }
        at = car.to_world(p);
    }
    at
}

/// The saloon floor: the highest level sheet, at least half as large as the
/// largest, within 0.7 m above the leaves' foot (`sill`; a plug door reaches
/// below the floor to cover the step). The leaves' foot where there is none.
fn floor_of(triangles: &[[Vec3; 3]], sill: f32, half_width: f32) -> f32 {
    const BIN_M: f32 = 0.02;
    let mut area = [0.0f32; 40];
    for t in triangles {
        let n = (t[1] - t[0]).cross(t[2] - t[0]);
        // (under the aisle: a seat's pan does not reach the car's middle)
        let (left, right) = (t[0].x.min(t[1].x).min(t[2].x), t[0].x.max(t[1].x).max(t[2].x));
        let level = n.y.abs() > 0.99 * n.length() && left <= 0.3 && right >= -0.3 && left > -half_width - 0.05 && right < half_width + 0.05;
        let bin = ((t[0].y - sill + 0.1) / BIN_M).floor();
        if level && bin >= 0.0 && (bin as usize) < area.len() {
            area[bin as usize] += 0.5 * n.length();
        }
    }
    let most = area.iter().copied().fold(0.0, f32::max);
    match area.iter().rposition(|&a| most > 1.0 && a >= 0.5 * most) {
        Some(i) => {
            let y = sill - 0.1 + i as f32 * BIN_M;
            triangles.iter().flatten().map(|v| v.y).filter(|&v| v >= y - 0.001 && v <= y + BIN_M + 0.001).fold(y, f32::max)
        }
        None => sill,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A car of 2.6 by 16 m with one door each side and a bench along part of one.
    fn shell() -> Arc<CarShell> {
        let quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, leaf: bool| [([a, b, c], leaf), ([a, c, d], leaf)];
        let wall = |x: f32, z0: f32, z1: f32, y1: f32, leaf| quad(Vec3::new(x, 1.0, z0), Vec3::new(x, 1.0, z1), Vec3::new(x, y1, z1), Vec3::new(x, y1, z0), leaf);
        let mut tris = vec![];
        for x in [-1.3, 1.3] {
            tris.extend(wall(x, -0.7, 0.7, 3.0, true));
            tris.extend(wall(x, -8.0, -0.7, 3.0, false));
            tris.extend(wall(x, 0.7, 8.0, 3.0, false));
        }
        tris.extend(quad(Vec3::new(0.5, 1.45, 2.0), Vec3::new(1.2, 1.45, 2.0), Vec3::new(1.2, 1.45, 4.0), Vec3::new(0.5, 1.45, 4.0), false));
        Arc::new(CarShell::from_triangles(tris).unwrap())
    }

    fn car(doors: f32) -> CarPose {
        CarPose { id: 1, shell: shell(), origin: DVec3::new(100.0, -8.0, 50.0), rotation: DQuat::from_rotation_y(0.7), doors, speed: 0.0 }
    }

    #[test]
    fn a_cars_inside_is_read_from_its_triangles() {
        let s = shell();
        assert!((s.half_width - 1.3).abs() < 1e-3 && (s.floor - 1.0).abs() < 1e-3 && (s.half_length - 7.75).abs() < 1e-3);
        assert_eq!(s.doors.len(), 2);
        assert!(s.stands(0.0, 3.0, 0.0), "the aisle");
        assert!(!s.stands(0.85, 3.0, 0.0), "the bench");
        assert!(!s.stands(1.25, 0.0, 0.0) && s.stands(1.25, 0.0, 1.0) && !s.stands(1.25, 5.0, 1.0), "through the open doorway only");
    }

    /// In by an open door only; closing doors never leave a body in the leaves.
    #[test]
    fn boarding_takes_an_open_door_and_closing_doors_clear_it() {
        let at = |c: &CarPose, x: f64| c.to_world(DVec3::new(x, 1.0, 0.0));
        let toward = |c: &CarPose, v: f64| c.rotation * DVec3::new(v, 0.0, 0.0);
        let shut = car(0.0);
        assert!(board(&[shut.clone()], at(&shut, 1.6), toward(&shut, -0.03)).is_none());
        let pushed = keep_out(&[shut.clone()], at(&shut, 1.4), 0.35);
        assert!((shut.to_local(pushed).x - 1.65).abs() < 1e-6, "kept outside");
        let open = car(1.0);
        assert!(board(&[open.clone()], at(&open, -1.6), toward(&open, 0.03)).is_none(), "the far side is shut");
        for (start, ends_inside) in [(1.15, true), (1.5, false)] {
            let mut aboard = board(&[car(1.0)], at(&open, 1.6), toward(&open, -0.03)).expect("aboard");
            aboard.local.x = start;
            aboard.car.doors = 0.4;
            let mut on = true;
            for _ in 0..120 {
                on = on && aboard.step(DVec3::ZERO, 1.0 / 60.0);
            }
            assert_eq!(on, ends_inside);
            let x = aboard.local.x;
            assert!(if on { x < 1.3 - WALL_M - BODY_R } else { x > 1.3 + BODY_R }, "{x}");
        }
    }
}
