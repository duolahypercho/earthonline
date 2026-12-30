//! What the eye sees round a driven car, from the physics' own forces and slip
//! (never a scripted effect): skid marks (`--skid-marks`), tyre smoke
//! (`--tyre-smoke`), dust off unpaved ground (`--road-dust`), sparks where
//! metal drags (`--impact-sparks`) and tempered window glass breaking into
//! small cubes (`--glass-pieces`). All off by default. It is pure CPU state: it
//! reads wheels, hits and scrapes and gives the renderer quads.

use crate::impacts::Impacts;
use crate::vehicle::Vehicle;
use crate::world::CollisionWorld;
use glam::{DVec3, Vec2, Vec3};
use std::sync::atomic::{AtomicU8, Ordering};

pub const SKID: u8 = 1;
pub const SMOKE: u8 = 2;
pub const DUST: u8 = 4;
pub const SPARKS: u8 = 8;
pub const GLASS: u8 = 16;

const SWITCHES: [(&str, u8); 5] = [("skid-marks", SKID), ("tyre-smoke", SMOKE), ("road-dust", DUST), ("impact-sparks", SPARKS), ("glass-pieces", GLASS)];
static ON: AtomicU8 = AtomicU8::new(0);

/// `--skid-marks`, `--tyre-smoke`, `--road-dust`, `--impact-sparks`,
/// `--glass-pieces` and their `--no-` forms. False: not one of them.
pub fn switch(arg: &str) -> bool {
    let Some((bit, on)) = parse(arg) else { return false };
    if on {
        ON.fetch_or(bit, Ordering::Relaxed);
    } else {
        ON.fetch_and(!bit, Ordering::Relaxed);
    }
    true
}

fn parse(arg: &str) -> Option<(u8, bool)> {
    let (on, name) = match arg.strip_prefix("--no-") {
        Some(n) => (false, n),
        None => match arg.strip_prefix("--") {
            Some(n) => (true, n),
            None => return None,
        },
    };
    let &(_, bit) = SWITCHES.iter().find(|(n, _)| *n == name)?;
    Some((bit, on))
}

/// Resolve the same effect bits without mutating a running session.
pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> {
    let mask = args.iter().filter_map(|a| parse(a)).fold(0u8, |mask, (bit, on)| {
        if on { mask | bit } else { mask & !bit }
    });
    SWITCHES.into_iter().map(move |(name, bit)| (name, mask & bit != 0))
}

/// Whether the physics has to report what the cars strike (`impacts`).
pub fn wants_hits() -> bool {
    switches() & (SPARKS | GLASS) != 0
}

pub fn switches() -> u8 {
    ON.load(Ordering::Relaxed)
}

/// Sliding friction of a tyre on dry asphalt (0.7 to 0.9 in the accident
/// reconstruction tables).
const SLIDE_MU: f64 = 0.8;
/// The share of the friction power that goes into the tread's skin, and the
/// skin's heat capacity (J/K, under 0.1 kg of rubber at 1.8 kJ/kg K) and
/// cooling time. Model values: the car has no tyre temperature of its own.
const HEAT_SHARE: f64 = 0.5;
const SKIN_J_PER_K: f64 = 120.0;
const COOL_S: f64 = 4.0;
const AIR_C: f64 = 18.0;
/// Rubber starts to break down and fume at about 200 C.
const SMOKE_C: f64 = 200.0;
/// Below this slip a tyre neither marks nor smokes (it is still gripping).
const SLIDING_MPS: f64 = 1.5;
/// A passenger tyre's contact width.
const TREAD_M: f32 = 0.2;
/// Dust lifts off loose ground above this road speed.
const DUST_MPS: f64 = 3.0;
/// Metal dragging harder and faster than this throws sparks.
const SPARK_N: f64 = 500.0;
const SPARK_MPS: f64 = 1.5;
/// A side window holds in a slow knock; tempered glass goes all at once above
/// this closing speed (a model value). The laminated windscreen stays in one
/// sheet, so it throws nothing.
const GLASS_MPS: f64 = 4.5;

const MOST_PUFFS: usize = 1500;
const MOST_SPARKS: usize = 1200;
const MOST_CUBES: usize = 900;
const MOST_MARKS: usize = 6000;

/// One wheel as the last physics step left it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wheel {
    /// Where the tyre touches, and None in the air.
    pub contact: Option<DVec3>,
    pub load_n: f64,
    /// Tread speed against the road (spinning or locking).
    pub slip_mps: f64,
    /// The side slip's own speed over the ground (|v| sin of the slip angle).
    pub side_mps: f64,
    /// Not paved: earth, grass, sand, the gravel off the road's edge.
    pub loose: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub pos: DVec3,
    /// Out of what was struck, into the car.
    pub normal: DVec3,
    /// The car's own velocity.
    pub vel: DVec3,
    pub closing_mps: f64,
    pub impulse_ns: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Drag {
    pub pos: DVec3,
    pub vel: DVec3,
    pub force_n: f64,
    pub slide_mps: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Smoke,
    Dust,
    Spark,
    Cube,
}

#[derive(Clone, Copy, Debug)]
pub struct Particle {
    pub kind: Kind,
    pub pos: DVec3,
    pub vel: Vec3,
    pub age: f32,
    pub life: f32,
    pub size: f32,
    /// The ground under where it was born.
    pub ground: f64,
}

/// A stretch of rubber left on the road: the two ends' edges, and how dark.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub corners: [DVec3; 4],
    pub dark: f32,
}

/// The sun and sky the pieces are lit by, in the scene's linear units.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// Toward the key light.
    pub key_dir: Vec3,
    pub key: Vec3,
    pub sky: Vec3,
}

/// One corner of a quad: world position less `origin` (3), the round
/// falloff's coordinate (2; zero: a flat quad), premultiplied colour (4; alpha
/// 0 adds).
pub type Vertex = [f32; 9];

#[derive(Default)]
pub struct CarFx {
    pub particles: Vec<Particle>,
    pub marks: std::collections::VecDeque<Mark>,
    heat_c: [f64; 4],
    last: [Option<DVec3>; 4],
    due: [f64; 4],
    seed: u64,
}

impl CarFx {
    /// A number in 0..1, the same run after run.
    fn roll(&mut self) -> f32 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A direction anywhere on the sphere, lengthened by `by`.
    fn any(&mut self, by: f32) -> Vec3 {
        let (z, a) = (2.0 * self.roll() - 1.0, std::f32::consts::TAU * self.roll());
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * a.cos(), z, r * a.sin()) * by
    }

    fn room(&self, kind: Kind) -> bool {
        let most = match kind {
            Kind::Smoke | Kind::Dust => MOST_PUFFS,
            Kind::Spark => MOST_SPARKS,
            Kind::Cube => MOST_CUBES,
        };
        self.particles.iter().filter(|p| p.kind == kind).count() < most
    }

    /// `dt` seconds of one car's wheels: heat, marks, smoke and dust.
    pub fn wheels(&mut self, on: u8, wheels: &[Wheel; 4], car_vel: DVec3, dt: f64) {
        if !(dt > 0.0) {
            return;
        }
        let speed = car_vel.length();
        for (i, w) in wheels.iter().enumerate() {
            let slip = w.slip_mps.abs().hypot(w.side_mps);
            let power = if w.contact.is_some() { SLIDE_MU * w.load_n.max(0.0) * slip } else { 0.0 };
            let t = self.heat_c[i].max(AIR_C);
            self.heat_c[i] = t + dt * (HEAT_SHARE * power / SKIN_J_PER_K - (t - AIR_C) / COOL_S);
            let Some(at) = w.contact else {
                self.last[i] = None;
                continue;
            };
            let from = self.last[i].replace(at);
            let sliding = slip > SLIDING_MPS;
            // Rubber on paved ground: a mark from the last touch to this one
            // (a jump of more than 3 m is a new start, not a mark).
            if on & SKID != 0 && sliding && !w.loose {
                if let Some(from) = from.filter(|f| (0.02..3.0).contains(&f.distance(at))) {
                    let along = (at - from).normalize();
                    let side = along.cross(DVec3::Y).normalize_or_zero() * f64::from(TREAD_M) * 0.5;
                    let dark = (0.25 + 0.45 * ((slip - SLIDING_MPS) / 6.0).clamp(0.0, 1.0)) as f32;
                    if self.marks.len() >= MOST_MARKS {
                        self.marks.pop_front();
                    }
                    self.marks.push_back(Mark { corners: [from - side, from + side, at - side, at + side], dark });
                } else {
                    // wait for a full stride before the next mark
                    self.last[i] = from.filter(|f| f.distance(at) < 0.02).or(Some(at));
                }
            }
            let kind = if w.loose && on & DUST != 0 && speed > DUST_MPS {
                Kind::Dust
            } else if !w.loose && on & SMOKE != 0 && sliding && self.heat_c[i] > SMOKE_C {
                Kind::Smoke
            } else {
                continue;
            };
            // Puffs a second: with the heat over the fume point, or the speed.
            let rate = match kind {
                Kind::Smoke => ((self.heat_c[i] - SMOKE_C) / 8.0).clamp(4.0, 30.0),
                _ => (speed * 1.5).clamp(5.0, 40.0),
            };
            self.due[i] += rate * dt;
            while self.due[i] >= 1.0 {
                self.due[i] -= 1.0;
                if !self.room(kind) {
                    continue;
                }
                let jitter = self.any(0.25);
                let life = if kind == Kind::Smoke { 2.5 } else { 3.5 } * (0.7 + 0.6 * self.roll());
                let drag = car_vel.as_vec3() * if kind == Kind::Smoke { 0.15 } else { 0.35 };
                self.particles.push(Particle {
                    kind,
                    pos: at + DVec3::Y * 0.1 + jitter.as_dvec3() * 0.3,
                    vel: drag + jitter + Vec3::Y * 0.4,
                    age: 0.0,
                    life,
                    size: 0.18,
                    ground: at.y,
                });
            }
        }
    }

    /// One new collision: sparks off the metal, and a side window's glass.
    pub fn hit(&mut self, on: u8, hit: &Hit, ground: f64) {
        if on & SPARKS != 0 && hit.closing_mps > 2.0 {
            let n = (hit.impulse_ns / 100.0).clamp(10.0, 150.0) as usize;
            for _ in 0..n {
                self.spark(hit.pos, hit.vel.as_vec3() * 0.6 + hit.normal.as_vec3() * 2.0, hit.closing_mps as f32 * 0.6, ground);
            }
        }
        if on & GLASS != 0 && hit.closing_mps > GLASS_MPS {
            // at the windows' height over the road, out from the struck side
            let at = DVec3::new(hit.pos.x, hit.pos.y.max(ground + 1.0), hit.pos.z);
            for _ in 0..((hit.closing_mps * 25.0) as usize).min(350) {
                if !self.room(Kind::Cube) {
                    break;
                }
                let spread = self.any(1.8);
                let start = self.any(0.3);
                // tempered glass breaks into blunt pieces about 5 to 10 mm across
                let size = 0.004 + 0.004 * self.roll();
                self.particles.push(Particle {
                    kind: Kind::Cube,
                    pos: at + start.as_dvec3(),
                    vel: hit.vel.as_vec3() * 0.7 + hit.normal.as_vec3() + spread,
                    age: 0.0,
                    life: f32::INFINITY,
                    size,
                    ground,
                });
            }
        }
    }

    fn spark(&mut self, pos: DVec3, along: Vec3, spread: f32, ground: f64) {
        if !self.room(Kind::Spark) {
            return;
        }
        let by = spread.max(1.0) * (0.3 + 0.7 * self.roll());
        let mut vel = along + self.any(by);
        vel.y = vel.y.abs();
        let life = 0.15 + 0.5 * self.roll();
        self.particles.push(Particle { kind: Kind::Spark, pos, vel, age: 0.0, life, size: 0.006, ground });
    }

    /// `dt` seconds of metal dragging on something: sparks with the friction power.
    pub fn drag(&mut self, on: u8, drag: &Drag, ground: f64, dt: f64) {
        if on & SPARKS == 0 || drag.force_n < SPARK_N || drag.slide_mps < SPARK_MPS {
            return;
        }
        let n = (drag.force_n * drag.slide_mps * dt / 80.0).clamp(1.0, 30.0) as usize;
        for _ in 0..n {
            self.spark(drag.pos, drag.vel.as_vec3() * 0.6, drag.slide_mps as f32 * 0.35, ground);
        }
    }

    /// Move everything on by `dt` in the `wind`. Marks and glass stay.
    pub fn step(&mut self, wind: Vec3, dt: f64) {
        let h = dt as f32;
        for p in &mut self.particles {
            p.age += h;
            match p.kind {
                Kind::Smoke | Kind::Dust => {
                    // the air takes it: toward the wind, warm smoke rising, dust settling
                    let rise = if p.kind == Kind::Smoke { 0.6 } else { -0.05 };
                    let aim = wind + Vec3::Y * rise;
                    p.vel += (aim - p.vel) * (1.0 - (-h * 1.6).exp());
                    p.size += if p.kind == Kind::Smoke { 0.7 } else { 0.9 } * h;
                }
                Kind::Spark => p.vel.y -= 9.81 * h,
                Kind::Cube => {
                    if p.vel == Vec3::ZERO {
                        continue;
                    }
                    p.vel.y -= 9.81 * h;
                }
            }
            p.pos += p.vel.as_dvec3() * dt;
            if p.pos.y < p.ground + f64::from(p.size) * 0.5 && matches!(p.kind, Kind::Spark | Kind::Cube) {
                p.pos.y = p.ground + f64::from(p.size) * 0.5;
                let down = p.vel.y;
                p.vel = Vec3::new(p.vel.x * 0.55, -down * 0.3, p.vel.z * 0.55);
                if p.kind == Kind::Cube && down.abs() < 0.8 {
                    p.vel = Vec3::ZERO;
                }
            }
        }
        self.particles.retain(|p| p.age < p.life);
    }

    /// One frame of play or of a replay: `car`'s wheels and what `impacts` read
    /// while the physics ran `dt` seconds, in the `wind`; `loose(x, z)` says the
    /// ground there is not paved. Everything behind the switches.
    pub fn frame(
        &mut self,
        world: &CollisionWorld,
        car: Option<&Vehicle>,
        impacts: &Impacts,
        loose: impl Fn(f64, f64) -> bool,
        wind: Vec3,
        dt: f64,
    ) {
        let on = switches();
        if on == 0 {
            return;
        }
        if let Some(car) = car {
            let v = world.physics.bodies[car.body].linvel();
            let vel = DVec3::new(v.x.into(), v.y.into(), v.z.into());
            let speed = car.forward_speed(world).abs();
            let telemetry = car.telemetry(world).wheels;
            let mut wheels = [Wheel::default(); 4];
            for ((out, t), w) in wheels.iter_mut().zip(telemetry).zip(car.controller.wheels()) {
                let ray = w.raycast_info();
                let contact = ray.is_in_contact.then(|| {
                    let p = ray.contact_point_ws;
                    DVec3::new(p.x.into(), p.y.into(), p.z.into())
                });
                // (a slip angle of a near-standing car says nothing)
                let side = if speed > 2.0 { speed * t.slip_angle_rad.sin().abs() } else { 0.0 };
                *out = Wheel { contact, load_n: t.load_n, slip_mps: t.slip_mps, side_mps: side, loose: contact.is_some_and(|p| loose(p.x, p.z)) };
            }
            self.wheels(on, &wheels, vel, dt);
            let road = wheels.iter().filter_map(|w| w.contact.map(|c| c.y)).reduce(f64::min);
            let under = car.pose(world).0.y - 0.5;
            let ground = road.unwrap_or(under);
            for h in impacts.hits() {
                self.hit(on, &Hit { pos: h.pos, normal: h.normal, vel, closing_mps: h.closing_mps, impulse_ns: h.impulse_ns }, ground);
            }
            for s in impacts.scrapes() {
                self.drag(on, &Drag { pos: s.pos, vel: s.vel, force_n: s.force_n, slide_mps: s.slide_mps }, ground, dt);
            }
        }
        self.step(wind, dt);
    }

    pub fn is_empty(&self) -> bool {
        self.particles.is_empty() && self.marks.is_empty()
    }

    /// Quads (two triangles each) seen from `eye`, back to front: marks, the
    /// puffs' shadows on the road, then everything in the air.
    pub fn vertices(&self, eye: DVec3, light: Light, origin: DVec3, out: &mut Vec<Vertex>) {
        out.clear();
        let rel = |p: DVec3| (p - origin).as_vec3();
        let mut quad = |c: [Vec3; 4], round: f32, color: [f32; 4]| {
            let uv = [Vec2::new(-1.0, -1.0), Vec2::new(1.0, -1.0), Vec2::new(-1.0, 1.0), Vec2::new(1.0, 1.0)];
            for i in [0, 1, 2, 2, 1, 3] {
                let (p, r) = (c[i], uv[i] * round);
                out.push([p.x, p.y, p.z, r.x, r.y, color[0], color[1], color[2], color[3]]);
            }
        };
        let key = light.key_dir.normalize_or(Vec3::Y);
        let flat = light.key * key.y.max(0.0) + light.sky;
        for m in &self.marks {
            let c = m.corners.map(|p| rel(p + DVec3::Y * 0.015));
            // black rubber over the road: darkens what is there
            quad(c, 0.0, [0.0, 0.0, 0.0, m.dark]);
        }
        let fade = |p: &Particle| {
            let t = p.age / p.life;
            (1.0 - t) * (p.age / 0.15).min(1.0)
        };
        if key.y > 0.05 && light.key.max_element() > 0.0 {
            for p in self.particles.iter().filter(|p| matches!(p.kind, Kind::Smoke | Kind::Dust)) {
                let drop = (p.pos.y - p.ground) / f64::from(key.y);
                let at = p.pos - key.as_dvec3() * drop;
                let c = rel(DVec3::new(at.x, p.ground + 0.02, at.z));
                let r = p.size;
                let corners = [c + Vec3::new(-r, 0.0, -r), c + Vec3::new(r, 0.0, -r), c + Vec3::new(-r, 0.0, r), c + Vec3::new(r, 0.0, r)];
                quad(corners, 1.0, [0.0, 0.0, 0.0, 0.16 * fade(p)]);
            }
        }
        let mut air: Vec<&Particle> = self.particles.iter().collect();
        air.sort_by(|a, b| b.pos.distance_squared(eye).total_cmp(&a.pos.distance_squared(eye)));
        for p in air {
            let c = rel(p.pos);
            let view = (eye - p.pos).as_vec3().normalize_or(Vec3::Z);
            let right = Vec3::Y.cross(view).normalize_or(Vec3::X);
            let up = view.cross(right);
            let square = |r: Vec3, u: Vec3| [c - r - u, c + r - u, c - r + u, c + r + u];
            match p.kind {
                Kind::Smoke | Kind::Dust => {
                    let albedo = if p.kind == Kind::Smoke { Vec3::splat(0.55) } else { Vec3::new(0.35, 0.28, 0.2) };
                    // a puff scatters forward: brighter looking toward the sun
                    let forward = (-view).dot(key).max(0.0).powi(4);
                    let lit = albedo * (light.sky + light.key * (0.35 + 0.9 * forward)) / std::f32::consts::PI;
                    let a = fade(p) * if p.kind == Kind::Smoke { 0.4 } else { 0.3 };
                    quad(square(right * p.size, up * p.size), 1.0, [lit.x * a, lit.y * a, lit.z * a, a]);
                }
                Kind::Spark => {
                    // a streak along its flight, a 60th of a second long, glowing: it adds
                    let tail = p.vel * (1.0 / 60.0);
                    let across = tail.cross(view).normalize_or(up) * p.size;
                    let glow = Vec3::new(1.0, 0.55, 0.15) * flat.max_element().max(1.0) * 4.0 * (1.0 - p.age / p.life);
                    quad([c - tail - across, c - tail + across, c - across, c + across], 0.0, [glow.x, glow.y, glow.z, 0.0]);
                }
                Kind::Cube => {
                    // blunt green-grey glass, now and then catching the sun
                    let turn = (p.pos.x * 913.0 + p.pos.z * 547.0).sin() as f32;
                    let glint = if turn > 0.85 { light.key * 0.8 } else { Vec3::ZERO };
                    let lit = Vec3::new(0.35, 0.45, 0.42) * flat / std::f32::consts::PI + glint;
                    let a = 0.75;
                    quad(square(right * p.size * 0.5, up * p.size * 0.5), 0.0, [lit.x * a, lit.y * a, lit.z * a, a]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wheels(x: f64, slip: f64, loose: bool) -> [Wheel; 4] {
        std::array::from_fn(|i| Wheel { contact: Some(DVec3::new(x, 0.0, i as f64)), load_n: 3500.0, slip_mps: slip, side_mps: 0.0, loose })
    }

    fn drive(on: u8, slip: f64, loose: bool, seconds: f64) -> CarFx {
        let mut fx = CarFx::default();
        for i in 0..(seconds * 60.0) as usize {
            fx.wheels(on, &wheels(i as f64 * 0.2, slip, loose), DVec3::new(12.0, 0.0, 0.0), 1.0 / 60.0);
            fx.step(Vec3::ZERO, 1.0 / 60.0);
        }
        fx
    }

    #[test]
    fn a_gripping_tyre_leaves_nothing_and_a_sliding_one_marks_then_smokes() {
        let all = SKID | SMOKE | DUST;
        assert!(drive(all, 0.3, false, 3.0).is_empty());
        let brief = drive(all, 8.0, false, 0.5);
        assert!(!brief.marks.is_empty() && brief.particles.is_empty(), "marks at once, smoke only once hot");
        let long = drive(all, 8.0, false, 4.0);
        assert!(drive(all, 3.0, false, 8.0).particles.is_empty(), "a gentle slide marks but never gets hot enough");
        assert!(long.particles.iter().any(|p| p.kind == Kind::Smoke));
        assert!(drive(0, 8.0, false, 3.0).is_empty(), "every switch off draws nothing");
        let dirt = drive(all, 0.3, true, 1.0);
        assert!(dirt.marks.is_empty() && dirt.particles.iter().all(|p| p.kind == Kind::Dust) && !dirt.particles.is_empty());
    }

    #[test]
    fn a_hard_hit_sparks_and_breaks_a_window_and_the_glass_stays() {
        let mut fx = CarFx::default();
        let hit = |mps: f64| Hit { pos: DVec3::new(0.0, 0.6, 0.0), normal: DVec3::X, vel: DVec3::new(-mps, 0.0, 0.0), closing_mps: mps, impulse_ns: mps * 1500.0 };
        fx.hit(SPARKS | GLASS, &hit(1.0), 0.0);
        assert!(fx.is_empty());
        fx.hit(SPARKS | GLASS, &hit(10.0), 0.0);
        let count = |fx: &CarFx, k| fx.particles.iter().filter(|p| p.kind == k).count();
        assert!(count(&fx, Kind::Spark) > 50 && count(&fx, Kind::Cube) > 100);
        let cubes = count(&fx, Kind::Cube);
        for _ in 0..600 {
            fx.step(Vec3::ZERO, 1.0 / 60.0);
        }
        assert_eq!(count(&fx, Kind::Spark), 0);
        assert_eq!(count(&fx, Kind::Cube), cubes);
        assert!(fx.particles.iter().all(|p| (p.pos.y - p.ground).abs() < 0.05 && p.vel == Vec3::ZERO));
        let mut v = Vec::new();
        let light = Light { key_dir: Vec3::Y, key: Vec3::ONE, sky: Vec3::splat(0.3) };
        fx.vertices(DVec3::new(0.0, 1.6, 8.0), light, DVec3::ZERO, &mut v);
        assert_eq!(v.len(), cubes * 6);
    }
}
