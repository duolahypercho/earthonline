//! (`vehicle/all` `crash_crumple`, `--crash-crumple`; off by default, with `--car-damage`) A car
//! that hits something folds up against it. Without this a car is a rigid box: 40 km/h ends in
//! one 60 Hz step and every blow gives back a twentieth of its speed.
//!
//! - **The front gives.** The contact lets the body go on into what it hit by as much as its
//!   metal folds, and takes from its speed what folding costs: Campbell's crush line, the one
//!   the dents are drawn from (`crash_marks::Crush`), so the car stops where its dent ends. Two
//!   cars fold together, each by its own stiffness.
//! - **It springs back** by a share of the speed it hit with (`crash_bounce`), read off a line
//!   over that speed: a car gives back less the harder it hits.
//! - **The push is level and at bumper height**, where the rails that carry a crash are
//!   ([`BUMPER_M`]). A box's rounded edge would lift one car up the other.
//! - **A folded front stays folded.** The same place gives way again only past its dent.
//!
//! Rapier asks for a contact's gap (`PhysicsHooks::modify_solver_contacts`) and holds the bodies
//! to it, with friction, joints and whatever else touches them. The gap given here is how far the
//! metal still folds in the step to come.
//!
//! A server steps each player's car, and the traffic, in worlds of their own. [`Between`] folds two
//! cars of two worlds by the same line, after both have moved.
//!
//! People, dogs, loose props and the ground under a car are left as they are.

use crate::crash_marks::{Crush, Dent, drawn_depth};
use crate::damage::{CARRY_COS, SETTLE_STEPS, is_fixed, model_point};
use crate::tuning::{FIXED_STEP_S, SOLVER_ITERATIONS};
use crate::vehicle::settings::{self, Curve};
use crate::vehicle::{PeerHit, Vehicle, peer};
use crate::world::CollisionWorld;
use glam::{DQuat, DVec3};
use rapier3d::prelude::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// The bumper zone of 49 CFR 581.5(c), 16 to 20 in above the road, m: where a passenger car's
/// front and rear take a load.
pub const BUMPER_M: [f64; 2] = [0.4064, 0.508];
/// A car folded this deep keeps the direction it was hit from: past it Rapier's shortest way out
/// can be the car's side.
const HELD_M: f64 = 0.05;
/// A skin gives way from this overlap, and by this much more than its share of it, m.
const SKIN_FROM_M: f64 = 0.01;
const SKIN_MOST_M: f64 = 0.7;
const SKIN_MARGIN_M: f64 = 0.008;
/// How far a contact may turn in one step and still be the same one (the cosine of 45 degrees).
const SAME_COS: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Force over the deepest crush the class has shown, N/m: nothing more folds.
const SOLID_N_PER_M: f64 = 1.0e10;
/// The deepest a car stands folded against what it hit, m: as deep as its dent is drawn.
const SHOWN_M: f64 = crate::crash_marks::DRAWN_DEPTH_M;
/// The most steps two cars are taken to have come closer in one tick (a server runs no more).
const MOST_STEPS: f64 = 12.0;
/// Closing slower than this is leaning, not hitting (`damage::PRESS_SPEED_MPS`).
const HIT_MPS: f64 = crate::damage::PRESS_SPEED_MPS;

fn d(v: Vector) -> DVec3 {
    DVec3::from(v.to_array().map(f64::from))
}

fn f(v: DVec3) -> Vector {
    Vector::from_array(v.as_vec3().to_array())
}

/// Force against how far a front is pushed in, for a contact of one width: a spring up to `give`,
/// then Campbell's `force + slope * crush` up to `most`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Line {
    give_m: f64,
    force_n: f64,
    slope_n_per_m: f64,
    most_m: f64,
}

impl Line {
    fn of(crush: &Crush, width_m: f64) -> Self {
        let [force_n, slope_n_per_m] = crush.force_line(width_m);
        Self { give_m: 2.0 * crush.no_crush_energy_j(width_m) / force_n, force_n, slope_n_per_m, most_m: crush.max_crush_m }
    }

    /// Two fronts pushed into each other by the same force.
    fn against(self, o: Self) -> Self {
        let slope = self.slope_n_per_m * o.slope_n_per_m / (self.slope_n_per_m + o.slope_n_per_m);
        Self {
            give_m: self.give_m + o.give_m,
            force_n: slope * (self.force_n / self.slope_n_per_m + o.force_n / o.slope_n_per_m),
            slope_n_per_m: slope,
            most_m: self.most_m + o.most_m,
        }
    }

    fn force(&self, x: f64) -> f64 {
        let c = x - self.give_m;
        if c <= 0.0 { self.force_n * (x / self.give_m).max(0.0) } else { self.force_n + self.slope_n_per_m * c.min(self.most_m) + SOLID_N_PER_M * (c - self.most_m).max(0.0) }
    }

    /// The energy of pushing it in to `x` the first time.
    fn first(&self, x: f64) -> f64 {
        let c = (x - self.give_m).max(0.0);
        let over = (c - self.most_m).max(0.0);
        let spring = 0.5 * self.force_n * x.clamp(0.0, self.give_m).powi(2) / self.give_m;
        spring + self.force_n * c + 0.5 * self.slope_n_per_m * c * c + 0.5 * SOLID_N_PER_M * over * over
    }

    /// The energy of pushing it in to `x` where it was pushed in to `was` before and sprang back
    /// to `rest`.
    fn again(&self, x: f64, was: f64, rest: f64) -> f64 {
        if was <= self.give_m {
            return self.first(x);
        }
        let load = |x: f64| 0.5 * self.force(was) * (x - rest).max(0.0).powi(2) / (was - rest);
        if x <= was { load(x) } else { load(was) + self.first(x) - self.first(was) }
    }
}

/// What the hook knows of a car.
#[derive(Clone, Debug)]
struct Car {
    crush: Crush,
    /// Half its height: from its body's frame to its own.
    half_height: f64,
    dents: Vec<Dent>,
}

impl Car {
    /// How deep the car's dents leave its surface at `at`, looking along `inward`, both in its
    /// body's frame: (to the metal, as drawn).
    fn dented(&self, at: DVec3, inward: DVec3) -> [f64; 2] {
        let at = model_point(at, self.half_height);
        self.dents.iter().fold([0.0f64; 2], |[deep, drawn], t| {
            let off = at - t.point;
            let share = (1.0 - (off - t.inward * off.dot(t.inward)).length_squared() / (t.radius_m * t.radius_m)).max(0.0).powi(2) * t.inward.dot(inward).max(0.0);
            [deep.max(t.depth_m * share), drawn.max(drawn_depth(t) * share)]
        })
    }
}

/// A contact point as the solver gets it.
#[derive(Clone, Copy, Debug)]
struct Touch {
    /// On each body, world, m.
    at: [DVec3; 2],
    /// How far the bodies overlap here along the push, m (negative: a gap).
    deep: f64,
}

/// One car against one other thing.
#[derive(Clone, Debug)]
struct Crash {
    /// The step it was last touched in, and the one `normal` and `touches` are from.
    seen: u32,
    aimed: u32,
    /// How fast it closed when it began, m/s, until it has sprung back.
    struck: Option<f64>,
    /// The push on the first body reversed (first to second), in the second body's frame.
    normal: DVec3,
    /// The last contacts, in each body's frame, with how deep they were.
    touches: Vec<([DVec3; 2], f64)>,
    /// Where the two met in this step, for the skin ([`Crumple::skins`]): the step, the points on
    /// each body, and on each the way in.
    skin: (u32, Vec<[DVec3; 2]>, [DVec3; 2]),
    /// The deepest the first body's surface was pushed: a point of what pushed it and the way in,
    /// in the first body's frame, and how far across it reaches.
    folded: Option<(DVec3, DVec3, f64)>,
    /// How wide the contact is, m.
    width_m: f64,
    /// This step's answer, for the pair's other manifolds: the impulse, where, and the share of
    /// the step the bodies still close in.
    now: (f64, DVec3, f64),
    /// How fast the two part after this step, m/s, where and which way.
    back: Option<(f64, DVec3, DVec3)>,
}

impl Crash {
    /// Not touched yet, before `step`.
    fn new(step: u32) -> Self {
        let never = step.wrapping_sub(2);
        Self { seen: never, aimed: never, struck: None, normal: DVec3::ZERO, touches: vec![], folded: None, width_m: 0.0, now: (0.0, DVec3::ZERO, 1.0), back: None, skin: (never, vec![], [DVec3::ZERO; 2]) }
    }

    /// Note which way the two push each other in `step`, and where.
    fn aim(&mut self, two: &Two, n: DVec3, touches: &[Touch], step: u32) {
        let [pose1, pose2] = &two.poses;
        self.aimed = step;
        self.normal = turned(pose2, n, true);
        self.touches = touches.iter().map(|t| ([into(pose1, t.at[0]), into(pose2, t.at[1])], t.deep)).collect();
    }

    /// What springs back: the impulse that parts the two, where and which way.
    fn spring_back(&mut self, [b1, b2]: [Option<&RigidBody>; 2]) -> Option<(f64, DVec3, DVec3)> {
        let (part, at, n) = self.back.take()?;
        // The solver leaves up to 1 m/s either way of the stop it was asked for.
        let left = (speed(b1, at) - speed(b2, at)).dot(n);
        Some((((part + left) / (moved(b1, at, at, n) + moved(b2, at, at, n))).max(0.0), at, n))
    }
}

type Pair = [(u32, u32); 2];

/// The crashes under way at one step, for a client to go back to (`eo_net::predict`).
#[derive(Clone, Debug)]
pub struct Moment {
    crashes: BTreeMap<Pair, Crash>,
    cars: BTreeMap<(u32, u32), Car>,
    step: u32,
}

#[derive(Debug, Default)]
pub struct Crumple {
    /// On or off whatever the table says (a server's worlds and its clients', tests).
    pub force: Option<bool>,
    /// Online, on both sides: how much longer a crash is kept, steps. The settled dents of a crash
    /// take its place when it is over, and a client is told them later than the server knows them:
    /// so both change over at the same input.
    pub late: u32,
    bounce: Option<Curve>,
    cars: BTreeMap<(u32, u32), Car>,
    crashes: Mutex<BTreeMap<Pair, Crash>>,
    step: u32,
}

/// A car that slept on the server wakes on a client that joins, and settles half a millimetre
/// from it (Rapier's sleep timer goes by a pose no state carries). A crash makes centimetres of
/// that, so online no car that folds sleeps, as the fleet's never do (vehicle.rs).
fn stay_awake(physics: &mut PhysicsWorld, car: ColliderHandle) {
    let body = physics.colliders.get(car).and_then(|c| c.parent());
    if let Some(b) = body.filter(|b| physics.bodies[*b].activation().normalized_linear_threshold >= 0.0) {
        physics.bodies[b].wake_up(true);
        let timer = physics.bodies[b].activation_mut();
        (timer.normalized_linear_threshold, timer.angular_threshold) = (-1.0, -1.0);
    }
}

fn side(b: Option<&RigidBody>) -> (Pose, Option<&RigidBody>) {
    (b.map_or(Pose::IDENTITY, |b| *b.position()), b.filter(|b| b.is_dynamic()))
}

fn into(pose: &Pose, p: DVec3) -> DVec3 {
    d(pose.inverse_transform_point(f(p)))
}

fn out(pose: &Pose, p: DVec3) -> DVec3 {
    d(pose.transform_point(f(p)))
}

fn turned(pose: &Pose, v: DVec3, back: bool) -> DVec3 {
    let q = DQuat::from_array(pose.rotation.to_array().map(f64::from));
    if back { q.inverse() * v } else { q * v }
}

fn speed(b: Option<&RigidBody>, at: DVec3) -> DVec3 {
    b.map_or(DVec3::ZERO, |b| d(b.velocity_at_point(f(at))))
}

/// The change of speed at `there` along `n` for an impulse of 1 N s along `n` at `at`.
fn moved(b: Option<&RigidBody>, at: DVec3, there: DVec3, n: DVec3) -> f64 {
    let Some(b) = b else { return 0.0 };
    let m = b.mass_properties();
    let com = d(m.world_com);
    let spin = m.effective_world_inv_inertia * f((at - com).cross(n));
    d(m.effective_inv_mass).dot(n * n) + d(spin).cross(there - com).dot(n)
}

/// How far a collider reaches either way along `axis` from its own origin, by its box, m.
fn reach(c: &Collider, axis: DVec3) -> [f64; 2] {
    let b = c.shape().compute_local_aabb();
    let mid = out(c.position(), d(b.center())).dot(axis);
    let axis = turned(c.position(), axis, true);
    let half = d(b.half_extents()).dot(axis.abs());
    [mid - half, mid + half]
}

/// How wide the cut is that something flat makes in the car's box, `deep` along `n`, m.
fn cut(car: &Collider, n: DVec3, deep: f64) -> f64 {
    let half = d(car.shape().compute_local_aabb().half_extents());
    let n = turned(car.position(), n, true).abs();
    // A corner pushed in by `deep` is cut this far along each face.
    let along = |cos: f64, other: f64| if cos > 1e-3 { (deep / cos).min(other) } else { other };
    along(n.x, 2.0 * half.x).hypot(along(n.z, 2.0 * half.z)).min(if n.z > n.x { 2.0 * half.x / n.z } else { 2.0 * half.z / n.x })
}

/// Two things that meet, the push on the first one reversed pointing to the second.
struct Two<'a> {
    cars: [Option<&'a Car>; 2],
    colliders: [&'a Collider; 2],
    poses: [Pose; 2],
    /// Those that move.
    bodies: [Option<&'a RigidBody>; 2],
}

/// Which way two things push each other in a step, and where.
enum Push {
    Along(DVec3, Vec<Touch>),
    /// Another face of what is being hit, reached sideways: not a second wall.
    Aside,
    /// One stands on the other.
    Under,
}

/// What a step takes from the two and gives them.
struct Pressed {
    /// How fast they closed at `Crash::now`'s point, m/s, and their inverse mass there, 1/kg.
    closing: f64,
    inverse_mass: f64,
    /// How much further the step would have taken them than their metal lets them, m.
    over: f64,
}

impl Two<'_> {
    /// The push from contacts found along `raw` (on each body, and their gap): level, at bumper
    /// height, and the way it was once they are folded. `last`: their crash of the step before,
    /// or of another manifold in this one (`again`).
    fn push(&self, raw: DVec3, found: &[([DVec3; 2], f64)], last: Option<&Crash>, again: bool) -> Push {
        let ([c1, c2], [pose1, pose2]) = (self.colliders, &self.poses);
        let mut n = DVec3::new(raw.x, 0.0, raw.z).normalize_or_zero();
        let carried = raw.y.abs() > CARRY_COS;
        let mut touches: Vec<Touch> = found.iter().map(|&(at, gap)| Touch { at, deep: -gap / n.dot(raw).max(1.0 - CARRY_COS) }).collect();
        let mut kept_up = false;
        if let Some(c) = last {
            // Where the last contacts are now, had nothing else changed.
            let held = turned(pose2, c.normal, false);
            let held = DVec3::new(held.x, 0.0, held.z).normalize_or(n);
            // A mesh is more than one thing: what of it carries the car still does.
            let one = |c: &Collider| c.shape().as_trimesh().is_none() && c.shape().as_heightfield().is_none();
            // Keep the same bumper points during a continuous fold. After
            // rewind the solver may pick another subset of a flat face.
            let same_wall = !again && !carried && c.struck.is_some() && n.dot(held) > 0.999
                && self.cars.iter().zip(self.colliders).any(|(car, body)| car.is_none() && body.shape().as_cuboid().is_some());
            let changed_face = if carried { one(c1) && one(c2) } else { n.dot(held) < SAME_COS };
            if same_wall || changed_face {
                if again {
                    return Push::Aside;
                }
                let kept: Vec<Touch> = c.touches.iter().map(|&([a, b], _)| [out(pose1, a), out(pose2, b)]).map(|at| Touch { at, deep: (at[0] - at[1]).dot(held) }).collect();
                if kept.iter().any(|t| t.deep > HELD_M) {
                    (n, touches) = (held, kept[..kept.len().min(found.len())].to_vec());
                    kept_up = true;
                }
            }
        }
        if carried && !kept_up {
            return Push::Under;
        }
        // At bumper height, or as near to it as the two touch.
        let car = if self.cars[0].is_some() { 0 } else { 1 };
        let (pose, half_height) = (&self.poses[car], self.cars[car].map_or(0.0, |c| c.half_height));
        let heights: Vec<f64> = touches.iter().map(|t| model_point(into(pose, t.at[car]), half_height).y).collect();
        let (low, high) = heights.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), y| (l.min(*y), h.max(*y)));
        let up = turned(pose, DVec3::Y, false);
        // A broad flat wall meets the bumper along a line. A convex solver
        // can keep three of a face's corners and a centre point, giving one
        // side twice the force. Use the ends of the contact strip instead.
        let wall = self.colliders[1 - car];
        if self.cars[1 - car].is_none() && wall.shape().as_cuboid().is_some()
            && !kept_up && low <= BUMPER_M[1] && high >= BUMPER_M[0] && touches.len() >= 2
        {
            let across = n.cross(DVec3::Y);
            let by = |t: &Touch| t.at[car].dot(across);
            let order = |a: &&Touch, b: &&Touch| by(a).total_cmp(&by(b));
            let left = touches.iter().min_by(order).unwrap();
            let right = touches.iter().max_by(order).unwrap();
            if by(right) - by(left) > HELD_M {
                let y = (0.5 * (BUMPER_M[0] + BUMPER_M[1])).clamp(low, high);
                let strip = [left, right].map(|t| {
                    let shift = up * (y - model_point(into(pose, t.at[car]), half_height).y);
                    Touch { at: t.at.map(|p| p + shift), deep: t.deep }
                });
                return Push::Along(n, strip.to_vec());
            }
        }
        for (t, y) in touches.iter_mut().zip(&heights) {
            let to = y.clamp(BUMPER_M[0], BUMPER_M[1]).clamp(low, high);
            t.at = t.at.map(|p| p + up * (to - y));
        }
        Push::Along(n, touches)
    }

    /// How fast each touch closes along `n`, m/s.
    fn closing(&self, n: DVec3, touches: &[Touch]) -> Vec<f64> {
        touches.iter().map(|t| (speed(self.bodies[0], t.at[0]) - speed(self.bodies[1], t.at[0])).dot(n)).collect()
    }

    /// The change of speed between the two at `there` along `n` for an impulse of 1 N s at `at`.
    fn moved(&self, at: DVec3, there: DVec3, n: DVec3) -> f64 {
        moved(self.bodies[0], at, there, n) + moved(self.bodies[1], at, there, n)
    }

    /// How far in `t` was pushed before, and where that sprang back to.
    fn before(&self, t: &Touch, n: DVec3, crash: &Crash, give: f64) -> [f64; 2] {
        let mut was = [0.0f64; 2];
        for (k, (car, pose)) in self.cars.into_iter().zip(&self.poses).enumerate() {
            let inward = if k == 0 { -n } else { n };
            if let Some(car) = car {
                let [deep, drawn] = car.dented(into(pose, t.at[k]), turned(pose, inward, true));
                was = [was[0] + deep, was[1] + drawn];
            }
        }
        let live = crash.folded.map_or(0.0, |(p, inward, reach)| {
            let off = p - into(&self.poses[0], t.at[0]);
            let deep = off.dot(inward);
            if (off - inward * deep).length() > reach { 0.0 } else { deep }
        });
        let deep = (if was[0] > 0.0 { was[0] + give } else { 0.0 }).max(live);
        // A front stands again where it is drawn.
        [deep, was[1].max((deep - give).clamp(0.0, SHOWN_M))]
    }

    /// How wide they meet, `deepest` in along `n`, m.
    fn width(&self, n: DVec3, deepest: f64) -> f64 {
        let across = DVec3::new(n.z, 0.0, -n.x);
        let [a, b] = self.colliders.map(|c| reach(c, across));
        let both = (a[1].min(b[1]) - a[0].max(b[0])).max(0.0);
        self.cars.iter().zip(self.colliders).filter(|(car, _)| car.is_some()).map(|(_, c)| cut(c, n, deepest.max(0.0))).fold(both, f64::min)
    }

    /// One step of `dt`, closing at `u` in each touch: fold what gives and note it in `crash`.
    /// Where nothing pushes, how far in each touch was pushed before (`before`).
    fn fold(&self, crash: &mut Crash, n: DVec3, touches: &[Touch], u: &[f64], dt: f64, step: u32, bounce: &Curve) -> Result<Pressed, Vec<[f64; 2]>> {
        let fresh = step.wrapping_sub(crash.seen) > 1;
        let width = self.width(n, touches.iter().zip(u).map(|(t, u)| t.deep + u.max(0.0) * dt).fold(f64::NEG_INFINITY, f64::max));
        let line = match self.cars.map(|c| c.map(|c| Line::of(&c.crush, width))) {
            [Some(a), Some(b)] => a.against(b),
            [Some(a), None] | [None, Some(a)] => a,
            _ => return Err(vec![]),
        };
        let was: Vec<[f64; 2]> = touches.iter().map(|t| self.before(t, n, crash, line.give_m)).collect();
        // The harder pushed points lead.
        let mut weights: Vec<f64> = touches.iter().zip(u).zip(&was).map(|((t, u), w)| {
            let x = t.deep + u.max(0.0) * dt;
            if x <= w[1] { 0.0 } else { line.force(x.max(w[0])).max(1.0) }
        }).collect();
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 {
            return Err(was);
        }
        weights.iter_mut().for_each(|w| *w /= sum);
        let at = touches.iter().zip(&weights).fold(DVec3::ZERO, |a, (t, w)| a + t.at[0] * *w);
        let closing = u.iter().zip(&weights).map(|(u, w)| u * w).sum::<f64>();
        let inverse_mass = self.moved(at, at, n);
        let mass = 1.0 / inverse_mass;
        let cost = |s: f64| -> f64 {
            touches.iter().zip(&was).zip(&weights).map(|((t, w), share)| share * (line.again(t.deep + s, w[0], w[1]) - line.again(t.deep.min(w[0]), w[0], w[1]))).sum()
        };
        let energy = 0.5 * mass * closing.max(0.0).powi(2);
        let far = closing.max(0.0) * dt;
        let (s, left) = if closing <= 0.0 {
            (0.0, 0.0)
        } else if cost(far) < energy {
            (far, (closing * closing - 2.0 * cost(far) / mass).max(0.0).sqrt())
        } else {
            let (mut lo, mut hi) = (0.0, far);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if cost(mid) < energy { lo = mid } else { hi = mid }
            }
            (lo, 0.0)
        };
        if fresh && closing > HIT_MPS {
            crash.struck = Some(closing);
        }
        if left == 0.0 && let Some(v) = crash.struck.take() {
            crash.back = Some((v * bounce.at(v), at, n));
        }
        (crash.seen, crash.width_m) = (step, width);
        crash.aim(self, n, touches, step);
        crash.now = (mass * (closing.max(0.0) - left), at, if far > 0.0 { s / far } else { 0.0 });
        // The surface of what was hit at the step's end, in the first body's frame.
        let deep = touches.iter().zip(&weights).map(|(t, w)| t.deep * w).sum::<f64>() + s;
        let known = was.iter().zip(&weights).map(|(x, w)| x[0] * w).sum::<f64>();
        if deep > known {
            crash.folded = Some((into(&self.poses[0], at - n * deep), turned(&self.poses[0], -n, true), 0.5 * width + line.give_m));
        }
        Ok(Pressed { closing, inverse_mass, over: far - s })
    }
}

impl Crumple {
    /// Whether crashes fold cars in this step.
    pub(crate) fn on(&self) -> bool {
        self.bounce.is_some()
    }

    /// Read the settings, and have Rapier ask about every car's contacts, or none's.
    pub(crate) fn begin(&mut self, physics: &mut PhysicsWorld, cars: impl Iterator<Item = (ColliderHandle, Crush, f64, Vec<Dent>)>) {
        let set = settings::of(settings::Car::Sedan);
        let was = std::mem::replace(&mut self.bounce, self.force.unwrap_or(set.crash_crumple).then_some(set.crash_bounce)).is_some();
        if !self.on() {
            if was {
                physics.integration_parameters.warmstart_coefficient = IntegrationParameters::default().warmstart_coefficient;
                for c in std::mem::take(&mut self.cars).into_keys() {
                    if let Some(c) = physics.colliders.get_mut(ColliderHandle::from_raw_parts(c.0, c.1)) {
                        c.set_active_hooks(ActiveHooks::empty());
                    }
                }
                self.crashes.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
            }
            return;
        }
        self.step = self.step.wrapping_add(1);
        let mut was = std::mem::take(&mut self.cars);
        let crashes = self.crashes.get_mut().unwrap_or_else(|e| e.into_inner());
        was.retain(|h, _| self.late > 0 && crashes.keys().any(|pair| pair.contains(h)));
        // Previous contact impulses are absent after network rewind. Use
        // the same starting point locally, including on an already folded face.
        let under_way = crashes.values().any(|c| self.step.wrapping_sub(c.seen) <= 1);
        physics.integration_parameters.warmstart_coefficient = if under_way { 0.0 } else { IntegrationParameters::default().warmstart_coefficient };
        for (h, crush, half_height, dents) in cars {
            if physics.colliders.get(h).is_some_and(|c| c.active_hooks() != ActiveHooks::MODIFY_SOLVER_CONTACTS) {
                physics.colliders[h].set_active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS);
            }
            if self.late > 0 {
                stay_awake(physics, h);
            }
            let dents = was.remove(&h.into_raw_parts()).map_or(dents, |car| car.dents);
            self.cars.insert(h.into_raw_parts(), Car { crush, half_height, dents });
        }
    }

    /// Where two colliders met in this step, world, and how wide, m.
    pub(crate) fn met(&self, a: ColliderHandle, b: ColliderHandle) -> Option<(DVec3, f64)> {
        let crashes = self.crashes.lock().unwrap_or_else(|e| e.into_inner());
        crashes.get(&[a.into_raw_parts(), b.into_raw_parts()]).filter(|c| self.on() && c.seen == self.step).map(|c| (c.now.1, c.width_m))
    }

    /// (After the step) how far each car's skin must give way where it met something, so that
    /// nothing shows through nothing: the overlap the solver has left, shared by two cars, all of
    /// it for one against the world. The depth is the metal's spring of the moment, not a crash's
    /// lasting dent.
    pub(crate) fn skins(&self, physics: &PhysicsWorld) -> Vec<(ColliderHandle, Dent)> {
        let crashes = self.crashes.lock().unwrap_or_else(|e| e.into_inner());
        let mut list = vec![];
        for (pair, crash) in crashes.iter().filter(|(_, c)| c.skin.0 == self.step) {
            let handles = pair.map(|h| ColliderHandle::from_raw_parts(h.0, h.1));
            let (Some(a), Some(b)) = (physics.colliders.get(handles[0]), physics.colliders.get(handles[1])) else { continue };
            // the bodies' places now, after the step
            let body = [a, b].map(|c| c.parent().and_then(|h| physics.bodies.get(h)).filter(|b| b.is_dynamic()));
            let (points, inward) = (&crash.skin.1, crash.skin.2);
            let now = |k: usize, p: DVec3| body[k].map_or(p, |b| out(b.position(), p));
            let n = -body[0].map_or(inward[0], |b| turned(b.position(), inward[0], false));
            let deep = points.iter().map(|p| (now(0, p[0]) - now(1, p[1])).dot(n)).fold(0.0, f64::max);
            // (past any body's overlap it is a fault, never a skin)
            if !(deep > SKIN_FROM_M) || deep > SKIN_MOST_M || points.is_empty() {
                continue;
            }
            let cars = pair.map(|h| self.cars.get(&h));
            let share = if cars.iter().all(Option::is_some) { 0.5 } else { 1.0 };
            let across = n.cross(DVec3::Y).normalize_or_zero();
            let spread = points.iter().map(|p| now(0, p[0]).dot(across)).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x)));
            let width = crash.width_m.max(spread.1 - spread.0).max(0.5);
            for (k, car) in cars.into_iter().enumerate() {
                let (Some(car), true) = (car, body[k].is_some()) else { continue };
                let centre = points.iter().map(|p| p[k]).sum::<DVec3>() / points.len() as f64;
                let depth = deep * share + SKIN_MARGIN_M;
                list.push((handles[k], Dent {
                    time_s: 0.0,
                    point: model_point(centre, car.half_height),
                    inward: inward[k],
                    // no energy: a skin, not a dent a crash leaves
                    energy_j: 0.0,
                    width_m: width,
                    depth_m: depth,
                    radius_m: width,
                    zone_m: car.crush.max_crush_m.max(1.5 * depth),
                }));
            }
        }
        list
    }

    /// Give back what sprang back, and forget what is over.
    pub(crate) fn end(&mut self, physics: &mut PhysicsWorld) {
        let (step, kept) = (self.step, SETTLE_STEPS + 2 + self.late);
        let crashes = self.crashes.get_mut().unwrap_or_else(|e| e.into_inner());
        crashes.retain(|pair, crash| {
            let bodies = pair.map(|c| physics.colliders.get(ColliderHandle::from_raw_parts(c.0, c.1)).and_then(|c| c.parent()));
            if let Some((j, at, n)) = crash.spring_back(bodies.map(|b| b.and_then(|b| physics.bodies.get(b)).filter(|b| b.is_dynamic()))) {
                for (body, way) in bodies.into_iter().zip([-1.0, 1.0]) {
                    if let Some(b) = body.and_then(|b| physics.bodies.get_mut(b)).filter(|b| b.is_dynamic()) {
                        b.apply_impulse_at_point(f(n * (j * way)), f(at), true);
                    }
                }
            }
            // The dents take over from here (`crash_marks::SETTLE_S`).
            step.wrapping_sub(crash.seen) <= kept
        });
    }

    /// The crashes under way after this step, None without one.
    pub fn moment(&self) -> Option<Box<Moment>> {
        let crashes = self.crashes.lock().unwrap_or_else(|e| e.into_inner());
        (!crashes.is_empty()).then(|| Box::new(Moment { crashes: crashes.clone(), cars: self.cars.clone(), step: self.step }))
    }

    /// Go on from `moment`: its bodies are back where they were then.
    pub fn go_back(&mut self, moment: Option<&Moment>) {
        let crashes = self.crashes.get_mut().unwrap_or_else(|e| e.into_inner());
        match moment {
            Some(m) => (*crashes, self.cars, self.step) = (m.crashes.clone(), m.cars.clone(), m.step),
            None => crashes.clear(),
        }
    }
}

impl PhysicsHooks for Crumple {
    fn modify_solver_contacts(&self, context: &mut ContactModificationContext) {
        let Some(bounce) = &self.bounce else { return };
        let (h1, h2) = (context.collider1, context.collider2);
        let pair = [h1.into_raw_parts(), h2.into_raw_parts()];
        let cars = pair.map(|h| self.cars.get(&h));
        let (Some(c1), Some(c2)) = (context.colliders.get(h1), context.colliders.get(h2)) else { return };
        let body = |h: Option<RigidBodyHandle>| h.and_then(|h| context.bodies.get(h));
        let (b1, b2) = (body(context.rigid_body1), body(context.rigid_body2));
        // A car, and another or the fixed world.
        if cars.iter().all(Option::is_none) || [(cars[0], c1), (cars[1], c2)].iter().any(|(car, c)| car.is_none() && !is_fixed(context.bodies, c)) {
            return;
        }
        let ((pose1, b1), (pose2, b2)) = (side(b1), side(b2));
        let Some(rigid) = context.rigid_mut() else { return };
        let raw = d(*rigid.normal);
        if rigid.solver_contacts.is_empty() {
            return;
        }
        let two = Two { cars, colliders: [c1, c2], poses: [pose1, pose2], bodies: [b1, b2] };
        let found: Vec<([DVec3; 2], f64)> = rigid.solver_contacts.iter().map(|c| ([d(c.anchor1), d(c.anchor2)], f64::from(c.dist))).collect();
        let mut crashes = self.crashes.lock().unwrap_or_else(|e| e.into_inner());
        let last = crashes.get(&pair).filter(|c| self.step.wrapping_sub(c.seen) <= 1);
        let again = last.is_some_and(|c| c.seen == self.step);
        let (n, touches) = match two.push(raw, &found, last, again) {
            Push::Along(n, touches) => (n, touches),
            Push::Aside => {
                rigid.solver_contacts.clear();
                return;
            }
            Push::Under => return,
        };
        rigid.solver_contacts.truncate(touches.len());
        *rigid.normal = f(n);
        *rigid.restitution = 0.0;

        let dt = FIXED_STEP_S;
        let u = two.closing(n, &touches);
        let crash = crashes.entry(pair).or_insert_with(|| Crash::new(self.step));
        // A triangle edge can supply a speculative point before the
        // adjoining face supplies the actual bumper contacts. Returning
        // the entire rebound at that one edge spins a square hit sideways.
        // Keep one restitution impulse, carried by the touching manifold.
        if again && crash.touches.iter().all(|(_, deep)| *deep < 0.0)
            && touches.iter().any(|t| t.deep >= 0.0)
            && let Some((speed, _, _)) = crash.back
        {
            let at = touches.iter().map(|t| t.at[0]).sum::<DVec3>() / touches.len() as f64;
            crash.back = Some((speed, at, n));
            crash.aim(&two, n, &touches, self.step);
        }
        // in each moving body's own frame (the world's stay where they are): a collider's pose here
        // may be a part of a mesh's, which the step's end cannot find again
        let held = |k: usize, p: DVec3| two.bodies[k].filter(|b| b.is_dynamic()).map_or(p, |b| into(b.position(), p));
        let way = |k: usize, v: DVec3| two.bodies[k].filter(|b| b.is_dynamic()).map_or(v, |b| turned(b.position(), v, true));
        let points = touches.iter().map(|t| [held(0, t.at[0]), held(1, t.at[1])]);
        if crash.skin.0 != self.step {
            crash.skin = (self.step, points.collect(), [way(0, -n), way(1, n)]);
        } else {
            crash.skin.1.extend(points);
        }
        if !again && let Err(was) = two.fold(crash, n, &touches, &u, dt, self.step, bounce) {
            // It moves in what gave way before, or does not reach it yet.
            for ((c, t), w) in rigid.solver_contacts.iter_mut().zip(&touches).zip(&was) {
                (c.anchor1, c.anchor2) = (f(t.at[0]), f(t.at[1]));
                c.dist = (w[1] - t.deep).max(0.0) as f32;
            }
            return;
        }
        let ((j, at, share), last) = (crash.now, 1.0 / SOLVER_ITERATIONS as f64);
        for ((c, t), u) in rigid.solver_contacts.iter_mut().zip(&touches).zip(&u) {
            let after = u - j * two.moved(at, t.at[0], n);
            // The solver ends a step at the gap that is left over its last part.
            let gap = u.max(0.0) * dt * share + after.max(0.0) * dt * last;
            (c.anchor1, c.anchor2) = (f(t.at[0]), f(t.at[1]));
            c.dist = gap.max(-t.deep) as f32;
        }
    }
}

/// Crashes between cars of two worlds (a server's: each player's car, and the traffic, is in a
/// world of its own, and neither solver sees the other's). The cars move as if nothing were
/// there; then the crush line takes from their speeds what folding that far costs, and from
/// their places what the last step went past where the metal holds. That is the step
/// [`Crumple`] has the solver take.
#[derive(Debug, Default)]
pub struct Between {
    crashes: BTreeMap<[u64; 2], Crash>,
    step: u32,
}

/// One of the two cars.
pub struct Side<'a> {
    /// Its name in the pair, and in its own world (`damage::CarDamage::told`).
    pub key: u64,
    pub own: u64,
    pub crush: Crush,
    pub car: &'a Vehicle,
    pub world: &'a mut CollisionWorld,
    /// The steps it has moved since the last call.
    pub steps: u32,
}

impl Side<'_> {
    fn parts(&self) -> Option<(Car, &Collider, &RigidBody)> {
        let (c, b) = (self.world.physics.colliders.get(self.car.collider)?, self.world.physics.bodies.get(self.car.body)?);
        let car = Car { crush: self.crush, half_height: self.car.spec.height / 2.0, dents: self.world.damage.told(self.own).to_vec() };
        b.is_enabled().then_some((car, c, b))
    }

    fn push(&mut self, impulse: DVec3, at: DVec3) {
        self.world.physics.bodies[self.car.body].apply_impulse_at_point(f(impulse), f(at), true);
    }

    fn shift(&mut self, by: DVec3) {
        let physics = &mut self.world.physics;
        let body = &mut physics.bodies[self.car.body];
        body.set_translation(body.translation() + f(by), true);
        physics.bodies.propagate_modified_body_positions_to_colliders(&mut physics.colliders);
    }
}

impl Between {
    /// A new tick: forget the crashes that are over.
    pub fn begin(&mut self) {
        self.step = self.step.wrapping_add(1);
        let step = self.step;
        self.crashes.retain(|_, c| {
            let over = step.wrapping_sub(c.seen) > SETTLE_STEPS + 2;
            if over {
                // The dents take over from here, as in `Crumple::end`.
                c.folded = None;
            }
            !over || step.wrapping_sub(c.aimed) <= 1
        });
    }

    /// Fold `a` and `b` against each other, once a tick after both have moved. What it took
    /// from them, None where they do not push each other.
    pub fn meet(&mut self, a: Side, b: Side) -> Option<PeerHit> {
        if a.key <= b.key { self.press(a, b) } else { self.press(b, a).map(|hit| PeerHit { normal: -hit.normal, ..hit }) }
    }

    fn press(&mut self, mut a: Side, mut b: Side) -> Option<PeerHit> {
        let ((car1, c1, b1), (car2, c2, b2)) = (a.parts()?, b.parts()?);
        let ran = [a.steps, b.steps].map(f64::from);
        let ahead = (b1.linvel() - b2.linvel()).length() * (ran[0].max(ran[1]).max(1.0) * FIXED_STEP_S) as f32 + 0.004;
        let (raw, found) = peer::touches(c1.position(), c1.shape(), c2.position(), c2.shape(), ahead)?;
        let found: Vec<([DVec3; 2], f64)> = found.into_iter().map(|(p1, p2, gap)| ([d(p1), d(p2)], f64::from(gap))).collect();
        let two = Two { cars: [Some(&car1), Some(&car2)], colliders: [c1, c2], poses: [*b1.position(), *b2.position()], bodies: [Some(b1), Some(b2)] };
        let (pair, step) = ([a.key, b.key], self.step);
        let last = self.crashes.get(&pair).filter(|c| step.wrapping_sub(c.aimed) <= 1);
        let Push::Along(n, mut touches) = two.push(d(raw), &found, last, false) else {
            return crate::vehicle::resolve_peer_contact_hit(a.car, a.world, b.car, b.world);
        };
        let u = two.closing(n, &touches);
        // How long they came closer at that speed: each runs its own number of steps in a tick.
        let came: f64 = touches.iter().map(|t| (speed(Some(b1), t.at[0]) * ran[0] - speed(Some(b2), t.at[0]) * ran[1]).dot(n)).sum();
        let steps = match u.iter().sum::<f64>() {
            sum if sum > 1e-6 => (came / sum).clamp(0.0, MOST_STEPS),
            _ => 0.0,
        };
        let dt = steps * FIXED_STEP_S;
        for (t, u) in touches.iter_mut().zip(&u) {
            t.deep -= u.max(0.0) * dt;
        }
        let bounce = settings::of(settings::Car::Sedan).crash_bounce;
        let crash = self.crashes.entry(pair).or_insert_with(|| Crash::new(step));
        let before = crash.folded;
        let pressed = match two.fold(crash, n, &touches, &u, dt, step, &bounce) {
            Ok(pressed) => pressed,
            Err(_) => {
                // Near, or in what gave way before: which way counts if the next step hits.
                crash.aim(&two, n, &touches, step);
                return None;
            }
        };
        let (j, at, _) = crash.now;
        // What is folded reaches from the contact's middle, wherever in it the push was: from a
        // push off to a side the far end would count as whole, and be paid for again.
        if crash.folded != before && let Some((p, ..)) = &mut crash.folded {
            let across = DVec3::new(n.z, 0.0, -n.x);
            let [from, to] = touches.iter().map(|t| t.at[0].dot(across)).fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], x| [a.min(x), b.max(x)]);
            let pushed = out(b1.position(), *p);
            *p = into(b1.position(), pushed + across * (0.5 * (from + to) - pushed.dot(across)));
        }
        let rub = peer::rub([c1, c2], [b1, b2], f(at), f(n), j as f32);
        let mass = [b1, b2].map(|b| f64::from(b.mass()));
        a.push(d(rub) - n * j, at);
        b.push(n * j - d(rub), at);
        let back = crash.spring_back([a.world.physics.bodies.get(a.car.body), b.world.physics.bodies.get(b.car.body)]).filter(|(j, ..)| *j > 0.0);
        if let Some((j, at, n)) = back {
            a.push(-n * j, at);
            b.push(n * j, at);
        }
        if pressed.over > 0.0 {
            let share = mass[1] / (mass[0] + mass[1]);
            a.shift(-n * (pressed.over * share));
            b.shift(n * (pressed.over * (1.0 - share)));
        }
        (j > 0.0 || back.is_some()).then(|| PeerHit { at: f(at), normal: f(n), magnitude: j as f32, closing: pressed.closing as f32, normal_mass: pressed.inverse_mass as f32, width_m: crash.width_m as f32 })
    }
}

#[cfg(test)]
mod tests;
