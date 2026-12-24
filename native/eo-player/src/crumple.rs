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
//! People, dogs, loose props and the ground under a car are left as they are.

use crate::crash_marks::{Crush, Dent, drawn_depth};
use crate::damage::{CARRY_COS, SETTLE_STEPS, is_fixed, model_point};
use crate::tuning::{FIXED_STEP_S, SOLVER_ITERATIONS};
use crate::vehicle::settings::{self, Curve};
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
/// How far a contact may turn in one step and still be the same one (the cosine of 45 degrees).
const SAME_COS: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Force over the deepest crush the class has shown, N/m: nothing more folds.
const SOLID_N_PER_M: f64 = 1.0e10;
/// The deepest a car stands folded against what it hit, m: as deep as its dent is drawn.
const SHOWN_M: f64 = crate::crash_marks::DRAWN_DEPTH_M;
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
    /// The step it was last touched in.
    seen: u32,
    /// How fast it closed when it began, m/s, until it has sprung back.
    struck: Option<f64>,
    /// The push on the first body reversed (first to second), in the second body's frame.
    normal: DVec3,
    /// The last contacts, in each body's frame, with how deep they were.
    touches: Vec<([DVec3; 2], f64)>,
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

type Pair = [(u32, u32); 2];

#[derive(Debug, Default)]
pub struct Crumple {
    /// On or off whatever the table says (tests).
    pub force: Option<bool>,
    bounce: Option<Curve>,
    cars: BTreeMap<(u32, u32), Car>,
    crashes: Mutex<BTreeMap<Pair, Crash>>,
    step: u32,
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
        self.cars.clear();
        for (h, crush, half_height, dents) in cars {
            if physics.colliders.get(h).is_some_and(|c| c.active_hooks() != ActiveHooks::MODIFY_SOLVER_CONTACTS) {
                physics.colliders[h].set_active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS);
            }
            self.cars.insert(h.into_raw_parts(), Car { crush, half_height, dents });
        }
    }

    /// Where two colliders met in this step, world, and how wide, m.
    pub(crate) fn met(&self, a: ColliderHandle, b: ColliderHandle) -> Option<(DVec3, f64)> {
        let crashes = self.crashes.lock().unwrap_or_else(|e| e.into_inner());
        crashes.get(&[a.into_raw_parts(), b.into_raw_parts()]).filter(|c| self.on() && c.seen == self.step).map(|c| (c.now.1, c.width_m))
    }

    /// Give back what sprang back, and forget what is over.
    pub(crate) fn end(&mut self, physics: &mut PhysicsWorld) {
        let step = self.step;
        let crashes = self.crashes.get_mut().unwrap_or_else(|e| e.into_inner());
        crashes.retain(|pair, crash| {
            if let Some((part, at, n)) = crash.back.take() {
                let bodies = pair.map(|c| physics.colliders.get(ColliderHandle::from_raw_parts(c.0, c.1)).and_then(|c| c.parent()));
                let [b1, b2] = bodies.map(|b| b.and_then(|b| physics.bodies.get(b)).filter(|b| b.is_dynamic()));
                // The solver leaves up to 1 m/s either way of the stop it was asked for.
                let left = (speed(b1, at) - speed(b2, at)).dot(n);
                let j = ((part + left) / (moved(b1, at, at, n) + moved(b2, at, at, n))).max(0.0);
                for (body, way) in bodies.into_iter().zip([-1.0, 1.0]) {
                    if let Some(b) = body.and_then(|b| physics.bodies.get_mut(b)).filter(|b| b.is_dynamic()) {
                        b.apply_impulse_at_point(f(n * (j * way)), f(at), true);
                    }
                }
            }
            // The dents take over from here (`crash_marks::SETTLE_S`).
            step.wrapping_sub(crash.seen) <= SETTLE_STEPS + 2
        });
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
        let dt = FIXED_STEP_S;
        let mut n = DVec3::new(raw.x, 0.0, raw.z).normalize_or_zero();
        let carried = raw.y.abs() > CARRY_COS;
        let mut touches: Vec<Touch> = rigid.solver_contacts.iter().map(|c| Touch { at: [d(c.anchor1), d(c.anchor2)], deep: -f64::from(c.dist) / n.dot(raw).max(1.0 - CARRY_COS) }).collect();

        let mut crashes = self.crashes.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = crashes.get(&pair).is_none_or(|c| self.step.wrapping_sub(c.seen) > 1);
        let (mut again, mut kept_up) = (false, false);
        if let Some(c) = crashes.get(&pair).filter(|_| !fresh) {
            again = c.seen == self.step;
            // Where the last contacts are now, had nothing else changed.
            let held = turned(&pose2, c.normal, false);
            let held = DVec3::new(held.x, 0.0, held.z).normalize_or(n);
            // A mesh is more than one thing: what of it carries the car still does.
            let one = |c: &Collider| c.shape().as_trimesh().is_none() && c.shape().as_heightfield().is_none();
            if if carried { one(c1) && one(c2) } else { n.dot(held) < SAME_COS } {
                if again {
                    // Another face of what is being hit, reached sideways: not a second wall.
                    rigid.solver_contacts.clear();
                    return;
                }
                let kept: Vec<Touch> = c.touches.iter().map(|&([a, b], _)| [out(&pose1, a), out(&pose2, b)]).map(|at| Touch { at, deep: (at[0] - at[1]).dot(held) }).collect();
                if kept.iter().any(|t| t.deep > HELD_M) {
                    let many = kept.len().min(rigid.solver_contacts.len());
                    rigid.solver_contacts.truncate(many);
                    (n, touches) = (held, kept[..many].to_vec());
                    kept_up = true;
                }
            }
        }
        if carried && !kept_up {
            return;
        }
        *rigid.normal = f(n);
        *rigid.restitution = 0.0;

        // At bumper height, or as near to it as the two touch.
        let car = if cars[0].is_some() { 0 } else { 1 };
        let (pose, half_height) = ([&pose1, &pose2][car], cars[car].map_or(0.0, |c| c.half_height));
        let heights: Vec<f64> = touches.iter().map(|t| model_point(into(pose, t.at[car]), half_height).y).collect();
        let (low, high) = heights.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), y| (l.min(*y), h.max(*y)));
        let up = turned(pose, DVec3::Y, false);
        for (t, y) in touches.iter_mut().zip(&heights) {
            let to = y.clamp(BUMPER_M[0], BUMPER_M[1]).clamp(low, high);
            t.at = t.at.map(|p| p + up * (to - y));
        }

        // How far in each point was pushed before, and where that sprang back to.
        let before = |t: &Touch, crash: Option<&Crash>, give: f64| -> [f64; 2] {
            let mut was = [0.0f64; 2];
            for (k, (car, pose)) in [(cars[0], &pose1), (cars[1], &pose2)].into_iter().enumerate() {
                let inward = if k == 0 { -n } else { n };
                if let Some(car) = car {
                    let [deep, drawn] = car.dented(into(pose, t.at[k]), turned(pose, inward, true));
                    was = [was[0] + deep, was[1] + drawn];
                }
            }
            let live = crash.and_then(|c| c.folded).map_or(0.0, |(p, inward, reach)| {
                let off = p - into(&pose1, t.at[0]);
                let deep = off.dot(inward);
                if (off - inward * deep).length() > reach { 0.0 } else { deep }
            });
            let deep = (if was[0] > 0.0 { was[0] + give } else { 0.0 }).max(live);
            // A front stands again where it is drawn.
            [deep, was[1].max((deep - give).clamp(0.0, SHOWN_M))]
        };

        let u: Vec<f64> = touches.iter().map(|t| (speed(b1, t.at[0]) - speed(b2, t.at[0])).dot(n)).collect();
        let deepest = touches.iter().zip(&u).map(|(t, u)| t.deep + u.max(0.0) * dt).fold(f64::NEG_INFINITY, f64::max);
        let across = DVec3::new(n.z, 0.0, -n.x);
        let width = {
            let (a, b) = (reach(c1, across), reach(c2, across));
            let both = (a[1].min(b[1]) - a[0].max(b[0])).max(0.0);
            [(cars[0], c1), (cars[1], c2)].iter().filter(|(car, _)| car.is_some()).map(|(_, c)| cut(c, n, deepest.max(0.0))).fold(both, f64::min)
        };
        let line = match cars.map(|c| c.map(|c| Line::of(&c.crush, width))) {
            [Some(a), Some(b)] => a.against(b),
            [Some(a), None] | [None, Some(a)] => a,
            _ => return,
        };

        let crash = crashes.entry(pair).or_insert_with(|| Crash { seen: self.step.wrapping_sub(2), struck: None, normal: DVec3::ZERO, touches: vec![], folded: None, width_m: width, now: (0.0, DVec3::ZERO, 1.0), back: None });
        let last = 1.0 / SOLVER_ITERATIONS as f64;
        let mut hold = |touches: &[Touch], n: DVec3, (j, at, share): (f64, DVec3, f64)| {
            for ((c, t), u) in rigid.solver_contacts.iter_mut().zip(touches).zip(&u) {
                let after = u - j * (moved(b1, at, t.at[0], n) + moved(b2, at, t.at[0], n));
                // The solver ends a step at the gap that is left over its last part.
                let gap = u.max(0.0) * dt * share + after.max(0.0) * dt * last;
                (c.anchor1, c.anchor2) = (f(t.at[0]), f(t.at[1]));
                c.dist = gap.max(-t.deep) as f32;
            }
        };
        if again {
            hold(&touches, n, crash.now);
            return;
        }
        let was: Vec<[f64; 2]> = touches.iter().map(|t| before(t, Some(&*crash), line.give_m)).collect();
        // The harder pushed points lead.
        let mut weights: Vec<f64> = touches.iter().zip(&u).zip(&was).map(|((t, u), w)| {
            let x = t.deep + u.max(0.0) * dt;
            if x <= w[1] { 0.0 } else { line.force(x.max(w[0])).max(1.0) }
        }).collect();
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 {
            // It moves in what gave way before, or does not reach it yet.
            for ((c, t), w) in rigid.solver_contacts.iter_mut().zip(&touches).zip(&was) {
                (c.anchor1, c.anchor2) = (f(t.at[0]), f(t.at[1]));
                c.dist = (w[1] - t.deep).max(0.0) as f32;
            }
            return;
        }
        weights.iter_mut().for_each(|w| *w /= sum);
        let at = touches.iter().zip(&weights).fold(DVec3::ZERO, |a, (t, w)| a + t.at[0] * *w);
        let closing = u.iter().zip(&weights).map(|(u, w)| u * w).sum::<f64>();
        let mass = 1.0 / (moved(b1, at, at, n) + moved(b2, at, at, n));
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
        (crash.seen, crash.width_m) = (self.step, width);
        crash.normal = turned(&pose2, n, true);
        crash.touches = touches.iter().map(|t| ([into(&pose1, t.at[0]), into(&pose2, t.at[1])], t.deep)).collect();
        crash.now = (mass * (closing.max(0.0) - left), at, if far > 0.0 { s / far } else { 0.0 });
        // The surface of what was hit at the step's end, in the first body's frame.
        let deep = touches.iter().zip(&weights).map(|(t, w)| t.deep * w).sum::<f64>() + s;
        let known = was.iter().zip(&weights).map(|(x, w)| x[0] * w).sum::<f64>();
        if deep > known {
            crash.folded = Some((into(&pose1, at - n * deep), turned(&pose1, -n, true), 0.5 * width + line.give_m));
        }
        hold(&touches, n, crash.now);
    }
}

#[cfg(test)]
mod tests;
