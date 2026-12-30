// SPDX-License-Identifier: Apache-2.0
//! Opt-in goal following for one resident or a crossing pair. The caller supplies
//! sparse horizontal destinations and the actual streamed 3D environment.

use super::{PedObstacle, steer_local_avoidance_squeeze};
use crate::{
    consts::{PED_CRUISE_MAX, PEDESTRIAN_TURN_RATE},
    geom::{self, P2, normalize_angle},
    navigation::WalkMap,
    output::ID_NONE,
    pedestrians::cadence_for_speed,
};

const RADIUS: f64 = 0.36;
const ACCEL: f64 = 3.5;
const BRAKE: f64 = 6.;
const REACH: f64 = 0.055;
const FINISH: f64 = 0.015;

#[derive(Clone, Copy)]
pub struct GoalPlan<'a> {
    pub id: u32,
    pub start: P2,
    pub yaw: f64,
    pub cruise: f64,
    /// Excludes the start. At most sixteen waypoints, 0.2 m apart or more.
    pub goals: &'a [P2],
    /// Optional point to face after stopping, never a walking destination.
    pub face: Option<P2>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Walking,
    Blocked,
    Turning,
    Arrived,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalkState {
    pub id: u32,
    pub pos: [f64; 3],
    pub yaw: f64,
    /// Actual horizontal distance moved in this step divided by dt.
    pub speed: f64,
    /// Native pedestrian gait phase in radians.
    pub gait: f64,
    /// Zero-based next goal, or the number of goals once stopped.
    pub goal: usize,
    pub status: Status,
}

pub struct GoalWalker {
    state: WalkState,
    goals: Vec<P2>,
    face: Option<P2>,
    cruise: f64,
    blocked_s: f64,
    // Optional preview against the supplied capsule sweep. Population
    // routes that already own a planner keep their existing steering.
    preview: bool,
    face_departure: bool,
}

/// Offline check for short, static sidewalk routes before departure.
/// The caller owns pavement/clearance queries and still checks each live step.
pub struct Corridor {
    pub goals: Vec<P2>,
    /// The first rejected sample on the original route, even after a bypass.
    pub rejected: Option<P2>,
}

/// Verify every chord with the same swept body test as the walking controller.
/// Keep the original marks and endpoints. A single failed leg can take a
/// short, parallel bypass on either side, with a gradual approach and exit.
/// The scan is bounded and opt-in, outside the per-frame controller.
pub fn sidewalk_corridor(
    start: P2,
    goals: &[P2],
    map: &WalkMap,
    mut surface: impl FnMut(P2) -> Option<f64>,
    mut clear: impl FnMut([f64; 3], [f64; 3], f64) -> bool,
) -> Result<Corridor, P2> {
    if !(1..=16).contains(&goals.len()) || !start.into_iter().all(f64::is_finite) {
        return Err(start);
    }
    let mut length = 0.;
    let mut previous = start;
    for &goal in goals {
        let meters = distance(previous, goal);
        length += meters;
        if !meters.is_finite() || meters < 0.20 || length > 40. {
            return Err(goal);
        }
        previous = goal;
    }
    let mut check = |a: P2, b: P2| -> Result<(), P2> {
        let mut from = supported(map, a, &mut surface).ok_or(a)?;
        if !clear(from, from, RADIUS) {
            return Err(a);
        }
        let steps = (distance(a, b) / 0.05).ceil() as usize;
        for i in 1..=steps {
            let t = i as f64 / steps as f64;
            let p = if i == steps { b } else {
                [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
            };
            let to = supported(map, p, &mut surface).ok_or(p)?;
            if !map.clear([from[0], from[2]], p) || !clear(from, to, RADIUS) {
                return Err(p);
            }
            from = to;
        }
        Ok(())
    };
    let mut route = Corridor { goals: Vec::with_capacity(goals.len()), rejected: None };
    previous = start;
    for &goal in goals {
        if let Err(bad) = check(previous, goal) {
            if route.rejected.is_some() || goals.len() > 14 {
                return Err(route.rejected.unwrap_or(bad));
            }
            let span = distance(previous, goal);
            let along = distance(previous, bad);
            let near = (along - 1.5).max(1.25);
            let far = (along + 1.5).min(span - 1.25);
            if far - near < 1. || along <= near || along >= far {
                return Err(bad);
            }
            let [dx, dz] = delta(previous, goal).map(|v| v / span);
            let offset = |s: f64, side: f64| [
                previous[0] + s * dx - side * dz,
                previous[1] + s * dz + side * dx,
            ];
            let marks = [0.20, -0.20, 0.35, -0.35, 0.50, -0.50].into_iter()
                .map(|side| [offset(near, side), offset(far, side)])
                .find(|&[a, b]| check(previous, a).is_ok() && check(a, b).is_ok()
                    && check(b, goal).is_ok())
                .ok_or(bad)?;
            route.goals.extend(marks);
            route.rejected = Some(bad);
        }
        route.goals.push(goal);
        previous = goal;
    }
    Ok(route)
}

fn delta(a: P2, b: P2) -> P2 {
    [b[0] - a[0], b[1] - a[1]]
}

fn distance(a: P2, b: P2) -> f64 {
    let [dx, dz] = delta(a, b);
    geom::hypot(dx, dz)
}

fn supported(
    map: &WalkMap,
    point: P2,
    surface: &mut impl FnMut(P2) -> Option<f64>,
) -> Option<[f64; 3]> {
    if !point.into_iter().all(f64::is_finite)
        || !map.clear(point, point)
        || map.blocked.as_ref().is_some_and(|blocked| blocked(point))
        || map.pavement.as_ref().is_some_and(|paved| !paved(point))
    {
        return None;
    }
    let y = surface(point).filter(|y| y.is_finite())?;
    Some([point[0], y, point[1]])
}

fn turn(yaw: f64, aim: f64, dt: f64) -> f64 {
    let limit = PEDESTRIAN_TURN_RATE * dt;
    normalize_angle(yaw + normalize_angle(aim - yaw).clamp(-limit, limit))
}

/// After limiting the solver's velocity, check the actual relative sweep
/// against moving bodies. Never use a crowd separation push as teleportation.
fn unobstructed(id: u32, from: P2, to: P2, dt: f64, near: &[PedObstacle]) -> bool {
    near.iter().all(|p| {
        if p.id == id {
            return true;
        }
        let end = [to[0] - p.vel[0] * dt, to[1] - p.vel[1] * dt];
        let gap = RADIUS + p.radius + if p.is_player { 0.16 } else { 0. };
        geom::dist_to_polyline(&[from, end], p.pos[0], p.pos[1]) >= gap
    })
}

impl GoalWalker {
    /// Validate fixed marks without projecting them to another floor.
    /// The clearance callback must test the complete swept body including
    /// standing still. Unknown clearance must return false.
    pub fn new(
        plan: GoalPlan<'_>,
        map: &WalkMap,
        mut surface: impl FnMut(P2) -> Option<f64>,
        mut clear: impl FnMut([f64; 3], [f64; 3], f64) -> bool,
    ) -> Option<Self> {
        if plan.id == ID_NONE
            || !plan.yaw.is_finite()
            || !plan.cruise.is_finite()
            || plan.cruise <= 0.
            || plan.cruise > PED_CRUISE_MAX
            || !(1..=16).contains(&plan.goals.len())
            || plan
                .face
                .is_some_and(|p| !p.into_iter().all(f64::is_finite))
        {
            return None;
        }
        let pos = supported(map, plan.start, &mut surface)?;
        if !clear(pos, pos, RADIUS) {
            return None;
        }
        let mut previous = plan.start;
        for &target in plan.goals {
            let anchor = supported(map, target, &mut surface)?;
            let length = distance(previous, target);
            if !length.is_finite() || length < 0.20 || !clear(anchor, anchor, RADIUS) {
                return None;
            }
            previous = target;
        }
        if plan.face.is_some_and(|p| distance(previous, p) < 0.20) {
            return None;
        }
        Some(Self {
            state: WalkState {
                id: plan.id,
                pos,
                yaw: normalize_angle(plan.yaw),
                speed: 0.,
                gait: 0.,
                goal: 0,
                status: Status::Walking,
            },
            goals: plan.goals.to_vec(),
            face: plan.face,
            cruise: plan.cruise,
            blocked_s: 0.,
            preview: false,
            face_departure: false,
        })
    }

    /// At a standing start, turn toward the first target before advancing.
    /// A narrow footway may have no spare width for a moving U-turn.
    pub fn align_departure(mut self) -> Self {
        self.face_departure = self.state.goal == 0 && self.state.speed == 0.;
        self
    }

    /// Take over an uninterrupted leg without restarting its stride.
    pub(super) fn join(mut self, speed: f64, gait: f64) -> Option<Self> {
        if !speed.is_finite() || !(0.0..=self.cruise + 1e-8).contains(&speed) || !gait.is_finite() {
            return None;
        }
        self.state.speed = speed.min(self.cruise);
        self.state.gait = gait;
        Some(self)
    }

    pub fn state(&self) -> WalkState {
        self.state
    }

    fn blocked(&mut self, dt: f64) -> WalkState {
        // A newly invalid surface or collision takes precedence over
        // gradual braking. The last verified feet and target survive.
        self.blocked_s = (self.blocked_s + dt).min(10.);
        self.state.speed = 0.;
        self.state.status = Status::Blocked;
        self.state
    }

    fn face(&mut self, at: P2, dt: f64) -> WalkState {
        self.state.speed = 0.;
        self.state.status = Status::Arrived;
        if let Some(face) = self.face {
            let [dx, dz] = delta(at, face);
            let aim = dx.atan2(dz);
            self.state.yaw = turn(self.state.yaw, aim, dt);
            if normalize_angle(aim - self.state.yaw).abs() > 1e-8 {
                self.state.status = Status::Turning;
            }
        }
        self.state
    }

    /// Returns None for invalid controller inputs. Missing or obstructed
    /// support holds the previous verified pose and retries on the next step.
    pub fn step(
        &mut self,
        dt: f64,
        map: &WalkMap,
        near: &[PedObstacle],
        surface: impl FnMut(P2) -> Option<f64>,
        clear: impl FnMut([f64; 3], [f64; 3], f64) -> bool,
    ) -> Option<WalkState> {
        self.step_limited(dt, map, near, self.cruise, None, surface, clear)
    }

    fn step_limited(
        &mut self,
        dt: f64,
        map: &WalkMap,
        near: &[PedObstacle],
        limit: f64,
        guide: Option<P2>,
        mut surface: impl FnMut(P2) -> Option<f64>,
        mut clear: impl FnMut([f64; 3], [f64; 3], f64) -> bool,
    ) -> Option<WalkState> {
        if !dt.is_finite()
            || dt <= 0.
            || dt > 0.1
            || near.iter().any(|p| {
                !p.pos.into_iter().chain(p.vel).all(f64::is_finite)
                    || !p.radius.is_finite()
                    || p.radius <= 0.
            })
        {
            return None;
        }
        let [x, y, z] = self.state.pos;
        let from = [x, z];
        if supported(map, from, &mut surface).is_none_or(|p| (y - p[1]).abs() > 1e-5)
            || !clear(self.state.pos, self.state.pos, RADIUS)
        {
            return Some(self.blocked(dt));
        }
        if self.state.goal == self.goals.len() {
            return Some(if unobstructed(self.state.id, from, from, dt, near) {
                self.face(from, dt)
            } else {
                self.blocked(dt)
            });
        }
        let goal = self.goals[self.state.goal];
        if supported(map, goal, &mut surface).is_none() {
            return Some(self.blocked(dt));
        }
        if self.face_departure && self.state.speed == 0. {
            let aim = (goal[0] - x).atan2(goal[1] - z);
            if normalize_angle(aim - self.state.yaw).abs() > 1e-8 {
                if !unobstructed(self.state.id, from, from, dt, near) {
                    return Some(self.blocked(dt));
                }
                self.state.yaw = turn(self.state.yaw, aim, dt);
                self.state.status = Status::Turning;
                return Some(self.state);
            }
        }
        self.face_departure = false;
        let last = self.state.goal + 1 == self.goals.len();
        if last
            && distance(from, goal) <= FINISH
            && self.state.speed <= BRAKE * dt
            && map.clear(from, goal)
        {
            if !unobstructed(self.state.id, from, from, dt, near) {
                return Some(self.blocked(dt));
            }
            self.state.goal += 1;
            return Some(self.face(from, dt));
        }

        // The map chooses a visible route around registered barriers.
        let aim = map.steer(from, goal);
        let [dx, dz] = delta(from, aim);
        let range = geom::hypot(dx, dz);
        if range <= 1e-8 || !range.is_finite() {
            return Some(self.blocked(dt));
        }
        let desired = guide.map_or([dx * self.cruise / range, dz * self.cruise / range],
            |direction| direction.map(|v| v * self.cruise));
        let (vel, _) = steer_local_avoidance_squeeze(
            from,
            desired,
            self.cruise,
            self.state.id,
            None,
            RADIUS,
            near,
            self.blocked_s,
            dt,
        );
        let mut aim_yaw = vel[0].atan2(vel[1]);
        if self.preview && limit > 0. && near.is_empty() && range > FINISH {
            // A route through a narrow bend may have valid marks yet
            // graze an edge between them. Probe about half a stride in
            // front, preferring the smallest supported course correction.
            let look = (self.cruise * 0.48).min(range);
            let mut supported_ray = |bearing: f64| {
                let (sin, cos) = bearing.sin_cos();
                let end = [x + look * sin, z + look * cos];
                supported(map, end, &mut surface).is_some_and(|to| {
                    map.clear(from, end) && clear(self.state.pos, to, RADIUS)
                })
            };
            if !supported_ray(aim_yaw) {
                let closer = normalize_angle(self.state.yaw - aim_yaw).signum();
                if let Some(course) = (1..=16).flat_map(|k| {
                    let angle = f64::from(k) * 0.10 * closer;
                    [aim_yaw + angle, aim_yaw - angle]
                }).find(|&angle| supported_ray(angle)) {
                    aim_yaw = course;
                }
            }
        }
        let yaw = turn(self.state.yaw, aim_yaw, dt);
        let alignment = normalize_angle(aim_yaw - yaw).cos().max(0.);
        let mut speed = geom::hypot(vel[0], vel[1]) * alignment;
        if last && aim == goal {
            // Plan a gentle stop with room for the final discrete step.
            // The full braking rate remains available for an abrupt slowdown.
            let deceleration = 0.5 * BRAKE;
            let half = 0.5 * deceleration * dt;
            speed = speed.min((half * half + 2. * deceleration * range).sqrt() - half);
        }
        if self.preview && guide.is_none() && range < 0.5 && alignment < 0.92 {
            // Near a mark, reduce the turning circle below the remaining
            // range. Otherwise forward motion can orbit a close target.
            speed = speed.min(0.70 * PEDESTRIAN_TURN_RATE * range);
        }
        let speed = speed.min(limit).clamp(
            (self.state.speed - BRAKE * dt).max(0.),
            (self.state.speed + ACCEL * dt).min(self.cruise),
        );
        let travel = (speed * dt).min(range);
        let (sin, cos) = yaw.sin_cos();
        let to = [x + travel * sin, z + travel * cos];
        let Some(next) = supported(map, to, &mut surface) else {
            return Some(self.blocked(dt));
        };
        if !map.clear(from, to)
            || !clear(self.state.pos, next, RADIUS)
            || !unobstructed(self.state.id, from, to, dt, near)
        {
            if self.preview && near.is_empty() {
                self.state.yaw = yaw;
            }
            return Some(self.blocked(dt));
        }
        self.state.pos = next;
        self.state.yaw = yaw;
        // A tiny final brake step can round back to the same world
        // position. In that case there is no gait advance to publish.
        self.state.speed = if to == from { 0. } else { travel / dt };
        self.state.status = Status::Walking;
        if to != from {
            self.state.gait += std::f64::consts::PI * cadence_for_speed(self.state.speed) * dt;
        }
        self.blocked_s = (self.blocked_s - 2. * dt).max(0.);
        if !last && distance(to, goal) <= REACH && map.clear(to, goal) {
            self.state.goal += 1;
        } else if !last && self.preview && distance(to, goal) < SOCIAL_GAP {
            // The adaptive sidewalk mode uses intermediate marks only
            // for navigation. During a lateral pass the walker can cross
            // a mark's perpendicular without touching the centreline.
            // Never discard a final destination or cut an unchecked bend.
            let following = self.goals[self.state.goal + 1];
            let axis = delta(goal, following);
            let passed = guide.is_some() && dot(axis, delta(goal, to)) >= 0.
                && dot(axis, delta(from, to)) > 0.;
            // For a sharp bend, start the arc before running out of
            // pavement. The tangent length depends on actual speed.
            let direction = [sin, cos];
            let bend = cross(direction, axis).atan2(dot(direction, axis)).abs();
            let lead = self.state.speed / PEDESTRIAN_TURN_RATE * (bend.min(2.4) * 0.5).tan();
            let corner = bend > 0.6 && distance(to, goal) <= lead.min(0.55);
            if (passed || corner)
                && map.clear(to, following)
                && supported(map, following, &mut surface)
                    .is_some_and(|end| clear(next, end, RADIUS))
            {
                self.state.goal += 1;
            }
        }
        Some(self.state)
    }
}

/// The yielding resident takes the other person's eye position as a target.
/// A renderer with measured eye pivots can replace the estimated midpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncounterGaze {
    pub target_id: u32,
    pub target: [f64; 3],
    pub weight: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncounterCause {
    Clear,
    Crossing,
    Braking,
    Holding,
    Released,
    Passing,
    Rejoining,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncounterState {
    pub walk: WalkState,
    pub yielding: bool,
    pub gaze: Option<EncounterGaze>,
    /// Prediction from the last two realized velocities, before this step.
    pub ttca_s: f64,
    pub projected_miss_m: f64,
    pub cause: EncounterCause,
}

/// Two independent, persistent goal walkers sharing a crossing. Results
/// always follow the caller's original order.
pub struct EncounterPair {
    walkers: [GoalWalker; 2],
    states: [EncounterState; 2],
    priority: Option<usize>,
    flow: Option<Counterflow>,
    adaptive: bool,
    pace_crossings: bool,
    yield_elapsed_s: f64,
}

#[derive(Clone, Copy)]
struct Passage {
    center: P2,
    axis: P2,
    normal: P2,
    offsets: [f64; 2],
    /// The resident making the larger adjustment checks first.
    check_first: usize,
    steering: [bool; 2],
    released: [bool; 2],
}

#[derive(Clone, Copy)]
enum Counterflow {
    Open,
    Passing(Passage),
    Closed { retry_s: f64 },
}

const SOCIAL_GAP: f64 = 1.10;
const SOFT_BRAKE: f64 = 1.2;
const EYE_HEIGHT: f64 = 1.62;

fn horizontal(w: WalkState) -> P2 {
    [w.pos[0], w.pos[2]]
}

fn heading(w: WalkState) -> P2 {
    let (sin, cos) = w.yaw.sin_cos();
    [sin, cos]
}

fn velocity(w: WalkState) -> P2 {
    heading(w).map(|d| d * w.speed)
}

fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: P2, b: P2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn closest(r: P2, v: P2, horizon: f64) -> (f64, f64) {
    let vv = dot(v, v);
    let t = if vv > 1e-10 { (-dot(r, v) / vv).clamp(0., horizon) } else { 0. };
    (t, geom::hypot(r[0] + v[0] * t, r[1] + v[1] * t))
}

impl Passage {
    /// Choose two clear parallel strips at the projected meeting. Sample
    /// only once per encounter, then keep the selected sides through the
    /// pass. No temporary mark is inserted into either resident's plan.
    fn choose(
        walkers: &[GoalWalker; 2],
        ttca: f64,
        map: &WalkMap,
        surface: &mut impl FnMut(P2) -> Option<f64>,
        clear: &mut impl FnMut([f64; 3], [f64; 3], f64) -> bool,
    ) -> Option<Self> {
        let [mut a, mut b] = walkers.each_ref().map(GoalWalker::state);
        // A stopped pair has no relative velocity. For a retry only,
        // project their intended speeds from the current verified poses.
        let retry = a.speed == 0. && b.speed == 0.;
        if retry {
            a.speed = walkers[0].cruise;
            b.speed = walkers[1].cruise;
        }
        let relative = delta(velocity(b), velocity(a));
        let ttca = if retry {
            closest(delta(horizontal(b), horizontal(a)), relative, crate::behavior::KINEMATIC_HORIZON_S).0
        } else { ttca };
        let speed = geom::hypot(relative[0], relative[1]);
        if speed < 1e-8 {
            return None;
        }
        let axis = relative.map(|v| v / speed);
        let normal = [-axis[1], axis[0]];
        let meeting = [a, b].map(|w| {
            let p = horizontal(w);
            let v = velocity(w);
            [p[0] + v[0] * ttca, p[1] + v[1] * ttca]
        });
        let center = std::array::from_fn(|k| (meeting[0][k] + meeting[1][k]) * 0.5);
        let preferred = [0, 1].map(|i| dot(normal, delta(center, meeting[i])));
        let side = if preferred[0] < -0.03 { -1. } else { 1. };
        let mut lanes = [Vec::new(), Vec::new()];
        for i in 0..2 {
            let w = &walkers[i];
            let goal = *w.goals.get(w.state.goal)?;
            let goal = supported(map, goal, surface)?;
            let sign = if i == 0 { 1. } else { -1. };
            let point = |offset: f64, along: f64| {
                std::array::from_fn(|k| center[k] + offset * normal[k] + along * sign * axis[k])
            };
            for sample in -20..=20 {
                let offset = f64::from(sample) * 0.05;
                let Some(entry) = supported(map, point(offset, -0.35), surface) else { continue };
                let Some(exit) = supported(map, point(offset, 0.35), surface) else { continue };
                let path = [w.state.pos, entry, exit, goal];
                if path.windows(2).all(|p| {
                    map.clear([p[0][0], p[0][2]], [p[1][0], p[1][2]])
                        && clear(p[0], p[1], RADIUS)
                }) {
                    lanes[i].push(offset);
                }
            }
        }
        let mut best = None;
        for &left in &lanes[0] {
            for &right in &lanes[1] {
                let gap = (left - right).abs();
                if gap < 2. * RADIUS + 0.06 { continue; }
                // Allow a narrower pass only when the full social gap
                // cannot fit. Prefer the side implied by the actual miss.
                let shortfall = (SOCIAL_GAP + 0.04 - gap).max(0.);
                let opposite = (left - right) * side < 0.;
                let deviation = (left - preferred[0]).powi(2) + (right - preferred[1]).powi(2);
                let tie = if a.id < b.id { left.abs() } else { right.abs() };
                let score = (shortfall, opposite, deviation, tie);
                if best.is_none_or(|(old, _)| score < old) {
                    best = Some((score, [left, right]));
                }
            }
        }
        let (_, offsets) = best?;
        let changes = [0, 1].map(|i| (offsets[i] - preferred[i]).abs());
        let check_first = if (changes[0] - changes[1]).abs() < 0.01 {
            usize::from(a.id > b.id)
        } else {
            usize::from(changes[1] > changes[0])
        };
        Some(Self {
            center, axis, normal, offsets, check_first,
            steering: [false; 2], released: [false; 2],
        })
    }

    /// Steer toward the chosen strip with a shrinking lookahead. The
    /// normal error decays without a hard turn at the meeting point.
    fn guide(self, i: usize, state: WalkState) -> P2 {
        let sign = if i == 0 { 1. } else { -1. };
        let local = delta(self.center, horizontal(state));
        let ahead = -sign * dot(local, self.axis);
        let lookahead = (ahead - 0.35).max(0.6);
        let correction = self.offsets[i] - dot(local, self.normal);
        let length = geom::hypot(lookahead, correction);
        std::array::from_fn(|k| (sign * self.axis[k] * lookahead + self.normal[k] * correction) / length)
    }

    /// Each walker commits to the strip when their own necessary heading
    /// change becomes material. Keep the shared side choice, but let the
    /// smaller correction start later while the projected gap permits it.
    fn adaptive_guides(
        &mut self, walkers: &[GoalWalker; 2], map: &WalkMap, dt: f64,
        miss: f64,
    ) -> ([Option<P2>; 2], [bool; 2]) {
        let states = walkers.each_ref().map(GoalWalker::state);
        let direct = walkers.each_ref().map(|w| {
            let from = horizontal(w.state);
            let Some(&goal) = w.goals.get(w.state.goal) else { return heading(w.state) };
            let aim = map.steer(from, goal);
            let length = distance(from, aim);
            if length < 1e-8 { heading(w.state) } else { delta(from, aim).map(|v| v / length) }
        });
        let mut courses = direct;
        let mut beyond = [false; 2];
        for i in 0..2 {
            let sign = if i == 0 { 1. } else { -1. };
            let along = sign * dot(self.axis, delta(self.center, horizontal(states[i])));
            beyond[i] = along >= 0.;
            if self.released[i] { continue; }
            let strip = self.guide(i, states[i]);
            let bend = cross(direct[i], strip).atan2(dot(direct[i], strip)).abs();
            self.steering[i] |= bend >= 0.18 || miss < 2. * RADIUS + 0.10 || along >= -0.9;
            if self.steering[i] { courses[i] = strip; }
        }

        // Test each return against the other resident's proposed course,
        // including any earlier release in this step. A nearby walker can
        // stay on the strip while the other clears their own crossing.
        let r = delta(horizontal(states[0]), horizontal(states[1]));
        let gap = geom::hypot(r[0], r[1]);
        let mut rejoining = [false; 2];
        for i in [self.check_first, 1 - self.check_first] {
            if self.released[i] || !beyond[i] || gap < SOCIAL_GAP { continue; }
            let mut trial = courses;
            trial[i] = direct[i];
            let velocities = [0, 1].map(|k| trial[k].map(|v| v * states[k].speed));
            let relative = delta(velocities[0], velocities[1]);
            if dot(r, relative) >= 0. || closest(r, relative, crate::behavior::KINEMATIC_HORIZON_S).1 > SOCIAL_GAP {
                self.released[i] = true;
                rejoining[i] = true;
                courses = trial;
            }
        }
        let guides = [0, 1].map(|i| {
            if !self.steering[i] { return None; }
            // Rotate the requested course itself. The standard controller
            // still enforces its turn rate and keeps its normal cruise.
            let bearing = courses[i][0].atan2(courses[i][1]);
            let yaw = states[i].yaw;
            let arc = 0.65 * PEDESTRIAN_TURN_RATE * dt;
            let bend = normalize_angle(bearing - yaw);
            if self.released[i] && (bend.abs() <= arc || bend.abs() > 0.6) { return None; }
            let angle = yaw + bend.clamp(-arc, arc);
            Some([angle.sin(), angle.cos()])
        });
        (guides, rejoining)
    }
}

/// Estimate when each walking ray reaches their shared intersection.
/// Only use the ID to break a tie or when no forward intersection exists.
fn first_to_cross([a, b]: [WalkState; 2]) -> usize {
    let r = delta(horizontal(a), horizontal(b));
    let va = velocity(a);
    let vb = velocity(b);
    let det = cross(va, vb);
    if det.abs() > 1e-8 {
        let ta = cross(r, vb) / det;
        let tb = cross(r, va) / det;
        if ta >= 0. && tb >= 0. && (ta - tb).abs() > 1e-6 {
            return usize::from(tb < ta);
        }
    }
    usize::from(a.id > b.id)
}

/// Brake early, reserving a full shoulder gap from the priority walker’s
/// line. For an oblique crossing, convert lateral room into distance along
/// the yielding walker's own line before evaluating the stopping distance.
// When two residents are already walking, a small change of pace may
// suffice. Search from a safe stop toward the original cruise, keeping
// the same side of the first walker's path. Recheck on every step.
fn crossing_pace(first: WalkState, second: WalkState, cruise: f64, dt: f64) -> f64 {
    let r = delta(horizontal(first), horizontal(second));
    let safe = |speed: f64| {
        let velocity_b = heading(second).map(|d| d * speed);
        let v = delta(velocity(first), velocity_b);
        closest(r, v, 4.).1 >= SOCIAL_GAP
    };
    if !safe(0.) {
        return yield_speed(first, second, dt);
    }
    if safe(cruise) {
        return cruise;
    }
    let mut lo = 0.;
    let mut hi = cruise;
    for _ in 0..10 {
        let mid = (lo + hi) * 0.5;
        if safe(mid) { lo = mid; } else { hi = mid; }
    }
    // A shuffling half-step reads as indecision. In that case finish
    // braking, then restart once there is room for a real step.
    if lo < 0.45 || second.speed == 0. {
        yield_speed(first, second, dt)
    } else {
        lo.max(yield_speed(first, second, dt))
    }
}

fn yield_speed(first: WalkState, second: WalkState, dt: f64) -> f64 {
    let r = delta(horizontal(first), horizontal(second));
    let axis = heading(first);
    let offset = cross(axis, r);
    let approach = -offset.signum() * cross(axis, heading(second));
    let brake = if approach > 1e-8 {
        let room = ((offset.abs() - SOCIAL_GAP) / approach).max(1e-8);
        SOFT_BRAKE.max(second.speed * second.speed / (2. * room))
    } else { SOFT_BRAKE };
    (second.speed - brake.min(BRAKE) * dt).max(0.)
}

// Estimate the next stopped position using discrete steps and the same
// braking rate as the yielding controller. Never write it to the walker.
fn stop_point(first: WalkState, second: WalkState, dt: f64) -> P2 {
    let next = yield_speed(first, second, dt);
    let decrement = (second.speed - next).max(1e-8);
    let n = (next / decrement).ceil();
    let along = dt * n * (next - 0.5 * (n - 1.) * decrement);
    let h = heading(second);
    let p = horizontal(second);
    [p[0] + h[0] * along, p[1] + h[1] * along]
}

fn passing_room(a: &GoalWalker, b: &GoalWalker, dt: f64) -> f64 {
    let held = stop_point(a.state, b.state, dt);
    let path_gap = |walker: &GoalWalker, p: P2| {
        let mut from = horizontal(walker.state);
        let mut gap = distance(from, p);
        for &to in &walker.goals[walker.state.goal..] {
            gap = gap.min(geom::dist_to_polyline(&[from, to], p[0], p[1]));
            from = to;
        }
        gap
    };
    let terminal = *a.goals.last().expect("validated nonempty plan");
    path_gap(a, held).min(path_gap(b, terminal))
}

impl EncounterPair {
    pub fn new(walkers: [GoalWalker; 2]) -> Option<Self> {
        Self::begin(walkers, None)
    }

    /// Reciprocal passing on a surveyed sidewalk. The two original plans
    /// remain intact. A missing safe passage stops the walkers at the gap.
    pub fn counterflow(walkers: [GoalWalker; 2]) -> Option<Self> {
        let mut pair = Self::begin(walkers, None)?;
        pair.flow = Some(Counterflow::Open);
        Some(pair)
    }

    /// Opt in to independent steering and release. `counterflow` remains
    /// the original controller for exact, same-input comparisons.
    /// Intermediate marks are passable navigation hints in this mode.
    /// A required stop must be the last destination of its own plan.
    pub fn counterflow_adaptive(walkers: [GoalWalker; 2]) -> Option<Self> {
        let mut pair = Self::counterflow(walkers)?;
        pair.adaptive = true;
        for w in &mut pair.walkers { w.preview = true; }
        Some(pair)
    }

    pub(super) fn daily(walkers: [GoalWalker; 2]) -> Option<Self> {
        let mut pair = Self::counterflow_adaptive(walkers)?;
        pair.pace_crossings = true;
        Some(pair)
    }

    /// An explicitly privileged route overrides inferred arrival order.
    /// The right of way is attached to the citizen, never the array index.
    pub fn with_priority(walkers: [GoalWalker; 2], citizen_id: u32) -> Option<Self> {
        let priority = walkers.iter().position(|w| w.state.id == citizen_id)?;
        Self::begin(walkers, Some(priority))
    }

    fn begin(walkers: [GoalWalker; 2], priority: Option<usize>) -> Option<Self> {
        let [a, b] = walkers.each_ref().map(GoalWalker::state);
        let distance = distance(horizontal(a), horizontal(b));
        if a.id == b.id || !distance.is_finite()
            || (distance < 2. * RADIUS && (a.pos[1] - b.pos[1]).abs() < EYE_HEIGHT)
        {
            return None;
        }
        let states = [a, b].map(|walk| EncounterState {
            walk, yielding: false, gaze: None, ttca_s: 0.,
            projected_miss_m: distance, cause: EncounterCause::Clear,
        });
        Some(Self { walkers, states, priority, flow: None, adaptive: false, pace_crossings: false, yield_elapsed_s: 0. })
    }

    pub fn state(&self) -> [EncounterState; 2] {
        self.states
    }

    /// Advance both from one snapshot, with the same surface and swept
    /// clearance checks as a single walker. The peer is handled here, so
    /// its presence cannot perturb an otherwise clear route.
    pub fn step(
        &mut self,
        dt: f64,
        map: &WalkMap,
        mut surface: impl FnMut(P2) -> Option<f64>,
        mut clear: impl FnMut([f64; 3], [f64; 3], f64) -> bool,
    ) -> Option<[EncounterState; 2]> {
        if !dt.is_finite() || dt <= 0. || dt > 0.1 {
            return None;
        }
        let before = self.states.map(|s| s.walk);
        // Stay with the same right of way while braking changes the ETAs.
        let first = self.priority
            .or_else(|| self.states.iter().position(|s| s.yielding).map(|i| 1 - i))
            .unwrap_or_else(|| {
                let winner = first_to_cross(before);
                let other = 1 - winner;
                if self.adaptive && matches!(self.flow, Some(Counterflow::Open))
                    && dot(heading(before[0]), heading(before[1])) >= -0.8
                    && before.iter().all(|s| s.speed > 0.)
                {
                    let a = &self.walkers[winner];
                    let b = &self.walkers[other];
                    let room = passing_room(a, b, dt);
                    if room < 2. * RADIUS + 0.08 && passing_room(b, a, dt) > room {
                        return other;
                    }
                }
                winner
            });
        let second = 1 - first;
        let a = before[first];
        let b = before[second];
        let r = delta(horizontal(b), horizontal(a));
        let relative = delta(velocity(b), velocity(a));
        let (ttca_s, projected_miss_m) = closest(r, relative, crate::behavior::KINEMATIC_HORIZON_S);
        let same_level = (a.pos[1] - b.pos[1]).abs() < EYE_HEIGHT;
        let conflict = same_level && a.speed > 0. && b.speed > 0. && ttca_s > 0.
            && projected_miss_m < SOCIAL_GAP;
        let transverse = self.adaptive && matches!(self.flow, Some(Counterflow::Open))
            && dot(heading(a), heading(b)) >= -0.8;
        let crossing = conflict && (self.flow.is_none() || transverse)
            && cross(heading(a), heading(b)).abs() > 0.08;
        let mut rejoining = [false; 2];
        let mut guides = [None; 2];
        if let Some(mode) = self.flow {
            self.flow = Some(match mode {
                Counterflow::Open if conflict && !self.states[second].yielding
                    && dot(heading(a), heading(b)) < -0.8 => {
                    Passage::choose(&self.walkers, ttca_s, map, &mut surface, &mut clear)
                        .map_or(Counterflow::Closed { retry_s: 0.25 }, Counterflow::Passing)
                }
                // A blocked passage can become clear as streamed support
                // appears or an obstacle moves. Only rescan at rest, at
                // most four times per second, without resetting either plan.
                Counterflow::Closed { retry_s } if a.speed == 0. && b.speed == 0. => {
                    if retry_s > dt {
                        Counterflow::Closed { retry_s: retry_s - dt }
                    } else {
                        Passage::choose(&self.walkers, ttca_s, map, &mut surface, &mut clear)
                            .map_or(Counterflow::Closed { retry_s: 0.25 }, Counterflow::Passing)
                    }
                }
                Counterflow::Passing(lane) if !self.adaptive => {
                    let separation = delta(horizontal(before[1]), horizontal(before[0]));
                    if dot(lane.axis, separation) >= 0. && dot(r, relative) >= 0.
                        && geom::hypot(r[0], r[1]) >= SOCIAL_GAP
                    {
                        rejoining = [true; 2];
                        Counterflow::Open
                    } else { mode }
                }
                _ => mode,
            });
        }
        if let Some(Counterflow::Passing(mut lane)) = self.flow {
            if self.adaptive {
                (guides, rejoining) = lane.adaptive_guides(&self.walkers, map, dt, projected_miss_m);
                self.flow = Some(if lane.released == [true; 2] && guides == [None; 2] {
                    Counterflow::Open
                } else {
                    Counterflow::Passing(lane)
                });
            } else {
                guides = [0, 1].map(|i| Some(lane.guide(i, before[i])));
            }
        }
        let passing = matches!(self.flow, Some(Counterflow::Passing(_)));
        let closed = matches!(self.flow, Some(Counterflow::Closed { .. }));

        // The predicted miss grows as soon as braking succeeds. Keep the
        // commitment until the priority walker has cleared the forward ray
        // and is separating, even while the yielding resident is stationary.
        let forward = heading(b);
        let side = cross(forward, r);
        let clear_lane = (self.adaptive && a.status == Status::Arrived)
            || dot(r, velocity(a)) >= 0.
            && (dot(forward, r) <= 0. || side.abs() >= SOCIAL_GAP)
            && geom::hypot(r[0], r[1]) >= SOCIAL_GAP;
        let was_yielding = self.states[second].yielding;
        let yielding = same_level && if was_yielding { !clear_lane } else { crossing };
        self.yield_elapsed_s = if yielding { self.yield_elapsed_s + dt } else { 0. };

        let blocked_s = self.walkers.each_ref().map(|w| w.blocked_s);
        let mut after = before;
        for i in [first, second] {
            let walker = &mut self.walkers[i];
            let limit = if closed {
                (before[i].speed - SOFT_BRAKE * dt).max(0.)
            } else if i == second && yielding {
                if self.pace_crossings {
                    crossing_pace(a, b, walker.cruise, dt)
                } else {
                    yield_speed(a, b, dt)
                }
            } else { walker.cruise };
            after[i] = if closed && before[i].speed == 0. {
                walker.blocked(dt)
            } else {
                let peer = if self.adaptive && yielding && i == first {
                    Some(stop_point(a, b, dt))
                } else if self.adaptive && before[1 - i].status == Status::Arrived {
                    Some(horizontal(before[1 - i]))
                } else { None };
                // Preview the waiting body as well as the curb. The
                // simultaneous swept guard below still checks actual travel.
                let avoid = |p: [f64; 3], q: [f64; 3], radius: f64| {
                    if let Some([x, z]) = peer {
                        let gap = geom::dist_to_polyline(&[[p[0], p[2]], [q[0], q[2]]], x, z);
                        let current = geom::hypot(p[0] - x, p[2] - z);
                        if gap + 1e-9 < (2. * radius + 0.08).min(current) { return false; }
                    }
                    clear(p, q, radius)
                };
                walker.step_limited(dt, map, &[], limit, guides[i], &mut surface, avoid)?
            };
        }

        // A simultaneous swept test covers late, unsolvable conflicts.
        // Revoke the yielding step first, then the priority step if needed.
        // Never push either body off its verified support.
        for i in [second, first] {
            let end = delta(horizontal(after[second]), horizontal(after[first]));
            if !same_level || closest(r, delta(r, end), 1.).1 >= 2. * RADIUS {
                break;
            }
            self.walkers[i].state = before[i];
            self.walkers[i].blocked_s = blocked_s[i];
            after[i] = self.walkers[i].blocked(dt);
        }

        for i in [first, second] {
            let walk = after[i];
            let other = after[1 - i];
            let waiting = i == second && yielding;
            let cause = if walk.status == Status::Blocked || closed {
                EncounterCause::Blocked
            } else if rejoining[i] {
                EncounterCause::Rejoining
            } else if matches!(self.flow, Some(Counterflow::Passing(lane)) if !lane.released[i]) {
                EncounterCause::Passing
            } else if waiting && walk.speed == 0. {
                EncounterCause::Holding
            } else if waiting {
                EncounterCause::Braking
            } else if i == second && was_yielding {
                EncounterCause::Released
            } else if yielding {
                EncounterCause::Crossing
            } else {
                EncounterCause::Clear
            };
            let prior = self.states[i].gaze.map_or(0., |g| f64::from(g.weight));
            let facing = dot(heading(walk), delta(horizontal(walk), horizontal(other))) > 0.;
            // Strangers need to read the intended passing side, not
            // track each other's faces over their shoulders. The one
            // moving farther checks first. A later glance confirms the
            // gap. Both can refocus on the path before drawing level.
            let check = match self.flow {
                Some(Counterflow::Passing(lane)) if i == lane.check_first => ttca_s > 1.12,
                Some(Counterflow::Passing(_)) => (0.64..1.00).contains(&ttca_s),
                _ => false,
            };
            // Acknowledge the stop once. The walker in motion checks the gap
            // later. A long hold alone is no reason to keep staring.
            let acknowledge = yielding && (!self.adaptive || if waiting {
                self.yield_elapsed_s <= 0.52 || (0.32..0.62).contains(&ttca_s)
            } else if self.pace_crossings {
                // Briefly acknowledge a daily yield while the other person
                // is still ahead, even when their stop moves closest approach.
                (0.10..0.42).contains(&self.yield_elapsed_s)
            } else {
                (0.74..1.14).contains(&ttca_s)
            });
            let look = acknowledge || check || closed && conflict;
            let weight = if look && facing && walk.status != Status::Blocked {
                (prior + dt * 4.).min(if waiting { 0.8 } else if passing { 0.65 } else { 0.5 })
            } else { (prior - dt * 3.).max(0.) };
            // Release attention before the other person leaves peripheral
            // view. An easing tail must not pull the eyes behind the head.
            let weight = if self.pace_crossings {
                let to_other = delta(horizontal(walk), horizontal(other));
                let cosine = dot(heading(walk), to_other) / to_other[0].hypot(to_other[1]).max(1e-6);
                let cone = ((cosine - 0.26) / (0.64 - 0.26)).clamp(0., 1.);
                weight.min(0.8 * cone * cone * (3. - 2. * cone))
            } else { weight };
            let gaze = (weight > 0.).then_some(EncounterGaze {
                target_id: other.id,
                target: [other.pos[0], other.pos[1] + EYE_HEIGHT, other.pos[2]],
                weight: weight as f32,
            });
            self.states[i] = EncounterState {
                walk, yielding: waiting, gaze, ttca_s, projected_miss_m, cause,
            };
        }
        Some(self.states)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 1. / 60.;

    fn floor([x, z]: P2) -> Option<f64> {
        Some(41. + 0.03 * x - 0.065 * z)
    }

    fn clear(a: [f64; 3], b: [f64; 3], radius: f64) -> bool {
        radius == RADIUS && [a, b].iter().all(|&[x, y, z]| floor([x, z]) == Some(y))
    }

    fn plan(goals: &[P2]) -> GoalPlan<'_> {
        GoalPlan {
            id: 307,
            start: [0., 0.],
            yaw: 0.,
            cruise: 1.3,
            goals,
            face: None,
        }
    }

    #[test]
    fn a_stopped_shopper_reverses_without_cutting_across_the_curb() {
        for hz in [30, 60, 120] {
            let map = WalkMap::default();
            let strip = |p: [f64; 3], q: [f64; 3], radius: f64| {
                clear(p, q, radius) && p[0].abs().max(q[0].abs()) + radius <= 0.40
            };
            let mut actor = GoalWalker::new(plan(&[[0., -4.]]), &map, floor, strip)
                .unwrap()
                .align_departure();
            let dt = 1. / f64::from(hz);
            let mut turns = 0;
            for _ in 0..hz * 8 {
                let s = actor.step(dt, &map, &[], floor, strip).unwrap();
                assert_ne!(s.status, Status::Blocked);
                if s.status == Status::Turning {
                    turns += 1;
                    assert_eq!((s.pos, s.speed, s.gait), ([0., 41., 0.], 0., 0.));
                }
                if s.status == Status::Arrived {
                    break;
                }
            }
            assert!(turns > 1);
            assert_eq!(actor.state().status, Status::Arrived);
        }
    }

    #[test]
    fn encounter_counterflow_passes_on_a_narrow_supported_sidewalk() {
        let map = WalkMap::default();
        let straight = [[0., 4.]];
        let back = [[0., -4.]];
        let mut a = plan(&straight);
        a.start = [0., -4.];
        let mut b = plan(&back);
        b.id = 619;
        b.start = [0., 4.];
        b.yaw = std::f64::consts::PI;
        let sidewalk = |p: [f64; 3], q: [f64; 3], radius: f64| {
            clear(p, q, radius) && p[0].abs().max(q[0].abs()) + radius <= 1.07
        };
        let walkers = || [
            GoalWalker::new(a, &map, floor, sidewalk).unwrap(),
            GoalWalker::new(b, &map, floor, sidewalk).unwrap(),
        ];
        for hz in [30, 60, 120] {
            let dt = 1. / f64::from(hz);
            let mut pair = EncounterPair::counterflow(walkers()).unwrap();
            let [left, right] = walkers();
            let mut reverse = EncounterPair::counterflow([right, left]).unwrap();
            let mut passed = false;
            let mut rejoined = false;
            let mut gaze = false;
            let mut narrowest = f64::INFINITY;
            for _ in 0..10 * hz {
                let previous = pair.state();
                let [first, second] = pair.step(dt, &map, floor, sidewalk).unwrap();
                assert_eq!(reverse.step(dt, &map, floor, sidewalk), Some([second, first]));
                let gap = distance(horizontal(first.walk), horizontal(second.walk));
                narrowest = narrowest.min(gap);
                for (i, state) in [first, second].into_iter().enumerate() {
                    assert_ne!(state.cause, EncounterCause::Blocked);
                    assert!(!state.yielding);
                    assert!(sidewalk(previous[i].walk.pos, state.walk.pos, RADIUS));
                    assert!((distance(horizontal(previous[i].walk), horizontal(state.walk))
                        - state.walk.speed * dt).abs() < 1e-8);
                    if let Some(look) = state.gaze {
                        assert_eq!(look.target_id, if i == 0 { b.id } else { a.id });
                        gaze = true;
                    }
                }
                if first.cause == EncounterCause::Passing {
                    assert!(!rejoined && first.walk.speed > 1. && second.walk.speed > 1.);
                    assert!(first.walk.pos[0] < 0. && second.walk.pos[0] > 0.);
                    passed = true;
                }
                if first.cause == EncounterCause::Rejoining {
                    assert!(passed && !rejoined && first.walk.pos[2] > second.walk.pos[2]);
                    rejoined = true;
                }
            }
            assert!(gaze && passed && rejoined && narrowest >= 1.05, "{hz} Hz: {narrowest} m");
            for (s, goal) in pair.state().into_iter().zip([straight[0], back[0]]) {
                assert_eq!(s.walk.status, Status::Arrived);
                assert!(s.gaze.is_none() && distance(horizontal(s.walk), goal) <= FINISH);
            }
        }
    }

    #[test]
    fn encounter_retries_a_closed_passage_without_shuffling_or_resetting_goals() {
        let map = WalkMap::default();
        let mut a = plan(&[[0., 4.]]);
        a.start = [0., -4.];
        let mut b = plan(&[[0., -4.]]);
        b.start = [0., 4.];
        b.yaw = std::f64::consts::PI;
        b.id = 619;
        for hz in [30, 60, 120] {
            let dt = 1. / f64::from(hz);
            let mut pair = EncounterPair::counterflow([
                GoalWalker::new(a, &map, floor, clear).unwrap(),
                GoalWalker::new(b, &map, floor, clear).unwrap(),
            ]).unwrap();
            let mut stopped = 0;
            let mut passed = false;
            for tick in 0..14 * hz {
                let closed = tick < 6 * hz;
                let before = pair.state();
                let states = pair.step(dt, &map, floor, |p, q, radius| {
                    clear(p, q, radius) && (!closed || p[0].abs().max(q[0].abs()) < 0.1)
                }).unwrap();
                assert!(distance(horizontal(states[0].walk), horizontal(states[1].walk)) >= 2. * RADIUS);
                if closed && states.iter().all(|s| s.walk.status == Status::Blocked) {
                    stopped += 1;
                    for i in 0..2 {
                        assert_eq!(states[i].walk.gait, before[i].walk.gait);
                        assert_eq!(states[i].walk.pos, before[i].walk.pos);
                        assert_eq!(states[i].walk.goal, 0);
                    }
                }
                if states[0].cause == EncounterCause::Passing {
                    assert!(!closed);
                    passed = true;
                }
            }
            assert!(stopped >= hz && passed);
            for (s, plan) in pair.state().into_iter().zip([a, b]) {
                assert_eq!(s.walk.id, plan.id);
                assert_eq!(s.walk.status, Status::Arrived);
                assert!(distance(horizontal(s.walk), plan.goals[0]) <= FINISH);
            }
        }
    }

    #[test]
    fn encounter_independent_turns_preserve_cruise_and_rejoin_safely() {
        let map = WalkMap::default();
        let north = [[-0.425, 4.]];
        let south = [[0.425, -4.]];
        let mut a = plan(&north);
        a.start = [-0.425, -4.];
        a.cruise = 1.;
        let mut b = plan(&south);
        b.id = 619;
        b.start = [0.425, 4.];
        b.yaw = std::f64::consts::PI;
        b.cruise = 1.5;
        let sidewalk = |p: [f64; 3], q: [f64; 3], radius: f64| {
            clear(p, q, radius) && p[0].abs().max(q[0].abs()) + radius <= 1.07
        };
        let walkers = || [
            GoalWalker::new(a, &map, floor, sidewalk).unwrap(),
            GoalWalker::new(b, &map, floor, sidewalk).unwrap(),
        ];
        for hz in [30, 60, 120] {
            let dt = 1. / f64::from(hz);
            let mut pair = EncounterPair::counterflow_adaptive(walkers()).unwrap();
            let [left, right] = walkers();
            let mut reverse = EncounterPair::counterflow_adaptive([right, left]).unwrap();
            let mut control = EncounterPair::counterflow(walkers()).unwrap();
            let mut turns = [None; 2];
            let mut releases = [None; 2];
            let mut heading_changes = 0;
            let mut contacts = 0;
            let mut active = false;
            for tick in 0..12 * hz {
                let before = pair.state();
                let states = pair.step(dt, &map, floor, sidewalk).unwrap();
                assert_eq!(reverse.step(dt, &map, floor, sidewalk), Some([states[1], states[0]]));
                let old = control.step(dt, &map, floor, sidewalk).unwrap();
                active |= states.iter().any(|s| s.cause == EncounterCause::Passing);
                if !active { assert_eq!(states, old); }
                let gap = distance(horizontal(states[0].walk), horizontal(states[1].walk));
                assert!(gap >= 1.05, "{hz} Hz, {tick}: {gap}");
                let mut turning = [false; 2];
                for i in 0..2 {
                    let s = states[i];
                    assert_ne!(s.walk.status, Status::Blocked);
                    assert!(sidewalk(before[i].walk.pos, s.walk.pos, RADIUS));
                    if s.cause == EncounterCause::Passing || s.cause == EncounterCause::Rejoining {
                        assert!((s.walk.speed - [a.cruise, b.cruise][i]).abs() < 1e-8);
                    }
                    let turn = normalize_angle(s.walk.yaw - before[i].walk.yaw).abs();
                    turning[i] = turn > 0.3 * dt;
                    if turning[i] {
                        turns[i].get_or_insert(tick);
                        heading_changes += 1;
                    }
                    if s.cause == EncounterCause::Rejoining {
                        assert!(releases[i].replace(tick).is_none());
                        assert!(gap >= SOCIAL_GAP);
                    }
                }
                contacts += usize::from(turning[0] && turning[1]);
            }
            assert!(turns.iter().all(Option::is_some) && turns[0] != turns[1]);
            assert!(releases.iter().all(Option::is_some) && releases[0] != releases[1]);
            assert!(contacts * 2 < heading_changes);
            for (s, plan) in pair.state().into_iter().zip([a, b]) {
                assert_eq!(s.walk.status, Status::Arrived);
                assert_eq!(s.walk.goal, plan.goals.len());
                assert!(distance(horizontal(s.walk), plan.goals[0]) <= FINISH);
            }
        }
    }

    #[test]
    fn sidewalk_crossing_accounts_for_the_second_leg_and_releases_the_stopped_walker() {
        let map = WalkMap::default();
        let mut a = plan(&[[-0.37, -4.6]]);
        a.yaw = (-0.37f64).atan2(-4.6);
        a.cruise = 0.98;
        let mut b = plan(&[[0.1, -1.88], [0.1, 0.55]]);
        b.id = 628;
        b.start = [-0.95, -2.7];
        b.yaw = 1.05f64.atan2(0.82);
        b.cruise = 1.34;
        for hz in [30, 60, 120] {
            let dt = 1. / f64::from(hz);
            let build = |plan| GoalWalker::new(plan, &map, floor, clear).unwrap();
            let mut pair = EncounterPair::counterflow_adaptive([build(a), build(b)]).unwrap();
            let mut rev = EncounterPair::counterflow_adaptive([build(b), build(a)]).unwrap();
            let mut holds = 0;
            let mut releases = 0;
            let mut looks = [0; 2];
            let mut attentive_holds = 0;
            for _ in 0..12 * hz {
                let prev = pair.state();
                let [left, right] = pair.step(dt, &map, floor, clear).unwrap();
                assert_eq!(rev.step(dt, &map, floor, clear), Some([right, left]));
                assert!(distance(horizontal(left.walk), horizontal(right.walk)) >= 2. * RADIUS);
                for (i, (state, peer)) in [(left, right), (right, left)].into_iter().enumerate() {
                    if let Some(gaze) = state.gaze {
                        assert_eq!(gaze.target_id, peer.walk.id);
                        looks[i] += 1;
                    }
                }
                if right.cause == EncounterCause::Holding {
                    attentive_holds += usize::from(right.gaze.is_some());
                    assert_eq!(right.walk.gait, prev[1].walk.gait);
                    assert_eq!(right.walk.pos, prev[1].walk.pos);
                    holds += 1;
                }
                releases += usize::from(right.cause == EncounterCause::Released);
            }
            assert!(holds > 0 && releases == 1, "{hz} Hz {holds} held, {releases} releases");
            assert!(looks.iter().all(|&n| n > 0) && attentive_holds < holds);
            assert!(pair.state().iter().all(|s| s.gaze.is_none()));
            for (state, plan) in pair.state().into_iter().zip([a, b]) {
                assert_eq!(state.walk.id, plan.id);
                assert_eq!(state.walk.status, Status::Arrived);
                assert!(distance(horizontal(state.walk), *plan.goals.last().unwrap()) <= FINISH);
            }
        }
    }

    #[test]
    fn sidewalk_does_not_cut_an_unverified_corner() {
        let map = WalkMap::default();
        let goals = [[0., 1.5], [2., 1.5]];
        let mut walker = GoalWalker::new(plan(&goals), &map, floor, clear).unwrap();
        walker.preview = true;
        for _ in 0..150 {
            let before = walker.state();
            let now = walker.step(DT, &map, &[], floor, |p, q, r| {
                clear(p, q, r) && p[0].abs().max(q[0].abs()) < 0.05
            }).unwrap();
            if now.goal != before.goal {
                assert!(distance(horizontal(now), goals[0]) <= REACH);
            }
            assert!(now.pos[0].abs() < 0.05);
        }
        assert_ne!(walker.state().status, Status::Arrived);
    }

    #[test]
    fn encounter_clear_control_matches_two_independent_walkers() {
        let map = WalkMap::default();
        let goals = [[0., 5.]];
        let other_goals = [[2., 5.]];
        let mut other = plan(&other_goals);
        other.start = [2., 0.];
        other.id = 619;
        let walkers = || [
            GoalWalker::new(plan(&goals), &map, floor, clear).unwrap(),
            GoalWalker::new(other, &map, floor, clear).unwrap(),
        ];
        let mut control = walkers();
        let mut pair = EncounterPair::new(walkers()).unwrap();
        let initial = pair.state();
        assert!(pair.step(f64::NAN, &map, floor, clear).is_none());
        assert_eq!(pair.state(), initial);
        for _ in 0..360 {
            let actual = pair.step(DT, &map, floor, clear).unwrap();
            for i in 0..2 {
                let expected = control[i].step(DT, &map, &[], floor, clear).unwrap();
                assert_eq!(actual[i].walk, expected);
                assert_eq!(actual[i].cause, EncounterCause::Clear);
                assert!(!actual[i].yielding && actual[i].gaze.is_none());
            }
        }
        assert!(pair.state().iter().all(|s| s.walk.status == Status::Arrived));
    }

    #[test]
    fn encounter_prioritized_crossing_brakes_holds_looks_and_resumes() {
        let map = WalkMap::default();
        let goals = [[0., 4.]];
        let crossing = [[4., 0.]];
        let mut resident = plan(&goals);
        resident.start = [0., -4.];
        let mut visitor = plan(&crossing);
        visitor.id = 619;
        visitor.start = [-4., 0.];
        visitor.yaw = std::f64::consts::FRAC_PI_2;
        let walkers = || [
            GoalWalker::new(resident, &map, floor, clear).unwrap(),
            GoalWalker::new(visitor, &map, floor, clear).unwrap(),
        ];
        assert!(EncounterPair::with_priority(walkers(), 999).is_none());
        for hz in [30, 60, 120] {
            let dt = 1. / f64::from(hz);
            let mut pair = EncounterPair::with_priority(walkers(), visitor.id).unwrap();
            let [a, b] = walkers();
            let mut reverse = EncounterPair::with_priority([b, a], visitor.id).unwrap();
            let mut priority_control = walkers().into_iter().nth(1).unwrap();
            let mut brake = false;
            let mut held = 0;
            let mut released = false;
            let mut looked = false;
            for _ in 0..12 * hz {
                let prev = pair.state();
                let [a, b] = pair.step(dt, &map, floor, clear).unwrap();
                assert_eq!(reverse.step(dt, &map, floor, clear), Some([b, a]));
                assert_eq!(b.walk, priority_control.step(dt, &map, &[], floor, clear).unwrap());
                assert!(distance(horizontal(a.walk), horizontal(b.walk)) >= SOCIAL_GAP);
                assert!(a.walk.speed <= prev[0].walk.speed + ACCEL * dt + 1e-8);
                assert!(prev[0].walk.speed <= a.walk.speed + BRAKE * dt + 1e-8);
                let moved = distance(horizontal(prev[0].walk), horizontal(a.walk));
                assert!((moved - a.walk.speed * dt).abs() < 1e-8);
                assert_ne!(a.cause, EncounterCause::Blocked);
                if let Some(gaze) = a.gaze {
                    assert_eq!(gaze.target_id, visitor.id);
                    assert_eq!(gaze.target, [b.walk.pos[0], b.walk.pos[1] + EYE_HEIGHT, b.walk.pos[2]]);
                    assert!(gaze.weight > 0. && gaze.weight <= 0.8);
                    looked |= gaze.weight > 0.5;
                }
                match a.cause {
                    EncounterCause::Braking => {
                        assert!(a.yielding && !released);
                        if !brake {
                            assert!(a.ttca_s > 0. && a.projected_miss_m < SOCIAL_GAP);
                        }
                        brake = true;
                    }
                    EncounterCause::Holding => {
                        assert!(brake && a.yielding && !released);
                        assert_eq!(a.walk.pos, prev[0].walk.pos);
                        assert_eq!(a.walk.gait, prev[0].walk.gait);
                        assert_eq!(a.walk.speed, 0.);
                        held += 1;
                    }
                    EncounterCause::Released => {
                        assert!(held > 0 && !released && !a.yielding);
                        assert!(b.walk.pos[0] >= SOCIAL_GAP);
                        assert!(a.walk.speed > 0. && a.walk.speed <= ACCEL * dt);
                        released = true;
                    }
                    _ => {}
                }
                if a.walk.status == Status::Arrived && b.walk.status == Status::Arrived {
                    assert!(a.gaze.is_none() && b.gaze.is_none());
                    break;
                }
            }
            assert!(looked && released && held >= hz / 2);
            for (state, goal) in pair.state().into_iter().zip([goals[0], crossing[0]]) {
                assert_eq!(state.walk.status, Status::Arrived);
                assert_eq!(state.walk.goal, 1);
                assert!(distance(horizontal(state.walk), goal) <= FINISH);
            }
        }
    }

    #[test]
    fn encounter_priority_uses_arrival_then_id_and_latches_during_braking() {
        let map = WalkMap::default();
        for (start, winner) in [(-4., 307), (-3., 619)] {
            let goals = [[0., 4.]];
            let other_goals = [[4., 0.]];
            let mut resident = plan(&goals);
            resident.start = [0., -4.];
            let mut other = plan(&other_goals);
            other.start = [start, 0.];
            other.yaw = std::f64::consts::FRAC_PI_2;
            other.id = 619;
            let mut pair = EncounterPair::new([
                GoalWalker::new(other, &map, floor, clear).unwrap(),
                GoalWalker::new(resident, &map, floor, clear).unwrap(),
            ]).unwrap();
            let mut held = false;
            for _ in 0..480 {
                let states = pair.step(DT, &map, floor, clear).unwrap();
                if let Some(waiting) = states.iter().find(|state| state.yielding) {
                    assert_ne!(waiting.walk.id, winner);
                    held |= waiting.cause == EncounterCause::Holding;
                }
            }
            assert!(held);
        }
    }

    #[test]
    fn goal_walk_follows_a_slope_brakes_and_turns_without_entering() {
        let map = WalkMap::default();
        let goals = [[0., 2.], [0.1, 2.4], [0.4, 2.7], [1.1, 3.4]];
        let mut p = plan(&goals);
        p.face = Some([1.75, 3.4]);
        let mut walker = GoalWalker::new(p, &map, floor, clear).unwrap();
        let mut turning = false;
        for _ in 0..480 {
            let before = walker.state();
            let now = walker.step(DT, &map, &[], floor, clear).unwrap();
            assert_ne!(now.status, Status::Blocked);
            assert_eq!(now.id, before.id);
            assert!(now.goal >= before.goal && now.goal <= before.goal + 1);
            assert!(now.speed <= before.speed + ACCEL * DT + 1e-9);
            assert!(before.speed <= now.speed + BRAKE * DT + 1e-9);
            assert!(
                normalize_angle(now.yaw - before.yaw).abs() <= PEDESTRIAN_TURN_RATE * DT + 1e-9
            );
            let [x, y, z] = now.pos;
            assert_eq!(Some(y), floor([x, z]));
            let moved = distance([before.pos[0], before.pos[2]], [x, z]);
            assert!((moved - now.speed * DT).abs() < 1e-9);
            if now.status == Status::Turning {
                turning = true;
                assert_eq!(now.pos, before.pos);
                assert_eq!(now.gait, before.gait);
            }
            if now.status == Status::Arrived {
                assert!(turning);
                assert_eq!(now.goal, goals.len());
                assert!(distance([x, z], goals[3]) <= FINISH);
                assert!(distance([x, z], [1.75, 3.4]) >= 0.65 - FINISH);
                assert!(normalize_angle(now.yaw - (1.75 - x).atan2(3.4 - z)).abs() <= 1e-8);
                assert_eq!(walker.step(DT, &map, &[], floor, clear), Some(now));
                return;
            }
        }
        panic!("walker failed to arrive");
    }

    #[test]
    fn sidewalk_corridor_bypasses_a_corner_before_departure() {
        let map = WalkMap::default();
        let start = [0., 0.];
        let goals = [[0., 10.7]];
        let wall = [-0.297, 7.7];
        let sweep = |a: [f64; 3], b: [f64; 3], radius: f64| {
            clear(a, b, radius) && geom::dist_to_polyline(
                &[[a[0], a[2]], [b[0], b[2]]], wall[0], wall[1],
            ) > radius
        };
        let route = sidewalk_corridor(start, &goals, &map, floor, sweep).unwrap();
        assert!(route.rejected.is_some());
        assert_eq!(route.goals.len(), 3);
        assert_eq!(route.goals.last(), goals.last());
        let mut contour = vec![start];
        contour.extend(&route.goals);
        for hz in [30, 60, 120] {
            let mut walker = GoalWalker::new(plan(&route.goals), &map, floor, sweep)
                .unwrap().align_departure();
            let dt = 1. / f64::from(hz);
            for _ in 0..hz * 15 {
                let before = walker.state();
                let s = walker.step(dt, &map, &[], floor, sweep).unwrap();
                assert_eq!(s.id, before.id);
                assert_ne!(s.status, Status::Blocked);
                assert!(s.speed >= before.speed - BRAKE * dt - 1e-7);
                assert!(geom::dist_to_polyline(&contour, s.pos[0], s.pos[2]) <= 0.05);
                if s.status == Status::Arrived { break; }
            }
            assert_eq!(walker.state().status, Status::Arrived);
        }
    }

    #[test]
    fn sidewalk_corridor_keeps_clear_legs_and_refuses_unsafe_alternatives() {
        let map = WalkMap::default();
        let goals = [[0., 5.], [0., 10.]];
        let route = sidewalk_corridor([0., 0.], &goals, &map, floor, clear).unwrap();
        assert_eq!(route.goals, goals);
        assert!(route.rejected.is_none());
        let broken = |p: P2| if (7.4..=7.6).contains(&p[1]) { None } else { floor(p) };
        let err = sidewalk_corridor([0., 0.], &goals, &map, broken, clear).err().unwrap();
        assert!((7.4..=7.6).contains(&err[1]));
        let wall = |a: [f64; 3], b: [f64; 3], r: f64| {
            clear(a, b, r) && !(a[2] < 7.5 && b[2] >= 7.5)
        };
        assert!(sidewalk_corridor([0., 0.], &goals, &map, floor, wall).is_err());
        assert!(sidewalk_corridor([0., 0.], &[[0., 40.1]], &map, floor, clear).is_err());
    }

    #[test]
    fn goal_walk_blocks_on_missing_support_or_sweeps_and_retries_same_goal() {
        let map = WalkMap::default();
        let mut walker = GoalWalker::new(plan(&[[0., 2.]]), &map, floor, clear).unwrap();
        let before = walker.step(DT, &map, &[], floor, clear).unwrap();
        let blocked = walker.step(DT, &map, &[], floor, |a, b, _| a == b).unwrap();
        assert_eq!(blocked.status, Status::Blocked);
        assert_eq!(blocked.pos, before.pos);
        assert_eq!(blocked.goal, before.goal);
        assert_eq!(blocked.gait, before.gait);
        assert_eq!(blocked.speed, 0.);
        let unsupported = walker.step(DT, &map, &[], |_| None, clear).unwrap();
        assert_eq!(unsupported, blocked);
        let resumed = walker.step(DT, &map, &[], floor, clear).unwrap();
        assert_eq!(resumed.status, Status::Walking);
        assert_eq!(resumed.id, before.id);
        assert!(resumed.pos[2] > before.pos[2] && resumed.speed <= ACCEL * DT);
    }

    #[test]
    fn goal_walk_rejects_dense_or_unverified_data() {
        let map = WalkMap::default();
        let goals = [[0., 2.]];
        assert!(GoalWalker::new(plan(&goals), &map, |_| None, clear).is_none());
        assert!(GoalWalker::new(plan(&goals), &map, floor, |_, _, _| false).is_none());
        for bad in [
            vec![],
            vec![[0., 0.01]],
            vec![[0., f64::NAN]],
            vec![[0., 2.]; 17],
        ] {
            assert!(GoalWalker::new(plan(&bad), &map, floor, clear).is_none());
        }
        let mut w = GoalWalker::new(plan(&goals), &map, floor, clear).unwrap();
        let before = w.state();
        for dt in [0., -1., f64::NAN, 0.101] {
            assert!(w.step(dt, &map, &[], floor, clear).is_none());
            assert_eq!(w.state(), before);
        }
    }

    #[test]
    fn goal_walk_avoids_moving_people_and_ignores_its_own_body() {
        let map = WalkMap::default();
        let mut w = GoalWalker::new(plan(&[[0., 3.]]), &map, floor, clear).unwrap();
        let mut other = PedObstacle {
            id: 307,
            pos: [0., 0.],
            vel: [0., 0.],
            radius: 0.36,
            is_player: false,
        };
        let first = w.step(DT, &map, &[other], floor, clear).unwrap();
        assert!(first.speed > 0.);
        other.id = 308;
        other.pos = [0.8, 0.];
        other.vel = [-12., 0.];
        let stopped = w.step(DT, &map, &[other], floor, clear).unwrap();
        assert_eq!(stopped.status, Status::Blocked);
        assert_eq!(stopped.pos, first.pos);
        other.pos = [0., 1.4];
        other.vel = [0., 0.];
        let mut passed = false;
        for _ in 0..420 {
            let next = w.step(DT, &map, &[other], floor, clear).unwrap();
            let at = [next.pos[0], next.pos[2]];
            assert!(distance(at, other.pos) >= 0.72);
            passed |= at[0].abs() >= 0.5;
            if next.status == Status::Arrived {
                assert!(passed);
                return;
            }
        }
        panic!("walker did not find a safe pass");
    }
}
