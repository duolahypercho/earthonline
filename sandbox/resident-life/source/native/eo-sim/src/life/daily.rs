//! Short-lived right of way for residents already en route to a scheduled place.
//! Selection and both swept steps read the same pre-advance snapshot.
use super::{
    Citizen, CitizenId, CitizenLeg, LifeSim, Network, PedObstacle, SocialDirective, SocialState,
    goal_walk::{EncounterCause, EncounterPair, EncounterState, GoalPlan, GoalWalker, Status},
    matcher::{self, Approach},
};
use crate::{
    geom::{self, P2},
    navigation::WalkMap,
};
use std::collections::HashMap;

// Both bodies use the same straight sidewalk. Keep the building side
// narrower than the kerb side, including while probing the return path.
#[derive(Clone, Copy)]
struct Strip {
    origin: P2,
    wall: P2,
}
impl Strip {
    fn contains(self, p: P2) -> bool {
        let lateral =
            (p[0] - self.origin[0]) * self.wall[0] + (p[1] - self.origin[1]) * self.wall[1];
        (-0.85..=0.55).contains(&lateral)
    }
}

fn sidewalk(net: &Network, c: &Citizen, leg: Approach) -> Option<Strip> {
    let (id, _, _) = leg.lane?;
    let CitizenLeg::Walking { arc, .. } = c.leg else {
        return None;
    };
    let fw = net.footways.get(id as usize)?;
    if !fw.routable || !fw.alive {
        return None;
    }
    let (x, z, dx, dz, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
    let (wx, wz) = super::footway_wall_dir(fw);
    let sign = (dz * wx - dx * wz).signum();
    let strip = Strip {
        origin: [x, z],
        wall: [sign * dz, -sign * dx],
    };
    // Reject approaches from a door, a crossing or a previous corner,
    // and segments curving out of the local straight corridor.
    (strip.contains(c.pos)
        && strip.contains(leg.next)
        && ((c.pos[0] - x) * dx + (c.pos[1] - z) * dz).abs() < 0.20)
        .then_some(strip)
}

#[derive(Clone, Copy)]
struct GreetingPair {
    peer: u32,
    recipient: bool,
}

struct Active {
    strip: Option<Strip>,
    participants: [Approach; 2],
    controller: EncounterPair,
    cruise: [f64; 2],
    elapsed: f64,
    blocked: f64,
}

#[derive(Default)]
pub(super) struct RoutePairs {
    active: Vec<Active>,
    stops: HashMap<CitizenId, WaveStop>,
    kerbs: Vec<(P2, f64)>,
    pending: Vec<(P2, f64)>,
    confined: HashMap<CitizenId, (P2, f64, f64)>,
    // Last shared sidewalk, last coordinated tick and whether the pair
    // handed off to an active greeting on that tick.
    recent: HashMap<CitizenId, (u32, f64, Option<GreetingPair>)>,
    greetings: Vec<(P2, f64, u32)>,
    retry_after: HashMap<CitizenId, f64>,
    steps: HashMap<CitizenId, (CitizenId, EncounterState)>,
}

impl LifeSim {
    /// Opt in to passing on uninterrupted outdoor legs, including a shared
    /// sidewalk. Keep the original route, crossings and venue arrival.
    pub fn set_route_encounters(&mut self, enabled: bool) {
        if enabled {
            self.route_pairs.get_or_insert_with(Default::default);
        } else {
            self.route_pairs = None;
        }
    }

    /// Partner citizen id and current physical state. Walk ids are body ids.
    pub fn route_encounter(&self, id: CitizenId) -> Option<(CitizenId, EncounterState)> {
        self.route_pairs.as_ref()?.steps.get(&id).copied()
    }
}

fn eligible(life: &LifeSim, net: &Network, index: usize, leg: Approach) -> bool {
    let c = &life.citizens[index];
    let CitizenLeg::Walking {
        ref route, purpose, ..
    } = c.leg
    else {
        return false;
    };
    // Leave two metres for the native arrival and any doorway queue.
    let path_ok = if route.is_some() {
        life.routed_walk(net, purpose) && sidewalk(net, c, leg).is_some()
    } else {
        !life.routed_walk(net, purpose)
    };
    path_ok
        && !(life.enable_cafe_life && life.fitted_entrance(leg.destination).is_some())
        && geom::hypot(c.pos[0] - leg.next[0], c.pos[1] - leg.next[1]) > 2.
        && c.last_social.avoidance_shift_m == 0.
        && c.last_social.speed_scale == 1.
        && (!life.enable_behavior || life.behavior.directive_for(c.id).speed_scale == 1.)
}

fn supported(map: &WalkMap, pos: P2) -> Option<f64> {
    // Without loaded geometry, use the ordinary direct-walk social plane.
    let h = map
        .elevation
        .as_ref()
        .map_or_else(|| map.social_height(pos), |e| e(pos));
    h.is_finite().then_some(h)
}

// Walking legs deliberately clear indoor Y. Compare heights on the
// simulation's social surface, as the encounter matcher does.
fn height_at(net: &Network, c: &Citizen) -> f64 {
    if c.y.is_finite() {
        c.y
    } else {
        net.walk_map
            .as_deref()
            .map_or(f64::NAN, |m| m.social_height(c.pos))
    }
}

impl RoutePairs {
    /// Continue the heading for a few steps after the pair releases,
    /// including the first step out of a brief greeting.
    pub(super) fn returning(&self, c: &Citizen, way: u32, time: f64) -> bool {
        self.recent.get(&c.id).is_some_and(|&(w, t, greeting)| {
            w == way && (greeting.is_some() || time - t <= 0.42 || c.speed < 0.30)
        })
    }

    pub(super) fn interrupted_pair(&self, id: CitizenId, way: u32) -> bool {
        self.recent
            .get(&id)
            .is_some_and(|&(w, _, greeting)| w == way && greeting.is_some())
    }

    /// The player can occupy one side of the sidewalk after a wave.
    /// Leave the open side for the moving partner. The recipient waits
    /// short of the player until the partner has actually moved past.
    pub(super) fn single_file(
        &self,
        c: &Citizen,
        net: &Network,
        peds: &[PedObstacle],
        cursor: (u32, f64, i8),
    ) -> Option<(P2, f64)> {
        let &(way, _, Some(pair)) = self.recent.get(&c.id)? else {
            return None;
        };
        let (footway, arc, dir) = cursor;
        if way != footway {
            return None;
        }
        let other = peds.iter().find(|p| !p.is_player && p.id == pair.peer)?;
        let player = peds.iter().find(|p| p.is_player)?;
        let fw = net.footways.get(way as usize)?;
        let (x, z, dx, dz, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
        let forward = [dx * f64::from(dir), dz * f64::from(dir)];
        let wall = super::footway_wall_dir(fw);
        let sign = (dz * wall.0 - dx * wall.1).signum();
        let across = [dz * sign, -dx * sign];
        let lateral = |p: P2| (p[0] - x) * across[0] + (p[1] - z) * across[1];
        let ahead = |p: P2| (p[0] - c.pos[0]) * forward[0] + (p[1] - c.pos[1]) * forward[1];
        let obstruction = lateral(player.pos);
        let (distance, peer) = (ahead(player.pos), ahead(other.pos));
        if obstruction.abs() > 1.05
            || !(-1.0..=3.2).contains(&distance)
            || !(-4.5..=5.).contains(&peer)
        {
            return None;
        }
        let near = if obstruction > 0. { 0.43 } else { -0.69 };
        let far = if obstruction > 0. { -0.76 } else { 0.50 };
        // Turn out of the waiting position as the other walker draws
        // level, keeping the approach slow until their heels are clear.
        let waiting = pair.recipient && peer > -0.85 && distance > 0.;
        let (offset, look, speed) = if waiting {
            let room = ((0.18 - peer) / 0.6).clamp(0., 1.);
            (
                near + room * (far - near),
                0.38,
                (distance - 1.07).max(0.) * 1.8,
            )
        } else {
            (far, 0.8, c.cruise_speed)
        };
        let delta = offset - lateral(c.pos);
        Some((
            std::array::from_fn(|i| forward[i] * look + across[i] * delta),
            speed,
        ))
    }

    /// Ease to a stop behind someone waiting for a signal without
    /// abandoning the pending crossing.
    pub(super) fn queue_speed(
        &mut self,
        net: &Network,
        c: &Citizen,
        toward: P2,
        way: u32,
        time: f64,
    ) -> Option<f64> {
        if self.kerbs.is_empty() && self.greetings.is_empty() && self.pending.is_empty() {
            return None;
        }
        let height = height_at(net, c);
        if !height.is_finite() {
            return None;
        }
        let distance = toward[0].hypot(toward[1]);
        if distance < 1e-6 {
            return None;
        }
        let [tx, tz] = toward.map(|v| v / distance);
        // A stranded resident may still have space alongside. Preserve
        // normal steering unless repeated attempts keep this body in
        // the same small patch. Release immediately on renewed clearance.
        if self.pending.iter().any(|&(p, y)| {
            let (x, z) = (p[0] - c.pos[0], p[1] - c.pos[1]);
            (height - y).abs() < 1.5
                && x * x + z * z < 1.05 * 1.05
                && x * tx + z * tz > 0.
                && (x * tz - z * tx).abs() < 0.79
        }) {
            let (origin, since, seen) = self.confined.entry(c.id).or_insert((c.pos, time, time));
            *seen = time;
            if (origin[0] - c.pos[0]).hypot(origin[1] - c.pos[1]) > 0.075 {
                *origin = c.pos;
                *since = time;
            } else if time - *since >= 0.8 {
                return Some(0.);
            }
        } else {
            self.confined.remove(&c.id);
        }
        // Give a partner who paused for a greeting time to resume. This
        // applies only to a recent encounter on this sidewalk, so a long
        // conversation cannot close a pedestrian route indefinitely.
        let courtesy = self.greetings.iter().filter_map(|&(p, y, w)| {
            let (x, z) = (p[0] - c.pos[0], p[1] - c.pos[1]);
            if w != way
                || !y.is_finite()
                || (y - height).abs() > 1.5
                || x * x + z * z > 4.0 * 4.0
                || x * tx + z * tz <= 0.
                || (x * tz - z * tx).abs() > 0.95
            {
                return None;
            }
            // Leave a turning radius for both walkers to take a side
            // again when the greeting ends, even after a braking stride.
            Some(0.85 * (x.hypot(z) - 2.35).max(0.))
        });
        self.kerbs
            .iter()
            .filter_map(|&(p, y)| {
                let (x, z) = (p[0] - c.pos[0], p[1] - c.pos[1]);
                if !y.is_finite()
                    || (y - height).abs() > 1.5
                    || x * x + z * z > 1.65 * 1.65
                    || x * tx + z * tz <= 0.
                    || (x * tz - z * tx).abs() > 0.79
                {
                    return None;
                }
                let room = x.hypot(z) - 0.98;
                Some(if room <= 0.015 { 0. } else { 3. * room })
            })
            .chain(courtesy)
            .reduce(f64::min)
    }

    pub(super) fn prepare(
        &mut self,
        life: &LifeSim,
        net: &Network,
        hour: f64,
        time: f64,
        dt: f64,
        peds: &[PedObstacle],
    ) {
        self.stops.retain(|&id, stop| {
            life.resident_interrupted(id) && time >= stop.since && time - stop.since <= 0.85
        });
        self.recent.retain(|_, &mut (_, t, pair)| {
            time >= t && time - t <= if pair.is_some() { 7.5 } else { 2.5 }
        });
        self.greetings.clear();
        for c in &life.citizens {
            if let CitizenLeg::Walking {
                footway,
                route: Some(_),
                ..
            } = c.leg
                && c.materialized
                && let Some(&(peer, _)) = self.steps.get(&c.id)
            {
                let recipient = life.resident_interrupted(c.id);
                let greeting = self
                    .steps
                    .get(&peer)
                    .filter(|_| recipient || life.resident_interrupted(peer))
                    .map(|(_, state)| GreetingPair {
                        peer: state.walk.id,
                        recipient,
                    });
                self.recent.insert(c.id, (footway, time, greeting));
            }
            if let Some(&(way, since, _)) = self.recent.get(&c.id)
                && time - since <= 2.5
                && c.materialized
                && life.resident_interrupted(c.id)
            {
                self.greetings.push((c.pos, height_at(net, c), way));
            }
        }
        self.steps.clear();
        self.kerbs.clear();
        self.pending.clear();
        for c in life.citizens.iter().filter(|c| c.materialized) {
            match c.leg {
                CitizenLeg::Walking {
                    kerb_wait: Some(_), ..
                } => self.kerbs.push((c.pos, height_at(net, c))),
                CitizenLeg::Walking {
                    route: None,
                    step_idx: 0,
                    kerb_wait: None,
                    crossing_leg: None,
                    goal,
                    purpose,
                    ..
                } if c.speed == 0.
                    && life.walk_retry_at.contains_key(&c.id)
                    && life.routed_walk(net, purpose)
                    && geom::hypot(c.pos[0] - goal[0], c.pos[1] - goal[1]) > 6. =>
                {
                    self.pending.push((c.pos, height_at(net, c)))
                }
                _ => {}
            }
        }
        self.confined
            .retain(|_, (_, _, seen)| time >= *seen && time - *seen <= dt * 1.5);
        let Some(map) = net
            .walk_map
            .as_deref()
            .filter(|_| life.enable_social && life.enable_routines && dt > 0. && dt <= 0.1)
        else {
            self.active.clear();
            return;
        };
        self.retry_after.retain(|_, until| *until > time);
        let reserved: std::collections::HashSet<_> = self
            .active
            .iter()
            .flat_map(|a| a.participants.map(|p| p.citizen_id))
            .collect();
        let matches = matcher::select(life, net, hour, time, |i, leg| {
            !reserved.contains(&leg.citizen_id)
                && !self.retry_after.contains_key(&leg.citizen_id)
                // A single-file pass already has a right of way. Do not
                // replace it with a fresh two-lane offer at the bottleneck.
                && !matches!(life.citizens[i].leg, CitizenLeg::Walking {footway,arc,dir,..}
                    if self.single_file(&life.citizens[i],net,peds,(footway,arc,dir)).is_some())
                && life.citizens[i].speed <= life.citizens[i].cruise_speed + 1e-8
                // Do not initiate a commitment the doorway would have to
                // interrupt before either walker can regain cruise.
                && geom::hypot(leg.next[0]-leg.from[0], leg.next[1]-leg.from[1])
                    > 2. + 4. * life.citizens[i].cruise_speed
                && eligible(life, net, i, leg)
        });
        if matches.is_empty() && self.active.is_empty() {
            return;
        }
        let indices: HashMap<_, _> = life
            .citizens
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id, i))
            .collect();
        let mut next = Vec::new();
        for mut active in self.active.drain(..) {
            let states = active.controller.state();
            let valid = active.participants.iter().enumerate().all(|(side, leg)| {
                let Some(&i) = indices.get(&leg.citizen_id) else {
                    return false;
                };
                let Some(now) = matcher::continuing(life, net, i, hour, time) else {
                    return false;
                };
                let old = states[side].walk;
                now.walker_id == old.id
                    && now.destination == leg.destination
                    && now.goal == leg.goal
                    && now.next == leg.next
                    && now.lane == leg.lane
                    && life.citizens[i].yaw == old.yaw
                    && now.from == [old.pos[0], old.pos[2]]
                    && eligible(life, net, i, now)
                    && life.citizens[i].gait == old.gait
                    && life.citizens[i].speed == old.speed
            });
            if valid {
                if active.advance(net, map, peds, life.player_pos, dt, &mut self.steps) {
                    next.push(active);
                } else if !self.steps.contains_key(&active.participants[0].citizen_id) {
                    // Let the native avoidance and route search run before
                    // considering a fresh pairing on a blocked approach.
                    for leg in active.participants {
                        self.retry_after.insert(leg.citizen_id, time + 1.);
                    }
                }
            }
        }
        for candidate in matches {
            let legs = candidate.legs;
            let walker = |leg: Approach| {
                let c = &life.citizens[indices[&leg.citizen_id]];
                GoalWalker::new(
                    GoalPlan {
                        id: c.walker_id,
                        start: c.pos,
                        yaw: c.yaw,
                        cruise: c.cruise_speed,
                        goals: &[leg.next],
                        face: None,
                    },
                    map,
                    |p| supported(map, p),
                    |a, b, _| !net.occluded_2d([a[0], a[2]], [b[0], b[2]]),
                )?
                .join(c.speed, c.gait)
            };
            let [Some(a), Some(b)] = legs.map(walker) else {
                continue;
            };
            let Some(controller) = EncounterPair::daily([a, b]) else {
                continue;
            };
            let mut active = Active {
                participants: legs,
                strip: sidewalk(net, &life.citizens[indices[&legs[0].citizen_id]], legs[0]),
                cruise: legs.map(|leg| life.citizens[indices[&leg.citizen_id]].cruise_speed),
                controller,
                elapsed: 0.,
                blocked: 0.,
            };
            if active.advance(net, map, peds, life.player_pos, dt, &mut self.steps) {
                next.push(active);
            }
        }
        self.active = next;
    }

    pub(super) fn direct_gaze(
        &self,
        citizens: &mut [Citizen],
        out: &mut HashMap<u32, SocialDirective>,
    ) {
        if self.steps.is_empty() {
            return;
        }
        for c in citizens {
            let Some(&(partner, state)) = self.steps.get(&c.id) else {
                continue;
            };
            let Some(gaze) = state.gaze else { continue };
            if c.last_social.state != SocialState::None
                || c.last_social.look_at_weight > 0.
                || !matches!(c.leg, CitizenLeg::Walking { .. })
                || c.walker_id != state.walk.id
            {
                continue;
            }
            let d = &mut c.last_social;
            d.citizen_id = c.id;
            d.partner_id = partner;
            d.look_at_world = gaze.target;
            d.look_at_weight = gaze.weight;
            out.insert(c.id, *d);
        }
    }
}

impl Active {
    fn advance(
        &mut self,
        net: &Network,
        map: &WalkMap,
        peds: &[PedObstacle],
        player: Option<[f64; 3]>,
        dt: f64,
        steps: &mut HashMap<CitizenId, (CitizenId, EncounterState)>,
    ) -> bool {
        let ids = self.participants.map(|leg| leg.citizen_id);
        let bodies = self.participants.map(|leg| leg.walker_id);
        let current = self.controller.state();
        let clear = |a: [f64; 3], b: [f64; 3], radius: f64| {
            let path = [[a[0], a[2]], [b[0], b[2]]];
            self.strip
                .is_none_or(|s| s.contains(path[0]) && s.contains(path[1]))
                // Protect the player on both proposed passing lines,
                // including the return to the ordinary sidewalk. The
                // simulator can have a player position without a body proxy.
                && (self.strip.is_none() || player.is_none_or(|[x,y,z]| {
                    (a[1]-y).abs() >= 1.62 && (b[1]-y).abs() >= 1.62
                        || geom::dist_to_polyline(&path,x,z) >= matcher::SOCIAL_GAP
                }))
                && !net.occluded_2d(path[0], path[1])
                && peds.iter().all(|p| {
                    if bodies.contains(&p.id) && !p.is_player {
                        return true;
                    }
                    // Choosing a lane also probes its exit to the final door.
                    // A walking body well beyond both prediction horizons
                    // cannot reserve that entire segment. Keep all nearby
                    // bodies in both sweeps, including fast approaching ones.
                    let gap = radius + p.radius + 0.1;
                    if (0..2).all(|i| {
                        let pos = current[i].walk.pos;
                        let reach = gap
                            + (self.cruise[i] + p.vel[0].hypot(p.vel[1]))
                                * crate::behavior::KINEMATIC_HORIZON_S;
                        (pos[0] - p.pos[0]).hypot(pos[2] - p.pos[1]) > reach
                    }) {
                        return true;
                    }
                    let sweep = [
                        path[0],
                        [path[1][0] - p.vel[0] * dt, path[1][1] - p.vel[1] * dt],
                    ];
                    geom::dist_to_polyline(&path, p.pos[0], p.pos[1]) > gap
                        && geom::dist_to_polyline(&sweep, p.pos[0], p.pos[1]) > gap
                })
        };
        let Some(states) = self.controller.step(dt, map, |p| supported(map, p), clear) else {
            return false;
        };
        if self.elapsed == 0. && states.iter().all(|s| s.cause == EncounterCause::Clear) {
            return false;
        }
        self.elapsed += dt;
        self.blocked = if states.iter().any(|s| s.walk.status == Status::Blocked) {
            self.blocked + dt
        } else {
            0.
        };
        if self.blocked > 0.35
            || self.elapsed > 8.
            || states.iter().any(|s| s.walk.status == Status::Arrived)
        {
            return false;
        }
        for i in 0..2 {
            steps.insert(ids[i], (ids[1 - i], states[i]));
        }
        // Native direct walking applies the desired displacement before
        // smoothing speed. Carry the departure all the way back to cruise
        // so that the first ordinary stride matches the distance travelled.
        states.iter().enumerate().any(|(i, s)| {
            let dx = self.participants[i].next[0] - s.walk.pos[0];
            let dz = self.participants[i].next[1] - s.walk.pos[2];
            s.cause != EncounterCause::Clear
                || s.gaze.is_some()
                || s.walk.speed < self.cruise[i] - 1e-7
                || geom::normalize_angle(dx.atan2(dz) - s.walk.yaw).abs() > 0.01
        })
    }
}

/// Physical stopping is separate from accepting the greeting. Attention
/// and suspended claims take effect immediately. Only a free, straight
/// sidewalk can carry the remainder of the current stride.
struct WaveStop {
    walker: u32,
    destination: super::PlaceId,
    step: crate::routing::FootStep,
    index: usize,
    pos: P2,
    arc: f64,
    yaw: f64,
    speed: f64,
    elapsed: f64,
    since: f64,
}

impl WaveStop {
    fn begin(c: &Citizen, now: f64) -> Option<Self> {
        let CitizenLeg::Walking {
            route: Some(route),
            step_idx,
            arc,
            footway,
            dir,
            kerb_wait: None,
            crossing_leg: None,
            purpose: super::WalkPurpose::ToPlace(destination),
            ..
        } = &c.leg
        else {
            return None;
        };
        let step = *route.steps.get(*step_idx)?;
        if !c.materialized
            || !(0.15..=2.0).contains(&c.speed)
            || !c.yaw.is_finite()
            || !matches!(dir, -1 | 1)
            || step.dir != *dir
            || step.footway != *footway
            || c.walking_dog().is_some()
            || c.held_prop == crate::output::HeldPropKind::ShoppingCart
        {
            return None;
        }
        Some(Self {
            walker: c.walker_id,
            destination: *destination,
            step,
            index: *step_idx,
            pos: c.pos,
            arc: *arc,
            yaw: c.yaw,
            speed: c.speed,
            elapsed: 0.,
            since: now,
        })
    }

    fn advance(&mut self, c: &mut Citizen, net: &Network, peds: &[PedObstacle], dt: f64) -> bool {
        let CitizenLeg::Walking {
            route: Some(route),
            step_idx,
            arc,
            footway,
            dir,
            kerb_wait: None,
            crossing_leg: None,
            purpose: super::WalkPurpose::ToPlace(destination),
            ..
        } = &mut c.leg
        else {
            return false;
        };
        if c.walker_id != self.walker
            || c.pos != self.pos
            || c.yaw != self.yaw
            || *arc != self.arc
            || *destination != self.destination
            || *step_idx != self.index
            || self.step.dir != *dir
            || route.steps.get(*step_idx) != Some(&self.step)
            || self.step.footway != *footway
            || !(dt > 0. && dt <= 0.1)
        {
            return false;
        }
        let Some(map) = net.walk_map.as_deref() else {
            return false;
        };
        let Some(fw) = net
            .footways
            .get(*footway as usize)
            .filter(|f| f.alive && f.routable && f.pts.len() >= 2)
        else {
            return false;
        };
        // Smoothstep in velocity caps the peak brake rate at 4 m/s².
        // Sum the accepted distances, keeping the timing independent of FPS.
        let duration = (self.speed * 1.5 / 4.).max(0.32);
        let t = ((self.elapsed + dt) / duration).min(1.);
        let speed = self.speed * ((1. - t) * (1. - t) * (1. + 2. * t));
        if speed < 0.001 {
            return false;
        }
        let (sx, sz) = self.yaw.sin_cos();
        let (x, z, dx, dz, _) = geom::at_arc(&fw.pts, &fw.cum, *arc);
        let aligned = (dx * sx + dz * sz) * f64::from(*dir);
        let remaining = (self.step.exit_arc - *arc) * f64::from(*dir);
        // Integral of the remaining speed curve from now to rest. Requiring
        // the original distance after each step would abort a safe approach
        // halfway through its brake near a corner.
        let u = self.elapsed / duration;
        let budget = self.speed * duration * 0.5 * (1. - u).powi(3) * (1. + u);
        if aligned < 0.80
            || remaining < budget + 0.4
            || ((c.pos[0] - x) * dx + (c.pos[1] - z) * dz).abs() > 0.18
        {
            return false;
        }
        let (wx, wz) = super::footway_wall_dir(fw);
        let sign = (dz * wx - dx * wz).signum();
        let strip = Strip {
            origin: [x, z],
            wall: [sign * dz, -sign * dx],
        };
        let next = [c.pos[0] + sx * speed * dt, c.pos[1] + sz * speed * dt];
        let end = [c.pos[0] + sx * budget, c.pos[1] + sz * budget];
        let probe = if self.elapsed == 0. { end } else { next };
        let (_, _, ex, ez, _) = geom::at_arc(&fw.pts, &fw.cum, *arc + f64::from(*dir) * budget);
        if dx * ex + dz * ez < 0.999
            || !strip.contains(c.pos)
            || !strip.contains(probe)
            || supported(map, next).is_none()
            || (self.elapsed == 0. && supported(map, probe).is_none())
            || !map.clear(c.pos, probe)
            || map.blocked.as_ref().is_some_and(|f| f(probe) || f(next))
            || net.occluded_2d(c.pos, probe)
            || map.constrain(c.pos, next, speed * dt + 1e-8) != next
        {
            return false;
        }
        for p in peds {
            if !p.is_player && p.id == self.walker {
                continue;
            }
            let gap = 0.36 + p.radius + 0.08;
            let rel = [next[0] - dt * p.vel[0], next[1] - dt * p.vel[1]];
            if geom::dist_to_polyline(&[c.pos, probe], p.pos[0], p.pos[1]) < gap
                || geom::dist_to_polyline(&[c.pos, rel], p.pos[0], p.pos[1]) < gap
            {
                return false;
            }
        }
        self.elapsed += dt;
        *arc += (next[0] - c.pos[0]) * dx + (next[1] - c.pos[1]) * dz;
        self.arc = *arc;
        self.pos = next;
        c.pos = next;
        c.speed = speed;
        c.gait += std::f64::consts::PI
            * crate::pedestrians::cadence_for_speed(speed)
            * dt
            * (speed / 0.45).min(1.);
        true
    }
}

impl RoutePairs {
    pub(super) fn wave(&mut self, c: &Citizen, time: f64) {
        if let Some(stop) = WaveStop::begin(c, time) {
            self.stops.insert(c.id, stop);
        }
    }

    pub(super) fn finish_stride(
        &mut self,
        c: &mut Citizen,
        net: &Network,
        peds: &[PedObstacle],
        dt: f64,
    ) {
        if let Some(stop) = self.stops.get_mut(&c.id)
            && !stop.advance(c, net, peds, dt)
        {
            self.stops.remove(&c.id);
        }
    }
}

#[cfg(test)]
mod daily_tests {
    use super::*;
    use crate::life::{RESIDENT_WALKER_ID_BASE, ScheduleBlock, WalkPurpose};
    use crate::social::SocialEngine;
    use crate::vehicles::Fleet;
    use eo_data::places::PlaceKind;
    use std::sync::Arc;

    const DT: f64 = 1. / 60.;
    const HEAD_ON: [(P2, P2); 2] = [([0., -1.6], [0., 6.]), ([0., 1.6], [0., -6.])];
    const CROSSING: [(P2, P2); 2] = [([0., -1.6], [0., 6.]), ([-1.6, 0.], [6., 0.])];

    // Keep the two duty blocks from town(), but
    // let the native route search own both cursors, including the reverse leg.
    fn routed_town(parallel: bool) -> (Network, LifeSim) {
        use crate::network::{FootEndBuild, FootwayBuild, NetworkBuild};
        use crate::routing::find_footway_route_between;

        let (mut net, mut life) = town(HEAD_ON);
        let sidewalk = |x: f64, keys: [&str; 2]| {
            let end = FootEndBuild {
                kerb_trim: 0.,
                crossing_arc: 0.,
                no_crossing: true,
                zebra_only: true,
            };
            FootwayBuild {
                points: vec![[x, -10.], [x, 10.]],
                highway: "residential".into(),
                segment: keys[0].into(),
                road_side: 1,
                node_keys: Some(keys.map(str::to_string)),
                normal: [1., 0.],
                cross_index: [None; 2],
                original_arc_start: None,
                ends: [end.clone(), end],
                tile: None,
            }
        };
        let mut footways = vec![sidewalk(0., ["a", "b"])];
        if parallel {
            footways.push(sidewalk(0.8, ["c", "d"]));
        }
        net.add(NetworkBuild {
            footways,
            ..Default::default()
        });
        life.enable_cafe_life = true;
        for i in 0..2 {
            let x = if i == 1 && parallel { 0.8 } else { 0. };
            let from = [x, HEAD_ON[i].0[1]];
            let goal = [x, HEAD_ON[i].1[1]];
            let route = find_footway_route_between(&net, from, goal, 0.1).unwrap();
            assert_eq!(route.steps.len(), 1);
            let leg = route.steps[0];
            assert_eq!(leg.footway, usize::from(i == 1 && parallel) as u32);
            assert_eq!(leg.dir, if i == 0 { 1 } else { -1 });
            assert!(net.footways[leg.footway as usize].routable);
            life.citizens[i].pos = from;
            life.install_walk_leg(i, goal, WalkPurpose::ToPlace(41), Some(route));
            assert!(matcher::continuing(&life, &net, i, 9., 0.).is_some());
        }
        (net, life)
    }

    fn routed_cursor(c: &Citizen) -> (crate::routing::FootStep, f64) {
        let CitizenLeg::Walking {
            route: Some(route),
            step_idx: 0,
            footway,
            arc,
            dir,
            purpose: WalkPurpose::ToPlace(41),
            kerb_wait: None,
            crossing_leg: None,
            ..
        } = &c.leg
        else {
            panic!("lost the original duty leg for {}", c.id);
        };
        assert_eq!(route.steps.len(), 1);
        let leg = route.steps[0];
        assert_eq!((*footway, *dir), (leg.footway, leg.dir));
        assert_eq!(c.schedule[c.active_block].place_id, 41);
        (leg, *arc)
    }

    #[test]
    fn same_footway_opt_in_preserves_both_directed_cursors_through_a_pass() {
        let (net, mut baseline) = routed_town(false);
        let (_, mut live) = routed_town(false);
        live.set_route_encounters(true);
        let original = [0, 1].map(|i| routed_cursor(&live.citizens[i]).0);
        let mut passed = false;
        let mut released = false;
        for tick in 0..180 {
            let before = [0, 1].map(|i| {
                let c = &live.citizens[i];
                (c.pos, routed_cursor(c).1)
            });
            step(&net, &mut baseline, tick, 9., &[]);
            assert_unpaired(&baseline);
            step(&net, &mut live, tick, 9., &[]);
            let [a, b] = [0, 1].map(|i| &live.citizens[i]);
            assert!(geom::hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]) >= 0.72 - 1e-8);
            for (i, c) in [a, b].into_iter().enumerate() {
                let (leg, arc) = routed_cursor(c);
                assert_eq!(leg, original[i]);
                let (old_pos, old_arc) = before[i];
                let travel = c.pos[1] - old_pos[1];
                assert!(
                    (arc - old_arc - travel).abs() < 1e-8,
                    "tick {tick} actor {}",
                    c.id
                );
                assert!((arc - old_arc) * f64::from(leg.dir) >= -1e-8);
                if let Some((partner, state)) = live.route_encounter(c.id) {
                    assert_eq!(partner, live.citizens[1 - i].id);
                    assert_eq!(state.walk.id, c.walker_id);
                    assert_eq!(
                        motion(c),
                        (
                            [state.walk.pos[0], state.walk.pos[2]],
                            state.walk.yaw,
                            state.walk.speed,
                            state.walk.gait,
                        )
                    );
                    assert_ne!(state.cause, EncounterCause::Blocked);
                    passed |= state.cause == EncounterCause::Passing;
                    assert!(live.route_encounter(partner).is_some());
                } else if passed {
                    released = true;
                }
            }
        }
        assert!(passed && released);
        assert_unpaired(&live);
        assert!(live.citizens[0].pos[1] > 0. && live.citizens[1].pos[1] < 0.);
    }

    #[test]
    fn the_kerb_queue_stops_only_an_approaching_walker_and_releases_on_clear() {
        let (net, life) = routed_town(false);
        let c = &life.citizens[0];
        let level = height_at(&net, c);
        assert!(level.is_finite());
        let mut pairs = RoutePairs::default();
        let ahead = [0., 1.];
        let [x, z] = c.pos;
        pairs.kerbs.push(([x, z + 0.98], level));
        assert_eq!(pairs.queue_speed(&net, c, ahead, 0, 0.), Some(0.));
        assert_eq!(pairs.queue_speed(&net, c, [0., -1.], 0, 0.), None);
        pairs.kerbs[0] = ([x, z + 1.2], level);
        assert!((pairs.queue_speed(&net, c, ahead, 0, 0.).unwrap() - 0.66).abs() < 1e-8);
        pairs.kerbs[0] = ([x + 1., z + 0.98], level);
        assert_eq!(pairs.queue_speed(&net, c, ahead, 0, 0.), None);
        pairs.kerbs[0] = ([x, z + 0.98], level + 3.);
        assert_eq!(pairs.queue_speed(&net, c, ahead, 0, 0.), None);
        pairs.kerbs.clear();
        assert_eq!(pairs.queue_speed(&net, c, ahead, 0, 0.), None);
    }

    #[test]
    fn pending_route_in_front_holds_the_stride_until_the_space_clears() {
        let (net, mut life) = routed_town(false);
        life.set_route_encounters(true);
        let id = life.citizens[1].id;
        life.citizens[1].pos = [0., -0.65];
        life.citizens[1].speed = 0.;
        life.install_walk_leg(1, [0., -9.], WalkPurpose::ToPlace(41), None);
        life.walk_retry_at.insert(id, 10.);
        let mut pairs = RoutePairs::default();
        let c = &life.citizens[0];
        pairs
            .pending
            .push((life.citizens[1].pos, height_at(&net, c)));
        for tick in 0..48 {
            assert_eq!(
                pairs.queue_speed(&net, c, [0., 1.], 0, tick as f64 * DT),
                None
            );
        }
        for tick in 48..228 {
            assert_eq!(
                pairs.queue_speed(&net, c, [0., 1.], 0, tick as f64 * DT),
                Some(0.)
            );
        }
        pairs.pending[0].0 = [2., -0.65];
        assert_eq!(pairs.queue_speed(&net, c, [0., 1.], 0, 228. * DT), None);
    }

    #[test]
    fn parallel_footways_do_not_share_a_passing_lane() {
        let (net, mut life) = routed_town(true);
        let (_, mut baseline) = routed_town(true);
        life.set_route_encounters(true);
        // Projected miss is only 0.8 m, so proximity alone would pair them.
        for tick in 0..24 {
            step(&net, &mut life, tick, 9., &[]);
            step(&net, &mut baseline, tick, 9., &[]);
            assert_unpaired(&life);
            for (c, ordinary) in life.citizens.iter().zip(&baseline.citizens) {
                let (p, yaw, speed, gait) = motion(c);
                let (q, heading, pace, phase) = motion(ordinary);
                assert!((p[0] - q[0]).hypot(p[1] - q[1]) < 1e-10);
                assert!((yaw - heading).abs() < 1e-10);
                assert!((speed - pace).abs() < 1e-10);
                assert!((gait - phase).abs() < 1e-10);
                let (step, arc) = routed_cursor(c);
                let (expected, cursor) = routed_cursor(ordinary);
                assert_eq!(step, expected);
                assert!((arc - cursor).abs() < 1e-10);
                assert_eq!(c.last_social.look_at_weight, 0.);
            }
        }
    }

    #[test]
    fn pending_or_detached_legs_cannot_claim_a_footway_pair() {
        let (net, mut missing) = routed_town(false);
        missing.set_route_encounters(true);
        missing.install_walk_leg(0, HEAD_ON[0].1, WalkPurpose::ToPlace(41), None);
        step(&net, &mut missing, 0, 9., &[]);
        assert_unpaired(&missing);

        let (_, mut detached) = routed_town(false);
        detached.set_route_encounters(true);
        // The cursors still share a footway, but neither body is in its
        // lateral corridor. The ordinary route owner must recover them.
        for c in &mut detached.citizens {
            c.pos[0] = 3.;
        }
        step(&net, &mut detached, 0, 9., &[]);
        assert_unpaired(&detached);
        assert!(
            detached
                .citizens
                .iter()
                .all(|c| c.last_social.look_at_weight == 0.)
        );
    }

    #[test]
    fn greeting_finishes_a_step_before_holding_and_resumes_at_the_same_cursor() {
        for hz in [30, 60, 120] {
            let (net, mut life) = routed_town(false);
            life.citizens.truncate(1);
            life.set_route_encounters(true);
            let id = life.citizens[0].id;
            let start = life.citizens[0].pos;
            let (route, arc) = routed_cursor(&life.citizens[0]);
            let player = [1.6, 0., -0.4];
            life.player_pos = Some(player);
            life.player_wave_at(id, player, 0.);
            assert!(life.resident_interrupted(id));
            let dt = 1. / f64::from(hz);
            let mut stopped = None;
            let mut resumed = false;
            for frame in 0..4 * hz {
                let prev = motion(&life.citizens[0]);
                life.step_with_world(
                    &net,
                    &Fleet::default(),
                    [0., 0.],
                    9.,
                    frame as f64 * dt,
                    dt,
                    &[],
                    &[],
                    None,
                );
                let c = &life.citizens[0];
                let (step, s) = routed_cursor(c);
                assert_eq!(step, route);
                assert!((s - arc - (c.pos[1] - start[1])).abs() < 1e-8);
                assert!(((c.pos[1] - prev.0[1]) / dt - c.speed).abs() < 1e-8);
                if !life.resident_interrupted(id) {
                    assert!(stopped.is_some());
                    if c.speed > 0. {
                        assert!(c.speed <= 3.5 * dt + 1e-8);
                        resumed = true;
                        break;
                    }
                    // After the transactional hold a social turn may
                    // still face the player before the next footfall.
                    assert_eq!((c.pos, c.gait), (prev.0, prev.3));
                    continue;
                }
                assert!((0. ..=prev.2 + 1e-8).contains(&c.speed));
                assert!((prev.2 - c.speed) / dt <= 4.05);
                if c.speed == 0. {
                    let distance = s - arc;
                    assert!((0.24..=0.28).contains(&distance));
                    assert_eq!(*stopped.get_or_insert(motion(c)), motion(c));
                } else {
                    assert!(stopped.is_none() && c.gait > prev.3);
                }
            }
            assert!(resumed);
        }
    }

    #[test]
    fn braking_requires_support_under_the_first_step_even_if_the_stop_is_clear() {
        let (mut net, mut life) = routed_town(false);
        life.citizens.truncate(1);
        life.set_route_encounters(true);
        let c = &life.citizens[0];
        let (id, start, phase, cursor) = (c.id, c.pos, c.gait, routed_cursor(c));
        let mut map = WalkMap::default();
        map.elevation = Some(Arc::new(move |p| {
            if (0.01..0.03).contains(&(p[1] - start[1])) {
                f64::NAN
            } else {
                0.
            }
        }));
        net.walk_map = Some(Arc::new(map));
        let player = [start[0] + 1.6, 0., start[1]];
        life.player_pos = Some(player);
        life.player_wave_at(id, player, 0.);
        step(&net, &mut life, 0, 9., &[]);
        assert!(life.resident_interrupted(id));
        let c = &life.citizens[0];
        assert_eq!(
            (c.pos, c.gait, c.speed, routed_cursor(c)),
            (start, phase, 0., cursor)
        );
    }

    #[test]
    fn braking_near_the_end_keeps_only_the_remaining_clearance_in_reserve() {
        let (net, mut life) = routed_town(false);
        let c = &mut life.citizens[0];
        let CitizenLeg::Walking {
            route: Some(route),
            step_idx,
            arc,
            ..
        } = &mut c.leg
        else {
            panic!()
        };
        route.steps[*step_idx].exit_arc = *arc + 0.68;
        let mut stop = WaveStop::begin(c, 0.).unwrap();
        let start = c.pos;
        while stop.advance(c, &net, &[], DT) {}
        assert!((0.24..=0.28).contains(&(c.pos[1] - start[1])));
        assert!(c.speed < 0.01);
    }

    #[test]
    fn a_blocked_wave_freezes_one_routed_resident_and_releases_the_other() {
        let (net, mut life) = routed_town(false);
        life.set_route_encounters(true);
        step(&net, &mut life, 0, 9., &[]);
        let c = &life.citizens[0];
        let id = c.id;
        let partner = life.citizens[1].id;
        assert_eq!(life.route_encounter(id).unwrap().0, partner);
        let before = motion(c);
        let cursor = routed_cursor(c);
        let peer_arc = routed_cursor(&life.citizens[1]).1;
        let floor = net.walk_map.as_ref().unwrap().elevation.as_ref().unwrap();
        let player = [c.pos[0] + 1.5, floor(c.pos), c.pos[1]];
        life.player_pos = Some(player);
        life.player_wave_at(id, player, DT);
        assert!(life.resident_interrupted(id));
        let person = PedObstacle {
            id: 64444,
            pos: [before.0[0], before.0[1] + 0.94],
            radius: 0.36,
            vel: [0., 0.],
            is_player: false,
        };
        step(&net, &mut life, 1, 9., &[person]);
        assert_unpaired(&life);
        let c = &life.citizens[0];
        assert_eq!(motion(c), (before.0, before.1, 0., before.3));
        assert_eq!(routed_cursor(c), cursor);
        assert_eq!(c.last_social.state, SocialState::Greeting);
        assert_eq!(
            c.last_social.look_at_world,
            [player[0], player[1] + 1.55, player[2]]
        );
        let other = &life.citizens[1];
        assert!(routed_cursor(other).1 < peer_arc);
        // Ambient interest in the player can continue. The old partner
        // must no longer own the other resident's attention.
        assert_ne!(other.last_social.partner_id, id);
        assert!(other.last_social.look_at_weight > 0.);
        assert_eq!(
            other.last_social.look_at_world,
            [player[0], player[1] + 1.62, player[2]]
        );
    }

    // Two already-moving commuters on a direct outdoor leg. Use a clean
    // social graph so an unrelated friendship cannot claim the crossing.
    fn town(paths: [(P2, P2); 2]) -> (Network, LifeSim) {
        let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.citizens.truncate(2);
        // This fixture borrows the address list only. Do not spawn a
        // barista, moving door or register sounds on the test crossing.
        life.venues = crate::venues::VenueRegistry::new();
        life.enable_routines = true;
        life.enable_social = true;
        life.enable_cafe_life = false;
        life.enable_behavior = false;
        life.enable_stories = false;
        life.social = SocialEngine::new(5);
        let mut map = WalkMap::default();
        map.elevation = Some(Arc::new(|[x, z]: P2| 2. + 0.01 * x + 0.02 * z));
        net.walk_map = Some(Arc::new(map));
        for (i, (from, goal)) in paths.into_iter().enumerate() {
            let c = &mut life.citizens[i];
            c.materialized = true;
            c.dog = None;
            c.held_prop = crate::output::HeldPropKind::None;
            c.last_social = SocialDirective::default();
            c.pos = from;
            c.yaw = (goal[0] - from[0]).atan2(goal[1] - from[1]);
            c.cruise_speed = 1.2;
            c.speed = c.cruise_speed;
            c.gait = 0.4 + i as f64;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: 41,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
            c.active_block = 0;
            life.install_walk_leg(i, goal, WalkPurpose::ToPlace(41), None);
        }
        assert_ne!(life.citizens[0].id, life.citizens[1].id);
        assert!(life.citizens.iter().all(|c| c.id != c.walker_id));
        for i in 0..2 {
            assert!(matcher::continuing(&life, &net, i, 9., 0.).is_some());
        }
        (net, life)
    }

    fn step(
        net: &Network,
        life: &mut LifeSim,
        tick: usize,
        hour: f64,
        peds: &[PedObstacle],
    ) -> HashMap<u32, SocialDirective> {
        life.step_with_world(
            net,
            &Fleet::default(),
            [0., 0.],
            hour,
            tick as f64 * DT,
            DT,
            &[],
            peds,
            None,
        )
    }

    fn motion(c: &Citizen) -> (P2, f64, f64, f64) {
        (c.pos, c.yaw, c.speed, c.gait)
    }

    fn assert_unpaired(life: &LifeSim) {
        for c in &life.citizens {
            assert!(life.route_encounter(c.id).is_none());
            assert!(life.route_encounter(c.walker_id).is_none());
        }
    }

    #[test]
    fn route_encounters_are_off_by_default_and_disabling_drops_the_pair() {
        let (net, mut baseline) = town(HEAD_ON);
        let (_, mut disabled) = town(HEAD_ON);
        disabled.set_route_encounters(true);
        disabled.set_route_encounters(false);
        for tick in 0..12 {
            step(&net, &mut baseline, tick, 9., &[]);
            step(&net, &mut disabled, tick, 9., &[]);
            assert_unpaired(&baseline);
            assert_unpaired(&disabled);
            for (a, b) in baseline.citizens.iter().zip(&disabled.citizens) {
                assert_eq!(motion(a), motion(b));
                assert_eq!(a.last_social.look_at_weight, b.last_social.look_at_weight);
            }
        }

        let (_, mut live) = town(HEAD_ON);
        live.set_route_encounters(true);
        step(&net, &mut live, 0, 9., &[]);
        assert!(live.route_encounter(live.citizens[0].id).is_some());
        let before = live.citizens.iter().map(motion).collect::<Vec<_>>();
        live.set_route_encounters(false);
        assert_unpaired(&live);
        assert_eq!(before, live.citizens.iter().map(motion).collect::<Vec<_>>());
        step(&net, &mut live, 1, 9., &[]);
        assert_unpaired(&live);
        assert!(
            live.citizens
                .iter()
                .all(|c| c.last_social.look_at_weight == 0.)
        );
    }

    #[test]
    fn route_encounters_publish_the_same_live_pass_in_either_roster_order() {
        let (net, mut life) = town(HEAD_ON);
        let (_, mut reverse) = town(HEAD_ON);
        reverse.citizens.reverse();
        life.set_route_encounters(true);
        reverse.set_route_encounters(true);
        let mut passing = false;
        let mut looked = false;
        let mut released = false;
        for tick in 0..240 {
            let before = [0, 1].map(|i| motion(&life.citizens[i]));
            let directives = step(&net, &mut life, tick, 9., &[]);
            step(&net, &mut reverse, tick, 9., &[]);
            let a = &life.citizens[0];
            let b = &life.citizens[1];
            let gap = geom::hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]);
            assert!(gap >= 0.72 - 1e-8, "tick {tick}, separation {gap}");
            for (i, (c, other)) in [(a, b), (b, a)].into_iter().enumerate() {
                let current = life.route_encounter(c.id);
                assert_eq!(current, reverse.route_encounter(c.id));
                assert_eq!(motion(c), motion(&reverse.citizens[1 - i]));
                assert!(life.route_encounter(c.walker_id).is_none());
                assert!(matches!(c.leg, CitizenLeg::Walking {
                    goal, purpose: WalkPurpose::ToPlace(41), route: None, ..
                } if goal == HEAD_ON[i].1));
                let Some((partner, state)) = current else {
                    assert!(life.route_encounter(other.id).is_none());
                    assert_eq!(c.last_social.look_at_weight, 0.);
                    continue;
                };
                assert_eq!(partner, other.id);
                let w = state.walk;
                assert_eq!(w.id, c.walker_id);
                assert_eq!(w.goal, 0);
                assert_eq!(motion(c), ([w.pos[0], w.pos[2]], w.yaw, w.speed, w.gait));
                assert_eq!(
                    w.pos[1],
                    net.walk_map.as_ref().unwrap().elevation.as_ref().unwrap()(c.pos)
                );
                let d = geom::hypot(c.pos[0] - before[i].0[0], c.pos[1] - before[i].0[1]);
                assert!((d - w.speed * DT).abs() < 1e-8);
                assert!(w.speed > 0. && w.gait > before[i].3);
                assert_ne!(state.cause, EncounterCause::Blocked);
                passing |= state.cause == EncounterCause::Passing;
                released |= state.cause == EncounterCause::Rejoining;
                if let Some(gaze) = state.gaze {
                    let other_walk = life.route_encounter(other.id).unwrap().1.walk;
                    assert_eq!(gaze.target_id, other.walker_id);
                    assert_eq!(
                        gaze.target,
                        [
                            other_walk.pos[0],
                            other_walk.pos[1] + 1.62,
                            other_walk.pos[2],
                        ]
                    );
                    let d = directives[&c.id];
                    assert_eq!(d.partner_id, other.id);
                    assert_eq!(d.look_at_world, gaze.target);
                    assert_eq!(d.look_at_weight, gaze.weight);
                    assert_eq!(c.last_social.look_at_world, gaze.target);
                    assert_eq!(c.last_social.look_at_weight, gaze.weight);
                    assert_eq!(d.state, SocialState::None);
                    assert!(!d.hold_position);
                    looked = true;
                } else {
                    assert_eq!(c.last_social.look_at_weight, 0.);
                }
            }
            if tick == 10 {
                // Idempotent opt-in must keep the ongoing steering decision.
                life.set_route_encounters(true);
            }
        }
        assert!(passing && looked && released);
        assert_unpaired(&life);
        assert!(life.citizens[0].pos[1] > 1. && life.citizens[1].pos[1] < -1.);
    }

    #[test]
    fn a_yielding_resident_keeps_their_trip_through_a_stationary_hold() {
        let (net, mut life) = town(CROSSING);
        life.set_route_encounters(true);
        let mut held = None;
        let mut resumed = false;
        for tick in 0..210 {
            let before = [0, 1].map(|i| motion(&life.citizens[i]));
            step(&net, &mut life, tick, 9., &[]);
            let [a, b] = [0, 1].map(|i| life.citizens[i].pos);
            assert!(geom::hypot(a[0] - b[0], a[1] - b[1]) >= 0.72 - 1e-8);
            for (i, c) in life.citizens.iter().enumerate() {
                let Some((_, state)) = life.route_encounter(c.id) else {
                    continue;
                };
                match state.cause {
                    EncounterCause::Holding => {
                        assert!(state.yielding);
                        assert_eq!(c.speed, 0.);
                        assert_eq!(c.pos, before[i].0);
                        assert_eq!(c.gait, before[i].3);
                        assert_eq!(*held.get_or_insert(c.id), c.id);
                        assert_eq!(state.walk.goal, 0);
                    }
                    EncounterCause::Released => {
                        assert_eq!(held, Some(c.id));
                        assert!(!state.yielding);
                        assert!(c.speed > 0. && c.gait > before[i].3);
                        resumed = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(held.is_some() && resumed);
        assert_unpaired(&life);
    }

    #[test]
    fn a_new_schedule_block_cancels_both_sides_and_owns_the_new_goal() {
        let (net, mut life) = town(HEAD_ON);
        let destination = life.places.get(1).unwrap().door.pos;
        life.citizens[0].schedule.push(ScheduleBlock {
            start_hour: 10.,
            place_id: 1,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        });
        life.set_route_encounters(true);
        step(&net, &mut life, 0, 9., &[]);
        assert!(life.route_encounter(life.citizens[0].id).is_some());
        let before = life.citizens[0].pos;
        step(&net, &mut life, 1, 10., &[]);
        assert_unpaired(&life);
        let c = &life.citizens[0];
        assert_eq!(c.active_block, 1);
        assert!(matches!(c.leg, CitizenLeg::Walking {
            goal, purpose: WalkPurpose::ToPlace(1), ..
        } if goal == destination));
        assert!(
            geom::hypot(c.pos[0] - before[0], c.pos[1] - before[1]) <= c.cruise_speed * DT + 1e-8
        );
        assert_eq!(life.citizens[1].last_social.look_at_weight, 0.);
    }

    #[test]
    fn replacing_a_direct_leg_releases_its_partner_without_reinstating_the_old_route() {
        let (net, mut life) = town(HEAD_ON);
        life.set_route_encounters(true);
        step(&net, &mut life, 0, 9., &[]);
        assert!(life.route_encounter(life.citizens[0].id).is_some());
        let goal = [4., -4.];
        life.install_walk_leg(0, goal, WalkPurpose::Stroll, None);
        let start = life.citizens[0].pos;
        step(&net, &mut life, 1, 9., &[]);
        assert_unpaired(&life);
        let c = &life.citizens[0];
        assert!(matches!(c.leg, CitizenLeg::Walking {
            goal: next, purpose: WalkPurpose::Stroll, ..
        } if next == goal));
        assert!(c.pos[0] > start[0] && c.pos[1] < start[1]);
        assert!(
            life.citizens
                .iter()
                .all(|c| c.last_social.look_at_weight == 0.)
        );
    }

    #[test]
    fn a_player_greeting_interrupts_the_pair_without_overwriting_social_ownership() {
        let (net, mut life) = town(HEAD_ON);
        life.set_route_encounters(true);
        step(&net, &mut life, 0, 9., &[]);
        let c = &life.citizens[0];
        let (id, before) = (c.id, motion(c));
        assert!(life.route_encounter(id).is_some());
        let player = [before.0[0] + 1.5, 2., before.0[1]];
        life.player_wave_at(id, player, DT);
        let directives = step(&net, &mut life, 1, 9., &[]);
        assert_unpaired(&life);
        let c = &life.citizens[0];
        assert_eq!(c.pos, before.0);
        assert_eq!(c.gait, before.3);
        assert_eq!(c.last_social.state, SocialState::Greeting);
        assert!(c.last_social.hold_position);
        assert_eq!(
            directives[&id].look_at_world,
            [player[0], player[1] + 1.55, player[2]]
        );
        assert_eq!(c.last_social.look_at_weight, 1.);
        assert_eq!(life.citizens[1].last_social.look_at_weight, 0.);
    }

    #[test]
    fn a_distant_body_at_the_door_does_not_preempt_a_local_pass() {
        let (net, mut life) = town(HEAD_ON);
        life.set_route_encounters(true);
        let body = PedObstacle {
            id: RESIDENT_WALKER_ID_BASE + 500,
            pos: [0.2, -5.62],
            vel: [0.; 2],
            radius: 0.36,
            is_player: false,
        };
        step(&net, &mut life, 0, 9., &[body]);
        for c in &life.citizens {
            assert_eq!(
                life.route_encounter(c.id).unwrap().1.cause,
                EncounterCause::Passing
            );
        }
    }

    #[test]
    fn another_body_can_block_a_step_before_its_current_disc_overlaps() {
        let (net, mut life) = town(HEAD_ON);
        life.set_route_encounters(true);
        step(&net, &mut life, 0, 9., &[]);
        let c = &life.citizens[0];
        let (id, before) = (c.id, motion(c));
        let partner = life.route_encounter(id).unwrap().0;
        // The current distance exceeds the 0.36 + 0.36 + 0.10 m
        // clearance. The next predicted distance is inside it.
        let body = PedObstacle {
            id: RESIDENT_WALKER_ID_BASE + 500,
            pos: [c.pos[0] + 0.825, c.pos[1]],
            vel: [-0.6, 0.],
            radius: 0.36,
            is_player: false,
        };
        step(&net, &mut life, 1, 9., &[body]);
        let (other, held) = life.route_encounter(id).unwrap();
        assert_eq!(other, partner);
        assert_eq!(held.cause, EncounterCause::Blocked);
        assert_eq!(held.walk.status, Status::Blocked);
        assert_eq!(life.citizens[0].pos, before.0);
        assert_eq!(life.citizens[0].speed, 0.);
        assert_eq!(life.citizens[0].gait, before.3);
        assert_eq!(held.walk.goal, 0);
        step(&net, &mut life, 2, 9., &[]);
        let (other, resumed) = life.route_encounter(id).unwrap();
        assert_eq!(other, partner);
        assert_eq!(resumed.walk.status, Status::Walking);
        assert!(resumed.walk.speed > 0. && resumed.walk.speed <= 3.5 * DT + 1e-8);
        assert!(resumed.walk.gait > before.3);
        assert_eq!(resumed.walk.goal, 0);
    }

    #[test]
    fn leave_the_doorway_overspeed_and_cart_to_ordinary_steering() {
        for case in 0..3 {
            let (net, mut life) = town(HEAD_ON);
            life.set_route_encounters(true);
            match case {
                0 => life.citizens[0].speed = 1.6,
                1 => life.citizens[0].held_prop = crate::output::HeldPropKind::ShoppingCart,
                _ => life.install_walk_leg(0, [0., 3.], WalkPurpose::ToPlace(41), None),
            }
            step(&net, &mut life, 0, 9., &[]);
            assert_unpaired(&life);
        }
    }
}
