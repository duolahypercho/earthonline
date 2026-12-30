//! A new destination behind a moving resident is an intention, not a
//! backwards stride. Brake on the original route, then turn at rest.
use super::*;
use crate::navigation::WalkMap;
use std::sync::Weak;

const BRAKE: f64 = 1.7;
const STOP: f64 = 0.05;

#[derive(Default)]
pub(super) struct Reversals(HashMap<CitizenId, Pending>);

struct Pending {
    walker: u32,
    block: usize,
    scheduled: ScheduleBlock,
    day: i64,
    at: f64,
    map: Weak<WalkMap>,
    network: Weak<()>,
    source: PlaceId,
    original_goal: P2,
    dest: PlaceId,
    door: P2,
    goal: P2,
    resume: bool,
    phase: Phase,
}

enum Phase {
    Braking(f64),
    Turning,
}

fn safe(dir: BehaviorDirective) -> bool {
    !dir.hold_position
        && dir.retreat_from.is_none()
        && !matches!(dir.replan, ReplanAction::AvoidWaypoint { .. })
}

impl LifeSim {
    // Only defer a genuine reversal. A near door can lie behind the
    // walker even before they have finished turning onto the sidewalk.
    pub(super) fn defer_reversal(
        &mut self,
        net: &Network,
        idx: usize,
        dest: PlaceId,
        goal: P2,
        hour: f64,
        time: f64,
        resume: bool,
    ) -> bool {
        let c = &self.citizens[idx];
        let cid = c.id;
        let Some(map) = net.walk_map.as_ref() else {
            return false;
        };
        let CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(source),
            goal: original_goal,
            crossing_leg: None,
            kerb_wait: None,
            ..
        } = c.leg
        else {
            return false;
        };
        let Some(&scheduled) = c.schedule.get(c.active_block) else {
            return false;
        };
        let Some(place) = self.places.get(dest) else {
            return false;
        };
        let target = self.fitted_entrance(dest).unwrap_or(goal);
        let delta = [target[0] - c.pos[0], target[1] - c.pos[1]];
        if !self.daily_resident(cid)
            || !self.routed_walk(net, WalkPurpose::ToPlace(dest))
            || source == dest
            || !c.materialized
            || !safe(self.behavior.directive_for(cid))
            || c.last_social.hold_position
            || self.route_encounter(cid).is_some()
            || !c.speed.is_finite()
            || !c.yaw.is_finite()
            || !time.is_finite()
            || !delta.iter().all(|v| v.is_finite())
            || delta[0] * c.yaw.sin() + delta[1] * c.yaw.cos() >= 0.
            || !map.street_support(c.pos)
            || !map.street_support(target)
        {
            return false;
        }
        self.reversals.0.insert(
            cid,
            Pending {
                walker: c.walker_id,
                block: c.active_block,
                scheduled,
                day: self.resident_date(hour, time),
                at: time,
                map: Arc::downgrade(map),
                network: Arc::downgrade(&net.walk_delivery),
                source,
                original_goal,
                dest,
                door: place.door.pos,
                goal: target,
                resume,
                phase: Phase::Braking(c.speed),
            },
        );
        true
    }

    /// The existing path owns every brake stride, including pedestrian
    /// avoidance, support, and the remaining length of the original leg.
    pub(super) fn reversal_speed(&self, cid: CitizenId, speed: f64) -> f64 {
        if !self.reversals.0.is_empty()
            && let Some(Pending {
                phase: Phase::Braking(limit),
                ..
            }) = self.reversals.0.get(&cid)
        {
            return speed.min(*limit);
        }
        speed
    }

    /// Called before taking the citizen's current leg. A true result owns
    /// this tick's entire motion. No stride or route time is spent on a pivot.
    pub(super) fn step_reversal(
        &mut self,
        net: &Network,
        idx: usize,
        all_peds: &[PedObstacle],
        time: f64,
        dt: f64,
    ) -> bool {
        if self.reversals.0.is_empty() {
            return false;
        }
        let c = &self.citizens[idx];
        let cid = c.id;
        let Some(mut p) = self.reversals.0.remove(&cid) else {
            return false;
        };
        let (hour, _) = self.service_clock;
        let dir = self.behavior.directive_for(cid);
        let (owner, goal) = match p.phase {
            Phase::Braking(_) => (p.source, p.original_goal),
            Phase::Turning => (p.dest, p.goal),
        };
        if !self.enable_behavior
            || !c.materialized
            || c.walker_id != p.walker
            || c.active_block != p.block
            || c.schedule.get(p.block) != Some(&p.scheduled)
            || active_schedule_block(&c.schedule, hour) != p.block
            || self.resident_date(hour, time) != p.day
            || !(time >= p.at)
            || !dt.is_finite()
            || dt <= 0.
            || !c.speed.is_finite()
            || !c.yaw.is_finite()
            || !Weak::ptr_eq(&p.network, &Arc::downgrade(&net.walk_delivery))
            || !net.walk_map.as_ref().is_some_and(|map| {
                Weak::ptr_eq(&p.map, &Arc::downgrade(map))
                    && map.street_support(c.pos)
                    && map.street_support(p.goal)
            })
            || !self
                .places
                .get(p.dest)
                .is_some_and(|place| place.door.pos == p.door)
            || self
                .fitted_entrance(p.dest)
                .is_some_and(|entry| entry != p.goal)
            || !safe(dir)
            || c.last_social.hold_position
            || (!p.resume && !self.behavior.on_detour(cid))
            || self.route_encounter(cid).is_some()
            || self.resident_interrupted(cid)
            || self.cafe_active(cid)
            || self.meal_in_progress(cid)
            || self.enable_stories
                && (self.last_story_directives.contains_key(&cid)
                    || self.last_crime_directives.contains_key(&cid))
            || !matches!(c.leg, CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(place), goal: current,
                crossing_leg: None, kerb_wait: None, ..
            } if place == owner && current == goal)
            || !matches!(dir.replan, ReplanAction::None)
                && !matches!(dir.replan, ReplanAction::ResumeSchedule if p.resume)
                && !matches!(dir.replan, ReplanAction::DetourToPlace { place_id, .. } if !p.resume && place_id == p.dest)
        {
            return false;
        }
        if p.resume {
            let target = self.active_outing(net, idx, hour, time).unwrap_or_else(|| {
                self.resolve_weather_place(p.scheduled.place_id, p.scheduled.place_kind)
            });
            if target != p.dest {
                return false;
            }
        }
        if matches!(p.phase, Phase::Braking(_)) {
            if c.speed > STOP {
                let limit = (c.speed - BRAKE * dt).max(0.);
                let next = [
                    c.pos[0] + c.yaw.sin() * limit * dt,
                    c.pos[1] + c.yaw.cos() * limit * dt,
                ];
                // Keep the old walk's native steering. If a body or a
                // missing surface blocks even the current tangent, stop
                // here instead of taking an unverified braking stride.
                let blocked = !net
                    .walk_map
                    .as_ref()
                    .unwrap()
                    .street_stride(c.pos, next, false)
                    || net.occluded_2d(c.pos, next)
                    || all_peds.iter().any(|other| {
                        if other.id == c.walker_id {
                            return false;
                        }
                        let gap = 0.36 + other.radius;
                        let before = (c.pos[0] - other.pos[0]).hypot(c.pos[1] - other.pos[1]);
                        geom::dist_to_polyline(&[c.pos, next], other.pos[0], other.pos[1]) + 1e-8
                            < gap.min(before)
                    });
                p.phase = Phase::Braking(if blocked { 0. } else { limit });
                self.reversals.0.insert(cid, p);
                if blocked {
                    self.citizens[idx].speed = 0.;
                    return true;
                }
                return false;
            }
            self.citizens[idx].speed = 0.;
            if self.walk_searches_left == 0 {
                self.reversals.0.insert(cid, p);
                return true;
            }
            if p.resume {
                let kind = self.places.get(p.dest).unwrap().kind;
                self.begin_trip_to(net, idx, p.dest, kind, p.door);
            } else {
                self.start_walk_leg(net, idx, p.goal, WalkPurpose::ToPlace(p.dest));
            }
            p.phase = Phase::Turning;
        }
        let c = &mut self.citizens[idx];
        let CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(dest),
            goal,
            route,
            step_idx,
            ..
        } = &mut c.leg
        else {
            return false;
        };
        if *dest != p.dest || *goal != p.goal {
            return false;
        }
        // The new endpoint may be immediately behind the feet. Only a
        // complete short route with a proven door link can skip its tiny
        // terminal segment. A partial path never grants indoor access.
        let Some(path) = route.as_ref() else {
            return false;
        };
        let Some(first) = path.steps.first() else {
            return false;
        };
        let near = path.steps.len() == 1
            && first.exit_end == 2
            && path.total_length_m <= 0.35
            && net
                .walk_map
                .as_ref()
                .is_some_and(|m| m.entrance_link(c.pos, p.goal))
            && !net.occluded_2d(c.pos, p.goal);
        let aim = if near {
            p.goal
        } else {
            let Some(fw) = net.footways.get(first.footway as usize).filter(|f| f.alive) else {
                return false;
            };
            let look = first.enter_arc
                + f64::from(first.dir) * (first.exit_arc - first.enter_arc).abs().min(2.);
            let (x, z, ..) = geom::at_arc(&fw.pts, &fw.cum, clamp_arc(look, fw.length));
            [x, z]
        };
        let dx = aim[0] - c.pos[0];
        let dz = aim[1] - c.pos[1];
        if !dx.is_finite() || !dz.is_finite() || dx.hypot(dz) < 1e-6 {
            return false;
        }
        let turn = normalize_angle(dx.atan2(dz) - c.yaw);
        let arc = PEDESTRIAN_TURN_RATE * dt;
        if turn.abs() <= arc {
            if near {
                *route = None;
                *step_idx = 1;
            }
            return false;
        }
        c.yaw = normalize_angle(c.yaw + turn.clamp(-arc, arc));
        self.reversals.0.insert(cid, p);
        true
    }
}

#[cfg(test)]
mod tests;
