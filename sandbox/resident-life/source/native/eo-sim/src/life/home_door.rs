//! Visible travel between a verified private front step and the portal
//! behind the open leaf. This controller owns neither unlocks nor bookings.
use super::*;

pub(crate) const HOME_GRIP_STEP: usize = 2;
const CROSS: usize = 5;
const RADIUS: f64 = 0.36;
const POSITION: f64 = 0.001;

impl LifeSim {
    /// Starting a journey must first exit this particular home. Keep the
    /// requested destination separate from a possible outing after a cafe.
    pub(super) fn private_departure(&mut self, idx: usize, dest: PlaceId, kind: PlaceKind, goal: P2) -> bool {
        let c = &self.citizens[idx];
        if !self.enable_cafe_life || !c.materialized { return false; }
        let home = c.home_place;
        if self.residences.curb_wait.remove(&c.id).is_some() {
            // The newly requested destination supersedes an unstarted trip.
            self.residences.departures.insert(c.id, (dest, kind, goal));
            self.leave_front_step(idx, 0.);
            return true;
        }
        let Some(vid) = self.home_passage(home) else {
            if self.residences.awaiting_private_home(home)
                && matches!(c.leg, CitizenLeg::InsidePortal {
                    place_id, place_kind: PlaceKind::Home, macro_dest: None, ..
                } if place_id == home) {
                if dest == home {
                    self.residences.departures.remove(&c.id);
                } else {
                    self.residences.departures.insert(c.id, (dest, kind, goal));
                }
                return true;
            }
            return false;
        };
        match c.leg {
            CitizenLeg::InVenue { place_id, venue_id, .. } if place_id == home && venue_id == vid => {
                // A shift change while holding the latch may replace the
                // onward destination. It may not restart the opening.
                self.residences.departures.insert(c.id, (dest, kind, goal));
                true
            }
            CitizenLeg::InsidePortal { place_id, place_kind: PlaceKind::Home, macro_dest: None, .. }
                if place_id == home => {
                if dest != home {
                    self.residences.departures.insert(c.id, (dest, kind, goal));
                    self.begin_home_passage(idx, home, true);
                } else {
                    self.residences.departures.remove(&c.id);
                }
                true
            }
            _ => false,
        }
    }

    pub(super) fn private_approach(&self, place: PlaceId) -> Option<P2> {
        if !self.enable_cafe_life { return None; }
        let outside = self.venues.get(self.home_passage(place)?)?.entrance_outside;
        Some([outside[0], outside[2]])
    }

    /// EnterBuilding here is an exterior wait, never the generic disappearance timer.
    pub(super) fn queue_home_arrival(&mut self, idx: usize, place: PlaceId) -> bool {
        if self.private_approach(place).is_none() { return false; }
        let Some(home) = self.places.get(place) else { return false };
        self.citizens[idx].leg = CitizenLeg::EnterBuilding {
            place_id: place, place_kind: PlaceKind::Home,
            door_normal: home.door.normal, timer_s: 0.,
        };
        true
    }

    /// Called before the ordinary step takes ownership of the leg. Use the
    /// same physical request for the moving leaf and the hand pose.
    pub(super) fn step_home_door(
        &mut self, net: &Network, idx: usize, obstacles: &[PedObstacle], dt: f64,
    ) -> bool {
        if !self.enable_cafe_life || !self.residences.has_passages() { return false; }
        let c = &self.citizens[idx];
        let id = c.id;
        if let Some(wait) = self.residences.curb_wait.get_mut(&id) {
            if matches!(c.leg, CitizenLeg::Walking { goal, route: None, .. } if goal == c.pos) {
                *wait -= dt;
                if *wait <= 0. {
                    self.resume_after_exit(net, idx);
                }
                return true;
            }
            self.residences.departures.remove(&id);
            self.residences.curb_wait.remove(&id);
        }
        let (place, vid, exit, phase) = match c.leg {
            CitizenLeg::InsidePortal { place_id, place_kind: PlaceKind::Home, macro_dest: None, .. }
                if self.residences.departures.contains_key(&id) && self.home_passage(place_id).is_none() => {
                if self.residences.awaiting_private_home(place_id) { return true; }
                if let Some((dest, kind, goal)) = self.residences.departures.remove(&id) {
                    self.begin_trip_to(net, idx, dest, kind, goal);
                }
                return true;
            }
            CitizenLeg::InsidePortal { place_id, macro_dest: None, .. }
                if self.residences.departures.contains_key(&c.id) && self.home_passage(place_id).is_some() => {
                self.begin_home_passage(idx, place_id, true);
                return true;
            }
            CitizenLeg::EnterBuilding { place_id, .. } if self.home_passage(place_id).is_some() => {
                if self.residence_blocked(net, idx, place_id) { return true; }
                let Some([x,z]) = self.private_approach(place_id) else { return true };
                let c = &mut self.citizens[idx];
                if (c.pos[0]-x).hypot(c.pos[1]-z) > 0.02 {
                    self.start_walk_leg(net, idx, [x,z], WalkPurpose::ToPlace(place_id));
                    return true;
                }
                c.speed = 0.;
                // Never substitute the indoor floor for an unknown street.
                let y = net.walk_map.as_ref().and_then(|m| m.elevation.as_ref())
                    .map_or(c.y, |height| height(c.pos));
                if !y.is_finite() { return true; }
                c.y = y;
                self.begin_home_passage(idx, place_id, false);
                return true;
            }
            CitizenLeg::InVenue { place_id, venue_id, stage, nav_idx, .. }
                if self.home_passage(place_id) == Some(venue_id)
                    && matches!(stage, VenueStage::EnterVestibule | VenueStage::ExitVenue) =>
                    (place_id, venue_id, stage == VenueStage::ExitVenue, nav_idx),
            _ => return false,
        };
        let cid = c.id;
        let Some(target) = self.passage_mark(idx, place, exit) else {
            // Stale, locked or obstructed leaf. Keep the actual standing
            // location and wait for the current address to be observed.
            self.citizens[idx].speed = 0.;
            return true;
        };
        let Some(v) = self.venues.get(vid) else { return true };
        let Some(leaf) = self.interactions.door_leaf(vid) else { return true };
        let clear = self.passage_clear(idx, place, vid, exit) && leaf.clearance >= 2. * RADIUS;
        let [nx,nz] = v.door_normal;
        let face = if exit { nx.atan2(nz) } else { (-nx).atan2(-nz) };
        let pos = c.pos;
        let mut phase = phase;
        // Open on arrival requires no reach. From the pull side the return
        // must follow the surveyed corner and cannot pass through the arc.
        if clear && phase == 0 && (!exit || (pos[0]-v.entrance_inside[0]).hypot(pos[1]-v.entrance_inside[2]) < POSITION) {
            phase = CROSS;
        } else if clear && phase < 3 {
            phase = if exit { 3 } else { CROSS };
        }
        if phase >= 3 && !clear {
            self.citizens[idx].speed = 0.;
            return true;
        }
        let (next, follow) = match phase {
            0 if exit => (v.nav_nodes.get(4).map(|n| n.pos), 1),
            0 => (v.nav_nodes.get(3).map(|n| n.pos), HOME_GRIP_STEP),
            1 => (v.nav_nodes.get(5).map(|n| n.pos), HOME_GRIP_STEP),
            HOME_GRIP_STEP => {
                let c = &mut self.citizens[idx];
                c.speed = 0.;
                turn_towards(c, face, dt);
                return true;
            }
            3 => (v.nav_nodes.get(4).map(|n| n.pos), 4),
            4 => (Some(v.entrance_inside), CROSS),
            CROSS => (Some(target), CROSS),
            _ => (None, phase),
        };
        let c = &mut self.citizens[idx];
        let Some(next) = next else { c.speed = 0.; return true };
        let arrived = stride(c, next, obstacles, self.player_pos, dt);
        if let CitizenLeg::InVenue { nav_idx, .. } = &mut c.leg {
            *nav_idx = if arrived { follow } else { phase };
        }
        if !arrived || phase != CROSS { return true; }
        if !self.finish_home_passage(idx, place, vid, exit) { return true; }
        if !exit {
            self.stats.trips_completed += 1;
            if self.residences.departures.get(&cid).is_some_and(|d| d.0 == place) {
                self.residences.departures.remove(&cid);
            }
            return true;
        }
        self.resume_after_exit(net, idx);
        true
    }

    fn leave_front_step(&mut self, idx: usize, delay: f64) {
        let c = &mut self.citizens[idx];
        c.speed = 0.;
        c.leg = CitizenLeg::Walking {
            goal: c.pos, purpose: WalkPurpose::ToPlace(c.home_place), route: None, step_idx: 0,
            footway: NONE, arc: 0., dir: 1, kerb_wait: None, crossing_leg: None,
        };
        self.residences.curb_wait.insert(c.id, delay);
    }

    fn resume_after_exit(&mut self, net: &Network, idx: usize) {
        let c = &self.citizens[idx];
        let (id, home, pos, y) = (c.id, c.home_place, c.pos, c.y);
        self.residences.curb_wait.remove(&id);
        let Some(&(dest, kind, goal)) = self.residences.departures.get(&id) else {
            self.queue_home_arrival(idx, home);
            return;
        };
        if !self.home_destination_allows(c, dest)
            || self.places.get(dest).is_none_or(|p| p.kind != kind) {
            self.residences.departures.remove(&id);
            self.queue_home_arrival(idx, home);
            return;
        }
        // Supply the original home to travel choice for this call only.
        // A busy hand, a delayed decision or a missing route must leave a
        // visible pedestrian at the same measured point when the tick ends.
        self.citizens[idx].leg = CitizenLeg::InsidePortal {
            place_id: home, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        self.begin_surface_trip(net, idx, dest, kind, goal);
        if matches!(self.citizens[idx].leg, CitizenLeg::InsidePortal {
            place_id, macro_dest: None, .. } if place_id == home) {
            self.citizens[idx].pos = pos;
            self.citizens[idx].y = y;
            self.leave_front_step(idx, 0.25);
        } else {
            self.residences.departures.remove(&id);
        }
    }
}

fn turn_towards(c: &mut Citizen, heading: f64, dt: f64) -> bool {
    let delta = normalize_angle(heading - c.yaw);
    let arc = PEDESTRIAN_TURN_RATE * dt;
    c.yaw = normalize_angle(c.yaw + delta.clamp(-arc, arc));
    delta.abs() <= arc
}

/// Spend at most one physical stride along a previously checked segment.
/// Predict people on that segment before advancing the gait clock.
fn stride(c: &mut Citizen, to: [f64; 3], crowd: &[PedObstacle], player: Option<[f64; 3]>, dt: f64) -> bool {
    let [x,y,z] = to;
    let dx = x - c.pos[0];
    let dz = z - c.pos[1];
    let d = dx.hypot(dz);
    if !(d.is_finite() && c.y.is_finite() && (c.y-y).abs() <= 0.03 && dt.is_finite() && dt > 0.) {
        c.speed = 0.;
        return false;
    }
    if d <= POSITION { c.speed = 0.; return true; }
    if !turn_towards(c, dx.atan2(dz), dt) && c.speed < 0.08 { c.speed = 0.; return false; }
    let (ux,uz) = (dx / d, dz / d);
    let mut room = d;
    for other in crowd {
        if other.id == c.walker_id || other.is_player && player.is_none_or(|p| (p[1]-y).abs() > 0.30) { continue; }
        let px = other.pos[0]-c.pos[0];
        let pz = other.pos[1]-c.pos[1];
        let along = ux*px + uz*pz;
        let cross = uz*px - ux*pz;
        let radius = RADIUS + other.radius;
        if along > 0. && cross.abs() < radius {
            room = room.min((along - (radius*radius-cross*cross).sqrt()).max(0.));
        }
    }
    let speed = (0.85*c.cruise_speed).min(c.speed+2.4*dt)
        .min(crate::venues::braking::approach_speed(room, c.speed, dt));
    let step = (speed * dt).min(room);
    c.speed = step / dt;
    if step > 0. {
        c.pos[0] += ux * step;
        c.pos[1] += uz * step;
        c.gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
    }
    false
}
