//! Opt-in comparison at the exterior door. The caller owns the normal
//! street departure and installs the exact pedestrian route scored here.

use super::{choose, Context, Decision, Mode, Offer, Options, Preference};
use crate::life::{CitizenId, CitizenLeg, LifeSim, PendingExit, WalkPurpose};
use crate::{
    geom::{self, P2},
    network::Network,
    output::HeldPropKind,
    rng::Key,
    routing::{FootRoute, FootTransition},
    stalls::StallId,
};
use eo_data::places::{PlaceId, PlaceKind};
use std::collections::HashMap;

#[derive(Default)]
pub(in crate::life) struct TravelChoices {
    pub(in crate::life) enabled: bool,
    reports: HashMap<CitizenId, Report>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Report {
    pub cid: CitizenId,
    pub origin: PlaceId,
    pub destination: PlaceId,
    pub block: usize,
    pub time: f64,
    pub applied: Option<Mode>,
    pub decision: Decision,
    pub energy: f32,
    pub rain: f32,
    pub due_in_s: Option<f64>,
    pub preference: [f32; 3],
    pub carrying: bool,
}

pub(in crate::life) enum Departure {
    Legacy,
    Wait,
    /// Already dispatched by the existing bicycle controller.
    Bike,
    /// The prepared parking approach is ready for the normal car dispatcher.
    Car,
    Walk(P2, FootRoute),
}

fn preference(seed: u32, cid: CitizenId) -> Preference {
    let draw = |mode: &str| {
        Key::new().int(seed as u64).str("-travel-").int(cid as u64).sep().str(mode).draw() as f32
    };
    Preference { walk: draw("walk"), bike: draw("bike"), car: draw("car") }
}

/// A graph route can end at an unloaded tile or a waiting bank. Only a
/// complete, supported route can compete with a verified vehicle trip.
fn walk_metres(net: &Network, start: P2, goal: P2, route: &FootRoute) -> Result<f64, &'static str> {
    let map = net.walk_map.as_deref().ok_or("missing_map")?;
    if route.steps.last().is_none_or(|s| s.exit_end != 2)
        || route.steps.iter().any(|s| s.exit_end > 2)
    {
        return Err("partial_route");
    }
    if !route.total_length_m.is_finite() || !(0.0..=500.0).contains(&route.total_length_m) {
        return Err("outside_comparison_range");
    }
    let mut from = start;
    let mut metres = 0.;
    for step in &route.steps {
        // A signal or road crossing requires the live kerb controller.
        if step.transition == FootTransition::Cross { return Err("crossing_requires_clearance"); }
        let way = net.footways.get(step.footway as usize)
            .filter(|w| w.alive && w.routable).ok_or("missing_footway")?;
        if ![step.enter_arc, step.exit_arc].iter().all(|s| (0.0..=way.length).contains(s)) {
            return Err("invalid_footway_arc");
        }
        let at = |arc| {
            let (x, z, ..) = geom::at_arc(&way.pts, &way.cum, arc);
            [x, z]
        };
        let entry = at(step.enter_arc);
        if !map.entrance_link(from, entry) || net.occluded_2d(from, entry) {
            return Err("unsupported_footway_link");
        }
        metres += (entry[0]-from[0]).hypot(entry[1]-from[1]);
        let span = (step.exit_arc-step.enter_arc).abs();
        metres += span;
        if metres > 500. { return Err("outside_comparison_range"); }
        // Follow bends instead of checking a chord across a building.
        let lo = step.enter_arc.min(step.exit_arc);
        let hi = step.enter_arc.max(step.exit_arc);
        let mut arc = lo;
        let bends = way.cum.iter().copied().filter(|&s| s > lo && s < hi);
        for end in bends.chain(std::iter::once(hi)) {
            let count = ((end-arc) / 5.).ceil().max(1.) as usize;
            let mut a = at(arc);
            for i in 1..=count {
                let b = at(arc + (end-arc) * i as f64 / count as f64);
                if !map.entrance_link(a, b) || net.occluded_2d(a, b) {
                    return Err("unsupported_footway");
                }
                a = b;
            }
            arc = end;
        }
        from = at(step.exit_arc);
    }
    if !map.entrance_link(from, goal) || net.occluded_2d(from, goal) {
        return Err("unsupported_arrival");
    }
    Ok(metres + (goal[0]-from[0]).hypot(goal[1]-from[1]))
}

impl LifeSim {
    /// A venue exit can leave the resident at its registered outdoor mark
    /// rather than the catalogue door. Never reset already supported feet.
    pub(in crate::life) fn travel_street_start(&self, net: &Network, origin: PlaceId, pos: P2) -> Option<P2> {
        let place = self.places.get(origin)?;
        let door = place.door;
        let map = net.walk_map.as_deref()?;
        let threshold = map.exterior_threshold(door.pos, door.normal)?;
        if pos == door.pos { return Some(threshold); }
        let close = |p: P2, q: P2| (p[0]-q[0]).hypot(p[1]-q[1]) <= 0.30;
        let outside = self.venues.by_building(&place.building_id)
            .and_then(|id| self.venues.get(id))
            .is_some_and(|v| {
                close([v.door_center[0], v.door_center[2]], door.pos)
                    && close([v.entrance_outside[0], v.entrance_outside[2]], pos)
            });
        ((close(pos, threshold) || outside) && map.entrance_link(threshold, pos)
            && !net.occluded_2d(threshold, pos)).then_some(pos)
    }

    pub fn enable_travel_choices(&mut self) {
        self.travel_choices.enabled = true;
    }

    /// Last comparison for this resident. Applied is absent while waiting.
    pub fn travel_choice_report(&self, cid: CitizenId) -> Option<Report> {
        self.travel_choices.reports.get(&cid).copied()
    }

    pub(in crate::life) fn travel_departure(
        &mut self, net: &Network, idx: usize, dest: PlaceId, kind: PlaceKind,
        dest_pos: P2, car_stall: Option<StallId>,
    ) -> Departure {
        if !self.travel_choices.enabled { return Departure::Legacy; }
        let c = &self.citizens[idx];
        let cid = c.id;
        let block = c.active_block;
        let CitizenLeg::InsidePortal { place_id: origin, macro_dest: None, .. } = c.leg else {
            return Departure::Legacy;
        };
        let Some(target) = c.schedule.get(block).copied() else { return Departure::Legacy };
        if !c.materialized || target.place_id != dest || target.is_cashier_shift || target.is_dog_walk
            || c.dog.as_ref().is_some_and(|d| d.active) || origin == dest
            || !self.routed_walk(net, WalkPurpose::ToPlace(dest))
            || self.fitted_entrance(origin).is_some() || self.fitted_entrance(dest).is_some()
        {
            return Departure::Legacy;
        }
        let Some(map) = net.walk_map.as_deref().filter(|m| m.sidewalk.is_some()) else {
            return Departure::Legacy;
        };
        let (Some(home), Some(destination)) = (self.places.get(origin), self.places.get(dest)) else {
            return Departure::Legacy;
        };
        let door = home.door;
        let goal_door = destination.door;
        let pos = c.pos;
        if goal_door.pos != dest_pos {
            return Departure::Legacy;
        }
        let bike = self.bicycle_offer(net, idx, dest);
        let car_stall = car_stall.filter(|_| self.park_walk_enabled() && self.resident_drive.enabled());
        if car_stall.is_none() && matches!(bike, Offer::Rejected("no_reserved_bicycle" | "no_scheduled_bicycle_leg")) {
            return Departure::Legacy;
        }
        let carrying = self.carrying_work_case(c) || self.carrying_carton(c) || self.carrying_groceries(c)
            || self.cart_progress(c).is_some() || self.household(cid).is_some_and(|h| h.carrying)
            || !matches!(c.held_prop, HeldPropKind::None | HeldPropKind::Briefcase);
        let hour = self.service_clock.0;
        let due_in_s = Some(((target.start_hour - hour + 12.).rem_euclid(24.) - 12.) * 3600.);
        let context = Context {
            walk_mps: c.cruise_speed,
            energy: self.daily_drives(cid).or_else(|| self.citizen_drives(cid)).map_or(0.8, |d| d.energy),
            rain: self.rain_intensity,
            due_in_s, carrying, preference: preference(self.seed, cid),
        };
        let start = self.travel_street_start(net, origin, pos);
        let goal = map.exterior_threshold(goal_door.pos, goal_door.normal);

        // A parking preflight can spend both searches. Keep that verified
        // approach for the very next tick, without claiming either stall.
        let previous = self.travel_choice_report(cid).filter(|r| {
            r.applied.is_none() && r.origin == origin && r.destination == dest && r.block == block
                && r.decision.walk.status == "proposal" && (0.0..=0.5).contains(&(self.last_time - r.time))
        });
        let car = if carrying {
            Offer::Rejected("no_secure_cargo")
        } else if let Some(stall) = car_stall {
            if let Some(prior) = previous.filter(|r| r.decision.car.status == "rejected") {
                Offer::Rejected(prior.decision.car.reason)
            } else if previous.is_some() && matches!(self.car_offer(idx, dest), Offer::Verified(_)) {
                self.car_offer(idx, dest)
            } else {
                self.prepare_park_departure(net, idx, stall, dest, kind, dest_pos);
                self.car_offer(idx, dest)
            }
        } else {
            Offer::Rejected("no_eligible_parked_car")
        };
        let mut route = None;
        let walk = if let (Some(from), Some(to)) = (start, goal) {
            if self.walk_searches_left == 0 || matches!(car, Offer::Proposal(_)) {
                Offer::Proposal("walk_search_pending")
            } else {
                self.citizens[idx].pos = from;
                self.walk_retry_at.remove(&cid);
                let found = self.replan_walk(net, idx, to, self.last_time, None);
                self.citizens[idx].pos = pos;
                match found {
                    Some(path) => match walk_metres(net, from, to, &path) {
                        Ok(metres) => {
                            route = Some(path);
                            Offer::Verified(metres)
                        }
                        Err(reason) => Offer::Rejected(reason),
                    },
                    None => Offer::Rejected("no_footway_route"),
                }
            }
        } else {
            Offer::Rejected("unsupported_threshold")
        };
        let decision = choose(context, Options { walk, bike, car });
        let mut report = Report {
            cid, origin, destination: dest, block, time: self.last_time, applied: None,
            decision, energy: context.energy, rain: context.rain, due_in_s, carrying,
            preference: [context.preference.walk, context.preference.bike, context.preference.car],
        };
        let waiting = matches!(walk, Offer::Proposal(_)) || matches!(car, Offer::Proposal(_));
        let departure = if waiting {
            Departure::Wait
        } else {
            match decision.mode {
                Some(Mode::Walk) => {
                    self.discard_park_offer(idx);
                    self.citizens[idx].pos = start.unwrap();
                    self.citizens[idx].yaw = door.normal[0].atan2(door.normal[1]);
                    self.emerging.insert(cid, door);
                    report.applied = Some(Mode::Walk);
                    Departure::Walk(goal.unwrap(), route.unwrap())
                }
                Some(Mode::Car) => {
                    report.applied = Some(Mode::Car);
                    Departure::Car
                }
                Some(Mode::Bike) => {
                    self.discard_park_offer(idx);
                    self.citizens[idx].pos = start.unwrap();
                    if self.try_cycle_departure(net, idx, dest, door) || self.begin_cycle(net, idx, dest) {
                        if !self.emerging.contains_key(&cid) {
                            self.stats.trips_started += 1;
                            self.emerging.insert(cid, door);
                        }
                        report.applied = Some(Mode::Bike);
                        Departure::Bike
                    } else {
                        self.citizens[idx].pos = pos;
                        Departure::Wait
                    }
                }
                None => Departure::Wait,
            }
        };
        if matches!(departure, Departure::Wait) {
            if !waiting { self.discard_park_offer(idx); }
            self.citizens[idx].speed = 0.;
            self.pending_exits.entry(cid).or_insert(PendingExit {
                origin, destination: dest, kind, goal: dest_pos, block,
                retry_at: self.last_time + if waiting { 0. } else { 2. },
            });
        }
        self.travel_choices.reports.insert(cid, report);
        departure
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        geom::LaneRole,
        life::{cycle::Path, AgeGroup, ScheduleBlock},
        navigation::WalkMap,
        network::{ControlKind, FootEndBuild, FootwayBuild, LaneBuild, NetworkBuild},
    };
    use std::sync::Arc;

    fn street() -> (Network, LifeSim) {
        let (mut net, mut life, _, _) = crate::cafe::tests::town(0.);
        let mut map = WalkMap::default();
        map.sidewalk = Some(Arc::new(|[_, z]| (13.5..=18.).contains(&z)));
        map.pavement = map.sidewalk.clone();
        map.blocked = Some(Arc::new(|_| false));
        map.elevation = Some(Arc::new(|_| 0.));
        net.walk_map = Some(Arc::new(map));
        let end = FootEndBuild { kerb_trim: 0., crossing_arc: 0., no_crossing: true, zebra_only: true };
        let a = [-70., 18.5];
        let b = [30., 18.5];
        net.add(NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![[-70., 15.], [30., 15.]], highway: "residential".into(),
                segment: "foot".into(), road_side: 1, normal: [0., 1.],
                node_keys: Some(["west".into(), "east".into()]), cross_index: [None; 2],
                original_arc_start: None, ends: [end.clone(), end], tile: None,
            }],
            lanes: vec![LaneBuild {
                key: "bike".into(), segment: "bike".into(), street: "bike".into(),
                highway: "cycleway".into(), role: LaneRole::BikeOnly, painted_through_mapped: true,
                width: 1.5, points: vec![a, b], start_node: a, end_node: b,
                max_speed: 5.5, control: ControlKind::None, outgoing: Some(vec![]),
                legal: Some(vec![]), tile: None, level: 0,
            }],
            lane_surfaces: vec![(0, vec![[0., 0.], [100., 0.]])],
            ..Default::default()
        });
        life.enable_cafe_life = true;
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.owned_car = None;
        c.dog = None;
        c.home_place = 1;
        c.work_place = 41;
        c.pos = [-60., 14.];
        c.materialized = true;
        c.cruise_speed = 1.2;
        c.held_prop = HeldPropKind::None;
        c.leg = CitizenLeg::InsidePortal {
            place_id: 1, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        c.active_block = 1;
        c.schedule = vec![
            ScheduleBlock { start_hour: 0., place_id: 1, place_kind: PlaceKind::Home,
                is_dog_walk: false, is_cashier_shift: false },
            ScheduleBlock { start_hour: 8., place_id: 41, place_kind: PlaceKind::Workplace,
                is_dog_walk: false, is_cashier_shift: false },
        ];
        let id = c.id;
        life.service_clock = (8., 28800.);
        life.last_time = 28800.;
        life.walk_searches_left = 2;
        assert!(life.reserve_cycle(&net, id, Path {
            lane: 0, start: 10., goal: 90., side: 1.,
            surface: Arc::new(|[_, z]| (13.5..=19.25).contains(&z).then_some(0.)),
        }));
        (net, life)
    }

    #[test]
    fn registered_outside_mark_is_a_real_start_instead_of_resetting_to_the_door() {
        let (net, mut life) = street();
        let home = life.places.get(1).unwrap();
        let mut layout = crate::venues::house_layout(&home.building_id, &home.name,
            home.door.pos, home.door.normal, 0.);
        let outside = [-60., 15.45];
        layout.entrance_outside = [outside[0], 0., outside[1]];
        life.venues.register(layout);
        assert_eq!(life.travel_street_start(&net, 1, [-60., 14.]), Some([-60., 14.]));
        assert_eq!(life.travel_street_start(&net, 1, outside), Some(outside));
        assert_eq!(life.travel_street_start(&net, 1, [-59., 15.45]), None);
    }

    #[test]
    fn selected_bicycle_starts_once_and_reports_the_walk_with_both_links() {
        let (net, mut life) = street();
        let id = life.citizens[0].id;
        let goal = [20., 14.];
        assert!(matches!(life.travel_departure(&net, 0, 41, PlaceKind::Workplace, goal, None), Departure::Legacy));
        assert!(life.travel_choice_report(id).is_none());
        life.enable_travel_choices();
        life.begin_trip_to(&net, 0, 41, PlaceKind::Workplace, goal);
        let report = life.travel_choice_report(id).unwrap();
        assert_eq!(report.applied, Some(Mode::Bike));
        assert_eq!(report.decision.mode, report.applied);
        assert_eq!(report.due_in_s, Some(0.));
        assert_eq!(report.decision.walk.estimate.unwrap().distance_m, 82.);
        assert_eq!(life.walk_searches_left, 1);
        assert_eq!(life.stats.trips_started, 1);
        assert!(life.cycle_busy(id));
    }

    #[test]
    fn loaded_walker_uses_the_measured_route_and_leaves_the_bike_parked() {
        let (net, mut life) = street();
        let id = life.citizens[0].id;
        life.citizens[0].held_prop = HeldPropKind::GroceryBag;
        life.enable_travel_choices();
        life.begin_trip_to(&net, 0, 41, PlaceKind::Workplace, [20., 14.]);
        let report = life.travel_choice_report(id).unwrap();
        assert_eq!(report.applied, Some(Mode::Walk));
        assert_eq!(report.decision.bike.reason, "no_secure_cargo");
        assert!(matches!(&life.citizens[0].leg, CitizenLeg::Walking {
            route: Some(path), purpose: WalkPurpose::ToPlace(41), ..
        } if path.total_length_m == 80.));
        assert_eq!(life.walk_searches_left, 1);
        assert!(life.cycle_report().unwrap().parked);
    }

    #[test]
    fn waiting_keeps_the_original_position_and_never_claims_a_partial_walk() {
        let (net, mut life) = street();
        let id = life.citizens[0].id;
        life.enable_travel_choices();
        life.walk_searches_left = 0;
        let goal = [20., 14.];
        life.begin_trip_to(&net, 0, 41, PlaceKind::Workplace, goal);
        assert_eq!(life.travel_choice_report(id).unwrap().applied, None);
        assert_eq!(life.pending_exit(id), Some((41, goal)));
        assert_eq!(life.citizens[0].pos, [-60., 14.]);
        assert!(!life.cycle_busy(id));
        let mut path = net.resident_search(id, [-60., 14.], None, goal).unwrap();
        path.steps.last_mut().unwrap().exit_end = 3;
        assert_eq!(walk_metres(&net, [-60., 14.], goal, &path), Err("partial_route"));
    }
}
