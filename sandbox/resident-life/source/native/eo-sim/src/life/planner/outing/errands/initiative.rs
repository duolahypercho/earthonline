//! Optional after-home errands. One resident owns the survey, rating and
//! round trip at a time. The ordinary controller owns every physical step.
use super::*;
use std::{collections::BTreeMap, sync::Mutex, task::Poll};

const NOTICE_M: f64 = 3.;

#[derive(Default)]
pub(in crate::life::planner::outing) struct Initiative {
    enabled: bool,
    cursor: usize,
    scan_day: u32,
    next_scan: f64,
    attempted: BTreeMap<CitizenId, u32>,
    activity: Option<Activity>,
}

enum Activity {
    Survey(Window, Search),
    Rating(Ballot),
    Trip(Trip),
}

struct Ballot {
    window: Window,
    choices: Choices,
    next: usize,
    ratings: Vec<(u32, f64, &'static str)>,
    pending: Option<Mutex<Rating>>,
}

struct Trip {
    window: Window,
    choices: Choices,
    target: u32,
    departed: bool,
    closed: bool,
    arrived: Option<f64>,
    returning: bool,
}

impl Window {
    // Use the existing bounded outing log, only at transitions. The errand
    // calendar is one-based and this clock is local seconds since midnight.
    fn trace(&self, life: &mut LifeSim, now: f64, event: &'static str, mut data: Value) {
        let Some(o) = life.planner.as_mut().and_then(|p| p.outings.as_mut()) else { return };
        data["event"] = json!(event);
        data["citizen"] = json!(self.id);
        data["day"] = json!(self.day);
        data["time"] = json!(now);
        data["origin"] = json!(self.origin);
        o.log(data);
    }
}

impl Initiative {
    pub(in crate::life::planner::outing) fn traveling(&self) -> bool {
        matches!(self.activity, Some(Activity::Trip(_)))
    }

    fn advance(&mut self, life: &mut LifeSim, net: &Network, day: u32, now: f64) {
        // The scan clock is local to the day, unlike the simulation clock.
        if self.scan_day != day {
            self.scan_day = day;
            self.next_scan = 0.;
            self.attempted.clear();
        }
        self.activity = match self.activity.take() {
            Some(Activity::Trip(mut trip)) => {
                trip.step(life, net, day, now).then_some(Activity::Trip(trip))
            }
            Some(Activity::Survey(window, mut search)) => {
                if !ready(life, net, &window, day, now) {
                    window.trace(life, now, "errand_cancel", json!({"reason":"unavailable"}));
                    return;
                }
                match search.advance(life, net, now) {
                    Ok(Poll::Pending) => Some(Activity::Survey(window, search)),
                    Ok(Poll::Ready(choices)) if choices.offset() == [0.; 2] => {
                        let options: Vec<_> = choices.options().iter().map(|s| json!({
                            "place":s.id,"out_m":s.out.meters,"return_m":s.back.meters
                        })).collect();
                        window.trace(life, now, "errand_survey", json!({
                            "options":options,"deadline":window.deadline
                        }));
                        if options.is_empty() {
                            return;
                        }
                        Some(Activity::Rating(Ballot {
                            window, choices, next: 0, ratings: Vec::new(), pending: None,
                        }))
                    }
                    _ => {
                        window.trace(life, now, "errand_cancel", json!({"reason":"survey_invalid"}));
                        None
                    }
                }
            }
            Some(Activity::Rating(ballot)) => ballot.step(life, net, day, now),
            None => self.discover(life, net, day, now),
        };
    }

    fn discover(&mut self, life: &LifeSim, net: &Network, day: u32, now: f64) -> Option<Activity> {
        if now < self.next_scan {
            return None;
        }
        self.next_scan = now + 0.5;
        let o = life.outing_memory().ok()?;
        if !o.accepting || !life.enable_cafe_life || !life.enable_behavior
            || !life.enable_routines || o.residents.is_empty()
        {
            return None;
        }
        // One position in roster order, even if this person is ineligible.
        let i = self.cursor % o.residents.len();
        self.cursor = (i + 1) % o.residents.len();
        let id = o.residents[i].cid;
        if self.attempted.get(&id).is_some_and(|&last| last >= day) {
            return None;
        }
        let c = life.citizens.get(o.residents[i].index)?;
        let block = c.schedule.last()?;
        let start = (block.start_hour * 3600.).ceil() + 720.;
        if now < start || now + 300. >= start + 1200. || !available(life, c, day, now, start + 1200.) {
            return None;
        }
        let window = life.errand_window(net, id, day, false).ok()?;
        if !ready(life, net, &window, day, now) {
            return None;
        }
        let search = window.search_spontaneous(life, net, now).ok()?;
        self.attempted.insert(id, day);
        Some(Activity::Survey(window, search))
    }
}

// Existing reservations have priority. The resident must still be on
// their final home block with no paid parcel or other physical obligation.
fn available(life: &LifeSim, c: &Citizen, day: u32, now: f64, end: f64) -> bool {
    let id = c.id;
    let Ok(o) = life.outing_memory() else { return false };
    let hour = now / 3600.;
    c.materialized && c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused
        && life.daily_resident(id) && c.active_block.checked_add(1) == Some(c.schedule.len())
        && c.schedule.last().is_some_and(|b| {
            b.place_id == c.home_place && b.place_kind == PlaceKind::Home
                && !b.is_cashier_shift && !b.is_dog_walk
        })
        && !c.rest_hours().includes(hour) && !c.rest_hours().includes(end / 3600.)
        && c.held_prop == HeldPropKind::None && c.speed.abs() <= 0.02
        && c.pos.iter().all(|p| p.is_finite())
        && !c.dog.as_ref().is_some_and(|d| d.active)
        && !(life.enable_vehicles && c.owned_car.is_some())
        && !life.cycle_report().is_some_and(|r| r.owner == id)
        && !life.household(id).is_some_and(|h| h.carrying)
        && !life.carrying_work_case(c) && !life.work_case_waiting(id)
        && !life.cafe_active(id) && !life.meal_in_progress(id)
        && !life.lunch_pickup_active(id) && life.kitchen_action(id).is_none()
        && life.home_leisure(id).is_none()
        && !life.after_exit.contains_key(&id) && life.pending_exit(id).is_none()
        && !life.resident_interrupted(id) && !life.is_boarding(id)
        && !life.behavior.on_detour(id) && c.last_social.state == SocialState::None
        && !life.dialogue.is_citizen_speaking(id, life.last_time)
        && life.dialogue.exchange_partner(id).is_none()
        && life.active_story_directive(id).is_none() && life.active_crime_directive(id).is_none()
        && !o.on_social_trip(id) && o.leisure_departure(id).is_none()
        && !life.invitation_pending() && !life.recess_pending() && !life.after_work_pending()
        && !reserved(o, id, day, now, end)
}

fn reserved(o: &Outings, id: CitizenId, day: u32, now: f64, end: f64) -> bool {
    o.appointments.iter().any(|a| a.protects_errand(id, day, now, end))
        || o.reunions.iter().any(|m| {
            m.day == day && (m.guest == id || m.hosts.contains(&id))
                && m.active_start().is_some_and(|s| f64::from(s) < end && f64::from(s) + 2700. > now)
        })
}

fn home(life: &LifeSim, c: &Citizen) -> bool {
    if matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. }
        if place_id == c.home_place)
    {
        return life.places.get(c.home_place).is_some_and(|p| distance(c.pos, p.door.pos) <= 0.30);
    }
    crate::life::household::at_home(life, c)
}

fn ready(life: &LifeSim, net: &Network, w: &Window, day: u32, now: f64) -> bool {
    let Ok(c) = w.validate(life) else { return false };
    let Some(map) = &net.walk_map else { return false };
    let Some(place) = life.places.get(w.origin) else { return false };
    let outside = match c.leg {
        CitizenLeg::InVenue { venue_id, .. } => life.venues.get(venue_id)
            .map(|v| [v.entrance_outside[0], v.entrance_outside[2]]),
        _ => map.exterior_threshold(place.door.pos, place.door.normal),
    };
    day == w.day && now >= f64::from(w.start) && now + 300. < f64::from(w.deadline)
        && life.enable_cafe_life && life.enable_behavior && life.enable_routines
        && life.outing_memory().is_ok_and(|o| o.accepting)
        && available(life, c, day, now, f64::from(w.deadline)) && home(life, c)
        && outside.is_some_and(|p| map.entrance_link(p, w.pos))
}

// An ordinary ToPlace walk cannot promise an offset lane, run a checkout
// or consume a service. Only ordinary public portal visits are eligible.
pub(super) fn public_portal(life: &LifeSim, p: &eo_data::places::Place) -> bool {
    matches!(p.kind, PlaceKind::ParkPlaza | PlaceKind::Convenience)
        && life.resolve_weather_place(p.id, p.kind) == p.id
        && life.venues.by_building(&p.building_id).is_none()
}

pub(super) fn public_approach(net: &Network, p: &eo_data::places::Place, mark: Point) -> bool {
    let Some(map) = &net.walk_map else { return false };
    map.exterior_threshold(p.door.pos, p.door.normal)
        .is_some_and(|point| map.entrance_link(mark, point))
}

fn site(life: &LifeSim, net: &Network, w: &Window, stop: &Stop, now: f64) -> bool {
    let Some(p) = life.places.get(stop.id) else { return false };
    public_portal(life, p)
        && w.fits(p, now, stop.out.meters + stop.back.meters)
        && public_approach(net, p, stop.pos)
}

/// A published closing time invalidates the destination everywhere. Only
/// a nearby walker with a clear view of the entrance learns the closure.
fn sees_closure(net: &Network, c: &Citizen, door: Point) -> bool {
    distance(c.pos, door) <= NOTICE_M
        && crate::social::in_vision_cone(c.pos, c.yaw, door)
        && !net.occluded_2d(c.pos, door)
        && net.walk_map.as_ref().is_some_and(|map| {
            map.street_support(c.pos)
                && map.sidewalk.as_ref().is_some_and(|walk| walk(c.pos))
                && map.clear(c.pos, door)
        })
}

impl Ballot {
    fn step(mut self, life: &mut LifeSim, net: &Network, day: u32, now: f64) -> Option<Activity> {
        let w = &self.window;
        if !self.choices.current(net) || !ready(life, net, w, day, now) {
            w.trace(life, now, "errand_cancel", json!({"reason":"stale_or_unavailable"}));
            return None;
        }
        if let Some(mut pending) = self.pending.take() {
            match pending.get_mut().ok()?.poll(life, w.pos, now).ok()? {
                Reply::Waiting => self.pending = Some(pending),
                Reply::Expired => {
                    w.trace(life, now, "errand_cancel", json!({
                        "reason":"rating_expired","place":self.choices.options()[self.next].id
                    }));
                    return None;
                }
                Reply::Rated(score) => {
                    let stop = &self.choices.options()[self.next];
                    w.trace(life, now, "errand_reply", json!({"place":stop.id,"choice":score}));
                    self.ratings.push((stop.id, stop.out.meters, score));
                    self.next += 1;
                }
            }
            return Some(Activity::Rating(self));
        }
        if let Some(stop) = self.choices.options().get(self.next) {
            if site(life, net, w, stop, now) {
                let history = life.outing_memory().ok()?.history;
                let Ok(rating) = w.ask(life, w.pos, stop, None, history, now) else {
                    w.trace(life, now, "errand_cancel", json!({"reason":"rating_unavailable","place":stop.id}));
                    return None;
                };
                w.trace(life, now, "errand_rating", json!({
                    "place":stop.id, "history":history, "recall":rating.recall
                }));
                self.pending = Some(Mutex::new(rating));
            } else {
                self.next += 1;
            }
            return Some(Activity::Rating(self));
        }
        let Some(target) = preferred(&self.ratings) else {
            w.trace(life, now, "errand_cancel", json!({"reason":"no_positive_rating"}));
            return None;
        };
        let stop = self.choices.options().iter().find(|s| s.id == target)?;
        if !site(life, net, w, stop, now) {
            w.trace(life, now, "errand_cancel", json!({"reason":"site_changed","place":target}));
            return None;
        }
        let r = life.outing_memory().ok()?.residents.iter().find(|r| r.cid == w.id)?;
        let index = r.index;
        let p = life.places.get(target)?;
        let (kind, door) = (p.kind, p.door.pos);
        life.begin_trip_to(net, index, target, kind, door);
        let trip = Trip {
            window: self.window, choices: self.choices, target,
            departed: false, closed: false, arrived: None, returning: false,
        };
        Some(Activity::Trip(trip))
    }
}

impl Trip {
    // Keep only witnessed facts. A destination ID, an accepted rating or
    // an analytical offscreen arrival cannot stand in for a physical stop.
    fn step(&mut self, life: &mut LifeSim, net: &Network, day: u32, now: f64) -> bool {
        let w = &self.window;
        let Ok(c) = citizen(life, w.id) else { return false };
        // A revoked inference session cancels intent, but does not strand
        // a resident on the outgoing leg. Resolve the return physically.
        let valid = w.validate(life).is_ok();
        let id = c.id;
        if c.active_block.checked_add(1) != Some(c.schedule.len())
            || !c.materialized || life.gathering_trip(id)
            || life.active_story_directive(id).is_some() || life.active_crime_directive(id).is_some()
        {
            return false;
        }
        if life.resident_interrupted(id) {
            return true;
        }
        if self.returning {
            if home(life, c) && life.pending_exit(id).is_none() {
                let remembered = valid && self.departed && (self.arrived.is_some() || self.closed)
                    && day == w.day && now <= f64::from(w.deadline)
                    && life.remember_errand(errand_log::Errand {
                        id, day, origin: w.origin, target: Some(self.target),
                        closed: self.closed.then_some(self.target),
                        visited: self.arrived.map(|_| self.target), returned: true,
                    }).is_ok();
                w.trace(life, now, "errand_return", json!({
                    "place":self.target,"visited":self.arrived.is_some(),"closed":self.closed,
                    "remembered":remembered
                }));
                return false;
            }
            return matches!(c.leg, CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(p), .. }
                | CitizenLeg::EnterBuilding { place_id: p, .. }
                | CitizenLeg::InVenue { place_id: p, .. } if p == w.origin)
                || life.pending_exit(id).is_some_and(|(p, _)| p == w.origin);
        }
        let Some(place) = life.places.get(self.target) else { return false };
        let open = place.is_open(now / 3600.);
        let portal = public_portal(life, place);
        let on_time = day == w.day && now <= f64::from(w.deadline);
        let current = self.choices.current(net);
        let Some(stop) = self.choices.options().iter().find(|s| s.id == self.target) else {
            return false;
        };
        let cancel = !valid || !portal || !on_time || !current
            || now + stop.back.meters / w.speed + 60. >= f64::from(w.deadline)
            || life.outing_memory().is_ok_and(|o| {
                o.leisure_departure(id).is_some()
                    || reserved(o, id, day, now, f64::from(w.deadline))
            });
        let due = cancel || !open || self.closed;
        if life.pending_exit(id).is_some_and(|(p, _)| p == self.target) {
            if due {
                life.pending_exits.remove(&id);
                w.trace(life, now, "errand_cancel", json!({"place":self.target,"reason":"before_exit"}));
            }
            return !due;
        }
        if life.after_exit.get(&id).is_some_and(|(p, _, _)| *p == self.target) {
            if due {
                let Some(origin) = life.places.get(w.origin) else { return false };
                life.after_exit.insert(id, (w.origin, PlaceKind::Home, origin.door.pos));
                self.returning = true;
                w.trace(life, now, "errand_cancel", json!({"place":self.target,"reason":"during_exit"}));
            }
            return true;
        }
        match c.leg {
            CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(p), crossing_leg, kerb_wait, .. }
                if p == self.target => {
                // A queued exit, a weather change or a disappearing tile
                // cannot serve as evidence that a shop actually closed.
                if !cancel && self.arrived.is_none() {
                    if !open && self.departed && !self.closed
                        && crossing_leg.is_none() && kerb_wait.is_none()
                        && sees_closure(net, c, place.door.pos)
                    {
                        self.closed = true;
                        let at = c.pos;
                        let door = place.door.pos;
                        w.trace(life, now, "errand_closed", json!({"place":self.target,"at":at,"door":door}));
                    } else if open && !self.departed && life.places.get(w.origin)
                        .is_some_and(|home| distance(c.pos, home.door.pos) > 0.30)
                    {
                        self.departed = true;
                        let at = c.pos;
                        w.trace(life, now, "errand_depart", json!({"place":self.target,"at":at}));
                    }
                }
                if !due || crossing_leg.is_some() || kerb_wait.is_some() {
                    return true;
                }
            }
            CitizenLeg::EnterBuilding { place_id, .. }
                | CitizenLeg::InsidePortal { place_id, macro_dest: None, .. }
                if place_id == self.target => {
                if !due && self.departed && distance(c.pos, place.door.pos) <= 0.30
                    && c.speed.abs() <= 0.02
                {
                    if self.arrived.is_none() {
                        let at = c.pos;
                        self.arrived = Some(now);
                        w.trace(life, now, "errand_arrival", json!({"place":self.target,"at":at}));
                    }
                    let arrived = self.arrived.unwrap();
                    if now - arrived < f64::from(STOP) {
                        return true;
                    }
                }
            }
            _ => return false,
        }
        let Some(origin) = life.places.get(w.origin) else { return false };
        let door = origin.door.pos;
        let Some(index) = life.outing_memory().ok().and_then(|o| {
            o.residents.iter().find(|r| r.cid == id).map(|r| r.index)
        }) else { return false };
        if due && !self.closed && self.arrived.is_none() {
            let reason = if cancel { "route_or_obligation_changed" } else { "unseen_closure" };
            w.trace(life, now, "errand_cancel", json!({"place":self.target,"reason":reason}));
        }
        life.begin_trip_to(net, index, w.origin, PlaceKind::Home, door);
        self.returning = true;
        true
    }
}

impl Outings {
    pub(in crate::life::planner) fn on_spontaneous_trip(&self, id: CitizenId) -> bool {
        matches!(&self.initiative.activity, Some(Activity::Trip(t)) if t.window.id == id)
    }
}

impl LifeSim {
    /// A replay can pace only an admitted request. Survey and travel never
    /// wait for a worker, and this query does not touch its response channel.
    pub fn spontaneous_pending(&self) -> bool {
        self.planner.as_ref().and_then(|p| p.outings.as_ref()).is_some_and(|o| {
            matches!(&o.initiative.activity, Some(Activity::Rating(b)) if b.pending.is_some())
        })
    }

    pub fn spontaneous_trip(&self, id: CitizenId) -> bool {
        self.planner.as_ref().and_then(|p| p.outings.as_ref())
            .is_some_and(|o| o.on_spontaneous_trip(id))
    }

    /// Startup-only activation after the ordinary roster and archive restore.
    pub fn enable_spontaneous_errands(&mut self) -> Result<()> {
        let o = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .context("missing resident day")?;
        ensure!(!o.started && !o.initiative.enabled, "errands require a fresh roster");
        o.initiative.enabled = true;
        Ok(())
    }

    pub(in crate::life) fn step_spontaneous_errands(&mut self, net: &Network, hour: f64, time: f64) {
        if !hour.is_finite() || !time.is_finite() || time < 0. {
            return;
        }
        let Some(o) = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .filter(|o| o.initiative.enabled) else { return };
        let mut state = std::mem::take(&mut o.initiative);
        // The historical errand API numbers days from one. Reuse the
        // resident calendar so a restart cannot reset the daily limit.
        if let Ok(date) = u32::try_from(self.resident_date(hour, time))
            && let Some(day) = date.checked_add(1)
        {
            state.advance(self, net, day, hour.rem_euclid(24.) * 3600.);
        }
        self.planner.as_mut().unwrap().outings.as_mut().unwrap().initiative = state;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{Sender, channel};

    const NOW: f64 = 14. * 3600. + 721.;

    fn resident() -> (LifeSim, Network, CitizenId) {
        let (mut life, net, id) = super::super::tests::district();
        life.enable_behavior = true;
        life.enable_cafe_life = true;
        life.enable_routines = true;
        life.set_daily_residents(&[id]).unwrap();
        let c = &mut life.citizens[0];
        c.profile.is_unhoused = false;
        c.active_block = c.schedule.len() - 1;
        c.materialized = true;
        c.speed = 0.;
        c.held_prop = HeldPropKind::None;
        c.last_social = Default::default();
        c.dog = None;
        c.pos = [0., 14.];
        c.leg = CitizenLeg::InsidePortal {
            place_id: 1, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        (life, net, id)
    }

    // Use the actual survey and a local worker channel. Tests never ask an
    // inference service to invent a preference or a receipt.
    fn ballot(life: &mut LifeSim, net: &Network) -> (Ballot, Sender<ChoiceResult>) {
        let mut state = Initiative::default();
        for _ in 0..1000 {
            state.advance(life, net, 1, NOW);
            if matches!(state.activity, Some(Activity::Rating(_))) {
                let Some(Activity::Rating(b)) = state.activity.take() else { unreachable!() };
                assert_eq!(b.choices.offset(), [0.; 2]);
                let mut b = b;
                assert_eq!(b.choices.options().len(), 1, "staffed café excluded before ranking");
                assert_eq!(b.next, 0);
                assert!(b.pending.is_none());
                let stop = &b.choices.options()[b.next];
                assert_eq!(stop.id, 42);
                assert!(site(life, net, &b.window, stop, NOW));
                let (tx, reply) = channel();
                b.pending = Some(Mutex::new(Rating {
                    owner: Arc::new(()), reply, sent: Instant::now(),
                    prompt: b.window.prompt(life, stop, None, true).unwrap(),
                    recall: Vec::new(),
                    site: stop.id, at: b.window.pos, from: NOW, until: NOW + 180.,
                    window: b.window.clone(),
                }));
                return (b, tx);
            }
        }
        panic!("no verified survey in 1000 polls");
    }

    #[test]
    fn unsupported_shops_cannot_hide_a_walkable_park_before_ranking() {
        let (mut life, mut net, id) = resident();
        let mut catalog = life.places.all().to_vec();
        // The supermarket has no staffed interior. The convenience shop
        // has a good pavement projection but a blocked approach to its door.
        for (kind, x, z) in [(PlaceKind::Supermarket, 20., 14.),
                             (PlaceKind::Convenience, 25., 15.5)] {
            let mut p = catalog[42].clone();
            p.kind = kind;
            p.door.pos = [x, z];
            p.building_id = format!("shop-{x}");
            catalog.push(p);
        }
        life.places = Arc::new(eo_data::places::PlaceIndex::from_places(catalog));
        life.set_invitation_residents(&[id]).unwrap();
        let map = net.walk_map.as_mut().and_then(Arc::get_mut).unwrap();
        map.blocked = Some(Arc::new(|[_, z]| z > 15.));
        let w = life.errand_window(&net, id, 1, false).unwrap();
        let mut regular = w.search(&life, &net, w.pos, [0.; 2], None, NOW).unwrap();
        let generic = (0..1000).find_map(|_| match regular.advance(&life, &net, NOW).unwrap() {
            Poll::Pending => None,
            Poll::Ready(c) => Some(c),
        }).unwrap();
        assert!(generic.options().iter().all(|s| s.id != 42));
        let (ballot, _tx) = ballot(&mut life, &net);
        assert_eq!(ballot.choices.options()[0].id, 42);
    }

    #[test]
    fn spontaneous_pending_tracks_only_an_admitted_rating_without_consuming_it() {
        let (mut life, net, _) = resident();
        life.enable_spontaneous_errands().unwrap();
        let (b, tx) = ballot(&mut life, &net);
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.initiative.activity = Some(Activity::Rating(b));
        assert!(life.spontaneous_pending());
        tx.send(ChoiceResult::Selected(2)).unwrap();
        assert!(life.spontaneous_pending());
        life.step_spontaneous_errands(&net, (NOW + 1.) / 3600., NOW + 1.);
        assert!(!life.spontaneous_pending());
        assert!(life.take_outing_events().iter().any(|e| {
            e["event"] == "errand_reply" && e["choice"] == "pass" && e["place"] == 42
        }));
    }

    #[test]
    fn waiting_then_positive_reply_starts_real_walk_without_a_visit_receipt() {
        let (mut life, net, id) = resident();
        let (b, tx) = ballot(&mut life, &net);
        let Some(Activity::Rating(b)) = b.step(&mut life, &net, 1, NOW + 1.) else {
            panic!("missing reply should wait");
        };
        assert!(b.pending.is_some() && b.ratings.is_empty());
        assert!(home(&life, &life.citizens[0]));
        tx.send(ChoiceResult::Selected(1)).unwrap();
        let Some(Activity::Rating(b)) = b.step(&mut life, &net, 1, NOW + 2.) else {
            panic!("positive reply should be retained");
        };
        assert_eq!(b.ratings[0].2, "open");
        life.walk_searches_left = 2;
        let Some(Activity::Trip(t)) = b.step(&mut life, &net, 1, NOW + 3.) else {
            panic!("verified choice should enter the native trip controller");
        };
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(42), route: Some(_), ..
        }) || life.pending_exit(id).is_some_and(|(target, _)| target == 42));
        assert!(t.arrived.is_none() && life.errand_history(id).is_empty());
    }

    #[test]
    fn pass_abstention_timeout_and_changed_obligations_do_not_dispatch() {
        let (mut life, mut net, id) = resident();
        for choice in [ChoiceResult::Selected(2), ChoiceResult::Abstained] {
            let (b, tx) = ballot(&mut life, &net);
            tx.send(choice).unwrap();
            let Some(Activity::Rating(b)) = b.step(&mut life, &net, 1, NOW + 1.) else {
                panic!("negative reply should be assessed");
            };
            assert!(b.step(&mut life, &net, 1, NOW + 2.).is_none());
        }
        let (b, tx) = ballot(&mut life, &net);
        tx.send(ChoiceResult::Selected(0)).unwrap();
        assert!(b.step(&mut life, &net, 1, NOW + 180.).is_none());
        let (b, tx) = ballot(&mut life, &net);
        tx.send(ChoiceResult::Selected(0)).unwrap();
        let Some(Activity::Rating(b)) = b.step(&mut life, &net, 1, NOW + 1.) else {
            panic!("expected eager rating");
        };
        life.citizens[0].active_block -= 1;
        assert!(b.step(&mut life, &net, 1, NOW + 2.).is_none());
        life.citizens[0].active_block += 1;
        let (b, tx) = ballot(&mut life, &net);
        tx.send(ChoiceResult::Selected(0)).unwrap();
        net.add(Default::default());
        assert!(b.step(&mut life, &net, 1, NOW + 1.).is_none());
        assert!(home(&life, &life.citizens[0]) && life.errand_history(id).is_empty());
    }

    #[test]
    fn only_a_measured_stop_and_homecoming_record_the_visit() {
        let (mut life, net, id) = resident();
        let (b, _tx) = ballot(&mut life, &net);
        let mut trip = Trip {
            window: b.window, choices: b.choices, target: 42,
            departed: true, closed: false, arrived: None, returning: false,
        };
        let home_leg = life.citizens[0].leg.clone();
        // Supply observed controller states in isolation. A matching portal
        // ID on its own is insufficient, even if the walk later returns.
        life.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: 42, place_kind: PlaceKind::ParkPlaza, macro_dest: None, macro_progress: 0.,
        };
        life.citizens[0].pos = [49., 14.];
        assert!(trip.step(&mut life, &net, 1, NOW + 50.));
        assert!(trip.returning && trip.arrived.is_none());
        life.citizens[0].leg = home_leg.clone();
        life.citizens[0].pos = [0., 14.];
        assert!(!trip.step(&mut life, &net, 1, NOW + 100.));
        assert!(life.errand_history(id).is_empty());

        let (b, _tx) = ballot(&mut life, &net);
        let mut trip = Trip {
            window: b.window, choices: b.choices, target: 42,
            departed: true, closed: false, arrived: None, returning: false,
        };
        life.citizens[0].pos = [50., 14.];
        life.citizens[0].leg = CitizenLeg::EnterBuilding {
            place_id: 42, place_kind: PlaceKind::ParkPlaza, door_normal: [0., 1.], timer_s: 0.,
        };
        assert!(trip.step(&mut life, &net, 1, NOW + 50.));
        assert_eq!(trip.arrived, Some(NOW + 50.));
        assert!(!trip.returning && life.errand_history(id).is_empty());
        life.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: 42, place_kind: PlaceKind::ParkPlaza, macro_dest: None, macro_progress: 0.,
        };
        assert!(trip.step(&mut life, &net, 1, NOW + 50. + f64::from(STOP)));
        assert!(trip.returning && life.errand_history(id).is_empty());
        life.citizens[0].leg = home_leg;
        life.citizens[0].pos = [0., 14.];
        assert!(!trip.step(&mut life, &net, 1, NOW + 100. + f64::from(STOP)));
        let history = life.errand_history(id);
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].visited, Some(42));
        assert!(history[0].returned);
    }

    #[test]
    fn a_barrier_blocks_a_nearby_closure_notice() {
        let (mut life, mut net, _) = resident();
        let c = &mut life.citizens[0];
        c.pos = [48., 14.];
        c.yaw = std::f64::consts::FRAC_PI_2;
        assert!(sees_closure(&net, c, [50., 14.]));
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.add_barrier(&[[49., 13.], [49.1, 13.], [49.1, 15.], [49., 15.]], 0.);
        assert!(!sees_closure(&net, c, [50., 14.]));
    }

    #[test]
    fn a_distant_or_hidden_closure_cancels_without_creating_a_sighting() {
        for (at, yaw) in [
            ([20., 14.], std::f64::consts::FRAC_PI_2),
            ([48., 14.], -std::f64::consts::FRAC_PI_2),
        ] {
            let (mut life, net, id) = resident();
            let mut catalog = life.places.all().to_vec();
            catalog[42].open_hours = [0., 14.35];
            life.places = Arc::new(eo_data::places::PlaceIndex::from_places(catalog));
            life.set_invitation_residents(&[id]).unwrap();
            let (b, _tx) = ballot(&mut life, &net);
            let mut trip = Trip {
                window: b.window, choices: b.choices, target: 42,
                departed: true, closed: false, arrived: None, returning: false,
            };
            let home_leg = life.citizens[0].leg.clone();
            let goal = life.places.get(42).unwrap().door.pos;
            life.walk_searches_left = 2;
            life.begin_trip_to(&net, 0, 42, PlaceKind::ParkPlaza, goal);
            life.citizens[0].pos = at;
            life.citizens[0].yaw = yaw;
            assert!(!sees_closure(&net, &life.citizens[0], goal));
            assert!(trip.step(&mut life, &net, 1, NOW + 580.));
            assert!(trip.returning && !trip.closed);
            life.citizens[0].pos = [0., 14.];
            life.citizens[0].leg = home_leg;
            assert!(!trip.step(&mut life, &net, 1, NOW + 600.));
            assert!(life.errand_history(id).is_empty());
            let log = life.take_outing_events();
            assert!(log.iter().any(|e| e["event"] == "errand_cancel" && e["reason"] == "unseen_closure"));
            assert!(!log.iter().any(|e| e["event"] == "errand_closed"));
        }
    }

    #[test]
    fn only_a_real_en_route_closure_followed_by_homecoming_survives_into_tomorrow() {
        let (mut life, net, id) = resident();
        let mut catalog = life.places.all().to_vec();
        // A normal published closing time, after the expected round
        // trip. A delayed pedestrian can still encounter it on the way.
        catalog[42].open_hours = [0., 14.35];
        life.places = Arc::new(eo_data::places::PlaceIndex::from_places(catalog));
        life.set_invitation_residents(&[id]).unwrap();
        let (b, _tx) = ballot(&mut life, &net);
        let mut trip = Trip {
            window: b.window, choices: b.choices, target: 42,
            departed: false, closed: false, arrived: None, returning: false,
        };
        let home_leg = life.citizens[0].leg.clone();
        let goal = life.places.get(42).unwrap().door.pos;
        life.walk_searches_left = 2;
        life.begin_trip_to(&net, 0, 42, PlaceKind::ParkPlaza, goal);
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(42), ..
        }));
        assert!(trip.step(&mut life, &net, 1, NOW + 1.));
        assert!(!trip.departed && !trip.closed);
        // Supply the next observed point along the same controller leg.
        life.citizens[0].pos = [20., 14.];
        assert!(trip.step(&mut life, &net, 1, NOW + 20.));
        assert!(trip.departed && !trip.closed);
        assert!(life.places.get(42).unwrap().is_open((NOW + 20.) / 3600.));
        let late = NOW + 580.;
        assert!(!life.places.get(42).unwrap().is_open(late / 3600.));
        life.citizens[0].pos = [48., 14.];
        life.citizens[0].yaw = std::f64::consts::FRAC_PI_2;
        assert!(trip.step(&mut life, &net, 1, late));
        assert!(trip.closed && trip.returning && trip.arrived.is_none());
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(1), ..
        }));
        assert!(life.errand_history(id).is_empty());
        life.citizens[0].pos = [0., 14.];
        life.citizens[0].leg = home_leg;
        assert!(!trip.step(&mut life, &net, 1, late + 20.));
        let history = life.errand_history(id);
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].closed, Some(42));
        assert_eq!(history[0].visited, None);
        assert!(history[0].returned);
        let log = life.take_outing_events();
        assert!(log.iter().any(|e| e["event"] == "errand_closed" && e["at"] == json!([48.,14.])));
        assert!(log.iter().any(|e| e["event"] == "errand_return" && e["remembered"] == true));
        let path = std::env::temp_dir().join(format!(
            "eo-closure-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ));
        life.save_outing_memory(&path).unwrap();
        let (mut restored, _, _) = resident();
        restored.places = life.places.clone();
        restored.set_invitation_residents(&[id]).unwrap();
        restored.load_outing_memory(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(restored.errand_history(id), history);
        let next = restored.errand_window(&net, id, 2, false).unwrap();
        let stop = next.probe(&restored, &net, next.pos, 42, NOW, None).unwrap();
        let (prompt, recall) = next.prompt_with_recall(&restored, &stop, None, true).unwrap();
        assert_eq!(recall, vec![json!({
            "day":1,"closure":"same","visit":null,"returned":true
        })]);
        assert!(prompt.contains("this same park (place 42) was closed"));
        assert!(prompt.contains("You got back.") && !prompt.contains("stopped outside"));
        assert!(!next.prompt(&restored, &stop, None, false).unwrap().contains("was closed"));
    }

    #[test]
    fn reservation_overlap_and_round_robin_discovery_protect_each_resident() {
        let (mut life, net, id) = resident();
        let other = life.citizens[1].id;
        life.set_invitation_residents(&[other, id]).unwrap();
        let mut state = Initiative::default();
        state.advance(&mut life, &net, 1, NOW);
        assert_eq!(state.cursor, 1);
        assert!(state.activity.is_none());
        let entry: appointments::Entry = serde_json::from_value(json!({
            "day":1, "host":other, "guest":id, "venue":42, "door":[50.,14.],
            "starts":[51600, 73800], "offer":"early", "reply":"yes",
            "answer":"-", "slot":"early", "seconds":0
        })).unwrap();
        assert!(entry.protects_errand(id, 1, NOW, NOW + 1000.));
        assert!(entry.protects_errand(other, 1, NOW, NOW + 1000.));
        assert!(!entry.protects_errand(id, 1, NOW, 51600.));
        assert!(!entry.protects_errand(id, 2, NOW, NOW + 1000.));
        let outings = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        outings.appointments.push(entry);
        state.advance(&mut life, &net, 1, NOW + 0.5);
        assert!(state.activity.is_none() && state.attempted.is_empty());
        life.planner.as_mut().unwrap().outings.as_mut().unwrap().appointments.clear();
        state.advance(&mut life, &net, 1, NOW + 1.);
        state.advance(&mut life, &net, 1, NOW + 1.5);
        assert!(matches!(state.activity, Some(Activity::Survey(..))));
        assert_eq!(state.attempted.get(&id), Some(&1));
    }

    #[test]
    fn midnight_reopens_scans_but_a_restored_visit_blocks_the_same_date() {
        let (mut life, net, id) = resident();
        life.remember_errand(errand_log::Errand {
            id, day: 1, origin: 1, target: Some(42), closed: None,
            visited: Some(42), returned: true,
        }).unwrap();
        let path = std::env::temp_dir().join(format!(
            "eo-initiative-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ));
        life.save_outing_memory(&path).unwrap();
        let (mut fresh, _, _) = resident();
        fresh.load_outing_memory(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(fresh.errand_history(id), life.errand_history(id));
        fresh.step_spontaneous_errands(&net, NOW / 3600., NOW);
        assert_eq!(fresh.outing_memory().unwrap().initiative.scan_day, 0);
        fresh.enable_spontaneous_errands().unwrap();
        fresh.step_spontaneous_errands(&net, NOW / 3600., NOW);
        let state = &fresh.outing_memory().unwrap().initiative;
        assert_eq!(state.scan_day, 1);
        assert!(state.activity.is_none());
        fresh.step_spontaneous_errands(&net, 86399.9 / 3600., 86399.9);
        assert!(fresh.outing_memory().unwrap().initiative.next_scan > 86400.);
        fresh.step_spontaneous_errands(&net, 0., 86400.);
        let state = &fresh.outing_memory().unwrap().initiative;
        assert_eq!(state.scan_day, 2);
        assert_eq!(state.next_scan, 0.5);
        fresh.step_spontaneous_errands(&net, NOW / 3600., 86400. + NOW);
        assert!(matches!(fresh.outing_memory().unwrap().initiative.activity,
            Some(Activity::Survey(..))));
    }
}
