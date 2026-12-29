//! Optional lunch choices at a workplace portal, occupied desk or classroom seat. The usual timetable is immutable.
//! Completion comes from the citizen's actual leg, never the model receipt.
use super::*;
use serde_json::{Value, json};
use std::{collections::VecDeque, time::Instant};

pub mod appointments;
pub mod errand_log;
pub mod errands;
mod refresh;
pub mod evening;
pub mod sidewalk;
mod recess;
mod dining;
pub(super) mod gathering;
mod store;
mod after_work;
mod budget;
mod closed_lunch;
mod crowding;
mod leisure;
pub use leisure::{LeisureAction,LeisureIntent};

const LIMIT: usize = 16;
const VISIT_LIMIT: usize = 7;
const LABELS: [&str; 3] = ["regular", "nearby", "explore"];
type Day = i64;

#[derive(Clone, PartialEq, Eq)]
struct Visit {
    day: Day,
    place: PlaceId,
}
#[derive(Clone)]
struct Candidate {
    place: PlaceId,
    meters: f64,
    kind: PlaceKind,
}

struct Offer {
    day: Day,
    block: usize,
    lunch: ScheduleBlock,
    work: ScheduleBlock,
    back: ScheduleBlock,
    options: Vec<Candidate>,
    usual: PlaceId,
    menu: Option<dining::Menu>,
    hour: f64,
    time: f64,
}

struct Resident {
    index: usize,
    cid: CitizenId,
    walker: u32,
    home: PlaceId,
    workplace: PlaceId,
    asked: Option<Day>,
    plan: Option<(Offer, usize)>,
    visits: VecDeque<Visit>,
    suppers: VecDeque<after_work::supper::Dinner>,
    observed: Option<Day>,
    // Day, schedule block and effective destination of a real departure.
    // A detour can resume this goal without rewriting tomorrow's schedule.
    active: Option<(Day, usize, PlaceId)>,
}

struct Pending {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
    resident: usize,
    offer: Offer,
    sent: Instant,
}

pub(super) struct Outings {
    catalog: Arc<eo_data::places::PlaceIndex>,
    residents: Vec<Resident>,
    pending: Option<Pending>,
    events: VecDeque<Value>,
    history: bool,
    lunch_enabled: bool,
    // The scoped worker budget can change between two steps. Keep physical
    // commitments and memories alive while revoking outstanding inferences.
    accepting: bool,
    archive: Option<store::archive::Archive>,
    meal_refresh: Option<refresh::DiningRefresh>,
    initiative: errands::initiative::Initiative,
    after_work: Option<after_work::AfterWork>,
    budget: budget::Budget,
    leisure: leisure::Leisure,
    closed_lunch: closed_lunch::Closures,
    next_scan: f64,
    // The simulation clock may restart at zero. Only the visit timeline
    // continues across that boundary. Offers always use the live clock.
    day_offset: Day,
    resume_after: Option<Day>,
    resident_calendar: Option<store::calendar::Anchor>,
    started: bool,
    calendar: evening::Calendar,
    recess: recess::Recess,
    gathering: gathering::Gathering,
    socials: Vec<gathering::memory::Record>,
    meals: Vec<dining::MealExperience>,
    crowding: Vec<crowding::Note>,
    dining: Option<dining::Dining>,
    appointments: Vec<appointments::Entry>,
    reunions: Vec<appointments::reunions::Meeting>,
    errands: Vec<errand_log::Record>,
    session: Arc<()>,
}

fn day(hour: f64, time: f64) -> Day {
    // Off-screen clocks may be explicitly re-anchored. Keep matching
    // the current local day across the adjacent lunch and departure.
    ((time / 3600. - hour.rem_euclid(24.)) / 24.).round() as Day
}
fn usable(life: &LifeSim, net: &Network, id: PlaceId) -> bool {
    let Some(p) = life.places.get(id) else {
        return false;
    };
    life.resolve_weather_place(id, p.kind) == id
        && net.walk_map.as_ref().is_none_or(|map| {
            map.places
                .as_ref()
                .is_some_and(|catalog| Arc::ptr_eq(catalog, &life.places))
                && map.clear(p.door.pos, p.door.pos)
        })
}
fn indoor(c: &Citizen) -> Option<PlaceId> {
    match c.leg {
        CitizenLeg::InsidePortal {
            place_id,
            macro_dest: None,
            ..
        } => Some(place_id),
        _ => None,
    }
}
// Keep a physical offer bound to a completed work approach, including
// while an asynchronous reply is in flight. A queued or passing worker
// must not be redirected away from a different task.
fn at_work(life: &LifeSim, c: &Citizen) -> bool {
    if !life.property_allows(c, c.work_place) { return false; }
    if !c.materialized {
        return indoor(c) == Some(c.work_place);
    }
    let CitizenLeg::InVenue {
        venue_id,
        place_id,
        stage: VenueStage::LeisureSeat,
        nav_path,
        nav_idx,
        slot_id: Some(desk),
        ..
    } = &c.leg
    else {
        return false;
    };
    if *place_id != c.work_place || *nav_idx < nav_path.len()
        || !life.property_station(c, *place_id, *venue_id, *desk) {
        return false;
    }
    let Some(v) = life.venues.get(*venue_id) else {
        return false;
    };
    v.kind == VenueKind::Office
        && life
            .places
            .get(*place_id)
            .is_some_and(|p| p.kind == PlaceKind::Workplace && p.building_id == v.building_id)
        && v.slots.get(*desk as usize).is_some_and(|s| {
            s.kind == SmartSlotKind::OfficeDesk
                && s.occupant == c.id
                && distance(c.pos, [s.pos[0], s.pos[2]]) <= 0.08
        })
}
// School attendance is a distinct origin. A reservation, walking past the
// gate or sitting down at a cafe must never count as a class or a paid shift.
fn at_class(life: &LifeSim, c: &Citizen) -> bool {
    if !c.materialized || c.profile.age_group != AgeGroup::Adult
        || c.profile.occupation != Occupation::Student || c.speed.abs() > 0.08
    {
        return false;
    }
    let CitizenLeg::InVenue {
        venue_id, place_id, stage: VenueStage::CafeSeated,
        nav_path, nav_idx, slot_id: Some(mark), ..
    } = &c.leg else { return false };
    let Some(room) = life.venues.get(*venue_id) else { return false };
    let Some(school) = life.places.get(*place_id) else { return false };
    c.profile.school_place == Some(*place_id)
        && *nav_idx >= nav_path.len()
        && school.kind == PlaceKind::School
        && school.building_id == room.building_id
        && room.kind == VenueKind::Office
        && room.counter.is_none()
        && room.slots.get(*mark as usize).is_some_and(|s| {
            s.kind == SmartSlotKind::CafeSeat && s.occupant == c.id
                && distance(c.pos, [s.pos[0], s.pos[2]]) <= 0.08
                && (s.pos[1] - c.y).abs() <= 0.08
        })
        && life.interactions.get(crate::interaction::fixture(*venue_id, *mark))
            .is_some_and(|x| x.occupant == Some(c.id) && !x.suspended)
}

// Streaming keeps nearby citizens materialized even when their current
// workplace has no walkable interior. A completed entrance is a lunch
// origin only. It never establishes desk occupancy, a posture or wages.
fn lunch_origin(life: &LifeSim, c: &Citizen) -> bool {
    if c.schedule.get(c.active_block).is_some_and(|b| b.place_kind == PlaceKind::School) {
        return at_class(life,c);
    }
    if at_work(life, c) {
        return true;
    }
    c.materialized
        && matches!(c.leg, CitizenLeg::InsidePortal {
            place_id, place_kind: PlaceKind::Workplace,
            macro_dest: None, macro_progress: 0.,
        } if place_id == c.work_place)
        && life.places.get(c.work_place).is_some_and(|p| {
            p.kind == PlaceKind::Workplace
                && life.venues.by_building(&p.building_id).is_none()
                && distance(c.pos, p.door.pos) <= 0.08
        })
}

fn can_leave_for_lunch(life: &LifeSim, net: &Network, c: &Citizen) -> bool {
    lunch_origin(life, c)
        && (!c.materialized || indoor(c).is_none()
            || (usable(life, net, c.work_place)
                && net.walk_map.as_ref().is_none_or(|m| {
                    m.clear(c.pos, c.pos) && m.elevation.as_ref().is_none_or(|height| height(c.pos).is_finite())
                })))
}

fn dining_place(life: &LifeSim, c: &Citizen) -> Option<PlaceId> {
    if !c.materialized {
        let id = indoor(c)?;
        let p = life.places.get(id)?;
        return (distance(c.pos, p.door.pos) <= 0.08).then_some(id);
    }
    let CitizenLeg::InVenue {
        venue_id,
        place_id,
        stage: VenueStage::CafeSeated,
        nav_path,
        nav_idx,
        slot_id: Some(seat),
        ..
    } = &c.leg
    else {
        return None;
    };
    let venue = life.venues.get(*venue_id)?;
    let place = life.places.get(*place_id)?;
    let slot = venue.slots.get(*seat as usize)?;
    (venue.kind == VenueKind::Cafe
        && venue.building_id == place.building_id
        && *nav_idx >= nav_path.len()
        && slot.kind == SmartSlotKind::CafeSeat
        && slot.occupant == c.id
        && distance(c.pos, [slot.pos[0], slot.pos[2]]) <= 0.08)
        .then_some(*place_id)
}
fn lunch(c: &Citizen, b: usize) -> Option<[ScheduleBlock; 3]> {
    let start = b.checked_sub(1)?;
    let [a, meal, z]: [ScheduleBlock; 3] = c.schedule.get(start..start + 3)?.try_into().ok()?;
    let same_origin = a.place_kind == z.place_kind && a.place_id == z.place_id;
    let eligible = match a.place_kind {
        PlaceKind::Workplace => a.place_id == c.work_place,
        PlaceKind::School => c.profile.age_group == AgeGroup::Adult
            && c.profile.occupation == Occupation::Student
            && c.profile.school_place == Some(a.place_id),
        _ => false,
    };
    if !same_origin || !eligible
        || !matches!(meal.place_kind, PlaceKind::Cafe | PlaceKind::Restaurant)
        || [a, meal, z]
            .iter()
            .any(|x| x.is_cashier_shift || x.is_dog_walk)
        || !(a.start_hour < meal.start_hour && meal.start_hour < z.start_hour)
    {
        return None;
    }
    Some([a, meal, z])
}
impl Resident {
    fn matches(&self, c: &Citizen) -> bool {
        (self.cid, self.walker, self.home, self.workplace)
            == (c.id, c.walker_id, c.home_place, c.work_place)
    }
}
impl Offer {
    fn valid(&self, life: &LifeSim, c: &Citizen, hour: f64, time: f64) -> bool {
        self.day == day(hour, time)
            && self.time <= time
            && self.hour <= hour
            && hour < self.lunch.start_hour
            && c.active_block + 1 == self.block
            && lunch_origin(life, c)
            && lunch(c, self.block) == Some([self.work, self.lunch, self.back])
    }
}
impl Outings {
    pub(super) fn inference_limit(&mut self, active: bool, time:f64) {
        if self.accepting == active {return;}
        self.accepting = active;
        if active {return;}
        self.session = Arc::new(());
        self.pending = None;
        for r in &mut self.residents { r.plan = None; }
        if let Some(d) = self.dining.as_mut() {
            d.trial = None;
            d.survey = None;
        }
        if let Some(a) = self.after_work.as_mut() {a.suspend();}
        self.recess.suspend(&self.session);
        self.budget.suspend();
        self.suspend_invitations(time);
        self.suspend_leisure(time);
    }
    fn log(&mut self, ev: Value) {
        if self.events.len() == 128 {
            self.events.pop_front();
        }
        self.events.push_back(ev);
    }

    fn offer(
        &self,
        life: &LifeSim,
        net: &Network,
        c: &Citizen,
        hour: f64,
        time: f64,
    ) -> Option<Offer> {
        let block = c.active_block + 1;
        let [work, meal, back] = lunch(c, block)?;
        let ahead = meal.start_hour - hour;
        if !(1. / 6. ..=0.75).contains(&ahead) || !can_leave_for_lunch(life, net, c) {
            return None;
        }
        let from = self.catalog.get(work.place_id)?.door.pos;
        let fit = |id: PlaceId| -> Option<Candidate> {
            if !self.meal_available(life, c, id) { return None; }
            let p = self.catalog.get(id)?;
            if !usable(life, net, id) {
                return None;
            }
            let meters = distance(from, p.door.pos);
            let one_way = meters / c.cruise_speed.max(0.5);
            (matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                && (1.0..=600.0).contains(&meters)
                && p.is_open(meal.start_hour)
                && p.is_open(meal.start_hour + one_way / 3600.)
                && one_way * 2. + 900. <= (back.start_hour - meal.start_hour) * 3600.)
                .then_some(Candidate {
                    place: id,
                    meters,
                    kind: p.kind,
                })
        };
        // Use the same open, reachable default the ordinary schedule will
        // resolve at departure. A preferred address may differ from nearest.
        let usual = life.usual_destination(net, c, meal, meal.start_hour);
        let regular = fit(usual);
        if regular.is_none() && self.meal_refresh.is_none() { return None; }
        let mut others: Vec<_> = [PlaceKind::Cafe, PlaceKind::Restaurant]
            .into_iter()
            .flat_map(|k| {
                self.catalog
                    .places_of_kind_in_radius(k, from[0], from[1], 500.)
            })
            .filter(|&id| id != usual)
            .filter_map(fit)
            .collect();
        others.sort_by(|a, b| a.meters.total_cmp(&b.meters).then(a.place.cmp(&b.place)));
        let mut options: Vec<_> = regular.into_iter().collect();
        let capacity = if self.dining.is_some() { dining::SURVEY_LIMIT } else { LABELS.len() };
        for option in others {
            let p = self.catalog.get(option.place)?;
            if options.iter().all(|o| {
                let q = self.catalog.get(o.place).unwrap();
                p.building_id != q.building_id && distance(q.door.pos, p.door.pos) > 1.
            }) {
                options.push(option);
            }
            if options.len() == capacity {
                break;
            }
        }
        (options.len() >= 2).then(|| Offer {
            day: day(hour, time),
            block,
            lunch: meal,
            work,
            back,
            options,
            usual,
            menu: None,
            hour,
            time,
        })
    }

    fn prompt(&self, c: &Citizen, r: &Resident, o: &Offer) -> (String, Value) {
        let today = o.day.saturating_add(self.day_offset);
        if let Some(menu) = &o.menu {
            return menu.prompt(
                c, r, o, today,
                self.history.then_some(self.closed_lunch.records.as_slice()),
            );
        }
        let mut lines = Vec::new();
        let mut options = Vec::new();
        let prior = r.visits.iter().filter(|v| v.day < today);
        for (k, opt) in o.options.iter().enumerate() {
            let n = prior.clone().filter(|v| v.place == opt.place).count();
            let history = if self.history && prior.clone().next().is_some() {
                format!(", prior visits {n}")
            } else {
                String::new()
            };
            lines.push(format!(
                "{} = {:?}, {:.0} m away{history}",
                LABELS[k], opt.kind, opt.meters
            ));
            options.push(
                json!({"choice":LABELS[k],"place":opt.place,"kind":format!("{:?}",opt.kind),
              "meters":opt.meters,"prior":self.history.then_some(n)}),
            );
        }
        let memory = if self.history {
            prior
                .last()
                .and_then(|v| o.options.iter().position(|x| x.place == v.place))
                .map(|i| format!("Last lunch reached {}. ", LABELS[i]))
                .unwrap_or_default()
        } else {
            String::new()
        };
        let next = if o.back.place_kind == PlaceKind::School { "Class" } else { "Work" };
        let prompt = format!(
            "Pick your lunch break as a {:?}. {next} resumes in {:.0} min. Patience {:.2}, sociability {:.2}, punctuality {:.2} (0 to 1). {}Choose based on distance, familiarity and variety. Consider an unvisited option after repeating a place. All fit the break. {}. Return one JSON choice or abstain.",
            c.profile.occupation,
            (o.back.start_hour - o.lunch.start_hour) * 60.,
            c.personality.patience,
            c.personality.sociability,
            c.personality.punctuality,
            memory,
            lines.join("; ")
        );
        (prompt, Value::Array(options))
    }

    fn poll(&mut self, life: &LifeSim, hour: f64, time: f64) {
        let Some(mut pending) = self.pending.take() else {
            return;
        };
        let r = &self.residents[pending.resident];
        let cid = r.cid;
        if !Arc::ptr_eq(&life.places, &self.catalog)
            || !life
                .citizens
                .get(r.index)
                .is_some_and(|c| r.matches(c) && pending.offer.valid(life, c, hour, time))
        {
            self.log(json!({"event":"outing_cancelled","citizen":cid,"day":pending.offer.day.saturating_add(self.day_offset)}));
            return;
        }
        let result = pending
            .reply
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .try_recv();
        let (status, selected) = match result {
            Err(TryRecvError::Empty) => {
                self.pending = Some(pending);
                return;
            }
            Ok(ChoiceResult::Selected(i)) if i < pending.offer.options.len() => {
                ("selected", Some(i))
            }
            Ok(ChoiceResult::Abstained) => ("abstained", None),
            Ok(ChoiceResult::Late) => ("late", None),
            _ => ("failed", None),
        };
        self.log(json!({"event":"outing_reply","citizen":cid,"day":pending.offer.day.saturating_add(self.day_offset),"status":status,
          "choice":selected.map(|i|if pending.offer.menu.is_some() {dining::LETTERS[i]} else {LABELS[i]}),
          "place":selected.map(|i|pending.offer.options[i].place),
          "elapsed_ms":pending.sent.elapsed().as_secs_f64()*1000.}));
        if let Some(i) = selected {
            self.residents[pending.resident].plan = Some((pending.offer, i));
        }
    }

    pub(super) fn step(
        &mut self,
        life: &LifeSim,
        net: &Network,
        worker: &WorldMindWorker,
        hour: f64,
        time: f64,
    ) {
        if Arc::ptr_eq(&self.catalog, &life.places) {
            self.observe_calendar(hour, time);
        }
        if self.after_work.is_some() {
            self.started = true;
            self.after_shift(life,net,worker,hour,time);
        }
        self.step_leisure(life,worker,hour,time);
        if !self.lunch_enabled { return; }
        self.started = true;
        for resident in &mut self.residents {
            if let Some((plan, _)) = &resident.plan
                && !life
                    .citizens
                    .get(resident.index)
                    .is_some_and(|c| resident.matches(c) && plan.valid(life, c, hour, time))
            {
                resident.plan = None;
            }
        }
        self.poll(life, hour, time);
        self.poll_ratings(life, worker, hour, time);
        if !Arc::ptr_eq(&life.places, &self.catalog) {
            return;
        }
        let scan = time >= self.next_scan;
        if scan {
            self.next_scan = time + 2.;
        }
        let today = day(hour, time);
        let visit_day = today.saturating_add(self.day_offset);
        let mut ready = if self.accepting { self.survey_next(life, net, hour, time) } else { None };
        for k in 0..self.residents.len() {
            let r = &self.residents[k];
            let Some(c) = life.citizens.get(r.index).filter(|c| r.matches(c)) else {
                continue;
            };
            // A brief physical seat can fall between the background scans.
            if (scan || c.materialized)
                && r.observed.is_none_or(|d| d < visit_day)
                && let Some([_, meal, back]) = lunch(c, c.active_block)
                && (meal.start_hour..back.start_hour).contains(&hour)
                && let Some(id) = dining_place(life, c)
                && r.active == Some((today, c.active_block, id))
                && self
                    .catalog
                    .get(id)
                    .is_some_and(|p| matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant))
            {
                let r = &mut self.residents[k];
                r.observed = Some(visit_day);
                if r.visits.len() == VISIT_LIMIT {
                    if let Some(old)=r.visits.pop_front(){
                    self.meals.retain(|m|m.cid!=r.cid || m.day!=old.day);
                    gathering::memory::forget_lunch(&mut self.socials, r.cid, old.day);
                    for row in &mut self.closed_lunch.records {
                        row.forget_answer(r.cid, old.day);
                    }
                }
                }
                r.visits.push_back(Visit {
                    day: visit_day,
                    place: id,
                });
                self.log(json!({"event":"outing_arrival","citizen":c.id,"day":visit_day,"place":id,"time":time}));
                continue;
            }
            if !self.accepting || self.has_lunch_request() || r.asked == Some(today) {
                continue;
            }
            let offer = if let Some((index, _)) = &ready {
                if *index != k { continue; }
                ready.take().unwrap().1
            } else {
                if !scan || self.dining.as_ref().is_some_and(|d|d.survey.is_some()) {continue}
                let Some(offer) = self.offer(life, net, c, hour, time) else {continue};
                if let Some(d) = self.dining.as_mut() {
                    d.survey = dining::Survey::new(life,net,k,offer);
                    if d.survey.is_none() {
                        self.residents[k].asked = Some(today);
                        self.log(json!({"event":"outing_no_choice","citizen":c.id,"day":visit_day,
                           "time":time,"reason":if c.schedule[c.active_block].place_kind == PlaceKind::School {
                               "school has no supported sidewalk link"
                           } else { "workplace has no supported sidewalk link" }}));
                    }
                    continue;
                }
                offer
            };
            let (prompt, mut options) = self.prompt(c, r, &offer);
            if self.dining.as_ref().is_some_and(|d| d.independent) && offer.menu.is_some() {
                if self.history && let Some(rows)=options.as_array_mut() {
                    for (row,option) in rows.iter_mut().zip(&offer.options) {
                        if row["place"]==option.place
                            && let Some(note)=gathering::memory::heard_lunch(
                                life,&self.socials,visit_day,c.id,option.place)
                        {
                            row["heard_lunch"]=json!(note);
                        }
                    }
                }
                self.begin_ratings(c, k, offer, options, time);
                self.poll_ratings(life, worker, hour, time);
                continue;
            }
            let payload = MindPromptPayload {
                citizen_id: c.id,
                citizen_name: String::new(),
                submitted_at_sim_s: time,
                urgency: Urgency::Routine,
                trigger: "lunch_outing".into(),
                system_prompt: String::new(),
                user_prompt: prompt.clone(),
                choices: None,
            };
            let owner = Arc::new(());
            if let Some(rx) = worker.submit_choice(
                payload,
                if offer.menu.is_some() {&dining::LETTERS[..offer.options.len()]} else {&LABELS[..offer.options.len()]},
                Duration::from_secs(if offer.menu.is_some() {14} else {8}),
                Arc::downgrade(&owner),
            ) {
                self.residents[k].asked = Some(today);
                self.log(
                    json!({"event":"outing_offer","citizen":c.id,"day":visit_day,"time":time,
                 "history":self.history,"prompt":prompt,"options":options,"block":offer.block}),
                );
                self.pending = Some(Pending {
                    _owner: owner,
                    reply: Mutex::new(rx),
                    resident: k,
                    offer,
                    sent: Instant::now(),
                });
            }
        }
        self.observe_dining(life,hour,time);
    }
}
impl LifeSim {
    /// Enable a small set of optional background decisions. An expired,
    /// stale or missing offer always leaves the original timetable in charge.
    pub fn set_outing_residents(&mut self, ids: &[CitizenId]) -> anyhow::Result<()> {
        anyhow::ensure!(ids.len() <= LIMIT, "too many active outing candidates");
        let mut residents = Vec::<Resident>::new();
        for &cid in ids {
            anyhow::ensure!(!residents.iter().any(|x| x.cid == cid), "duplicate citizen");
            let (index, c) = self
                .citizens
                .iter()
                .enumerate()
                .find(|(_, c)| c.id == cid)
                .ok_or_else(|| anyhow::anyhow!("missing citizen"))?;
            residents.push(Resident {
                index,
                cid,
                walker: c.walker_id,
                home: c.home_place,
                workplace: c.work_place,
                asked: None,
                observed: None,
                active: None,
                plan: None,
                visits: VecDeque::new(),
                suppers: VecDeque::new(),
            });
        }
        let planner = self
            .planner
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("planner unavailable"))?;
        anyhow::ensure!(!planner.outings.as_ref().is_some_and(|o|o.archive.is_some()),
            "close the resident file before replacing its roster");
        let accepting=planner.limit > 0;
        planner.outings = (!ids.is_empty()).then(|| {
            Box::new(Outings {
                catalog: self.places.clone(),
                residents,
                pending: None,
                events: VecDeque::new(),
                history: true,
                lunch_enabled: true,
                accepting,
                archive: None,
                meal_refresh: None,
                initiative: Default::default(),
                after_work: None,
                budget: budget::Budget::default(),
                leisure: Default::default(),
                closed_lunch: Default::default(),
                next_scan: 0.,
                day_offset: 0,
                resume_after: None,
                resident_calendar: None,
                started: false,
                calendar: Default::default(),
                recess: Default::default(),
                gathering: Default::default(),
                socials: Vec::new(),
                meals: Vec::new(),
                crowding: Vec::new(),
                dining: None,
                appointments: Vec::new(),
                reunions: Vec::new(),
                errands: Vec::new(),
                session: Arc::new(()),
            })
        });
        Ok(())
    }
    /// Study control. Omitting the visit history does not change the options.
    pub fn set_outing_history(&mut self, enabled: bool) {
        if let Some(o) = self.planner.as_mut().and_then(|p| p.outings.as_mut()) {
            o.history = enabled;
            if !enabled { o.gathering.clear_encounters(); }
        }
    }
    pub fn take_outing_events(&mut self) -> Vec<Value> {
        self.planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .map(|o| o.events.drain(..).collect())
            .unwrap_or_default()
    }
    pub fn outing_pending(&self) -> bool {
        self.planner
            .as_ref()
            .and_then(|p| p.outings.as_ref())
            .is_some_and(|o| o.has_lunch_request())
    }
    /// Non-blocking. A paused replay can poll at its current simulation time.
    pub fn poll_outings(&mut self, time: f64) {
        if let Some(mut p) = self.planner.take() {
            if let Some(o) = p.outings.as_mut()
                && let Some(offer) = o.pending_offer()
            {
                let hour = self.resident_hour(offer.hour + (time - offer.time) / 3600., time);
                o.poll(self, hour, time);
                o.poll_ratings(self, &p.worker, hour, time);
            }
            self.planner = Some(p);
        }
    }
    /// A worker may come back early from a sandwich break. Their own
    /// computer is usable again, but the wage clock follows the shift.
    pub(crate) fn on_break_at_own_desk(&self, c: &Citizen) -> bool {
        self.daily_resident(c.id) && c.materialized && lunch(c, c.active_block).is_some()
            && at_work(self, c)
    }
    pub(in crate::life) fn active_outing(
        &self,
        net: &Network,
        index: usize,
        hour: f64,
        time: f64,
    ) -> Option<PlaceId> {
        let c = self.citizens.get(index)?;
        // Resume and avoidance both use this path, even in a schedule-only
        // world. Never ask a diner to re-buy a supper they already finished.
        if let Some(home) = self.settled_block_home(c,c.active_block,self.resident_date(hour,time),hour) {
            return Some(home);
        }
        if let Some(target) = self.budget_meal_goal(index, hour, time) {
            return Some(target);
        }
        if c.schedule.get(c.active_block).is_some_and(|b| self.basket_blocker(c, *b).is_some()) {
            return Some(c.home_place);
        }
        let o = self.planner.as_ref()?.outings.as_ref()?;
        if let Some(home) = o.planned_home(self,index,c,hour,time) {
            return Some(home);
        }
        let r = o
            .residents
            .iter()
            .find(|r| r.index == index && r.matches(c))?;
        let (today, block, target) = r.active?;
        let [_, meal, back] = lunch(c, block)?;
        (Arc::ptr_eq(&o.catalog, &self.places)
            && day(hour, time) == today
            && c.active_block == block
            && (meal.start_hour..back.start_hour).contains(&hour)
            && usable(self, net, target)
            && self.places.get(target)?.is_open(hour))
        .then_some(target)
    }

    /// Legacy counter-free meals and unmarked rooms keep their normal entry.
    /// A staffed order is tied to a priced choice and a live schedule block.
    fn order_selected_meal(
        &mut self, index: usize, place: PlaceId, day: Day, block: usize, quoted: Option<u32>,
    ) -> bool {
        let Some(venue) = self.places.get(place)
            .and_then(|p| self.venues.by_building(&p.building_id)) else { return true };
        if !self.venues.get(venue).is_some_and(|room| room.counter.is_some())
            || !self.has_table_service(venue)
        {
            return true;
        }
        let Some(price) = quoted.filter(|&price| price > 0) else { return false };
        self.posted_meal(place).is_some_and(|(current, seats)| current == price && seats > 0)
            && self.commit_table_order(index, place, day, block, price)
    }

    pub(in crate::life) fn outing_target(
        &mut self,
        net: &Network,
        index: usize,
        block: usize,
        usual: PlaceId,
        hour: f64,
        time: f64,
    ) -> Option<PlaceId> {
        // A new schedule transition supersedes a previous unpaid approach.
        self.abandon_table_order(index);
        if let Some(target) = self.after_work_target(net,index,block,usual,hour,time) {
            return Some(target);
        }
        let o = self.planner.as_mut()?.outings.as_mut()?;
        let c = self.citizens.get(index)?;
        let r = o.residents.iter_mut().find(|r| r.index == index)?;
        // Record the ordinary destination too. A resident who declines a
        // model offer still remembers a lunch that actually took place.
        if r.matches(c) && Arc::ptr_eq(&o.catalog, &self.places) {
            r.active = lunch(c, block)
                .filter(|[_, b, z]| (b.start_hour..z.start_hour).contains(&hour))
                .map(|_| (day(hour, time), block, usual));
        } else {
            r.active = None;
        }
        // An ordinary lunch also has to respect a sign discovered on
        // approach. A validated model route below replaces this watch.
        if let Some((date, _, target)) = r.active
            && c.active_block + 1 == block
            && self.places.get(target).is_some_and(|p| {
                matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
            })
        {
            o.closed_lunch.book(index, c, date, block, target);
        }
        let (plan, selected) = r.plan.take()?;
        if !r.matches(c)
            || !Arc::ptr_eq(&o.catalog, &self.places)
            || day(hour, time) != plan.day
            || plan.time > time
            || usual != plan.usual
            || hour < plan.lunch.start_hour
            || block != plan.block
            || c.active_block + 1 != block
            || lunch(c, block) != Some([plan.work, plan.lunch, plan.back])
            || !can_leave_for_lunch(self, net, c)
            || hour >= plan.back.start_hour
        {
            return None;
        }
        let option = plan.options.get(selected)?;
        let id = option.place;
        let p = self.places.get(id)?;
        let travel = option.meters / c.cruise_speed.max(0.5);
        let quote = plan.menu.as_ref().and_then(|menu| menu.price(selected));
        let current_menu=plan.menu.as_ref().is_none_or(|m|m.current(self,net,c,id,selected));
        let staffed=self.venues.by_building(&p.building_id).is_some_and(|v|self.has_table_service(v));
        // The survey is a quote, never a reservation. A nearby diner can take
        // the last seat before this resident leaves work. Keep the existing
        // ordinary lunch watch and record why the intended trip changed.
        let reason = if !usable(self, net, id) {
            Some("unreachable")
        } else if !p.is_open(hour) || !p.is_open(hour + travel / 3600.) {
            Some("outside_hours")
        } else if 2. * travel + 900. > (plan.back.start_hour - hour) * 3600.
            || !travel.is_finite() || !hour.is_finite() || !plan.back.start_hour.is_finite()
        {
            Some("short_break")
        } else if !current_menu && !staffed {
            let full = self.venues.by_building(&p.building_id)
                .and_then(|v| self.venues.get(v))
                .is_some_and(|v| {
                    let mut seats = v.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).peekable();
                    seats.peek().is_some() && seats.all(|s| !s.is_free())
                });
            Some(if full { "no_free_seat" } else { "menu_changed" })
        } else {
            None
        };
        if let Some(reason) = reason {
            let citizen = c.id;
            let note = if reason == "no_free_seat" {
                let dated = plan.day.saturating_add(self.planner.as_ref()?.outings.as_ref()?.day_offset);
                crowding::Note::observed(self, c, dated, id, usual)
            } else { None };
            let o = self.planner.as_mut()?.outings.as_mut()?;
            if let Some(note) = note { o.remember_full_lunch(note); }
            o.log(json!({"event":"outing_cancelled","citizen":citizen,
                "day":plan.day.saturating_add(o.day_offset),"time":time,
                "place":id,"reason":reason,"fallback":usual,
                "free_seats":(reason=="no_free_seat").then_some(0)}));
            return None;
        }
        let selected = id;
        if !current_menu || !self.order_selected_meal(index, selected, plan.day, block, quote) {
            let o = self.planner.as_mut()?.outings.as_mut()?;
            let r = o.residents.iter_mut().find(|r| r.index == index)?;
            r.active = None;
            let citizen = r.cid;
            o.log(json!({"event":"outing_cancelled","citizen":citizen,
                "day":plan.day.saturating_add(o.day_offset),"time":time,
                "place":selected,"reason":"order_unavailable"}));
            return None;
        }
        let r = self
            .planner
            .as_mut()?
            .outings
            .as_mut()?
            .residents
            .iter_mut()
            .find(|r| r.index == index)?;
        r.active = Some((plan.day, block, selected));
        let o=self.planner.as_mut()?.outings.as_mut()?;
        o.closed_lunch.book(index,&self.citizens[index],plan.day,block,selected);
        Some(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::navigation::WalkMap;
    use std::{fs, path::PathBuf};

    fn town() -> (Network, LifeSim) {
        let (mut net, mut sim, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = sim.places.all().to_vec();
        let mut extra = places[0].clone();
        extra.building_id = "second".into();
        extra.kind = PlaceKind::Restaurant;
        extra.door.pos = [18., 16.];
        extra.centroid = extra.door.pos;
        places.push(extra);
        sim.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        net.walk_map = None;
        let c = &mut sim.citizens[0];
        c.work_place = 41;
        let block = |start_hour, place_id, place_kind| ScheduleBlock {
            start_hour,
            place_id,
            place_kind,
            is_cashier_shift: false,
            is_dog_walk: false,
        };
        c.schedule = vec![
            block(8., 41, PlaceKind::Workplace),
            block(12., 0, PlaceKind::Cafe),
            block(13., 41, PlaceKind::Workplace),
        ];
        c.active_block = 0;
        c.leg = CitizenLeg::InsidePortal {
            place_id: 41,
            place_kind: PlaceKind::Workplace,
            macro_dest: None,
            macro_progress: 0.,
        };
        c.pos = [20., 14.];
        c.materialized = false;
        let id = c.id;
        sim.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        sim.set_outing_residents(&[id]).unwrap();
        (net, sim)
    }
    fn arm(net: &Network, sim: &mut LifeSim) {
        let offer = sim
            .planner
            .as_ref()
            .unwrap()
            .outings
            .as_ref()
            .unwrap()
            .offer(sim, net, &sim.citizens[0], 11.5, 41400.)
            .unwrap();
        assert_eq!(offer.options[1].place, 42);
        sim.planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .residents[0]
            .plan = Some((offer, 1));
    }
    #[test]
    fn school_break_needs_the_same_assigned_seat_and_real_return_block() {
        let (net,mut sim) = town();
        let mut places = sim.places.all().to_vec();
        let p = &mut places[41];
        p.kind = PlaceKind::School;
        p.building_id = "a-school".into();
        p.door.pos = [20.,14.];
        let mut room = crate::venues::house_layout(&p.building_id, "School", p.door.pos, [0.,1.], 0.);
        room.kind = VenueKind::Office;
        room.slots[0].kind = SmartSlotKind::CafeSeat;
        let vid = sim.venues.register(room);
        sim.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        let c = &mut sim.citizens[0];
        let id = c.id;
        c.materialized = true;
        c.profile.occupation = Occupation::Student;
        c.profile.school_place = Some(41);
        c.profile.age_group = AgeGroup::Adult;
        c.schedule[0].place_kind = PlaceKind::School;
        c.schedule[2].place_kind = PlaceKind::School;
        c.work_place = 2;
        assert!(lunch(c,1).is_some());
        c.schedule[2].place_id = 5;
        assert!(lunch(c,1).is_none());
        c.schedule[2].place_id = 41;
        c.profile.age_group = AgeGroup::Child;
        assert!(lunch(c,1).is_none());
        c.profile.age_group = AgeGroup::Adult;
        c.leg = CitizenLeg::InsidePortal {
            place_id:41, place_kind:PlaceKind::School,macro_dest:None,macro_progress:0.,
        };
        sim.set_outing_residents(&[id]).unwrap();
        assert!(!lunch_origin(&sim, &sim.citizens[0]));
        let slot = &mut sim.venues.get_mut(vid).unwrap().slots[0];
        slot.occupant = id;
        let c = &mut sim.citizens[0];
        c.speed = 0.;
        c.pos = [slot.pos[0],slot.pos[2]];
        c.y = slot.pos[1];
        c.leg = CitizenLeg::InVenue {
            venue_id:vid,place_id:41,stage:VenueStage::CafeSeated,
            nav_path:vec![slot.pos],nav_idx:1,slot_id:Some(0),dwell_s:0.,
            shelves_left:0,checkout_lane:None,
        };
        assert!(!at_class(&sim,&sim.citizens[0]));
        sim.interactions.sync_venue(sim.venues.get(vid).unwrap());
        assert!(at_class(&sim,&sim.citizens[0]));
        assert!(!at_work(&sim,&sim.citizens[0]));
        arm(&net, &mut sim);
        let active = |sim:&LifeSim| {
            sim.planner.as_ref().unwrap().outings.as_ref().unwrap().residents[0]
                .plan.as_ref().unwrap().0.valid(sim,&sim.citizens[0],11.75,42300.)
        };
        assert!(active(&sim));
        sim.citizens[0].pos[0] += 0.09;
        assert!(!active(&sim));
        sim.citizens[0].pos[0] -= 0.09;
        sim.citizens[0].profile.school_place = Some(2);
        assert!(!active(&sim));
    }

    #[test]
    fn loaded_worker_leaves_only_from_an_unfitted_completed_workplace() {
        let (net, mut sim) = town();
        let mut places = sim.places.all().to_vec();
        let p = &mut places[41];
        p.kind = PlaceKind::Workplace;
        p.building_id = "unfitted-office".into();
        p.door.pos = [20., 14.];
        sim.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        sim.citizens[0].materialized = true;
        let id = sim.citizens[0].id;
        sim.set_outing_residents(&[id]).unwrap();
        assert!(!at_work(&sim, &sim.citizens[0]));
        arm(&net, &mut sim);
        sim.citizens[0].pos[0] += 0.09;
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        sim.citizens[0].pos[0] = 20.;
        arm(&net, &mut sim);
        if let CitizenLeg::InsidePortal { macro_dest, .. } = &mut sim.citizens[0].leg {
            *macro_dest = Some(0);
        }
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        if let CitizenLeg::InsidePortal { macro_dest, .. } = &mut sim.citizens[0].leg {
            *macro_dest = None;
        }
        arm(&net, &mut sim);
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), Some(42));
        assert!(!sim.on_break_at_own_desk(&sim.citizens[0]));
        let mut places = sim.places.all().to_vec();
        places[41].building_id = "cafe".into();
        sim.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        assert!(!lunch_origin(&sim, &sim.citizens[0]));
    }
    #[test]
    fn a_visible_worker_must_stay_at_the_claimed_desk() {
        let (net, mut sim) = town();
        let vid = sim.venues.by_building("cafe").unwrap();
        let c = &mut sim.citizens[0];
        let mut places = sim.places.all().to_vec();
        let work = &mut places[c.work_place as usize];
        work.kind = PlaceKind::Workplace;
        let office = sim.venues.get_mut(vid).unwrap();
        office.kind = VenueKind::Office;
        office.building_id = work.building_id.clone();
        let desk = &mut office.slots[0];
        desk.kind = SmartSlotKind::OfficeDesk;
        desk.occupant = c.id;
        c.materialized = true;
        c.pos = [desk.pos[0], desk.pos[2]];
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: c.work_place,
            stage: VenueStage::LeisureSeat,
            nav_path: vec![desk.pos],
            nav_idx: 1,
            slot_id: Some(desk.id),
            dwell_s: 1.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let id = c.id;
        sim.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        sim.set_outing_residents(&[id]).unwrap();
        arm(&net, &mut sim);
        sim.citizens[0].pos[0] += 0.5;
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        sim.citizens[0].pos[0] -= 0.5;
        arm(&net, &mut sim);
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), Some(42));
        arm(&net, &mut sim);
        sim.venues.get_mut(vid).unwrap().slots[0].occupant = id + 1;
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
    }
    #[test]
    fn a_break_changes_one_trip_only_and_keeps_the_schedule() {
        let (net, mut sim) = town();
        let original = sim.citizens[0].schedule.clone();
        arm(&net, &mut sim);
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), Some(42));
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        assert_eq!(sim.citizens[0].schedule, original);
    }
    #[test]
    fn stale_and_too_late_breaks_are_spent_even_if_the_clock_returns() {
        let (net, mut sim) = town();
        for (hour, time) in [(12.95, 46620.), (12., 129600.), (11.4, 41040.)] {
            arm(&net, &mut sim);
            assert_eq!(sim.outing_target(&net, 0, 1, 0, hour, time), None);
            assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        }
        arm(&net, &mut sim);
        sim.citizens[0].schedule[2].start_hour = 14.;
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        sim.citizens[0].schedule[2].start_hour = 13.;
        arm(&net, &mut sim);
        sim.citizens[0].walker_id += 1;
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
    }
    #[test]
    fn a_barrier_added_after_the_offer_or_an_untrusted_catalog_blocks_arrival() {
        let (mut net, mut sim) = town();
        arm(&net, &mut sim);
        net.walk_map = Some(Arc::new(WalkMap::default()));
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(sim.places.clone());
        arm(&net, &mut sim);
        Arc::get_mut(net.walk_map.as_mut().unwrap())
            .unwrap()
            .add_barrier(&[[17., 15.], [19., 15.], [19., 17.], [17., 17.]], 0.1);
        assert!(!usable(&sim, &net, 42));
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        assert!(
            sim.planner
                .as_ref()
                .unwrap()
                .outings
                .as_ref()
                .unwrap()
                .offer(&sim, &net, &sim.citizens[0], 11.5, 41400.)
                .is_none()
        );
    }
    #[test]
    fn an_outing_is_not_a_cashier_shift_or_a_dog_walk() {
        let (_, mut sim) = town();
        let c = &mut sim.citizens[0];
        c.schedule[1].is_cashier_shift = true;
        assert!(lunch(c, 1).is_none());
        c.schedule[1].is_cashier_shift = false;
        c.schedule[1].is_dog_walk = true;
        assert!(lunch(c, 1).is_none());
        assert_eq!(day(12., 43200.), 0);
        assert_eq!(day(12., 129600.), 1);
    }

    fn memory_file() -> PathBuf {
        std::env::temp_dir().join(format!(
            "eo-outing-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ))
    }

    fn observe(sim: &mut LifeSim, net: &Network, time: f64) {
        let mut planner = sim.planner.take().unwrap();
        planner
            .outings
            .as_mut()
            .unwrap()
            .step(sim, net, &planner.worker, 12.5, time);
        sim.planner = Some(planner);
    }

    fn depart(sim: &mut LifeSim, place: PlaceId, day: i64) {
        sim.planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .residents[0]
            .active = Some((day, 1, place));
    }

    fn arrive(sim: &mut LifeSim, place: PlaceId) {
        depart(sim, place, 0);
        let c = &mut sim.citizens[0];
        c.active_block = 1;
        c.materialized = false;
        c.pos = sim.places.get(place).unwrap().door.pos;
        c.leg = CitizenLeg::InsidePortal {
            place_id: place,
            place_kind: sim.places.get(place).unwrap().kind,
            macro_dest: None,
            macro_progress: 0.,
        };
    }

    #[test]
    fn pausing_local_inference_preserves_confirmed_visits_and_rejects_old_choices() {
        let path = memory_file();
        let (net, mut sim) = town();
        arm(&net,&mut sim);
        let old=Arc::downgrade(&sim.outing_memory().unwrap().session);
        sim.planner_limits(0,10.);
        assert!(old.upgrade().is_none());
        assert!(sim.outing_memory().unwrap().residents[0].plan.is_none());
        sim.planner_limits(1,10.);
        assert_eq!(sim.outing_target(&net,0,1,0,12.,43200.),None);
        // A trip already under way can still be witnessed at its true seat.
        arrive(&mut sim,42);
        sim.planner_limits(0, 10.);
        observe(&mut sim, &net, 45000.);
        assert_eq!(sim.save_outing_memory(&path).unwrap(),1);
        sim.planner_limits(1, 10.);
        observe(&mut sim, &net, 45001.);
        assert_eq!(sim.outing_memory().unwrap().residents[0].visits.len(),1);
        let (_,mut next)=town();
        assert_eq!(next.load_outing_memory(&path).unwrap(),1);
        assert_eq!(next.outing_memory().unwrap().residents[0].visits[0].place,42);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn outing_memory_round_trip_keeps_seven_arrivals_and_no_plan() {
        let path = memory_file();
        let (net, mut sim) = town();
        arm(&net, &mut sim);
        assert_eq!(sim.save_outing_memory(&path).unwrap(), 0);
        arrive(&mut sim, 42);
        for day in 0..9 {
            depart(&mut sim, 42, day);
            let time = 45000. + day as f64 * 86400.;
            observe(&mut sim, &net, time);
            observe(&mut sim, &net, time + 5.);
        }
        assert_eq!(sim.save_outing_memory(&path).unwrap(), 7);
        let (net, mut fresh) = town();
        arm(&net, &mut fresh);
        assert_eq!(fresh.load_outing_memory(&path).unwrap(), 7);
        assert_eq!(fresh.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        let outings = fresh.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert_eq!(outings.residents[0].visits.front().unwrap().day, 2);
        assert_eq!(outings.residents[0].visits.back().unwrap().day, 8);
        assert!(outings.pending.is_none());
        // A fresh day zero must still see last session's completed lunches.
        observe(&mut fresh, &net, 45000.);
        let outings = fresh.planner.as_ref().unwrap().outings.as_ref().unwrap();
        let c = &fresh.citizens[0];
        let offer = outings.offer(&fresh, &net, c, 11.5, 41400.).unwrap();
        let (prompt, options) = outings.prompt(c, &outings.residents[0], &offer);
        assert!(prompt.contains("Last lunch reached nearby."));
        assert_eq!(options[1]["prior"], 7);
        arrive(&mut fresh, 0);
        observe(&mut fresh, &net, 45003.);
        let outings = fresh.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert_eq!(outings.residents[0].visits.back().unwrap().day, 9);
        assert_eq!(outings.residents[0].visits.len(), 7);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn outing_memory_requires_current_destination_and_its_door() {
        let (net, mut sim) = town();
        arm(&net, &mut sim);
        assert_eq!(sim.outing_target(&net, 0, 1, 0, 12., 43200.), Some(42));
        sim.citizens[0].active_block = 1;
        assert_eq!(sim.active_outing(&net, 0, 12.5, 45000.), Some(42));
        assert_eq!(sim.active_outing(&net, 0, 13., 46800.), None);
        arrive(&mut sim, 42);
        sim.citizens[0].pos[0] += 1.;
        observe(&mut sim, &net, 45000.);
        assert!(sim.take_outing_events().is_empty());
        sim.citizens[0].pos[0] -= 1.;
        observe(&mut sim, &net, 45003.);
        assert_eq!(sim.take_outing_events().len(), 1);
        let path = memory_file();
        assert_eq!(sim.save_outing_memory(&path).unwrap(), 1);
        sim.load_outing_memory(&path).unwrap();
        observe(&mut sim, &net, 45006.);
        observe(&mut sim, &net, 45006. + 86400.);
        assert!(sim.take_outing_events().is_empty());
        assert_eq!(sim.save_outing_memory(&path).unwrap(), 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn outing_memory_rejects_corruption_and_reused_addresses_without_partial_load() {
        let path = memory_file();
        let (net, mut sim) = town();
        arrive(&mut sim, 42);
        observe(&mut sim, &net, 45000.);
        sim.save_outing_memory(&path).unwrap();
        let bytes = fs::read(&path).unwrap();
        let data: Value = serde_json::from_slice(&bytes).unwrap();
        let (net, mut fresh) = town();
        arm(&net, &mut fresh);
        for (key, value) in [
            ("/seed", json!(6)),
            ("/version", json!(99)),
            ("/residents/0/identity/household", json!(u32::MAX)),
            ("/residents/0/identity/walker", json!(u32::MAX)),
            ("/residents/0/identity/home/building", json!("reused-home")),
            ("/residents/0/identity/workplace/id", json!(0)),
            (
                "/residents/0/visits/0/place/building",
                json!("reused-place"),
            ),
            ("/residents/0/visits/0/place/id", json!(u32::MAX)),
            ("/residents/0/visits/0/day", json!(i64::MAX)),
            (
                "/residents/0/visits",
                Value::Array(vec![data["residents"][0]["visits"][0].clone(); 8]),
            ),
        ] {
            let mut bad = data.clone();
            *bad.pointer_mut(key).unwrap() = value;
            fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(fresh.load_outing_memory(&path).is_err(), "{key}");
        }
        fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(fresh.load_outing_memory(&path).is_err());
        fs::write(&path, bytes).unwrap();
        fresh.citizens[0].walker_id += 1;
        assert!(fresh.load_outing_memory(&path).is_err());
        assert!(fresh.save_outing_memory(&path).is_err());
        fresh.citizens[0].walker_id -= 1;
        let outings = fresh.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert!(outings.residents[0].visits.is_empty());
        assert_eq!(fresh.outing_target(&net, 0, 1, 0, 12., 43200.), Some(42));
        assert_eq!(fresh.load_outing_memory(&path).unwrap(), 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn outing_memory_requires_an_occupied_table_after_navigation() {
        let (net, mut sim) = town();
        depart(&mut sim, 0, 0);
        let id = sim.citizens[0].id;
        let vid = sim.venues.by_building("cafe").unwrap();
        let v = sim.venues.get_mut(vid).unwrap();
        let seat = crate::cafe_life::claim_seat(v, id, 0).unwrap();
        let at = v.slots[seat as usize].pos;
        let c = &mut sim.citizens[0];
        c.active_block = 1;
        c.materialized = true;
        c.pos = [at[0], at[2]];
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 0,
            stage: VenueStage::CafeSitDown,
            nav_path: vec![at],
            nav_idx: 0,
            slot_id: Some(seat),
            dwell_s: 60.,
            shelves_left: 0,
            checkout_lane: None,
        };
        observe(&mut sim, &net, 45000.);
        let CitizenLeg::InVenue { stage, .. } = &mut sim.citizens[0].leg else {
            unreachable!()
        };
        *stage = VenueStage::CafeSeated;
        observe(&mut sim, &net, 45000.1);
        let CitizenLeg::InVenue { nav_idx, .. } = &mut sim.citizens[0].leg else {
            unreachable!()
        };
        *nav_idx = 1;
        sim.venues.get_mut(vid).unwrap().slots[seat as usize].occupant = ID_NONE;
        observe(&mut sim, &net, 45000.2);
        assert!(sim.take_outing_events().is_empty());
        sim.venues.get_mut(vid).unwrap().slots[seat as usize].occupant = id;
        observe(&mut sim, &net, 45000.3);
        observe(&mut sim, &net, 45003.);
        let events = sim.take_outing_events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["event"], "outing_arrival");
        assert_eq!(events[0]["place"], 0);
    }
}
