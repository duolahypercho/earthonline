//! An optional meal or home instead of an unaffordable personal grocery run.
//! A reply authorizes travel only. The pickup job owns stock, money and food.

use super::*;
use crate::navigation::WalkMap;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{sync::Weak, task::Poll};

const OPTIONS: [&str; 2] = ["meal", "home"];
const WAIT: Duration = Duration::from_secs(8);
const HUNGER: f32 = 0.55;
const MEAL_SECONDS: f64 = 900.;
const SEARCH_RADIUS: f64 = 500.;
const MAX_CANDIDATES: usize = 8;
type Calendar = Option<(Day, f64)>;

// Save only the fact that a block was considered. No reply, route, fare,
// serving, or worker handle can authorize a purchase after a restart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Receipt {
    day: Day,
    id: CitizenId,
    walker: u32,
    household: u32,
    origin: PlaceId,
    market: PlaceId,
    home: PlaceId,
    block: usize,
    hours: [u64; 3],
}

fn window(c: &Citizen, block: usize) -> Option<[ScheduleBlock; 3]> {
    let start = block.checked_sub(1)?;
    let blocks: [ScheduleBlock; 3] = c.schedule.get(start..block.checked_add(2)?)?.try_into().ok()?;
    let [origin, shop, next] = blocks;
    let assigned = match origin.place_kind {
        PlaceKind::School => c.profile.occupation == Occupation::Student
            && c.profile.school_place == Some(origin.place_id),
        PlaceKind::Workplace => c.work_place == origin.place_id,
        _ => false,
    };
    (assigned && c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused
        && shop.place_kind == PlaceKind::Supermarket && next.place_kind == PlaceKind::Home
        && next.place_id == c.home_place && origin.start_hour < shop.start_hour
        && shop.start_hour < next.start_hour
        && blocks.iter().all(|b| (0. ..24.).contains(&b.start_hour)
            && !b.is_cashier_shift && !b.is_dog_walk)).then_some(blocks)
}

impl Receipt {
    fn new(c: &Citizen, block: usize, day: Day) -> Option<Self> {
        let blocks = window(c, block)?;
        Some(Self {
            day, id: c.id, walker: c.walker_id, household: c.profile.household_id,
            origin: blocks[0].place_id, market: blocks[1].place_id, home: c.home_place,
            block, hours: blocks.map(|b| b.start_hour.to_bits()),
        })
    }

    fn same_block(&self, c: &Citizen, day: Day) -> bool {
        Self::new(c, self.block, day) == Some(*self)
    }

    fn departure(&self) -> f64 { f64::from_bits(self.hours[1]) }
    fn deadline(&self) -> f64 { f64::from_bits(self.hours[2]) }

    // Dispatch uses the schedule's inclusive boundary tolerance. At 60 Hz
    // the first due tick can precede the exact timestamp by a fraction of
    // a frame. The trip must survive that same tick's planner pass.
    fn due(&self, c: &Citizen, hour: f64) -> bool {
        (0. ..self.deadline()).contains(&hour)
            && crate::life::active_schedule_block(&c.schedule, hour) == self.block
    }

    fn active(&self, c: &Citizen, day: Day, hour: f64) -> bool {
        c.materialized && c.active_block == self.block && self.same_block(c, day)
            && self.due(c, hour)
    }
}

#[derive(Default)]
pub(super) struct Budget {
    enabled: bool,
    issued: Vec<Receipt>,
    next_scan: f64,
    cursor: usize,
    pending: Option<Work>,
    ready: Vec<Plan>,
    trips: Vec<Trip>,
}

impl Budget {
    pub(super) fn suspend(&mut self) {
        self.pending = None;
        self.ready.clear();
    }

    pub(super) fn snapshot(&self, calendar: Calendar) -> Result<Vec<Receipt>> {
        ensure!(self.trips.is_empty(), "finish the budget meal trip before saving");
        if self.issued.is_empty() { return Ok(Vec::new()); }
        let (date, _) = calendar.ok_or_else(|| anyhow::anyhow!("undated budget offer"))?;
        ensure!(self.issued.iter().all(|r| r.day <= date), "future budget offer");
        Ok(self.issued.iter().copied().filter(|r| r.day == date).collect())
    }

    pub(super) fn restore(
        life: &LifeSim, residents: &[Resident], calendar: Calendar, entries: Vec<Receipt>,
    ) -> Result<Vec<Receipt>> {
        ensure!(entries.len() <= residents.iter().map(|r| {
            life.citizens.get(r.index).map_or(0, |c| c.schedule.len())
        }).sum::<usize>(), "too many budget offers");
        for (i, r) in entries.iter().enumerate() {
            let (date, hour) = calendar.ok_or_else(|| anyhow::anyhow!("undated budget offer"))?;
            let resident = residents.iter().find(|p| p.cid == r.id)
                .and_then(|p| life.citizens.get(p.index).filter(|c| p.matches(c)));
            ensure!(r.day == date && (0. ..24.).contains(&hour) && r.departure() - 0.25 <= hour
                && resident.is_some_and(|c| r.same_block(c, date))
                && !entries[..i].iter().any(|p| p.id == r.id && p.block == r.block),
                "invalid budget offer identity, schedule or date");
        }
        Ok(entries)
    }

    pub(super) fn install(&mut self, entries: Vec<Receipt>) {
        *self = Self { enabled: self.enabled, issued: entries, ..Self::default() };
    }
}

#[derive(Clone, Copy)]
struct Quote {
    place: PlaceId,
    venue: VenueId,
    price: u32,
}

fn quote(life: &LifeSim, net: &Network, place: PlaceId, hour: f64, balance: u32) -> Option<Quote> {
    let site = life.places.get(place)?;
    let venue = life.venues.by_building(&site.building_id)?;
    let room = life.venues.get(venue)?;
    if site.kind != PlaceKind::Restaurant || !site.is_open(hour) || !usable(life, net, place)
        || room.counter.is_some() || life.has_table_service(venue) || !life.lunch_uses_pickup(venue)
    {
        return None;
    }
    let (price, seats) = life.posted_meal(place)?;
    (seats > 0 && price > 0 && price <= balance).then_some(Quote { place, venue, price })
}

fn station(life: &LifeSim, c: &Citizen, r: Receipt) -> bool {
    let Some(block) = c.schedule.get(c.active_block) else { return false };
    c.materialized && c.active_block.checked_add(1) == Some(r.block)
        && block.place_id == r.origin && match block.place_kind {
            PlaceKind::School => at_class(life, c),
            PlaceKind::Workplace => at_work(life, c) && crate::life::household::station(
                life, c, r.origin, VenueKind::Office, SmartSlotKind::OfficeDesk,
            ).is_some(),
            _ => false,
        }
}

fn eligible(life: &LifeSim, c: &Citizen, r: Receipt, hour: f64) -> bool {
    let Some(h) = life.household(c.id) else { return false };
    let Some(shop) = c.schedule.get(r.block) else { return false };
    h.pantry == 0 && !h.carrying && h.satiety_s <= (r.departure() - hour).max(0.) * 3600. + 300.
        && life.daily_drives(c.id).is_some_and(|d| d.hunger >= HUNGER)
        && life.basket_blocker(c, *shop) == Some("basket_unaffordable")
        && c.held_prop == HeldPropKind::None && !life.resident_interrupted(c.id)
        && !life.is_boarding(c.id) && !life.cafe_active(c.id) && !life.meal_in_progress(c.id)
        && !life.lunch_pickup_active(c.id) && life.kitchen_action(c.id).is_none()
        && !life.after_exit.contains_key(&c.id) && life.pending_exit(c.id).is_none()
        && !life.cycle_report().is_some_and(|b| b.owner == c.id)
        && !(life.enable_vehicles && c.owned_car.is_some())
        && !(c.rest_hours().includes(hour) || c.rest_hours().includes(r.departure()))
        && c.cruise_speed.is_finite() && c.cruise_speed >= 0.5
        && station(life, c, r)
}

struct Plan {
    receipt: Receipt,
    index: usize,
    quote: Quote,
    epoch: Weak<()>,
    map: Weak<WalkMap>,
    session: Weak<()>,
    time: f64,
    speed: f64,
    lengths: [f64; 2],
    net_of_wages: i128,
}

fn account(life: &LifeSim, id: CitizenId) -> Option<i128> {
    Some(i128::from(life.resident_balance_cents(id)?) - i128::from(life.household(id)?.earned_cents))
}

impl Plan {
    fn cancel(&self, time: f64, reason: &str) -> Value {
        let r = self.receipt;
        json!({"event":"budget_cancel","citizen":r.id,"day":r.day,"block":r.block,
            "time":time,"place":self.quote.place,"reason":reason})
    }

    fn valid(&self, o: &Outings, life: &LifeSim, net: &Network, hour: f64, time: f64) -> bool {
        self.rejection(o, life, net, hour, time).is_none()
    }

    fn rejection(&self, o: &Outings, life: &LifeSim, net: &Network, hour: f64, time: f64) -> Option<&'static str> {
        let r = self.receipt;
        let Some(c) = life.citizens.get(self.index) else { return Some("resident_missing") };
        let date = day(hour, time).saturating_add(o.day_offset);
        let q = self.quote;
        let departure = r.departure().max(hour);
        let arrival = departure + self.lengths[0] / self.speed / 3600.;
        let finish = arrival + MEAL_SECONDS / 3600.;
        if !o.accepting || !self.session.ptr_eq(&Arc::downgrade(&o.session)) {
            return Some("session_changed");
        }
        if !Arc::ptr_eq(&o.catalog, &life.places) { return Some("catalog_changed"); }
        if !dining::current(net, &self.epoch, &self.map) { return Some("route_changed"); }
        if time < self.time || date != r.day { return Some("clock_changed"); }
        if hour >= r.deadline() { return Some("deadline_passed"); }
        if !r.same_block(c, date) || !o.residents.iter().any(|p| p.index == self.index && p.matches(c)) {
            return Some("resident_or_schedule_changed");
        }
        if o.on_social_trip(c.id) || o.leisure_departure(c.id).is_some() { return Some("other_trip"); }
        if c.cruise_speed.min(1.4) != self.speed { return Some("speed_changed"); }
        if account(life, c.id) != Some(self.net_of_wages) { return Some("wallet_changed"); }
        if !eligible(life, c, r, hour) {
            return Some(if !station(life, c, r) { "origin_unoccupied" } else { "eligibility_changed" });
        }
        let home_at = finish + self.lengths[1] / self.speed / 3600.;
        if !(home_at <= r.deadline()) { return Some("insufficient_time"); }
        if !usable(life, net, r.origin) || !usable(life, net, r.home) { return Some("route_unavailable"); }
        if life.lunch_closed(q.place)
            || !life.places.get(q.place).is_some_and(|p| p.is_open(arrival) && p.is_open(finish))
        {
            return Some("closed");
        }
        if !quote(life, net, q.place, departure, life.resident_balance_cents(c.id).unwrap_or(0))
            .is_some_and(|current| current.venue == q.venue && current.price == q.price)
        {
            return Some("quote_unavailable");
        }
        None
    }
}

// Two independently checked directions. A straight-line distance ranks
// candidates but never substitutes for a delivery-backed walking path.
struct Survey {
    plan: Plan,
    leg: usize,
    probe: Option<(sidewalk::Probe, f64)>,
}

impl Survey {
    fn advance(&mut self, life: &LifeSim, net: &Network) -> Poll<bool> {
        if let Some((probe, links)) = &mut self.probe {
            match probe.advance(net) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return Poll::Ready(false),
                Poll::Ready(Some(path)) => self.plan.lengths[self.leg] = path.meters + *links,
            }
            self.probe = None;
            self.leg += 1;
            if self.leg == 2 { return Poll::Ready(true); }
        } else {
            let r = self.plan.receipt;
            let stops = [r.origin, self.plan.quote.place, r.home];
            let link = |id| dining::link(net, life.places.get(id)?.door.pos);
            let Some((a, first)) = link(stops[self.leg]) else { return Poll::Ready(false) };
            let Some((b, last)) = link(stops[self.leg+1]) else { return Poll::Ready(false) };
            let Some(probe) = sidewalk::Probe::new(net, a, b, 600. - first - last)
                else { return Poll::Ready(false) };
            self.probe = Some((probe, first + last));
        }
        Poll::Pending
    }
}

struct Request {
    plan: Plan,
    _owner: Arc<()>,
    reply: Receiver<ChoiceResult>,
    sent: Instant,
    requested: f64,
}

enum Work { Survey(Survey), Asking(Request) }

impl Request {
    fn answer(&self, time: f64) -> Option<&'static str> {
        if time < self.requested || time - self.requested >= 60. || self.sent.elapsed() >= WAIT {
            return Some("timeout");
        }
        match self.reply.try_recv() {
            Err(TryRecvError::Empty) => None,
            Ok(ChoiceResult::Selected(0)) => Some("meal"),
            Ok(ChoiceResult::Selected(1)) => Some("home"),
            Ok(ChoiceResult::Abstained) => Some("abstain"),
            Ok(ChoiceResult::Late) => Some("timeout"),
            _ => Some("unavailable"),
        }
    }
}

impl Budget {
    fn discover(&mut self, o: &Outings, life: &LifeSim, net: &Network, hour: f64, time: f64) -> Option<Survey> {
        if time < self.next_scan || o.residents.is_empty() { return None; }
        self.next_scan = time + 0.5;
        let i = self.cursor % o.residents.len();
        self.cursor = (i + 1) % o.residents.len();
        let owner = &o.residents[i];
        let c = life.citizens.get(owner.index).filter(|c| owner.matches(c))?;
        let r = Receipt::new(c, c.active_block.checked_add(1)?, day(hour, time).saturating_add(o.day_offset))?;
        if !(2. ..=15.).contains(&((r.departure() - hour) * 60.))
            || self.issued.iter().any(|entry| entry.id == c.id && entry.day == r.day && entry.block == r.block)
            || !eligible(life, c, r, hour) || o.on_social_trip(c.id) || o.leisure_departure(c.id).is_some()
        {
            return None;
        }
        let from = life.places.get(r.origin)?.door.pos;
        let balance = life.resident_balance_cents(c.id)?;
        let mut sites = life.places.places_of_kind_in_radius(PlaceKind::Restaurant, from[0], from[1], SEARCH_RADIUS);
        sites.sort_unstable_by(|a, b| {
            let meters = |id| life.places.get(id).map_or(f64::INFINITY, |p| distance(from, p.door.pos));
            meters(*a).total_cmp(&meters(*b)).then_with(|| a.cmp(b))
        });
        let q = sites.into_iter().take(MAX_CANDIDATES)
            .find_map(|id| quote(life, net, id, r.departure(), balance))?;
        let plan = Plan {
            receipt: r, index: owner.index, quote: q, epoch: Arc::downgrade(&net.walk_delivery),
            map: Arc::downgrade(net.walk_map.as_ref()?), session: Arc::downgrade(&o.session),
            time, speed: c.cruise_speed.min(1.4), lengths: [0.; 2], net_of_wages: account(life, c.id)?,
        };
        if !plan.valid(o, life, net, hour, time) { return None; }
        self.issued.retain(|entry| entry.day == r.day);
        self.issued.push(r);
        Some(Survey { plan, leg: 0, probe: None })
    }

    fn step(&mut self, o: &Outings, life: &LifeSim, net: &Network,
            worker: &WorldMindWorker, hour: f64, time: f64, events: &mut Vec<Value>) {
        if !self.enabled || !o.accepting { self.suspend(); return; }
        // Departure always rechecks the full quote. Do not scan a dining
        // room sixty times a second throughout the wait for that block.
        self.ready.retain(|p| {
            let reason = if p.receipt.day != day(hour, time).saturating_add(o.day_offset) || time < p.time {
                "clock_changed"
            } else if !p.session.ptr_eq(&Arc::downgrade(&o.session)) {
                "session_changed"
            } else if hour >= p.receipt.departure() {
                "missed_departure"
            } else {
                return true;
            };
            events.push(p.cancel(time, reason));
            false
        });
        let Some(work) = self.pending.take() else {
            self.pending = self.discover(o, life, net, hour, time).map(Work::Survey);
            return;
        };
        let plan = match &work { Work::Survey(s) => &s.plan, Work::Asking(q) => &q.plan };
        let r = plan.receipt;
        let reason = if hour >= r.departure() {
            Some("departure_passed")
        } else {
            plan.rejection(o, life, net, hour, time)
        };
        if let Some(reason) = reason {
            events.push(plan.cancel(time, reason));
            return;
        }
        let plan = match work {
            Work::Survey(mut survey) => match survey.advance(life, net) {
                Poll::Pending => { self.pending = Some(Work::Survey(survey)); return; }
                Poll::Ready(false) => return,
                Poll::Ready(true) => survey.plan,
            },
            Work::Asking(request) => {
                let Some(choice) = request.answer(time) else {
                    self.pending = Some(Work::Asking(request));
                    return;
                };
                events.push(json!({"event":"budget_reply","time":time,"citizen":r.id,"day":r.day,
                    "block":r.block,"choice":choice,"place":request.plan.quote.place}));
                if choice == "meal" { self.ready.push(request.plan); }
                return;
            }
        };
        if let Some(reason) = plan.rejection(o, life, net, hour, time) {
            events.push(plan.cancel(time, reason));
            return;
        }
        let Some(house) = life.household(r.id) else { return };
        let Some(wallet) = life.resident_balance_cents(r.id) else { return };
        let Some(drives) = life.daily_drives(r.id) else { return };
        let from = if life.places.get(r.origin).is_some_and(|p| p.kind == PlaceKind::School) {
            "class"
        } else { "work" };
        let text = format!(
            "Leaving {from} soon. You have {wallet} cents and no food at home. The grocery basket costs {} cents. Hunger {:.0}%. Meal: pick up a sandwich at a restaurant for {} cents, walk {:.0} m there and {:.0} m home. Home: go straight home. Choose meal or home, or abstain.",
            house.basket_cents, drives.hunger * 100., plan.quote.price, plan.lengths[0], plan.lengths[1]);
        let payload = MindPromptPayload {
            citizen_id: r.id, citizen_name: String::new(), submitted_at_sim_s: time,
            urgency: Urgency::Routine, trigger: "budget_meal".into(), user_prompt: text,
            system_prompt: String::new(), choices: None,
        };
        let owner = Arc::new(());
        let Some(reply) = worker.submit_choice(payload, &OPTIONS, WAIT, Arc::downgrade(&owner)) else {
            events.push(json!({"event":"budget_cancel","time":time,"citizen":r.id,"day":r.day,
                "block":r.block,"reason":"busy"}));
            return;
        };
        events.push(json!({"event":"budget_offer","time":time,"citizen":r.id,"day":r.day,"block":r.block,
            "place":plan.quote.place,"price_cents":plan.quote.price,"balance_cents":wallet,
            "basket_cents":house.basket_cents,"out_m":plan.lengths[0],"return_m":plan.lengths[1]}));
        self.pending = Some(Work::Asking(Request { plan, _owner: owner, reply, sent: Instant::now(), requested: time }));
    }
}

struct Trip {
    receipt: Receipt,
    index: usize,
    quote: Quote,
    started: f64,
    net_of_wages: i128,
    returning: bool,
}

impl Trip {
    fn matches(&self, c: &Citizen, date: Day, hour: f64, time: f64) -> bool {
        time >= self.started && self.receipt.active(c, date, hour)
    }

    fn at_restaurant(&self, c: &Citizen) -> bool {
        matches!(c.leg, CitizenLeg::InVenue { venue_id, place_id, .. }
            if venue_id == self.quote.venue && place_id == self.quote.place)
    }

    fn completed(&self, life: &LifeSim, c: &Citizen) -> bool {
        self.at_restaurant(c)
            && life.table_meal(c.id).is_some_and(|cue| cue.paid && cue.served
                && !cue.home && !cue.unavailable && cue.done && cue.eaten == 3
                && cue.object != 0 && cue.mouthfuls == cue.total_mouthfuls && cue.mouthfuls > 0)
            && account(life, c.id) == Some(self.net_of_wages - i128::from(self.quote.price))
    }

    fn advance(&mut self, life: &mut LifeSim, net: &Network, date: Day,
               hour: f64, time: f64, events: &mut Vec<Value>) -> bool {
        let Some(o) = life.planner.as_ref().and_then(|p| p.outings.as_ref()) else { return false };
        let Some(c) = life.citizens.get(self.index) else { return false };
        if !self.matches(c, date, hour, time) || !o.residents.iter().any(|r| r.index == self.index && r.matches(c)) {
            return false;
        }
        // A restaurant opening exactly at departure is still closed at
        // the scheduler's tolerated early tick. Wait for its actual clock.
        if hour < self.receipt.departure() { return true; }
        if self.returning {
            if crate::life::household::at_home(life, c) {
                events.push(json!({"event":"budget_home","citizen":c.id,"day":date,"time":time,
                    "block":self.receipt.block,"place":c.home_place}));
                return false;
            }
            return true;
        }
        if life.resident_interrupted(c.id) || life.is_boarding(c.id) || life.lunch_pickup_active(c.id)
            || life.meal_in_progress(c.id) || c.held_prop != HeldPropKind::None
            || o.on_social_trip(c.id)
        {
            return true;
        }
        let finished = self.completed(life, c);
        let failure = if finished {
            None
        } else if self.at_restaurant(c) && life.table_meal(c.id).is_some_and(|m| m.unavailable || m.done) {
            Some("unverified_meal")
        } else if life.lunch_closed(self.quote.place)
            || !life.places.get(self.quote.place).is_some_and(|p| p.is_open(hour))
        {
            Some("closed")
        } else if self.at_restaurant(c) && life.lunch_stock(self.quote.venue) == 0
            && life.table_meal(c.id).is_none()
        {
            Some("sold_out")
        } else if time - self.started >= MEAL_SECONDS {
            Some("time_limit")
        } else {
            return true;
        };
        let Some(home) = life.places.get(c.home_place).filter(|p| p.kind == PlaceKind::Home) else {
            return false;
        };
        let (id, place, door) = (c.id, home.id, home.door.pos);
        let object = if finished { life.table_meal(id).map(|cue| cue.object) } else { None };
        self.returning = true;
        life.begin_trip_to(net, self.index, place, PlaceKind::Home, door);
        events.push(json!({"event":"budget_return","citizen":id,"day":date,"time":time,
            "block":self.receipt.block,"place":self.quote.place,"home":place,
            "price_cents":self.quote.price,"completed":finished,"object":object,"reason":failure}));
        true
    }
}

impl LifeSim {
    /// Configure before the first simulation step. Disabled by default.
    pub fn set_budget_meals(&mut self, enabled: bool) -> Result<()> {
        let o = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .ok_or_else(|| anyhow::anyhow!("missing outing cohort"))?;
        ensure!(!o.started && o.budget.trips.is_empty(), "configure budget meals before stepping");
        o.budget.enabled = enabled;
        if !enabled { o.budget.suspend(); }
        Ok(())
    }

    pub fn budget_meal_pending(&self) -> bool {
        self.planner.as_ref().and_then(|p| p.outings.as_ref())
            .is_some_and(|o| matches!(o.budget.pending, Some(Work::Asking(_))))
    }

    pub(in crate::life) fn step_budget_meals(&mut self, net: &Network, hour: f64, time: f64) {
        if !hour.is_finite() || !time.is_finite()
            || !self.planner.as_ref().and_then(|p| p.outings.as_ref()).is_some_and(|o| o.budget.enabled)
        {
            return;
        }
        let o = self.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.started = true;
        let mut budget = std::mem::take(&mut o.budget);
        let mut events = Vec::new();
        if !Arc::ptr_eq(&o.catalog, &self.places) {
            events.extend(budget.ready.iter().map(|p| p.cancel(time, "catalog_changed")));
            budget.suspend();
            budget.trips.clear();
        } else {
            let date = day(hour, time).saturating_add(o.day_offset);
            budget.trips.retain_mut(|trip| trip.advance(self, net, date, hour, time, &mut events));
            let planner = self.planner.as_ref().unwrap();
            let o = planner.outings.as_ref().unwrap();
            budget.step(o, self, net, &planner.worker, hour, time, &mut events);
        }
        let o = self.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.budget = budget;
        for event in events { o.log(event); }
    }

    /// Consume a choice once, while the actor still occupies the origin.
    /// The ordinary schedule transition owns the actual walk and block change.
    pub(in crate::life) fn budget_meal_target(
        &mut self, net: &Network, index: usize, block: usize, hour: f64, time: f64,
    ) -> Option<PlaceId> {
        let o = self.planner.as_mut()?.outings.as_mut()?;
        if !o.budget.enabled { return None; }
        let slot = o.budget.ready.iter().position(|p| p.index == index && p.receipt.block == block)?;
        let plan = o.budget.ready.remove(slot);
        let o = self.planner.as_ref()?.outings.as_ref()?;
        let reason = if !hour.is_finite() || !time.is_finite() {
            Some("invalid_clock")
        } else if o.budget.trips.iter().any(|trip| trip.index == index) {
            Some("trip_active")
        } else if !self.citizens.get(index).is_some_and(|c| plan.receipt.due(c, hour)) {
            Some("block_not_due")
        } else {
            plan.rejection(o, self, net, hour, time)
        };
        if let Some(reason) = reason {
            self.planner.as_mut()?.outings.as_mut()?.log(plan.cancel(time, reason));
            return None;
        }
        let r = plan.receipt;
        let place = plan.quote.place;
        let o = self.planner.as_mut()?.outings.as_mut()?;
        o.budget.trips.push(Trip {
            receipt: r, index, quote: plan.quote, started: time,
            net_of_wages: plan.net_of_wages, returning: false,
        });
        o.log(json!({"event":"budget_departure","citizen":r.id,"day":r.day,"time":time,
            "block":block,"place":place,"price_cents":plan.quote.price}));
        Some(place)
    }

    pub(in crate::life) fn budget_meal_goal(&self, index: usize, hour: f64, time: f64) -> Option<PlaceId> {
        let o = self.planner.as_ref()?.outings.as_ref()?;
        if !o.budget.enabled || !Arc::ptr_eq(&o.catalog, &self.places)
            || !hour.is_finite() || !time.is_finite() { return None; }
        let c = self.citizens.get(index)?;
        let date = self.resident_date(hour, time);
        let trip = o.budget.trips.iter().find(|trip| trip.index == index && trip.matches(c, date, hour, time))?;
        Some(if trip.returning { c.home_place } else { trip.quote.place })
    }

    /// A live authorization remains valid during a pickup's own seat and
    /// stock reservation. Requiring another free seat here would revoke it.
    pub(in crate::life) fn budget_meal_at(&self, c: &Citizen, place: PlaceId) -> bool {
        let Some(o) = self.planner.as_ref().and_then(|p| p.outings.as_ref()) else { return false };
        let (hour, time) = self.service_clock;
        o.budget.trips.iter().any(|trip| {
            !trip.returning && trip.quote.place == place && trip.at_restaurant(c)
                && self.citizens.get(trip.index).is_some_and(|live| std::ptr::eq(live, c))
                && self.budget_meal_goal(trip.index, hour, time) == Some(place)
                && !self.lunch_closed(place)
                && self.places.get(place).is_some_and(|p| p.kind == PlaceKind::Restaurant
                    && p.is_open(hour) && self.venues.by_building(&p.building_id) == Some(trip.quote.venue))
                && account(self, c.id) == Some(trip.net_of_wages)
                && self.resident_balance_cents(c.id).is_some_and(|v| v >= trip.quote.price)
                && self.lunch_uses_pickup(trip.quote.venue)
                && self.venues.get(trip.quote.venue).is_some_and(|v| v.counter.is_none())
        })
    }
}

#[cfg(test)]
mod tests;
