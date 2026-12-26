//! Café-specific affordances, evaluated against residents' existing schedules, relationships
//! and drives. The venue owns the physical queue, seats and counter. A resident's account
//! persists independently of whether their body is materialized.
use super::{CafeRecord, Cup, Day, READS_SIGN_M, SET_UP_H, TEND_M, Work, bound_for, in_venue};
use crate::behavior::{
    CitizenDrives, MemoryEntry, MemoryKind, PLAYER_ACTOR_ID, SmartAdvertisement, advertise_place,
    score_advertisement,
};
use crate::cafe_life;
use crate::dialogue::ExchangeTopic;
use crate::geom::P2;
use crate::interaction::{Claim, Use, fixture};
use crate::life::{
    AgeGroup, Citizen, CitizenLeg, LifeSim, Occupation, VenueStage, WalkPurpose, WealthTier,
};
use crate::network::Network;
use crate::output::{HeldPropKind, ID_NONE};
use crate::rng::Key;
use crate::social::{RelationKind, RelationshipGraph};
use crate::venues::{SlotId, SmartSlotKind, Venue, VenueId};
use eo_data::places::{PlaceIndex, PlaceKind};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MenuItem {
    Espresso,
    Cappuccino,
}
impl MenuItem {
    const ALL: [Self; 2] = [Self::Espresso, Self::Cappuccino];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Espresso => "espresso",
            Self::Cappuccino => "cappuccino",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CafeIntent {
    Consider,
    Approach,
    Enter,
    Queue,
    Order,
    Pay,
    Wait,
    Collect,
    FindSeat,
    Sit,
    Drink,
    Phone,
    Talk,
    Leave,
    Work,
    Pause,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CafeOutcome {
    Pending,
    Closed,
    Unavailable,
    InsufficientFunds,
    QueueTooLong,
    NoSeats,
    ChangedMind,
    EarlyDeparture,
    Served,
    Interrupted,
    Resumed,
    Departed,
}

/// World-space targets are in metres. A slot is a claim on the current venue only.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CafeDecision {
    pub cid: u32,
    /// Index into the current resident set. Dormant accounts use usize::MAX
    /// until their citizen has a live slot again. Ownership is always by cid.
    pub actor_index: usize,
    pub staff: bool,
    pub intent: CafeIntent,
    pub outcome: CafeOutcome,
    pub venue: VenueId,
    pub slot: Option<SlotId>,
    pub target: [f64; 3],
    pub partner: Option<u32>,
    pub item: Option<MenuItem>,
    pub balance_cents: u32,
    pub fatigue: f32,
    pub hunger: f32,
    pub social_need: f32,
    pub patience_s: f64,
    pub commitment_s: f64,
    pub interrupted: bool,
    pub revision: u64,
    pub age_s: f64,
    pub age_years: f32,
}

/// Resident and venue pairs in the last scan of open local cafés. A person
/// near several rooms can evaluate several offers in the same second.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CafeCandidates {
    pub venues: usize,
    pub nearby_adults: usize,
    pub occupied: usize,
    pub cooling_down: usize,
    pub evaluated: usize,
    pub scheduled: usize,
    pub passing: usize,
    pub declined: usize,
    pub capacity_limited: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CafeDiagnostics {
    pub candidates: CafeCandidates,
    pub considered: u64,
    pub visits: u64,
    pub orders: u64,
    pub payments: u64,
    /// Staff finished a drink, whether or not its owner has arrived.
    pub served: u64,
    /// The owner finished the physical transfer from the counter.
    pub collected: u64,
    /// A paid guest left before preparation finished or left a ready cup.
    pub abandoned_before_ready: u64,
    pub abandoned_ready: u64,
    pub interruptions: u64,
    pub resumed: u64,
    pub departures: u64,
    pub early_departures: u64,
    pub closed: u64,
    pub unavailable: u64,
    pub insufficient_funds: u64,
    pub long_queues: u64,
    pub no_seats: u64,
    pub changed_minds: u64,
    pub conversations: u64,
    pub active: usize,
}

// Keep the quote stable from the till through payment. Stock and money are rechecked
// together by the staff member who completes the order.
#[derive(Clone, Copy, Debug)]
struct Quote {
    item: MenuItem,
    cents: u32,
}

struct Stock {
    opening_worker: Option<u32>,
    counts: [u32; 2],
    reserve: [u32; 2],
    sales: [u32; 2],
    dirty: u32,
}
impl Default for Stock {
    fn default() -> Self {
        Self {
            opening_worker: None,
            counts: [80, 48],
            reserve: [80, 48],
            sales: [0; 2],
            dirty: 0,
        }
    }
}
impl Stock {
    // The scarcity surcharge begins below fifteen servings. Refill only
    // the shortage from the back counter, never create a new serving.
    const REORDER_AT: u32 = 15;

    fn needs_stock(&self) -> bool {
        self.counts
            .iter()
            .zip(self.reserve)
            .any(|(&count, held)| count < Self::REORDER_AT && held > 0)
    }

    fn upkeep(&self) -> Option<Work> {
        if self.needs_stock() && (self.dirty == 0 || self.counts.contains(&0)) {
            Some(Work::Stock)
        } else {
            (self.dirty > 0).then_some(Work::Wipe)
        }
    }

    fn replenish(&mut self) {
        for (count, held) in self.counts.iter_mut().zip(&mut self.reserve) {
            let transfer = Self::REORDER_AT.saturating_sub(*count).min(*held);
            *held -= transfer;
            *count += transfer;
        }
    }

    fn price(&self, item: MenuItem) -> u32 {
        let i = item as usize;
        let base = [300, 450][i];
        let scarcity = Self::REORDER_AT.saturating_sub(self.counts[i]) * 5;
        base + scarcity + self.sales[i].min(10) * 5
    }
    fn take(&mut self, quote: Quote, balance: &mut u32) -> Result<(), CafeOutcome> {
        let i = quote.item as usize;
        if self.counts[i] == 0 {
            return Err(CafeOutcome::Unavailable);
        }
        if *balance < quote.cents {
            return Err(CafeOutcome::InsufficientFunds);
        }
        self.counts[i] -= 1;
        self.sales[i] = self.sales[i].saturating_add(1);
        *balance -= quote.cents;
        Ok(())
    }
}

impl super::Counter {
    /// A completed upkeep task leaves the worker at its station with no
    /// work remaining. A new shift starts with a full opening wipe.
    pub(crate) fn attending(&self) -> bool {
        self.work.idle() && self.left == 0.0
    }
}

struct Account {
    decision: CafeDecision,
    active: bool,
    // An employee commuting or walking out is not a customer, but only
    // the current holder of the register is reported as active staff.
    duty: bool,
    checked_at: f64,
    reconsider_at: f64,
    available_at: f64,
    waiting_since: f64,
    blocked_door_s: f64,
    quote: Option<Quote>,
    choice_attempted: bool,
    menu_choice: Option<(MenuOffer, MenuItem)>,
    paid: bool,
    // The standard one-prop feed shows the bag while the two-hand mode
    // is off. Retain the drink already removed from the pickup surface.
    suspended_pickup: Option<MenuItem>,
    terminal_s: f64,
    pause: Option<(CafeIntent, f64)>,
    preference: f32,
    last_visit: Option<VenueId>,
    sips_left: u8,
    next_sip: f64,
    sip_started: Option<f64>,
    observed_needs: Option<CitizenDrives>,
    carried: HeldPropKind,
    talk_at: f64,
    phone_until: f64,
}

impl Account {
    fn new(c: &Citizen, idx: usize, seed: u32, time: f64) -> Self {
        let draw = |key: &str| {
            Key::new()
                .int(seed as u64)
                .str("-venue-")
                .int(c.id as u64)
                .sep()
                .str(key)
                .draw() as f32
        };
        let budget = match c.profile.wealth {
            WealthTier::Affluent => 6_500,
            WealthTier::MiddleClass => 2_500,
            WealthTier::WorkingClass => 1_300,
            WealthTier::StudentBudget => 700,
        };
        let age_years = match (c.profile.age_group, c.profile.occupation) {
            (AgeGroup::Child, _) => 7.0 + 9.0 * draw("age"),
            (_, Occupation::Student) => 18.0 + 8.0 * draw("age"),
            (_, Occupation::Retiree) => 65.0 + 18.0 * draw("age"),
            _ => 21.0 + 42.0 * draw("age"),
        };
        let balance = if c.profile.is_unhoused { 200 } else { budget };
        let decision = CafeDecision {
            cid: c.id,
            actor_index: idx,
            staff: false,
            intent: CafeIntent::Consider,
            outcome: CafeOutcome::Pending,
            venue: ID_NONE,
            slot: None,
            target: [c.pos[0], 0.0, c.pos[1]],
            partner: None,
            item: None,
            balance_cents: (balance as f32 * (0.25 + draw("wallet"))) as u32,
            fatigue: draw("fatigue"),
            hunger: draw("hunger"),
            social_need: draw("company"),
            patience_s: 35.0 + 125.0 * f64::from(c.personality.patience),
            commitment_s: 86_400.0,
            interrupted: false,
            revision: 0,
            age_s: 0.0,
            age_years,
        };
        Self {
            decision,
            active: false,
            duty: false,
            checked_at: time,
            reconsider_at: time,
            available_at: time + f64::from(draw("attention")) * 24.0,
            waiting_since: time,
            blocked_door_s: 0.0,
            quote: None,
            choice_attempted: false,
            menu_choice: None,
            paid: false,
            suspended_pickup: None,
            terminal_s: 0.,
            pause: None,
            preference: draw("milk"),
            last_visit: None,
            sips_left: 0,
            next_sip: time,
            sip_started: None,
            observed_needs: None,
            carried: HeldPropKind::None,
            talk_at: time,
            phone_until: time,
        }
    }

    fn checking_phone(&mut self, now: f64, eligible: bool, patience: f32) -> bool {
        if self.decision.intent == CafeIntent::Phone {
            return now < self.phone_until;
        }
        if !eligible {
            return false;
        }
        self.phone_until = now + 10.0 + 16.0 * f64::from(patience);
        true
    }

    fn change(&mut self, intent: CafeIntent, outcome: CafeOutcome) {
        let d = &mut self.decision;
        if d.intent != intent || d.outcome != outcome {
            d.intent = intent;
            d.outcome = outcome;
            d.revision += 1;
            d.age_s = 0.0;
        }
    }

    fn update_needs(&mut self, c: &Citizen, drives: Option<CitizenDrives>, hour: f64, time: f64) {
        let elapsed = (time - self.checked_at).max(0.0);
        self.checked_at = time;
        let d = &mut self.decision;
        d.commitment_s = commitment(c, hour);
        let dt = elapsed as f32;
        let resting = matches!(
            c.leg,
            CitizenLeg::InVenue {
                stage: VenueStage::CafeSeated | VenueStage::HomeRest,
                ..
            }
        );
        d.fatigue = (d.fatigue + dt * if resting { -0.00012 } else { 0.000035 }).clamp(0.0, 1.0);
        d.hunger = (d.hunger + dt * 0.000075).min(1.0);
        d.social_need = (d.social_need + dt * 0.00009).min(1.0);
        if let Some(current) = drives {
            // Integrate changes from the city-wide behavior model without erasing the effects
            // of a drink or conversation between successive observations.
            let prior = self.observed_needs.replace(current).unwrap_or_default();
            d.fatigue = (d.fatigue + prior.energy - current.energy).clamp(0.0, 1.0);
            d.hunger = (d.hunger + current.hunger - prior.hunger).clamp(0.0, 1.0);
        }
    }

    fn begin(&mut self, idx: usize, venue: &Venue, staff: bool, time: f64, carried: HeldPropKind) {
        self.active = true;
        self.decision.actor_index = idx;
        self.decision.venue = venue.id;
        self.duty = staff;
        self.decision.staff = staff;
        self.decision.slot = None;
        self.decision.target = venue.door_center;
        self.decision.partner = None;
        self.decision.item = None;
        self.decision.interrupted = false;
        self.pause = None;
        self.quote = None;
        self.choice_attempted = false;
        self.menu_choice = None;
        self.paid = false;
        self.suspended_pickup = None;
        self.terminal_s = 0.;
        // A takeaway can still occupy the other hand at the next stop.
        if carried != HeldPropKind::CoffeeCup || !self.has_bag() {
            self.carried = carried;
        }
        self.waiting_since = time;
        self.blocked_door_s = 0.0;
        self.sips_left = 0;
        self.sip_started = None;
        self.phone_until = time;
        self.talk_at = time;
        self.change(
            if staff {
                CafeIntent::Work
            } else {
                CafeIntent::Approach
            },
            CafeOutcome::Pending,
        );
    }

    fn has_bag(&self) -> bool {
        matches!(self.carried, HeldPropKind::Briefcase | HeldPropKind::GroceryBag)
    }

    /// Return a travelling bag only when the other hand still carries the
    /// takeaway. A seated guest's supported items belong to the active visit.
    fn release_takeaway_bag(&mut self, c: &mut Citizen) {
        if !self.active && self.has_bag() {
            if c.held_prop == HeldPropKind::CoffeeCup {
                c.held_prop = self.carried;
            }
            self.carried = HeldPropKind::None;
        }
    }

    fn finish(&mut self, time: f64) {
        self.active = false;
        self.menu_choice = None;
        self.pause = None;
        self.decision.interrupted = false;
        self.decision.slot = None;
        self.decision.partner = None;
        self.available_at = time + if self.paid { 1_500.0 } else { 360.0 };
        self.sip_started = None;
        self.change(CafeIntent::Leave, CafeOutcome::Departed);
    }
}

/// Seconds to the next block, including overnight rotation.
fn commitment(c: &Citizen, hour: f64) -> f64 {
    c.schedule
        .iter()
        .map(|b| (b.start_hour - hour).rem_euclid(24.0) * 3600.0)
        .filter(|s| *s > 0.01)
        .fold(86_400.0, f64::min)
}

/// A speculative line may warm the speech cache. Only a committed decision
/// carries a revision and may enter the conversation.
#[derive(Debug)]
pub(crate) struct SpeechOpportunity {
    pub speaker: u32,
    pub listener: u32,
    pub topic: ExchangeTopic,
    pub item: Option<MenuItem>,
    pub revision: Option<u64>,
}

#[derive(Default)]
pub(crate) struct Decisions {
    enabled: bool,
    accounts: BTreeMap<u32, Account>,
    // Offscreen memories and balances stay addressable by stable id without
    // lengthening every attention scan, shift, service and controller step.
    dormant: BTreeMap<u32, Account>,
    attention: BTreeMap<u32, f64>,
    stock: BTreeMap<VenueId, Stock>,
    diagnostics: CafeDiagnostics,
    pub(crate) model_orders: u64,
    time: f64,
    hour: f64,
    next_scan: f64,
    exchanges: Vec<SpeechOpportunity>,
}

impl Decisions {
    /// A counter pair is a visit-local reservation. Release both ends, but
    /// preserve unrelated service contacts and the long-term social graph.
    pub(crate) fn forget_guest(&mut self, counter: &mut super::Counter, id: u32) {
        if let Some(other) = counter.friend_of(id) {
            for (actor, partner) in [(id, other), (other, id)] {
                if let Some(a) = self.accounts.get_mut(&actor)
                    && a.decision.partner == Some(partner)
                {
                    a.decision.partner = None;
                    a.decision.revision += 1;
                }
            }
        }
        // A committed sale stays on the account. Count an abandoned
        // drink once, while this counter still holds the guest's ticket.
        if self.enabled && id != ID_NONE && self.accounts.get(&id).is_some_and(|a| a.paid) {
            if counter.ordered.iter().chain(&counter.making).any(|cup| cup.guest == id) {
                self.diagnostics.abandoned_before_ready += 1;
            } else if counter.is_ready(id) {
                self.diagnostics.abandoned_ready += 1;
            }
        }
        counter.forget(id);
    }

    // The director can be switched off just before a streaming pass. Its
    // active visits still own their slots until sync_cafe_mode settles them.
    pub(crate) fn has_active_visit(&self, id: u32) -> bool {
        self.accounts.get(&id).is_some_and(|a| a.active)
    }

    pub(crate) fn archive_resident(&mut self, id: u32) {
        if let Some(mut account) = self.accounts.remove(&id) {
            debug_assert!(!account.active);
            account.decision.actor_index = usize::MAX;
            self.dormant.insert(id, account);
        }
    }

    pub(crate) fn restore_resident(&mut self, c: &mut Citizen, index: usize, enabled: bool) {
        if let Some(mut account) = self.dormant.remove(&c.id) {
            account.decision.actor_index = index;
            if !enabled {
                account.release_takeaway_bag(c);
            }
            self.accounts.insert(c.id, account);
        }
    }

    fn account(&mut self, c: &Citizen, idx: usize, seed: u32) -> &mut Account {
        let time = self.time;
        self.accounts
            .entry(c.id)
            .or_insert_with(|| Account::new(c, idx, seed, time))
    }

    fn exchange(&mut self, speaker: u32, listener: u32, topic: ExchangeTopic) {
        let Some(a) = self.accounts.get(&speaker) else {
            return;
        };
        self.exchanges.push(SpeechOpportunity {
            speaker,
            listener,
            topic,
            item: a.decision.item,
            revision: Some(a.decision.revision),
        });
    }

    fn anticipate(&mut self, speaker: u32, listener: u32, topic: ExchangeTopic, item: MenuItem) {
        self.exchanges.push(SpeechOpportunity {
            speaker,
            listener,
            topic,
            item: Some(item),
            revision: None,
        });
    }
}

impl LifeSim {
    /// Mount or release autonomous state once when the live switch changes.
    /// The venue remains authoritative for bodies, recipes, queues and seat claims.
    pub(crate) fn sync_cafe_mode(&mut self, time: f64) {
        if self.enable_cafe_life == self.cafe_decisions.enabled {
            return;
        }
        let book = &mut self.cafe_decisions;
        book.enabled = self.enable_cafe_life;
        book.time = time;
        book.next_scan = time;
        if !book.enabled {
            for a in book.accounts.values_mut().filter(|a| !a.active && a.has_bag()) {
                if let Some(c) = self.citizens.get_mut(a.decision.actor_index)
                    .filter(|c| c.id == a.decision.cid)
                {
                    a.release_takeaway_bag(c);
                }
            }
            for a in book.accounts.values_mut().filter(|a| a.active) {
                self.dialogue.interrupt_exchange(a.decision.cid, time);
                self.interactions.cancel(a.decision.cid);
                if let Some(c) = self
                    .citizens
                    .get_mut(a.decision.actor_index)
                    .filter(|c| c.id == a.decision.cid)
                {
                    if in_venue(c, a.decision.venue) {
                        c.last_social = Default::default();
                    }
                    if a.paid && c.held_prop == HeldPropKind::CoffeeCup
                        && matches!(c.leg, CitizenLeg::InVenue {
                            venue_id, stage: VenueStage::CafePickup, ..
                        } if venue_id == a.decision.venue)
                    {
                        a.suspended_pickup = a.decision.item;
                    }
                    if a.has_bag() {
                        c.held_prop = a.carried;
                        a.carried = HeldPropKind::None;
                    }
                }
                a.finish(time);
            }
            book.exchanges.clear();
            book.attention.clear();
            for v in self.venues.all() {
                self.interactions.remove_venue(v.id);
            }
            return;
        }
        // A streamed café may already have people at the till, at a table, or
        // carrying a drink. Adopt those claims without charging for existing cups.
        for v in self.venues.all().iter().filter(|v| {
            v.counter
                .as_ref()
                .is_some_and(|counter| counter.barista != ID_NONE || !counter.ready.is_empty())
        }) {
            self.interactions.sync_venue(v);
            book.stock.entry(v.id).or_default();
        }
        for (idx, c) in self.citizens.iter_mut().enumerate() {
            let CitizenLeg::InVenue {
                venue_id,
                stage,
                slot_id,
                ..
            } = c.leg
            else {
                continue;
            };
            let Some(v) = self.venues.get(venue_id) else {
                continue;
            };
            let Some(counter) = v.counter.as_ref() else {
                continue;
            };
            let staff = c.id == counter.barista;
            if staff && !c.schedule.iter().any(|b| b.is_cashier_shift) {
                book.stock.entry(v.id).or_default().opening_worker = Some(c.id);
            }
            let a = book.account(c, idx, self.seed);
            let received = a.suspended_pickup.filter(|_| {
                !staff && stage == VenueStage::CafePickup && a.decision.venue == v.id
            });
            a.begin(idx, v, staff, time, c.held_prop);
            a.decision.slot = slot_id;
            let cup = counter
                .ordered
                .iter()
                .chain(&counter.making)
                .chain(&counter.ready)
                .find(|cup| cup.guest == c.id);
            if let Some(cup) = cup {
                a.paid = true;
                a.decision.item = Some(if cup.milk {
                    MenuItem::Cappuccino
                } else {
                    MenuItem::Espresso
                });
            } else if let Some(item) = received {
                // This is the same sale. Resume with the original cup in
                // hand, without putting a second copy on the counter.
                a.paid = true;
                a.decision.item = Some(item);
                a.change(CafeIntent::Collect, CafeOutcome::Served);
                c.held_prop = HeldPropKind::CoffeeCup;
            }
            if matches!(
                stage,
                VenueStage::CafeSeated | VenueStage::CafeSitDown | VenueStage::CafeStandUp
            ) {
                a.paid = true;
                a.sips_left = 4;
                a.next_sip = time + 6.0;
                a.change(CafeIntent::Sit, CafeOutcome::Served);
            }
        }
    }

    /// The visit owns the original bag while the working hand changes.
    /// A takeaway keeps both items until the resident reaches their next stop.
    pub(crate) fn cafe_bag(&self, c: &Citizen) -> Option<HeldPropKind> {
        let a = self.cafe_decisions.accounts.get(&c.id)?;
        (self.enable_cafe_life && a.has_bag()
            && (a.active || c.held_prop == a.carried || c.held_prop == HeldPropKind::CoffeeCup))
            .then_some(a.carried)
    }

    pub(crate) fn finish_bag_trip(&mut self, cid: u32) {
        if let Some(a) = self.cafe_decisions.accounts.get_mut(&cid)
            && !a.active && a.has_bag()
        {
            a.carried = HeldPropKind::None;
        }
    }

    pub fn cafe_active(&self, cid: u32) -> bool {
        self.enable_cafe_life && self.cafe_decisions.has_active_visit(cid)
    }
    pub fn cafe_decision(&self, cid: u32) -> Option<&CafeDecision> {
        let book = &self.cafe_decisions;
        book.accounts
            .get(&cid)
            .or_else(|| book.dormant.get(&cid))
            .map(|a| &a.decision)
    }
    pub fn active_cafe_decisions(&self) -> impl Iterator<Item = &CafeDecision> {
        self.cafe_decisions
            .accounts
            .values()
            .filter(|a| a.active && self.enable_cafe_life)
            .map(|a| &a.decision)
    }
    pub fn cafe_diagnostics(&self) -> CafeDiagnostics {
        let mut out = self.cafe_decisions.diagnostics.clone();
        out.active = self.active_cafe_decisions().count();
        out
    }

    pub fn set_cafe_stock(&mut self, vid: VenueId, item: MenuItem, count: u32) -> bool {
        if self.venues.get(vid).is_none_or(|v| v.counter.is_none()) {
            return false;
        }
        // An explicit inventory edit is authoritative for this item. In
        // particular a sold-out menu must stay sold out until supplied again.
        let stock = self.cafe_decisions.stock.entry(vid).or_default();
        stock.counts[item as usize] = count;
        stock.reserve[item as usize] = 0;
        true
    }

    pub fn set_cafe_balance(&mut self, cid: u32, cents: u32) -> bool {
        let Some(idx) = self.citizens.iter().position(|c| c.id == cid) else {
            if let Some(account) = self.cafe_decisions.dormant.get_mut(&cid) {
                account.decision.balance_cents = cents;
                return true;
            }
            let Some(c) = self.dormant_citizen(cid) else {
                return false;
            };
            let mut account = Account::new(c, usize::MAX, self.seed, self.cafe_decisions.time);
            account.decision.balance_cents = cents;
            self.cafe_decisions.dormant.insert(cid, account);
            return true;
        };
        self.cafe_decisions
            .account(&self.citizens[idx], idx, self.seed)
            .decision
            .balance_cents = cents;
        true
    }

    /// The local model may suggest a stop. Validate that suggestion against the live
    /// room and schedule at submission and again when its asynchronous reply arrives.
    pub(crate) fn permits_planned_stop(
        &self,
        c: &Citizen,
        place: u32,
        hour: f64,
        time: f64,
    ) -> bool {
        if !self.enable_cafe_life {
            return true;
        }
        let Some(p) = self.places.get(place) else {
            return false;
        };
        if p.kind != PlaceKind::Cafe {
            return true;
        }
        let Some(v) = self.fitted_cafe(place) else {
            // No walk-in interior: keep the usual sidewalk detour.
            return true;
        };
        let (Some(day), Some(counter)) = (v.cafe.as_ref(), v.counter.as_ref()) else {
            return true;
        };
        if !day.open_at(hour)
            || !p.is_open(hour)
            || counter.day != Day::Open
            || c.id == counter.barista
            || on_shift(c, place, hour)
            || c.profile.age_group != AgeGroup::Adult
            || c.profile.is_unhoused
        {
            return false;
        }
        let account = self.cafe_decisions.accounts.get(&c.id);
        if account.is_some_and(|a| a.active || time < a.available_at) {
            return false;
        }
        let balance = account.map_or_else(
            || Account::new(c, 0, self.seed, time).decision.balance_cents,
            |a| a.decision.balance_cents,
        );
        let Some(stock) = self.cafe_decisions.stock.get(&v.id) else {
            return false;
        };
        let can_buy = MenuItem::ALL
            .into_iter()
            .any(|i| stock.counts[i as usize] != 0 && stock.price(i) <= balance);
        let duration = distance(c.pos, door(v)) / c.cruise_speed.max(0.5);
        let waiting = demand(v);
        let spare = commitment(c, hour)
            - (duration * 2.0 + waiting + Work::Order.seconds() + Work::Brew.seconds());
        can_buy && spare > 0.0 && waiting < 35.0 + 125.0 * f64::from(c.personality.patience)
    }

    /// An explicit visitor trip overrides the employee's regular schedule.
    /// Enrol it before the first scan can mistake it for a work commute.
    pub(crate) fn dispatch_cafe_guest(&mut self, idx: usize, place: u32) {
        let c = &self.citizens[idx];
        if self.cafe_active(c.id)
            || !c
                .schedule
                .iter()
                .any(|b| b.is_cashier_shift && b.place_id == place)
        {
            return;
        }
        let Some(vid) = self.fitted_cafe(place).map(|v| v.id) else {
            return;
        };
        let v = self.venues.get(vid).unwrap();
        let time = self.cafe_decisions.time;
        let a = self.cafe_decisions.account(c, idx, self.seed);
        a.begin(idx, v, false, time, c.held_prop);
        a.reconsider_at = time + 10.0;
        self.cafe_decisions.diagnostics.visits += 1;
        self.find_companion(vid, c.id);
    }

    pub(crate) fn arrive_at_cafe(&mut self, idx: usize, venue: VenueId) {
        let Some(v) = self.venues.get(venue) else {
            return;
        };
        let Some(counter) = &v.counter else { return };
        let c = &self.citizens[idx];
        let time = self.cafe_decisions.time;
        let hour = self.cafe_decisions.hour;
        let a = self.cafe_decisions.account(c, idx, self.seed);
        if !a.active {
            a.begin(idx, v, c.id == counter.barista, time, c.held_prop);
            a.duty |= cafe_place(&self.places, v).is_some_and(|place| on_shift(c, place, hour));
        }
        a.change(CafeIntent::Enter, CafeOutcome::Pending);
    }

    /// A model may pick a place, never a mesh position, queue slot, payment or drink.
    /// The caller has already verified the actual walking route and original destination.
    pub(crate) fn begin_planned_stop(
        &mut self,
        idx: usize,
        place: u32,
        destination: u32,
        hour: f64,
        time: f64,
    ) -> bool {
        let c = &self.citizens[idx];
        if !self.permits_planned_stop(c, place, hour, time) {
            return false;
        }
        let Some(v) = self.fitted_cafe(place) else {
            return false;
        };
        let vid = v.id;
        let Some(v) = self.venues.get(vid) else {
            return false;
        };
        let Some(back) = self.places.get(destination) else {
            return false;
        };
        let id = c.id;
        let a = self.cafe_decisions.account(c, idx, self.seed);
        a.update_needs(c, self.behavior.drives_of(c.id), hour, time);
        a.begin(idx, v, false, time, c.held_prop);
        a.reconsider_at = time + 12.0;
        self.after_exit
            .insert(id, (back.id, back.kind, back.door.pos));
        self.cafe_decisions.diagnostics.visits += 1;
        self.find_companion(vid, id);
        true
    }

    /// Pause a safe, materialized activity in place. Leave the route, dwell
    /// timer and carried item intact. Drivers and people in a crossing cannot
    /// safely stop to talk.
    pub fn interrupt_resident(&mut self, cid: u32) -> bool {
        if !self.enable_cafe_life {
            return false;
        }
        let Some(c) = self.citizens.iter().find(|c| c.id == cid) else {
            return false;
        };
        if !c.can_receive_wave() || c.must_keep_moving()
            || self.is_boarding(cid)
        {
            return false;
        }
        if self.cafe_active(cid) {
            return self.interrupt_cafe(cid);
        }
        if self.cafe_decisions.attention.contains_key(&cid) {
            return false;
        }
        let until = self.last_time + 1.0 + 2.5 * f64::from(c.personality.sociability);
        self.cafe_decisions.attention.insert(cid, until);
        self.interactions.interrupt(cid);
        self.interrupt_cafe_dialogue(cid, self.last_time);
        self.cafe_decisions.diagnostics.interruptions += 1;
        true
    }

    pub fn resident_interrupted(&self, cid: u32) -> bool {
        self.cafe_decisions.attention.contains_key(&cid)
            || self.cafe_decision(cid).is_some_and(|d| d.interrupted)
    }

    pub(crate) fn release_attention(&mut self, time: f64) {
        if self.cafe_decisions.attention.is_empty() {
            return;
        }
        self.cafe_decisions.attention.retain(|&cid, until| {
            if time < *until {
                return true;
            }
            self.interactions.resume(cid);
            self.cafe_decisions.diagnostics.resumed += 1;
            false
        });
    }

    pub(crate) fn terminal_weight(&self, cid: u32) -> f32 {
        let Some(a) = self.cafe_decisions.accounts.get(&cid) else { return 0. };
        let t = match a.decision.intent {
            CafeIntent::Order => a.terminal_s / TERMINAL_REACH_S,
            CafeIntent::Pay => 1. - a.decision.age_s / TERMINAL_REACH_S,
            _ => return 0.,
        };
        let t = t.clamp(0., 1.) as f32;
        t * t * (3. - 2. * t)
    }

    pub fn interrupt_cafe(&mut self, cid: u32) -> bool {
        if !self.enable_cafe_life {
            return false;
        }
        let now = self.cafe_decisions.time;
        let Some(a) = self.cafe_decisions.accounts.get_mut(&cid) else {
            return false;
        };
        if !a.active || a.pause.is_some() || a.decision.intent == CafeIntent::Leave {
            return false;
        }
        let Some(c) = self
            .citizens
            .get(a.decision.actor_index)
            .filter(|c| c.id == cid)
        else {
            return false;
        };
        if !c.can_receive_wave() || c.must_keep_moving() {
            return false;
        }
        let pause = 1.0 + 2.5 * f64::from(c.personality.sociability);
        // A suspended gesture cannot authorize a transaction. A settled
        // charge has already consumed its quote and remains final.
        a.terminal_s = 0.;
        a.pause = Some((a.decision.intent, now + pause));
        a.decision.interrupted = true;
        a.change(CafeIntent::Pause, CafeOutcome::Interrupted);
        self.cafe_decisions.diagnostics.interruptions += 1;
        self.interactions.interrupt(cid);
        self.interrupt_cafe_dialogue(cid, now);
        true
    }

    pub(crate) fn pause_for_player(&mut self, idx: usize, now: f64, dt: f64) -> bool {
        let gaze = self
            .observer_gaze(self.citizens[idx].id)
            .or(self.player_pos);
        let c = &mut self.citizens[idx];
        let can_pause = c.can_receive_wave() && !c.must_keep_moving();
        if !can_pause && self.cafe_decisions.attention.remove(&c.id).is_some() {
            self.interactions.resume(c.id);
            self.cafe_decisions.diagnostics.resumed += 1;
        }
        if self.cafe_decisions.attention.contains_key(&c.id) {
            c.speed = 0.;
            if let Some(point) = gaze {
                c.last_social.look_at_world = point;
                c.last_social.look_at_weight = 1.;
            }
            return true;
        }
        let Some(a) = self.cafe_decisions.accounts.get_mut(&c.id) else {
            return false;
        };
        let Some((intent, until)) = a.pause else {
            return false;
        };
        if !can_pause || now >= until {
            a.pause = None;
            a.decision.interrupted = false;
            a.change(intent, CafeOutcome::Resumed);
            self.cafe_decisions.diagnostics.resumed += 1;
            self.interactions.resume(c.id);
            return false;
        }
        c.speed = 0.0;
        if let Some(t) = &mut a.sip_started {
            *t += dt;
        }
        if let Some(point) = gaze {
            c.last_social.look_at_world = point;
            c.last_social.look_at_weight = 1.0;
        }
        true
    }
}

// The simulation owns the stroke and contact hold. The pose layer drives
// individual joints and never has to acknowledge a frame to complete a sale.
const TERMINAL_REACH_S: f64 = 0.40;
const TERMINAL_CONTACT_S: f64 = TERMINAL_REACH_S + 0.38;

fn distance(a: P2, b: P2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn door(v: &Venue) -> P2 {
    [v.door_center[0], v.door_center[2]]
}

/// Attach a fitted interior to its actual ground-floor tenant. A building can
/// also contain apartments, offices and other shops with their own doors.
pub(crate) fn cafe_place(places: &PlaceIndex, v: &Venue) -> Option<u32> {
    places
        .by_building(&v.building_id)
        .iter()
        .filter_map(|&id| places.get(id))
        .filter(|p| p.kind == PlaceKind::Cafe)
        .min_by(|a, b| {
            distance(a.door.pos, door(v))
                .total_cmp(&distance(b.door.pos, door(v)))
                .then(a.id.cmp(&b.id))
        })
        .map(|p| p.id)
}

impl LifeSim {
    /// Only the matched tenant can enter the fitted room. Other tenants keep
    /// their own door and portal even when the building is already streamed.
    pub(crate) fn fitted_cafe(&self, place: u32) -> Option<&Venue> {
        if !self.enable_cafe_life {
            return None;
        }
        let p = self.places.get(place)?;
        if p.kind != PlaceKind::Cafe {
            return None;
        }
        let v = self.venues.get(self.venues.by_building(&p.building_id)?)?;
        (v.counter.is_some() && cafe_place(&self.places, v) == Some(place)).then_some(v)
    }
}

fn friend(graph: &RelationshipGraph, a: u32, b: u32) -> bool {
    graph.get(a, b).is_some_and(|e| {
        matches!(
            e.kind,
            RelationKind::Friend
                | RelationKind::Family
                | RelationKind::Coworker
                | RelationKind::Neighbor
        ) && e.effective_affinity() >= 0.48
    })
}

/// A waiting mark next to the collection point must stay clear for the
/// customer taking a cup. Use the interior walker’s occupied-waypoint
/// clearance and leave one usable mark for a paid guest at the till.
pub(super) fn reserve_waiting_spot(v: &mut Venue, id: u32, overflow: bool) -> Option<SlotId> {
    let mut spots = v.slots.iter().filter(|s| {
        s.kind == SmartSlotKind::CafePickup
            && s.group == 1
            && s.is_free()
            && !v.slots.iter().any(|other| {
                let blocked = match other.kind {
                    SmartSlotKind::CafePickup => other.group == 0 || !other.is_free(),
                    SmartSlotKind::CafeSeat => !other.is_free(),
                    _ => false,
                };
                blocked && cafe_life::overlaps_service_mark(s, other)
            })
    });
    let spot = spots.next()?.id;
    if overflow && spots.next().is_none() {
        return None;
    }
    v.slots[spot as usize].occupant = id;
    Some(spot)
}

fn demand(venue: &Venue) -> f64 {
    demand_ahead(venue, None)
}

fn demand_ahead(venue: &Venue, guest: Option<u32>) -> f64 {
    let line = venue.checkout_lanes.first().map_or(0, |l| {
        let ahead = guest
            .and_then(|id| l.queue.iter().position(|m| m.citizen_id == id))
            .unwrap_or(l.queue.len());
        if guest == Some(l.active_shopper_id) {
            0
        } else {
            ahead + usize::from(l.active_shopper_id != ID_NONE)
        }
    });
    let counter = venue.counter.as_ref().unwrap();
    line as f64 * Work::Order.seconds()
        + (counter.ordered.len() + usize::from(counter.making.is_some())) as f64
            * Work::Brew.seconds()
}

fn visit_value(
    c: &Citizen,
    a: &Account,
    v: Option<&Venue>,
    ad: &SmartAdvertisement,
    day: &CafeRecord,
    hour: f64,
    social: bool,
    rain: f32,
) -> f64 {
    let d = &a.decision;
    let distance = distance(c.pos, v.map_or(ad.pos, door));
    let walk = distance / c.cruise_speed.max(0.5);
    let wait = v.map_or(0.0, demand);
    let company = if social { 0.42 } else { 0.0 };
    let expected = day.busy[hour.rem_euclid(24.0) as usize];
    let urgency = (walk * 2.0 + wait + 90.0) / d.commitment_s.max(1.0);
    let money = (f64::from(d.balance_cents) / 500.0).min(1.0);
    let familiar = ad.place_id == Some(c.favorite_cafe)
        || v.is_some_and(|v| a.last_visit == Some(v.id));
    let drives = CitizenDrives {
        energy: 1.0 - d.fatigue,
        hunger: d.hunger,
        rain_discomfort: rain.max(a.observed_needs.map_or(0.0, |d| d.rain_discomfort)),
        schedule_pressure: urgency.min(1.0) as f32,
        ..a.observed_needs.unwrap_or_default()
    };
    let motive = score_advertisement(ad, &drives, distance)
        + 0.29 * d.social_need * c.personality.sociability
        + if familiar { 0.15 } else { 0.0 };
    f64::from(motive) + company + 0.09 * money
        - 0.56
        - 0.12 * expected
        - wait / (2.5 * d.patience_s)
        - urgency * f64::from(c.personality.punctuality)
}

/// The resident's own shift block is the authority. A staff member can
/// already be out on the road when the room streams in.
fn on_shift(c: &Citizen, place: u32, hour: f64) -> bool {
    c.schedule
        .get(crate::life::active_schedule_block(&c.schedule, hour))
        .is_some_and(|b| b.place_id == place && b.is_cashier_shift)
}

fn heading_to_shift(c: &Citizen, place: u32) -> bool {
    match c.leg {
        CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(id),
            ..
        } => id == place,
        CitizenLeg::Walking {
            purpose: WalkPurpose::ToCar { dest_place, .. },
            ..
        }
        | CitizenLeg::UnlockCar { dest_place, .. }
        | CitizenLeg::EnterCar { dest_place, .. }
        | CitizenLeg::PullOutCar { dest_place, .. }
        | CitizenLeg::Driving { dest_place, .. }
        | CitizenLeg::ParkingCar { dest_place, .. }
        | CitizenLeg::ExitCar { dest_place, .. }
        | CitizenLeg::LockCar { dest_place, .. } => dest_place == place,
        _ => false,
    }
}

impl LifeSim {
    /// An incoming shift can take over only after the resident has crossed
    /// the door. A trip to this place alone never authorizes a cash register.
    fn arriving_worker(&self, vid: VenueId, place: u32, hour: f64) -> Option<usize> {
        self.cafe_decisions.accounts.values().find_map(|a| {
            let d = &a.decision;
            if !a.active || !a.duty || d.staff || d.interrupted || d.venue != vid || d.intent != CafeIntent::Enter {
                return None;
            }
            let c = self.citizens.get(d.actor_index)?;
            (c.id == d.cid && on_shift(c, place, hour)
                && matches!(c.leg, CitizenLeg::InVenue { venue_id, stage: VenueStage::CafeEnter, ref nav_path, nav_idx, .. } if venue_id == vid && nav_idx >= nav_path.len()))
                .then_some(d.actor_index)
        })
    }

    fn assign_shift(&mut self, idx: usize, vid: VenueId) {
        let c = &self.citizens[idx];
        let counter = self.venues.get_mut(vid).unwrap().counter.as_mut().unwrap();
        counter.barista = c.id;
        // The roster can name an opening employee before they reach work.
        // The counter opens only once that person is physically on duty.
        counter.day = if matches!(
            c.leg,
            CitizenLeg::InVenue {
                stage: VenueStage::CafeWork,
                ..
            }
        ) {
            Day::Open
        } else {
            Day::Shut
        };
        let v = self.venues.get(vid).unwrap();
        self.interactions.sync_venue(v);
        let time = self.cafe_decisions.time;
        let a = self.cafe_decisions.account(c, idx, self.seed);
        a.begin(idx, v, true, time, c.held_prop);
        match c.leg {
            CitizenLeg::InVenue {
                stage: VenueStage::CafeEnter,
                ..
            } => a.change(CafeIntent::Enter, CafeOutcome::Pending),
            CitizenLeg::InVenue { .. } => (),
            _ => a.change(CafeIntent::Approach, CafeOutcome::Pending),
        }
    }

    fn start_cafe_shift(&mut self, net: &Network, vid: VenueId, place: u32, at: P2, hour: f64) {
        let cover = self
            .cafe_decisions
            .stock
            .entry(vid)
            .or_default()
            .opening_worker;
        let idx = if let Some(idx) = self.arriving_worker(vid, place, hour) {
            idx
        } else if let Some(id) = cover {
            // The same employee returns from home, including after their
            // physical roster slot has been recycled in another district.
            if self.cafe_active(id) || self.resident_interrupted(id) {
                return;
            }
            let Some(idx) = self.activate_opening_worker(id) else {
                return;
            };
            self.citizens[idx].materialized = true;
            if !heading_to_shift(&self.citizens[idx], place) && !in_venue(&self.citizens[idx], vid)
            {
                self.begin_trip_to(net, idx, place, PlaceKind::Cafe, at);
            }
            idx
        } else {
            // An initial occupant is already at work when the room first opens.
            // A commuter still outside takes over only after actually arriving.
            let idx = self.citizens.len();
            self.open_shift(vid, place, at);
            let Some(c) = self.citizens.get_mut(idx) else {
                return;
            };
            c.profile.occupation = Occupation::BaristaChef;
            c.profile.wealth = WealthTier::WorkingClass;
            self.cafe_decisions
                .stock
                .get_mut(&vid)
                .unwrap()
                .opening_worker = Some(c.id);
            idx
        };
        self.assign_shift(idx, vid);
    }

    /// Do not abandon a customer mid-service. Once hands are free, use
    /// the employee's next scheduled destination and walk out normally.
    fn finish_scheduled_shift(&mut self, net: &Network, idx: usize, vid: VenueId, hour: f64) {
        let c = &self.citizens[idx];
        let id = c.id;
        let next = crate::life::active_schedule_block(&c.schedule, hour);
        let Some(block) = c.schedule.get(next) else {
            return;
        };
        let (place, kind, pos) = self
            .places
            .get(block.place_id)
            .map_or((block.place_id, block.place_kind, c.pos), |dest| {
                (dest.id, dest.kind, dest.door.pos)
            });
        self.citizens[idx].active_block = next;
        if let Some(v) = self.venues.get_mut(vid) {
            for lane in &mut v.checkout_lanes {
                if lane.cashier_id == id {
                    lane.cashier_id = ID_NONE;
                    v.slots[lane.cashier_slot as usize].occupant = ID_NONE;
                }
            }
            v.counter.as_mut().unwrap().day = Day::Shut;
        }
        let account = self.cafe_decisions.accounts.get_mut(&id).unwrap();
        account.decision.staff = false;
        account.change(CafeIntent::Leave, CafeOutcome::Pending);
        self.begin_trip_to(net, idx, place, kind, pos);
    }

    /// An interested visitor still has to walk to the door. A remembered place, someone
    /// familiar already there and the remaining time on the resident's schedule all matter.
    pub(crate) fn tend_autonomous_cafes(
        &mut self,
        net: &Network,
        focus: P2,
        hour: f64,
        time: f64,
        dt: f64,
    ) {
        let state = &mut self.cafe_decisions;
        state.time = time;
        state.hour = hour;
        let scan = time >= state.next_scan;
        if scan {
            state.next_scan = time + 1.0;
            state.diagnostics.candidates = CafeCandidates::default();
        }
        for a in state.accounts.values_mut().filter(|a| a.active) {
            a.decision.age_s += dt;
            a.decision.commitment_s = (a.decision.commitment_s - dt).max(0.0);
        }
        let followed = self.followed_position().map(|p| [p[0], p[2]]);
        let followed_venue = self
            .followed_citizen()
            .filter(|id| self.cafe_active(*id))
            .and_then(|id| self.cafe_decision(id))
            .map(|d| d.venue);
        let mut opportunities = Vec::new();
        for vid in 0..self.venues.len() as VenueId {
            let Some(v) = self.venues.get(vid) else {
                continue;
            };
            let (Some(day), Some(counter)) = (v.cafe.as_ref(), v.counter.as_ref()) else {
                continue;
            };
            let Some(place) = cafe_place(&self.places, v) else {
                continue;
            };
            let at = door(v);
            let relevant = distance(focus, at) <= TEND_M
                || followed.is_some_and(|p| distance(p, at) <= TEND_M)
                || followed_venue == Some(vid);
            let (barista, now) = (counter.barista, counter.day);
            let open = day.open_at(hour);
            if !open && !day.open_at(hour + SET_UP_H) {
                if now == Day::Unseen {
                    self.counter_mut(vid).day = Day::Shut;
                } else if now != Day::Shut {
                    self.close_cafe(
                        net,
                        vid,
                        place,
                        at,
                        (hour - day.hours[1]).rem_euclid(24.0) * 3600.0,
                        dt,
                    );
                }
                if scan {
                    self.redirect_closed(net, vid, place, at);
                }
                continue;
            }
            if !relevant && now != Day::Open {
                continue;
            }
            let assigned = self
                .cafe_decisions
                .accounts
                .get(&barista)
                .filter(|a| a.active && a.decision.staff && a.decision.venue == vid)
                .and_then(|a| {
                    self.citizens
                        .get(a.decision.actor_index)
                        .filter(|c| c.id == barista)
                        .map(|c| (a.decision.actor_index, c, &a.decision))
                });
            if let Some((idx, worker, decision)) = assigned {
                if decision.intent == CafeIntent::Leave {
                    continue;
                }
                let working = matches!(
                    worker.leg,
                    CitizenLeg::InVenue {
                        stage: VenueStage::CafeWork,
                        ..
                    }
                );
                let cover = self
                    .cafe_decisions
                    .stock
                    .get(&vid)
                    .and_then(|s| s.opening_worker)
                    == Some(barista);
                let leaving = worker.schedule.iter().any(|b| b.is_cashier_shift)
                    && !on_shift(worker, place, hour)
                    && !on_shift(worker, place, hour + SET_UP_H);
                // If a scheduled employee reaches the room ahead of
                // the returning opener, do not make either wait for the other.
                let can_turn_back = cover
                    && now == Day::Shut
                    && matches!(
                        worker.leg,
                        CitizenLeg::Walking {
                            crossing_leg: None,
                            ..
                        } | CitizenLeg::InVenue {
                            stage: VenueStage::CafeEnter,
                            ..
                        }
                    );
                if (working || can_turn_back)
                    && (cover || leaving)
                    && !decision.interrupted
                    && counter.work.idle()
                    && counter.at_till.is_none()
                    && counter.ordered.is_empty()
                    && counter.making.is_none()
                    && counter.ready.is_empty()
                    && v.checkout_lanes
                        .iter()
                        .all(|lane| lane.active_shopper_id == ID_NONE)
                    && !self.cafe_speaking(barista)
                {
                    if cover && let Some(incoming) = self.arriving_worker(vid, place, hour) {
                        self.finish_scheduled_shift(net, idx, vid, hour);
                        self.assign_shift(incoming, vid);
                    } else if leaving {
                        self.finish_scheduled_shift(net, idx, vid, hour);
                        continue;
                    }
                }
                if working && now != Day::Open {
                    self.counter_mut(vid).day = Day::Open;
                }
            } else if now == Day::Unseen || now == Day::Shut || scan {
                self.start_cafe_shift(net, vid, place, at, hour);
            } else {
                continue;
            }
            if relevant {
                self.hear_door(vid, dt);
                if open && scan {
                    opportunities.push((vid, place));
                }
            } else {
                // Keep staff time advancing without scanning the whole city for a distant door.
                self.counter_mut(vid).hear_door(false, dt);
            }
        }
        if !opportunities.is_empty() {
            self.consider_visits(net, &opportunities, hour);
        }
        self.refresh_cafe_visits(net, hour, scan, dt);
    }

    fn redirect_closed(&mut self, net: &Network, vid: VenueId, place: u32, at: P2) {
        let barista = self.counter_mut(vid).barista;
        for idx in 0..self.citizens.len() {
            let c = &self.citizens[idx];
            if c.id == barista || !bound_for(c, place) || distance(c.pos, at) > READS_SIGN_M {
                continue;
            }
            let id = c.id;
            let time = self.cafe_decisions.time;
            let a = self.cafe_decisions.account(c, idx, self.seed);
            a.decision.venue = vid;
            a.decision.target = self.venues.get(vid).unwrap().door_center;
            a.change(CafeIntent::Leave, CafeOutcome::Closed);
            a.active = false;
            a.available_at = time + 360.0;
            self.cafe_decisions.diagnostics.closed += 1;
            self.interactions.cancel(id);
        }
        self.turn_round(net, place, at, barista);
    }

    fn consider_visits(&mut self, net: &Network, opportunities: &[(VenueId, u32)], hour: f64) {
        let time = self.cafe_decisions.time;
        self.cafe_decisions.diagnostics.candidates.venues = opportunities.len();
        let mut choices = BTreeMap::<usize, (f64, VenueId, u32, bool)>::new();
        let mut approaching = BTreeMap::<VenueId, usize>::new();
        let mut shift_arrivals = Vec::new();
        // Compare every reachable offer before changing a resident's trip. A scheduled
        // stop outranks optional ones. Equal scores keep the lower, stable venue ID.
        for &(vid, place) in opportunities {
            let v = self.venues.get(vid).unwrap();
            let day = v.cafe.as_ref().unwrap();
            let at = door(v);
            let counter = v.counter.as_ref().unwrap();
            let staff = counter.barista;
            let serving = staff != ID_NONE
                && counter.day == Day::Open
                && v.checkout_lanes.iter().any(|lane| lane.cashier_id == staff);
            let cover = self
                .cafe_decisions
                .stock
                .get(&vid)
                .and_then(|s| s.opening_worker)
                == Some(staff);
            let mut relief = self.cafe_decisions.accounts.values().any(|a| {
                a.active
                    && a.duty
                    && !a.decision.staff
                    && a.decision.venue == vid
                    && a.decision.intent != CafeIntent::Leave
            });
            let Some(source) = self.places.get(place) else {
                continue;
            };
            let ad = advertise_place(source);
            let guests: Vec<_> = self
                .active_cafe_decisions()
                .filter(|d| {
                    d.venue == vid
                        && !self.cafe_decisions.accounts[&d.cid].duty
                        && d.intent != CafeIntent::Leave
                })
                .map(|d| (d.cid, d.intent))
                .collect();
            approaching.insert(
                vid,
                guests
                    .iter()
                    .filter(|(_, intent)| *intent == CafeIntent::Approach)
                    .count(),
            );
            for (idx, c) in self.citizens.iter().enumerate() {
                if c.id == staff || c.profile.age_group != AgeGroup::Adult || c.profile.is_unhoused
                {
                    continue;
                }
                if distance(c.pos, at) > 450.0 {
                    continue;
                }
                let scan = &mut self.cafe_decisions.diagnostics.candidates;
                scan.nearby_adults += 1;
                let at_home = matches!(
                    c.leg,
                    CitizenLeg::InsidePortal {
                        place_kind: PlaceKind::Home | PlaceKind::Workplace,
                        macro_dest: None,
                        ..
                    }
                );
                if on_shift(c, place, hour) {
                    // A loaded district may already have an employee at
                    // the workplace portal. Let one walk to the counter
                    // from their present position, like other commuters.
                    let at_work = cover
                        && !relief
                        && matches!(c.leg, CitizenLeg::InsidePortal {
                        place_id, place_kind: PlaceKind::Cafe, macro_dest: None, ..
                    } if place_id == place);
                    if c.materialized
                        && (heading_to_shift(c, place) || at_work)
                        && !self.cafe_active(c.id)
                        && !self.resident_interrupted(c.id)
                    {
                        relief = true;
                        if at_work {
                            shift_arrivals.push((idx, vid, place, at));
                        } else {
                            let a = self.cafe_decisions.account(c, idx, self.seed);
                            a.begin(idx, v, false, time, c.held_prop);
                            a.duty = true;
                        }
                    }
                    continue;
                }
                if !serving {
                    continue;
                }
                // A district may stream in with a guest already at this café.
                let at_cafe = matches!(c.leg, CitizenLeg::InsidePortal {
                    place_id, place_kind: PlaceKind::Cafe, macro_dest: None, ..
                } if place_id == place)
                    && c.schedule
                        .get(c.active_block)
                        .is_some_and(|b| b.place_id == place);
                let scheduled = bound_for(c, place) || at_cafe;
                // A walker may find a better offer on the way to an informal stop.
                // Keep journeys to staffed rooms, shared plans and timed shifts intact.
                let passing_dest = match c.leg {
                    CitizenLeg::Walking {
                        purpose: WalkPurpose::ToPlace(dest),
                        crossing_leg: None,
                        kerb_wait: None,
                        ..
                    } if c.materialized && !c.last_social.hold_position
                        && distance(c.pos, at) <= crate::life::FOLLOW_PIN_RADIUS_M
                        && c.schedule.get(c.active_block).is_some_and(|b| !b.is_dog_walk && !b.is_cashier_shift)
                        && !self.behavior.on_detour(c.id) && !self.after_exit.contains_key(&c.id) => {
                        self.places.get(dest)
                    }
                    _ => None,
                };
                let alternative = passing_dest.filter(|p| {
                    p.kind == PlaceKind::Cafe
                        && p.id != place
                        && c.last_social.partner_id == ID_NONE
                        && !c.dog.as_ref().is_some_and(|d| d.active)
                        && c.schedule[c.active_block].place_id != p.id
                        && !c.schedule.iter().any(|b| b.place_id == p.id && b.is_cashier_shift)
                        && self.venues.by_building(&p.building_id).is_none()
                });
                let passing = alternative.is_some()
                    || passing_dest.is_some_and(|p| matches!(p.kind, PlaceKind::Home | PlaceKind::ParkPlaza));
                if self.cafe_decisions.attention.contains_key(&c.id)
                    || self.enable_district_streaming && !c.materialized
                    || !at_home && !scheduled && !passing
                    || self
                        .cafe_decisions
                        .accounts
                        .get(&c.id)
                        .is_some_and(|a| a.active)
                {
                    scan.occupied += 1;
                    continue;
                }
                let a = self.cafe_decisions.account(c, idx, self.seed);
                if !scheduled && time < a.available_at {
                    self.cafe_decisions.diagnostics.candidates.cooling_down += 1;
                    continue;
                }
                a.update_needs(c, self.behavior.drives_of(c.id), hour, time);
                let familiar = guests
                    .iter()
                    .any(|(id, _)| friend(&self.social.graph, c.id, *id));
                let value = visit_value(c, a, Some(v), &ad, day, hour, familiar, self.rain_intensity);
                // With no observed queue at the original destination, assume no wait.
                // A closer shop still needs to beat the resident's familiar choice.
                if let Some(p) = alternative
                    && p.is_open(hour)
                    && value <= visit_value(c, a, None, &advertise_place(p), day, hour, false, self.rain_intensity)
                {
                    continue;
                }
                self.cafe_decisions.diagnostics.considered += 1;
                let scan = &mut self.cafe_decisions.diagnostics.candidates;
                scan.evaluated += 1;
                scan.passing += usize::from(passing);
                scan.scheduled += usize::from(scheduled);
                let best = choices.entry(idx).or_insert((value, vid, place, scheduled));
                if scheduled && !best.3 || scheduled == best.3 && value > best.0 {
                    *best = (value, vid, place, scheduled);
                }
            }
        }
        // Resolve competing demands in utility order. Capacity is measured at the venue,
        // with people already on their way counted against the expected wait.
        let mut interested: Vec<_> = choices.into_iter().collect();
        interested.sort_by(|(i, a), (j, b)| {
            b.0.total_cmp(&a.0)
                .then_with(|| self.citizens[*i].id.cmp(&self.citizens[*j].id))
        });
        for (idx, (value, vid, place, scheduled)) in interested {
            let c = &self.citizens[idx];
            let id = c.id;
            let a = self.cafe_decisions.accounts.get_mut(&id).unwrap();
            if !scheduled && value <= 0.0 {
                self.cafe_decisions.diagnostics.candidates.declined += 1;
                // Reconsider once the resident's circumstances can change.
                a.available_at = time + 45.0 + 45.0 * f64::from(c.personality.patience);
                continue;
            }
            let v = self.venues.get(vid).unwrap();
            let capacity = v.cafe.as_ref().unwrap().queue.len() + 1;
            let count = approaching.get_mut(&vid).unwrap();
            if !scheduled && *count >= capacity {
                self.cafe_decisions.diagnostics.candidates.capacity_limited += 1;
                a.available_at = time + a.decision.patience_s;
                continue;
            }
            let at = door(v);
            a.begin(idx, v, false, time, c.held_prop);
            a.reconsider_at = time + 10.0;
            *count += 1;
            self.cafe_decisions.diagnostics.visits += 1;
            if !bound_for(c, place) {
                if !scheduled {
                    let back = match c.leg {
                        CitizenLeg::InsidePortal {
                            place_id,
                            place_kind,
                            ..
                        } => Some((place_id, place_kind, c.pos)),
                        CitizenLeg::Walking {
                            purpose: WalkPurpose::ToPlace(dest),
                            ..
                        } => self.places.get(dest).and_then(|p| {
                            // A substitution satisfies the original errand. Return to
                            // the interrupted routine instead of buying a second drink.
                            if p.kind == PlaceKind::Cafe {
                                self.cafe_decisions.diagnostics.changed_minds += 1;
                                c.schedule.get(c.active_block)
                                    .filter(|b| b.place_kind != PlaceKind::Cafe)
                                    .and_then(|b| self.places.get(b.place_id))
                            } else {
                                Some(p)
                            }
                        }).map(|p| (p.id, p.kind, p.door.pos)),
                        _ => None,
                    };
                    if let Some(back) = back {
                        self.after_exit.insert(id, back);
                    }
                }
                // Keep the existing body and its position. Starting a new trip
                // from a portal or street never moves it to the café entrance.
                if matches!(c.leg, CitizenLeg::InsidePortal { .. }) {
                    self.set_out(net, idx, place, at);
                } else {
                    self.begin_trip_to(net, idx, place, PlaceKind::Cafe, at);
                }
            }
            self.find_companion(vid, id);
        }
        // Do not send unsolicited relief through an occupied entrance or
        // change the cashier during a rush. Scheduled trips already in
        // progress continue normally, and a shut counter needs immediate help.
        for (idx, vid, place, at) in shift_arrivals {
            let v = self.venues.get(vid).unwrap();
            if v.counter.as_ref().unwrap().day == Day::Open
                && self.cafe_decisions.accounts.values().any(|a| {
                    a.active
                        && !a.duty
                        && a.decision.venue == vid
                        && !matches!(
                            a.decision.intent,
                            CafeIntent::Sit
                                | CafeIntent::Talk
                                | CafeIntent::Drink
                                | CafeIntent::Phone
                                | CafeIntent::Leave
                        )
                })
            {
                continue;
            }
            let c = &self.citizens[idx];
            let a = self.cafe_decisions.account(c, idx, self.seed);
            a.begin(idx, v, false, time, c.held_prop);
            a.duty = true;
            self.begin_trip_to(net, idx, place, PlaceKind::Cafe, at);
        }
    }

    fn find_companion(&mut self, vid: VenueId, id: u32) {
        let v = self.venues.get(vid).unwrap();
        let counter = v.counter.as_ref().unwrap();
        // A queued scan can outlive the guest's visit. Recheck the initiating
        // account after departures as well as the candidate on the other end.
        if counter.friend_of(id).is_some()
            || !self.cafe_decisions.accounts.get(&id).is_some_and(|a| {
                a.active && !a.duty && a.decision.venue == vid
                    && a.decision.intent != CafeIntent::Leave
            })
        {
            return;
        }
        let candidate = self
            .active_cafe_decisions()
            .filter(|d| {
                d.venue == vid
                    && d.cid != id
                    && !self.cafe_decisions.accounts[&d.cid].duty
                    && d.intent != CafeIntent::Leave
            })
            .filter(|d| counter.friend_of(d.cid).is_none() && friend(&self.social.graph, d.cid, id))
            .max_by(|a, b| {
                let affinity = |d: &CafeDecision| {
                    self.social
                        .graph
                        .get(id, d.cid)
                        .unwrap()
                        .effective_affinity()
                };
                affinity(a)
                    .total_cmp(&affinity(b))
                    .then_with(|| b.cid.cmp(&a.cid))
            })
            .map(|d| d.cid);
        if let Some(other) = candidate {
            self.counter_mut(vid).friends.push([id, other]);
            for (actor, partner) in [(id, other), (other, id)] {
                let a = self.cafe_decisions.accounts.get_mut(&actor).unwrap();
                if a.decision.partner.is_none() {
                    a.decision.partner = Some(partner);
                    a.decision.revision += 1;
                }
            }
        }
    }

    fn refresh_cafe_visits(&mut self, net: &Network, hour: f64, scan: bool, dt: f64) {
        let now = self.cafe_decisions.time;
        let mut departing = Vec::new();
        let mut finished = Vec::new();
        let mut interrupted = Vec::new();
        let mut pairings = Vec::new();
        for a in self
            .cafe_decisions
            .accounts
            .values_mut()
            .filter(|a| a.active)
        {
            let id = a.decision.cid;
            let at = a.decision.actor_index;
            let vid = a.decision.venue;
            let Some(c) = self.citizens.get(at).filter(|c| c.id == id) else {
                finished.push(id);
                continue;
            };
            let Some(v) = self.venues.get(vid) else {
                finished.push(id);
                continue;
            };
            if scan {
                a.update_needs(c, self.behavior.drives_of(id), hour, now);
            }
            // Only time spent at a closed physical leaf counts. A long
            // commute, an interruption or walking up to the door is not a
            // reason to give up. An opening employee can unlock the leaf.
            let blocked = !a.decision.staff
                && matches!(
                    a.decision.intent,
                    CafeIntent::Approach | CafeIntent::Enter | CafeIntent::Pause
                )
                && self
                    .interactions
                    .door_leaf(vid)
                    .is_some_and(|leaf| !leaf.passable() && distance(c.pos, door(v)) < 1.6);
            if !blocked {
                a.blocked_door_s = 0.0;
            } else if a.pause.is_none() {
                a.blocked_door_s += dt;
                if a.blocked_door_s > a.decision.patience_s {
                    departing.push((at, CafeOutcome::Closed));
                    continue;
                }
            }
            if let CitizenLeg::InVenue {
                venue_id,
                stage,
                slot_id,
                ..
            } = c.leg
                && venue_id == vid
            {
                if stage == VenueStage::CheckoutQueue && a.decision.slot != slot_id {
                    // The lane tracks the total delay and triggers frustration.
                    // Give a patient customer a reason to stay when the line
                    // moves forward. A lack of progress or an upcoming
                    // appointment still sends them away.
                    let position = |slot: Option<u32>| {
                        slot.and_then(|s| v.slots.get(s as usize))
                            .filter(|s| s.kind == SmartSlotKind::CheckoutQueueSlot)
                            .map(|s| s.queue_order)
                    };
                    if let Some(new) = position(slot_id)
                        && position(a.decision.slot).is_none_or(|old| new < old)
                    {
                        a.waiting_since = now;
                    }
                }
                if stage == VenueStage::CheckoutRegister && a.decision.slot != slot_id {
                    a.waiting_since = now;
                }
                a.decision.slot = slot_id;
                a.decision.target = slot_id
                    .and_then(|s| v.slots.get(s as usize))
                    .map_or(v.door_center, |s| s.pos);
                if stage == VenueStage::ExitVenue {
                    a.decision.target = v.entrance_outside;
                    a.change(CafeIntent::Leave, a.decision.outcome);
                } else if stage == VenueStage::CafeEnter && a.pause.is_none() && slot_id.is_none() {
                    a.change(CafeIntent::Enter, CafeOutcome::Pending);
                } else if stage == VenueStage::CheckoutQueue && a.pause.is_none() {
                    a.change(CafeIntent::Queue, CafeOutcome::Pending);
                }
                if a.duty {
                    continue;
                }
                if scan && v.counter.as_ref().is_some_and(|counter| counter.friend_of(id).is_none()) {
                    pairings.push((vid, id));
                }
                let commitment = a.decision.commitment_s;
                let delay = match stage {
                    VenueStage::CafeSeated | VenueStage::CafeStandUp => 10.0,
                    VenueStage::CafeWait | VenueStage::CafePickup => 30.0,
                    _ => 50.0,
                };
                if !matches!(stage, VenueStage::ExitVenue | VenueStage::CafeStandUp)
                    && commitment < delay
                {
                    departing.push((at, CafeOutcome::EarlyDeparture));
                } else if a.paid
                    && a.pause.is_none()
                    && (stage == VenueStage::CafePickup
                        || stage == VenueStage::CafeWait && a.decision.outcome == CafeOutcome::Served)
                    && a.decision.age_s > a.decision.patience_s
                {
                    // A ready drink may be inaccessible even with a valid order.
                    // Preserve the purchase, but free the counter for the next guest.
                    departing.push((at, CafeOutcome::QueueTooLong));
                } else if matches!(
                    stage,
                    VenueStage::CheckoutQueue | VenueStage::CheckoutRegister
                ) && !a.paid
                    && a.pause.is_none()
                    && (now - a.waiting_since > a.decision.patience_s
                        || demand_ahead(v, Some(id)) > a.decision.patience_s * 2.2)
                {
                    departing.push((at, CafeOutcome::QueueTooLong));
                }
            } else if a.decision.intent == CafeIntent::Approach || a.pause.is_some() {
                let Some(place) = cafe_place(&self.places, v) else {
                    finished.push(id);
                    continue;
                };
                if !heading_to_shift(c, place) {
                    finished.push(id);
                } else if !a.duty && scan && now >= a.reconsider_at && a.pause.is_none() {
                    let travel_s = distance(c.pos, door(v)) / c.cruise_speed.max(0.5);
                    if a.decision.commitment_s < travel_s * 2.0 + 50.0 {
                        departing.push((at, CafeOutcome::EarlyDeparture));
                    } else if demand(v) > a.decision.patience_s * 2.0 && a.decision.fatigue < 0.55 {
                        departing.push((at, CafeOutcome::ChangedMind));
                    }
                    a.reconsider_at = now + 12.0;
                }
            } else {
                finished.push(id);
            }
            if a.pause.is_none()
                && self.player_pos.is_some()
                && c.last_social.hold_position
                && c.last_social.partner_id == PLAYER_ACTOR_ID
            {
                interrupted.push(id);
            }
        }
        for id in finished {
            self.finish_cafe_visit(id);
        }
        for (idx, outcome) in departing {
            self.leave_cafe(net, idx, outcome);
        }
        for (vid, id) in pairings {
            self.find_companion(vid, id);
        }
        for id in interrupted {
            self.interrupt_cafe(id);
        }
    }

    /// The last legal segment can be blocked even if the street route was
    /// valid. A visitor who gives up resumes the interrupted trip, or goes
    /// home if there was no detour. They never occupied the interior.
    pub(crate) fn abandon_blocked_approach(&mut self, net: &Network, idx: usize, elapsed: f64) -> bool {
        let id = self.citizens[idx].id;
        let Some(a) = self.cafe_decisions.accounts.get(&id) else { return false };
        if !a.active || a.duty || a.decision.intent != CafeIntent::Approach || elapsed <= a.decision.patience_s {
            return false;
        }
        self.leave_cafe(net, idx, CafeOutcome::ChangedMind);
        self.finish_cafe_visit(id);
        true
    }

    fn leave_cafe(&mut self, net: &Network, idx: usize, outcome: CafeOutcome) {
        let c = &self.citizens[idx];
        let id = c.id;
        let a = self.cafe_decisions.accounts.get_mut(&id).unwrap();
        a.change(CafeIntent::Leave, outcome);
        a.pause = None;
        a.decision.interrupted = false;
        if a.paid && outcome == CafeOutcome::QueueTooLong {
            self.interactions.cancel(id);
        }
        match outcome {
            CafeOutcome::EarlyDeparture => self.cafe_decisions.diagnostics.early_departures += 1,
            CafeOutcome::QueueTooLong => self.cafe_decisions.diagnostics.long_queues += 1,
            CafeOutcome::ChangedMind => self.cafe_decisions.diagnostics.changed_minds += 1,
            CafeOutcome::Closed => {
                self.cafe_decisions.diagnostics.closed += 1;
                // A blocked entrant is still on the exterior side. Release
                // the handle and resume from here without routing inside
                // merely to perform an exit animation.
                if let CitizenLeg::InVenue {
                    place_id,
                    stage: VenueStage::CafeEnter,
                    ..
                } = c.leg
                {
                    self.citizens[idx].leg = CitizenLeg::InsidePortal {
                        place_id,
                        place_kind: PlaceKind::Cafe,
                        macro_dest: None,
                        macro_progress: 0.0,
                    };
                }
                self.finish_cafe_visit(id);
                self.cafe_decisions
                    .accounts
                    .get_mut(&id)
                    .unwrap()
                    .change(CafeIntent::Leave, outcome);
                if let Some((place, kind, pos)) = self.after_exit.remove(&id) {
                    self.begin_trip_to(net, idx, place, kind, pos);
                } else {
                    self.go_home(net, idx);
                }
                return;
            }
            _ => {}
        }
        let next = if outcome == CafeOutcome::EarlyDeparture {
            c.schedule
                .iter()
                .filter(|b| b.place_kind != PlaceKind::Cafe)
                .min_by(|x, y| {
                    ((x.start_hour - self.cafe_decisions.hour).rem_euclid(24.0))
                        .total_cmp(&((y.start_hour - self.cafe_decisions.hour).rem_euclid(24.0)))
                })
                .and_then(|b| self.places.get(b.place_id))
                .map(|p| (p.id, p.kind, p.door.pos))
        } else {
            None
        };
        // A new commitment supersedes the original return trip, even
        // outside the venue where begin_trip_to does not write an exit target.
        let next = next.or(self.after_exit.remove(&id));
        if let Some((pid, kind, pos)) = next {
            self.begin_trip_to(net, idx, pid, kind, pos);
        } else {
            self.go_home(net, idx);
        }
    }

    pub(crate) fn finish_cafe_visit(&mut self, id: u32) {
        let Some(a) = self
            .cafe_decisions
            .accounts
            .get_mut(&id)
            .filter(|a| a.active)
        else {
            return;
        };
        let vid = a.decision.venue;
        if let Some(v) = self.venues.get_mut(vid) {
            if let Some(slot) = a.decision.slot {
                v.release_slot(slot, id);
            }
            v.leave_checkout(id);
        }
        self.interactions.cancel(id);
        if !a.duty {
            self.cafe_decisions.diagnostics.departures += 1;
        }
        if (!a.duty || a.has_bag())
            && let Some(c) = self.citizens.get_mut(a.decision.actor_index).filter(|c| c.id == id)
            && c.held_prop != HeldPropKind::CoffeeCup
        {
            c.held_prop = a.carried;
        }
        a.finish(self.cafe_decisions.time);
        if let Some(counter) = self.venues.get_mut(vid).and_then(|v| v.counter.as_mut()) {
            self.cafe_decisions.forget_guest(counter, id);
        }
    }
}

/// An immutable observation of a particular guest's options, usable only
/// while this visit and both advertised offers are still current.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MenuOffer {
    pub cid: u32,
    actor_index: usize,
    walker: u32,
    block: usize,
    venue: VenueId,
    revision: u64,
    balance: u32,
    prices: [u32; 2],
    stock: [u32; 2],
}

impl MenuOffer {
    pub const LABELS: [&'static str; 2] = [MenuItem::ALL[0].name(), MenuItem::ALL[1].name()];
}

impl Account {
    fn offer(&self, c: &Citizen, stock: &Stock) -> Option<MenuOffer> {
        let d = &self.decision;
        if !self.active
            || d.staff
            || d.interrupted
            || d.intent != CafeIntent::Queue
            || d.outcome != CafeOutcome::Pending
            || d.item.is_some()
            || self.paid
            || self.quote.is_some()
            || self.pause.is_some()
            || c.id != d.cid
            || !c.materialized
            || c.walker_id == ID_NONE
        {
            return None;
        }
        let prices = MenuItem::ALL.map(|item| stock.price(item));
        if stock.counts.contains(&0) || prices.iter().any(|&p| p > d.balance_cents) {
            return None;
        }
        Some(MenuOffer {
            cid: d.cid,
            actor_index: d.actor_index,
            walker: c.walker_id,
            block: c.active_block,
            venue: d.venue,
            revision: d.revision,
            balance: d.balance_cents,
            prices,
            stock: stock.counts,
        })
    }
}

impl LifeSim {
    pub(crate) fn current_menu(&self, cid: u32) -> Option<MenuOffer> {
        if !self.enable_cafe_life {
            return None;
        }
        let book = &self.cafe_decisions;
        let a = book.accounts.get(&cid)?;
        let c = self.citizens.get(a.decision.actor_index)?;
        let v = self.venues.get(a.decision.venue)?;
        if v.counter.as_ref()?.day != Day::Open
            || !matches!(c.leg, CitizenLeg::InVenue {
                venue_id, stage: VenueStage::CheckoutQueue | VenueStage::CheckoutRegister, ..
            } if venue_id == v.id)
        {
            return None;
        }
        let (_, slot, _) = v.checkout_slot_for(cid)?;
        if v.slots.get(slot as usize)?.occupant != cid {
            return None;
        }
        a.offer(c, book.stock.get(&v.id)?)
    }

    pub(crate) fn next_menu_offer(&self, hour: f64) -> Option<(MenuOffer, String)> {
        // The planner has one menu request at a time. Give the followed
        // guest the same priority as a walking reply, without moving anyone
        // in the physical line or taking the slot from another pending job.
        let followed = self.followed_citizen();
        followed.and_then(|id| self.cafe_decision(id)).into_iter()
            .chain(self.active_cafe_decisions().filter(|d| Some(d.cid) != followed))
            .filter(|d| d.intent == CafeIntent::Queue)
            .find_map(|d| {
                let a = self.cafe_decisions.accounts.get(&d.cid)?;
                if a.choice_attempted || d.commitment_s < 50.0 {
                    return None;
                }
                let offer = self.current_menu(d.cid)?;
                let c = self.citizens.get(d.actor_index)?;
                let v = self.venues.get(d.venue)?;
                let (_, slot, at_register) = v.checkout_slot_for(d.cid)?;
                let pos = v.slots.get(slot as usize)?.pos;
                // A vacant till may already be within reach. There is no
                // reason to ask the worker when the order is imminent.
                if at_register && distance(c.pos, [pos[0], pos[2]]) < c.cruise_speed.max(1.0) {
                    return None;
                }
                let prompt = format!(
                    "{:02}h. Wallet {} cents. Espresso {}, cappuccino {} cents. Fatigue {} hunger {} milk preference {}/10. Choose or abstain.",
                    hour.floor() as u32, offer.balance, offer.prices[0], offer.prices[1],
                    (10.0 * d.fatigue).round(), (10.0 * d.hunger).round(), (10.0 * a.preference).round(),
                );
                Some((offer, prompt))
            })
    }

    pub(crate) fn mark_menu_attempt(&mut self, offer: MenuOffer) {
        if let Some(a) = self.cafe_decisions.accounts.get_mut(&offer.cid) {
            a.choice_attempted = true;
        }
    }

    pub(crate) fn accept_menu_choice(&mut self, offer: MenuOffer, index: usize) -> bool {
        let Some(&item) = MenuItem::ALL.get(index) else {
            return false;
        };
        if self.current_menu(offer.cid) != Some(offer) {
            return false;
        }
        let Some(a) = self.cafe_decisions.accounts.get_mut(&offer.cid) else {
            return false;
        };
        a.menu_choice = Some((offer, item));
        if let Some(counter) = self
            .venues
            .get(offer.venue)
            .and_then(|v| v.counter.as_ref())
        {
            self.cafe_decisions
                .anticipate(offer.cid, counter.barista, ExchangeTopic::Order, item);
        }
        true
    }

    pub(crate) fn clear_menu_choices(&mut self) {
        for a in self.cafe_decisions.accounts.values_mut() {
            a.menu_choice = None;
        }
    }
}

impl Account {
    /// Compare the alternatives that the current budget and advertised stock permit. A second
    /// choice can win if the favourite has sold out, or if the customer cannot afford it.
    fn choose(&self, stock: &Stock, c: &Citizen) -> Result<Quote, CafeOutcome> {
        let mut preferred = None;
        let mut value = f32::NEG_INFINITY;
        let mut available = false;
        for item in MenuItem::ALL {
            if stock.counts[item as usize] == 0 {
                continue;
            }
            available = true;
            let cents = stock.price(item);
            if cents > self.decision.balance_cents {
                continue;
            }
            let taste = if item == MenuItem::Espresso {
                1.0 - self.preference
            } else {
                self.preference
            };
            let need = if item == MenuItem::Espresso {
                self.decision.fatigue
            } else {
                self.decision.hunger
            };
            let price = cents as f32 / self.decision.balance_cents.max(1) as f32;
            let score = taste + 0.42 * need - price * (0.35 + 0.40 * c.personality.punctuality);
            if score > value {
                value = score;
                preferred = Some(Quote { item, cents });
            }
        }
        preferred.ok_or(if available {
            CafeOutcome::InsufficientFunds
        } else {
            CafeOutcome::Unavailable
        })
    }
}

impl Decisions {
    fn reject(&mut self, id: u32, outcome: CafeOutcome) {
        let a = self.accounts.get_mut(&id).unwrap();
        a.change(CafeIntent::Leave, outcome);
        a.quote = None;
        match outcome {
            CafeOutcome::InsufficientFunds => self.diagnostics.insufficient_funds += 1,
            CafeOutcome::Unavailable => self.diagnostics.unavailable += 1,
            CafeOutcome::QueueTooLong => self.diagnostics.long_queues += 1,
            CafeOutcome::Closed => self.diagnostics.closed += 1,
            CafeOutcome::NoSeats => self.diagnostics.no_seats += 1,
            _ => {}
        }
    }

    fn order(&mut self, v: &mut Venue, c: &Citizen) {
        let id = c.id;
        let in_line = v
            .checkout_slot_for(id)
            .is_some_and(|(_, _, at_register)| at_register);
        let counter = v.counter.as_mut().unwrap();
        let staff = counter.barista;
        let a = self.accounts.get_mut(&id).unwrap();
        if a.quote.is_some() || a.paid {
            return;
        }
        let stock = self.stock.entry(v.id).or_default();
        let selected = a.menu_choice.take().filter(|(offer, _)| {
            in_line && counter.day == Day::Open && a.offer(c, stock) == Some(*offer)
        });
        let result = if let Some((_, item)) = selected {
            self.model_orders += 1;
            Ok(Quote {
                item,
                cents: stock.price(item),
            })
        } else {
            a.choose(stock, c)
        };
        let preferred = if a.preference > 0.5 {
            MenuItem::Cappuccino
        } else {
            MenuItem::Espresso
        };
        a.decision.item = Some(result.map_or(preferred, |q| q.item));
        a.decision.partner = Some(staff);
        a.change(CafeIntent::Order, CafeOutcome::Pending);
        self.exchange(id, staff, ExchangeTopic::Order);
        match result {
            Ok(quote) => {
                let a = self.accounts.get_mut(&id).unwrap();
                a.quote = Some(quote);
                counter.order(id);
                self.anticipate(staff, id, ExchangeTopic::Confirm, quote.item);
                self.diagnostics.orders += 1;
            }
            Err(outcome) => {
                if let Some(worker) = self.accounts.get_mut(&staff) {
                    worker.decision.item = Some(preferred);
                    worker.decision.partner = Some(id);
                }
                let (speaker, listener, topic) = if outcome == CafeOutcome::Unavailable {
                    (staff, id, ExchangeTopic::Unavailable)
                } else {
                    (id, staff, ExchangeTopic::InsufficientFunds)
                };
                self.exchange(speaker, listener, topic);
                self.reject(id, outcome);
            }
        }
    }

    fn charge(&mut self, v: &mut Venue, id: u32) {
        let counter = v.counter.as_mut().unwrap();
        let Some(a) = self.accounts.get_mut(&id).filter(|a| !a.paid && a.active) else {
            return;
        };
        let Some(quote) = a.quote.take() else {
            return;
        };
        let staff = counter.barista;
        let result = self
            .stock
            .entry(v.id)
            .or_default()
            .take(quote, &mut a.decision.balance_cents);
        if let Err(outcome) = result {
            self.reject(id, outcome);
            if outcome == CafeOutcome::Unavailable {
                self.exchange(staff, id, ExchangeTopic::Unavailable);
            } else {
                self.exchange(id, staff, ExchangeTopic::InsufficientFunds);
            }
            return;
        }
        a.paid = true;
        a.last_visit = Some(v.id);
        a.change(CafeIntent::Pay, CafeOutcome::Pending);
        if let Some(worker) = self.accounts.get_mut(&staff) {
            worker.decision.item = Some(quote.item);
            worker.decision.partner = Some(id);
            worker.decision.revision += 1;
        }
        self.diagnostics.payments += 1;
        counter.ordered.push_back(Cup {
            guest: id,
            milk: quote.item == MenuItem::Cappuccino,
        });
        self.exchange(staff, id, ExchangeTopic::Confirm);
        self.anticipate(staff, id, ExchangeTopic::Ready, quote.item);
    }

    /// Preparation is a physical constraint of the drink, while attention to the till,
    /// stock and cleaning competes whenever the worker's hands are free.
    fn work(&mut self, v: &mut Venue, dt: f64) -> Option<SlotId> {
        let counter = v.counter.as_mut().unwrap();
        let worker = counter.barista;
        let prior = counter.work;
        let attending = counter.attending();
        let interrupted =
            prior.idle() && (counter.at_till.is_some() || !counter.ordered.is_empty());
        let completed = !attending && !interrupted && counter.left <= dt;
        if let Some(guest) = counter.at_till {
            let waiting = self.accounts.get(&guest);
            if waiting.is_some_and(|a| a.pause.is_some()) && prior == Work::Order {
                return None;
            }
            if prior == Work::Order && counter.left <= dt {
                if waiting.is_some_and(|a| a.quote.is_some() && a.terminal_s < TERMINAL_CONTACT_S) {
                    return None;
                }
                // Counter::step advances the recipe. Consume the request before it reaches
                // the legacy, non-economic order path.
                counter.at_till = None;
                self.charge(v, guest);
            }
        }
        let counter = v.counter.as_mut().unwrap();
        let serving = counter.making;
        // An attendant has no task to finish. Only a new order or an
        // outstanding cup should advance the recipe from this state.
        if !attending || interrupted {
            let changed = counter.step(dt);
            if !changed && !completed {
                return None;
            }
        }
        // Finishing and changing stations are different events. A second
        // pass at the same station can finish, and a customer can cut one short.
        if completed && prior.idle() {
            let stock = self.stock.entry(v.id).or_default();
            if prior == Work::Wipe {
                stock.dirty = 0;
            } else {
                stock.replenish();
            }
        }
        if prior == Work::Serve
            && let Some(cup) = serving.filter(|cup| cup.guest != ID_NONE)
        {
            self.diagnostics.served += 1;
            let stock = self.stock.entry(v.id).or_default();
            stock.dirty = stock.dirty.saturating_add(1);
            let item = self.accounts.get(&cup.guest).and_then(|g| g.decision.item);
            if let Some(a) = self.accounts.get_mut(&worker) {
                a.decision.item = item;
                a.decision.partner = Some(cup.guest);
            }
            self.exchange(worker, cup.guest, ExchangeTopic::Ready);
        }
        if counter.work.idle() {
            let stock = self.stock.entry(v.id).or_default();
            if let Some(task) = stock.upkeep() {
                counter.work = task;
                counter.left = task.seconds();
            } else {
                // Keep the finished station, including its standing mark.
                if prior.idle() {
                    counter.work = prior;
                }
                counter.left = 0.;
            }
        }
        let kind = counter.work;
        if kind == prior && attending == counter.attending() {
            return None;
        }
        let slot = v
            .slots
            .iter()
            .find(|s| s.kind == SmartSlotKind::CafeCounter && s.group == kind as u16)?;
        let a = self.accounts.get_mut(&worker).unwrap();
        a.decision.partner = counter.at_till.or(counter.making.map(|c| c.guest));
        a.decision.target = slot.pos;
        a.decision.slot = Some(slot.id);
        a.decision.age_s = 0.0;
        a.decision.revision += 1;
        (kind != prior).then_some(slot.id)
    }
}

impl LifeSim {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decide_cafe_action(
        &mut self,
        idx: usize,
        dt: f64,
        vid: VenueId,
        stage: &mut VenueStage,
        nav_path: &mut Vec<[f64; 3]>,
        nav_idx: &mut usize,
        slot_id: &mut Option<SlotId>,
        dwell_s: &mut f64,
        checkout_lane: &mut Option<u16>,
    ) {
        let speaking = self.cafe_speaking(self.citizens[idx].id);
        let c = &mut self.citizens[idx];
        let id = c.id;
        let v = self.venues.get_mut(vid).unwrap();
        let book = &mut self.cafe_decisions;
        let time = book.time;
        let hour = book.hour;
        let cover = book.stock.get(&vid).and_then(|s| s.opening_worker);
        let staff = v.counter.as_ref().unwrap().barista;
        let open = v.counter.as_ref().unwrap().day == Day::Open;
        let from = [c.pos[0], v.floor_y, c.pos[1]];
        // A place in the line is only a reservation. Transactions require the actual
        // terminal or pickup contact to be reachable by the current actor.
        let action = match *stage {
            VenueStage::CheckoutRegister => Some(Use::Pay),
            VenueStage::CafePickup => Some(Use::Collect),
            VenueStage::CafeWork
                if slot_id.is_some()
                    && v.counter
                        .as_ref()
                        .is_some_and(|counter| counter.work == Work::Stock && !counter.attending()) =>
            {
                Some(Use::Handle)
            }
            _ => None,
        };
        if let Some(action) = action {
            let Some(slot) = *slot_id else { return };
            let fixture_id = fixture(vid, slot);
            let shoulder = [
                c.pos[0] - 0.18 * c.yaw.cos(),
                v.floor_y + 1.37,
                c.pos[1] + 0.18 * c.yaw.sin(),
            ];
            let reached = self.interactions.request(id, fixture_id, action) == Claim::Ready
                && self.interactions.engage(id, fixture_id, shoulder) == Claim::Ready;
            if !reached {
                if action == Use::Pay && let Some(a) = book.accounts.get_mut(&id) {
                    a.terminal_s = 0.;
                }
                *nav_path = vec![v.slots[slot as usize].pos];
                *nav_idx = 0;
                return;
            }
        }
        // Someone who stepped aside to let the line advance retains
        // priority over a newcomer, even before they reach the line.
        let first_waiter = if *stage == VenueStage::CafeEnter && staff != id {
            v.slots
                .iter()
                .filter(|s| s.kind == SmartSlotKind::CafePickup && s.group == 1)
                .filter_map(|s| book.accounts.get(&s.occupant))
                .filter(|a| a.active && !a.paid && a.decision.venue == vid)
                .min_by(|a, b| {
                    a.waiting_since
                        .total_cmp(&b.waiting_since)
                        .then(a.decision.cid.cmp(&b.decision.cid))
                })
                .map(|a| a.decision.cid)
        } else {
            None
        };
        let a = book.account(c, idx, self.seed);
        if !a.active {
            a.begin(idx, v, staff == id, time, c.held_prop);
            a.duty |= cafe_place(&self.places, v).is_some_and(|place| on_shift(c, place, hour));
        }
        a.decision.slot = *slot_id;
        if *stage == VenueStage::CafeWork && slot_id.is_none() {
            let work = v.counter.as_ref().unwrap().work as u16;
            if let Some(s) = v
                .slots
                .iter_mut()
                .find(|s| s.kind == SmartSlotKind::CafeCounter && s.group == work)
            {
                s.occupant = id;
                *slot_id = Some(s.id);
                a.decision.slot = Some(s.id);
                a.decision.target = s.pos;
            }
        }
        let mut go = None;
        let mut seat_path = None;
        match *stage {
            VenueStage::CafeEnter
                if staff == id
                    && a.decision.staff
                    && v.cafe
                        .as_ref()
                        .is_some_and(|day| day.open_at(hour) || day.open_at(hour + SET_UP_H)) =>
            {
                let counter = v.counter.as_mut().unwrap();
                counter.day = Day::Open;
                // A replacement can inherit an already clean counter.
                // Start the incoming shift with its own opening wipe.
                if counter.attending() {
                    counter.work = Work::Wipe;
                    counter.left = Work::Wipe.seconds();
                }
                let work = counter.work as u16;
                for lane in 0..v.checkout_lanes.len() {
                    v.assign_cashier(lane, id);
                }
                *stage = VenueStage::CafeWork;
                a.change(CafeIntent::Work, CafeOutcome::Pending);
                go = v
                    .slots
                    .iter()
                    .find(|s| s.kind == SmartSlotKind::CafeCounter && s.group == work)
                    .map(|s| s.id);
            }
            VenueStage::CafeEnter if a.duty => {
                // The opening worker finishes an in-flight sale before
                // the handover. A second employee cannot transact here.
                if !v.cafe.as_ref().is_some_and(|day| day.open_at(hour))
                    || cover != Some(staff)
                    || !cafe_place(&self.places, v).is_some_and(|place| on_shift(c, place, hour))
                {
                    a.change(CafeIntent::Leave, CafeOutcome::Departed);
                }
            }
            VenueStage::CafeEnter => {
                let aside = slot_id.is_some();
                if !aside {
                    a.change(CafeIntent::Enter, CafeOutcome::Pending);
                    a.waiting_since = time;
                }
                let wait = demand(v);
                if !open
                    || wait > a.decision.patience_s * 1.6
                    || time - a.waiting_since >= a.decision.patience_s
                {
                    book.reject(
                        id,
                        if open {
                            CafeOutcome::QueueTooLong
                        } else {
                            CafeOutcome::Closed
                        },
                    );
                } else if first_waiter.is_none_or(|cid| cid == id)
                    && let Some((lane, q)) = v.join_checkout_queue(id, 1, a.decision.patience_s)
                {
                    if let Some(spot) = slot_id.take() {
                        v.release_slot(spot, id);
                    }
                    // Leaving the overflow area for the line is progress too.
                    a.waiting_since = time;
                    *stage = VenueStage::CheckoutQueue;
                    *checkout_lane = Some(lane);
                    go = Some(q);
                    a.change(CafeIntent::Queue, CafeOutcome::Pending);
                } else if aside {
                    return;
                } else if wait <= a.decision.patience_s
                    && let Some(spot) = reserve_waiting_spot(v, id, true)
                {
                    // Don't block the doorway or take the last marked
                    // waiting space from customers who have already paid.
                    go = Some(spot);
                    a.change(CafeIntent::Queue, CafeOutcome::Pending);
                } else {
                    book.reject(id, CafeOutcome::QueueTooLong);
                }
            }
            VenueStage::CheckoutRegister => {
                // Finish a quoted order during closing. A customer
                // arriving at a dark till cannot place a new one.
                if !open && !a.paid && a.quote.is_none() {
                    book.reject(id, CafeOutcome::Closed);
                } else if a.paid {
                    if a.decision.intent == CafeIntent::Pay && a.decision.age_s < 1.0 {
                        return;
                    }
                    a.decision.partner =
                        v.counter.as_ref().and_then(|counter| counter.friend_of(id));
                    a.change(CafeIntent::Wait, CafeOutcome::Pending);
                    *stage = VenueStage::CafeWait;
                    // A paying customer keeps the register until they have
                    // somewhere to stand or can collect their own drink.
                    go = reserve_waiting_spot(v, id, false);
                    if go.is_some() {
                        *slot_id = None;
                    }
                } else if a.decision.intent != CafeIntent::Leave {
                    cafe_life::stand(c, v, *stage, speaking);
                    // Count only fixed steps in which this guest still owns
                    // and can reach the live payment surface. Quote and stock
                    // are checked again when the cashier accepts the press.
                    let due = v.counter.as_ref().is_some_and(|counter| {
                        counter.work == Work::Order && counter.at_till == Some(id)
                            && counter.left <= (TERMINAL_CONTACT_S + 0.3).max(dt)
                    });
                    if due && a.quote.is_some() {
                        a.terminal_s = (a.terminal_s + dt).min(TERMINAL_CONTACT_S);
                    } else {
                        a.terminal_s = 0.;
                    }
                    book.order(v, c);
                }
            }
            VenueStage::CafeWait => {
                let ready = v.counter.as_ref().unwrap().is_ready(id);
                if !ready {
                    let bored = a.checking_phone(
                        time,
                        a.decision.intent == CafeIntent::Wait
                            && a.decision.age_s > 8.0
                            && a.decision.social_need + c.personality.sociability < 1.12,
                        c.personality.patience,
                    );
                    c.held_prop = if bored {
                        HeldPropKind::Phone
                    } else {
                        HeldPropKind::None
                    };
                    a.change(
                        if bored {
                            CafeIntent::Phone
                        } else {
                            CafeIntent::Wait
                        },
                        CafeOutcome::Pending,
                    );
                    if c.held_prop == HeldPropKind::None {
                        cafe_life::stand(c, v, *stage, speaking);
                    }
                } else {
                    c.held_prop = HeldPropKind::None;
                    let Some(target) = v.claim_in_group(SmartSlotKind::CafePickup, 0, id) else {
                        a.change(CafeIntent::Wait, CafeOutcome::Served);
                        return;
                    };
                    // Keep the checkout claim until the guest's body clears
                    // the register, even if service overtook the walk away.
                    if let Some(old) = slot_id.take()
                        && v.checkout_slot_for(id).is_none_or(|(_, at, _)| old != at)
                    {
                        v.release_slot(old, id);
                    }
                    c.held_prop = HeldPropKind::None;
                    a.change(CafeIntent::Collect, CafeOutcome::Served);
                    *stage = VenueStage::CafePickup;
                    *dwell_s = v.slots[target as usize].duration_s;
                    go = Some(target);
                }
            }
            VenueStage::CafePickup => {
                *dwell_s -= dt;
                if *dwell_s > 0.0 {
                    return;
                }
                if c.held_prop != HeldPropKind::CoffeeCup {
                    let item = crate::interaction::belonging(id, Use::Carry);
                    let shoulder = [
                        c.pos[0] - 0.18 * c.yaw.cos(),
                        v.floor_y + 1.37,
                        c.pos[1] + 0.18 * c.yaw.sin(),
                    ];
                    let counter = v.counter.as_mut().unwrap();
                    if !counter.is_ready(id) || !self.interactions.retrieve(id, item, shoulder) {
                        return;
                    }
                    counter.take(id);
                    c.held_prop = HeldPropKind::CoffeeCup;
                }
                if !self.interactions.pickup_complete(c, v.floor_y) {
                    return;
                }
                if let Some(old) = slot_id.take() {
                    v.release_slot(old, id);
                }
                let day = v.cafe.as_ref().unwrap();
                let friend = v.counter.as_ref().and_then(|counter| counter.friend_of(id));
                let stay = 0.45 * a.decision.fatigue
                    + 0.45 * a.decision.social_need
                    + c.personality.sociability * 0.25
                    + if friend.is_some() { 0.5 } else { 0.0 };
                let should_stay =
                    open && a.decision.commitment_s > 120.0 && stay > day.to_go as f32;
                let seat = if should_stay {
                    cafe_life::walk_to_seat(v, from, id, (id as usize).wrapping_mul(7))
                } else {
                    None
                };
                if let Some((seat, route)) = seat {
                    seat_path = Some(route);
                    *stage = VenueStage::CafeSitDown;
                    *dwell_s = cafe_life::TURN_S + cafe_life::SIT_S;
                    a.change(CafeIntent::FindSeat, CafeOutcome::Served);
                    a.decision.partner = friend;
                    a.sips_left = if a.decision.item == Some(MenuItem::Cappuccino) {
                        8
                    } else {
                        4
                    };
                    a.next_sip = time + 6.0;
                    go = Some(seat);
                } else {
                    let reason = if should_stay {
                        CafeOutcome::NoSeats
                    } else {
                        CafeOutcome::Served
                    };
                    book.reject(id, reason);
                }
                book.diagnostics.collected += 1;
            }
            VenueStage::CafeWork => {
                cafe_life::stand(c, v, *stage, speaking);
                go = book.work(v, dt);
                if action == Some(Use::Handle)
                    && let Some(slot) = *slot_id
                    && v.counter.as_ref().is_some_and(|w| w.work != Work::Stock || w.attending())
                {
                    self.interactions.release(id, fixture(vid, slot));
                }
                if crate::interaction::worker_holds_drink(v, c.id) {
                    c.held_prop = HeldPropKind::CoffeeCup;
                } else if c.held_prop == HeldPropKind::CoffeeCup {
                    c.held_prop = HeldPropKind::None;
                }
            }
            _ => {}
        }
        if go.is_some()
            && *stage == VenueStage::CheckoutQueue
            && let Some(stock) = book.stock.get(&vid)
            && let Ok(quote) = book.accounts[&id].choose(stock, c)
        {
            book.anticipate(id, staff, ExchangeTopic::Order, quote.item);
        }
        let a = book.accounts.get_mut(&id).unwrap();
        if a.decision.intent == CafeIntent::Leave {
            v.leave_checkout(id);
            if let Some(s) = slot_id.take() {
                v.release_slot(s, id);
            }
            *checkout_lane = None;
            *stage = VenueStage::ExitVenue;
            a.decision.slot = None;
            a.decision.target = v.entrance_outside;
            *nav_path = v.find_path(from, v.entrance_outside);
            *nav_idx = 0;
            book.forget_guest(v.counter.as_mut().unwrap(), id);
        } else if let Some(s) = go {
            if *stage == VenueStage::CafeWork {
                if let Some(old) = *slot_id {
                    v.release_slot(old, id);
                }
                v.slots[s as usize].occupant = id;
            }
            *slot_id = Some(s);
            a.decision.slot = Some(s);
            a.decision.target = v.slots[s as usize].pos;
            *nav_path = seat_path.unwrap_or_else(|| v.find_path(from, a.decision.target));
            *nav_idx = 0;
        }
    }
}

impl Decisions {
    pub(crate) fn take_exchanges(&mut self) -> Vec<SpeechOpportunity> {
        std::mem::take(&mut self.exchanges)
    }

    pub(crate) fn sip_progress(&self, id: u32) -> Option<f64> {
        let start = self.accounts.get(&id)?.sip_started?;
        Some(((self.time - start) / super::SIP_S).clamp(0.0, 1.0))
    }

    pub(crate) fn seated_for(&mut self, c: &Citizen, day: &CafeRecord, open: bool) -> f64 {
        let Some(a) = self.accounts.get_mut(&c.id) else {
            return day.sit_minutes[0] * 60.0;
        };
        let d = &a.decision;
        let leisure = (0.45 * d.fatigue + 0.35 * d.social_need + 0.20 * c.personality.patience)
            .clamp(0.0, 1.0);
        let stay = (day.sit_minutes[0]
            + f64::from(leisure) * (day.sit_minutes[1] - day.sit_minutes[0]))
            * 60.0;
        let cap = if open { stay } else { super::DRINK_UP_S };
        a.change(CafeIntent::Sit, CafeOutcome::Served);
        cap.min((a.decision.commitment_s - 20.0).max(1.0))
    }

    pub(crate) fn talking_together(&self, a: u32, b: u32) -> bool {
        let Some((left, right)) = self.accounts.get(&a).zip(self.accounts.get(&b)) else {
            return false;
        };
        left.decision.venue == right.decision.venue
            && [(left, b), (right, a)].iter().all(|(guest, other)| {
                guest.active
                    && guest.pause.is_none()
                    && guest.decision.intent == CafeIntent::Talk
                    && guest.decision.partner == Some(*other)
                    && guest.sip_started.is_none()
            })
    }

    pub(crate) fn at_table(
        &mut self,
        c: &mut Citizen,
        table: bool,
        friend: Option<u32>,
        conversing: bool,
    ) {
        let id = c.id;
        let now = self.time;
        let Some(a) = self.accounts.get_mut(&id) else {
            return;
        };
        if a.sip_started.is_some_and(|s| now - s >= super::SIP_S) {
            a.sip_started = None;
            a.sips_left = a.sips_left.saturating_sub(1);
            a.decision.fatigue = (a.decision.fatigue - 0.085).max(0.0);
            a.decision.hunger = (a.decision.hunger - 0.055).max(0.0);
            a.next_sip = now + 18.0 + 30.0 * f64::from(c.personality.patience);
        }
        if !conversing && a.sips_left > 0 && a.sip_started.is_none() && now >= a.next_sip {
            a.sip_started = Some(now);
        }
        if a.sip_started.is_some() {
            c.held_prop = HeldPropKind::CoffeeCup;
            a.change(CafeIntent::Drink, CafeOutcome::Served);
        } else if let Some(partner) = friend {
            a.decision.partner = Some(partner);
            c.held_prop = if table {
                HeldPropKind::None
            } else {
                HeldPropKind::CoffeeCup
            };
            a.change(CafeIntent::Talk, CafeOutcome::Served);
            if !conversing && now >= a.talk_at && id < partner {
                let first = a.talk_at <= a.waiting_since;
                a.talk_at = now + 16.0 + 55.0 * f64::from(1.0 - c.personality.sociability);
                a.decision.social_need = (a.decision.social_need - 0.09).max(0.0);
                a.decision.revision += 1;
                let topic = if first {
                    ExchangeTopic::Greeting
                } else {
                    ExchangeTopic::Conversation
                };
                self.exchange(id, partner, topic);
                if let Some(other) = self.accounts.get_mut(&partner) {
                    other.decision.social_need = (other.decision.social_need - 0.09).max(0.0);
                    other.decision.revision += 1;
                    self.exchange(partner, id, ExchangeTopic::Conversation);
                }
                self.diagnostics.conversations += 1;
            }
        } else {
            let phone = table
                && a.checking_phone(
                    now,
                    a.decision.intent == CafeIntent::Sit
                        && a.decision.age_s > 7.0
                        && a.decision.social_need < 0.7,
                    c.personality.patience,
                );
            c.held_prop = if phone {
                HeldPropKind::Phone
            } else if table {
                HeldPropKind::None
            } else {
                HeldPropKind::CoffeeCup
            };
            a.change(
                if phone {
                    CafeIntent::Phone
                } else {
                    CafeIntent::Sit
                },
                CafeOutcome::Served,
            );
        }
    }

    /// Once the drink is finished, compare the remaining benefit of a
    /// break with getting back on the road. The venue's seating range
    /// still caps the stay, and appointments always take priority.
    pub(crate) fn finished_break(&self, c: &Citizen, companion: Option<u32>, busy: bool) -> bool {
        let Some(a) = self.accounts.get(&c.id) else {
            return false;
        };
        let d = &a.decision;
        if !a.paid
            || a.sips_left != 0
            || a.sip_started.is_some()
            || a.pause.is_some()
            || self.time < a.next_sip
            || matches!(d.intent, CafeIntent::Phone | CafeIntent::Drink)
        {
            return false;
        }
        let company = companion
            .and_then(|cid| self.accounts.get(&cid))
            .filter(|f| f.active);
        if company.is_some_and(|f| f.sips_left > 0 || f.pause.is_some()) {
            return false;
        }
        let talk = company.map_or(0., |f| {
            d.social_need.max(f.decision.social_need) * c.personality.sociability
        });
        let rest = 0.50 * d.fatigue + 0.30 * talk + 0.20 * c.personality.patience;
        let time_pressure = (1. - d.commitment_s / 900.).clamp(0., 1.) as f32;
        let move_on = 0.31 + 0.30 * time_pressure + if busy { 0.15 } else { 0. };
        rest < move_on
    }

    pub(crate) fn leaving_seat(&mut self, cid: u32) {
        if let Some(a) = self.accounts.get_mut(&cid) {
            a.change(CafeIntent::Leave, a.decision.outcome);
            a.sip_started = None;
        }
    }
}

impl LifeSim {
    pub(crate) fn remember_cafe_conversation(&mut self, id: u32, partner: u32, time: f64) {
        let Some(a) = self.cafe_decisions.accounts.get(&id) else {
            return;
        };
        let Some(v) = self.venues.get(a.decision.venue) else {
            return;
        };
        let place_id = cafe_place(&self.places, v).unwrap_or(ID_NONE);
        self.behavior.record_memory(
            id,
            MemoryEntry {
                time,
                actor_id: partner,
                kind: MemoryKind::FriendlyChat,
                place_id,
                salience: 0.45,
                valence: 0.4,
                confidence: 1.0,
            },
            &mut self.social.graph,
        );
    }
}

#[cfg(test)]
pub(crate) fn queued_guest() -> (LifeSim, MenuOffer) {
    let (_, mut life, vid, _) = super::tests::town_seed(9.0, 5);
    life.enable_cafe_life = true;
    life.sync_cafe_mode(0.0);
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.walker_id = 123;
    let v = life.venues.get_mut(vid).unwrap();
    v.counter.as_mut().unwrap().day = Day::Open;
    let (_, slot) = v.join_checkout_queue(c.id, 1, 90.0).unwrap();
    c.leg = super::in_cafe(vid, 0, VenueStage::CheckoutQueue, Some(slot), 0.);
    let pos = v.slots[slot as usize].pos;
    c.pos = [pos[0] + 3.0, pos[2]];
    let book = &mut life.cafe_decisions;
    book.stock.insert(vid, Stock::default());
    let a = book.account(c, 0, life.seed);
    a.begin(0, v, false, 0., c.held_prop);
    a.decision.slot = Some(slot);
    a.decision.balance_cents = 900;
    a.preference = 0.;
    a.change(CafeIntent::Queue, CafeOutcome::Pending);
    let (offer, prompt) = life.next_menu_offer(9.).unwrap();
    assert!(prompt.contains("Wallet 900 cents") && prompt.contains("cappuccino 450 cents"));
    (life, offer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cafe::tests::town_seed, vehicles::Fleet};

    fn step(life: &mut LifeSim, net: &Network, tick: u64, hour: f64) {
        let time = tick as f64 * 0.1;
        life.step(
            net,
            &Fleet::default(),
            [0.0, 0.0],
            hour + time / 3600.0,
            time,
            0.1,
            &[],
        );
    }

    fn town(seed: u32) -> (Network, LifeSim, VenueId) {
        let (net, mut life, vid, _) = town_seed(9.0, seed);
        life.enable_cafe_life = true;
        (net, life, vid)
    }

    #[test]
    fn cafe_companions_release_both_ends_keep_memory_and_repair_after_departure() {
        let (_, mut life, vid) = town(5);
        life.sync_cafe_mode(0.);
        let v = life.venues.get(vid).unwrap();
        let [a, b, c] = [0, 1, 2].map(|i| life.citizens[i].id);
        for (i, id) in [a, b, c].into_iter().enumerate() {
            let actor = &mut life.citizens[i];
            actor.materialized = true;
            actor.pos = [i as f64, 0.];
            actor.y = v.floor_y;
            actor.leg = CitizenLeg::InVenue {
                venue_id: vid, place_id: 0, stage: VenueStage::CafeWait,
                nav_path: vec![], nav_idx: 0, slot_id: None,
                dwell_s: 0., shelves_left: 0, checkout_lane: None,
            };
            let account = life.cafe_decisions.account(actor, i, life.seed);
            account.begin(i, v, false, 0., HeldPropKind::None);
            account.change(CafeIntent::Wait, CafeOutcome::Pending);
            assert_eq!(account.decision.cid, id);
        }
        for (other, affinity) in [(b, 0.9), (c, 0.7)] {
            life.social.graph.set_edge(a, other, crate::social::RelationshipEdge {
                kind: RelationKind::Friend, affinity, familiarity: 0.9,
                grievance: 0., last_interaction_s: 0.,
            });
        }
        life.find_companion(vid, a);
        assert_eq!(life.cafe_decision(a).unwrap().partner, Some(b));
        let gaze = |life: &LifeSim| life.interaction_pose(&life.citizens[0], [0.; 2]).unwrap().look_at;
        assert!(gaze(&life).is_some());
        life.citizens[1].pos = [14., 0.];
        assert!(gaze(&life).is_none());
        life.citizens[1].pos = [1., 0.];
        life.remember_cafe_conversation(a, b, 1.);
        let memories = life.citizen_memory_count(a);
        assert!(memories > 0);

        life.finish_cafe_visit(b);
        assert_eq!(life.cafe_decision(a).unwrap().partner, None);
        assert_eq!(life.cafe_decision(b).unwrap().partner, None);
        assert!(gaze(&life).is_none());
        // An old pairing request must not resurrect a departed resident.
        life.find_companion(vid, b);
        assert!(life.counter_mut(vid).friend_of(b).is_none());
        life.find_companion(vid, a);
        assert_eq!(life.counter_mut(vid).friend_of(a), Some(c));
        assert_eq!(life.cafe_decision(c).unwrap().partner, Some(a));
        assert_eq!(life.citizen_memory_count(a), memories);
        assert_eq!(life.social.graph.get(a, b).unwrap().kind, RelationKind::Friend);
    }

    fn scenario(seed: u32) -> (CafeDiagnostics, Vec<(u32, MenuItem)>) {
        let (net, mut life, vid) = town(seed);
        let mut results = BTreeMap::new();
        for tick in 0..5_000 {
            step(&mut life, &net, tick, 9.0);
            for d in life.active_cafe_decisions() {
                assert_eq!(life.citizens[d.actor_index].id, d.cid);
                assert_eq!(d.venue, vid);
                assert!(d.target.iter().all(|p| p.is_finite()));
                if d.intent == CafeIntent::Pay {
                    results.insert(d.cid, d.item.unwrap());
                }
            }
        }
        let stats = life.cafe_diagnostics();
        println!("seed {seed} {stats:?} choices {results:?}");
        assert!(stats.visits > 0 && stats.payments > 0 && stats.served > 0);
        assert!(stats.served <= stats.payments && stats.payments <= stats.orders);
        (stats, results.into_iter().collect())
    }

    #[test]
    fn autonomous_cafe_multiple_seeds() {
        let first = scenario(5);
        assert_eq!(first, scenario(5));
        assert_ne!(first.1, scenario(19).1);
        assert_ne!(first.1, scenario(71).1);
    }

    #[test]
    fn a_better_offer_can_replace_an_errand_but_never_a_shift_or_a_shared_trip() {
        use crate::life::ScheduleBlock;
        use std::sync::Arc;

        for (original, on_duty, together, switch) in [
            ([240.0, 3.0], false, false, true),
            ([9.0, 3.0], false, false, false),
            ([240.0, 3.0], true, false, false),
            ([240.0, 3.0], false, true, false),
        ] {
            let (net, mut life, vid) = town(5);
            life.sync_cafe_mode(0.);
            life.citizens.truncate(1);
            let mut far = life.places.get(0).unwrap().clone();
            far.building_id = "other".into();
            far.door.pos = original;
            far.centroid = original;
            let far = Arc::make_mut(&mut life.places).push_place(far);
            life.open_shift(vid, 0, [0.4, 1.0]);
            let (cid, home) = (life.citizens[0].id, life.citizens[0].home_place);
            let c = &mut life.citizens[0];
            c.profile.is_unhoused = false;
            c.profile.age_group = AgeGroup::Adult;
            c.materialized = true;
            c.dog = None;
            c.favorite_cafe = far;
            c.active_block = 0;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: if on_duty { far } else { home },
                place_kind: if on_duty { PlaceKind::Cafe } else { PlaceKind::Home },
                is_cashier_shift: on_duty,
                is_dog_walk: false,
            }];
            c.last_social.partner_id = if together { 72 } else { ID_NONE };
            c.pos = [8., 3.];
            let start = c.pos;
            life.begin_trip_to(&net, 0, far, PlaceKind::Cafe, original);
            let a = life.cafe_decisions.account(&life.citizens[0], 0, life.seed);
            a.available_at = 0.;
            a.decision.fatigue = 1.;
            a.decision.hunger = 1.;
            a.decision.balance_cents = 750;
            life.consider_visits(&net, &[(vid, 0)], 9.);
            let c = &life.citizens[0];
            assert_eq!(c.pos, start);
            assert!(bound_for(c, if switch { 0 } else { far }));
            assert_eq!(life.after_exit.get(&cid).map(|back| back.0), switch.then_some(home));
            assert_eq!(life.cafe_diagnostics().changed_minds, u64::from(switch));
            assert_eq!(life.cafe_diagnostics().payments, 0);
        }
    }

    #[test]
    fn crowded_counter_keeps_pickup_clear_and_serves_the_waiting_line() {
        let (net, mut life, vid) = town(5);
        let mut pending = BTreeMap::new();
        let mut collected = 0;
        let mut simultaneous = false;
        for tick in 0..8_000 {
            step(&mut life, &net, tick, 9.0);
            let v = life.venues.get(vid).unwrap();
            let counter = v.counter.as_ref().unwrap();
            let pickup = v
                .slots
                .iter()
                .find(|s| s.kind == SmartSlotKind::CafePickup && s.group == 0)
                .unwrap();
            for s in v
                .slots
                .iter()
                .filter(|s| s.kind == SmartSlotKind::CafePickup && s.group == 1 && !s.is_free())
            {
                assert!(
                    (s.pos[0] - pickup.pos[0]).hypot(s.pos[2] - pickup.pos[2]) >= 0.75,
                    "guest {} obstructed collection",
                    s.occupant
                );
            }
            simultaneous |= counter.ready.len() > 1;
            for cup in &counter.ready {
                let since = *pending.entry(cup.guest).or_insert(tick);
                assert!(
                    tick - since < 1_800,
                    "guest {} could not collect a ready cup",
                    cup.guest
                );
            }
            pending.retain(|guest, _| {
                if counter.is_ready(*guest) {
                    return true;
                }
                if life
                    .cafe_decision(*guest)
                    .is_some_and(|d| d.outcome == CafeOutcome::Served)
                {
                    collected += 1;
                }
                false
            });
            for d in life.active_cafe_decisions() {
                if let CitizenLeg::InVenue {
                    stage: VenueStage::CafeWait,
                    slot_id,
                    ..
                } = life.citizens[d.actor_index].leg
                {
                    assert_eq!(
                        v.slots[slot_id.expect("a paid guest needs a standing place") as usize]
                            .occupant,
                        d.cid
                    );
                }
            }
        }
        assert!(
            simultaneous && collected > 2,
            "counter did not clear its backlog"
        );
    }

    // Continue the same morning with new arrivals enabled. Track only
    // orders already paid at the cutoff, including an in-flight grasp.
    fn finish_open_service(
        net: &Network, life: &mut LifeSim, vid: VenueId, seed: u32, hz: u64,
        waiting: &BTreeMap<u32, u64>,
    ) {
        let start = 800 * hz;
        let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
        let mut open = BTreeMap::new();
        for cup in counter.ordered.iter().chain(&counter.making).chain(&counter.ready) {
            if cup.guest == ID_NONE { continue; }
            let d = life.cafe_decision(cup.guest).unwrap();
            let ticket = (d.actor_index, d.balance_cents, waiting.get(&d.cid).copied());
            assert!(open.insert(d.cid, ticket).is_none(), "two cups for one charge");
        }
        for d in life.active_cafe_decisions().filter(|d| d.venue == vid && !d.staff) {
            let c = &life.citizens[d.actor_index];
            if c.held_prop == HeldPropKind::CoffeeCup
                && matches!(c.leg, CitizenLeg::InVenue {stage: VenueStage::CafePickup, ..})
            {
                assert!(open.insert(d.cid, (d.actor_index, d.balance_cents, Some(start))).is_none());
            }
        }
        let before = life.cafe_diagnostics();
        let count = open.len() as u64;
        assert_eq!(
            before.payments, before.collected + before.abandoned_before_ready
                + before.abandoned_ready + count, "seed {seed}: unaccounted payment"
        );
        for tick in start..start + 300 * hz {
            if open.is_empty() { break; }
            let time = tick as f64 / hz as f64;
            life.step(net, &Fleet::default(), [0.; 2], 9. + time / 3600., time, 1. / hz as f64, &[]);
            let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
            open.retain(|&id, (idx, cents, ready)| {
                if counter.ordered.iter().chain(&counter.making).any(|cup| cup.guest == id) {
                    return true;
                }
                if counter.is_ready(id) {
                    let since = *ready.get_or_insert(tick);
                    assert!(tick - since < 180 * hz, "seed {seed}: waiting for guest {id}");
                    return true;
                }
                let c = &life.citizens[*idx];
                assert_eq!(c.id, id);
                assert_eq!(c.held_prop, HeldPropKind::CoffeeCup, "seed {seed}: guest {id}");
                assert_eq!(life.cafe_decisions.accounts[&id].decision.balance_cents, *cents);
                if matches!(c.leg, CitizenLeg::InVenue { stage: VenueStage::CafePickup, .. }) {
                    return true;
                }
                eprintln!("settled hz={hz} seed={seed} guest={id} tick={tick} ready={}", ready.unwrap());
                false
            });
        }
        assert!(open.is_empty(), "seed {seed}: outstanding {open:?}");
        assert!(life.cafe_diagnostics().collected >= before.collected + count);
    }

    // Track the destination of each finished drink separately from sales.
    // A morning may end with paid orders still being made at the counter.
    fn sample_service(seeds: &[u32], hz: u64) {
        let mut visit_counts = std::collections::BTreeSet::new();
        let mut conversation_counts = std::collections::BTreeSet::new();
        let mut choices = [false; 2];
        for &seed in seeds {
            let (net, mut life, vid) = town(seed);
            let mut waiting = BTreeMap::new();
            let mut collected = 0;
            let mut ready = 0;
            let mut longest = 0;
            for tick in 0..800 * hz {
                let time = tick as f64 / hz as f64;
                life.step(
                    &net, &Fleet::default(), [0.; 2], 9. + time / 3600.,
                    time, 1. / hz as f64, &[],
                );
                let v = life.venues.get(vid).unwrap();
                let counter = v.counter.as_ref().unwrap();
                for cup in &counter.ready {
                    if let std::collections::btree_map::Entry::Vacant(entry) = waiting.entry(cup.guest) {
                        entry.insert(tick);
                        ready += 1;
                        let d = life.cafe_decision(cup.guest).expect("an identifiable owner");
                        assert_eq!(d.cid, cup.guest);
                        choices[usize::from(cup.milk)] = true;
                    }
                }
                waiting.retain(|guest, since| {
                    let delay = tick - *since;
                    assert!(delay < 180 * hz, "seed {seed}: guest {guest} cannot collect");
                    if counter.is_ready(*guest) {
                        return true;
                    }
                    let d = life.cafe_decision(*guest).expect("guest lost at handoff");
                    assert_eq!(d.outcome, CafeOutcome::Served, "seed {seed}: guest {guest}");
                    collected += 1;
                    longest = longest.max(delay);
                    eprintln!("pickup hz={hz} seed={seed} guest={guest} ready={since} ticks={delay}");
                    false
                });
            }
            let d = life.cafe_diagnostics();
            let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
            let open = counter.ordered.len()
                + usize::from(counter.making.is_some_and(|c| c.guest != ID_NONE));
            assert!(d.served <= d.payments && d.payments <= d.orders);
            assert_eq!(ready, d.served);
            assert_eq!(d.payments, d.served + open as u64 + d.abandoned_before_ready, "seed {seed}");
            assert_eq!(ready, collected + waiting.len() as u64);
            assert!(d.collected <= collected, "seed {seed}: duplicate handoff");
            assert!(collected > 2, "seed {seed}: no sustained service");
            visit_counts.insert(d.visits);
            conversation_counts.insert(d.conversations);
            eprintln!(
                "morning hz={hz} seed={seed} retrieved={collected} ready={} in_progress={open} longest_ticks={longest} {d:?}",
                waiting.len()
            );
            finish_open_service(&net, &mut life, vid, seed, hz, &waiting);
        }
        assert_eq!(choices, [true; 2], "a varied menu");
        assert!(visit_counts.len() > 1 && conversation_counts.len() > 1);
    }

    #[test]
    fn independent_mornings_have_distinct_visits_and_account_for_finished_drinks() {
        sample_service(&[
            5, 19, 71, 14, 921, 881, 71_819, 72, 109, 85, 64, 87, 20, 470, 32, 335,
            39, 15, 99, 174, 2001, 53, 269, 49, 10, 11, 12, 3, 6, 9,
        ], 10);
    }

    #[test]
    fn fixed_rate_mornings_preserve_ownership_and_choice() {
        sample_service(&[5, 19, 71, 14, 921, 881, 71_819], 60);
    }

    #[test]
    fn a_temporarily_occupied_pickup_releases_both_paid_drinks_to_their_owners() {
        let (net, mut life, vid) = town(5);
        let blocker = 98_765;
        let mut reservation = None;
        let mut ready = BTreeMap::new();
        let mut backlog = Vec::new();
        let mut collected = Vec::new();
        for tick in 0..8_000 {
            step(&mut life, &net, tick, 9.0);
            // Another occupant has the collection point while staff take
            // and make orders. Free it when two owners need the same space.
            let v = life.venues.get_mut(vid).unwrap();
            if reservation.is_none() && backlog.is_empty() {
                reservation = v.claim_in_group(SmartSlotKind::CafePickup, 0, blocker);
                assert!(reservation.is_some());
            }
            let counter = v.counter.as_ref().unwrap();
            for cup in &counter.ready {
                let since = *ready.entry(cup.guest).or_insert(tick);
                assert!(tick - since < 1_800, "cup for {} did not clear", cup.guest);
            }
            if let Some(slot) = reservation && counter.ready.len() > 1 {
                backlog.extend(counter.ready.iter().map(|cup| cup.guest));
                v.release_slot(slot, blocker);
                reservation = None;
            }
            let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
            ready.retain(|guest, _| {
                if counter.is_ready(*guest) {
                    return true;
                }
                let decision = life.cafe_decision(*guest).unwrap();
                assert_eq!(decision.outcome, CafeOutcome::Served, "{guest}: {decision:?}");
                collected.push(*guest);
                false
            });
            if !backlog.is_empty() && collected.len() >= 3 {
                assert!(backlog.iter().all(|id| collected.contains(id)));
                assert_ne!(collected[0], collected[1]);
                return;
            }
        }
        panic!("no recovery after simultaneous demand for the collection point");
    }

    #[test]
    fn completed_breaks_release_seats_and_rejoin_daily_life() {
        for seed in [5, 19, 71] {
            let (net, mut life, vid) = town(seed);
            let mut sippers = std::collections::BTreeSet::new();
            let mut finished = std::collections::BTreeSet::new();
            let mut checking = BTreeMap::new();
            let mut put_away = 0u32;
            for tick in 0..9_000 {
                step(&mut life, &net, tick, 9.0);
                for d in life.active_cafe_decisions() {
                    if d.intent == CafeIntent::Drink {
                        sippers.insert(d.cid);
                    }
                    if d.intent == CafeIntent::Phone {
                        let start = *checking.entry(d.cid).or_insert(tick);
                        assert!(
                            tick - start < 275,
                            "phone never put away by {} tick={tick} d={d:?} leg={:?}",
                            d.cid,
                            life.citizens[d.actor_index].leg
                        );
                    } else if checking.remove(&d.cid).is_some() {
                        put_away += 1;
                    }
                    if sippers.contains(&d.cid)
                        && d.intent == CafeIntent::Leave
                        && d.outcome == CafeOutcome::Served
                        && life.cafe_decisions.accounts[&d.cid].sips_left == 0
                    {
                        finished.insert(d.cid);
                    }
                }
                if finished.iter().any(|&cid| !life.cafe_active(cid)) && put_away > 0 {
                    break;
                }
            }
            let cafe = life.venues.get(vid).unwrap();
            let gone = finished
                .iter()
                .filter(|&&id| !life.cafe_active(id))
                .copied()
                .collect::<Vec<_>>();
            println!("seed {seed} paid, drank and departed {gone:?}, phones put away {put_away}");
            assert!(!gone.is_empty());
            assert!(put_away > 0);
            for cid in gone {
                assert_eq!(
                    life.cafe_decision(cid).unwrap().outcome,
                    CafeOutcome::Departed
                );
                assert!(cafe.slots.iter().all(|s| s.occupant != cid));
                assert!(
                    !matches!(life.citizens[life.cafe_decision(cid).unwrap().actor_index].leg, CitizenLeg::InVenue { venue_id, .. } if venue_id == vid)
                );
            }
        }
    }

    #[test]
    fn the_followed_guest_gets_planner_time_without_skipping_the_line() {
        let (mut life, first) = queued_guest();
        let c = &mut life.citizens[1];
        let id = c.id;
        c.materialized = true;
        c.walker_id = 124;
        let v = life.venues.get_mut(first.venue).unwrap();
        let (_, slot) = v.join_checkout_queue(id, 1, 90.).unwrap();
        let pos = v.slots[slot as usize].pos;
        c.leg = crate::cafe::in_cafe(v.id, 0, VenueStage::CheckoutQueue, Some(slot), 0.);
        c.pos = [pos[0], pos[2]];
        let a = life.cafe_decisions.account(c, 1, life.seed);
        a.begin(1, v, false, 0., c.held_prop);
        a.decision.slot = Some(slot);
        a.decision.balance_cents = 900;
        a.change(CafeIntent::Queue, CafeOutcome::Pending);
        let places = |s: &LifeSim| {
            let v = s.venues.get(first.venue).unwrap();
            [v.checkout_slot_for(first.cid), v.checkout_slot_for(id)]
        };
        let line = places(&life);
        assert_eq!(life.next_menu_offer(9.).unwrap().0, first);
        assert!(life.follow_citizen(Some(id)));
        let (watched, _) = life.next_menu_offer(9.).unwrap();
        assert_eq!(watched.cid, id);
        life.mark_menu_attempt(watched);
        assert_eq!(life.next_menu_offer(9.).unwrap().0, first);
        assert_eq!(places(&life), line);
        assert_eq!(life.cafe_diagnostics().orders, 0);
        assert_eq!(life.cafe_diagnostics().payments, 0);
    }

    #[test]
    fn a_menu_choice_is_rechecked_against_the_guest_and_the_live_menu() {
        let (mut life, offer) = queued_guest();
        let cid = offer.cid;
        assert!(!life.accept_menu_choice(offer, 2));
        assert!(life.set_cafe_balance(cid, 800));
        assert!(!life.accept_menu_choice(offer, 1));
        assert!(life.set_cafe_balance(cid, 900));
        assert!(life.set_cafe_stock(offer.venue, MenuItem::Cappuccino, 0));
        assert!(life.next_menu_offer(9.).is_none());
        assert!(!life.accept_menu_choice(offer, 1));
        assert!(life.set_cafe_stock(offer.venue, MenuItem::Cappuccino, 48));
        life.citizens[0].walker_id += 1;
        assert!(!life.accept_menu_choice(offer, 1));
        life.citizens[0].walker_id -= 1;
        assert!(life.interrupt_cafe(cid));
        assert!(!life.accept_menu_choice(offer, 1));
        life.finish_cafe_visit(cid);
        assert!(!life.accept_menu_choice(offer, 1));
    }

    #[test]
    fn only_a_current_preference_can_change_the_native_order() {
        for stale in [false, true] {
            let (mut life, offer) = queued_guest();
            let cid = offer.cid;
            assert!(life.accept_menu_choice(offer, 1));
            assert_eq!(life.cafe_decision(cid).unwrap().item, None);
            assert_eq!(life.cafe_diagnostics().orders, 0);
            if stale {
                assert!(life.set_cafe_stock(offer.venue, MenuItem::Cappuccino, 0));
            }
            let v = life.venues.get_mut(offer.venue).unwrap();
            let c = &life.citizens[0];
            life.cafe_decisions.order(v, c);
            let a = &life.cafe_decisions.accounts[&cid];
            let quote = a.quote.unwrap();
            let item = if stale {
                MenuItem::Espresso
            } else {
                MenuItem::Cappuccino
            };
            assert_eq!(quote.item, item);
            assert_eq!(
                quote.cents,
                life.cafe_decisions.stock[&offer.venue].price(item)
            );
            assert_eq!(a.decision.balance_cents, 900);
            assert_eq!(life.cafe_decisions.model_orders, u64::from(!stale));
            assert_eq!(life.cafe_diagnostics().payments, 0);
        }
    }

    #[test]
    fn staged_drinks_preserve_the_paid_order_through_brewing_steam_and_handoff() {
        use crate::interaction::{CounterGeometry, HandAction, belonging};
        for milk in [false, true] {
            let (net, mut life, vid) = town(5);
            step(&mut life, &net, 0, 9.);
            let room = std::sync::Arc::make_mut(life.venues.get_mut(vid).unwrap().cafe.as_mut().unwrap());
            let slab = |[left, right, front, back, top]: [f64; 5]| {
                [[left, top, front], [right, top, front], [left, top, back]]
            };
            let [steam_x, steam_z, _] = room.work[Work::Steam.name()];
            let faces = [
                slab(room.solid[0]),
                slab(room.solid[1]),
                [[steam_x - 0.1, 1.2, steam_z + 0.5], [steam_x + 0.1, 1.2, steam_z + 0.5],
                    [steam_x, 1.5, steam_z + 0.5]],
            ];
            let geometry = CounterGeometry::measure(room, false, faces).unwrap();
            assert!(geometry.preparation.is_some());
            assert!(geometry.work[Work::Steam as usize].is_some());
            room.counter_geometry = Some(geometry);
            let stock = life.cafe_decisions.stock.get_mut(&vid).unwrap();
            stock.counts = if milk { [0, 40] } else { [40, 0] };
            stock.reserve = [0, 0];

            let mut guest = None;
            let mut paid_balance = None;
            let mut pause = false;
            let mut resumed = false;
            let mut held_at_brew = false;
            let mut steam_contact = false;
            let mut staged = None;
            let mut last = None::<[f64; 3]>;
            let mut maximum = 0.0f64;
            let mut handed_over = false;
            let mut collected = false;
            for tick in 1..5000 {
                step(&mut life, &net, tick, 9.);
                let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
                let worker = counter.barista;
                if guest.is_none() && counter.work == Work::Brew {
                    guest = counter.making.map(|cup| cup.guest);
                }
                let Some(cid) = guest else { continue };
                let id = belonging(cid, Use::Carry);
                let item = life.interactions.get(id).expect("paid cup must stay in the room");
                let account = &life.cafe_decisions.accounts[&cid];
                assert!(account.paid);
                assert_eq!(*paid_balance.get_or_insert(account.decision.balance_cents), account.decision.balance_cents);
                assert_eq!(account.decision.item == Some(MenuItem::Cappuccino), milk);
                let mut out = crate::output::AgentBuffer::default();
                life.write_output(&mut out, [0.; 2]);
                let staff = out.npc_rich.iter().find(|r| r.citizen_id == worker).unwrap();
                let owner = out.npc_rich.iter().find(|r| r.citizen_id == cid).unwrap();
                let visible = |r: &crate::output::NpcRichState| {
                    usize::from(r.held_prop == HeldPropKind::CoffeeCup) + usize::from(r.set_down[0].is_finite())
                };
                assert_eq!(visible(staff) + visible(owner), 1, "tick {tick}");
                if let Some(before) = last.replace(item.point) {
                    let motion = item.point.into_iter().zip(before).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
                    assert!(motion <= 0.100001,
                        "tick {tick}, {:?}, {:?}: cup moved {motion} m from {before:?} to {:?}",
                        counter.work, account.decision.intent, item.point);
                    maximum = maximum.max(motion);
                }
                if item.owner == Some(worker) && item.occupant.is_none() {
                    assert_eq!(counter.work, Work::Brew);
                    assert_eq!(staff.set_down, item.point.map(|p| p as f32));
                    assert_eq!(*staged.get_or_insert(item.point), item.point);
                    let pose = staff.interaction.unwrap();
                    if life.cafe_decision(worker).unwrap().interrupted {
                        assert!(pose.hand.is_none());
                    } else if let Some(hand) = pose.hand.filter(|h| h.object_id == id && h.weight > 0.95) {
                        assert_eq!(hand.action, HandAction::Grip);
                        assert_eq!(hand.point, staff.set_down);
                        if !pause {
                            assert!(life.interrupt_cafe(worker));
                            pause = true;
                        } else {
                            resumed = true;
                        }
                    }
                } else if item.owner == Some(worker) {
                    assert_eq!(item.occupant, Some(worker));
                    assert_eq!(staff.held_prop, HeldPropKind::CoffeeCup);
                    let pose = staff.interaction.unwrap();
                    let carrying = pose.carry.or(pose.hand).unwrap();
                    assert_eq!(carrying.object_id, id);
                    assert!(!carrying.left);
                    held_at_brew |= counter.work == Work::Brew;
                    if counter.work == Work::Steam && let Some(other) = pose.hand.filter(|h| h.left) {
                        assert_eq!(other.action, HandAction::Press);
                        assert_eq!(pose.carry.unwrap().object_id, id);
                        steam_contact = true;
                    }
                } else {
                    assert_eq!(item.owner, Some(cid));
                    if item.occupant == Some(cid) {
                        assert_eq!(owner.held_prop, HeldPropKind::CoffeeCup);
                        assert!(!counter.is_ready(cid));
                        assert_eq!(life.interactions.on_surface(id), None);
                        let decision = life.cafe_decision(cid).unwrap();
                        if decision.intent == CafeIntent::Collect {
                            let hand = owner.interaction.unwrap().hand.unwrap();
                            assert_eq!(hand.object_id, id);
                            assert_eq!(hand.point, item.point.map(|p| p as f32));
                            continue;
                        }
                        collected = true;
                        break;
                    }
                    assert_eq!(owner.set_down, item.point.map(|p| p as f32));
                    handed_over = true;
                }
            }
            assert!(staged.is_some() && pause && resumed && held_at_brew && handed_over && collected);
            assert_eq!(steam_contact, milk);
            assert!(maximum <= 0.100001, "cup travelled {maximum} m in one 0.1 s step");
        }
    }

    #[test]
    fn clean_counter_attendant_keeps_the_mark_and_looks_at_a_present_guest() {
        use crate::interaction::HandAction;
        let (net, mut life, vid) = town(5);
        let mut guest = life.citizens[1].clone();
        life.citizens.clear();
        step(&mut life, &net, 0, 9.0);
        let worker = life.venues.get(vid).unwrap().counter.as_ref().unwrap().barista;
        let mut wiped = false;
        let mut settled = None;
        let frames = (Work::Wipe.seconds() * 4.0 / 0.1) as u64;
        for tick in 1..=frames {
            step(&mut life, &net, tick, 9.0);
            let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
            let decision = life.cafe_decision(worker).unwrap();
            let actor = &life.citizens[decision.actor_index];
            let pose = life.interaction_pose(actor, [0.; 2]).unwrap();
            if counter.attending() {
                assert!(pose.hand.is_none());
                assert_eq!(actor.speed, 0.);
                assert_eq!(decision.intent, CafeIntent::Work);
                let stable = (decision.revision, decision.slot, actor.pos);
                assert_eq!(*settled.get_or_insert(stable), stable);
            } else {
                assert!(settled.is_none(), "cleaning restarted without new work");
                wiped |= pose.hand.is_some_and(|hand| hand.action == HandAction::Sweep);
            }
        }
        assert!(wiped && settled.is_some());
        let v = life.venues.get_mut(vid).unwrap();
        let slot = v.claim_in_group(SmartSlotKind::CafePickup, 1, guest.id).unwrap();
        let pos = v.slots[slot as usize].pos;
        guest.materialized = true;
        guest.pos = [pos[0], pos[2]];
        guest.y = v.floor_y;
        guest.leg = super::super::in_cafe(vid, 0, VenueStage::CafeWait, Some(slot), 0.);
        let expected = crate::cafe_life::partner_eye(&guest, v.floor_y).map(|v| v as f32);
        let guest_idx = life.citizens.len();
        life.citizens.push(guest);
        life.arrive_at_cafe(guest_idx, vid);
        let worker_idx = life.cafe_decision(worker).unwrap().actor_index;
        let pose = life.interaction_pose(&life.citizens[worker_idx], [0.; 2]).unwrap();
        assert_eq!(pose.look_at, Some(expected));
        assert!(pose.hand.is_none());
        assert!(life.cafe_decision(worker).unwrap().partner.is_none());

        life.citizens[guest_idx].materialized = false;
        assert!(life.interaction_pose(&life.citizens[worker_idx], [0.; 2]).unwrap().look_at.is_none());
        life.citizens[guest_idx].materialized = true;
        assert!(life.interrupt_cafe(worker));
        let pause = life.interaction_pose(&life.citizens[worker_idx], [0.; 2]).unwrap();
        assert!(pause.hand.is_none() && pause.look_at.is_none());
        let guest_id = life.citizens[guest_idx].id;
        life.finish_cafe_visit(guest_id);
        life.venues.get_mut(vid).unwrap().release_slot(slot, guest_id);
        life.citizens.truncate(guest_idx);
        for tick in frames + 1..=frames + 50 {
            step(&mut life, &net, tick, 9.0);
        }
        assert!(!life.resident_interrupted(worker));
        assert!(life.venues.get(vid).unwrap().counter.as_ref().unwrap().attending());
        assert!(life.interaction_pose(&life.citizens[worker_idx], [0.; 2]).unwrap().hand.is_none());
    }

    #[test]
    fn attendant_responds_to_new_upkeep_and_orders_without_crediting_idle_time() {
        let (net, mut life, vid) = town(5);
        life.citizens.clear();
        step(&mut life, &net, 0, 9.0);
        let book = &mut life.cafe_decisions;
        let v = life.venues.get_mut(vid).unwrap();
        let opening = v.counter.as_ref().unwrap().left;
        assert_eq!(v.counter.as_ref().unwrap().work, Work::Wipe);
        assert!(opening > 0.);
        book.work(v, opening);
        assert!(v.counter.as_ref().unwrap().attending());
        book.stock.get_mut(&vid).unwrap().dirty = 1;
        book.work(v, 0.1);
        assert_eq!(v.counter.as_ref().unwrap().left, Work::Wipe.seconds());
        assert_eq!(book.stock[&vid].dirty, 1);
        book.work(v, Work::Wipe.seconds());
        assert_eq!(book.stock[&vid].dirty, 0);
        assert!(v.counter.as_ref().unwrap().attending());

        let stock = book.stock.get_mut(&vid).unwrap();
        stock.counts[0] = 0;
        stock.reserve[0] = 3;
        assert!(book.work(v, 0.1).is_some());
        assert_eq!(v.counter.as_ref().unwrap().work, Work::Stock);
        assert_eq!(v.counter.as_ref().unwrap().left, Work::Stock.seconds());
        book.work(v, Work::Stock.seconds());
        assert!(v.counter.as_ref().unwrap().attending());
        assert_eq!(book.stock[&vid].counts[0], 3);
        assert_eq!(book.stock[&vid].reserve[0], 0);
        v.counter.as_mut().unwrap().at_till = Some(71);
        assert!(book.work(v, 0.1).is_some());
        assert_eq!(v.counter.as_ref().unwrap().work, Work::Order);
        assert_eq!(v.counter.as_ref().unwrap().left, Work::Order.seconds());
    }

    #[test]
    fn measured_stock_contact_releases_on_interruption_and_resumes_at_the_same_fixture() {
        use crate::interaction::{CounterGeometry, HandAction};
        let (net, mut life, vid) = town(5);
        life.citizens.clear();
        step(&mut life, &net, 0, 9.0);
        let v = life.venues.get_mut(vid).unwrap();
        let worker = v.counter.as_ref().unwrap().barista;
        let room = std::sync::Arc::make_mut(v.cafe.as_mut().unwrap());
        let [x, z, _] = room.work[Work::Stock.name()];
        let [left, right, front, back, top] = room.solid[0];
        let face = z + 0.61;
        let measured = CounterGeometry::measure(room, false, [
            [[left, top, front], [right, top, front], [left, top, back]],
            [[x - 0.07, 0.95, face], [x + 0.07, 0.95, face], [x, 1.13, face]],
            // This rear panel must not be selected through the first one.
            [[x - 0.07, 0.95, face + 0.06], [x + 0.07, 0.95, face + 0.06], [x, 1.13, face + 0.06]],
        ]).unwrap();
        let (target, _) = measured.work[Work::Stock as usize].unwrap();
        assert!((target[2] - 0.61).abs() < 1e-8);
        room.counter_geometry = Some(measured);
        let stock = life.cafe_decisions.stock.get_mut(&vid).unwrap();
        stock.counts = [0, 1];
        stock.reserve = [7, 0];

        let mut stopped = None;
        let mut saw_pause = false;
        let mut resumed = false;
        let mut released = false;
        for frame in 1..850 {
            step(&mut life, &net, frame, 9.0);
            let v = life.venues.get(vid).unwrap();
            let counter = v.counter.as_ref().unwrap();
            if counter.work != Work::Stock {
                continue;
            }
            let actor = &life.citizens[life.cafe_decision(worker).unwrap().actor_index];
            let pose = life.interaction_pose(actor, [0.; 2]).unwrap();
            if let Some(left) = stopped && life.cafe_decision(worker).unwrap().interrupted {
                assert_eq!(counter.left, left);
                assert!(pose.hand.is_none());
                saw_pause = true;
                continue;
            }
            if let Some(hand) = pose.hand {
                let station = v.slots.iter().find(|s| {
                    s.kind == SmartSlotKind::CafeCounter && s.group == Work::Stock as u16
                }).unwrap();
                assert_eq!(hand.action, HandAction::Press);
                assert_eq!(hand.object_id, fixture(vid, station.id));
                assert!(actor.speed <= 0.08);
                let expected = [
                    station.pos[0] + station.heading.sin() * target[2],
                    station.pos[1] + target[1],
                    station.pos[2] + station.heading.cos() * target[2],
                ];
                assert!(
                    hand.point.into_iter().zip(expected).all(|(a, b)| (f64::from(a) - b).abs() < 1e-5),
                    "stock tick {frame}: actual {:?}, expected {expected:?}, registered {:?}",
                    hand.point, life.interactions.get(hand.object_id)
                );
                if hand.weight >= 0.99 && stopped.is_none() {
                    stopped = Some(counter.left);
                    assert!(life.interrupt_cafe(worker));
                } else if saw_pause && hand.weight >= 0.99 {
                    resumed = true;
                }
            } else if resumed && counter.left > 1. {
                released = true;
            }
        }
        assert!(saw_pause && resumed && released);
        assert_eq!(life.cafe_decisions.stock[&vid].counts, [7, 1]);
    }

    #[test]
    fn stock_work_transfers_only_available_reserves_and_pauses_before_completion() {
        let (net, mut life, vid) = town(5);
        life.citizens.clear();
        step(&mut life, &net, 0, 9.0);
        let worker = life
            .venues
            .get(vid)
            .unwrap()
            .counter
            .as_ref()
            .unwrap()
            .barista;
        let stock = life.cafe_decisions.stock.get_mut(&vid).unwrap();
        stock.counts = [0, 1];
        stock.reserve = [7, 0];
        let mut stopped = None;
        let mut completed = false;
        for frame in 1..850 {
            step(&mut life, &net, frame, 9.0);
            let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
            let stock = &life.cafe_decisions.stock[&vid];
            let left = counter.left;
            let work = counter.work;
            assert_eq!(stock.counts[0] + stock.reserve[0], 7);
            assert_eq!(stock.counts[1], 1);
            if let Some((at, remaining)) = stopped
                && frame <= at + 8
            {
                assert_eq!(left, remaining);
                assert_eq!(stock.counts[0], 0);
            }
            if stock.counts[0] == 7 {
                assert_eq!(stock.reserve, [0, 0]);
                completed = true;
            }
            if stopped.is_none() && work == Work::Stock && left < 10.0 {
                assert!(life.interrupt_cafe(worker));
                stopped = Some((frame, left));
            }
        }
        assert!(stopped.is_some() && completed);
        let stock = &life.cafe_decisions.stock[&vid];
        assert_eq!(stock.counts, [7, 1]);
        assert!(life.set_cafe_stock(vid, MenuItem::Espresso, 0));
        let stock = &life.cafe_decisions.stock[&vid];
        assert!(!stock.needs_stock());
    }

    #[test]
    fn interrupted_opening_tasks_do_not_credit_stock_or_cleaning() {
        let (net, mut life, vid) = town(5);
        life.citizens.clear();
        step(&mut life, &net, 0, 9.0);
        let book = &mut life.cafe_decisions;
        let stock = book.stock.get_mut(&vid).unwrap();
        stock.counts = [0, 1];
        stock.reserve = [7, 0];
        stock.dirty = 2;
        let v = life.venues.get_mut(vid).unwrap();
        let counter = v.counter.as_mut().unwrap();
        counter.work = Work::Stock;
        counter.left = 4.0;
        counter.at_till = Some(71);
        assert!(book.work(v, 0.1).is_some());
        assert_eq!(v.counter.as_ref().unwrap().work, Work::Order);
        assert_eq!(book.stock[&vid].counts, [0, 1]);
        assert_eq!(book.stock[&vid].reserve, [7, 0]);
        let counter = v.counter.as_mut().unwrap();
        counter.work = Work::Wipe;
        counter.left = 3.0;
        assert!(book.work(v, 0.1).is_some());
        assert_eq!(book.stock[&vid].dirty, 2);
    }

    #[test]
    fn cafe_rechecks_stock_and_funds_before_payment() {
        for shortage in [false, true] {
            let (net, mut life, vid) = town(5);
            let mut guest = None;
            for tick in 0..2_400 {
                step(&mut life, &net, tick, 9.0);
                if guest.is_none() {
                    let order = life
                        .active_cafe_decisions()
                        .find(|d| d.intent == CafeIntent::Order)
                        .map(|d| (d.cid, d.item.unwrap()));
                    if let Some((id, item)) = order {
                        guest = Some(id);
                        if shortage {
                            assert!(life.set_cafe_stock(vid, item, 0));
                        } else {
                            assert!(life.set_cafe_balance(id, 0));
                        }
                    }
                }
                if let Some(id) = guest {
                    let a = &life.cafe_decisions.accounts[&id];
                    assert!(!a.paid, "a rejected order was charged");
                    let stats = life.cafe_diagnostics();
                    if (shortage && stats.unavailable > 0)
                        || (!shortage && stats.insufficient_funds > 0)
                    {
                        println!("shortage {shortage} {stats:?}");
                        assert!(a.quote.is_none());
                        break;
                    }
                }
            }
            let stats = life.cafe_diagnostics();
            assert!(guest.is_some());
            assert!(if shortage {
                stats.unavailable > 0
            } else {
                stats.insufficient_funds > 0
            });
        }
    }

    #[test]
    fn cafe_interruptions_resume_without_duplicate_charges() {
        let (net, mut life, _) = town(5);
        let mut interrupted = None;
        for tick in 0..4_000 {
            step(&mut life, &net, tick, 9.0);
            if interrupted.is_none() {
                let guest = life
                    .active_cafe_decisions()
                    .find(|d| d.intent == CafeIntent::Pay)
                    .map(|d| (d.cid, d.balance_cents));
                if let Some((id, balance)) = guest {
                    assert!(life.interrupt_cafe(id));
                    assert!(!life.interrupt_cafe(id));
                    assert!(life.cafe_decision(id).unwrap().interrupted);
                    interrupted = Some((id, balance));
                }
            }
            if let Some((id, balance)) = interrupted {
                let d = life.cafe_decision(id).unwrap();
                assert_eq!(d.balance_cents, balance);
                if !d.interrupted && d.intent == CafeIntent::Collect {
                    break;
                }
            }
        }
        let stats = life.cafe_diagnostics();
        println!("interruption {stats:?}");
        assert!(interrupted.is_some());
        assert_eq!((stats.interruptions, stats.resumed), (1, 1));
    }

    #[test]
    fn closed_cafe_respects_commitments() {
        let (net, mut life, vid, _) = town_seed(20.0, 5);
        life.enable_cafe_life = true;
        let id = life
            .citizens
            .iter()
            .find(|c| c.profile.age_group == AgeGroup::Adult)
            .unwrap()
            .id;
        assert!(life.follow_citizen(Some(id)));
        assert_eq!(life.followed_citizen(), Some(id));
        assert!(life.follow_citizen(None));
        // Start in the evening block before issuing an independent trip.
        step(&mut life, &net, 0, 20.0);
        assert!(life.dispatch_citizen_to(&net, id, 0));
        for tick in 1..1_500 {
            step(&mut life, &net, tick, 20.0);
        }
        let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
        assert_eq!(counter.day, Day::Shut);
        assert_eq!(counter.served, 0);
        assert!(life.active_cafe_decisions().next().is_none());
        assert!(life.cafe_diagnostics().closed > 0);
    }

    #[test]
    fn arrivals_behind_a_guest_cannot_extend_their_wait_estimate() {
        let (_net, mut life, vid) = town(5);
        let v = life.venues.get_mut(vid).unwrap();
        let front = 100_000;
        let waiting = front + 1;
        assert!(v.join_checkout_queue(front, 1, 65.).is_some());
        assert!(v.join_checkout_queue(waiting, 1, 65.).is_some());
        let first = demand_ahead(v, Some(waiting));
        assert!(first > 0.);
        for next in [front + 2, front + 3] {
            assert!(v.join_checkout_queue(next, 1, 65.).is_some());
            assert_eq!(demand_ahead(v, Some(waiting)), first);
            assert!(demand_ahead(v, Some(next)) > first);
        }
        v.leave_checkout(front);
        v.step(0.1, &[], &mut Vec::new());
        assert_eq!(demand_ahead(v, Some(waiting)), 0.);
        assert!(demand(v) > first);
    }

    #[test]
    fn service_respects_seat_and_queue_capacity() {
        let (net, mut life, vid) = town(5);
        // Occupy the chairs through the venue's own claim interface. The guests
        // still approach the till and pay for a drink they can take away.
        let v = life.venues.get_mut(vid).unwrap();
        let mut chairs = 0;
        while v
            .claim_free_slot(SmartSlotKind::CafeSeat, 10_000 + chairs, 0)
            .is_some()
        {
            chairs += 1;
        }
        for tick in 0..4_000 {
            step(&mut life, &net, tick, 9.0);
            if life.cafe_diagnostics().no_seats > 0 {
                break;
            }
        }
        let stats = life.cafe_diagnostics();
        println!("occupied chairs {chairs} {stats:?}");
        assert!(stats.served > 0 && stats.no_seats > 0);
        let v = life.venues.get(vid).unwrap();
        assert!(
            v.slots
                .iter()
                .filter(|s| s.kind == SmartSlotKind::CafeSeat)
                .all(|s| s.occupant >= 10_000)
        );
        let (net, mut life, vid) = town(5);
        let v = life.venues.get_mut(vid).unwrap();
        let mut line = 0;
        while v.join_checkout_queue(20_000 + line, 1, 1_000.0).is_some() {
            line += 1;
        }
        for tick in 0..2_000 {
            step(&mut life, &net, tick, 9.0);
            if life.cafe_diagnostics().long_queues > 0 {
                break;
            }
        }
        let stats = life.cafe_diagnostics();
        println!("full queue {line} {stats:?}");
        assert!(stats.long_queues > 0 && stats.payments == 0);
    }

    #[test]
    fn an_urgent_appointment_releases_the_guest_and_their_claims() {
        let (net, mut life, vid) = town(5);
        let mut guest = None;
        for tick in 0..2_400 {
            step(&mut life, &net, tick, 9.0);
            if guest.is_none() {
                let idx = life
                    .active_cafe_decisions()
                    .find(|d| d.intent == CafeIntent::Order)
                    .map(|d| d.actor_index);
                if let Some(idx) = idx {
                    let c = &mut life.citizens[idx];
                    c.schedule = vec![
                        crate::life::ScheduleBlock {
                            start_hour: 0.0,
                            place_id: c.home_place,
                            place_kind: PlaceKind::Home,
                            is_cashier_shift: false,
                            is_dog_walk: false,
                        },
                        crate::life::ScheduleBlock {
                            start_hour: 9.0 + (tick as f64 * 0.1 + 25.0) / 3600.0,
                            place_id: c.work_place,
                            place_kind: PlaceKind::Workplace,
                            is_cashier_shift: false,
                            is_dog_walk: false,
                        },
                    ];
                    c.active_block = 0;
                    guest = Some(c.id);
                }
            }
            if let Some(id) = guest
                && !life.cafe_active(id)
            {
                break;
            }
        }
        let id = guest.unwrap();
        let stats = life.cafe_diagnostics();
        println!("appointment {stats:?}");
        assert!(stats.early_departures > 0 && !life.cafe_active(id));
        assert!(!life.cafe_decisions.accounts[&id].paid);
        let v = life.venues.get(vid).unwrap();
        assert!(v.checkout_slot_for(id).is_none());
        assert!(v.slots.iter().all(|s| s.occupant != id));
        assert!(
            life.interactions
                .contacts()
                .all(|o| o.occupant != Some(id) && o.reserved != Some(id))
        );
    }

    #[test]
    fn outdoor_attention_respects_floors_without_requesting_foot_meshes() {
        for (feet, player, visible) in [
            (f64::NAN, 27.0, true),
            (f64::NAN, 30.0, false),
            (30.0, 30.0, true),
            (30.0, 27.0, false),
        ] {
            let (mut net, mut life, _, _) = town_seed(9., 5);
            let map = std::sync::Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
            map.elevation = Some(std::sync::Arc::new(|_| panic!("cold mesh requested")));
            map.social_level = Some(std::sync::Arc::new(|_| 27.0));
            life.citizens.truncate(1);
            life.enable_social = true;
            life.enable_routines = false;
            life.player_pos = Some([0., player, 2.]);
            let c = &mut life.citizens[0];
            let id = c.id;
            c.materialized = true;
            c.pos = [0., 0.];
            c.yaw = 0.;
            c.y = feet;
            c.leg = CitizenLeg::EnterBuilding {
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                door_normal: [0., -1.],
                timer_s: 0.,
            };
            let actions = life.step(&net, &Fleet::default(), [0., 0.], 9., 0., 1. / 60., &[]);
            assert_eq!(actions[&id].look_at_weight > 0., visible,
                "feet={feet} player={player} gaze={:?}", actions[&id]);
        }
    }

    #[test]
    fn follow_resolves_terrain_and_keeps_other_pins_outside_a_venue() {
        let (mut net, mut life, _, _) = town_seed(20.0, 5);
        let mut map = crate::navigation::WalkMap::default();
        map.elevation = Some(std::sync::Arc::new(|_| 27.25));
        net.walk_map = Some(std::sync::Arc::new(map));
        let (id, home) = (life.citizens[0].id, life.citizens[0].home_place);
        let other = life.citizens[1].id;
        life.pin_citizen(other);
        let c = &mut life.citizens[0];
        c.schedule = vec![crate::life::ScheduleBlock {
            start_hour: 0.0,
            place_id: home,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        c.active_block = 0;
        c.materialized = false;
        c.y = f64::NAN;
        c.pos = [5_000.0, 5_000.0];
        c.leg = CitizenLeg::InsidePortal {
            place_id: home,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.0,
        };
        assert!(life.follow_citizen(Some(id)));
        assert!(!life.follow_citizen(Some(ID_NONE)));
        step(&mut life, &net, 0, 20.0);
        let activity = life.followed_activity().unwrap();
        assert_eq!(activity.cid, id);
        assert_eq!(activity.position, [5_000.0, 27.25, 5_000.0]);
        assert!(activity.indoors && activity.destination == Some(home));
        assert!(life.citizens[0].materialized && life.citizens[0].y.is_nan());
        assert!(life.cafe_decision(id).is_none());
        assert!(life.follow_citizen(None));
        step(&mut life, &net, 1, 20.0);
        assert!(life.followed_activity().is_none() && !life.citizens[0].materialized);
        assert!(life.pinned_citizens.contains(&other));
        assert!(life.follow_citizen(Some(other)));
        assert!(life.follow_citizen(None));
        assert!(life.pinned_citizens.contains(&other));
    }

    #[test]
    fn switching_control_mid_transfer_keeps_one_paid_cup_and_the_original_bag() {
        for kind in [HeldPropKind::Briefcase, HeldPropKind::GroceryBag] {
            let (net, mut life, vid) = town(5);
            let mut recipient: Option<(usize, u32, u32, u64)> = None;
            let mut completed = false;
            for tick in 0..3000 {
                step(&mut life, &net, tick, 9.0);
                let now = tick as f64 * 0.1;
                if let Some((idx, id, cents, before)) = recipient {
                    let a = &life.cafe_decisions.accounts[&id];
                    assert_eq!(a.decision.balance_cents, cents);
                    let c = &life.citizens[idx];
                    assert_eq!(c.id, id);
                    if life.cafe_diagnostics().collected > before {
                        assert_eq!(life.cafe_diagnostics().collected, before + 1);
                        assert!(!life.venues.get(vid).unwrap().counter.as_ref().unwrap().is_ready(id));
                        completed = true;
                        break;
                    }
                    continue;
                }
                let Some(idx) = life.citizens.iter().position(|c| {
                    matches!(c.leg, CitizenLeg::InVenue {
                        venue_id, stage: VenueStage::CafeWait | VenueStage::CafePickup, ..
                    } if venue_id == vid)
                }) else { continue };
                let c = &life.citizens[idx];
                let id = c.id;
                let a = life.cafe_decisions.accounts.get_mut(&id).unwrap();
                if c.held_prop != HeldPropKind::CoffeeCup {
                    a.carried = kind;
                    continue;
                }
                assert!(a.paid && a.carried == kind);
                let item = a.decision.item.unwrap();
                let cents = a.decision.balance_cents;
                let before = life.cafe_diagnostics();
                assert!(!life.venues.get(vid).unwrap().counter.as_ref().unwrap().is_ready(id));
                life.enable_cafe_life = false;
                life.sync_cafe_mode(now);
                assert_eq!(life.citizens[idx].held_prop, kind);
                life.enable_cafe_life = true;
                life.sync_cafe_mode(now);
                let c = &life.citizens[idx];
                assert_eq!(c.held_prop, HeldPropKind::CoffeeCup);
                assert_eq!(life.cafe_bag(c), Some(kind));
                let d = life.cafe_decision(id).unwrap();
                assert_eq!((d.intent, d.item), (CafeIntent::Collect, Some(item)));
                assert_eq!(life.cafe_diagnostics().payments, before.payments);
                recipient = Some((idx, id, cents, before.collected));
            }
            assert!(completed, "{kind:?}: transfer did not finish after resuming");
        }
    }

    #[test]
    fn an_abandoned_paid_order_is_counted_once_at_its_actual_stage() {
        for stage in [0, 1, 2] {
            let (net, mut life, vid) = town(5);
            let mut settled = false;
            for tick in 0..3000 {
                step(&mut life, &net, tick, 9.0);
                let counter = life.venues.get_mut(vid).unwrap().counter.as_mut().unwrap();
                // A lone worker normally takes the first paid ticket
                // immediately. Also cover a ticket still in the order queue.
                if stage == 0 && counter.ordered.is_empty()
                    && let Some(cup) = counter.making.take()
                {
                    counter.ordered.push_back(cup);
                }
                let Some(id) = (match stage {
                    0 => counter.ordered.front(),
                    1 => counter.making.as_ref(),
                    _ => counter.ready.first(),
                }).map(|c| c.guest) else { continue };
                let a = &life.cafe_decisions.accounts[&id];
                let original = a.decision.balance_cents;
                let idx = a.decision.actor_index;
                assert!(a.paid);
                let before = life.cafe_diagnostics();
                life.leave_cafe(&net, idx, CafeOutcome::EarlyDeparture);
                let counter = life.venues.get_mut(vid).unwrap().counter.as_mut().unwrap();
                assert!(!counter.ordered.iter().chain(&counter.making).chain(&counter.ready)
                    .any(|c| c.guest == id));
                life.cafe_decisions.forget_guest(counter, id);
                let after = life.cafe_diagnostics();
                assert_eq!(after.abandoned_before_ready - before.abandoned_before_ready, u64::from(stage < 2));
                assert_eq!(after.abandoned_ready - before.abandoned_ready, u64::from(stage == 2));
                assert_eq!(after.payments, before.payments);
                assert_eq!(life.cafe_decisions.accounts[&id].decision.balance_cents, original);
                settled = true;
                break;
            }
            assert!(settled, "did not exercise stage {stage}");
        }
    }

    #[test]
    fn resident_roster_recovers_only_a_travelling_bag_on_disabled_wake() {
        for held in [HeldPropKind::CoffeeCup, HeldPropKind::None] {
            let (_, mut life, vid) = town(5);
            life.sync_cafe_mode(0.);
            let c = &mut life.citizens[0];
            let id = c.id;
            let a = life.cafe_decisions.account(c, 0, life.seed);
            a.begin(0, life.venues.get(vid).unwrap(), false, 0., HeldPropKind::Briefcase);
            a.finish(1.);
            c.held_prop = held;
            life.cafe_decisions.archive_resident(id);
            life.enable_cafe_life = false;
            life.sync_cafe_mode(2.);
            life.cafe_decisions.restore_resident(&mut life.citizens[0], 0, false);
            let expected = if held == HeldPropKind::CoffeeCup {
                HeldPropKind::Briefcase
            } else {
                HeldPropKind::None
            };
            assert_eq!(life.citizens[0].held_prop, expected);
            assert_eq!(life.cafe_decisions.accounts[&id].carried, HeldPropKind::None);
        }
    }

    #[test]
    fn diversion_recovers_a_bag_on_departure_or_when_cafe_life_is_disabled() {
        for kind in [HeldPropKind::Briefcase, HeldPropKind::GroceryBag] {
            for takeaway in [false, true] {
                let (net, mut life, vid) = town(5);
                life.sync_cafe_mode(0.);
                let id = life.citizens[0].id;
                let home = life.citizens[0].home_place;
                life.citizens[0].held_prop = kind;
                let v = life.venues.get(vid).unwrap();
                let at = door(v);
                let a = life.cafe_decisions.account(&life.citizens[0], 0, life.seed);
                a.begin(0, v, false, 0., kind);
                life.begin_trip_to(&net, 0, 0, PlaceKind::Cafe, at);
                assert_eq!(life.citizens[0].held_prop, kind);
                life.citizens[0].held_prop = if takeaway { HeldPropKind::CoffeeCup } else { HeldPropKind::Phone };
                let pose = life.interaction_pose(&life.citizens[0], [0.; 2]).unwrap();
                assert_eq!(pose.bag.unwrap().kind, kind);
                life.finish_cafe_visit(id);
                let at = life.places.get(home).unwrap().door.pos;
                life.rain_intensity = 1.;
                life.begin_trip_to(&net, 0, home, PlaceKind::Home, at);
                let c = &life.citizens[0];
                if takeaway {
                    assert_eq!(c.held_prop, HeldPropKind::CoffeeCup);
                    let pose = life.interaction_pose(c, [0.; 2]).unwrap();
                    assert_eq!(pose.bag.unwrap().kind, kind);
                } else {
                    assert_eq!(c.held_prop, kind);
                    assert!(life.interaction_pose(c, [0.; 2]).is_none());
                }
                life.enable_cafe_life = false;
                life.sync_cafe_mode(1.);
                assert_eq!(life.citizens[0].held_prop, kind);
                assert!(life.interaction_pose(&life.citizens[0], [0.; 2]).is_none());
            }
        }
    }

    #[test]
    fn leaving_on_the_approach_consumes_the_old_return_trip() {
        let (net, mut life, _) = town(5);
        step(&mut life, &net, 0, 9.);
        let idx = life.citizens.iter().position(|c| {
            c.profile.age_group == AgeGroup::Adult
                && !c.profile.is_unhoused
                && !life.cafe_active(c.id)
        }).unwrap();
        let c = &mut life.citizens[idx];
        let (id, home) = (c.id, c.home_place);
        c.owned_car = None;
        c.materialized = true;
        c.pos = [0., 10.];
        c.active_block = 0;
        c.schedule = vec![
            crate::life::ScheduleBlock {
                start_hour: 0., place_id: home, place_kind: PlaceKind::Home,
                is_cashier_shift: false, is_dog_walk: false,
            },
            crate::life::ScheduleBlock {
                start_hour: 9.5, place_id: 41, place_kind: PlaceKind::Workplace,
                is_cashier_shift: false, is_dog_walk: false,
            },
        ];
        assert!(life.set_cafe_balance(id, 1200));
        assert!(life.begin_planned_stop(idx, 0, home, 9., 100.));
        let door = life.places.get(0).unwrap().door.pos;
        life.begin_trip_to(&net, idx, 0, PlaceKind::Cafe, door);
        assert!(heading_to_shift(&life.citizens[idx], 0));
        assert_eq!(life.after_exit[&id].0, home);

        // A shift is now imminent, before the resident reaches the café.
        life.cafe_decisions.time = 114.;
        life.cafe_decisions.hour = 9.499;
        life.refresh_cafe_visits(&net, 9.499, true, 0.1);
        assert_eq!(life.cafe_decision(id).unwrap().outcome, CafeOutcome::EarlyDeparture);
        assert!(heading_to_shift(&life.citizens[idx], 41));
        assert!(!life.after_exit.contains_key(&id));
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1200);
    }

    #[test]
    fn a_stale_cafe_suggestion_cannot_spend_money_or_override_a_commitment() {
        let (net, mut life, vid) = town(5);
        step(&mut life, &net, 0, 9.0);
        let idx = life
            .citizens
            .iter()
            .position(|c| {
                c.profile.age_group == AgeGroup::Adult
                    && !c.profile.is_unhoused
                    && !life.cafe_active(c.id)
            })
            .unwrap();
        let (id, home) = (life.citizens[idx].id, life.citizens[idx].home_place);
        life.citizens[idx].schedule = vec![crate::life::ScheduleBlock {
            start_hour: 0.0,
            place_id: home,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        life.citizens[idx].active_block = 0;
        assert!(life.set_cafe_balance(id, 1200));
        assert!(life.permits_planned_stop(&life.citizens[idx], 0, 9.0, 100.0));
        for item in MenuItem::ALL {
            assert!(life.set_cafe_stock(vid, item, 0));
        }
        assert!(!life.begin_planned_stop(idx, 0, home, 9.0, 100.0));
        assert!(life.set_cafe_stock(vid, MenuItem::Espresso, 25));
        assert!(life.set_cafe_balance(id, 100));
        assert!(!life.begin_planned_stop(idx, 0, home, 9.0, 100.0));
        assert!(life.set_cafe_balance(id, 1200));
        assert!(!life.begin_planned_stop(idx, 0, home, 20.0, 100.0));
        let now = 9.0 + 100.0 / 3600.0;
        let mut next = life.citizens[idx].schedule[0];
        next.start_hour = now + 0.001;
        life.citizens[idx].schedule.push(next);
        assert!(!life.begin_planned_stop(idx, 0, home, now, 100.0));
        life.citizens[idx].schedule.pop();
        assert!(life.begin_planned_stop(idx, 0, home, now, 100.0));
        assert_eq!(life.after_exit[&id].0, home);
        assert_eq!(life.cafe_decision(id).unwrap().intent, CafeIntent::Approach);
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1200);
        assert_eq!(life.cafe_diagnostics().payments, 0);
        assert!(!life.begin_planned_stop(idx, 0, home, now, 100.0));
    }

    #[test]
    fn a_returning_guest_remembers_a_wave_and_keeps_their_balance() {
        let (net, mut life, vid) = town(5);
        let mut guest = None;
        let mut departed = false;
        let mut returned = false;
        let mut receipt = None;
        for tick in 0..6_000 {
            step(&mut life, &net, tick, 9.0);
            if guest.is_none() {
                let buyer = life
                    .active_cafe_decisions()
                    .find(|d| d.intent == CafeIntent::Pay)
                    .map(|d| (d.cid, d.actor_index, d.age_years, d.balance_cents, d.target));
                if let Some((id, idx, age, balance, at)) = buyer {
                    guest = Some((id, idx, age, balance));
                    // Change what is available at the counter for the next visit.
                    assert!(life.set_cafe_stock(vid, MenuItem::Cappuccino, 0));
                    life.player_wave_at(id, at, tick as f64 * 0.1);
                    assert!(life.cafe_decision(id).unwrap().interrupted);
                }
            }
            let Some((id, idx, age, balance)) = guest else {
                continue;
            };
            let d = life.cafe_decision(id).unwrap();
            assert_eq!(d.age_years, age);
            if !departed && d.intent == CafeIntent::Collect {
                // A new trip supersedes the remaining activities at this venue.
                let home = life.citizens[idx].home_place;
                assert!(life.dispatch_citizen_to(&net, id, home));
                departed = true;
            }
            if departed && !returned && !life.cafe_active(id) {
                assert_eq!(life.cafe_decisions.accounts[&id].last_visit, Some(vid));
                assert_eq!(life.cafe_decision(id).unwrap().balance_cents, balance);
                assert!(life.citizen_memories(id).iter().any(
                    |m| m.actor_id == PLAYER_ACTOR_ID && m.kind == MemoryKind::FriendlyGreeting
                ));
                assert!(
                    life.social
                        .graph
                        .get(id, PLAYER_ACTOR_ID)
                        .unwrap()
                        .effective_affinity()
                        > 0.0
                );
                assert!(life.dispatch_citizen_to(&net, id, 0));
                returned = true;
            }
            if returned
                && life.cafe_active(id)
                && life.cafe_decision(id).unwrap().intent == CafeIntent::Order
            {
                let d = life.cafe_decision(id).unwrap();
                assert_eq!(d.balance_cents, balance);
                assert_eq!(d.item, Some(MenuItem::Espresso));
                receipt = Some((id, balance, d.item));
                break;
            }
        }
        println!("returning guest {receipt:?} {:?}", life.cafe_diagnostics());
        assert!(receipt.is_some());
    }

    #[test]
    fn disabling_cafe_life_releases_claims_without_resetting_the_ledger() {
        let (net, mut life, vid) = town(5);
        step(&mut life, &net, 0, 9.0);
        let staff = life
            .venues
            .get(vid)
            .unwrap()
            .counter
            .as_ref()
            .unwrap()
            .barista;
        let count = life.citizens.len();
        assert!(life.cafe_active(staff));
        assert!(life.set_cafe_balance(staff, 963));
        assert!(life.interrupt_cafe(staff));
        life.enable_cafe_life = false;
        step(&mut life, &net, 1, 9.0);
        assert!(life.active_cafe_decisions().next().is_none());
        assert!(life.interactions.contacts().all(|o| o.venue != vid));
        life.enable_cafe_life = true;
        step(&mut life, &net, 2, 9.0);
        let activity = life.cafe_decision(staff).unwrap();
        assert!(life.cafe_active(staff) && !activity.interrupted);
        assert_eq!(activity.balance_cents, 963);
        assert_eq!(life.citizens.len(), count);
        assert!(life.interactions.contacts().any(|o| o.venue == vid));
    }
}
