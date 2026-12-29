//! Ground discretionary stops in the same walk graph as the lunch menu.
//! The survey never reserves a chair, stock, an entrance, or a path.
use super::*;
use crate::{life::household, navigation::WalkMap};
use std::{sync::Weak, task::Poll};
use super::shift::Shift;
mod wording;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Purpose {
    Groceries,
    Dinner,
}
impl Purpose {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Groceries => "groceries",
            Self::Dinner => "dinner",
        }
    }
    fn options(self) -> [&'static str; 2] {
        match self {
            Self::Groceries => ["shop", "home"],
            Self::Dinner => ["out", "home"],
        }
    }
}
pub(super) fn window(c: &Citizen, b: usize) -> Option<(Purpose, [ScheduleBlock; 3])> {
    let start = b.checked_sub(1)?;
    let blocks: [ScheduleBlock; 3] = c
        .schedule
        .get(start..start.checked_add(3)?)?
        .try_into()
        .ok()?;
    let [prev, at, next] = blocks;
    if !(prev.start_hour < at.start_hour && at.start_hour < next.start_hour)
        || prev.is_dog_walk
        || at.is_cashier_shift
        || at.is_dog_walk
    {
        return None;
    }
    let purpose = match at.place_kind {
        PlaceKind::Supermarket | PlaceKind::Convenience
            if !prev.is_cashier_shift && prev.place_kind == PlaceKind::Workplace
                && prev.place_id == c.work_place =>
        {
            Purpose::Groceries
        }
        PlaceKind::Supermarket
            if prev.is_cashier_shift && prev.place_kind == PlaceKind::Cafe
                && next.place_kind == PlaceKind::Home && next.place_id == c.home_place
                && !next.is_cashier_shift && !next.is_dog_walk =>
        {
            Purpose::Groceries
        }
        PlaceKind::Restaurant | PlaceKind::Cafe
            if !prev.is_cashier_shift && next.place_kind == PlaceKind::Home
                && next.place_id == c.home_place
                && !next.is_cashier_shift
                && !next.is_dog_walk
                && matches!(
                    prev.place_kind,
                    PlaceKind::Home | PlaceKind::Convenience | PlaceKind::Supermarket
                )
                && (16. ..22.).contains(&at.start_hour) =>
        {
            Purpose::Dinner
        }
        _ => return None,
    };
    Some((purpose, blocks))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stock {
    pantry: u32,
    stored: Option<(u64, u32)>,
    price: u32,
    // A posted choice may survive the end of a paid shift, but not a
    // different purchase, an account edit or a lost pay record.
    net_of_wages: i128,
}
impl Stock {
    fn known(
        life: &LifeSim,
        c: &Citizen,
        purpose: Purpose,
        block: ScheduleBlock,
        place: PlaceId,
    ) -> Option<Self> {
        let h = life.household(c.id)?;
        if h.carrying {
            return None;
        }
        let venue = life
            .venues
            .by_building(&life.places.get(c.home_place)?.building_id)?;
        let stored = life
            .resident_carton(c, venue, h.pantry)
            .and_then(|p| Some((p.purchase?, p.servings?)));
        let price = match purpose {
            Purpose::Groceries => {
                if life.basket_blocker(c, block).is_some() {
                    return None;
                }
                let v = life
                    .venues
                    .by_building(&life.places.get(place)?.building_id)?;
                let shop = life.venues.get(v)?;
                if block.place_kind != PlaceKind::Supermarket
                    || shop.kind != VenueKind::Supermarket
                    || shop.counter.is_some()
                    || !shop.checkout_lanes.iter().enumerate().any(|(k, lane)| {
                        lane.lane_index as usize == k
                            && shop.slots.get(lane.shopper_slot as usize).is_some_and(|s| {
                                s.id == lane.shopper_slot
                                    && s.kind == SmartSlotKind::CheckoutRegisterShopper
                            })
                    })
                    || !shop
                        .slots
                        .iter()
                        .any(|s| s.kind == SmartSlotKind::ShelfBrowseSlot)
                    || (life.carts.pack_mode()
                        && !life
                            .market_stock(v, [0.; 2])
                            .iter()
                            .any(|p| p.state == "shelf"))
                {
                    return None;
                }
                h.basket_cents
            }
            Purpose::Dinner => {
                let (price, seats) = life.posted_meal(place)?;
                if h.pantry == 0 || !life.has_household_kitchen(venue) || seats == 0 {
                    return None;
                }
                price
            }
        };
        let balance = life.resident_balance_cents(c.id)?;
        (balance >= price).then_some(Self {
            net_of_wages: i128::from(balance) - i128::from(h.earned_cents),
            pantry: h.pantry,
            stored,
            price,
        })
    }
}

pub(super) struct Plan {
    pub resident: usize,
    pub day: Day,
    pub block: usize,
    pub purpose: Purpose,
    pub away: PlaceId,
    pub home: PlaceId,
    pub labels: [&'static str; 2],
    pub when: [ScheduleBlock; 3],
    created: f64,
    start_hour: f64,
    facts: Stock,
    shift: Option<Shift>,
    epoch: Weak<()>,
    map: Weak<WalkMap>,
    // Grocery routes are work-home, work-shop, shop-home. Dinner starts at home.
    lengths: [f64; 3],
}
impl Plan {
    pub(super) fn dinner_quote(&self, target: PlaceId) -> Option<u32> {
        (self.purpose == Purpose::Dinner && target == self.away).then_some(self.facts.price)
    }

    pub fn selected(&self, i: usize) -> Option<PlaceId> {
        self.labels.get(i).map(|&label| {
            if label == "home" {
                self.home
            } else {
                self.away
            }
        })
    }
    fn free(life: &LifeSim, c: &Citizen) -> bool {
        c.held_prop == HeldPropKind::None
            && !life.is_boarding(c.id)
            && !life.resident_interrupted(c.id)
            && !life.after_exit.contains_key(&c.id)
            && life.kitchen_action(c.id).is_none()
    }
    fn standing(life: &LifeSim, c: &Citizen, purpose: Purpose) -> bool {
        match purpose {
            Purpose::Groceries => {
                c.materialized
                    && at_work(life, c)
                    && household::station(
                        life,
                        c,
                        c.work_place,
                        VenueKind::Office,
                        SmartSlotKind::OfficeDesk,
                    )
                    .is_some()
            }
            Purpose::Dinner => household::at_home(life, c),
        }
    }
    pub fn valid(
        &self,
        life: &LifeSim,
        net: &Network,
        c: &Citizen,
        hour: f64,
        time: f64,
        depart: bool,
    ) -> bool {
        let b = self.when[1];
        self.current(life, net, c, hour, time)
            && if let Some(shift) = self.shift {
                !depart && hour < b.start_hour && shift.ready(life, c, hour)
            } else {
                (if depart { hour >= b.start_hour } else { hour < b.start_hour })
                    && Self::standing(life, c, self.purpose)
            }
    }
    fn current(&self, life: &LifeSim, net: &Network, c: &Citizen, hour: f64, time: f64) -> bool {
        day(hour, time) == self.day
            && time >= self.created
            && hour >= self.start_hour
            && hour < self.when[2].start_hour
            && c.active_block.checked_add(1) == Some(self.block)
            && c.home_place == self.home
            && window(c, self.block) == Some((self.purpose, self.when))
            && dining::current(net, &self.epoch, &self.map)
            && Self::free(life, c)
    }
    // Once chosen, an intervening customer takes priority. A worker can
    // move between work marks without revoking an already answered ballot.
    pub(super) fn waiting(&self, life: &LifeSim, net: &Network, c: &Citizen,
        hour: f64, time: f64, depart: bool) -> bool {
        let Some(shift) = self.shift else {
            return self.valid(life, net, c, hour, time, depart);
        };
        self.current(life, net, c, hour, time)
            && shift.assigned(life, c)
            && self.account_current(life, c)
    }
    pub(super) fn cafe(&self) -> Option<VenueId> {
        self.shift.map(|s| s.venue)
    }
    pub(super) fn release(&self, life: &LifeSim, net: &Network, c: &Citizen,
        hour: f64, time: f64, venue: Option<VenueId>) -> bool {
        match self.shift {
            None => venue.is_none() && self.valid(life, net, c, hour, time, true),
            Some(s) => venue == Some(s.venue)
                && hour >= self.when[1].start_hour
                && self.current(life, net, c, hour, time)
                && usable(life, net, self.when[0].place_id)
                && s.released(life, c),
        }
    }
    pub fn available(&self, life: &LifeSim, net: &Network, c: &Citizen, hour: f64) -> bool {
        let [_, b, next] = self.when;
        let departure = hour.max(b.start_hour);
        let speed = c.cruise_speed.min(1.4);
        if !speed.is_finite() || speed < 0.5 {
            return false;
        }
        let travel = self.lengths[1] / speed;
        let activity = match self.purpose {
            Purpose::Groceries => 300.,
            Purpose::Dinner => 900.,
        };
        let enough = (next.start_hour - departure) * 3600.;
        let away = travel + activity + self.lengths[2] / speed;
        self.lengths[0] / speed <= enough
            && away <= enough
            && usable(life, net, self.home)
            && usable(life, net, self.away)
            && life.places.get(self.away).is_some_and(|p| {
                p.kind == b.place_kind
                    && p.is_open(departure)
                    && p.is_open(departure + (travel + activity) / 3600.)
            })
            && life.usual_destination(net, c, b, departure) == self.away
            && Stock::known(life, c, self.purpose, b, self.away) == Some(self.facts)
    }

    /// Revoke an obsolete ballot even while the worker is still answering.
    /// This cheap check avoids scanning the shelves or the venue on every tick.
    pub(super) fn account_current(&self, life: &LifeSim, c: &Citizen) -> bool {
        life.household(c.id).is_some_and(|h| {
            !h.carrying && h.pantry == self.facts.pantry
                && life.resident_balance_cents(c.id).is_some_and(|balance| {
                    balance >= self.facts.price
                        && i128::from(balance) - i128::from(h.earned_cents) == self.facts.net_of_wages
                })
        })
    }

    pub fn question(
        &self,
        life: &LifeSim,
        c: &Citizen,
        history: bool,
        me: &Resident,
        hour: f64,
    ) -> Option<(String, Value)> {
        let (base, [one, two], facts) = self.descriptions(life, c, history, me, hour)?;
        Some((
            format!(
                "{base}{one} {two} Choose your preferred plan or abstain to keep your schedule."
            ),
            facts,
        ))
    }
    pub fn rating_prompts(
        &self,
        life: &LifeSim,
        c: &Citizen,
        history: bool,
        me: &Resident,
        hour: f64,
    ) -> Option<([String; 2], Value)> {
        let (base, actions, mut facts) = self.descriptions(life, c, history, me, hour)?;
        let prompts = wording::prompts(&base, actions, &mut facts);
        Some((prompts, facts))
    }
    fn descriptions(
        &self,
        life: &LifeSim,
        c: &Citizen,
        history: bool,
        me: &Resident,
        hour: f64,
    ) -> Option<(String, [String; 2], Value)> {
        let h = life.household(c.id)?;
        let drives = life.daily_drives(c.id)?;
        let wallet = life.resident_balance_cents(c.id)?;
        let [direct, there, then_home] = self.lengths;
        let cents = self.facts.price;
        let before = ((self.when[1].start_hour - hour) * 60.).round();
        let spent = self.facts.stored.map(|s| s.1).unwrap_or_default();
        let home = self.purpose == Purpose::Dinner;
        let context = if home { "At home. Dinner" } else if self.shift.is_some() {
            "At the café counter. Off work"
        } else { "At your desk. Off work" };
        let portions = if h.pantry == 1 { "portion" } else { "portions" };
        let mut prompt = format!(
            "{context} in {before:.0} min. {wallet} cents. {} {portions} at home ({spent} stored). Hunger {:.0}%, energy {:.0}%, sociability {:.0}%. ",
            h.pantry,
            100. * drives.hunger,
            100. * drives.energy,
            100. * c.personality.sociability
        );
        let visits = history.then(|| me.visits.iter().filter(|v| v.place == self.away).count());
        let recent = (history && home).then(|| {
            me.suppers
                .iter()
                .map(|d| {
                    if d.home {
                        "home"
                    } else if d.place == self.away {
                        "here"
                    } else {
                        "elsewhere"
                    }
                })
                .collect::<Vec<_>>()
        });
        if history && h.deliveries > 0 && self.purpose == Purpose::Groceries {
            prompt.push_str(&format!("Past grocery deliveries: {}. ", h.deliveries));
        }
        let mut home_line = if home {
            "home means stay in. Eat one portion if hungry. Free.".to_owned()
        } else {
            format!("home means go straight home, {direct:.0} m. Free.")
        };
        let mut other_line = if home {
            format!(
                "out means walk {there:.0} m to a restaurant. Meal: {cents} cents. Walk {then_home:.0} m home."
            )
        } else {
            format!(
                "shop means walk {there:.0} m to the market. Two servings: {cents} cents. Walk {then_home:.0} m home."
            )
        };
        if let Some(rows) = recent.as_ref().filter(|r| !r.is_empty()) {
            let at_home = rows.iter().filter(|&&v| v == "home").count();
            let here = rows.iter().filter(|&&v| v == "here").count();
            let dinners = if rows.len() == 1 { "dinner" } else { "dinners" };
            home_line.push_str(&format!(
                " You ate {at_home} of your last {} {dinners} at home.",
                rows.len()
            ));
            other_line.push_str(&format!(
                " You ate {here} of your last {} {dinners} at this restaurant.",
                rows.len()
            ));
        }
        if home && let Some(n) = visits.filter(|&n| n > 0) {
            other_line.push_str(&format!(" Recent lunches here: {n}."));
        }
        let lines = if self.labels[0] == "home" {
            [home_line, other_line]
        } else {
            [other_line, home_line]
        };
        let mut context = json!({"purpose":self.purpose.name(),"offered":self.labels,"departure_hour":self.when[1].start_hour,
            "place":self.away,"home":self.home,"direct_m":direct,"outward_m":there,"return_m":then_home,
            "pantry":h.pantry,"stored_servings":spent,"price":cents,"balance":wallet,"hunger":drives.hunger,
            "energy":drives.energy,"sociability":c.personality.sociability,"history":history,
            "remembered_lunch_visits":if home{visits}else{None},"completed_dinners":recent});
        if let Some(shift) = self.shift {
            context["shift_place"] = json!(self.when[0].place_id);
            context["shift_venue"] = json!(shift.venue);
        }
        Some((prompt, lines, context))
    }
}

pub(super) struct Survey {
    pub plan: Plan,
    start: [f64; 2],
    end: [f64; 2],
    home: [f64; 2],
    leg: usize,
    path: Option<(sidewalk::Probe, f64)>,
}
impl Survey {
    pub fn new(
        life: &LifeSim,
        net: &Network,
        idx: usize,
        c: &Citizen,
        hour: f64,
        time: f64,
        reverse: bool,
    ) -> Option<Self> {
        let block = c.active_block.checked_add(1)?;
        let (purpose, when) = window(c, block)?;
        let [prev, b, _] = when;
        if prev.start_hour > hour
            || !(2. ..=15.).contains(&((b.start_hour - hour) * 60.))
            || !Plan::free(life, c)
        {
            return None;
        }
        let shift = if prev.is_cashier_shift {
            Some(Shift::new(life, c, prev.place_id, hour)?)
        } else {
            if !Plan::standing(life, c, purpose) {
                return None;
            }
            None
        };
        let away = life.usual_destination(net, c, b, b.start_hour);
        if shift.is_some() && away != b.place_id {
            return None;
        }
        let home = c.home_place;
        if home == away || !usable(life, net, home) || !usable(life, net, away) {
            return None;
        }
        let facts = Stock::known(life, c, purpose, b, away)?;
        let mut labels = purpose.options();
        if reverse {
            labels.reverse()
        }
        let plan = Plan {
            resident: idx,
            day: day(hour, time),
            block,
            purpose,
            away,
            home,
            labels,
            when,
            created: time,
            start_hour: hour,
            facts,
            shift,
            epoch: Arc::downgrade(&net.walk_delivery),
            map: Arc::downgrade(net.walk_map.as_ref()?),
            lengths: [0.; 3],
        };
        let first = if purpose == Purpose::Dinner {
            home
        } else {
            prev.place_id
        };
        if prev.is_cashier_shift && !usable(life, net, first) {
            return None;
        }
        Some(Self {
            plan,
            start: life.places.get(first)?.door.pos,
            end: life.places.get(away)?.door.pos,
            home: life.places.get(home)?.door.pos,
            leg: usize::from(purpose == Purpose::Dinner),
            path: None,
        })
    }
    // Bound work to one route search or one interval of surface checks per tick.
    pub fn advance(&mut self, net: &Network) -> Poll<bool> {
        if let Some((path, links)) = &mut self.path {
            let length = match path.advance(net) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return Poll::Ready(false),
                Poll::Ready(Some(p)) => p.meters + *links,
            };
            self.plan.lengths[self.leg] = length;
            self.leg += 1;
            self.path = None;
            if self.leg == 3 {
                return Poll::Ready(true);
            }
        } else {
            let (from, to) = match self.leg {
                0 => (self.start, self.home),
                1 => (self.start, self.end),
                _ => (self.end, self.home),
            };
            let Some((a, first)) = dining::link(net, from) else {
                return Poll::Ready(false);
            };
            let Some((b, last)) = dining::link(net, to) else {
                return Poll::Ready(false);
            };
            let links = first + last;
            let Some(route) = sidewalk::Probe::new(net, a, b, 600. - links) else {
                return Poll::Ready(false);
            };
            self.path = Some((route, links));
        }
        Poll::Pending
    }
}
