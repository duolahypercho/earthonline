//! Opt-in food service for physical table seats. The venue owns the chair,
//! the interaction system owns the sandwich, and a sitting owns one serving.
use super::*;
use crate::{life::AgeGroup, output::SocialState};
use anyhow::{Context, Result, ensure};
use eo_data::places::PlaceKind;
use std::collections::{BTreeMap, VecDeque};

#[path = "parcel.rs"]
mod parcel;
#[path = "table_service.rs"]
mod table_service;

const MAX_RECENT: usize = 64;
const RECENT_SECONDS: f64 = 60.;
const FOOD_ID: u64 = 0x7f00_0000_0000_0000;

type Mark = (u32, u32);

#[derive(Default)]
pub struct Tables {
    marks: BTreeMap<Mark, Setting>,
    sequence: u64,
    recent: VecDeque<(u32, f64, Cue)>,
}

impl Tables {
    pub fn is_empty(&self) -> bool {
        self.marks.is_empty()
    }
}

#[derive(Clone, Copy)]
enum Service {
    Cafe(u32),
    Home,
}

impl Service {
    fn matches(self, room: VenueKind, place: PlaceKind) -> bool {
        match self {
            Self::Cafe(_) => {
                room == VenueKind::Cafe && matches!(place, PlaceKind::Cafe | PlaceKind::Restaurant)
            }
            Self::Home => room == VenueKind::House && place == PlaceKind::Home,
        }
    }
}

struct Setting {
    plate: [f64; 3],
    service: Service,
    tenant: Option<u32>,
    sitting: Option<Sitting>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Diner {
    id: u32,
    walker: u32,
    place: u32,
}

struct Sitting {
    diner: Diner,
    revision: Option<u64>,
    meal: Option<TableMeal>,
    cue: Cue,
}

fn diner(life: &LifeSim, (venue, slot): Mark, setting: &Setting) -> Option<(usize, Diner)> {
    let room = life.venues.get(venue)?;
    let chair = room.slots.get(slot as usize)?;
    let id = chair.occupant;
    if id == ID_NONE
        // A measured rest owns the chair only. Legacy settings can serve
        // without a ticket, so exclude it before creating any food contact.
        || life.spatial_resting(id)
        || room.id != venue
        || chair.kind != SmartSlotKind::CafeSeat
        || chair.id != slot
    {
        return None;
    }
    let (index, c) = life.citizens.iter().enumerate().find(|(_, c)| c.id == id)?;
    let CitizenLeg::InVenue {
        venue_id,
        place_id,
        stage: VenueStage::CafeSeated,
        slot_id: Some(seat),
        ..
    } = c.leg
    else {
        return None;
    };
    let place = life.places.get(place_id)?;
    (c.materialized
        && c.profile.age_group == AgeGroup::Adult
        && venue_id == venue
        && seat == slot
        && setting.service.matches(room.kind, place.kind)
        && match setting.service {
            Service::Home => c.home_place == place_id && place.building_id == room.building_id,
            Service::Cafe(_) => setting.tenant == Some(place_id)
                && life.dining_tenant(venue) == Some(place_id),
        })
        .then_some((
            index,
            Diner {
                id,
                walker: c.walker_id,
                place: place_id,
            },
        ))
}

fn free_hands(life: &LifeSim, index: usize, mark: Mark, object: u64) -> bool {
    let c = &life.citizens[index];
    let id = c.id;
    let seat = fixture(mark.0, mark.1);
    let surface = life.interactions.on_surface(object);
    let owned = life.interactions.get(seat).is_some_and(|claim| {
        claim.action == Use::Sit
            && claim.venue == mark.0
            && claim.occupant == Some(id)
            && claim.reserved == Some(id)
            && !claim.suspended
    });
    life.enable_cafe_life
        && owned
        && c.held_prop == HeldPropKind::None
        && c.last_social.state == SocialState::None
        && !life.cafe_decisions.has_active_visit(id)
        && !life.resident_interrupted(id)
        && !life.interactions.contacts().any(|claim| {
            claim.id != seat
                && claim.id != object
                && !(Some(claim.id) == surface
                    && claim.owner == Some(id)
                    && claim.action == Use::SetDown)
                && (claim.occupant == Some(id)
                    || claim.reserved == Some(id)
                    || claim.waiting.contains(&id)
                    || claim.owner == Some(id))
        })
}

fn release(life: &mut LifeSim, id: u32, object: u64) {
    // Never cancel the resident's other claims, including the chair.
    let book = &mut life.interactions;
    if book.get(object).is_some_and(|item| item.owner == Some(id)) {
        book.remove_contact(object);
        book.supports.remove(&object);
    }
}

impl Setting {
    fn serve(
        &mut self,
        life: &mut LifeSim,
        mark: Mark,
        index: usize,
        diner: Diner,
        sequence: &mut u64,
        time: f64,
    ) {
        if matches!(self.service,Service::Cafe(_)) && life.lunch_closed(diner.place)
            && !life.lunch_uses_pickup(mark.0){return;}
        // An ordinary drink customer can sit in the same chair. Their
        // place setting is never a food order or an authorization to debit.
        if let Service::Cafe(cents) = self.service
            && life.has_table_service(mark.0)
            && !life.may_serve_order(index,mark.0,mark.1,cents) { return; }
        let delivery =
            matches!(self.service, Service::Home) && life.kitchen_uses_carry(mark.0, mark.1);
        let pickup = matches!(self.service, Service::Cafe(_)) && life.lunch_uses_pickup(mark.0);
        let Some(object) = (if pickup {
            life.lunch_delivery(&life.citizens[index], mark.0, mark.1)
        } else if delivery {
            life.kitchen_delivery(&life.citizens[index], mark.0, mark.1)
        } else {
            FOOD_ID.checked_add(*sequence)
        }) else {
            return;
        };
        let supplied = pickup || delivery;
        if (!supplied && life.interactions.get(object).is_some())
            || !free_hands(life, index, mark, object)
        {
            return;
        }
        let mut meal = TableMeal::new(diner.id, diner.place, object, self.plate);
        meal.home = matches!(self.service, Service::Home);
        if life.daily_resident(diner.id) {
            meal = meal.paced(life.seed);
        }
        if supplied {
            let room = &life.venues.get(mark.0).unwrap();
            let chair = &room.slots[mark.1 as usize];
            let shoulder = [
                chair.pos[0] - 0.18 * chair.heading.cos(),
                room.floor_y + 1.03,
                chair.pos[2] + 0.18 * chair.heading.sin(),
            ];
            if !life.take_kitchen_food(diner.id, mark.0, object, self.plate, shoulder) {
                return;
            }
        }
        let Some(seat) = meal.seated(life) else {
            if supplied {
                release(life, diner.id, object);
            }
            return;
        };
        if !supplied {
            let book = &mut life.interactions;
            if !book.advertise(meal.contact(seat)) {
                return;
            }
            let shoulder = seat.right_hand(0., 1.03, 0.18);
            if book.request(diner.id, object, Use::Carry) != Claim::Ready
                || book.engage(diner.id, object, shoulder) != Claim::Ready
            {
                release(life, diner.id, object);
                return;
            }
        }
        let accepted = match self.service {
            Service::Cafe(_) if pickup => true,
            Service::Cafe(price) if life.has_table_service(mark.0) =>
                life.pay_table_order(index,mark.0,mark.1,price),
            Service::Cafe(price) => life.buy_table_meal(index, price),
            Service::Home => life.consume_home_food(index, time, object),
        };
        let mut cue = meal.step_cue(life, 0.);
        cue.hunger = life.citizen_drives(diner.id).map(|d| f64::from(d.hunger));
        if accepted {
            if !supplied {
                *sequence += 1;
            }
            cue.paid = !meal.home;
        } else {
            release(life, diner.id, object);
            cue.unavailable = true;
            cue.object = 0;
        }
        self.sitting = Some(Sitting {
            diner,
            revision: life.observed_property(diner.place).map(|site| site.revision),
            meal: accepted.then_some(meal),
            cue,
        });
    }

    fn update(
        &mut self,
        life: &mut LifeSim,
        mark: Mark,
        sequence: &mut u64,
        time: f64,
        dt: f64,
    ) -> Option<(u32, Cue)> {
        let current = diner(life, mark, self);
        if self
            .sitting
            .as_ref()
            .is_some_and(|s| Some(s.diner) != current.map(|(_, d)| d))
        {
            let old = self.sitting.take().unwrap();
            if old.meal.is_some() {
                release(life, old.diner.id, old.cue.object);
                let mut cue = old.cue;
                cue.served = false;
                cue.held = false;
                cue.chewing = false;
                cue.hand = None;
                return Some((old.diner.id, cue));
            }
        }
        let (index, diner) = current?;
        let permitted = life.table_access(&life.citizens[index], diner.place, mark.0, mark.1)
            && self.sitting.as_ref().is_none_or(|s| {
                s.revision == life.observed_property(diner.place).map(|site| site.revision)
            });
        let new = self.sitting.is_none();
        if new {
            // No pickup, pantry withdrawal, food object or charge before a
            // live grant. A reservation alone never authorizes consumption.
            if !permitted {
                return None;
            }
            self.serve(life, mark, index, diner, sequence, time);
        }
        let sitting = self.sitting.as_mut()?;
        if sitting.cue.unavailable {
            // A declined payment or unavailable serving is terminal for this sitting.
            return new.then_some((diner.id, sitting.cue));
        }
        let meal = sitting.meal.as_mut()?;
        if !permitted || !free_hands(life, index, mark, meal.object) {
            meal.cancelled = true;
        }
        let mut cue = meal.advance_cue(life, dt);
        if cue.served && cue.eaten == PORTIONS && sitting.cue.eaten < PORTIONS {
            life.mark_full_meal(index);
        }
        cue.paid = sitting.cue.paid;
        cue.unavailable = !permitted;
        sitting.cue = cue;
        if cue.done || !cue.served {
            release(life, diner.id, meal.object);
            sitting.meal = None;
            return Some((diner.id, cue));
        }
        if let Some(hand) = cue.hand
            && let Some(item) = life.interactions.objects.get_mut(&hand.object)
        {
            item.point = hand.point;
        }
        None
    }
}

impl LifeSim {
    /// Only an explicitly staffed menu can distinguish a café from a
    /// neighbouring restaurant using the fitted counter.
    pub(crate) fn staffed_tenant(&self, venue: u32) -> Option<u32> {
        let room = self.venues.get(venue)?;
        if room.id != venue || room.kind != VenueKind::Cafe
            || room.counter.is_none() || room.cafe.is_none() || room.checkout_lanes.is_empty()
            || self.venues.by_building(&room.building_id) != Some(venue)
        {
            return None;
        }
        crate::property::cafe_tenant(&self.places, &room.building_id)
    }

    /// Without an explicit staffed menu require a single food address.
    pub(crate) fn dining_tenant(&self, venue: u32) -> Option<u32> {
        if self.has_table_service(venue) {
            return self.staffed_tenant(venue);
        }
        let room = self.venues.get(venue)?;
        let building = &room.building_id;
        if room.id != venue || room.kind != VenueKind::Cafe
            || !crate::property::same_building(building, building)
            || self.venues.by_building(building) != Some(venue)
        {
            return None;
        }
        let bare = building.strip_prefix("sf-building-").unwrap_or(building);
        let qualified = format!("sf-building-{bare}");
        let mut found = None;
        for &id in self.places.by_building(bare).iter().chain(self.places.by_building(&qualified)) {
            let p = self.places.get(id)?;
            if p.id != id || !crate::property::same_building(&p.building_id, building) {
                return None;
            }
            if matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant) {
                if found.is_some_and(|prior| prior != id) {
                    return None;
                }
                found = Some(id);
            }
        }
        found
    }

    /// Register a world-space grip mark once. A seat must still be occupied
    /// by its actual diner and backed by a live sitting claim at service time.
    pub fn register_table_meal(
        &mut self,
        venue: u32,
        slot: u32,
        plate: [f64; 3],
        price_cents: u32,
    ) -> Result<()> {
        ensure!(price_cents > 0, "invalid meal price");
        ensure!(!self.has_table_service(venue),"a staffed menu is already in use");
        let tenant = self.dining_tenant(venue).context("ambiguous dining address")?;
        self.register_serving(venue, slot, plate, Service::Cafe(price_cents), Some(tenant))?;
        self.refresh_resident_meal_venue(venue);
        Ok(())
    }

    /// Register one reachable place setting in a house. Only a resident
    /// seated at their own home can draw from their household's pantry.
    pub fn register_home_meal(&mut self, venue: u32, slot: u32, plate: [f64; 3]) -> Result<()> {
        self.register_serving(venue, slot, plate, Service::Home, None)
    }

    fn register_serving(
        &mut self,
        venue: u32,
        slot: u32,
        plate: [f64; 3],
        service: Service,
        tenant: Option<u32>,
    ) -> Result<()> {
        let room = self.venues.get(venue).context("unknown dining room")?;
        let chair = room
            .slots
            .get(slot as usize)
            .context("unknown dining seat")?;
        ensure!(
            room.id == venue
                && self.venues.by_building(&room.building_id) == Some(venue)
                && chair.id == slot
                && chair.kind == SmartSlotKind::CafeSeat
                && (tenant.is_some() || self
                    .places
                    .by_building(&room.building_id)
                    .iter()
                    .any(|&id| {
                        self.places.get(id).is_some_and(|p| {
                            p.building_id == room.building_id && service.matches(room.kind, p.kind)
                        })
                    })),
            "not a dining seat"
        );
        let (sin, cos) = chair.heading.sin_cos();
        let seat = Seat {
            seed: self.seed,
            walker: 0,
            venue,
            slot,
            origin: [chair.pos[0], room.floor_y, chair.pos[2]],
            facing: [sin, cos],
            registered: false,
        };
        ensure!(
            seat.within_reach(plate)
                && TableMeal::new(0, 0, 0, plate)
                    .contact(seat)
                    .reachable(seat.right_hand(0., 1.03, 0.18)),
            "unreachable plate"
        );
        let mark = (venue, slot);
        ensure!(
            !self.tables.marks.contains_key(&mark)
                && !self.tables.marks.values().any(|s| {
                    s.plate
                        .iter()
                        .zip(plate)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        < (2. * GRIP_RADIUS_M).powi(2)
                }),
            "duplicate serving mark"
        );
        self.tables.marks.insert(
            mark,
            Setting {
                plate,
                service,
                tenant,
                sitting: None,
            },
        );
        Ok(())
    }

    /// Capture the complete physical menu once when commissioning a case.
    /// The price cannot vary by seat or change while a diner is in transit.
    pub(crate) fn pickup_menu(&self, venue: u32) -> Option<(u32, Vec<(u32, [f64; 3])>)> {
        let room = self.venues.get(venue)?;
        let tenant = self.dining_tenant(venue)?;
        let mut price = None;
        let mut plates = Vec::new();
        for (i, seat) in room.slots.iter().enumerate() {
            if seat.kind != SmartSlotKind::CafeSeat {
                continue;
            }
            let setting = self.tables.marks.get(&(venue, seat.id))?;
            let Service::Cafe(cents) = setting.service else {
                return None;
            };
            if setting.tenant != Some(tenant)
                || seat.id as usize != i
                || !seat.is_free()
                || setting.sitting.is_some()
                || cents == 0
                || price.is_some_and(|p| p != cents)
            {
                return None;
            }
            price = Some(cents);
            plates.push((seat.id, setting.plate));
        }
        Some((price?, plates))
    }

    /// Quote only a fully priced set of free seats. An outstanding claim
    /// can make a physically empty chair unavailable to a new arrival.
    pub(crate) fn posted_meal(&self, place: u32) -> Option<(u32, usize)> {
        if !self.enable_cafe_life || self.lunch_closed(place) {
            return None;
        }
        let place = self.places.get(place)?;
        let venue = self.venues.by_building(&place.building_id)?;
        let room = self.venues.get(venue)?;
        if room.id != venue
            || self.dining_tenant(venue) != Some(place.id)
            || room.kind != VenueKind::Cafe
            || !matches!(place.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
        {
            return None;
        }
        let staffed=self.has_table_service(venue);
        if staffed && !self.table_duty(venue,place.id){return None;}
        let mut price = None;
        let mut count = 0;
        for (index, chair) in room.slots.iter().enumerate() {
            if chair.kind != SmartSlotKind::CafeSeat || !chair.is_free() {
                continue;
            }
            if staffed && (!self.table_slot_listed(venue,chair.id)
                || !crate::cafe_life::clear_of_service(room,chair)) {continue;}
            let setting = self.tables.marks.get(&(venue, chair.id))?;
            let Service::Cafe(cents) = setting.service else {
                return None;
            };
            if setting.tenant != Some(place.id)
                || chair.id as usize != index
                || setting.sitting.is_some()
                || cents == 0
                || price.is_some_and(|p| p != cents)
                || self
                    .interactions
                    .get(fixture(venue, chair.id))
                    .is_some_and(|claim| {
                        claim.venue != venue
                            || claim.action != Use::Sit
                            || claim.occupant.is_some()
                            || claim.owner.is_some()
                            || claim.reserved.is_some()
                            || !claim.waiting.is_empty()
                            || claim.suspended
                    })
            {
                return None;
            }
            price = Some(cents);
            count += 1;
        }
        let count = count.min(self.lunch_stock(venue));
        (count > 0).then_some((price?, count))
    }

    pub(crate) fn update_table_meals(&mut self, time: f64, dt: f64) {
        if self.tables.is_empty() || !time.is_finite() || !dt.is_finite() || dt <= 0. {
            return;
        }
        let mut tables = std::mem::take(&mut self.tables);
        tables
            .recent
            .retain(|&(_, at, _)| (0. ..=RECENT_SECONDS).contains(&(time - at)));
        for (&mark, setting) in &mut tables.marks {
            if let Some((id, cue)) = setting.update(self, mark, &mut tables.sequence, time, dt) {
                if tables.recent.len() == MAX_RECENT {
                    tables.recent.pop_front();
                }
                tables.recent.push_back((id, time, cue));
            }
        }
        self.tables = tables;
    }

    pub fn table_meal(&self, id: u32) -> Option<Cue> {
        if !self.enable_cafe_life {
            return None;
        }
        self.tables.marks.iter().find_map(|(&mark, setting)| {
            let sitting = setting.sitting.as_ref()?;
            if sitting.diner.id != id {
                return None;
            }
            let (index, current) = diner(self, mark, setting)?;
            if current != sitting.diner
                || sitting.revision != self.observed_property(current.place).map(|site| site.revision)
                || !self.table_access(&self.citizens[index], current.place, mark.0, mark.1)
            {
                return None;
            }
            if let Some(meal) = &sitting.meal
                && (meal.seated(self) != meal.seat || !free_hands(self, index, mark, meal.object))
            {
                return None;
            }
            Some(sitting.cue)
        })
    }

    pub(crate) fn meal_in_progress(&self, id: u32) -> bool {
        self.table_meal(id)
            .is_some_and(|c| (c.paid || c.home) && c.served && !c.unavailable && !c.done)
    }

    pub fn recent_table_meals(&self) -> impl Iterator<Item = (u32, f64, Cue)> + '_ {
        self.tables.recent.iter().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posted_meal_requires_every_free_chair_to_be_priced_and_unclaimed() {
        let (_, mut life, venue, _) = crate::cafe::tests::town_seed(9., 5);
        let room = life.venues.get(venue).unwrap();
        let chairs: Vec<_> = room
            .slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat)
            .map(|s| {
                let (sin, cos) = s.heading.sin_cos();
                (
                    s.id,
                    [
                        s.pos[0] + 0.42 * sin,
                        room.floor_y + 0.79,
                        s.pos[2] + 0.42 * cos,
                    ],
                )
            })
            .collect();
        assert!(chairs.len() > 1);
        life.enable_cafe_life = true;
        for &(slot, plate) in &chairs[..chairs.len() - 1] {
            life.register_table_meal(venue, slot, plate, 450).unwrap();
        }
        assert_eq!(life.posted_meal(0), None);
        let (last, plate) = *chairs.last().unwrap();
        life.register_table_meal(venue, last, plate, 600).unwrap();
        assert_eq!(life.posted_meal(0), None);
        let id = life.citizens[0].id;
        life.venues.get_mut(venue).unwrap().slots[last as usize].occupant = id;
        life.interactions
            .sync_venue(life.venues.get(venue).unwrap());
        assert_eq!(life.posted_meal(0), Some((450, chairs.len() - 1)));
        assert_eq!(life.posted_meal(1), None);
        assert_eq!(life.posted_meal(u32::MAX), None);
        let first = fixture(venue, chairs[0].0);
        assert_eq!(life.interactions.request(id, first, Use::Sit), Claim::Ready);
        assert_eq!(life.posted_meal(0), None);
        life.interactions.cancel(id);
        assert_eq!(life.posted_meal(0), Some((450, chairs.len() - 1)));
        life.enable_cafe_life = false;
        assert_eq!(life.posted_meal(0), None);
        life.enable_cafe_life = true;
        let room = life.venues.get_mut(venue).unwrap();
        room.kind = VenueKind::House;
        assert_eq!(life.posted_meal(0), None);
        let room = life.venues.get_mut(venue).unwrap();
        room.kind = VenueKind::Cafe;
        for &(slot, _) in &chairs {
            room.slots[slot as usize].occupant = id;
        }
        assert_eq!(life.posted_meal(0), None);
    }
}
