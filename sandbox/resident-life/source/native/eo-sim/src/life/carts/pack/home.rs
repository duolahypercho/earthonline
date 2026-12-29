//! A paid carton is still on the flap when its cart arrives at the corral.
//! Track the actual retrieval and home deposit separately from the sale.
use super::*;
use crate::interaction::fixture;
use crate::life::{CitizenLeg, PlaceId, PlaceKind, VenueStage, WalkPurpose};
use anyhow::{Context, Result, ensure};

const GRASP: f64 = 0.90;
const LIFT: f64 = 1.45;
const CROSS: f64 = 2.05;
const LEAVE: f64 = 2.55;
const LANDING: f64 = 1.30;
const RELEASE: f64 = 1.85;
const HEIGHT: f64 = 0.28;

#[derive(Clone, Copy)]
pub(super) struct Surface {
    pub(super) slot: SlotId,
    pub(super) top: Point,
}

#[derive(Clone, Copy)]
pub(super) enum Transfer {
    Retrieving(f64),
    Walking,
    Lowering {
        venue: VenueId,
        elapsed: f64,
        top: Point,
    },
}

impl Transfer {
    pub(super) fn home(self) -> Option<VenueId> {
        match self {
            Self::Lowering { venue, .. } => Some(venue),
            _ => None,
        }
    }
}

#[derive(Default)]
pub(super) struct Storage {
    enabled: bool,
    pub(super) counters: BTreeMap<VenueId, Surface>,
    pub(super) stored: BTreeMap<VenueId, (Manifest, u32)>,
    // Keep the real counter claim through the frame recording delivery.
    pub(super) leaving: BTreeMap<CitizenId, (u32, VenueId, SlotId)>,
}

fn carry_point(pos: P2, yaw: f64, floor: f64) -> Point {
    let (s, c) = yaw.sin_cos();
    [
        pos[0] + 0.30 * s - 0.28 * c,
        floor + 1.12,
        pos[1] + 0.30 * c + 0.28 * s,
    ]
}

fn lift(pos: P2, yaw: f64, floor: f64, time: f64) -> Point {
    let source = grip(pos, yaw, floor);
    let carry = carry_point(pos, yaw, floor);
    let high = [source[0], floor + 1.32, source[2]];
    let across = [carry[0], high[1], carry[2]];
    if time < LIFT {
        lerp(source, high, blend(time, GRASP, LIFT))
    } else if time < CROSS {
        lerp(high, across, blend(time, LIFT, CROSS))
    } else {
        lerp(across, carry, blend(time, CROSS, LEAVE))
    }
}

fn lower(pos: P2, yaw: f64, floor: f64, top: Point, t: f64) -> Point {
    let carry = carry_point(pos, yaw, floor);
    let high = [carry[0], floor + 1.32, carry[2]];
    let above = [top[0], high[1], top[2]];
    if t < 0.40 {
        lerp(carry, high, blend(t, 0., 0.40))
    } else if t < 0.95 {
        lerp(high, above, blend(t, 0.40, 0.95))
    } else {
        lerp(above, top, blend(t, 0.95, LANDING))
    }
}

fn on_foot(c: &Citizen) -> bool {
    c.materialized
        && matches!(
            c.leg,
            CitizenLeg::InVenue {
                stage: VenueStage::ExitVenue | VenueStage::HomeRest,
                ..
            } | CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(_),
                ..
            } | CitizenLeg::InsidePortal { .. }
                | CitizenLeg::EnterBuilding { .. }
        )
}

pub(super) fn held_point(c: &Citizen, m: &Manifest) -> Option<Point> {
    if !on_foot(c) || !c.yaw.is_finite() || !c.pos.into_iter().all(f64::is_finite) {
        return None;
    }
    // A walking actor has no indoor elevation. The native hand is
    // expressed relative to the drawn ground on these outdoor samples.
    let floor = if c.y.is_finite() { c.y } else { 0. };
    Some(match m.transfer? {
        Transfer::Retrieving(t) => lift(c.pos, c.yaw, floor, t),
        Transfer::Walking => carry_point(c.pos, c.yaw, floor),
        Transfer::Lowering { top, elapsed, .. } => lower(c.pos, c.yaw, floor, top, elapsed),
    })
}

impl Carts {
    pub(in crate::life) fn take_home_enabled(&self) -> bool {
        self.packs.home.enabled
    }

    pub(in crate::life) fn direct_carton(&self, c: &Citizen) -> bool {
        self.packs.active.get(&c.id).is_some_and(|m| {
            m.walker == c.walker_id
                && m.purchase.is_some()
                && matches!(m.state, State::HomeCarry | State::Placed)
        })
    }

    pub(in crate::life) fn bind_sale(&mut self, id: CitizenId, ordinal: u32) {
        if self.take_home_enabled()
            && let Some(m) = self.packs.active.get_mut(&id)
            && m.state == State::Cart
            && m.purchase.is_none()
        {
            m.purchase = Some((u64::from(id) << 32) | u64::from(ordinal));
        }
    }

    /// Keep the cart and its dispenser claimed until the actual lift is
    /// clear of the handle. A failed reach holds the paid stock in place.
    pub(in crate::life) fn retrieve_paid_carton(
        &mut self,
        c: &Citizen,
        v: &Venue,
        dt: f64,
    ) -> bool {
        let Some(m) = self
            .packs
            .active
            .get_mut(&c.id)
            .filter(|m| m.purchase.is_some())
        else {
            return false;
        };
        let Some(t) = self.entries.get(&c.id) else {
            return true;
        };
        let Some(mark) = v.slots.get(m.dispenser as usize) else {
            return true;
        };
        if m.walker != c.walker_id
            || t.walker != c.walker_id
            || t.venue != v.id
            || m.stock.venue != v.id
            || t.dispenser != m.dispenser
            || t.returning != Some(true)
            || !t.pose.ready
            || !t.pose.parked
            || t.grip > 0.
            || mark.occupant != c.id
            || mark.kind != SmartSlotKind::CartDispenser
            || !on_foot(c)
            || c.speed.abs() > 0.05
            || (c.y - v.floor_y).abs() > 0.01
            || (c.pos[0] - mark.pos[0]).hypot(c.pos[1] - mark.pos[2]) > 0.01
            || (c.yaw - t.pose.cart_yaw).cos() < 0.9999
            || !dt.is_finite()
            || dt <= 0.
        {
            return true;
        }
        let elapsed = match m.transfer {
            None if m.state == State::Paid => 0.,
            Some(Transfer::Retrieving(t)) => t,
            Some(Transfer::Walking) => return false,
            _ => return true,
        };
        let next = (elapsed + dt.min(1. / 30.)).min(LEAVE);
        let point = lift(c.pos, c.yaw, v.floor_y, next);
        if !reachable_grasp(c.pos, c.yaw, v.floor_y, point) {
            return true;
        }
        if next + 1e-9 >= GRASP {
            m.state = State::HomeCarry;
        }
        m.point = point;
        m.yaw = c.yaw;
        if next + 1e-9 >= LEAVE {
            m.transfer = Some(Transfer::Walking);
            false
        } else {
            m.transfer = Some(Transfer::Retrieving(next));
            true
        }
    }

    pub(in crate::life) fn consume_stored_carton(&mut self, venue: VenueId, pantry: u32) {
        let Some((_, remaining)) = self.packs.home.stored.get_mut(&venue) else {
            return;
        };
        // Use preexisting pantry servings first. Only stock from a
        // witnessed purchase is represented by a physical carton.
        *remaining = (*remaining).min(pantry);
        if *remaining == 0 {
            self.packs.home.stored.remove(&venue);
        }
    }
}

impl LifeSim {
    pub fn enable_take_home(&mut self) {
        self.enable_market_packs();
        self.carts.packs.home.enabled = true;
    }

    /// Register a real support beside the preparation board, in world
    /// coordinates. The supplied elevation is the counter, not the grip.
    pub fn register_home_storage(
        &mut self,
        venue: VenueId,
        prep: SlotId,
        surface: Point,
    ) -> Result<()> {
        let v = self.venues.get(venue).context("unknown storage room")?;
        let mark = v.slots.get(prep as usize).context("unknown storage mark")?;
        let top = [surface[0], surface[1] + HEIGHT, surface[2]];
        let pos = [mark.pos[0], mark.pos[2]];
        let (s, c) = mark.heading.sin_cos();
        let ahead = (surface[0] - pos[0]) * s + (surface[2] - pos[1]) * c;
        let side = (surface[0] - pos[0]) * c - (surface[2] - pos[1]) * s;
        ensure!(
            self.carts.take_home_enabled()
                && v.kind == VenueKind::House
                && self.kitchen_station(venue, prep)
                && mark.kind == SmartSlotKind::ShelfBrowseSlot
                && mark.id == prep
                && surface.into_iter().all(f64::is_finite)
                && (0.45..=0.66).contains(&ahead)
                && (-0.80..=-0.30).contains(&side)
                && (0.80..=1.02).contains(&(surface[1] - v.floor_y))
                && reachable_grasp(pos, mark.heading, v.floor_y, top)
                && !self.carts.packs.home.counters.contains_key(&venue),
            "invalid or unreachable home storage"
        );
        self.carts
            .packs
            .home
            .counters
            .insert(venue, Surface { slot: prep, top });
        Ok(())
    }

    /// Capacity known before leaving home or work. The stock and checkout
    /// checks still happen in person and may independently refuse a sale.
    pub(in crate::life) fn home_storage_blocker(&self, c: &Citizen) -> Option<&'static str> {
        if !self.carts.take_home_enabled() {
            return None;
        }
        let storage=&self.carts.packs.home;
        let room=self.places.get(c.home_place).and_then(|p|self.venues.by_building(&p.building_id));
        match room {
            Some(id) if storage.stored.contains_key(&id) => Some("storage_occupied"),
            Some(id) if storage.counters.get(&id)
                .is_some_and(|s| self.property_station(c, c.home_place, id, s.slot)) => None,
            Some(id) if storage.counters.contains_key(&id) => Some("storage_unavailable"),
            _ => Some("no_storage"),
        }
    }

    pub(in crate::life) fn can_sell_carton(&self, c: &Citizen, room: VenueId) -> bool {
        if !self.carts.take_home_enabled() {
            return true;
        }
        let Some(home) = self
            .places
            .get(c.home_place)
            .and_then(|p| self.venues.by_building(&p.building_id))
        else {
            return false;
        };
        let storage = &self.carts.packs.home;
        storage.counters.get(&home)
            .is_some_and(|s| self.property_station(c, c.home_place, home, s.slot))
            && !storage.stored.contains_key(&home)
            && self.carts.uses_packs(c)
            && self.carts.manifest_ready(c)
            && self.carts.packs.active.get(&c.id).is_some_and(|m| {
                m.stock.venue == room && m.purchase.is_none() && m.walker == c.walker_id
                    && m.path.is_some()
                    && self.carts.packs.spent.contains(&m.stock.object)
            })
    }

    pub fn carrying_carton(&self, c: &Citizen) -> bool {
        self.carts.direct_carton(c) && self.household(c.id).is_some_and(|h| h.carrying)
    }

    pub(in crate::life) fn take_home_station(
        &mut self,
        index: usize,
        venue: VenueId,
        place: PlaceId,
    ) -> Option<(SlotId, Vec<Point>)> {
        let c = self.citizens.get(index)?;
        let v = self.venues.get(venue)?;
        let surface = self.carts.packs.home.counters.get(&venue)?;
        let mark = v.slots.get(surface.slot as usize)?;
        if !self.carrying_carton(c)
            || !on_foot(c)
            || c.home_place != place
            || v.kind != VenueKind::House
            || self.places.get(place)?.kind != PlaceKind::Home
            || self.places.get(place)?.building_id != v.building_id
            || !self.property_station(c, place, venue, mark.id)
            || !mark.is_free()
            || self.resident_interrupted(c.id)
            || self.is_boarding(c.id)
            || self.carts.packs.home.stored.contains_key(&venue)
            || self
                .interactions
                .get(fixture(venue, mark.id))
                .is_some_and(|claim| {
                    claim.suspended
                        || claim.reserved.is_some()
                        || claim.occupant.is_some()
                        || claim.owner.is_some()
                        || !claim.waiting.is_empty()
                })
        {
            return None;
        }
        let path = v.find_path([c.pos[0], v.floor_y, c.pos[1]], mark.pos);
        if path.last() != Some(&mark.pos) || !path.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let slot = mark.id;
        self.venues.get_mut(venue)?.slots[slot as usize].occupant = c.id;
        Some((slot, path))
    }

    /// Called only after the household has checked the completed route,
    /// resident, home, claim, speed and station contact for this tick.
    pub(in crate::life) fn set_down_carton(
        &mut self,
        index: usize,
        venue: VenueId,
        slot: SlotId,
        dt: f64,
        servings: u32,
    ) -> bool {
        let c = &self.citizens[index];
        let Some(surface) = self.carts.packs.home.counters.get(&venue).copied() else {
            return false;
        };
        let Some(v) = self.venues.get(venue) else {
            return false;
        };
        if surface.slot != slot
            || !self.property_occupancy(c, c.home_place, venue, slot)
            || !self.carrying_carton(c)
            || !on_foot(c)
            || !dt.is_finite()
            || dt <= 0.
            || self.carts.packs.home.stored.contains_key(&venue)
            || (c.yaw - v.slots[slot as usize].heading).cos() < 0.9999
            || (c.y - v.floor_y).abs() > 0.01
        {
            return false;
        }
        let Some(m) = self.carts.packs.active.get_mut(&c.id) else {
            return false;
        };
        let elapsed = match m.transfer {
            Some(Transfer::Walking) => 0.,
            Some(Transfer::Lowering {
                venue: home,
                elapsed,
                top,
            }) if home == venue && top == surface.top => elapsed,
            _ => return false,
        };
        let next = (elapsed + dt.min(1. / 30.)).min(RELEASE);
        let point = lower(c.pos, c.yaw, v.floor_y, surface.top, next);
        if !reachable_grasp(c.pos, c.yaw, v.floor_y, point) {
            return false;
        }
        m.transfer = Some(Transfer::Lowering {
            venue,
            elapsed: next,
            top: surface.top,
        });
        m.point = point;
        m.yaw = c.yaw;
        if next >= LANDING {
            m.state = State::Placed;
        }
        if next + 1e-9 < RELEASE {
            return false;
        }
        let mut item = self.carts.packs.active.remove(&c.id).unwrap();
        item.state = State::Stored;
        self.carts.packs.home.stored.insert(venue, (item, servings));
        self.carts
            .packs
            .home
            .leaving
            .insert(c.id, (c.walker_id, venue, slot));
        true
    }

    pub(in crate::life) fn leave_storage(&mut self, index: usize) {
        let c = &self.citizens[index];
        // Keep a paid item in hand if access ends during lowering. Once
        // physically placed, leave its support and sale record intact.
        if let Some(m) = self.carts.packs.active.get(&c.id)
            && m.walker == c.walker_id && m.state == State::HomeCarry
            && let Some(Transfer::Lowering { venue, .. }) = m.transfer
            && self.carts.packs.home.counters.get(&venue)
                .is_none_or(|s| !self.property_occupancy(c, c.home_place, venue, s.slot))
        {
            self.carts.packs.active.get_mut(&c.id).unwrap().transfer = Some(Transfer::Walking);
        }
        let c = &mut self.citizens[index];
        let Some((walker, venue, slot)) = self.carts.packs.home.leaving.remove(&c.id) else {
            return;
        };
        if c.walker_id != walker {
            return;
        }
        if let Some(v) = self.venues.get_mut(venue) {
            v.release_slot(slot, c.id);
        }
        if let CitizenLeg::InVenue {
            venue_id,
            stage: VenueStage::HomeRest,
            slot_id,
            nav_path,
            nav_idx,
            dwell_s,
            ..
        } = &mut c.leg
            && *venue_id == venue
            && *slot_id == Some(slot)
        {
            *slot_id = None;
            nav_path.clear();
            *nav_idx = 0;
            *dwell_s = 0.;
        }
    }

    pub(in crate::life) fn stored_carton(&self, venue: VenueId, origin: P2) -> Option<MarketPack> {
        self.carts
            .packs
            .home
            .stored
            .get(&venue)
            .map(|(m, servings)| {
                let mut item = m.stock.receipt(m.point, m.yaw, State::Stored, origin);
                item.purchase = m.purchase;
                item.home_venue = Some(venue);
                item.servings = Some(*servings);
                item
            })
    }

    pub fn stored_cartons(&self, venue: VenueId, origin: P2) -> Vec<MarketPack> {
        self.stored_carton(venue, origin).into_iter().collect()
    }

    /// The room may be shared. Only the original buyer can count a stored
    /// carton as part of their own pantry, including behind older servings.
    pub(in crate::life) fn resident_carton(
        &self,
        c: &Citizen,
        venue: VenueId,
        pantry: u32,
    ) -> Option<MarketPack> {
        let (m, remaining) = self.carts.packs.home.stored.get(&venue)?;
        let purchase = m.purchase?;
        if !self.carts.take_home_enabled()
            || m.walker != c.walker_id
            || (purchase >> 32) != u64::from(c.id)
            || m.state != State::Stored
            || !self.carts.packs.spent.contains(&m.stock.object)
            || *remaining == 0
            || *remaining > pantry
        {
            return None;
        }
        self.stored_carton(venue, [0.; 2])
    }

    /// Older pantry servings are used first. Attach the sale only when this
    /// debit reaches the carton.
    pub(in crate::life) fn serving_carton(
        &self,
        c: &Citizen,
        venue: VenueId,
        pantry: u32,
    ) -> Option<MarketPack> {
        self.resident_carton(c, venue, pantry)
            .filter(|pack| pack.servings == Some(pantry))
    }

    pub(crate) fn take_home_pose(
        &self,
        c: &Citizen,
        origin: P2,
        pose: &mut Option<InteractionPose>,
    ) {
        // The counter remains claimed for the delivery receipt. Its generic
        // shelf handle must not restart a reach on the release frame.
        if let Some(&(walker, venue, slot)) = self.carts.packs.home.leaving.get(&c.id)
            && walker == c.walker_id
            && let Some(pose) = pose
            && pose
                .hand
                .is_some_and(|h| h.object_id == fixture(venue, slot))
        {
            pose.hand = None;
            pose.look_at = None;
        }
        let Some(m) = self.carts.packs.active.get(&c.id) else {
            return;
        };
        if m.walker != c.walker_id || !on_foot(c) || m.purchase.is_none() {
            return;
        }
        let Some(transfer) = m.transfer else { return };
        if let Transfer::Lowering { venue, .. } = transfer
            && self.carts.packs.home.counters.get(&venue)
                .is_none_or(|s| !self.property_occupancy(c, c.home_place, venue, s.slot))
        {
            return;
        }
        if let Transfer::Lowering { venue, .. } = transfer
            && m.state == State::Placed
            && !matches!(c.leg, CitizenLeg::InVenue {
                venue_id, stage: VenueStage::HomeRest, slot_id: Some(slot), ..
            } if venue_id == venue && self.carts.packs.home.counters.get(&venue)
                .is_some_and(|surface| surface.slot == slot))
        {
            return;
        }
        let (action, weight) = match transfer {
            Transfer::Retrieving(t) if t < 0.70 => (HandAction::Reach, blend(t, 0., 0.70)),
            Transfer::Retrieving(_) if m.state == State::Paid => (HandAction::Grip, 1.),
            Transfer::Lowering { elapsed, .. } if m.state == State::Placed => {
                (HandAction::Release, 1. - blend(elapsed, LANDING, RELEASE))
            }
            _ => (HandAction::Carry, 1.),
        };
        let Some(point) = held_point(c, m) else {
            return;
        };
        let target = pose.get_or_insert_with(InteractionPose::default);
        target.hand = Some(HandTarget {
            point: local(point, origin),
            normal: [-c.yaw.sin() as f32, 0., -c.yaw.cos() as f32],
            up: [0., 1., 0.],
            left: false,
            radius_m: HALF,
            action,
            object_id: m.stock.object,
            weight: weight as f32,
        });
        target.hand_mass_kg[1] = if action == HandAction::Carry {
            0.46
        } else {
            0.
        };
        if !matches!(transfer, Transfer::Walking) {
            target.look_at = Some(local(point, origin));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::HouseholdState;
    use crate::venues::house_layout;

    #[test]
    fn checkout_receipt_requires_the_actual_depleted_carton() {
        use crate::life::kitchen::tests::kitchen_with_delivery;
        use std::sync::Arc;

        let (mut life, _, id, home) = kitchen_with_delivery(false, 0.9, true);
        life.enable_take_home();
        let mark = &life.venues.get(home).unwrap().slots[2];
        let (s, c) = mark.heading.sin_cos();
        let surface = [
            mark.pos[0] + 0.52 * s - 0.42 * c,
            0.926,
            mark.pos[2] + 0.52 * c + 0.42 * s,
        ];
        life.register_home_storage(home, 2, surface).unwrap();
        assert!(life.set_cafe_balance(id, 1000));
        let layout = super::super::tests::district_layout();
        let mut places = life.places.all().to_vec();
        let mut site = places[0].clone();
        let place_id = places.len() as u32;
        site.id = place_id;
        site.kind = PlaceKind::Supermarket;
        site.building_id = layout.building_id.clone();
        places.push(site);
        life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        let room = life.venues.register(layout);
        let v = life.venues.get_mut(room).unwrap();
        let shopper = &mut life.citizens[0];
        let dispenser = &mut v.slots[0];
        dispenser.occupant = id;
        shopper.pos = [dispenser.pos[0], dispenser.pos[2]];
        shopper.yaw = dispenser.heading;
        life.carts.collect(shopper, v, 0);
        let (lane, slot) = v.join_checkout_queue(id, 2, 30.).unwrap();
        let [x, y, z] = v.slots[slot as usize].pos;
        shopper.pos = [x, z];
        shopper.y = y;
        shopper.leg = CitizenLeg::InVenue {
            venue_id: room,
            place_id,
            stage: VenueStage::CheckoutRegister,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(slot),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: Some(lane),
        };
        let mut events = Vec::new();
        for dt in [1.1, 1.05] {
            v.step_with_checkout_arrival(dt, &[shopper.pos], &mut events, |_, _| Some(shopper.pos));
        }
        let stock = stock(v, 10).unwrap()[0];
        let mark = &v.slots[10];
        let path = Path::new([mark.pos[0], mark.pos[2]], y, stock.point, mark.heading, 0.).unwrap();
        let (point, yaw) = path.sample(DURATION);
        life.carts.packs.active.insert(id, Manifest {
            stock,
            walker: shopper.walker_id,
            dispenser: 0,
            state: State::Cart,
            path: Some(path),
            elapsed: DURATION,
            point,
            yaw,
            purchase: None,
            transfer: None,
        });
        assert!(!life.household_checkout(room, lane, id, 1.));
        assert_eq!(life.resident_balance_cents(id), Some(1000));
        assert!(life.household_events().all(|e| e.pack.is_none()));
        life.carts.packs.spent.insert(stock.object);
        assert!(life.household_checkout(room, lane, id, 2.));
        assert!(!life.household_checkout(room, lane, id, 2.));
        let receipt = life.household_events().last().unwrap();
        assert_eq!((receipt.kind, receipt.amount_cents, receipt.balance_cents), ("purchase", -500, 500));
        let pack = receipt.pack.unwrap();
        assert_eq!(pack.object, stock.object);
        assert_eq!(pack.purchase, Some((u64::from(id) << 32) | 1));
        assert_eq!(pack.state, "cart");
        assert!(receipt.food_object.is_none());
    }

    #[test]
    fn pickup_clears_the_bar_and_keeps_the_carton_in_reach() {
        let pos = [100078.5, -2.935];
        for yaw in [-std::f64::consts::PI, 0., 0.37] {
            let mut previous = lift(pos, yaw, 2., 0.);
            for tick in 1..=153 {
                let p = lift(pos, yaw, 2., f64::from(tick) / 60.);
                assert!(reachable_grasp(pos, yaw, 2., p));
                let ahead = (p[0] - pos[0]) * yaw.sin() + (p[2] - pos[1]) * yaw.cos();
                if (ahead - 0.44).abs() < 0.069 {
                    assert!(p[1] - HEIGHT > 2.979, "intersected bar at {tick}");
                }
                assert!(
                    p.iter()
                        .zip(previous)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        < 0.025_f64.powi(2)
                );
                previous = p;
            }
            assert_eq!(previous, carry_point(pos, yaw, 2.));
        }
    }

    fn delivery_fixture() -> (LifeSim, VenueId, CitizenId, Stock) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let c = &mut life.citizens[0];
        let id = c.id;
        c.home_place = 1;
        c.work_place = 41;
        c.materialized = true;
        c.held_prop = crate::life::HeldPropKind::None;
        c.speed = 0.;
        c.y = 0.;
        let account: HouseholdState = serde_json::from_value(serde_json::json!({
            "id":id, "walker":c.walker_id, "household":c.profile.household_id,
            "home":1, "work":41, "wage_cents_per_hour":1800, "basket_cents":500,
            "pantry":0, "carrying":true, "earned_cents":0,
            "purchases":1, "deliveries":0, "consumed":0, "remainder":0.
        }))
        .unwrap();
        let home = life.places.get(1).unwrap();
        let mut layout = house_layout(
            &home.building_id,
            "Home",
            home.door.pos,
            home.door.normal,
            0.,
        );
        layout.slots[2].kind = SmartSlotKind::ShelfBrowseSlot;
        let mark = &layout.slots[2];
        let (s, z) = mark.heading.sin_cos();
        let surface = [
            mark.pos[0] + 0.52 * s - 0.42 * z,
            0.926,
            mark.pos[2] + 0.52 * z + 0.42 * s,
        ];
        let seat = &layout.slots[1];
        let plate = [
            seat.pos[0] + 0.42 * seat.heading.sin(),
            0.79,
            seat.pos[2] + 0.42 * seat.heading.cos(),
        ];
        let room = life.venues.register(layout);
        life.restore_household(0, account);
        life.enable_take_home();
        life.register_kitchen(room, 2, 1, plate).unwrap();
        life.register_home_storage(room, 2, surface).unwrap();
        assert!(life.register_home_storage(room, 2, surface).is_err());
        let c = &mut life.citizens[0];
        let mark = &life.venues.get(room).unwrap().slots[2];
        c.pos = [mark.pos[0], mark.pos[2]];
        c.yaw = mark.heading;
        c.leg = CitizenLeg::InVenue {
            venue_id: room,
            place_id: 1,
            stage: VenueStage::HomeRest,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(2),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let item = Stock {
            object: 0x6b00_0000_0063_0a00,
            venue: 99,
            slot: 10,
            point: [0.; 3],
        };
        life.carts.packs.active.insert(
            id,
            Manifest {
                stock: item,
                walker: c.walker_id,
                dispenser: 0,
                state: State::Cart,
                path: None,
                elapsed: DURATION,
                point: item.point,
                yaw: 0.,
                purchase: None,
                transfer: None,
            },
        );
        life.carts.packs.spent.insert(item.object);
        life.carts.bind_sale(id, 1);
        let m = life.carts.packs.active.get_mut(&id).unwrap();
        m.state = State::HomeCarry;
        m.transfer = Some(Transfer::Walking);
        (life, room, id, item)
    }

    #[test]
    fn denied_home_storage_neither_claims_nor_releases_a_paid_carton() {
        let (mut life, room, id, _) = delivery_fixture();
        crate::life::carts::lock_station_room(&mut life, 1);
        assert!(life.take_home_station(0, room, 1).is_none());
        assert!(life.venues.get(room).unwrap().slots[2].is_free());
        life.venues.get_mut(room).unwrap().slots[2].occupant = id;
        assert!(!life.set_down_carton(0, room, 2, 1. / 60., 2));
        let m = &life.carts.packs.active[&id];
        assert!(matches!(m.transfer, Some(Transfer::Walking)));
        assert!(life.stored_cartons(room, [0.; 2]).is_empty());
        assert_eq!(life.household(id).unwrap().pantry, 0);
    }

    #[test]
    fn interrupted_home_delivery_waits_for_the_claim_and_release() {
        let (mut life, room, id, item) = delivery_fixture();
        let purchase = life.carts.packs.active[&id].purchase;
        assert_eq!(purchase, Some((u64::from(id) << 32) | 1));
        assert!(life.saved_household(id).is_err());
        for tick in 1..=10 {
            life.step_households(18., f64::from(tick) / 60., 1. / 60.);
        }
        assert_eq!(life.household(id).unwrap().pantry, 0);
        assert!(life.stored_cartons(room, [0.; 2]).is_empty());
        life.venues.get_mut(room).unwrap().slots[2].occupant = id;
        life.sync_interactions(1. / 60.);
        for tick in 11..=100 {
            life.step_households(18., f64::from(tick) / 60., 1. / 60.);
        }
        let placed = life.market_pack(&life.citizens[0], [0.; 2]).unwrap();
        assert_eq!(placed.state, "placed");
        assert!(!placed.held && placed.paid);
        assert_eq!(life.household(id).unwrap().pantry, 0);
        life.venues.get_mut(room).unwrap().slots[2].occupant = crate::output::ID_NONE;
        life.sync_interactions(1. / 60.);
        for tick in 101..=130 {
            life.step_households(18., f64::from(tick) / 60., 1. / 60.);
        }
        assert_eq!(life.household(id).unwrap().pantry, 0);
        assert!(life.household_events().all(|e| e.kind != "delivery"));
        life.venues.get_mut(room).unwrap().slots[2].occupant = id;
        life.sync_interactions(1. / 60.);
        for tick in 131..=165 {
            life.step_households(18., f64::from(tick) / 60., 1. / 60.);
        }
        let stored = life.stored_cartons(room, [0.; 2]);
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].purchase, purchase);
        assert_eq!(stored[0].object, item.object);
        assert_eq!(stored[0].point, placed.point);
        assert_eq!(stored[0].servings, Some(2));
        assert!(life.market_pack(&life.citizens[0], [0.; 2]).is_none());
        assert!(!life.household(id).unwrap().carrying);
        assert_eq!(life.household(id).unwrap().pantry, 2);
        assert_eq!(
            life.household_events()
                .filter(|e| e.kind == "delivery")
                .count(),
            1
        );
        assert!(life.venues.get(room).unwrap().slots[2].is_free());
        let receipt = life.household_events().find(|e| e.kind == "delivery").unwrap();
        let pack = receipt.pack.unwrap();
        assert_eq!(
            (pack.purchase, pack.object, pack.home_venue),
            (purchase, item.object, Some(room))
        );
        assert_eq!((pack.point, pack.servings), (stored[0].point, Some(2)));
        assert!(receipt.food_object.is_none());
        let buyer = &life.citizens[0];
        let carton = life.resident_carton(buyer, room, 3).unwrap();
        assert_eq!((carton.purchase, carton.servings), (purchase, Some(2)));
        assert!(life.resident_carton(buyer, room, 1).is_none());
        assert!(life.serving_carton(&life.citizens[0], room, 3).is_none());
        let mut stranger = life.citizens[0].clone();
        stranger.walker_id ^= 1;
        assert!(life.serving_carton(&stranger, room, 2).is_none());
        assert!(life.resident_carton(&stranger, room, 2).is_none());
        stranger.walker_id = buyer.walker_id;
        stranger.id = life.citizens[1].id;
        assert!(life.resident_carton(&stranger, room, 2).is_none());
        stranger.walker_id = life.citizens[1].walker_id;
        assert_eq!(stranger.home_place, buyer.home_place);
        assert!(life.resident_carton(&stranger, room, 2).is_none());
        assert!(life.serving_carton(&stranger, room, 2).is_none());
    }

    #[test]
    fn two_home_servings_keep_the_sold_carton_and_distinct_food_ids() {
        use crate::behavior::CitizenDrives;
        use crate::life::kitchen::tests::{delivery_tick, kitchen_with_delivery};

        let (mut life, net, id, room) = kitchen_with_delivery(true, 0.9, true);
        life.enable_take_home();
        let mark = &life.venues.get(room).unwrap().slots[2];
        let (s, c) = mark.heading.sin_cos();
        let surface = [
            mark.pos[0] + 0.52 * s - 0.42 * c,
            0.926,
            mark.pos[2] + 0.52 * c + 0.42 * s,
        ];
        life.register_home_storage(room, 2, surface).unwrap();
        // Seed only the settled holding. Both handoffs below run through
        // the ordinary kitchen and table, including the engaged food claim.
        let shop = life.venues.register(super::super::tests::district_layout());
        let stock = stock(life.venues.get(shop).unwrap(), 10).unwrap()[0];
        let purchase = (u64::from(id) << 32) | 1;
        life.carts.packs.spent.insert(stock.object);
        let point = life.carts.packs.home.counters[&room].top;
        life.carts.packs.home.stored.insert(
            room,
            (
                Manifest {
                    stock,
                    walker: life.citizens[0].walker_id,
                    dispenser: 0,
                    state: State::Stored,
                    path: None,
                    elapsed: DURATION,
                    point,
                    yaw: life.venues.get(room).unwrap().slots[2].heading,
                    purchase: Some(purchase),
                    transfer: None,
                },
                2,
            ),
        );
        let mut first = None;
        for (start, remaining) in [(0., 2), (14_400., 1)] {
            life.behavior.restore_drives(
                id,
                CitizenDrives {
                    hunger: 0.9,
                    ..Default::default()
                },
            );
            let mut food = None;
            for tick in 1..=7000 {
                delivery_tick(&mut life, &net, start + f64::from(tick) * 0.1);
                if let Some((object, _, _)) = life.kitchen_food(id) {
                    food = Some(object);
                }
                if life.household(id).unwrap().pantry < remaining
                    && life.kitchen_action(id).is_none()
                {
                    break;
                }
            }
            let event = life
                .household_events()
                .filter(|e| e.kind == "serving")
                .last()
                .unwrap();
            let pack = event.pack.unwrap();
            assert_eq!(event.food_object, Some(food.unwrap()));
            assert_ne!(event.food_object, first);
            first = event.food_object;
            assert_eq!((pack.object, pack.purchase), (stock.object, Some(purchase)));
            assert_eq!((pack.servings, event.pantry), (Some(remaining), remaining - 1));
            assert_eq!(pack.point, point.map(|v| v as f32));
            assert_eq!(serde_json::to_value(event).unwrap()["food_object"], food.unwrap());
        }
        assert!(life.stored_cartons(room, [0.; 2]).is_empty());
        assert!(life.serving_carton(&life.citizens[0], room, 0).is_none());
        assert_eq!(life.resident_balance_cents(id), Some(125));
        assert_eq!(life.household_events().filter(|e| e.kind == "serving").count(), 2);
    }
}
