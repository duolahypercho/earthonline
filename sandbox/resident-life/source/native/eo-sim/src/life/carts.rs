//! One shopper owns one cart between pickup and physical return. The route
//! owns both headings. A parked cart never follows a torso turn to the till.
use super::*;
use crate::interaction::CartTarget;
use crate::venues::{
    Venue,
    market::{CartRoute, CartStep, reachable_shelf},
};
use std::collections::BTreeMap;
pub(super) mod pack;

// The last scan requires a separate, short confirmation. Earlier scans
// and time spent in line never hold the shopper's hand on the reader.
const APPROACH_S: f64 = 0.85;
const CONTACT_S: f64 = APPROACH_S + 0.46;
const CONFIRMED_S: f64 = CONTACT_S + 0.20;
const RETREAT_S: f64 = 0.28;
const RELAX_S: f64 = 0.40;
const CLEARANCE_M: f64 = 0.16;

/// Action, engagement and stand-off along the reader's outward normal.
/// Reach solves the palm, whereas Press solves the index. Keep the palm
/// back from the glass while it opens, and hold engagement until the idle
/// hand has room to relax without driving the fingers through the reader.
fn tender_contact(elapsed: f64) -> Option<(crate::interaction::HandAction, f32, f64)> {
    use crate::interaction::HandAction::{Press, Reach};
    if !elapsed.is_finite() || elapsed <= 0. {
        return None;
    }
    let ease = |t: f64| {
        let t = t.clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    if elapsed < APPROACH_S {
        let weight = ease(elapsed / 0.42);
        let approach = ease((elapsed - 0.42) / (APPROACH_S - 0.42));
        return Some((Reach, weight as f32, CLEARANCE_M - 0.055 * approach));
    }
    if elapsed <= CONFIRMED_S {
        return Some((Press, 1., 0.));
    }
    let retreat = (elapsed - CONFIRMED_S) / RETREAT_S;
    if retreat < 1. {
        // Start retreat immediately. A zero-velocity easing curve here
        // leaves the extending index inside the glass for several ticks.
        let distance = CLEARANCE_M - (CLEARANCE_M - 0.02) * (1. - retreat).powi(3);
        return Some((Reach, 1., distance));
    }
    let weight = 1. - ease((elapsed - CONFIRMED_S - RETREAT_S) / RELAX_S);
    if weight <= 0. {
        return None;
    }
    Some((Reach, weight as f32, CLEARANCE_M))
}

#[test]
fn terminal_waits_for_an_aligned_press_then_withdraws_before_relaxing() {
    use crate::interaction::HandAction::{Press, Reach};
    let mut previous_distance = 0.;
    let mut presses = 0;
    let mut relaxed = false;
    for tick in 1..=160 {
        let elapsed = f64::from(tick) / 60.;
        let Some((action, weight, offset)) = tender_contact(elapsed) else {
            assert!(relaxed);
            assert!(elapsed >= CONFIRMED_S + RETREAT_S + RELAX_S);
            continue;
        };
        assert!(weight > 0. && weight <= 1.);
        if elapsed < APPROACH_S {
            assert_eq!(action, Reach);
            assert!(offset >= 0.105);
        } else if elapsed <= CONFIRMED_S {
            assert_eq!((action, weight, offset), (Press, 1., 0.));
            presses += 1;
        } else {
            assert_eq!(action, Reach);
            assert!(offset >= 0.02 && offset >= previous_distance);
            if weight < 1. {
                assert_eq!(offset, CLEARANCE_M);
                relaxed = true;
            }
        }
        previous_distance = offset;
    }
    assert!(presses >= 39);
    assert!(relaxed);
}

#[derive(Default)]
pub(super) struct Carts {
    pub(super) enabled: bool,
    entries: BTreeMap<CitizenId, Trip>,
    packs: pack::Packs,
}

struct Trip {
    venue: VenueId,
    walker: u32,
    dispenser: SlotId,
    route: Option<CartRoute>,
    pose: CartStep,
    grip: f64,
    tender: Option<f64>,
    /// Some once checkout has actually completed or the shopper abandons
    /// the shop. Only successful purchases can leave the shop with a bag.
    returning: Option<bool>,
    wait: f64,
    unable: bool,
    retry: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Advance {
    Pedestrian,
    Moving,
    Ready,
    Returned,
}

fn distance(a: P2, b: P2) -> f64 {
    geom::hypot(a[0] - b[0], a[1] - b[1])
}

/// Select only among eligible free shelves. With no property policy,
/// preserve the native deterministic ordering and preferred index.
pub(super) fn claim_shelf(
    v: &mut Venue, id: CitizenId, prefer: usize, allowed: Option<&[SlotId]>,
) -> Option<SlotId> {
    let Some(allowed) = allowed else {
        return v.claim_free_slot(SmartSlotKind::ShelfBrowseSlot, id, prefer);
    };
    let free: Vec<_> = v.slots.iter()
        .filter(|s| s.kind == SmartSlotKind::ShelfBrowseSlot && s.is_free() && allowed.contains(&s.id))
        .map(|s| s.id).collect();
    if free.is_empty() { return None; }
    let slot = free[prefer % free.len()];
    v.slots.get_mut(slot as usize)?.occupant = id;
    Some(slot)
}

impl Carts {
    pub(super) fn dispenser(&self, v: &mut Venue, cid: CitizenId, prefer: usize) -> Option<SlotId> {
        // A measured dispenser is not a movable cart. The authored cart
        // envelope and pivot are only calibrated in the small district.
        if v.market_floor.is_some() { return None; }
        let available = |s: &&crate::venues::SmartObjectSlot| {
            s.kind == SmartSlotKind::CartDispenser
                && s.is_free()
                && self.dispenser_available(v.id, s.id)
        };
        let n = v.slots.iter().filter(available).count();
        if n == 0 {
            return None;
        }
        let slot = v.slots.iter().filter(available).nth(prefer % n)?.id;
        v.slots[slot as usize].occupant = cid;
        Some(slot)
    }
    pub(super) fn collect(&mut self, c: &Citizen, v: &Venue, slot: SlotId) {
        if !self.enabled || self.entries.contains_key(&c.id) {
            return;
        }
        let Some(source) = v.slots.get(slot as usize) else {
            return;
        };
        if source.kind != SmartSlotKind::CartDispenser
            || source.occupant != c.id
            || distance(c.pos, [source.pos[0], source.pos[2]]) > 0.12
            || (c.yaw - source.heading).cos() < 0.99
        {
            return;
        }
        self.entries.insert(
            c.id,
            Trip {
                venue: v.id,
                walker: c.walker_id,
                dispenser: slot,
                route: None,
                pose: CartStep {
                    pos: c.pos,
                    yaw: c.yaw,
                    cart_yaw: source.heading,
                    speed: 0.,
                    parked: true,
                    ready: false,
                    reversing: false,
                },
                grip: 0.,
                tender: None,
                returning: None,
                wait: 0.,
                unable: false,
                retry: 0.,
            },
        );
    }
    fn entry(&self, c: &Citizen) -> Option<&Trip> {
        self.entries.get(&c.id).filter(|t| t.walker == c.walker_id)
    }
    pub(super) fn prepare_return(&mut self, cid: CitizenId, room: VenueId, paid: bool) -> bool {
        self.settle_pack(cid, room, paid);
        if let Some(t) = self.entries.get_mut(&cid).filter(|t| t.venue == room) {
            t.returning = Some(paid);
            t.route = None;
            t.retry = 0.;
            t.unable = false;
            return true;
        }
        false
    }
    pub(super) fn at_till(&self, c: &Citizen, room: VenueId, slot: SlotId) -> bool {
        self.entry(c).is_none_or(|t| {
            t.venue == room
                && t.returning.is_none()
                && t.grip <= 0.
                && t.pose.ready
                && self.manifest_ready(c)
                && t.tender.is_none_or(|elapsed| elapsed >= CONFIRMED_S)
                && t.route
                    .as_ref()
                    .is_some_and(|r| r.slot() == slot && r.ready())
        })
    }
    pub(super) fn obstacle(&self, c: &Citizen) -> Option<(P2, P2)> {
        let t = self.entry(c)?;
        if !matches!(c.leg,CitizenLeg::InVenue{venue_id,..} if venue_id==t.venue) {
            return None;
        }
        let (s, z) = t.pose.cart_yaw.sin_cos();
        let v = if t.pose.reversing {
            -t.pose.speed
        } else {
            t.pose.speed
        };
        Some(([c.pos[0] + s * 0.90, c.pos[1] + z * 0.90], [v * s, v * z]))
    }

    /// Check both the approach and a possible exit to checkout before
    /// reserving a shelf. The intended section remains authoritative.
    pub(super) fn shelf(
        &mut self,
        c: &Citizen,
        v: &mut Venue,
        prefer: usize,
        last: bool,
        allowed: Option<&[SlotId]>,
    ) -> Option<SlotId> {
        // The stock and reachable-shelf planners both select their own
        // alternatives. Present denied candidates as unavailable in a
        // private snapshot before either planner can choose or reserve one.
        let mut filtered = allowed.and_then(|ids| {
            let denied = |s: &crate::venues::SmartObjectSlot| {
                s.kind == SmartSlotKind::ShelfBrowseSlot && s.is_free() && !ids.contains(&s.id)
            };
            if !v.slots.iter().any(denied) { return None; }
            let mut copy = v.clone();
            for slot in copy.slots.iter_mut().filter(|s| denied(s)) {
                slot.occupant = c.id;
            }
            Some(copy)
        });
        if last && self.uses_packs(c) {
            let Some(copy) = &mut filtered else { return self.food_shelf(c, v) };
            let slot = self.food_shelf(c, copy)?;
            v.slots[slot as usize].occupant = c.id;
            return Some(slot);
        }
        let requested = claim_shelf(v, c.id, prefer, allowed)?;
        let Some(t) = self.entry(c) else {
            return Some(requested);
        };
        v.release_slot(requested, c.id);
        let prev = t.route.as_ref().map(CartRoute::slot);
        let candidates = filtered.as_ref().unwrap_or(v);
        let slot = reachable_shelf(candidates, c.pos, c.yaw, t.pose.cart_yaw, requested, prev)?;
        if allowed.is_some_and(|ids| !ids.contains(&slot)) { return None; }
        let s = v.slots.get_mut(slot as usize)?;
        if !s.is_free() {
            return None;
        }
        s.occupant = c.id;
        Some(slot)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        &mut self,
        c: &mut Citizen,
        v: &mut Venue,
        stage: VenueStage,
        slot: Option<SlotId>,
        pedestrians: &[PedObstacle],
        speed: f64,
        dt: f64,
    ) -> Advance {
        if self
            .entries
            .get(&c.id)
            .is_some_and(|t| t.walker != c.walker_id || t.venue != v.id)
        {
            self.abandon_pack(c);
            self.entries.remove(&c.id);
            return Advance::Pedestrian;
        }
        if stage == VenueStage::ExitVenue && self.entry(c).is_some_and(|t| t.returning.is_none()) {
            self.prepare_return(c.id, v.id, false);
        }
        let Some(t) = self.entries.get_mut(&c.id) else {
            return Advance::Pedestrian;
        };
        c.speed = 0.;
        if dt <= 0. || !dt.is_finite() {
            return Advance::Moving;
        }
        let goal = if t.returning.is_some() {
            t.dispenser
        } else if let Some(s) = slot {
            s
        } else {
            t.unable = true;
            t.wait += dt;
            return Advance::Moving;
        };
        if t.route.as_ref().is_none_or(|r| r.slot() != goal) {
            t.tender = None;
            t.retry = (t.retry - dt).max(0.);
            if t.retry > 0. {
                t.wait += dt;
                return Advance::Moving;
            }
            let empty_back = t.returning.is_some();
            let route = if empty_back {
                let free = v
                    .slots
                    .get(goal as usize)
                    .is_some_and(|s| s.is_free() || s.occupant == c.id);
                free.then(|| CartRoute::return_to_corral(v, c.pos, c.yaw, t.pose.cart_yaw, goal))
                    .flatten()
            } else {
                CartRoute::plan_from_parked(v, c.pos, c.yaw, t.pose.cart_yaw, goal)
            };
            let Some(r) = route else {
                t.unable = true;
                t.retry = 0.75;
                t.wait += dt;
                return Advance::Moving;
            };
            if empty_back {
                v.slots[goal as usize].occupant = c.id;
            }
            t.route = Some(r);
            t.unable = false;
        }
        let route = t.route.as_mut().unwrap();
        // A person first turns to the pushbar, closes both hands, pushes,
        // then opens both hands before facing the shelf or reader.
        let engage = route.needs_grip();
        t.grip = (t.grip + if engage { dt / 0.32 } else { -dt / 0.28 }).clamp(0., 1.);
        c.held_prop = if t.grip > 0. {
            HeldPropKind::ShoppingCart
        } else {
            HeldPropKind::None
        };
        if (engage && t.grip < 1.) || (!engage && t.grip > 0.) {
            t.pose.speed = 0.;
            return Advance::Moving;
        }
        if !route.ready() {
            let near: Vec<_> = pedestrians
                .iter()
                .filter(|p| {
                    p.id != c.walker_id
                        && (p.pos[0] - c.pos[0]).abs() < 3. + p.radius
                        && (p.pos[1] - c.pos[1]).abs() < 3. + p.radius
                })
                .map(|p| (p.pos, p.radius))
                .collect();
            let p = route.step(dt, speed, &near);
            let d = distance(p.pos, c.pos);
            if !p.ready && d <= 1e-9 && (p.yaw - c.yaw).abs() < 1e-8 {
                t.wait += dt;
            }
            c.pos = p.pos;
            c.yaw = p.yaw;
            c.speed = d / dt;
            if c.speed > 0. {
                c.gait +=
                    std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
                if c.speed > 0.10 {
                    c.audio_events |= AUDIO_EVENT_CART_ROLL;
                }
            }
            t.pose = p;
        }
        if !route.ready() {
            return Advance::Moving;
        }
        if let Some(paid) = t.returning {
            let dispenser = t.dispenser;
            if paid && self.retrieve_paid_carton(c, v, dt) {
                return Advance::Moving;
            }
            v.release_slot(dispenser, c.id);
            c.held_prop = if paid && !self.direct_carton(c) {
                HeldPropKind::GroceryBag
            } else {
                HeldPropKind::None
            };
            self.finish_pack(c, paid);
            self.entries.remove(&c.id);
            return Advance::Returned;
        }
        if stage == VenueStage::CheckoutRegister
            && t.pose.parked
            && t.grip <= 0.
            && v.checkout_lanes.iter().any(|l| {
                l.active_shopper_id == c.id && l.shopper_slot == goal && l.items_remaining == 1
            })
        {
            t.tender = Some(t.tender.unwrap_or(0.) + dt);
        } else {
            t.tender = None;
        }
        if stage == VenueStage::BrowseShelf && self.advance_pack(c, v, goal, dt) {
            return Advance::Moving;
        }
        Advance::Ready
    }
}
impl LifeSim {
    /// Snapshot authorization before the caller borrows the venue and
    /// cart mutably. Recheck ownership at the live station on arrival.
    pub(super) fn permitted_shelves(
        &self, c: &Citizen, place: PlaceId, venue: VenueId,
    ) -> Option<Vec<SlotId>> {
        self.property_registry()?;
        Some(self.venues.get(venue).into_iter().flat_map(|v| &v.slots)
            .filter(|s| s.kind == SmartSlotKind::ShelfBrowseSlot
                && self.property_station(c, place, venue, s.id))
            .map(|s| s.id).collect())
    }

    pub(crate) fn terminal_gesture(
        &self,
        c: &Citizen,
        slot: SlotId,
    ) -> Option<(crate::interaction::HandAction, f32, f64)> {
        let Some(t) = self.carts.entry(c) else {
            return Some((crate::interaction::HandAction::Press, 1., 0.));
        };
        if t.returning.is_some()
            || !t.pose.ready
            || !t.route.as_ref().is_some_and(|r| r.slot() == slot)
        {
            return None;
        }
        tender_contact(t.tender?)
    }

    /// Only for a supported market with cart swept-volume routing.
    pub fn enable_market_carts(&mut self) {
        self.carts.enabled = true;
    }
    pub fn market_cart(&self, c: &Citizen, origin: P2) -> Option<CartTarget> {
        let t = self.carts.entry(c)?;
        if !matches!(c.leg,CitizenLeg::InVenue{venue_id,..} if venue_id==t.venue) {
            return None;
        }
        let (s, z) = t.pose.cart_yaw.sin_cos();
        let grip = t.grip * t.grip * (3. - 2. * t.grip);
        let y = self.venues.get(t.venue)?.floor_y;
        Some(CartTarget {
            point: [
                (c.pos[0] - origin[0] + 0.44 * s) as f32,
                (y + 0.96) as f32,
                (c.pos[1] - origin[1] + 0.44 * z) as f32,
            ],
            yaw: t.pose.cart_yaw as f32,
            grip: grip as f32,
            reversing: t.pose.reversing,
        })
    }
    /// Receipt for detecting a blocked approach separately from a parked cart.
    pub fn cart_progress(&self, c: &Citizen) -> Option<(SlotId, bool, bool, f64, bool)> {
        let t = self.carts.entry(c)?;
        Some((
            t.route.as_ref().map_or(t.dispenser, CartRoute::slot),
            t.pose.ready,
            t.returning.is_some(),
            t.wait,
            t.unable,
        ))
    }
}

#[cfg(test)]
pub(super) fn lock_station_room(life: &mut LifeSim, place: PlaceId) {
    use crate::property::{Access, Action, Actor, Address, Document, Node, Registry, SCHEMA, Scope, Tag};
    let actor = &life.citizens[0];
    let roster = [Actor { resident: actor.id, household: actor.profile.household_id }];
    let scope = Scope { map: "fixture".into(), world: 0, seed: life.seed };
    let node = Node {
        at: Address::building(life.places.get(place).unwrap().building_id.clone()),
        name: "room".into(), kind: "building".into(), asset: None, plan: None,
        possible: vec![Action::Enter],
    };
    let mut tag = Tag::new(&node);
    tag.access = Access::Locked;
    let doc = Document { version: SCHEMA, scope: scope.clone(), tags: vec![tag] };
    let registry = Registry::compile(doc, &scope, vec![node], &roster).unwrap();
    life.install_properties(registry, &scope).unwrap();
}

#[test]
fn denied_shelf_is_never_reserved_and_untagged_selection_is_unchanged() {
    let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
    let c = &life.citizens[0];
    let place = c.home_place;
    let id = c.id;
    let p = life.places.get(place).unwrap();
    let mut layout = crate::venues::house_layout(&p.building_id, "home", p.door.pos, p.door.normal, 0.);
    layout.slots[1].kind = SmartSlotKind::ShelfBrowseSlot;
    layout.slots[2].kind = SmartSlotKind::ShelfBrowseSlot;
    let venue = life.venues.register(layout);
    assert!(life.permitted_shelves(&life.citizens[0], place, venue).is_none());
    let room = life.venues.get_mut(venue).unwrap();
    assert_eq!(claim_shelf(room, id, 1, None), Some(2));
    room.release_slot(2, id);
    assert_eq!(claim_shelf(room, id, 1, Some(&[1])), Some(1));
    room.release_slot(1, id);
    lock_station_room(&mut life, place);
    let allowed = life.permitted_shelves(&life.citizens[0], place, venue).unwrap();
    assert!(allowed.is_empty());
    let room = life.venues.get_mut(venue).unwrap();
    assert_eq!(claim_shelf(room, id, 0, Some(&allowed)), None);
    assert!(room.slots[1].is_free() && room.slots[2].is_free());
}
