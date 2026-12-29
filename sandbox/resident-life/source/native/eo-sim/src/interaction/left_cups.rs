//! Venue custody starts only when a paid guest leaves a real table placement.
//! A later sale may reuse the guest's carry key, but never this cup's identity.
use super::*;
use crate::cafe::{CafeReceipt, MenuItem};

const MAX_GRIP_GAP_M: f64 = 0.04;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct LeftCup {
    /// Physical object key after the guest releases their reusable carry key.
    pub id: u64,
    pub guest: u32,
    pub serial: u64,
    pub object: u64,
    pub item: MenuItem,
    pub venue: u32,
    pub seat: SlotId,
    pub table: u16,
    pub surface: u64,
    /// World metres and the yaw of the lid's local +Z edge.
    pub point: [f64; 3],
    pub yaw: f32,
    pub worker: Option<u32>,
    pub held: bool,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Clearing {
    enabled: bool,
    next: u32,
    pub(super) cups: BTreeMap<u64, LeftCup>,
    receivers: BTreeMap<u64, u32>,
}

impl Clearing {
    /// Ordinary grab and release operations cannot bypass the cleanup path.
    pub(super) fn protected(&self, id: u64) -> bool {
        self.enabled && (self.cups.contains_key(&id) || self.receivers.contains_key(&id)
            || id as u32 & SURFACE != 0 && self.cups.values().any(|c| !c.held && c.surface == id))
    }

    pub(super) fn cancel_claims(&mut self, worker: u32) {
        for cup in self.cups.values_mut().filter(|c| !c.held && c.worker == Some(worker)) {
            cup.worker = None;
        }
    }
}

impl LifeSim {
    pub fn enable_table_clearing(&mut self) {
        self.interactions.clearing.enabled = true;
    }
}

impl Interactions {
    pub fn left_cups(&self) -> impl Iterator<Item = &LeftCup> {
        self.clearing.cups.values()
    }

    pub fn left_cup(&self, id: u64) -> Option<&LeftCup> {
        self.clearing.cups.get(&id)
    }

    pub(crate) fn table_clearing_enabled(&self) -> bool {
        self.clearing.enabled
    }

    pub(crate) fn seat_available_for_cup(&self, venue: u32, seat: SlotId) -> bool {
        let surface = fixture(venue, SURFACE | seat);
        self.get(surface).is_none_or(|s| s.occupant.is_none() && s.reserved.is_none())
            && !self.clearing.protected(surface)
    }

    /// Move the original contact and its placement before ordinary visit
    /// cancellation. A new ticket can immediately use the old carry key.
    pub(crate) fn leave_table_cup(&mut self, v: &Venue, receipt: &CafeReceipt) -> bool {
        let guest = receipt.guest;
        let object = receipt.object;
        if !self.clearing.enabled || receipt.venue != v.id || guest == ID_NONE
            || receipt.serial == 0 || receipt.pickup_s.is_none()
            || object != belonging(guest, Use::Carry)
            || self.left_cups().any(|c| c.guest == guest && c.serial == receipt.serial)
        {
            return false;
        }
        let Some(placement) = self.supports.get(&object).copied() else { return false };
        let surface = placement.surface;
        let seat = surface as u32 & !SURFACE;
        let Some(mark) = v.slots.get(seat as usize) else { return false };
        let Some(point) = crate::cafe_life::cup_on_table(v, seat) else { return false };
        let yaw = crate::geom::normalize_angle(mark.heading + std::f64::consts::PI) as f32;
        if surface != fixture(v.id, SURFACE | seat) || mark.kind != Slot::CafeSeat
            || placement.slide.is_some() || !yaw.is_finite()
            || !self.get(object).is_some_and(|c| c.venue == v.id && c.action == Use::Carry
                && c.owner == Some(guest) && c.reserved == Some(guest)
                && c.occupant.is_none() && c.load.is_some() && c.point == point)
            || !self.get(surface).is_some_and(|s| s.venue == v.id && s.action == Use::SetDown
                && s.accepts(guest) && s.occupant == Some(guest) && s.reserved == Some(guest)
                && s.point == point)
        {
            return false;
        }
        let Some(next) = self.clearing.next.checked_add(1) else { return false };
        let id = fixture(u32::MAX - 3, next);
        if self.objects.contains_key(&id) {
            return false;
        }
        self.clearing.next = next;
        let mut contact = self.remove_contact(object).unwrap();
        contact.id = id;
        contact.owner = None;
        contact.reserved = None;
        contact.suspended = false;
        contact.waiting.clear();
        self.property.retire(id);
        self.objects.insert(id, contact);
        let landing = self.objects.get_mut(&surface).unwrap();
        landing.occupant = None;
        landing.reserved = None;
        landing.suspended = false;
        self.supports.remove(&object);
        self.supports.insert(id, Placement::resting(surface));
        self.clearing.cups.insert(id, LeftCup {
            id, guest, serial: receipt.serial, object, item: receipt.item, venue: v.id,
            seat, table: mark.group, surface, point, yaw, worker: None, held: false,
        });
        true
    }

    pub fn claim_left_cup(&mut self, id: u64, worker: u32, v: &Venue) -> bool {
        let Some(cup) = self.clearing.cups.get_mut(&id) else { return false };
        if worker == ID_NONE || cup.venue != v.id || cup.worker.is_some()
            || !v.counter.as_ref().is_some_and(|c| c.barista == worker)
        {
            return false;
        }
        cup.worker = Some(worker);
        true
    }

    pub fn cancel_left_cup(&mut self, id: u64, worker: u32) -> bool {
        let Some(cup) = self.clearing.cups.get_mut(&id) else { return false };
        if cup.worker != Some(worker) || cup.held {
            return false;
        }
        cup.worker = None;
        true
    }

    pub fn lift_left_cup(&mut self, id: u64, worker: u32, shoulder: Point, grip: Point) -> bool {
        let Some(cup) = self.left_cup(id) else { return false };
        if cup.worker != Some(worker) || cup.held || self.on_surface(id) != Some(cup.surface)
            || distance_squared(cup.point, grip) > MAX_GRIP_GAP_M.powi(2)
            || !grip.iter().all(|x| x.is_finite())
            || !self.get(id).is_some_and(|c| c.reachable(shoulder)
                && c.load.is_some_and(Load::can_lift))
        {
            return false;
        }
        self.supports.remove(&id);
        let contact = self.objects.get_mut(&id).unwrap();
        contact.occupant = Some(worker);
        contact.reserved = Some(worker);
        self.clearing.cups.get_mut(&id).unwrap().held = true;
        true
    }

    pub fn move_left_cup(&mut self, id: u64, worker: u32, point: Point, dt: f64) -> bool {
        let Some(cup) = self.clearing.cups.get_mut(&id) else { return false };
        if cup.worker != Some(worker) || !cup.held || !point.iter().all(|x| x.is_finite())
            || !dt.is_finite() || dt <= 0.
        {
            return false;
        }
        cup.point = move_grasp(cup.point, point, dt * 0.99);
        self.objects.get_mut(&id).unwrap().point = cup.point;
        true
    }

    /// Register an independently verified receiving fixture. No ordinary
    /// table, counter, wipe or stock mark qualifies by its action alone.
    pub fn register_cup_disposal(&mut self, v: &Venue, id: u64, point: Point) -> bool {
        if !self.clearing.enabled || v.counter.is_none() || id >> 32 != u64::from(v.id)
            || !self.advertise(Contact::new(id, v.id, Use::SetDown, point, [0., 1., 0.], 0.06, 0.78))
        {
            return false;
        }
        self.clearing.receivers.insert(id, v.id);
        true
    }

    /// An explicit, physical transfer out of the room ends this cup's
    /// lifetime. The receiving contact must be at the hand and the cup.
    pub fn retire_left_cup(&mut self, id: u64, worker: u32, sink: u64, grip: Point) -> bool {
        let Some(cup) = self.left_cup(id) else { return false };
        if cup.worker != Some(worker) || !cup.held || !grip.iter().all(|x| x.is_finite())
            || self.clearing.receivers.get(&sink) != Some(&cup.venue)
            || distance_squared(cup.point, grip) > MAX_GRIP_GAP_M.powi(2)
            || !self.get(sink).is_some_and(|s| s.venue == cup.venue && s.action == Use::SetDown
                && s.occupant.is_none() && s.reserved.is_none() && !s.suspended
                && distance_squared(s.point, grip) <= MAX_GRIP_GAP_M.powi(2)
                && distance_squared(s.point, cup.point) <= MAX_GRIP_GAP_M.powi(2))
        {
            return false;
        }
        self.remove_contact(id);
        self.clearing.cups.remove(&id);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leave(objects: &mut Interactions, room: &Venue, seat: SlotId, serial: u64) -> LeftCup {
        let guest = 184;
        let object = belonging(guest, Use::Carry);
        let point = crate::cafe_life::cup_on_table(room, seat).unwrap();
        let surface = fixture(room.id, SURFACE | seat);
        let mut cup = Contact::new(object, room.id, Use::Carry, point, [0., 1., 0.], CUP_GRIP_RADIUS_M, 0.8);
        cup.owner = Some(guest);
        cup.reserved = Some(guest);
        cup.occupant = Some(guest);
        cup.load = Some(Load::drink(false));
        assert!(objects.advertise(cup));
        assert!(objects.place(guest, object, surface, point));
        let mut receipt = CafeReceipt {
            serial, guest, worker: 385, venue: room.id, object, item: MenuItem::Espresso,
            building_id: Some(room.building_id.clone()),
            ordered_s: 1., paid_s: 2., price_cents: 300, before_cents: 900, after_cents: 600,
            ready_s: Some(3.), handover_s: Some(4.), pickup_s: None, sips_s: vec![6.],
        };
        assert!(!objects.leave_table_cup(room, &receipt));
        receipt.pickup_s = Some(5.);
        assert!(objects.leave_table_cup(room, &receipt));
        assert!(!objects.leave_table_cup(room, &receipt));
        objects.cancel(guest);
        assert!(objects.get(object).is_none());
        let cup = *objects.left_cups().find(|c| c.serial == serial).unwrap();
        assert_eq!((cup.point, cup.surface, cup.object), (point, surface, object));
        assert_eq!(objects.on_surface(cup.id), Some(surface));
        assert_eq!(objects.get(cup.id).unwrap().point, point);
        assert!(!objects.seat_available_for_cup(room.id, seat));
        cup
    }

    #[test]
    fn two_visits_keep_distinct_cups_until_a_verified_worker_transfer() {
        let (_, mut life, vid, _) = crate::cafe::tests::town(9.);
        assert!(!life.interactions.table_clearing_enabled());
        life.enable_table_clearing();
        let room = life.venues.get_mut(vid).unwrap();
        room.counter.as_mut().unwrap().barista = 385;
        let seats = room.slots.iter().filter(|s| s.kind == Slot::CafeSeat
            && crate::cafe_life::cup_on_table(room, s.id).is_some()).map(|s| s.id).collect::<Vec<_>>();
        let objects = &mut life.interactions;
        objects.sync_venue(room);
        let first = leave(objects, room, seats[0], 1);
        assert!(objects.seat_available_for_cup(vid, seats[1]));
        let next = leave(objects, room, seats[1], 2);
        assert_eq!(first.object, next.object);
        assert_ne!(first.id, next.id);
        assert_eq!(objects.left_cups().copied().collect::<Vec<_>>(), [first, next]);
        assert_eq!(objects.request(184, first.id, Use::Carry), Claim::Unavailable);
        assert_eq!(objects.request(184, first.surface, Use::SetDown), Claim::Unavailable);
        assert!(!objects.claim_left_cup(first.id, 184, room));
        assert!(objects.claim_left_cup(first.id, 385, room));
        assert!(!objects.claim_left_cup(first.id, 385, room));
        assert!(objects.cancel_left_cup(first.id, 385));
        assert_eq!(objects.left_cup(first.id), Some(&first));
        assert!(objects.claim_left_cup(first.id, 385, room));
        assert!(!objects.lift_left_cup(first.id, 385, [0.; 3], first.point));
        assert!(!objects.lift_left_cup(first.id, 385, first.point, next.point));
        assert!(objects.lift_left_cup(first.id, 385, first.point, first.point));
        assert!(!objects.cancel_left_cup(first.id, 385));
        assert!(objects.seat_available_for_cup(vid, seats[0]));
        assert!(!objects.retire_left_cup(first.id, 385, first.surface, first.point));
        let sink = fixture(vid, 1 << 28);
        let mut target = first.point;
        target[1] += 0.12;
        assert!(objects.register_cup_disposal(room, sink, target));
        assert!(!objects.retire_left_cup(first.id, 385, sink, first.point));
        assert!(objects.move_left_cup(first.id, 385, target, 0.1));
        assert!(objects.left_cup(first.id).unwrap().point[1] < target[1]);
        assert!(objects.move_left_cup(first.id, 385, target, 0.1));
        assert!(!objects.retire_left_cup(first.id, 184, sink, target));
        assert!(objects.retire_left_cup(first.id, 385, sink, target));
        assert!(objects.get(first.id).is_none());
        assert_eq!(objects.left_cups().copied().collect::<Vec<_>>(), [next]);
    }
}
