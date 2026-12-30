//! A fixed chair has a standing mark beside its cushion. The ordinary
//! walking graph stops outside the chair's measured pedestrian envelope.
use super::{seat_route::FURNITURE_RADIUS, *};
use crate::interaction::{MeasuredChair, SeatSupport};

const SIDE: f64 = 0.445;
const CLEAR_SIDE: f64 = 0.548;
const FORWARD: f64 = 0.14;

#[derive(Clone, Copy, Debug)]
pub(super) struct ChairAisle {
    slot: SlotId,
    sign: f64,
    pub(super) seat: [f64; 3],
    pub(super) mark: [f64; 3],
    pub(super) heading: f64,
    entry: [f64; 3],
    full_clear: bool,
    registered_key: Option<u64>,
    binding: Option<(MeasuredChair, [f64; 3])>,
}

impl ChairAisle {
    fn on_approach(&self, point: P2) -> bool {
        geom::dist_to_polyline(&[xz(self.entry), xz(self.mark)], point[0], point[1]) < 1e-6
    }

    // Only the approach belongs to walking. The movement between the
    // standing mark and the cushion belongs to the sit/rise controller.
    pub(super) fn approach_segment(&self, from: P2, to: P2) -> bool {
        !self.full_clear && from != to && (to == xz(self.mark) || to == xz(self.entry))
            && self.on_approach(from)
    }
}

impl Venue {
    /// Bind a surveyed pan to the already checked full-width approach.
    /// A registration is immutable for the lifetime of this room.
    pub fn bind_measured_chair(
        &mut self, slot: u32, key: u64, generation: u64, point: [f64; 3], yaw: f64,
    ) -> bool {
        if key == 0 || generation == 0 { return false; }
        let Some(index) = self.cafe_floor.chair_aisles.iter().position(|a| a.slot == slot)
            else { return false };
        let aisle = &self.cafe_floor.chair_aisles[index];
        if aisle.binding.is_some() || !self.matches_pan(aisle, key, point, yaw)
            || !self.slots[slot as usize].is_free()
        {
            return false;
        }
        let identity = MeasuredChair { venue: self.id, slot, key, generation };
        self.cafe_floor.chair_aisles[index].binding = Some((identity, point));
        true
    }

    fn matches_pan(&self, aisle: &ChairAisle, key: u64, point: [f64; 3], yaw: f64) -> bool {
        let Some(slot) = self.slots.get(aisle.slot as usize) else { return false };
        let Some(record) = self.cafe.as_ref() else { return false };
        if !aisle.full_clear || aisle.registered_key != Some(key)
            || self.kind != VenueKind::Cafe || self.id == ID_NONE || self.building_id.is_empty()
            || !self.has_service_floor() || slot.id != aisle.slot || slot.kind != SmartSlotKind::CafeSeat
            || slot.pos != aisle.seat || slot.pos[1] != self.floor_y || slot.heading != aisle.heading
            || yaw != slot.heading || !point.iter().all(|v| v.is_finite())
            || self.slots.iter().any(|s| !std::ptr::eq(s, slot) &&
                (s.id == slot.id || s.kind == SmartSlotKind::CafeSeat && s.pos == slot.pos))
            || record.seat_support.len() != record.seats.len()
            || record.seat_support.iter().filter(|s| **s == SeatSupport::Chair(key)).count() != 1
        {
            return false;
        }
        let ordinal = self.slots[..slot.id as usize].iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat).count();
        let Some(&[x, z, angle, height, group]) = record.seats.get(ordinal) else { return false };
        let Some(frame) = self.cafe_floor.seat_frame else { return false };
        record.seat_support[ordinal] == SeatSupport::Chair(key)
            && group == f64::from(slot.group) && (0.3..=0.55).contains(&height)
            && frame.point(x, z).iter().zip(slot.pos).all(|(&a,b)| (a-b).abs() <= 1e-6)
            && (frame.heading(angle) - yaw).cos() >= 1. - 1e-8
            && point == [slot.pos[0], self.floor_y + height, slot.pos[2]]
    }

    pub fn measured_pan(&self, slot: SlotId) -> Option<(MeasuredChair, [f64; 3])> {
        let aisle = self.cafe_floor.chair_aisles.iter().find(|a| a.slot == slot)?;
        let (identity, point) = aisle.binding?;
        (identity.venue == self.id && self.matches_pan(aisle, identity.key, point, aisle.heading))
            .then_some((identity, point))
    }

    /// Install a single measured side approach without changing the seat,
    /// its reservation, the ordinary graph or any other chair's footprint.
    pub fn register_chair_aisle(&mut self, slot: SlotId, sign: f64) -> bool {
        let Some(aisle) = self.checked_aisle(slot, sign, None, false) else { return false };
        self.cafe_floor.chair_aisles.push(aisle);
        true
    }

    /// A loose chair stays in place when approached from the side. The
    /// independent render placement must own the same complete, unique key.
    pub fn register_loose_chair_aisle(&mut self, slot: SlotId, sign: f64, key: u64) -> bool {
        let Some(aisle) = self.checked_aisle(slot, sign, Some(key), false) else { return false };
        self.cafe_floor.chair_aisles.push(aisle);
        true
    }

    /// Require a full walking disc at both ends of the side approach.
    /// Only the separate sit/rise transfer may enter the chair footprint.
    pub fn register_clear_chair_aisle(
        &mut self, slot: SlotId, sign: f64, movable: Option<u64>,
    ) -> bool {
        let Some(aisle) = self.checked_aisle(slot, sign, movable, true) else { return false };
        self.cafe_floor.chair_aisles.push(aisle);
        true
    }

    /// Both points of a measured transfer are mandatory. A valid view
    /// of the cushion is not a walkable substitute for the standing mark.
    pub(crate) fn full_chair_target(&self, slot: Option<SlotId>, end: Option<&[f64;3]>) -> bool {
        self.cafe_floor.chair_aisles.iter().any(|a| a.full_clear
            && Some(a.slot) == slot && Some(&a.mark) == end)
    }

    pub fn chair_aisle(&self, slot: SlotId) -> Option<([f64; 3], f64)> {
        self.cafe_floor.chair_aisles.iter().find(|a| a.slot == slot)
            .map(|a| (a.mark, a.sign))
    }

    fn checked_aisle(&self, id: SlotId, sign: f64, movable: Option<u64>, full_clear: bool) -> Option<ChairAisle> {
        let slot = self.slots.get(id as usize)?;
        let record = self.cafe.as_ref()?;
        let frame = self.cafe_floor.seat_frame?;
        let [width, depth] = record.entry_m?;
        if self.kind != VenueKind::Cafe || !self.has_service_floor()
            || !(width > 0. && depth > 0. && width.is_finite() && depth.is_finite())
            || !matches!(sign, -1. | 1.) || slot.id != id || !slot.is_free()
            || slot.kind != SmartSlotKind::CafeSeat || !slot.heading.is_finite()
            || !slot.pos.iter().all(|x| x.is_finite()) || slot.pos[1] != self.floor_y
            || self.chair_aisle(id).is_some()
            || self.cafe_floor.transfers.iter().any(|t| t.seat == slot.pos)
            || self.slots.iter().any(|s| s.id != id && s.kind == SmartSlotKind::CafeSeat
                && s.pos == slot.pos)
        {
            return None;
        }
        let ordinal = self.slots[..id as usize].iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat).count();
        let [x, z, yaw, height, group] = *record.seats.get(ordinal)?;
        let bound = match movable {
            None => record.seat_support.is_empty() || record.seat_support.get(ordinal) == Some(&SeatSupport::Fixed),
            Some(key) => record.seat_support.len() == record.seats.len()
                && record.seat_support.get(ordinal) == Some(&SeatSupport::Chair(key))
                && record.seat_support.iter().filter(|&&v| v == SeatSupport::Chair(key)).count() == 1,
        };
        if !bound || !(0.3..=0.55).contains(&height) || group != f64::from(slot.group)
            || frame.point(x, z).iter().zip(slot.pos).any(|(&a,b)| !(a-b).abs().is_finite() || (a-b).abs() > 1e-6)
            || !((frame.heading(yaw) - slot.heading).cos() >= 1. - 1e-8)
        {
            return None;
        }
        let seat = xz(slot.pos);
        let (sin, cos) = slot.heading.sin_cos();
        let (table, radius) = *self.cafe_floor.tables.get(slot.group as usize)?;
        let towards = [table[0] - seat[0], table[1] - seat[1]];
        let forward = towards[0] * sin + towards[1] * cos;
        let lateral = towards[0] * cos - towards[1] * sin;
        if !(radius > 0. && forward > radius && lateral.abs() < radius
            && forward <= radius + CHAIR_REACH)
            || full_clear && lateral * sign > 0.
        {
            return None;
        }
        let point = |side: f64| [
            seat[0] + sign * side * cos + FORWARD * sin,
            self.floor_y,
            seat[1] - sign * side * sin + FORWARD * cos,
        ];
        let side = if full_clear { CLEAR_SIDE } else { SIDE };
        let mark = point(side);
        let mut chair = None;
        let mut obstacles = Vec::new();
        for &[x0, x1, z0, z1, h] in &record.service_floor {
            if ![x0, x1, z0, z1, h].iter().all(|n| n.is_finite())
                || x1 < x0 || z1 < z0 || h <= 0.
            {
                return None;
            }
            let [cx, _, cz] = frame.point(0.5 * (x0 + x1), 0.5 * (z0 + z1));
            let body = (cx, cz, frame.heading(0.), z1-z0, x1-x0);
            if geom::obb_signed_clearance(seat[0], seat[1], body) <= 0. {
                if chair.is_some() || h < height || h > 1. || x1-x0 > 0.65 || z1-z0 > 0.65
                    || geom::hypot(cx - seat[0], cz - seat[1]) > 0.1
                {
                    return None;
                }
                chair = Some(body);
            } else {
                obstacles.push(body);
            }
        }
        let chair = chair?;
        let gap = geom::obb_signed_clearance(mark[0], mark[2], chair);
        let walking_radius = FURNITURE_RADIUS + if full_clear { CLEARANCE_M } else { 0. };
        let clearance = if full_clear { walking_radius } else { CAFE_RADIUS };
        if gap < clearance || !self.route_clear(xz(mark), seat) {
            return None;
        }
        // A strict approach always has two distinct walking targets. Try
        // the longer apron first, then the shorter one in a narrow aisle.
        let legacy = [(FURNITURE_RADIUS - gap).max(0.) + CLEARANCE_M];
        let offsets: &[f64] = if full_clear { &[0.06, 0.04] } else { &legacy };
        let entry = offsets.iter().map(|&distance| point(side + distance)).find(|&entry| {
            let walking = [xz(entry), xz(mark)];
            self.service_clear(walking[0], walking[0])
                && self.route_clear(walking[0], walking[1])
                && (!full_clear || self.service_clear(walking[0], walking[1])
                    && self.service_clear(walking[1], walking[0]))
                && self.cafe_floor.tables.iter().all(|&(center, r)| {
                    geom::dist_to_polyline(&walking, center[0], center[1]) > r + walking_radius
                })
                && obstacles.iter().all(|&body| {
                    geom::disc_sweep_hit(walking[0], walking[1], walking_radius, body, false).is_none()
                        && geom::disc_sweep_hit(walking[1], seat, FURNITURE_RADIUS, body, false).is_none()
                })
                && self.slots.iter().all(|other| other.id == id || other.kind != SmartSlotKind::CafeSeat
                    || geom::dist_to_polyline(&[seat, walking[1], walking[0]], other.pos[0], other.pos[2])
                        > FURNITURE_RADIUS + CAFE_RADIUS)
                && self.fitted_seat_path(self.entrance_inside, entry, false).last() == Some(&entry)
                && self.fitted_seat_exit(entry, false).last() == Some(&self.entrance_outside)
        })?;
        Some(ChairAisle {
            slot: id, sign, seat: slot.pos, mark, heading: slot.heading, entry, full_clear,
            registered_key: movable, binding: None,
        })
    }

    /// A missing route is a refusal. Never substitute a direct step to the
    /// cushion, or shortcut from the mark across the chair on departure.
    pub(super) fn chair_path(&self, from: [f64; 3], to: [f64; 3]) -> Option<Vec<[f64; 3]>> {
        for aisle in &self.cafe_floor.chair_aisles {
            if to == aisle.seat || to == aisle.mark {
                if aisle.full_clear && (!from.iter().all(|n| n.is_finite()) || from[1] != self.floor_y) {
                    return Some(Vec::new());
                }
                if from == aisle.mark || from == aisle.seat {
                    return Some(vec![aisle.mark]);
                }
                if aisle.on_approach(xz(from)) {
                    return Some(vec![aisle.mark]);
                }
                let mut path = self.fitted_seat_path(from, aisle.entry, false);
                if !path.is_empty() { path.push(aisle.mark); }
                return Some(path);
            }
            if to == self.entrance_outside && (from == aisle.seat || aisle.on_approach(xz(from))) {
                if aisle.full_clear && from[1] != self.floor_y {
                    return Some(Vec::new());
                }
                let mut path = self.fitted_seat_exit(aisle.entry, false);
                if path.is_empty() { return Some(path); }
                if from != aisle.entry { path.insert(0, aisle.entry); }
                if from == aisle.seat { path.insert(0, aisle.mark); }
                return Some(path);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cafe_life, venues::seat_route::tests::fitted};

    const KEY: u64 = 0x7332_4123_0000_0000;

    fn movable_room() -> (Venue, [f64; 3], f64) {
        let mut room = fitted(None);
        let record = std::sync::Arc::make_mut(room.cafe.as_mut().unwrap());
        record.seat_support = vec![SeatSupport::Fixed; record.seats.len()];
        record.seat_support[0] = SeatSupport::Chair(KEY);
        let mut pan = room.slots[17].pos;
        pan[1] += record.seats[0][3];
        let yaw = room.slots[17].heading;
        (room, pan, yaw)
    }

    #[test]
    fn measured_chair_requires_exact_unique_full_clear_binding() {
        let (mut room, pan, yaw) = movable_room();
        assert!(!room.bind_measured_chair(17, KEY, 3, pan, yaw));
        let mut compact = room.clone();
        assert!(compact.register_loose_chair_aisle(17, 1., KEY));
        assert!(!compact.bind_measured_chair(17, KEY, 3, pan, yaw));
        assert!(room.register_clear_chair_aisle(17, 1., Some(KEY)));
        assert!(!room.bind_measured_chair(17, KEY, 0, pan, yaw));
        assert!(!room.bind_measured_chair(17, KEY + 1, 3, pan, yaw));
        assert!(!room.bind_measured_chair(18, KEY, 3, pan, yaw));
        assert!(!room.bind_measured_chair(17, KEY, 3, pan, yaw + 0.001));
        for axis in 0..3 {
            let mut wrong = pan;
            wrong[axis] += 0.001;
            assert!(!room.bind_measured_chair(17, KEY, 3, wrong, yaw));
        }
        assert!(!room.bind_measured_chair(17, KEY, 3, room.slots[17].pos, yaw));
        assert!(room.bind_measured_chair(17, KEY, 3, pan, yaw));
        assert!(!room.bind_measured_chair(17, KEY, 4, pan, yaw));
        assert_eq!(room.measured_pan(17), Some((MeasuredChair {
            venue: room.id, slot: 17, key: KEY, generation: 3,
        }, pan)));
        let mut wrong_room = room.clone();
        wrong_room.id += 1;
        assert!(wrong_room.measured_pan(17).is_none());
        let mut wrong_floor = room.clone();
        wrong_floor.floor_y += 0.1;
        assert!(wrong_floor.measured_pan(17).is_none());
        let mut duplicate = room.clone();
        std::sync::Arc::make_mut(duplicate.cafe.as_mut().unwrap()).seat_support[1] = SeatSupport::Chair(KEY);
        assert!(duplicate.measured_pan(17).is_none());
        std::sync::Arc::make_mut(room.cafe.as_mut().unwrap()).seat_support[0] = SeatSupport::Fixed;
        assert!(room.measured_pan(17).is_none());
    }

    #[test]
    fn measured_chair_tracks_claim_without_fabricating_a_seat() {
        use crate::{interaction::fixture, life::{CitizenLeg, VenueStage}};
        let (_, mut life, vid, _) = crate::cafe::tests::town(9.);
        life.enable_cafe_life = true;
        let (mut room, pan, yaw) = movable_room();
        room.id = vid;
        room.building_id = life.venues.get(vid).unwrap().building_id.clone();
        assert!(room.register_clear_chair_aisle(17, 1., Some(KEY)));
        assert!(room.bind_measured_chair(17, KEY, 3, pan, yaw));
        let mark = room.chair_aisle(17).unwrap().0;
        let mut guest = life.citizens[0].clone();
        guest.materialized = true;
        guest.pos = xz(mark);
        guest.y = room.floor_y;
        guest.leg = CitizenLeg::InVenue {
            venue_id: vid, place_id: 0, stage: VenueStage::CafeSitDown,
            nav_path: vec![mark], nav_idx: 0, slot_id: Some(17),
            dwell_s: cafe_life::TURN_S + cafe_life::SIT_S, shelves_left: 0, checkout_lane: None,
        };
        room.slots[17].occupant = guest.id;
        *life.venues.get_mut(vid).unwrap() = room;
        let identity = Some(MeasuredChair { venue: vid, slot: 17, key: KEY, generation: 3 });
        let published = |life: &crate::life::LifeSim, guest: &crate::life::Citizen| {
            life.interaction_pose(guest, [0.; 2]).and_then(|p| p.measured_chair)
        };
        assert_eq!(published(&life, &guest), None);
        life.interactions.sync_venue(life.venues.get(vid).unwrap());
        let approach = life.interaction_pose(&guest, [0.; 2]).unwrap();
        assert_eq!(approach.measured_chair, identity);
        assert!(approach.seat.is_none());
        life.interactions.interrupt(guest.id);
        assert_eq!(published(&life, &guest), None);
        guest.pos = xz(pan);
        let CitizenLeg::InVenue { stage, nav_idx, .. } = &mut guest.leg else { unreachable!() };
        *stage = VenueStage::CafeSeated;
        *nav_idx = 1;
        assert_eq!(published(&life, &guest), identity);
        guest.pos[0] += 0.1;
        assert_eq!(published(&life, &guest), None);
        guest.pos = xz(pan);
        let CitizenLeg::InVenue { stage, .. } = &mut guest.leg else { unreachable!() };
        *stage = VenueStage::CafeStandUp;
        life.interactions.resume(guest.id);
        assert_eq!(published(&life, &guest), identity);
        life.interactions.release(guest.id, fixture(vid, 17));
        assert_eq!(published(&life, &guest), None);
        life.interactions.sync_venue(life.venues.get(vid).unwrap());
        assert_eq!(published(&life, &guest), identity);
        life.venues.get_mut(vid).unwrap().slots[17].occupant = ID_NONE;
        assert_eq!(published(&life, &guest), None);
    }

    #[test]
    fn guest_reaches_the_full_clear_apron_and_mark_before_sitting_and_exiting() {
        use crate::{
            interaction::{Use, belonging, fixture},
            life::{CitizenLeg, VenueStage},
            output::HeldPropKind,
            vehicles::Fleet,
        };

        let (net, mut life, vid, _) = crate::cafe::tests::town(9.);
        life.enable_cafe_life = true;
        life.enable_routines = false;
        life.citizens.truncate(1);
        let guest = &mut life.citizens[0];
        let cid = guest.id;
        let mut room = fitted(None);
        room.id = vid;
        room.building_id = life.venues.get(vid).unwrap().building_id.clone();
        std::sync::Arc::make_mut(room.cafe.as_mut().unwrap()).sit_minutes = [1., 1.];
        assert!(room.register_clear_chair_aisle(17, 1., None));
        let seat = room.slots[17].pos;
        let mark = room.chair_aisle(17).unwrap().0;
        // district29r, tick 2745946. The measured fixture's origin is
        // translated by 100003.2 m in the native seat-route test room.
        let start = [100025.69814280688, 0., -4.11398761043];
        let (slot, path) = cafe_life::walk_to_table(&mut room, start, cid, 0, &[17]).unwrap();
        let apron = path[path.len() - 2];
        assert_eq!(path.last(), Some(&mark));
        *life.venues.get_mut(vid).unwrap() = room;
        guest.materialized = true;
        guest.pos = xz(start);
        guest.y = start[1];
        guest.yaw = -1.8536427129037911;
        guest.speed = 0.;
        guest.cruise_speed = 0.95 / 0.85;
        guest.held_prop = HeldPropKind::CoffeeCup;
        guest.schedule.clear();
        guest.leg = CitizenLeg::InVenue {
            venue_id: vid, place_id: 0, stage: VenueStage::CafeSitDown, nav_path: path,
            nav_idx: 0, slot_id: Some(slot), dwell_s: cafe_life::TURN_S + cafe_life::SIT_S,
            shelves_left: 0, checkout_lane: None,
        };
        // Adopt a guest already carrying their drink, then let the regular
        // simulation advance every waypoint, transfer and contact.
        life.sync_cafe_mode(0.);
        let fleet = Fleet::default();
        let dt = 1. / 60.;
        let mut reached_apron = false;
        let mut reached_mark = false;
        let mut seated = false;
        let mut rising = false;
        let mut released = false;
        let mut cleared_apron = false;
        let mut previous = xz(start);
        let near = |pos: P2, target: [f64; 3]| {
            (pos[0] - target[0]).hypot(pos[1] - target[2]) <= 1e-5
        };
        for tick in 0..6000 {
            let time = f64::from(tick) * dt;
            life.step(&net, &fleet, xz(start), 9. + time / 3600., time, dt, &[]);
            let c = &life.citizens[0];
            let v = life.venues.get(vid).unwrap();
            let delta = (c.pos[0] - previous[0]).hypot(c.pos[1] - previous[1]);
            assert!(delta <= 0.95 * dt + 1e-6, "stride {delta} at {tick}");
            previous = c.pos;
            let CitizenLeg::InVenue { stage, slot_id, .. } = c.leg else {
                assert!(seated && rising && released && cleared_apron, "early departure at {tick}");
                assert!(!life.cafe_active(cid));
                assert!(life.interactions.get(belonging(cid, Use::Carry)).is_none());
                assert!(life.interactions.on_surface(belonging(cid, Use::Carry)).is_none());
                return;
            };
            match stage {
                VenueStage::CafeSitDown => {
                    reached_apron |= near(c.pos, apron);
                    if near(c.pos, mark) {
                        assert!(reached_apron, "skipped the walking apron at {tick}");
                        reached_mark = true;
                    }
                    if cafe_life::seat_fraction(&c.leg) > 0. {
                        assert!(reached_mark, "started the transfer short of the mark at {tick}");
                    }
                    assert!(tick < 900, "stuck at {:?}, {:?}", c.pos, c.leg);
                }
                VenueStage::CafeSeated => {
                    assert!(reached_mark && near(c.pos, seat));
                    assert_eq!(v.slots[17].occupant, cid);
                    assert!(life.interaction_pose(c, [0.; 2]).unwrap().seat.is_some());
                    seated = true;
                }
                VenueStage::CafeStandUp => {
                    assert!(seated);
                    rising = true;
                }
                VenueStage::ExitVenue => {
                    assert!(rising);
                    if !released {
                        assert!(near(c.pos, mark), "released inside the chair at {tick}");
                        released = true;
                    }
                    cleared_apron |= near(c.pos, apron);
                    assert_eq!(slot_id, None);
                    assert!(v.slots[17].is_free());
                    assert!(life.interactions.get(fixture(vid, 17)).is_none_or(|s| s.occupant.is_none()));
                    assert!(life.interaction_pose(c, [0.; 2]).is_none_or(|p| p.seat.is_none()));
                    assert!(v.service_clear(c.pos, c.pos), "chair overlap at {tick}");
                }
                _ => panic!("unexpected café stage {stage:?} at {tick}"),
            }
        }
        panic!("guest never exited: {:?}", life.citizens[0].leg);
    }

    #[test]
    fn full_clear_aisles_use_a_distinct_walking_apron_in_both_directions() {
        for (id, sign) in [(17, 1.), (18, -1.)] {
            let mut room = fitted(None);
            let seat = room.slots[id as usize].pos;
            let heading = room.slots[id as usize].heading;
            assert!(!room.register_clear_chair_aisle(id, -sign, None));
            assert!(room.register_clear_chair_aisle(id, sign, None));
            assert!(!room.register_clear_chair_aisle(id, sign, None));
            let (mark, side) = room.chair_aisle(id).unwrap();
            assert_eq!(side, sign);
            let (sin, cos) = heading.sin_cos();
            let dx = mark[0] - seat[0];
            let dz = mark[2] - seat[2];
            assert!((dx * cos - dz * sin - sign * 0.548).abs() < 1e-8);
            assert!((dx * sin + dz * cos - 0.14).abs() < 1e-8);
            if id == 17 {
                assert!((mark[0] - 100024.39).abs() < 1e-8 && (mark[2] + 1.608).abs() < 1e-8);
            }
            let start = room.entrance_inside;
            let (_, path) = cafe_life::walk_to_table(&mut room, start, 184, 0, &[id]).unwrap();
            assert_eq!(path.last(), Some(&mark));
            let entry = path[path.len() - 2];
            let apron = geom::hypot(entry[0] - mark[0], entry[2] - mark[2]);
            assert!((0.04 - 1e-8..=0.10 + 1e-8).contains(&apron));
            assert!(std::iter::once(&start).chain(&path).zip(&path)
                .all(|(a,b)| room.service_clear(xz(*a), xz(*b))));
            assert!(room.seat_leg_clear(xz(entry), xz(mark), xz(seat)));
            assert!(room.seat_leg_clear(xz(mark), xz(seat), xz(seat)));
            assert!(!room.seat_leg_clear(xz(entry), xz(seat), xz(seat)));
            assert!(room.bench_heading(xz(entry), xz(mark)).is_none());
            let exit = room.find_path(mark, room.entrance_outside);
            assert_eq!(exit.first(), Some(&entry));
            assert!(room.surveyed_exit(&exit));
            assert!(std::iter::once(&mark).chain(&exit).zip(&exit)
                .all(|(a,b)| room.service_clear(xz(*a), xz(*b))));
            let mut wrong_floor = entry;
            wrong_floor[1] += 0.1;
            assert!(room.find_path(wrong_floor, seat).is_empty());
            assert!(room.find_path(wrong_floor, room.entrance_outside).is_empty());
        }
    }

    #[test]
    fn full_clear_aisles_require_unique_movable_identity_and_clear_ground() {
        let mut room = fitted(None);
        let key = 0x7332_4123_0000_0000;
        let record = std::sync::Arc::make_mut(room.cafe.as_mut().unwrap());
        record.seat_support = vec![SeatSupport::Fixed; record.seats.len()];
        record.seat_support[0] = SeatSupport::Chair(key);
        assert!(!room.register_clear_chair_aisle(17, 1., None));
        assert!(!room.register_clear_chair_aisle(17, 1., Some(key + 1)));
        std::sync::Arc::make_mut(room.cafe.as_mut().unwrap()).seat_support[1] = SeatSupport::Chair(key);
        assert!(!room.register_clear_chair_aisle(17, 1., Some(key)));
        std::sync::Arc::make_mut(room.cafe.as_mut().unwrap()).seat_support[1] = SeatSupport::Fixed;
        assert!(room.register_clear_chair_aisle(17, 1., Some(key)));
        assert_eq!(room.cafe.as_ref().unwrap().seat_support[0], SeatSupport::Chair(key));

        for blocker in [
            [-1.93, -1.87, 1.60, 1.66, 0.6],
            [-2.65, 2.65, 1.88, 2.02, 1.0],
            [0.2, 0.6, 0.02, 0.30, 1.2],
        ] {
            let mut blocked = fitted(Some(blocker));
            assert!(!blocked.register_clear_chair_aisle(17, 1., None), "{blocker:?}");
            assert!(blocked.chair_aisle(17).is_none());
            assert!(blocked.slots[17].is_free());
        }
        let mut too_wide = fitted(None);
        let record = std::sync::Arc::make_mut(too_wide.cafe.as_mut().unwrap());
        record.service_floor[9][3] += 0.003;
        assert!(!too_wide.register_clear_chair_aisle(17, 1., None));
        assert!(too_wide.register_chair_aisle(17, 1.));
    }

    #[test]
    fn side_transfer_preserves_the_separate_physical_chair_key() {
        let mut v = fitted(None);
        let key = 0x7332_4123_0000_0000;
        let record = std::sync::Arc::make_mut(v.cafe.as_mut().unwrap());
        record.seat_support = vec![SeatSupport::Fixed; record.seats.len()];
        record.seat_support[0] = SeatSupport::Chair(key);
        assert!(!v.register_chair_aisle(17, 1.));
        assert!(!v.register_loose_chair_aisle(17, 1., key + 1));
        std::sync::Arc::make_mut(v.cafe.as_mut().unwrap()).seat_support[1] = SeatSupport::Chair(key);
        assert!(!v.register_loose_chair_aisle(17, 1., key));
        std::sync::Arc::make_mut(v.cafe.as_mut().unwrap()).seat_support[1] = SeatSupport::Fixed;
        assert!(v.register_loose_chair_aisle(17, 1., key));
        assert_eq!(v.cafe.as_ref().unwrap().seat_support[0], SeatSupport::Chair(key));
    }

    #[test]
    fn measured_fixed_chair_has_an_exact_side_entry_and_reversible_exit() {
        let mut v = fitted(None);
        let seat = v.slots[17].pos;
        let original = v.find_path(v.entrance_inside, seat);
        assert_eq!(original.last(), Some(&seat));
        let neighbor = v.find_path(v.entrance_inside, v.slots[18].pos);
        assert!(v.register_chair_aisle(17, 1.));
        let (mark, sign) = v.chair_aisle(17).unwrap();
        assert_eq!(sign, 1.);
        assert!((mark[0] - 100024.39).abs() < 1e-8 && (mark[2] + 1.505).abs() < 1e-8);
        assert_eq!(v.slots[17].pos, seat);
        assert!(v.slots[17].is_free());
        assert!(v.chair_aisle(18).is_none());
        assert_eq!(v.find_path(v.entrance_inside, v.slots[18].pos), neighbor);
        let inside = v.entrance_inside;
        let (slot, path) = cafe_life::walk_to_table(&mut v, inside, 184, 0, &[17]).unwrap();
        assert_eq!(slot, 17);
        assert_eq!(path.last(), Some(&mark));
        let entry = path[path.len()-2];
        assert!(v.service_clear(xz(entry),xz(entry)));
        assert!(!v.service_clear(xz(mark),xz(mark)));
        assert!(v.seat_leg_clear(xz(entry),xz(mark),xz(seat)));
        assert!(!v.seat_leg_clear(xz(entry),xz(mark),xz(v.slots[18].pos)));
        assert!(!v.seat_leg_clear(xz(v.entrance_inside),xz(mark),xz(seat)));
        assert!(v.bench_heading(xz(entry),xz(mark)).is_some());
        assert!(v.bench_heading(xz(mark),xz(seat)).is_none());
        let exit = v.find_path(mark, v.entrance_outside);
        assert_eq!(exit.first(), Some(&entry));
        assert!(v.surveyed_exit(&exit));
        assert!(exit.windows(2).all(|w| v.service_clear(xz(w[0]), xz(w[1]))));
        let from_seat = v.find_path(seat, v.entrance_outside);
        assert_eq!(from_seat.first(), Some(&mark));
        assert_eq!(&from_seat[1..], exit.as_slice());
        assert!(v.bench_heading(xz(mark),xz(entry)).is_some());
        assert!(v.bench_heading(xz(seat),xz(mark)).is_none());
        let mid = std::array::from_fn(|i| (mark[i] + entry[i]) * 0.5);
        assert_eq!(v.find_path(mid, v.entrance_outside), exit);
    }

    #[test]
    fn incompatible_or_claimed_chairs_cannot_change_any_route() {
        let mut v = fitted(None);
        let seat = v.slots[17].pos;
        let original = v.find_path(v.entrance_inside, seat);
        for sign in [0., 0.5, -1., f64::NAN, f64::INFINITY] {
            assert!(!v.register_chair_aisle(17, sign));
        }
        for id in [0, 22, 25, u32::MAX] {
            assert!(!v.register_chair_aisle(id, 1.));
        }
        v.slots[17].occupant = 184;
        assert!(!v.register_chair_aisle(17, 1.));
        assert_eq!(v.slots[17].occupant, 184);
        assert_eq!(v.find_path(v.entrance_inside, seat), original);
        v.slots[17].occupant = ID_NONE;
        v.slots[17].heading += std::f64::consts::PI;
        assert!(!v.register_chair_aisle(17, 1.));
        let mut loose = fitted(None);
        std::sync::Arc::make_mut(loose.cafe.as_mut().unwrap()).seat_support = vec![SeatSupport::Chair(7)];
        assert!(!loose.register_chair_aisle(17, 1.));
        let mut plain = crate::cafe::tests::record();
        plain.fit_entry(1., 0.2).unwrap();
        let frame = v.cafe_floor.seat_frame.unwrap();
        let mut room = Venue::from_layout(1, plain.layout("shop", "Cafe", &frame));
        assert!(!room.register_chair_aisle(17, 1.));
    }

    #[test]
    fn one_obstruction_anywhere_on_the_side_step_or_exit_refuses_registration() {
        for extra in [
            [-2.02, -1.97, 1.14, 1.19, 0.8],
            [-1.93, -1.87, 1.54, 1.60, 0.6],
            [-2.65, 2.65, 1.88, 2.02, 1.0],
            [0.2, 0.6, 0.02, 0.30, 1.2],
        ] {
            let mut v = fitted(Some(extra));
            let seat = v.slots[17].pos;
            let original = v.find_path(v.entrance_inside, seat);
            assert!(!v.register_chair_aisle(17, 1.), "{extra:?}");
            assert_eq!(v.chair_aisle(17), None);
            assert!(v.slots[17].is_free());
            assert_eq!(v.find_path(v.entrance_inside, seat), original);
        }
    }
}
