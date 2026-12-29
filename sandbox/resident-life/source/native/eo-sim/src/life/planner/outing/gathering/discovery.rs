//! Physical opportunities for an evening invitation. Sampling does not
//! modify anyone's relationships, schedule, memories or consent.
use super::super::*;
use super::public_exchange;
mod threshold;
use crate::interaction::fixture;
use std::collections::BTreeMap;

const DWELL: f64 = 300.;
pub(super) const GRID: u32 = 300;
pub(super) const STAY: u32 = 900;
pub(super) const SLEEP: u32 = 22 * 3600;
pub(super) const LEAD: u32 = 30 * 60;
const KITCHEN: u32 = 10 * 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Window {
    /// Local seconds from midnight, from shared arrival to departure.
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Identity {
    id: CitizenId,
    walker: u32,
    home: PlaceId,
    work: PlaceId,
    household: u32,
}

impl Identity {
    fn of(c: &Citizen) -> Self {
        Self {
            id: c.id,
            walker: c.walker_id,
            home: c.home_place,
            work: c.work_place,
            household: c.profile.household_id,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Opportunity {
    pub exchange: Option<public_exchange::Receipt>,
    pub members: Vec<CitizenId>,
    pub host: CitizenId,
    /// Where the overlap was observed, independent of the proposed destination.
    pub place: PlaceId,
    pub since: f64,
    pub at: f64,
    pub windows: Vec<Window>,
    /// Lead in seconds before a window starts, in the order of members.
    pub departures: Vec<u32>,
    identities: Vec<(usize, Identity)>,
    seed: u32,
    day: Day,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Mark {
    who: Identity,
    venue: VenueId,
    place: PlaceId,
    slot: SlotId,
}

type Pair = (Mark, Mark);

struct Contact {
    since: f64,
    updated: f64,
    offered: bool,
}

#[derive(Default)]
pub(super) struct Discovery {
    clock: Option<(u32, Day, f64)>,
    contacts: BTreeMap<Pair, Contact>,
    present: Vec<(Mark, usize)>,
}

fn occupied(life: &LifeSim, c: &Citizen) -> Option<Mark> {
    let CitizenLeg::InVenue {
        venue_id,
        place_id,
        stage,
        slot_id: Some(slot),
        nav_idx,
        nav_path,
        ..
    } = &c.leg
    else {
        return None;
    };
    let room = life.venues.get(*venue_id)?;
    let mark = room.slots.get(*slot as usize)?;
    // A seated guest at a high bar rests on the authored footrest, not
    // the floor. Use the same seat order and height as step_seat.
    let mut support_y = room.floor_y;
    if *stage == VenueStage::CafeSeated && mark.kind == SmartSlotKind::CafeSeat
        && let Some(record) = room.cafe.as_ref()
    {
        let ordinal = room.slots[..*slot as usize].iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat).count();
        support_y += crate::cafe_life::footrest_height(record.seats.get(ordinal)?[3]);
    }
    if !c.materialized
        || c.profile.age_group != AgeGroup::Adult
        || !c.personality.sociability.is_finite()
        || !(c.speed.abs() <= 0.08 && (c.y - support_y).abs() <= 0.12)
        || life.is_boarding(c.id)
        || life.resident_interrupted(c.id)
        || *nav_idx < nav_path.len()
        || mark.id != *slot
        || mark.occupant != c.id
        || !(distance(c.pos, [mark.pos[0], mark.pos[2]]) <= 0.08)
        || life.places.get(*place_id)?.building_id != room.building_id
        || life
            .interactions
            .get(fixture(*venue_id, *slot))
            .is_some_and(|f| f.suspended || f.occupant != Some(c.id) || f.reserved != Some(c.id))
    {
        return None;
    }
    Some(Mark {
        who: Identity::of(c),
        venue: *venue_id,
        place: *place_id,
        slot: *slot,
    })
}

fn observing(life: &LifeSim, c: &Citizen, hour: f64) -> Option<Mark> {
    let mark = occupied(life, c)?;
    let block = c.schedule.get(c.active_block)?;
    let place = life.places.get(mark.place)?;
    if block.is_cashier_shift || block.is_dog_walk || !place.is_open(hour)
        || crate::life::active_schedule_block(&c.schedule, hour) != c.active_block
    {
        return None;
    }
    let present = match place.kind {
        PlaceKind::Workplace => block.place_id == c.work_place && at_work(life, c),
        PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::ParkPlaza => {
            if matches!(block.place_kind, PlaceKind::Workplace | PlaceKind::School)
                || dining_place(life, c) != Some(mark.place)
            {
                return None;
            }
            let room = life.venues.get(mark.venue)?;
            if place.kind == PlaceKind::ParkPlaza {
                block.place_kind == PlaceKind::ParkPlaza && block.place_id == mark.place
                    && room.counter.is_none()
            } else if let Some(counter) = &room.counter {
                // Active seated customers can be drinking, talking or using
                // a phone. Their visit and station, not the current prop or
                // intent, distinguish them from staff and dormant accounts.
                counter.day == crate::cafe::Day::Open && counter.barista != c.id
                    && room.cafe.as_ref().is_some_and(|day| day.open_at(hour))
                    && life.cafe_active(c.id) && life.cafe_decisions.has_paid_visit(c.id)
                    && life.cafe_decision(c.id).is_some_and(|d| {
                        !d.staff && d.venue == mark.venue && d.slot == Some(mark.slot)
                    })
            } else {
                true
            }
        }
        _ => false,
    };
    present.then_some(mark)
}

// Opposite seats at an authored table have a sightline even though the
// table blocks a walking route. Only relax the swept-body check for those
// seats, and still test solid furniture at the lower guest's eye height.
fn table_sight(room: &crate::venues::Venue, a: Mark, b: Mark, ca: &Citizen, cb: &Citizen) -> bool {
    let left = &room.slots[a.slot as usize];
    let right = &room.slots[b.slot as usize];
    if left.kind != SmartSlotKind::CafeSeat || right.kind != SmartSlotKind::CafeSeat
        || left.group != right.group
    {
        return false;
    }
    let Some(table) = room.cafe.as_ref().and_then(|r| r.tables.get(left.group as usize))
        else { return false };
    let eye = |c: &Citizen| crate::cafe_life::partner_eye(c, room.floor_y)[1];
    let height = eye(ca).min(eye(cb));
    let target = [cb.pos[0], height, cb.pos[1]];
    height > room.floor_y + table[3]
        && room.carry_clear(ca.pos, target, 0., 0.) == target
}

fn nearby(life: &LifeSim, net: &Network, a: Mark, b: Mark, ca: &Citizen, cb: &Citizen) -> bool {
    a.venue == b.venue
        && a.place == b.place
        && a.slot != b.slot
        && a.who.id != b.who.id
        && a.who.household != b.who.household
        && a.who.home != b.who.home
        // Network occlusion deliberately skips sightlines shorter than 1 m.
        && (1.0..=3.5).contains(&distance(ca.pos, cb.pos))
        && life.venues.get(a.venue).is_some_and(|v| {
            v.route_clear(ca.pos, cb.pos) || table_sight(v, a, b, ca, cb)
        })
        && !net.occluded_2d(ca.pos, cb.pos)
}

fn pair(a: Mark, b: Mark) -> Pair {
    (a.min(b), a.max(b))
}

impl Discovery {
    /// Call on every simulation step with absolute elapsed seconds and local
    /// hour. A pause longer than one second, reset, or loss of sight breaks
    /// the observation. There is no credit for being together off screen.
    /// A pair is offered once per uninterrupted overlap. A newcomer can
    /// extend a group once directly observed with every other member for
    /// five minutes. Earlier contacts in a different room never connect it.
    pub(super) fn observe(
        &mut self,
        life: &LifeSim,
        net: &Network,
        roster: &[Resident],
        hour: f64,
        time: f64,
        destination: PlaceId,
    ) -> Vec<Opportunity> {
        if !hour.is_finite() || !time.is_finite() || roster.len() > LIMIT {
            *self = Self::default();
            return Vec::new();
        }
        let today = day(hour, time);
        if self.clock.is_some_and(|(seed, date, last)| {
            seed != life.seed || date != today || time < last || time - last > 1.000001
        }) {
            self.contacts.clear();
        }
        if self.clock == Some((life.seed, today, time)) {
            return Vec::new();
        }
        self.clock = Some((life.seed, today, time));
        self.present.clear();
        for r in roster {
            if let Some(c) = life.citizens.get(r.index)
                && r.matches(c)
                && let Some(mark) = observing(life, c, hour)
            {
                self.present.push((mark, r.index));
            }
        }
        self.present.sort_unstable_by(|(a, i), (b, j)| {
            life.citizens[*j]
                .personality
                .sociability
                .total_cmp(&life.citizens[*i].personality.sociability)
                .then_with(|| a.cmp(b))
        });
        let mut ready = Vec::new();
        for (i, &(a, ia)) in self.present.iter().enumerate() {
            for &(b, ib) in &self.present[i + 1..] {
                if !nearby(life, net, a, b, &life.citizens[ia], &life.citizens[ib]) {
                    continue;
                }
                let contact = self.contacts.entry(pair(a, b)).or_insert(Contact {
                    since: time,
                    updated: time,
                    offered: false,
                });
                contact.updated = time;
                if !contact.offered && time - contact.since >= DWELL {
                    ready.push((a, b));
                }
            }
        }
        self.contacts.retain(|_, c| c.updated == time);
        let mut opportunities = Vec::new();
        for (a, b) in ready {
            if self.contacts[&pair(a, b)].offered {
                continue;
            }
            let mut group = vec![a, b];
            for &(candidate, _) in &self.present {
                if group.iter().all(|&member| {
                    self.contacts
                        .get(&pair(member, candidate))
                        .is_some_and(|c| time - c.since >= DWELL)
                }) {
                    group.push(candidate);
                }
            }
            // A colleague already in sight of both workers can finish their
            // own overlap before the pair commits. Never predict an arrival
            // from a roster, relationship or private schedule. The original
            // pair's clock bounds the wait even if the third seat changes.
            if group.len() == 2 && self.waiting_for_colleague(a, b, time) {
                continue;
            }
            // A tight calendar for a third person must not erase a feasible pair.
            let mut offer = self.opportunity(life, &group, today, time);
            if !offer.refresh(life, net, hour, time, destination) && group.len() > 2 {
                group.truncate(2);
                offer = self.opportunity(life, &group, today, time);
                offer.refresh(life, net, hour, time, destination);
            }
            for (i, &member) in group.iter().enumerate() {
                for &other in &group[i + 1..] {
                    self.contacts.get_mut(&pair(member, other)).unwrap().offered = true;
                }
            }
            if !offer.windows.is_empty() {
                opportunities.push(offer);
            }
        }
        opportunities
    }

    fn waiting_for_colleague(&self, a: Mark, b: Mark, time: f64) -> bool {
        if a.place != a.who.work || b.place != b.who.work
            || time - self.contacts[&pair(a, b)].since >= 2. * DWELL
        {
            return false;
        }
        self.present.iter().any(|&(candidate, _)| {
            candidate.who.work == a.place
                && [a, b].iter().all(|&member| {
                    self.contacts.get(&pair(member, candidate))
                        .is_some_and(|c| !c.offered && c.updated == time)
                })
        })
    }

    fn opportunity(&self, life: &LifeSim, group: &[Mark], today: Day, time: f64) -> Opportunity {
        let mut since = f64::NEG_INFINITY;
        for (i, &a) in group.iter().enumerate() {
            for &b in &group[i + 1..] {
                since = since.max(self.contacts[&pair(a, b)].since);
            }
        }
        let mut identities: Vec<_> = self
            .present
            .iter()
            .filter(|(mark, _)| group.contains(mark))
            .map(|(mark, i)| (*i, mark.who))
            .collect();
        rank(life, &mut identities, time);
        Opportunity {
            exchange: None,
            members: identities.iter().map(|(_, id)| id.id).collect(),
            host: identities[0].1.id,
            place: group[0].place,
            since,
            at: time,
            identities,
            windows: Vec::new(),
            departures: Vec::new(),
            seed: life.seed,
            day: today,
        }
    }
}

// Do not infer friendship from proximity or a seeded coworker edge.
// Break sociability ties using only existing, previously active edges.
fn rank(life: &LifeSim, identities: &mut [(usize, Identity)], time: f64) {
    let peers = identities.iter().map(|(_, who)| who.id).collect::<Vec<_>>();
    let familiarity = |id| {
        peers.iter().filter_map(|&peer| life.social.graph.get(id, peer))
            .filter(|edge| edge.last_interaction_s.is_finite() && edge.last_interaction_s <= time)
            .map(|edge| edge.effective_affinity()).sum::<f32>()
    };
    identities.sort_by(|(i, a), (j, b)| {
        life.citizens[*j].personality.sociability
            .total_cmp(&life.citizens[*i].personality.sociability)
            .then_with(|| familiarity(b.id).total_cmp(&familiarity(a.id)))
            .then_with(|| a.id.cmp(&b.id))
    });
}

pub(super) fn settled(life: &LifeSim, c: &Citizen) -> bool {
    if life.residence_admission(c,c.home_place) == crate::life::residence::ResidenceAdmission::Denied {
        return false;
    }
    (threshold::settled(life,c) || matches!(c.leg, CitizenLeg::InVenue {
        stage: VenueStage::HomeRest, place_id, ..
    } if place_id == c.home_place)
        && occupied(life, c).is_some_and(|m| {
            life.venues.get(m.venue).is_some_and(|v| {
                v.kind == VenueKind::House
                    && v.slots[m.slot as usize].kind == SmartSlotKind::HomeBed
            })
        }))
        && c.held_prop == HeldPropKind::None
        && life.kitchen_action(c.id).is_none()
        && life.household(c.id).is_none_or(|h| !h.carrying)
}

pub(super) fn home_time(life: &LifeSim, c: &Citizen, now: u32, time: f64) -> Option<u32> {
    let schedule = &c.schedule;
    if schedule.iter().any(|b| !(0. ..24.).contains(&b.start_hour))
        || schedule
            .windows(2)
            .any(|w| w[0].start_hour >= w[1].start_hour)
    {
        return None;
    }
    let home = schedule.last()?;
    if home.place_kind != PlaceKind::Home
        || home.place_id != c.home_place
        || home.is_cashier_shift
        || home.is_dog_walk
    {
        return None;
    }
    let start = appointments::transition(*home);
    let active = schedule.get(c.active_block)?;
    if settled(life, c) {
        if c.active_block + 1 == schedule.len() && start <= now {
            return Some(now);
        }
        // Only shorten the *last* shopping block after a real, same-day
        // delivery. A previous day's basket or a trip still due cannot count.
        let shop = appointments::transition(*active);
        if c.active_block + 2 == schedule.len()
            && active.place_kind == PlaceKind::Supermarket
            && !active.is_cashier_shift
            && !active.is_dog_walk
            && shop <= now
            && now < start
            && life
                .household_events()
                .any(|e| delivered(c, e, time - f64::from(now - shop), time))
        {
            return Some(now);
        }
    }
    if start <= now {
        return None;
    }
    let prior = schedule.get(schedule.len().checked_sub(2)?)?;
    let from = life.places.get(prior.place_id)?.door.pos;
    let home_door = life.places.get(c.home_place)?.door.pos;
    let trip = (distance(from, home_door) / c.cruise_speed).ceil();
    if !trip.is_finite() || trip > 3600. {
        return None;
    }
    Some(start + trip as u32 + KITCHEN)
}

fn delivered(c: &Citizen, event: &HouseholdEvent, start: f64, now: f64) -> bool {
    event.id == c.id
        && event.kind == "delivery"
        && event.place == c.home_place
        && (start..=now).contains(&event.s)
}

fn entrance(life: &LifeSim, place: PlaceId) -> Option<[f64; 2]> {
    let p = life.places.get(place)?;
    let v = life.venues.get(life.venues.by_building(&p.building_id)?)?;
    let [x, _, z] = v.entrance_outside;
    Some([x, z])
}

pub(super) fn walk(life: &LifeSim, net: &Network, c: &Citizen, destination: PlaceId) -> Option<u32> {
    if !c.cruise_speed.is_finite() || c.cruise_speed <= 0. || c.home_place == destination {
        return None;
    }
    if life.residence_admission(c,c.home_place) == crate::life::residence::ResidenceAdmission::Denied {
        return None;
    }
    let Some(home) = entrance(life, c.home_place) else {
        let meters=threshold::round_trip(life,net,c,destination)?;
        let seconds=meters/c.cruise_speed+30.;
        return (seconds <= 1800.).then_some(seconds.ceil() as u32);
    };
    let target = entrance(life, destination)?;
    let outward = sidewalk::bounded(net, home, target, 500.)?;
    let return_trip = sidewalk::bounded(net, target, home, 500.)?;
    // Include rejoining the interior doors and time to stand and sit.
    let seconds = outward.meters.max(return_trip.meters) / c.cruise_speed + 30.;
    (seconds <= 1800.).then_some(seconds.ceil() as u32)
}

impl Opportunity {
    pub(super) fn from_exchange(
        life: &LifeSim, residents: &[Resident], receipt: public_exchange::Receipt,
        today: Day, time: f64,
    ) -> Option<Self> {
        let mut identities = Vec::new();
        for person in receipt.people {
            let r = residents.iter().find(|r| r.cid == person.id)?;
            let c = life.citizens.get(r.index).filter(|c| r.matches(c))?;
            identities.push((r.index, Identity::of(c)));
        }
        rank(life, &mut identities, time);
        Some(Self {
            exchange: Some(receipt),
            members: identities.iter().map(|(_, who)| who.id).collect(),
            host: identities[0].1.id, place: receipt.place.unwrap_or(u32::MAX),
            since: receipt.started, at: time, identities, seed: life.seed, day: today,
            windows: Vec::new(), departures: Vec::new(),
        })
    }

    pub(super) fn source_place(&self) -> Option<PlaceId> {
        self.exchange.map_or(Some(self.place), |r| r.place)
    }

    pub(super) fn still_present(
        &self, life: &LifeSim, net: &Network, o: &Outings, hour: f64, time: f64,
    ) -> bool {
        self.exchange.is_none_or(|r| r.current(life, net, o, hour, time))
    }

    /// Keep the original identity snapshots in ballot order. A subsequent
    /// refresh recomputes the common windows for this smaller group.
    pub(super) fn retain_members(&mut self, ids: &[CitizenId]) {
        let mut members = self.members.iter();
        self.departures.retain(|_| members.next().is_some_and(|id| ids.contains(id)));
        self.members.retain(|id| ids.contains(id));
        self.identities.retain(|(_, who)| ids.contains(&who.id));
    }

    /// Recompute against the current calendar and venue before committing.
    /// Initial windows are forecasts. Future home arrivals reserve time for
    /// dinner, and departure still needs actual settled occupants. A slot
    /// is offered only if all can be home before the overnight rest period.
    pub(super) fn refresh(
        &mut self,
        life: &LifeSim,
        net: &Network,
        hour: f64,
        time: f64,
        destination: PlaceId,
    ) -> bool {
        self.departures.clear();
        self.windows.clear();
        if !hour.is_finite()
            || !time.is_finite()
            || self.seed != life.seed
            || self.day != day(hour, time)
            || time < self.at
            || !usable(life, net, destination)
        {
            return false;
        }
        let Some(place) = life.places.get(destination) else {
            return false;
        };
        if !matches!(
            place.kind,
            PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::Bar | PlaceKind::ParkPlaza
        ) {
            return false;
        }
        let now = (hour.rem_euclid(24.) * 3600.).floor() as u32;
        let mut first = 17 * 3600;
        let mut last = SLEEP - STAY;
        let mut offsets = Vec::new();
        for &(index, who) in &self.identities {
            let Some(c) = life.citizens.get(index).filter(|c| {
                Identity::of(c) == who && c.materialized && c.profile.age_group == AgeGroup::Adult
            }) else {
                return false;
            };
            let Some(travel) = walk(life, net, c, destination) else {
                return false;
            };
            let Some(free) = home_time(life, c, now, time) else {
                return false;
            };
            first = first.max(free.max(now + LEAD) + travel);
            last = last.min(SLEEP - STAY - travel);
            offsets.push(travel);
        }
        self.windows.extend(
            (first.div_ceil(GRID) * GRID..=last)
                .step_by(GRID as usize)
                .filter(|start| {
                    (*start..=*start + STAY)
                        .step_by(60)
                        .all(|s| place.is_open(f64::from(s) / 3600.))
                })
                .map(|start| Window {
                    start,
                    end: start + STAY,
                }),
        );
        if self.windows.is_empty() {
            return false;
        }
        self.departures = offsets;
        true
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::navigation::WalkMap;
    use crate::network::{FootEndBuild, FootwayBuild, NetworkBuild};
    use crate::venues::house_layout;

    pub(in super::super) fn district() -> (LifeSim, Network, Vec<Resident>) {
        let (mut net, mut life, _, _) = crate::cafe::tests::town(9.);
        life.citizens.truncate(3);
        life.venues = VenueRegistry::new();
        let mut places = life.places.all().to_vec();
        for (id, x) in [(0, 0.), (1, 20.), (2, 40.), (3, 60.), (41, 80.)] {
            let p = &mut places[id];
            p.door.pos = [x, 0.];
            let mut room = house_layout(&p.building_id, &p.name, p.door.pos, [0., 1.], 0.);
            if id == 41 {
                room.kind = VenueKind::Office;
                for (i, slot) in room.slots.iter_mut().take(3).enumerate() {
                    slot.kind = SmartSlotKind::OfficeDesk;
                    slot.pos = [x + 1.4 * i as f64, 0., -3.];
                }
            } else if id == 0 {
                room.kind = VenueKind::Cafe;
            }
            life.venues.register(room);
        }
        life.places = Arc::new(PlaceIndex::from_places(places));
        let mut map = WalkMap::default();
        map.places = Some(life.places.clone());
        map.elevation = Some(Arc::new(|_| 0.));
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| true));
        map.blocked = Some(Arc::new(|_| false));
        net.walk_map = Some(Arc::new(map));
        let end = FootEndBuild {
            kerb_trim: 0.,
            crossing_arc: 0.,
            no_crossing: true,
            zebra_only: true,
        };
        net.add(NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![[-5., 1.2], [90., 1.2]],
                highway: "residential".into(),
                segment: "party".into(),
                road_side: 1,
                normal: [0., 1.],
                node_keys: Some(["west".into(), "east".into()]),
                cross_index: [None; 2],
                original_arc_start: None,
                ends: [end.clone(), end],
                tile: None,
            }],
            ..Default::default()
        });
        let office = life.venues.by_building("office").unwrap();
        let room = life.venues.get_mut(office).unwrap();
        let mut roster = Vec::new();
        for (i, c) in life.citizens.iter_mut().enumerate() {
            c.profile.age_group = AgeGroup::Adult;
            c.profile.household_id = i as u32;
            c.personality.sociability = 0.4 + 0.1 * i as f32;
            c.materialized = true;
            c.home_place = i as u32 + 1;
            c.work_place = 41;
            c.active_block = 0;
            c.cruise_speed = 1.;
            c.schedule = vec![
                ScheduleBlock {
                    start_hour: 8.,
                    place_id: 41,
                    place_kind: PlaceKind::Workplace,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                },
                ScheduleBlock {
                    start_hour: 18.,
                    place_id: c.home_place,
                    place_kind: PlaceKind::Home,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                },
            ];
            let slot = &mut room.slots[i];
            slot.occupant = c.id;
            c.pos = [slot.pos[0], slot.pos[2]];
            c.speed = 0.;
            c.y = 0.;
            c.leg = CitizenLeg::InVenue {
                venue_id: office,
                place_id: 41,
                stage: VenueStage::LeisureSeat,
                nav_path: vec![slot.pos],
                nav_idx: 1,
                slot_id: Some(slot.id),
                dwell_s: 300.,
                shelves_left: 0,
                checkout_lane: None,
            };
            roster.push(Resident {
                cid: c.id,
                index: i,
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
        life.interactions.sync_venue(room);
        (life, net, roster)
    }

    fn observe(
        state: &mut Discovery,
        life: &LifeSim,
        net: &Network,
        roster: &[Resident],
        t: u32,
    ) -> Vec<Opportunity> {
        state.observe(
            life,
            net,
            roster,
            9. + f64::from(t) / 3600.,
            f64::from(t),
            0,
        )
    }

    fn observe_until(
        state: &mut Discovery,
        life: &LifeSim,
        net: &Network,
        roster: &[Resident],
        range: std::ops::Range<u32>,
    ) {
        for t in range {
            assert!(observe(state, life, net, roster, t).is_empty(), "early offer at {t}");
        }
    }

    fn public_seats(kind: PlaceKind, first_seat: usize) -> (LifeSim, Network, Vec<Resident>) {
        let (mut life, mut net, roster) = district();
        let mut places = life.places.all().to_vec();
        places[41].kind = kind;
        life.places = Arc::new(PlaceIndex::from_places(places));
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
        let id = life.venues.by_building("office").unwrap();
        life.interactions.remove_venue(id);
        let room = life.venues.get_mut(id).unwrap();
        if kind == PlaceKind::Cafe {
            let at = crate::cafe::Placing {
                origin: [80., 0., 0.], into: [0., -1.], mirrored: false,
            };
            let layout = crate::cafe::tests::record().layout("office", "Cafe", &at);
            *room = crate::venues::Venue::from_layout(id, layout);
            let counter = room.counter.as_mut().unwrap();
            counter.day = crate::cafe::Day::Open;
            counter.barista = roster[2].cid;
        } else {
            room.kind = VenueKind::Cafe;
            for seat in room.slots.iter_mut().take(3) {
                seat.kind = SmartSlotKind::CafeSeat;
            }
        }
        for (i, c) in life.citizens.iter_mut().enumerate() {
            let ordinal = if i == 0 { first_seat } else { i };
            let seat = room.slots.iter_mut().filter(|s| s.kind == SmartSlotKind::CafeSeat)
                .nth(ordinal).unwrap();
            seat.occupant = c.id;
            c.schedule[0].place_kind = kind;
            c.pos = [seat.pos[0], seat.pos[2]];
            c.y = room.floor_y + room.cafe.as_ref().map_or(0., |r| {
                crate::cafe_life::footrest_height(r.seats[ordinal][3])
            });
            c.leg = CitizenLeg::InVenue {
                venue_id: id, place_id: 41, stage: VenueStage::CafeSeated,
                nav_path: vec![seat.pos], nav_idx: 1, slot_id: Some(seat.id),
                dwell_s: 600., shelves_left: 0, checkout_lane: None,
            };
        }
        life.interactions.sync_venue(room);
        life.enable_cafe_life = true;
        life.sync_cafe_mode(0.);
        (life, net, roster)
    }

    #[test]
    fn fitted_customers_can_meet_across_a_table_but_not_through_a_wall() {
        let (mut life, mut net, roster) = public_seats(PlaceKind::Cafe, 0);
        life.citizens[0].held_prop = HeldPropKind::CoffeeCup;
        life.citizens[1].held_prop = HeldPropKind::Phone;
        let first = observing(&life, &life.citizens[0], 9.).unwrap();
        let second = observing(&life, &life.citizens[1], 9.).unwrap();
        assert!(observing(&life, &life.citizens[2], 9.).is_none(), "barista");
        let room = life.venues.get(first.venue).unwrap();
        let a = life.citizens[0].pos;
        let b = life.citizens[1].pos;
        assert!(!room.route_clear(a, b));
        assert!(table_sight(room, first, second, &life.citizens[0], &life.citizens[1]));
        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster, 0..300);
        let offers = observe(&mut state, &life, &net, &roster, 300);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].members, [roster[1].cid, roster[0].cid]);
        let x = (a[0] + b[0]) / 2.;
        net.add(NetworkBuild {
            occluders: vec![[[x, a[1] - 1.], [x, a[1] + 1.]]],
            ..Default::default()
        });
        assert!(observe(&mut state, &life, &net, &roster, 301).is_empty());
        assert!(state.contacts.is_empty());
    }

    #[test]
    fn high_stools_use_the_authored_footrest_height() {
        let (mut life, _, _) = public_seats(PlaceKind::Cafe, 8);
        assert!(life.citizens[0].y > 0.2);
        assert!(observing(&life, &life.citizens[0], 9.).is_some());
        life.citizens[0].y = 0.;
        assert!(observing(&life, &life.citizens[0], 9.).is_none());
    }

    #[test]
    fn service_duty_and_closure_cancel_the_overlap() {
        let (mut life, net, roster) = public_seats(PlaceKind::Cafe, 0);
        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster, 0..299);
        life.citizens[0].schedule[0].is_cashier_shift = true;
        assert!(observe(&mut state, &life, &net, &roster, 299).is_empty());
        assert!(state.contacts.is_empty());
        life.citizens[0].schedule[0].is_cashier_shift = false;
        assert!(observe(&mut state, &life, &net, &roster, 300).is_empty());
        assert_eq!(state.contacts.values().next().unwrap().since, 300.);
        let id = life.venues.by_building("office").unwrap();
        let counter = life.venues.get_mut(id).unwrap().counter.as_mut().unwrap();
        counter.day = crate::cafe::Day::Closing(10.);
        assert!(observe(&mut state, &life, &net, &roster, 301).is_empty());
        assert!(state.contacts.is_empty());
        let counter = life.venues.get_mut(id).unwrap().counter.as_mut().unwrap();
        counter.day = crate::cafe::Day::Open;
        assert!(observing(&life, &life.citizens[0], 17.1).is_none(), "record hours");
        life.enable_cafe_life = false;
        life.sync_cafe_mode(302.);
        assert!(observing(&life, &life.citizens[0], 9.).is_none(), "dormant account");
    }

    #[test]
    fn parks_require_an_open_public_seat_and_a_current_leisure_block() {
        let (mut life, net, roster) = public_seats(PlaceKind::ParkPlaza, 0);
        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster[..2], 0..300);
        let offers = observe(&mut state, &life, &net, &roster[..2], 300);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].place, 41);
        life.citizens[0].schedule[0].is_dog_walk = true;
        assert!(observing(&life, &life.citizens[0], 9.).is_none());
        life.citizens[0].schedule[0].is_dog_walk = false;
        life.citizens[0].schedule[0].place_kind = PlaceKind::Workplace;
        assert!(observing(&life, &life.citizens[0], 9.).is_none());
        life.citizens[0].schedule[0].place_kind = PlaceKind::ParkPlaza;
        life.citizens[0].schedule[1].start_hour = 9.;
        assert!(observing(&life, &life.citizens[0], 9.).is_none(), "stale block");
        let mut places = life.places.all().to_vec();
        places[41].open_hours = [10., 17.];
        life.places = Arc::new(PlaceIndex::from_places(places));
        assert!(observing(&life, &life.citizens[1], 9.).is_none(), "park closed");
        let id = life.venues.by_building("office").unwrap();
        life.venues.get_mut(id).unwrap().slots[1].occupant = crate::output::ID_NONE;
        assert!(observing(&life, &life.citizens[1], 10.).is_none(), "lost seat");
    }

    #[test]
    fn absent_or_unseen_colleagues_do_not_delay_the_pair() {
        use crate::social::{RelationKind, RelationshipEdge};
        for last_seen in [None, Some(f64::NEG_INFINITY), Some(-3600.), Some(299.)] {
            let (mut life, net, roster) = district();
            life.citizens[2].speed = 0.5;
            if let Some(last_interaction_s) = last_seen {
                life.social.graph.set_edge(roster[0].cid, roster[2].cid, RelationshipEdge {
                    affinity: 0.5, familiarity: 0.8, kind: RelationKind::Coworker,
                    grievance: 0., last_interaction_s,
                });
            }
            let mut state = Discovery::default();
            observe_until(&mut state, &life, &net, &roster, 0..300);
            let offers = observe(&mut state, &life, &net, &roster, 300);
            assert_eq!(offers.len(), 1);
            assert_eq!(offers[0].members, [roster[1].cid, roster[0].cid]);
            assert_eq!(offers[0].since, 0.);
            assert!(observe(&mut state, &life, &net, &roster, 301).is_empty());
        }
    }

    #[test]
    fn a_later_colleague_must_complete_both_overlaps() {
        let (life, net, roster) = district();
        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster[..2], 0..240);
        observe_until(&mut state, &life, &net, &roster, 240..540);
        let offers = observe(&mut state, &life, &net, &roster, 540);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].members, [roster[2].cid, roster[1].cid, roster[0].cid]);
        assert_eq!(offers[0].since, 240.);
        assert!(observe(&mut state, &life, &net, &roster, 541).is_empty());
    }

    #[test]
    fn lost_or_repeatedly_reset_sight_cannot_hold_a_pair_indefinitely() {
        let (mut life, net, roster) = district();
        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster[..2], 0..240);
        observe_until(&mut state, &life, &net, &roster, 240..320);
        let offers = observe(&mut state, &life, &net, &roster[..2], 320);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].members, [roster[1].cid, roster[0].cid]);

        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster[..2], 0..240);
        observe_until(&mut state, &life, &net, &roster, 240..400);
        // A changed walker identity starts a new contact clock for the third.
        life.citizens[2].walker_id += 1;
        let mut roster = roster;
        roster[2].walker = life.citizens[2].walker_id;
        observe_until(&mut state, &life, &net, &roster, 400..600);
        let offers = observe(&mut state, &life, &net, &roster, 600);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].members, [roster[1].cid, roster[0].cid]);
    }

    #[test]
    fn no_joint_window_preserves_the_earlier_pair() {
        let (mut life, net, roster) = district();
        life.citizens[2].schedule[1].start_hour = 21.9;
        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster[..2], 0..240);
        observe_until(&mut state, &life, &net, &roster, 240..540);
        let offers = observe(&mut state, &life, &net, &roster, 540);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].members, [roster[1].cid, roster[0].cid]);
        assert!(!offers[0].windows.is_empty());
    }

    #[test]
    fn a_third_desk_out_of_range_of_either_worker_does_not_delay_a_pair() {
        let (mut life, net, roster) = district();
        let office = life.venues.by_building("office").unwrap();
        let room = life.venues.get_mut(office).unwrap();
        room.slots[2].pos[0] = 84.;
        life.citizens[2].pos[0] = 84.;
        let mut state = Discovery::default();
        observe_until(&mut state, &life, &net, &roster[..2], 0..240);
        observe_until(&mut state, &life, &net, &roster, 240..300);
        assert_eq!(state.contacts.len(), 2);
        let offers = observe(&mut state, &life, &net, &roster, 300);
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].members, [roster[1].cid, roster[0].cid]);
    }

    #[test]
    fn one_direct_group_with_common_calendar_and_staggered_departures() {
        let (mut life, net, roster) = district();
        let mut state = Discovery::default();
        for t in 0..300 {
            assert!(observe(&mut state, &life, &net, &roster, t).is_empty());
        }
        let mut result = observe(&mut state, &life, &net, &roster, 300);
        assert_eq!(result.len(), 1);
        let offer = &mut result[0];
        assert_eq!(
            offer.members,
            roster.iter().rev().map(|r| r.cid).collect::<Vec<_>>()
        );
        assert_eq!(offer.host, roster[2].cid);
        assert_eq!(offer.place, 41);
        assert_eq!(offer.since, 0.);
        assert_eq!(offer.departures, [90, 70, 50]);
        assert!(
            offer
                .windows
                .iter()
                .all(|w| { w.start >= 18 * 3600 + KITCHEN + 90 && w.end + 90 <= SLEEP })
        );
        assert!(observe(&mut state, &life, &net, &roster, 301).is_empty());
        life.citizens[0].schedule[1].start_hour = 21.9;
        assert!(!offer.refresh(&life, &net, 10., 3600., 0));
        assert!(offer.windows.is_empty() && offer.departures.is_empty());
        life.citizens[0].schedule[1].start_hour = 18.;
        life.citizens[1].walker_id += 1;
        assert!(!offer.refresh(&life, &net, 10., 3600., 0));
    }

    #[test]
    fn lost_occupancy_and_a_wall_break_continuity() {
        let (mut life, mut net, roster) = district();
        let mut state = Discovery::default();
        for t in 0..299 {
            observe(&mut state, &life, &net, &roster[..2], t);
        }
        life.citizens[0].speed = 0.5;
        observe(&mut state, &life, &net, &roster[..2], 299);
        life.citizens[0].speed = 0.;
        assert!(observe(&mut state, &life, &net, &roster[..2], 300).is_empty());
        assert_eq!(state.contacts.values().next().unwrap().since, 300.);
        net.add(NetworkBuild {
            occluders: vec![[[80.7, -5.], [80.7, -1.]]],
            ..Default::default()
        });
        observe(&mut state, &life, &net, &roster[..2], 301);
        assert!(state.contacts.is_empty());
    }

    #[test]
    fn only_same_block_home_delivery_can_advance_the_forecast() {
        let (life, _, _) = district();
        let c = &life.citizens[0];
        let mut event = HouseholdEvent {
            id: c.id,
            s: 64500.,
            kind: "delivery",
            place: c.home_place,
            amount_cents: 0,
            balance_cents: 100,
            pantry: 2,
            pack: None,
            food_object: None,
        };
        assert!(delivered(c, &event, 64000., 65000.));
        assert!(!delivered(c, &event, 64600., 65000.));
        assert!(!delivered(c, &event, 64000., 64400.));
        event.kind = "purchase";
        assert!(!delivered(c, &event, 64000., 65000.));
    }
}
