//! Only an accepted, still-future appointment survives a checkpoint. The
//! resident snapshot binds the household and both building addresses. A
//! reservation records which of those residents agreed and when to leave.
use super::*;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Reservation {
    day: Day,
    destination: PlaceId,
    building: String,
    start: u32,
    end: u32,
    // Host first, followed by only the confirmed guests in ballot order.
    members: Vec<u32>,
    travel: Vec<Travel>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Travel {
    walker: u32,
    home: PlaceId,
    work: PlaceId,
    leave: u32,
}

pub(in crate::life::planner::outing::gathering) enum Recheck {
    Ready(Meeting),
    Pending,
    Expired,
}

impl Traveler {
    /// Re-survey both legs only at the agreed departure second. The
    /// resident's occupied home fixes the origin, and the current map
    /// supplies its exterior entrance. Never reuse a route from restore.
    pub(super) fn restored_departure_valid(
        &self, life: &LifeSim, net: &Network, dest: PlaceId, building: &str, window: Window, now: u32,
    ) -> bool {
        if self.stage != Stage::Ready || now != self.leave {
            return false;
        }
        let Some(c) = self.current(life).filter(|c| home_now(life, c)) else { return false };
        let Some(lead) = window.start.checked_sub(self.leave) else { return false };
        let Some(place) = life.places.get(dest) else { return false };
        let Some(room) = life.venues.by_building(building).and_then(|id| life.venues.get(id))
            else { return false };
        place.id == dest && place.kind == PlaceKind::Bar && place.building_id == building
            && room.building_id == building && room.kind == VenueKind::Cafe && room.counter.is_none()
            && usable(life, net, dest)
            && window.start.checked_add(discovery::STAY) == Some(window.end)
            && window.end.saturating_add(lead) <= discovery::SLEEP
            && (window.start..=window.end).step_by(60).all(|s| place.is_open(f64::from(s) / 3600.))
            && discovery::walk(life, net, c, dest) == Some(lead)
    }
}

// A valid final Home block may already be underway while its occupant
// is still walking to the door or to their assigned bed. Check that
// precise transition before treating a failed home_time as temporary.
fn arriving_home(c: &Citizen, now: u32) -> bool {
    let Some(home) = c.schedule.last() else { return false };
    if home.place_kind != PlaceKind::Home || home.place_id != c.home_place
        || home.is_cashier_shift || home.is_dog_walk || appointments::transition(*home) > now
        || c.schedule.iter().any(|b| !(0. ..24.).contains(&b.start_hour))
        || c.schedule.windows(2).any(|w| w[0].start_hour >= w[1].start_hour)
        || c.active_block.checked_add(1) != Some(c.schedule.len())
    {
        return false;
    }
    if !c.materialized {
        return true;
    }
    match &c.leg {
        CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(id) | WalkPurpose::DetourPoint(id), .. }
        | CitizenLeg::EnterBuilding { place_id: id, place_kind: PlaceKind::Home, .. }
        | CitizenLeg::InVenue { place_id: id, stage: VenueStage::EnterVestibule, .. } => *id == c.home_place,
        CitizenLeg::InVenue { place_id, stage: VenueStage::HomeRest, nav_idx, nav_path, .. } => {
            *place_id == c.home_place && *nav_idx < nav_path.len()
        }
        _ => false,
    }
}

impl Reservation {
    pub(in crate::life::planner::outing::gathering) fn demand(&self) -> capacity::Demand {
        capacity::Demand {
            destination: self.destination,
            window: Window { start: self.start, end: self.end },
            seats: self.members.len(),
        }
    }

    pub(in crate::life::planner::outing) fn members(&self) -> &[u32] {
        &self.members
    }

    pub(in crate::life::planner::outing) fn day(&self) -> Day {
        self.day
    }

    pub(in crate::life::planner::outing) fn destination(&self) -> PlaceId {
        self.destination
    }

    pub(in crate::life::planner::outing) fn window(&self) -> (u32, u32) {
        (self.start, self.end)
    }

    pub(in crate::life::planner::outing::gathering) fn first_departure(&self) -> u32 {
        self.travel.iter().map(|trip| trip.leave).min().unwrap_or(0)
    }

    pub(in crate::life::planner::outing::gathering) fn capture(
        m: &Meeting, logical_day: Day,
    ) -> Result<Self> {
        ensure!(
            m.day == logical_day && !m.end && m.extra_s == 0 && m.goodbye.is_none()
                && m.group.first().is_some_and(|host| host.cid == m.host)
                && m.group.iter().all(|p| p.stage == Stage::Ready && p.seat.is_none())
                && m.witnesses.iter().all(|p| {
                    p.shared == 0. && !p.current && !p.remembered && !p.interrupted
                        && p.turns == [0; 2] && p.delivered == [0; 2] && p.cursor == 0
                        && p.completed == 0 && p.cuts == 0
                        && !p.cadence.active() && !p.draft.pending()
                }),
            "only an unstarted gathering can be saved"
        );
        let saved = Self {
            day: m.day,
            destination: m.dest,
            building: m.building.clone(),
            start: m.window.start,
            end: m.window.end,
            members: m.group.iter().map(|p| p.cid).collect(),
            travel: m.group.iter().map(|p| Travel {
                walker: p.walker, home: p.home, work: p.work, leave: p.leave,
            }).collect(),
        };
        saved.check_bounds(logical_day, 0)?;
        Ok(saved)
    }

    fn check_bounds(&self, logical_day: Day, now: u32) -> Result<()> {
        ensure!(
            self.day == logical_day && (-1..=i64::from(u32::MAX)).contains(&self.day)
                && (2..=3).contains(&self.members.len())
                && self.travel.len() == self.members.len() && !self.building.is_empty(),
            "invalid gathering date, address or group"
        );
        ensure!(
            self.start >= 17 * 3600 && self.start % discovery::GRID == 0
                && self.start.checked_add(discovery::STAY) == Some(self.end)
                && self.end <= discovery::SLEEP,
            "invalid gathering window"
        );
        for (i, travel) in self.travel.iter().enumerate() {
            let cid = self.members[i];
            ensure!(
                cid != ID_NONE && !self.members[..i].contains(&cid)
                    && travel.home != self.destination
                    && !self.travel[..i].iter().any(|p| p.walker == travel.walker || p.home == travel.home),
                "duplicate or invalid gathering participant"
            );
            let lead = self.start.checked_sub(travel.leave).context("departure after arrival")?;
            ensure!(
                (30..=discovery::LEAD).contains(&lead) && self.end + lead <= discovery::SLEEP
                    && now <= travel.leave,
                "invalid or expired gathering travel allowance"
            );
        }
        Ok(())
    }

    pub(in crate::life::planner::outing) fn validate(
        &self, life: &LifeSim, ids: &[u32], logical_day: Day, hour: f64,
    ) -> Result<()> {
        ensure!((0. ..24.).contains(&hour), "invalid local hour");
        self.check_bounds(logical_day, (hour * 3600.).floor() as u32)?;
        let place = life.places.get(self.destination).context("unknown gathering destination")?;
        ensure!(
            place.id == self.destination && place.kind == PlaceKind::Bar
                && place.building_id == self.building
                && (self.start..=self.end).step_by(60)
                    .all(|s| place.is_open(f64::from(s) / 3600.)),
            "gathering destination changed or closed"
        );
        let room = life.venues.by_building(&self.building)
            .and_then(|id| life.venues.get(id)).context("missing gathering room")?;
        ensure!(
            room.kind == VenueKind::Cafe && room.counter.is_none()
                && room.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).count()
                    >= self.members.len(),
            "gathering room unavailable"
        );
        let mut households = Vec::new();
        for (&cid, trip) in self.members.iter().zip(&self.travel) {
            let c = life.citizens.iter().find(|c| c.id == cid).context("unknown gathering resident")?;
            ensure!(
                ids.contains(&cid) && c.profile.age_group == AgeGroup::Adult
                    && c.walker_id == trip.walker && c.home_place == trip.home && c.work_place == trip.work
                    && life.places.get(trip.home).is_some_and(|p| p.id == trip.home && p.kind == PlaceKind::Home)
                    && life.places.get(trip.work).is_some_and(|p| p.id == trip.work)
                    && !households.contains(&c.profile.household_id),
                "gathering resident or address changed"
            );
            households.push(c.profile.household_id);
        }
        Ok(())
    }

    /// Rebind the original agreement without opening another ballot or
    /// moving the clock. A changed route or shift cancels the whole party.
    pub(in crate::life::planner::outing::gathering) fn rebuild(
        &self, life: &LifeSim, net: &Network, roster: &[Resident], dest: PlaceId, day: Day, now: u32,
    ) -> Recheck {
        if dest != self.destination || !usable(life, net, dest)
            || self.check_bounds(day, now).is_err()
        {
            return Recheck::Expired;
        }
        let ids: Vec<_> = roster.iter().map(|r| r.cid).collect();
        if self.validate(life, &ids, day, f64::from(now) / 3600.).is_err() {
            return Recheck::Expired;
        }
        let mut group = Vec::new();
        let mut pending = false;
        for (&cid, trip) in self.members.iter().zip(&self.travel) {
            let Some(r) = roster.iter().find(|r| r.cid == cid) else { return Recheck::Expired };
            let Some(c) = life.citizens.get(r.index) else { return Recheck::Expired };
            if !r.matches(c) || life.resident_interrupted(cid)
                || discovery::walk(life, net, c, dest) != Some(self.start - trip.leave)
            {
                return Recheck::Expired;
            }
            match discovery::home_time(life, c, now, life.last_time) {
                Some(free) if free <= trip.leave => pending |= !c.materialized,
                None if arriving_home(c, now) => pending = true,
                _ => return Recheck::Expired,
            }
            group.push(Traveler {
                cid, walker: trip.walker, index: r.index, home: trip.home, work: trip.work,
                leave: trip.leave, stage: Stage::Ready, seat: None,
            });
        }
        // A missing first resident must never hide a permanent failure
        // for a later guest. Wait only after checking every itinerary.
        if pending {
            return if now < self.first_departure() { Recheck::Pending } else { Recheck::Expired };
        }
        let mut witnesses = Vec::new();
        for i in 0..group.len() {
            for j in i + 1..group.len() {
                witnesses.push(Pair::new(i, j, Cadence::new(life.seed, day, [group[i].cid, group[j].cid])));
            }
        }
        Recheck::Ready(Meeting {
            restored: true,
            day, host: self.members[0], dest, building: self.building.clone(),
            window: Window { start: self.start, end: self.end },
            group, witnesses, end: false, extra_s: 0, goodbye: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::planner::outing::gathering::attendance_tests::{accepted, at_home};

    fn restored_departure() -> (LifeSim, Network, Meeting) {
        let (mut life, net, ids) = accepted();
        let o = life.outing_memory().unwrap();
        let saved = Reservation::capture(&o.gathering.calendar[0], 0).unwrap();
        let Recheck::Ready(meeting) = saved.rebuild(&life, &net, &o.residents, 0, 0, 36000)
            else { panic!("expected a feasible booking") };
        at_home(&mut life, ids[0]);
        (life, net, meeting)
    }

    #[test]
    fn reservation_departure_requires_an_occupied_origin_and_the_saved_allowance() {
        let (mut life, net, meeting) = restored_departure();
        let host = &meeting.group[0];
        let valid = |life: &LifeSim, now: u32| {
            host.restored_departure_valid(life, &net, meeting.dest, &meeting.building, meeting.window, now)
        };
        assert!(valid(&life, host.leave));
        assert!(!valid(&life, host.leave - 1));
        assert!(!valid(&life, host.leave + 1));
        assert!(!host.restored_departure_valid(
            &life, &net, meeting.dest, "different building", meeting.window, host.leave,
        ));
        // The other participant still occupies an office desk.
        let guest = &meeting.group[1];
        assert!(!guest.restored_departure_valid(
            &life, &net, meeting.dest, &meeting.building, meeting.window, guest.leave,
        ));
        life.citizens[host.index].cruise_speed = 0.5;
        assert!(!valid(&life, host.leave));
        life.citizens[host.index].cruise_speed = 1.;
        life.citizens[host.index].pos[0] += 1.;
        assert!(!valid(&life, host.leave));
    }

    #[test]
    fn reservation_departure_rechecks_current_pavement_before_sending() {
        let (mut life, mut net, mut meeting) = restored_departure();
        let host = &meeting.group[0];
        let leave = host.leave;
        let before = meeting.window;
        // A new delivery alone is harmless. Its actual geometry and
        // catalogue must still support the original two-way trip.
        net.walk_delivery = Arc::new(());
        assert!(host.restored_departure_valid(
            &life, &net, meeting.dest, &meeting.building, before, leave,
        ));
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.add_barrier(&[[59., 0.5], [61., 0.5], [61., 1.5], [59., 1.5]], 0.1);
        assert!(usable(&life, &net, meeting.dest));
        assert!(!host.restored_departure_valid(
            &life, &net, meeting.dest, &meeting.building, before, leave,
        ));
        let mut planner = life.planner.take().unwrap();
        let o = planner.outings.as_mut().unwrap();
        let time = f64::from(leave);
        meeting.step_trip(&mut life, &net, o, time / 3600., time, leave);
        assert_eq!(meeting.group[0].stage, Stage::Missed);
        assert!(discovery::settled(&life, &life.citizens[meeting.group[0].index]));
        assert_eq!(meeting.group[1].stage, Stage::Ready);
        assert_eq!(meeting.window, before);
        life.planner = Some(planner);
        assert!(life.take_outing_events().iter().any(|e| {
            e["event"] == "social_trip" && e["reason"] == "restored_route_changed"
        }));
    }

    #[test]
    fn reservation_departure_rejects_a_replaced_catalogue() {
        let (life, mut net, meeting) = restored_departure();
        let host = &meeting.group[0];
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.places = Some(Arc::new(PlaceIndex::from_places(life.places.all().to_vec())));
        assert!(!host.restored_departure_valid(
            &life, &net, meeting.dest, &meeting.building, meeting.window, host.leave,
        ));
    }

    #[test]
    fn reservation_round_trip_preserves_only_the_agreed_party() {
        let (life, net, ids) = accepted();
        let o = life.outing_memory().unwrap();
        let m = &o.gathering.calendar[0];
        let booking = Reservation::capture(m, 0).unwrap();
        let bytes = serde_json::to_vec(&booking).unwrap();
        let saved: Reservation = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(saved.members(), &[ids[0], ids[2]]);
        assert_eq!(saved.window(), (m.window.start, m.window.end));
        saved.validate(&life, &ids, 0, 10.).unwrap();
        let Recheck::Ready(restored) = saved.rebuild(&life, &net, &o.residents, 0, 0, 36000)
            else { panic!("expected a feasible booking") };
        assert_eq!(restored.host, ids[0]);
        assert_eq!(restored.group.iter().map(|p| p.leave).collect::<Vec<_>>(),
            [m.window.start - 90, m.window.start - 50]);
        assert_eq!(restored.witnesses.len(), 1);
        assert!(!restored.draft_pending());
        assert!(restored.group.iter().all(|p| p.stage == Stage::Ready && p.seat.is_none()));
        assert!(matches!(saved.rebuild(&life, &net, &o.residents, 0, 0, m.window.start - 89), Recheck::Expired));
        assert!(matches!(saved.rebuild(&life, &net, &o.residents, 0, 1, 36000), Recheck::Expired));
        assert!(matches!(saved.rebuild(&life, &net, &o.residents, 1, 0, 36000), Recheck::Expired));
    }

    #[test]
    fn reservation_rejects_unbound_or_malformed_agreements_before_restore() {
        let (life, _, ids) = accepted();
        let m = &life.outing_memory().unwrap().gathering.calendar[0];
        let saved = Reservation::capture(m, 0).unwrap();
        assert!(saved.validate(&life, &ids[..2], 0, 10.).is_err());
        assert!(saved.validate(&life, &ids, 1, 10.).is_err());
        assert!(saved.validate(&life, &ids, 0, f64::NAN).is_err());
        assert!(saved.validate(&life, &ids, 0, 23.).is_err());
        let original = serde_json::to_value(&saved).unwrap();
        for (field, value) in [
            ("building", json!("another room")),
            ("start", json!(u32::MAX)),
            ("end", json!(saved.end + 60)),
            ("members", json!([ids[0], ids[0]])),
            ("members", json!([ids[0], ids[1]])),
            ("travel", json!([])),
        ] {
            let mut changed = original.clone();
            changed[field] = value;
            let forged: Reservation = serde_json::from_value(changed).unwrap();
            assert!(forged.validate(&life, &ids, 0, 10.).is_err(), "{field}");
        }
        for (field, value) in [
            ("walker", json!(ID_NONE)),
            ("leave", json!(saved.start - discovery::LEAD - 1)),
            ("home", json!(0)),
            ("work", json!(0)),
        ] {
            let mut changed = original.clone();
            changed["travel"][0][field] = value;
            let forged: Reservation = serde_json::from_value(changed).unwrap();
            assert!(forged.validate(&life, &ids, 0, 10.).is_err(), "{field}");
        }
        let mut changed = original.clone();
        changed["draft"] = json!("private");
        assert!(serde_json::from_value::<Reservation>(changed).is_err());
        let mut changed = original;
        changed["travel"][0]["seat"] = json!(1);
        assert!(serde_json::from_value::<Reservation>(changed).is_err());
    }

    #[test]
    fn reservation_cannot_checkpoint_partial_attendance_or_a_grant() {
        let (mut life, _, _) = accepted();
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        let m = &mut o.gathering.calendar[0];
        assert!(Reservation::capture(m, 1).is_err());
        for stage in [Stage::Going, Stage::Seated, Stage::Returning, Stage::Home, Stage::Missed] {
            m.group[1].stage = stage;
            assert!(Reservation::capture(m, 0).is_err());
        }
        m.group[1].stage = Stage::Ready;
        m.group[1].seat = Some(0);
        assert!(Reservation::capture(m, 0).is_err());
        m.group[1].seat = None;
        m.extra_s = 120;
        assert!(Reservation::capture(m, 0).is_err());
        m.extra_s = 0;
        m.witnesses[0].delivered[1] = 1;
        assert!(Reservation::capture(m, 0).is_err());
    }
}
