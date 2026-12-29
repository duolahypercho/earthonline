//! Independent invitations can overlap. Validate each against the original
//! timetable, then repeat the same checks if a shift changes.
use super::{Citizen, LifeSim, PlaceKind, conflict_at, distance, transition};
use eo_data::places::Place;

const VISIT: u32 = 45 * 60;
const DWELL: u32 = 5 * 60;
const RADIUS_M: f64 = 500.;

struct Trip<'a> {
    resident: &'a Citizen,
    home: [f64; 2],
    origin: [f64; 2],
    next: u32,
}

fn trip(life: &LifeSim, id: u32, start: u32) -> Option<Trip<'_>> {
    let c = life.citizens.iter().find(|c| c.id == id)?;
    let end = start.checked_add(VISIT)?;
    if end >= 23 * 3600
        || !c.cruise_speed.is_finite()
        || c.cruise_speed <= 0.
        || c.schedule
            .iter()
            .any(|b| !(0. ..24.).contains(&b.start_hour))
        || c.schedule
            .windows(2)
            .any(|w| transition(w[0]) >= transition(w[1]))
        || conflict_at(c, start, end).is_some()
    {
        return None;
    }
    let i = c
        .schedule
        .partition_point(|&b| transition(b) < start)
        .checked_sub(1)?;
    let block = c.schedule[i];
    let home = life.places.get(c.home_place)?.door.pos;
    let origin = life.places.get(block.place_id)?.door.pos;
    if !home.into_iter().chain(origin).all(f64::is_finite) {
        return None;
    }
    let travel = if i == 0 {
        0
    } else {
        let prior = life.places.get(c.schedule[i - 1].place_id)?.door.pos;
        let seconds = (distance(prior, origin) / c.cruise_speed).ceil();
        if !seconds.is_finite() {
            return None;
        }
        seconds as u32
    };
    let ready = transition(block)
        .saturating_add(travel)
        .saturating_add(DWELL);
    let next = c.schedule.get(i + 1).map_or(86400, |&b| transition(b));
    (start >= ready && end < next).then_some(Trip {
        resident: c,
        home,
        origin,
        next,
    })
}

// Both residents depart from their actual discretionary stop and return
// there once the visit ends. Rank by the longer walk, then stable place ID.
fn cost(trips: &[Trip<'_>], venue: &Place, start: u32) -> Option<f64> {
    let end = start + VISIT;
    if !matches!(venue.kind, PlaceKind::ParkPlaza | PlaceKind::Restaurant)
        || !venue.is_open(f64::from(start) / 3600.)
        || !venue.is_open(f64::from(end) / 3600.)
        || !venue.door.pos.into_iter().all(f64::is_finite)
    {
        return None;
    }
    let mut longest: f64 = 0.;
    for trip in trips {
        let meters = distance(trip.origin, venue.door.pos);
        let walk = (meters / trip.resident.cruise_speed).ceil() as u32;
        if distance(trip.home, venue.door.pos) > RADIUS_M
            || trip
                .resident
                .schedule
                .iter()
                .any(|b| b.place_id == venue.id)
            || walk > VISIT - DWELL
            || end.saturating_add(walk) >= trip.next
        {
            return None;
        }
        longest = longest.max(meters);
    }
    Some(longest)
}

/// Check only the sender's schedule before an offer is sent.
pub(super) fn host_feasible(life: &LifeSim, host: u32, venue: u32, start: u32) -> bool {
    let (Some(trip), Some(place)) = (trip(life, host, start), life.places.get(venue)) else {
        return false;
    };
    cost(&[trip], place, start).is_some()
}

/// Revalidate a specific invitation without substituting a different address.
pub fn feasible(life: &LifeSim, a: u32, b: u32, venue: u32, start: u32) -> bool {
    if a == b {
        return false;
    }
    let (Some(a), Some(b), Some(place)) = (
        trip(life, a, start),
        trip(life, b, start),
        life.places.get(venue),
    ) else {
        return false;
    };
    cost(&[a, b], place, start).is_some()
}

/// The first host proposes a park, the second a restaurant. The input
/// order identifies the proposals even when their times are reversed.
pub fn venues(life: &LifeSim, guest: u32, hosts: [u32; 2], starts: [u32; 2]) -> Option<[u32; 2]> {
    if hosts[0] == hosts[1] || hosts.contains(&guest) {
        return None;
    }
    let mut addresses = [0; 2];
    for (i, kind) in [PlaceKind::ParkPlaza, PlaceKind::Restaurant]
        .into_iter()
        .enumerate()
    {
        let start = starts[i];
        let trips = [trip(life, hosts[i], start)?, trip(life, guest, start)?];
        let [x, z] = trips[1].home;
        addresses[i] = life
            .places
            .places_of_kind_in_radius(kind, x, z, RADIUS_M)
            .into_iter()
            .filter_map(|id| cost(&trips, life.places.get(id)?, start).map(|d| (d, id)))
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))?
            .1;
    }
    Some(addresses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::ScheduleBlock;
    use eo_data::places::PlaceIndex;
    use std::sync::Arc;

    const STARTS: [u32; 2] = [16 * 3600 + 30 * 60, 17 * 3600];

    fn study() -> (LifeSim, u32, [u32; 2], [u32; 2]) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        let mut ids = [0; 3];
        for (i, c) in life.citizens[..3].iter_mut().enumerate() {
            ids[i] = c.id;
            c.home_place = 1 + i as u32;
            c.cruise_speed = 1.;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
            places[c.home_place as usize].door.pos = [[0., 0.], [100., 0.], [0., 100.]][i];
        }
        let park = places.len() as u32;
        for (kind, pos) in [
            (PlaceKind::ParkPlaza, [0., 0.]),
            (PlaceKind::ParkPlaza, [50., 0.]),
            (PlaceKind::Restaurant, [0., 50.]),
        ] {
            let mut venue = places[0].clone();
            venue.kind = kind;
            venue.door.pos = pos;
            venue.open_hours = kind.default_open_hours();
            venue.building_id = format!("venue-{}", places.len());
            places.push(venue);
        }
        life.places = Arc::new(PlaceIndex::from_places(places));
        (life, ids[0], [ids[1], ids[2]], [park + 1, park + 2])
    }

    #[test]
    fn overlapping_offers_use_the_shorter_longest_walk_in_either_order() {
        let (life, guest, hosts, expected) = study();
        assert_eq!(venues(&life, guest, hosts, STARTS), Some(expected));
        assert_eq!(
            venues(&life, guest, hosts, [STARTS[1], STARTS[0]]),
            Some(expected)
        );
        assert!(!feasible(&life, guest, guest, expected[0], STARTS[0]));
        assert!(!feasible(&life, guest, hosts[0], 0, STARTS[0]));
        assert!(venues(&life, guest, hosts, [STARTS[0], 22 * 3600]).is_none());
    }

    #[test]
    fn recheck_after_shift_extension_includes_travel_and_time_at_home() {
        let (mut life, guest, hosts, expected) = study();
        let c = &mut life.citizens[1];
        let home = c.schedule[0];
        let work = life.places.get(c.work_place).unwrap().door.pos;
        let walk = distance(work, [100., 0.]).ceil() as u32;
        let leave = STARTS[0] - walk - DWELL;
        c.schedule.extend([
            ScheduleBlock {
                start_hour: 8.,
                place_id: c.work_place,
                place_kind: PlaceKind::Workplace,
                ..home
            },
            ScheduleBlock {
                start_hour: f64::from(leave) / 3600.,
                ..home
            },
        ]);
        assert!(feasible(&life, guest, hosts[0], expected[0], STARTS[0]));
        assert!(host_feasible(&life, hosts[0], expected[0], STARTS[0]));
        life.citizens[1].schedule[2].start_hour += 1. / 3600.;
        assert!(!host_feasible(&life, hosts[0], expected[0], STARTS[0]));
        assert!(host_feasible(&life, guest, expected[0], STARTS[0]));
        assert!(!feasible(&life, guest, hosts[0], expected[0], STARTS[0]));
        assert!(feasible(&life, guest, hosts[1], expected[1], STARTS[1]));
    }

    #[test]
    fn return_must_finish_before_the_next_obligation_and_exclude_scheduled_stops() {
        let (mut life, guest, hosts, expected) = study();
        let c = &mut life.citizens[0];
        let home = c.schedule[0];
        c.schedule.push(ScheduleBlock {
            start_hour: f64::from(STARTS[0] + VISIT + 50) / 3600.,
            place_id: c.work_place,
            place_kind: PlaceKind::Workplace,
            ..home
        });
        assert!(!feasible(&life, guest, hosts[0], expected[0], STARTS[0]));
        life.citizens[0].schedule[1].start_hour += 1. / 3600.;
        assert!(feasible(&life, guest, hosts[0], expected[0], STARTS[0]));
        life.citizens[0].schedule[1].place_id = expected[0];
        assert!(!feasible(&life, guest, hosts[0], expected[0], STARTS[0]));
    }
}
