//! Same-day park visits. Reserve the return journey after the park window.
use super::{Citizen, LifeSim, PlaceKind, conflict_at, distance, transition};

// Avoid an implausible immediate turnaround after a scheduled journey.
// Offer ordinary clock times rather than exact arrival-minute cutoffs.
const SETTLE: u32 = 5 * 60;
const GRID: u32 = 5 * 60;
const LEAD: u32 = 30 * 60;
const VISIT: u32 = 45 * 60;
const CUTOFF: u32 = 23 * 3600;
const RADIUS_M: f64 = 500.;

#[derive(Clone, Copy)]
struct Window {
    start: u32,
    host: bool,
    guest: bool,
    origins: [[f64; 2]; 2],
    return_time: [u32; 2],
}

impl Window {
    fn shared(self) -> bool {
        self.host && self.guest
    }
}

// All departures strictly inside one block have the same duty. Reserve
// the trip from the preceding stop before considering an invitation.
fn calendar(life: &LifeSim, c: &Citizen, first: u32) -> Option<Vec<(bool, [f64; 2], u32)>> {
    let mut slots = Vec::new();
    let mut blocks = c.schedule.iter().peekable();
    let mut block = blocks.next()?;
    let mut previous = None;
    let mut settled = 0;
    let mut end = 0;
    let mut free = false;
    let mut origin = [0.; 2];
    for start in (first..CUTOFF - VISIT).step_by(GRID as usize) {
        if start >= end {
            while blocks.peek().is_some_and(|b| transition(**b) <= start) {
                previous = Some(block);
                block = blocks.next()?;
            }
            end = blocks.peek().map_or(86400, |b| transition(**b));
            origin = life.places.get(block.place_id)?.door.pos;
            if !origin.into_iter().all(f64::is_finite) {
                return None;
            }
            let travel = if let Some(prior) = previous {
                let from = life.places.get(prior.place_id)?.door.pos;
                let seconds = (distance(from, origin) / c.cruise_speed).ceil();
                if !seconds.is_finite() {
                    return None;
                }
                seconds as u32
            } else {
                0
            };
            let earliest = transition(*block).saturating_add(1);
            settled = transition(*block)
                .saturating_add(travel)
                .saturating_add(SETTLE);
            free = earliest.saturating_add(VISIT) < end
                && conflict_at(c, earliest, earliest + VISIT).is_none();
        }
        let eligible = free && start > transition(*block) && start + VISIT < end;
        // A guest busy during this window can counter. A free resident
        // must have arrived before leaving and be back before the next duty.
        let margin = if !eligible {
            u32::MAX
        } else if start < settled {
            0
        } else {
            end - start - VISIT
        };
        slots.push((eligible, origin, margin));
    }
    Some(slots)
}

// Prefer a shared alternative 90 minutes later. If the day is tight,
// use the first non-overlapping slot instead.
fn pair(windows: &[Window]) -> Option<(u8, [u32; 2])> {
    let any = |_: Window| true;
    let host = |w: Window| w.host;
    let shared = Window::shared;
    let patterns: [(fn(Window) -> bool, fn(Window) -> bool); 4] =
        [(host, shared), (shared, host), (any, shared), (shared, any)];
    for (rank, (early, late)) in patterns.into_iter().enumerate() {
        let Some(a) = windows.iter().find(|w| early(**w)) else {
            continue;
        };
        for gap in [2 * VISIT, VISIT] {
            if let Some(b) = windows
                .iter()
                .find(|w| w.start >= a.start + gap && late(**w))
            {
                return Some((rank as u8, [a.start, b.start]));
            }
        }
    }
    None
}

/// Return the public space and two departure seconds, in chronological order.
/// A conflicted alternative is only for negotiation. At least one slot must
/// work for both residents, and the caller still checks consent before booking.
pub fn options(life: &LifeSim, host: u32, guest: u32, now: u32) -> Option<(u32, [u32; 2])> {
    if host == guest || now >= CUTOFF - 2 * VISIT - LEAD {
        return None;
    }
    let first = (now + LEAD).div_ceil(GRID) * GRID;
    let resident = |id| {
        life.citizens.iter().find(|c| {
            c.id == id
                && c.cruise_speed.is_finite()
                && c.cruise_speed > 0.
                && !c.schedule.is_empty()
                && c.schedule
                    .iter()
                    .all(|b| (0. ..24.).contains(&b.start_hour))
                && c.schedule
                    .windows(2)
                    .all(|w| w[0].start_hour < w[1].start_hour)
        })
    };
    let (host, guest) = (resident(host)?, resident(guest)?);
    let a = life.places.get(host.home_place)?.door.pos;
    let b = life.places.get(guest.home_place)?.door.pos;
    if !a.into_iter().chain(b).all(f64::is_finite) || distance(a, b) > 2. * RADIUS_M {
        return None;
    }
    let nearby = life
        .places
        .places_of_kind_in_radius(PlaceKind::ParkPlaza, a[0], a[1], RADIUS_M);
    let mut parks = Vec::new();
    for id in nearby {
        let park = life.places.get(id)?;
        let far = distance(a, park.door.pos).max(distance(b, park.door.pos));
        if far <= RADIUS_M
            && !host
                .schedule
                .iter()
                .chain(&guest.schedule)
                .any(|s| s.place_id == id)
        {
            parks.push((far, park));
        }
    }
    parks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.id.cmp(&b.1.id)));
    if parks.is_empty() {
        return None;
    }
    let calendar = calendar(life, host, first)?
        .into_iter()
        .zip(calendar(life, guest, first)?)
        .enumerate()
        .map(|(i, ((host, from, hm), (guest, to, gm)))| Window {
            start: first + i as u32 * GRID,
            host,
            guest,
            origins: [from, to],
            return_time: [hm, gm],
        })
        .collect::<Vec<_>>();
    if !calendar.iter().any(|w| w.shared()) {
        return None;
    }
    let homes = [a, b];
    let speeds = [host.cruise_speed, guest.cruise_speed];
    let mut windows = Vec::new();
    let mut best = None;
    for (_, park) in parks {
        windows.clear();
        for &window in &calendar {
            let start = window.start;
            let end = start + VISIT;
            if !park.is_open(f64::from(start) / 3600.) || !park.is_open(f64::from(end) / 3600.) {
                continue;
            }
            // Budget the longer of the home and scheduled-stop trips,
            // rounding both legs up. A visit must leave shared time.
            if (0..2).all(|i| {
                let meters = distance(homes[i], park.door.pos)
                    .max(distance(window.origins[i], park.door.pos));
                let leg = (meters / speeds[i]).ceil();
                2. * leg < f64::from(VISIT) && leg < f64::from(window.return_time[i])
            }) {
                windows.push(window);
            }
        }
        let Some((rank, times)) = pair(&windows) else {
            continue;
        };
        if rank == 0 {
            return Some((park.id, times));
        }
        if best.as_ref().is_none_or(|(prior, _)| rank < *prior) {
            best = Some((rank, (park.id, times)));
        }
    }
    best.map(|(_, option)| option)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::ScheduleBlock;
    use eo_data::places::PlaceIndex;
    use std::sync::Arc;

    fn study() -> (LifeSim, u32, u32, u32) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        let mut park = places[0].clone();
        park.kind = PlaceKind::ParkPlaza;
        park.open_hours = [16., 22.];
        park.door.pos = [0., 40.];
        park.building_id = "park".into();
        let id = places.len() as u32;
        places.push(park);
        life.places = Arc::new(PlaceIndex::from_places(places));
        for c in &mut life.citizens[..2] {
            c.cruise_speed = 1.;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
        }
        let (host, guest) = (life.citizens[0].id, life.citizens[1].id);
        (life, host, guest, id)
    }

    #[test]
    fn early_invitation_can_be_countered_without_overwriting_a_shift() {
        let (mut life, host, guest, park) = study();
        let c = &mut life.citizens[1];
        let home = c.schedule[0];
        let work = life.places.get(c.work_place).unwrap().door.pos;
        let from = life.places.get(c.home_place).unwrap().door.pos;
        let at_home = 18 * 3600 + distance(work, from).ceil() as u32;
        let arrival = (at_home + SETTLE).div_ceil(GRID) * GRID;
        c.schedule = vec![
            home,
            ScheduleBlock {
                start_hour: 16.,
                place_id: c.work_place,
                place_kind: PlaceKind::Workplace,
                ..home
            },
            ScheduleBlock {
                start_hour: 18.,
                ..home
            },
        ];
        let (venue, [a, b]) = options(&life, host, guest, 15 * 3600 + 1).unwrap();
        assert_eq!(venue, park);
        assert_eq!(a, 16 * 3600);
        assert_eq!(b, arrival);
        assert!(b >= at_home + 300);
        assert_eq!(b % 300, 0);
        assert!(conflict_at(&life.citizens[1], a, a + VISIT).is_some());
        for c in &life.citizens[..2] {
            assert!(conflict_at(c, b, b + VISIT).is_none());
        }
        assert_eq!(
            options(&life, guest, host, 15 * 3600 + 1).unwrap().1,
            [arrival, arrival + 2 * VISIT]
        );
    }

    #[test]
    fn both_legs_need_time_and_a_shared_window_is_required() {
        let (mut life, host, guest, _) = study();
        assert!(options(&life, host, guest, 15 * 3600).is_some());
        assert!(options(&life, host, guest, 20 * 3600).is_none());
        assert!(options(&life, host, host, 15 * 3600).is_none());
        assert!(options(&life, host, guest, u32::MAX).is_none());
        life.citizens[1].cruise_speed = 0.01;
        assert!(options(&life, host, guest, 15 * 3600).is_none());
        life.citizens[1].cruise_speed = 1.;
        life.citizens[1].schedule[0].is_dog_walk = true;
        assert!(options(&life, host, guest, 15 * 3600).is_none());
    }

    #[test]
    fn a_scheduled_park_cannot_be_reused_for_an_invitation() {
        let (mut life, host, guest, park) = study();
        let c = &mut life.citizens[0];
        c.schedule.push(ScheduleBlock {
            start_hour: 23.,
            place_id: park,
            place_kind: PlaceKind::ParkPlaza,
            ..c.schedule[0]
        });
        assert!(options(&life, host, guest, 15 * 3600).is_none());
    }
}
