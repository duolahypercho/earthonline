//! A reservation covers a headcount during an agreed interval. The venue
//! still assigns actual chairs on arrival, through its ordinary slot logic.
use super::*;
use discovery::Window;

#[derive(Clone, Copy)]
pub(super) struct Demand {
    pub destination: PlaceId,
    pub window: Window,
    pub seats: usize,
}

pub(super) fn chairs(life: &LifeSim, destination: PlaceId) -> Option<usize> {
    let place = life.places.get(destination)?;
    let room = life
        .venues
        .get(life.venues.by_building(&place.building_id)?)?;
    if place.id != destination
        || place.kind != PlaceKind::Bar
        || place.building_id.is_empty()
        || room.building_id != place.building_id
        || room.kind != VenueKind::Cafe
        || room.counter.is_some()
    {
        return None;
    }
    Some(
        room.slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat)
            .count(),
    )
}

/// Count simultaneous guests at each start in the requested half-open
/// interval. Two parties that overlap opposite ends need not overlap each
/// other. The resident limit bounds the number of simultaneous bookings.
pub(super) fn fits(
    life: &LifeSim,
    request: Demand,
    others: impl Iterator<Item = Demand> + Clone,
) -> bool {
    let Some(capacity) = chairs(life, request.destination) else {
        return false;
    };
    let Window { start, end } = request.window;
    if request.seats == 0 || request.seats > capacity || start >= end {
        return false;
    }
    let same_room = others.filter(|d| d.destination == request.destination);
    std::iter::once(start)
        .chain(
            same_room
                .clone()
                .map(|d| d.window.start)
                .filter(|&s| start < s && s < end),
        )
        .all(|at| {
            same_room
                .clone()
                .filter(|d| d.window.start <= at && at < d.window.end)
                .map(|d| d.seats)
                .sum::<usize>()
                <= capacity - request.seats
        })
}

impl Gathering {
    pub(super) fn pending_seats(&self) -> impl Iterator<Item = Demand> + Clone + '_ {
        self.to_recheck.iter().flat_map(bookings::Plans::demands)
    }

    pub(super) fn reserved(&self) -> impl Iterator<Item = Demand> + Clone + '_ {
        self.calendar
            .iter()
            .filter_map(Meeting::demand)
            .chain(self.pending_seats())
    }

    pub(super) fn filter_windows(
        &self,
        life: &LifeSim,
        destination: PlaceId,
        op: &mut Opportunity,
    ) {
        let seats = op.members.len();
        op.windows.retain(|&window| {
            fits(
                life,
                Demand {
                    destination,
                    window,
                    seats,
                },
                self.reserved(),
            )
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attendance_tests::accepted;

    fn pair(start: u32, end: u32) -> Demand {
        Demand {
            destination: 0,
            window: Window { start, end },
            seats: 2,
        }
    }

    #[test]
    fn disjoint_parties_compete_only_for_the_same_chairs_at_the_same_time() {
        let (mut life, _, _) = accepted();
        let room_id = life.venues.by_building("cafe").unwrap();
        let room = life.venues.get_mut(room_id).unwrap();
        room.slots.truncate(3);
        let booked = pair(100, 200);
        for attempt in [
            pair(100, 200),
            pair(50, 101),
            pair(199, 300),
            pair(101, 199),
        ] {
            assert!(!fits(&life, attempt, [booked].into_iter()));
        }
        assert!(fits(&life, pair(50, 100), [booked].into_iter()));
        assert!(fits(&life, pair(200, 300), [booked].into_iter()));
        let room = life.venues.get_mut(room_id).unwrap();
        let mut chair = room.slots[0].clone();
        chair.id = room.slots.len() as SlotId;
        room.slots.push(chair);
        // Four places can cover two parties, but not three. The later
        // demand can overlap two bookings if those bookings never overlap.
        assert!(fits(
            &life,
            pair(150, 250),
            [booked, pair(200, 300)].into_iter()
        ));
        assert!(!fits(
            &life,
            pair(150, 250),
            [booked, pair(199, 300)].into_iter()
        ));
        assert!(!fits(&life, pair(100, 100), std::iter::empty()));
    }

    #[test]
    fn partial_windows_keep_later_choices_and_pending_restores_hold_the_same_places() {
        let (life, net, _) = accepted();
        let outings = life.outing_memory().unwrap();
        let mut discovery = discovery::Discovery::default();
        let mut found = Vec::new();
        for t in 0..=300 {
            found = discovery.observe(
                &life,
                &net,
                &outings.residents,
                9. + f64::from(t) / 3600.,
                f64::from(t),
                0,
            );
        }
        let mut op = found.pop().unwrap();
        let original = op.windows.clone();
        let booking = outings.gathering.reserved().next().unwrap();
        let expected: Vec<_> = original
            .iter()
            .copied()
            .filter(|w| w.start >= booking.window.end)
            .collect();
        assert!(!expected.is_empty() && expected.len() < original.len());
        outings.gathering.filter_windows(&life, 0, &mut op);
        assert_eq!(op.windows, expected);

        let mut restored = Gathering::default();
        restored.stage_plans(outings.gathering.save_plans(true).unwrap());
        op.windows = original.clone();
        restored.filter_windows(&life, 0, &mut op);
        assert_eq!(op.windows, expected);
        restored.stage_plans(None);
        op.windows = original.clone();
        restored.filter_windows(&life, 0, &mut op);
        assert_eq!(op.windows, original);
    }

    #[test]
    fn extending_a_visit_cannot_take_places_from_the_next_party() {
        let (life, _, _) = accepted();
        let next = pair(320, 500);
        assert!(fits(&life, pair(200, 320), [next].into_iter()));
        assert!(!fits(&life, pair(200, 380), [next].into_iter()));
        assert!(fits(&life, pair(200, 380), std::iter::empty()));
    }

    #[test]
    fn only_registered_lounge_chairs_count() {
        let (mut life, _, _) = accepted();
        assert!(!fits(
            &life,
            Demand {
                destination: 41,
                ..pair(100, 200)
            },
            std::iter::empty()
        ));
        let room_id = life.venues.by_building("cafe").unwrap();
        let room = life.venues.get_mut(room_id).unwrap();
        room.slots
            .iter_mut()
            .skip(1)
            .for_each(|s| s.kind = SmartSlotKind::OfficeDesk);
        assert!(!fits(&life, pair(100, 200), std::iter::empty()));
        life.venues.get_mut(room_id).unwrap().kind = VenueKind::Office;
        assert_eq!(chairs(&life, 0), None);
    }

    #[test]
    fn restored_bookings_cannot_double_book_a_lounge() {
        let (mut life, _, mut ids) = accepted();
        let gathering = &life.outing_memory().unwrap().gathering;
        let saved = gathering.save_plans(true).unwrap().unwrap();
        let mut json = serde_json::to_value(saved).unwrap();
        let mut second = json["agreed"][0].clone();
        let mut newcomer = life.citizens[0].clone();
        newcomer.id = ids.iter().max().unwrap() + 1;
        newcomer.walker_id = life.citizens.iter().map(|c| c.walker_id).max().unwrap() + 1;
        newcomer.profile.household_id = life
            .citizens
            .iter()
            .map(|c| c.profile.household_id)
            .max()
            .unwrap()
            + 1;
        let mut places = life.places.all().to_vec();
        let mut home = places[newcomer.home_place as usize].clone();
        home.id = places.len() as PlaceId;
        home.building_id = "another home".into();
        newcomer.home_place = home.id;
        places.push(home);
        life.places = Arc::new(PlaceIndex::from_places(places));
        json["contacted"]
            .as_array_mut()
            .unwrap()
            .push(json!(newcomer.id));
        ids.push(newcomer.id);
        let other = life.citizens.iter().find(|c| c.id == ids[1]).unwrap();
        second["members"] = json!([other.id, newcomer.id]);
        for (i, person) in [other, &newcomer].into_iter().enumerate() {
            second["travel"][i]["walker"] = json!(person.walker_id);
            second["travel"][i]["home"] = json!(person.home_place);
            second["travel"][i]["work"] = json!(person.work_place);
        }
        life.citizens.push(newcomer);
        json["agreed"].as_array_mut().unwrap().push(second);
        let restore = |value: Value| serde_json::from_value::<bookings::Plans>(value).unwrap();
        let overlap = restore(json.clone());
        assert!(
            overlap
                .validate(&life, &ids, 0, 9.)
                .unwrap_err()
                .to_string()
                .contains("capacity")
        );
        let second = &mut json["agreed"][1];
        for key in ["start", "end"] {
            second[key] = json!(second[key].as_u64().unwrap() + u64::from(discovery::STAY));
        }
        for leg in second["travel"].as_array_mut().unwrap() {
            leg["leave"] = json!(leg["leave"].as_u64().unwrap() + u64::from(discovery::STAY));
        }
        assert!(restore(json).validate(&life, &ids, 0, 9.).is_ok());
    }
}
