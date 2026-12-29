//! One loaded street entrance can support a social departure from an
//! ordinary home portal. This never asserts that a bed or a kitchen exists.
use super::*;
use crate::life::residence::ResidenceAdmission;

fn address<'a>(
    life: &'a LifeSim,
    c: &Citizen,
) -> Option<&'a crate::life::residence::LoadedResidence> {
    let p = life.places.get(c.home_place)?;
    if p.kind != PlaceKind::Home
        || life.venues.by_building(&p.building_id).is_some()
        || life.residence_admission(c, c.home_place) != ResidenceAdmission::Owner
    {
        return None;
    }
    life.residence_receipt(c.home_place)
}

pub(super) fn settled(life: &LifeSim, c: &Citizen) -> bool {
    if !c.materialized
        || !matches!(c.leg,CitizenLeg::InsidePortal{
        place_id,place_kind:PlaceKind::Home,macro_dest:None,..} if place_id==c.home_place)
        || !matches!(c.schedule.get(c.active_block),Some(block) if
            block.place_kind==PlaceKind::Home && block.place_id==c.home_place
            && !block.is_dog_walk && !block.is_cashier_shift)
        || !(c.speed.abs() <= 0.08)
        || life.resident_interrupted(c.id)
        || life.is_boarding(c.id)
    {
        return false;
    }
    let Some(entry) = address(life, c) else {
        return false;
    };
    // Use the exact same origin as the ordinary door departure controller.
    let Some(p) = life.places.get(c.home_place) else {
        return false;
    };
    distance(c.pos, p.door.pos) <= 0.30 && distance(c.pos, entry.door) <= 0.30
}

fn link(net: &Network, contact: [f64; 2], floor: f64) -> Option<([f64; 2], f64)> {
    let map = net.walk_map.as_ref()?;
    let y = map.elevation.as_ref()?(contact);
    if !y.is_finite() || !floor.is_finite() || (floor - y).abs() > 0.12 {
        return None;
    }
    let point = sidewalk::anchor(net, contact, 5.)?;
    (map.entrance_link(contact, point) && map.entrance_link(point, contact))
        .then(|| (point, distance(contact, point)))
}

/// Real doors are rarely exactly on footway centre lines. Both connectors
/// and both graph directions must be clear. Include the connectors in the
/// walking-time allowance, even if the resident returns a different way.
pub(super) fn round_trip(
    life: &LifeSim,
    net: &Network,
    c: &Citizen,
    destination: PlaceId,
) -> Option<f64> {
    let entry = address(life, c)?;
    let p = life.places.get(c.home_place)?;
    let map = net.walk_map.as_ref()?;
    if !map
        .places
        .as_ref()
        .is_some_and(|catalog| Arc::ptr_eq(catalog, &life.places))
    {
        return None;
    }
    let door = map.exterior_threshold(p.door.pos, p.door.normal)?;
    if !map.entrance_link(door, entry.outside) || !map.entrance_link(entry.outside, door) {
        return None;
    }
    let (a, home_length) = link(net, door, entry.floor_y)?;
    if matches!(c.leg,CitizenLeg::InsidePortal {place_id,..} if place_id==c.home_place)
        && c.pos != p.door.pos
        && (!map.entrance_link(door, c.pos) || !map.entrance_link(c.pos, a))
    {
        return None;
    }
    let room = life.exact_resident_lounge(destination)?;
    let [x, _, z] = room.entrance_outside;
    let (b, other_length) = link(net, [x, z], room.floor_y)?;
    let connectors = home_length + other_length;
    let out = sidewalk::bounded(net, a, b, 500. - connectors)?;
    let back = sidewalk::bounded(net, b, a, 500. - connectors)?;
    Some(out.meters.max(back.meters) + connectors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::residence::LoadedResidence;
    use crate::venues::house_layout;

    fn block() -> (LifeSim, Network, Vec<u32>) {
        let (mut life, mut net, _) = super::super::tests::district();
        life.venues = VenueRegistry::new();
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Bar;
        places[0].open_hours = [16., 23.];
        places[0].door.normal = [0., 1.];
        let mut bar = house_layout(
            &places[0].building_id,
            "Lounge",
            places[0].door.pos,
            [0., 1.],
            0.,
        );
        bar.kind = VenueKind::Cafe;
        bar.slots[2].kind = SmartSlotKind::CafeSeat;
        life.venues.register(bar);
        for c in &mut life.citizens {
            let home = &mut places[c.home_place as usize];
            home.door.normal = [0., 1.];
            home.residential_units = 1;
            c.active_block = c.schedule.len() - 1;
            c.leg = CitizenLeg::InsidePortal {
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                macro_dest: None,
                macro_progress: 0.,
            };
            c.pos = home.door.pos;
            c.profile.is_unhoused = false;
            c.speed = 0.;
            c.held_prop = HeldPropKind::None;
        }
        life.places = Arc::new(PlaceIndex::from_places(places));
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
        let ids = life.citizens.iter().map(|c| c.id).collect::<Vec<_>>();
        life.enable_behavior = true;
        life.enable_cafe_life = true;
        life.set_daily_residents(&ids).unwrap();
        for i in 0..2 {
            let p = life.places.get(life.citizens[i].home_place).unwrap();
            let entry = LoadedResidence {
                building_id: p.building_id.clone(),
                units: 1,
                door: p.door.pos,
                outside: [p.door.pos[0], 0.6],
                normal: p.door.normal,
                floor_y: 0.,
                level: 0,
                revision: 1,
            };
            life.register_residence(entry, &ids).unwrap();
        }
        (life, net, ids)
    }

    #[test]
    fn resident_portal_requires_the_actual_enrolled_owner_and_no_fitted_override() {
        let (mut life, net, _) = block();
        for i in 0..2 {
            let c = &life.citizens[i];
            assert!(super::super::settled(&life, c));
            assert!(super::super::walk(&life, &net, c, 0).unwrap() >= 51 + 20 * i as u32);
        }
        assert!(!super::super::settled(&life, &life.citizens[2]));
        let home = life.citizens[0].home_place;
        assert!(life.unload_residence(home, 1));
        assert!(!super::super::settled(&life, &life.citizens[0]));
        assert!(super::super::walk(&life, &net, &life.citizens[0], 0).is_none());
        let c = &life.citizens[1];
        let p = life.places.get(c.home_place).unwrap();
        life.venues.register(house_layout(
            &p.building_id,
            &p.name,
            p.door.pos,
            [0., 1.],
            0.,
        ));
        assert!(
            !super::super::settled(&life, &life.citizens[1]),
            "a real interior still requires a bed"
        );
    }

    #[test]
    fn resident_portal_walks_to_a_claimed_lounge_chair_and_back_to_the_same_house() {
        let (mut life, net, ids) = block();
        let id = ids[0];
        let home = life.citizens[0].home_place;
        let walker = life.citizens[0].walker_id;
        let bar = life.exact_resident_lounge(0).unwrap().id;
        life.interactions.sync_venue(life.venues.get(bar).unwrap());
        let start = life.citizens[0].pos;
        assert!(super::super::settled(&life, &life.citizens[0]));
        let mut time = 19. * 3600.;
        let dt = 1. / 60.;
        let mut distance_walked = 0.;
        let mut seat = None;
        let mut ended = false;
        let fleet = crate::life::Fleet::default();
        life.last_time = time;
        life.walk_searches_left = 2;
        life.begin_trip_to(
            &net,
            0,
            0,
            PlaceKind::Bar,
            life.places.get(0).unwrap().door.pos,
        );
        for tick in 1..=9000 {
            let before = life.citizens[0].pos;
            time += dt;
            life.last_time = time;
            life.walk_searches_left = 2;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, time, dt);
            life.sync_interactions(dt);
            let c = &life.citizens[0];
            assert_eq!((c.id, c.walker_id, c.home_place), (id, walker, home));
            let delta = distance(c.pos, before);
            assert!(
                delta <= 0.045,
                "unwalked step {delta} at {tick}: {:?} -> {:?}, {:?}",
                before,
                c.pos,
                c.leg
            );
            distance_walked += delta;
            if seat.is_none()
                && let CitizenLeg::InVenue {
                    venue_id,
                    place_id: 0,
                    slot_id: Some(slot),
                    ..
                } = c.leg
                && life
                    .interaction_pose(c, [0.; 2])
                    .is_some_and(|p| p.seat.is_some_and(|s| s.weight > 0.99))
            {
                assert_eq!(venue_id, bar);
                assert_eq!(
                    life.venues.get(bar).unwrap().slots[slot as usize].occupant,
                    id
                );
                seat = Some(slot);
                let goal = life.places.get(home).unwrap().door.pos;
                life.begin_trip_to(&net, 0, home, PlaceKind::Home, goal);
            } else if seat.is_some() && super::super::settled(&life, c) {
                ended = true;
                break;
            }
        }
        assert!(
            ended,
            "failed to return after seat {seat:?}, {:?} at {:?}",
            life.citizens[0].leg, life.citizens[0].pos
        );
        assert!(distance_walked >= 39.4 && distance(start, life.citizens[0].pos) <= 0.30);
        assert!(life.venues.get(bar).unwrap().slots[seat.unwrap() as usize].is_free());
    }

    #[test]
    fn resident_portal_refuses_a_stale_body_a_broken_return_or_a_drop() {
        let (mut life, mut net, _) = block();
        life.citizens[0].pos[0] += 0.32;
        assert!(!super::super::settled(&life, &life.citizens[0]));
        life.citizens[0].pos[0] -= 0.32;
        let c = &life.citizens[0];
        let check = |net: &Network| super::super::walk(&life, net, c, 0);
        assert!(check(&net).is_some());
        Arc::get_mut(net.walk_map.as_mut().unwrap())
            .unwrap()
            .elevation = Some(Arc::new(|_| 0.96));
        assert!(check(&net).is_none());
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.elevation = Some(Arc::new(|_| 0.));
        map.sidewalk = Some(Arc::new(|[x, z]| x < 19.8 || !(0.84..0.97).contains(&z)));
        assert!(
            check(&net).is_none(),
            "unmeasured connector from the landing to the footway"
        );
    }
}
