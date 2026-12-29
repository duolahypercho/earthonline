//! Exercise the normal work-to-lunch schedule edge with a real desk, a
//! supported footway, a scheduled counter and a locally delivered reply.
use super::*;
use crate::{interaction::fixture, output::HeldPropKind, vehicles::Fleet, venues::house_layout};

fn step(life: &mut LifeSim, net: &Network, time: f64) {
    life.step(
        net,
        &Fleet::default(),
        [26., 14.],
        time / 3600.,
        time,
        0.1,
        &[],
    );
}

fn plate(room: &crate::venues::Venue, chair: &crate::venues::SmartObjectSlot) -> [f64; 3] {
    let (sin, cos) = chair.heading.sin_cos();
    [
        chair.pos[0] + 0.42 * sin,
        room.floor_y + 0.79,
        chair.pos[2] + 0.42 * cos,
    ]
}

fn district() -> (LifeSim, Network, VenueId) {
    let (mut net, mut life, cafe, _) = town_seed(9., 5);
    life.citizens.truncate(2);
    life.enable_cafe_life = true;
    let mut places = life.places.all().to_vec();
    let layout = crate::cafe::tests::record().layout(
        "cafe",
        "Corner cafe",
        &Placing {
            origin: [32., 0., 16.],
            into: [0., -1.],
            mirrored: false,
        },
    );
    let [x, _, z] = layout.door_center;
    places[0].door.pos = [x, z];
    places[0].centroid = [x, z];
    assert_eq!(life.venues.register(layout), cafe);
    let mut office = house_layout(
        "office",
        "Studio",
        places[41].door.pos,
        places[41].door.normal,
        0.,
    );
    office.kind = VenueKind::Office;
    office.slots.retain(|s| s.kind == SmartSlotKind::OfficeDesk);
    let office = life.venues.register(office);

    let mut alternative = places[0].clone();
    alternative.id = 42;
    alternative.kind = PlaceKind::Restaurant;
    alternative.building_id = "second-lunch".into();
    alternative.door.pos = [44., 16.];
    alternative.centroid = alternative.door.pos;
    let mut restaurant = house_layout(
        &alternative.building_id,
        "Lunch",
        alternative.door.pos,
        alternative.door.normal,
        0.,
    );
    restaurant.kind = VenueKind::Cafe;
    restaurant
        .slots
        .retain(|s| s.kind == SmartSlotKind::CafeSeat);
    let restaurant = life.venues.register(restaurant);
    places.push(alternative);
    life.places = Arc::new(PlaceIndex::from_places(places));

    let room = life.venues.get(restaurant).unwrap();
    let mark = plate(room, &room.slots[0]);
    life.register_table_service(restaurant, &[(0, mark)], 450)
        .unwrap();
    let room = life.venues.get(cafe).unwrap();
    let settings: Vec<_> = room
        .slots
        .iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat && s.group != u16::MAX)
        .map(|s| (s.id, plate(room, s)))
        .collect();
    assert!(
        life.register_staffed_table_service(cafe, &settings, 300)
            .unwrap()
            > 0
    );
    assert!(life.require_scheduled_cafe_staff(0));

    let mut map = WalkMap::default();
    map.places = Some(life.places.clone());
    map.sidewalk = Some(Arc::new(|_| true));
    map.pavement = Some(Arc::new(|_| true));
    map.elevation = Some(Arc::new(|_| 0.));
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
            points: vec![[0., 14.], [70., 14.]],
            highway: "residential".into(),
            segment: "street".into(),
            road_side: 1,
            node_keys: Some(["a".into(), "b".into()]),
            normal: [0., 1.],
            cross_index: [None; 2],
            original_arc_start: None,
            ends: [end.clone(), end],
            tile: None,
        }],
        ..Default::default()
    });

    let block = |start_hour, place_id, place_kind| ScheduleBlock {
        start_hour,
        place_id,
        place_kind,
        is_cashier_shift: false,
        is_dog_walk: false,
    };
    for c in &mut life.citizens {
        c.materialized = true;
        c.profile.age_group = AgeGroup::Adult;
        c.profile.is_unhoused = false;
        c.held_prop = HeldPropKind::None;
        c.active_block = 0;
        c.cruise_speed = 1.2;
        c.speed = 0.;
    }
    let diner = &mut life.citizens[0];
    diner.work_place = 41;
    diner.schedule = vec![
        block(8., 41, PlaceKind::Workplace),
        block(12., 0, PlaceKind::Cafe),
        block(13., 41, PlaceKind::Workplace),
    ];
    let id = diner.id;
    let desk = &mut life.venues.get_mut(office).unwrap().slots[0];
    desk.occupant = id;
    diner.pos = [desk.pos[0], desk.pos[2]];
    diner.y = desk.pos[1];
    diner.yaw = desk.heading;
    diner.leg = CitizenLeg::InVenue {
        venue_id: office,
        place_id: 41,
        stage: VenueStage::LeisureSeat,
        nav_path: vec![desk.pos],
        nav_idx: 1,
        slot_id: Some(desk.id),
        dwell_s: 1.,
        shelves_left: 0,
        checkout_lane: None,
    };
    let worker = &mut life.citizens[1];
    worker.work_place = 0;
    worker.schedule = vec![
        ScheduleBlock {
            is_cashier_shift: true,
            ..block(8., 0, PlaceKind::Cafe)
        },
        block(16., worker.home_place, PlaceKind::Home),
    ];
    let entrance = life.venues.get(cafe).unwrap().entrance_inside;
    worker.pos = [entrance[0], entrance[2]];
    worker.y = entrance[1];
    worker.leg = CitizenLeg::InVenue {
        venue_id: cafe,
        place_id: 0,
        stage: VenueStage::CafeEnter,
        nav_path: vec![entrance],
        nav_idx: 1,
        slot_id: None,
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    life.set_daily_residents(&[id]).unwrap();
    assert!(life.set_cafe_balance(id, 900));
    life.enable_planner(WorldMindConfig::with_endpoint(
        "http://127.0.0.1:17838/v1/chat/completions",
    ))
    .unwrap();
    life.set_outing_residents(&[id]).unwrap();
    life.set_dining_choices(0).unwrap();
    // The local receiver below exercises reply validation without a model.
    life.planner_limits(0, 30.);
    for tick in 0..=300 {
        step(&mut life, &net, TIME - 30. + f64::from(tick) * 0.1);
    }
    assert!(at_work(&life, &life.citizens[0]));
    assert!(
        life.table_service_staffed(cafe, HOUR),
        "worker: {:?}",
        life.citizens[1].leg
    );
    (life, net, cafe)
}

#[test]
fn priced_reply_at_an_occupied_desk_becomes_one_paid_table_order_on_the_regular_trip() {
    let (mut life, net, cafe) = district();
    let id = life.citizens[0].id;
    let schedule = life.citizens[0].schedule.clone();
    let offer = finish(survey(&life, &net), &life, &net, 0).unwrap();
    let selected = offer
        .options
        .iter()
        .position(|item| item.place == 0)
        .unwrap();
    assert_eq!(offer.menu.as_ref().unwrap().price(selected), Some(300));
    let (tx, rx) = mpsc::channel();
    tx.send(ChoiceResult::Selected(selected)).unwrap();
    let mut planner = life.planner.take().unwrap();
    let planning = planner.outings.as_mut().unwrap();
    planning.pending = Some(Pending {
        _owner: Arc::new(()),
        reply: Mutex::new(rx),
        resident: 0,
        offer,
        sent: Instant::now(),
    });
    planning.poll(&life, HOUR, TIME);
    assert_eq!(planning.events.back().unwrap()["place"], 0);
    life.planner = Some(planner);
    assert!(!life.food_guest(id));
    assert_eq!(life.resident_balance_cents(id), Some(900));

    // No direct ticket, forced arrival or manual change to the work block.
    step(&mut life, &net, 43200.);
    assert_eq!(life.citizens[0].active_block, 1);
    assert!(life.table_ordered(id, cafe));
    assert_eq!(outings(&life).residents[0].active, Some((0, 1, 0)));
    let mut street = false;
    let mut entered = false;
    let mut sat = false;
    let mut serving = None;
    for tick in 1..=1200 {
        step(&mut life, &net, 43200. + f64::from(tick) * 0.1);
        let diner = &life.citizens[0];
        assert!(
            life.table_ordered(id, cafe),
            "ticket lost at {:?}",
            diner.leg
        );
        assert!(!life.cafe_active(id));
        assert_ne!(diner.held_prop, HeldPropKind::CoffeeCup);
        assert!(
            life.venues
                .get(cafe)
                .unwrap()
                .checkout_slot_for(id)
                .is_none()
        );
        street |= matches!(
            diner.leg,
            CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(0),
                route: Some(_),
                ..
            }
        );
        entered |= matches!(diner.leg, CitizenLeg::InVenue {
            venue_id, stage: VenueStage::LeisureSeat, ..
        } if venue_id == cafe);
        sat |= matches!(diner.leg, CitizenLeg::InVenue {
            venue_id, stage: VenueStage::CafeSitDown, ..
        } if venue_id == cafe);
        let Some(meal) = life.table_meal(id) else {
            assert!(serving.is_none());
            assert_eq!(life.resident_balance_cents(id), Some(900));
            continue;
        };
        assert!(street && entered && sat && meal.paid && meal.served && !meal.unavailable);
        let CitizenLeg::InVenue {
            venue_id,
            stage: VenueStage::CafeSeated,
            slot_id: Some(slot),
            ..
        } = diner.leg
        else {
            panic!("paid without an occupied seat")
        };
        assert_eq!(venue_id, cafe);
        assert_eq!(
            life.interactions.get(fixture(cafe, slot)).unwrap().occupant,
            Some(id)
        );
        assert_eq!(life.resident_balance_cents(id), Some(600));
        assert_eq!(*serving.get_or_insert(meal.object), meal.object);
        if meal.mouthfuls > 0 {
            assert_eq!(life.citizens[0].schedule, schedule);
            assert_eq!(life.cafe_diagnostics().payments, 0);
            assert!(
                life.take_outing_events()
                    .iter()
                    .any(|e| e["event"] == "outing_arrival"
                        && e["place"] == 0
                        && e["citizen"] == id)
            );
            return;
        }
    }
    panic!(
        "no paid bite after 120 s: {:?} / {:?}",
        life.citizens[0].leg,
        life.table_meal(id)
    );
}
