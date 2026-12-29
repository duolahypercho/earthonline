use super::*;

mod served;
use crate::{
    cafe::{Placing, tests::town_seed},
    network::{FootEndBuild, FootwayBuild, NetworkBuild},
};
use eo_data::places::PlaceIndex;
use std::sync::mpsc;

const HOUR: f64 = 11.5;
const TIME: f64 = 41400.;
const PLACES: [u32; 3] = [0, 42, 43];

pub(in crate::life::planner::outing) fn town() -> (LifeSim, Network) {
    town_with_staffed_menu(false)
}

pub(in crate::life::planner::outing) fn town_with_staffed_menu(staffed: bool) -> (LifeSim, Network) {
    let (mut net, mut life, first, _) = town_seed(9., 5);
    let mut places = life.places.all().to_vec();
    places[41].door.pos = [20., 16.];
    places[0].door.pos = [32., 16.];
    places[0].centroid = places[0].door.pos;
    let mut venues = vec![first];
    for (id, x) in [(42, 44.), (43, 56.)] {
        let mut place = places[0].clone();
        place.id = id;
        place.kind = PlaceKind::Restaurant;
        place.building_id = format!("lunch-{id}");
        place.door.pos = [x, 16.];
        place.centroid = place.door.pos;
        let fixture = crate::cafe::tests::record().layout(
            &place.building_id,
            "Lunch",
            &Placing {
                origin: [x, 0., 16.],
                into: [0., -1.],
                mirrored: false,
            },
        );
        venues.push(life.venues.register(fixture));
        places.push(place);
    }
    life.places = Arc::new(PlaceIndex::from_places(places));
    life.enable_cafe_life = true;
    for (venue, price) in venues.into_iter().zip([300, 450, 600]) {
        let room = life.venues.get(venue).unwrap();
        let chairs: Vec<_> = room
            .slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat)
            .map(|s| {
                let (sin, cos) = s.heading.sin_cos();
                (
                    s.id,
                    [
                        s.pos[0] + 0.42 * sin,
                        room.floor_y + 0.79,
                        s.pos[2] + 0.42 * cos,
                    ],
                )
            })
            .collect();
        if staffed && venue == first {
            life.register_staffed_table_service(venue, &chairs, price).unwrap();
            continue;
        }
        for (slot, plate) in chairs {
            life.register_table_meal(venue, slot, plate, price).unwrap();
        }
    }
    let c = &mut life.citizens[0];
    c.work_place = 41;
    c.cruise_speed = 1.;
    let block = |start_hour, place_id, place_kind| ScheduleBlock {
        start_hour,
        place_id,
        place_kind,
        is_cashier_shift: false,
        is_dog_walk: false,
    };
    c.schedule = vec![
        block(8., 41, PlaceKind::Workplace),
        block(12., 0, PlaceKind::Cafe),
        block(13., 41, PlaceKind::Workplace),
    ];
    c.active_block = 0;
    c.materialized = false;
    c.pos = [20., 16.];
    c.leg = CitizenLeg::InsidePortal {
        place_id: 41,
        place_kind: PlaceKind::Workplace,
        macro_dest: None,
        macro_progress: 0.,
    };
    let id = c.id;
    life.set_daily_residents(&[id]).unwrap();
    assert!(life.set_cafe_balance(id, 900));
    life.enable_planner(WorldMindConfig::with_endpoint(
        "http://127.0.0.1:17838/v1/chat/completions",
    ))
    .unwrap();
    life.set_outing_residents(&[id]).unwrap();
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
    (life, net)
}

fn outings(life: &LifeSim) -> &Outings {
    life.planner.as_ref().unwrap().outings.as_ref().unwrap()
}

pub(super) fn survey(life: &LifeSim, net: &Network) -> Survey {
    let offer = outings(life)
        .offer(life, net, &life.citizens[0], HOUR, TIME)
        .unwrap();
    Survey::new(life, net, 0, offer).unwrap()
}

pub(super) fn finish(mut survey: Survey, life: &LifeSim, net: &Network, rotation: usize) -> Option<Offer> {
    let c = &life.citizens[0];
    for _ in 0..64 {
        if survey.advance(life, net, c).is_ready() {
            return survey.finish(life, c, rotation);
        }
    }
    panic!("survey failed to finish its three short legs")
}

#[test]
fn anchors_include_both_door_links_and_each_leg_is_staged() {
    let (life, net) = town();
    let mut pending = survey(&life, &net);
    assert_eq!(pending.start, [20., 14.]);
    assert_eq!(pending.link_m, 2.);
    let c = &life.citizens[0];
    assert!(pending.advance(&life, &net, c).is_pending());
    assert_eq!(pending.current.as_ref().unwrap().links_m, 4.);
    assert!(pending.advance(&life, &net, c).is_pending());
    assert!(pending.checked.is_empty());
    let offer = finish(pending, &life, &net, 0).unwrap();
    let menu = offer.menu.as_ref().unwrap();
    assert_eq!(offer.usual, 0);
    assert_eq!(offer.options.len(), 3);
    for (i, option) in offer.options.iter().enumerate() {
        let k = PLACES.iter().position(|&id| id == option.place).unwrap();
        let meters = [16., 28., 40.][k];
        let (price, chairs) = life.posted_meal(option.place).unwrap();
        assert_eq!(option.meters, meters);
        assert_eq!(menu.details[i], (price, chairs, (meters * 2.) as u32));
    }
}

#[test]
fn unsupported_entrances_and_gaps_are_excluded_even_with_a_clear_door() {
    let (life, mut net) = town();
    let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
    map.pavement = Some(Arc::new(|[x, z]| !(x == 20. && (14.8..15.2).contains(&z))));
    assert!(link(&net, [20., 16.]).is_none());
    let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
    map.pavement = Some(Arc::new(|[x, z]| !(x == 32. && (14.8..15.2).contains(&z))));
    let offer = finish(survey(&life, &net), &life, &net, 0).unwrap();
    assert_eq!(offer.options.len(), 2);
    assert!(offer.options.iter().all(|opt| opt.place != 0));
    drop(offer);
    let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
    map.pavement = Some(Arc::new(|[x, _]| !(36. ..37.).contains(&x)));
    assert!(finish(survey(&life, &net), &life, &net, 0).is_none());
}

#[test]
fn neutral_labels_remap_the_reply_and_hidden_memory_leaves_no_trace() {
    let (mut life, net) = town();
    let id = life.citizens[0].id;
    let first = finish(survey(&life, &net), &life, &net, 0).unwrap();
    let second = finish(survey(&life, &net), &life, &net, 1).unwrap();
    for i in 0..3 {
        assert_eq!(second.options[i].place, first.options[(i + 1) % 3].place);
        assert_eq!(
            second.menu.as_ref().unwrap().details[i],
            first.menu.as_ref().unwrap().details[(i + 1) % 3]
        );
    }
    let chosen = second.options[1].place;
    let mut planner = life.planner.take().unwrap();
    let o = planner.outings.as_mut().unwrap();
    let c = &life.citizens[0];
    let hidden = second
        .menu
        .as_ref()
        .unwrap()
        .prompt(c, &o.residents[0], &second, 3, None);
    o.residents[0].visits.extend([
        Visit {
            day: 0,
            place: chosen,
        },
        Visit {
            day: 2,
            place: chosen,
        },
        Visit {
            day: 3,
            place: chosen,
        },
    ]);
    let menu = second.menu.as_ref().unwrap();
    assert_eq!(menu.prompt(c, &o.residents[0], &second, 3, None), hidden);
    let (prompt, data) = menu.prompt(c, &o.residents[0], &second, 3, Some(&[]));
    assert!(prompt.contains("2 recent visits, last 1 day(s) ago"));
    for (i, label) in LETTERS.iter().enumerate() {
        assert_eq!(data[i]["choice"], *label);
        assert_eq!(data[i]["place"], second.options[i].place);
        assert_eq!(hidden.1[i]["prior"], Value::Null);
        assert_eq!(hidden.1[i]["days_ago"], Value::Null);
    }
    assert_eq!(data[1]["prior"], 2);
    assert_eq!(data[1]["days_ago"], 1);
    assert!(!hidden.0.contains("visits"));
    assert!(!prompt.contains("explore"));
    let (tx, rx) = mpsc::channel();
    tx.send(ChoiceResult::Selected(1)).unwrap();
    o.pending = Some(Pending {
        _owner: Arc::new(()),
        reply: Mutex::new(rx),
        resident: 0,
        offer: second,
        sent: Instant::now(),
    });
    o.poll(&life, HOUR, TIME);
    assert_eq!(o.events.back().unwrap()["choice"], "B");
    assert_eq!(o.events.back().unwrap()["place"], chosen);
    life.planner = Some(planner);
    assert_eq!(life.outing_target(&net, 0, 1, 0, 12., 43200.), Some(chosen));
    assert_eq!(life.resident_balance_cents(id), Some(900));
    assert_eq!(life.citizens[0].schedule[1].place_id, 0);
}

#[test]
fn staffed_lunch_requires_a_current_priced_decision_and_live_service() {
    let (mut life, net) = town_with_staffed_menu(true);
    let id = life.citizens[0].id;
    let venue = life.fitted_cafe(0).unwrap().id;
    assert!(life.has_table_service(venue));
    assert!(!life.table_service_staffed(venue, 12.));
    assert_eq!(life.outing_target(&net, 0, 1, 0, 12., 43200.), None);
    assert!(!life.table_ordered(id, venue));
    let current=finish(survey(&life,&net),&life,&net,0).unwrap();
    assert!(current.options.iter().all(|item|item.place!=0),"offline staff must not issue a quote");
    for priced in [false, true] {
        // Take a real price quote before this room switches to requiring a
        // server. Keep the same map, menu marks and world for revalidation.
        let (mut life,net)=town();
        let mut offer = finish(survey(&life, &net), &life, &net, 0).unwrap();
        let v=life.fitted_cafe(0).unwrap();
        let venue=v.id;
        let marks=v.slots.iter().filter(|s|s.kind==SmartSlotKind::CafeSeat
            && crate::cafe_life::clear_of_service(v,s)).map(|s|s.id).collect();
        life.publish_tables(venue,marks,300);
        assert!(life.posted_meal(0).is_none());
        let selected = offer.options.iter().position(|p| p.place == 0).unwrap();
        assert_eq!(offer.menu.as_ref().unwrap().price(selected), Some(300));
        if !priced {
            offer.menu = None;
        }
        let outings = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        outings.residents[0].plan = Some((offer, selected));
        assert_eq!(life.outing_target(&net, 0, 1, 0, 12., 43200.), None);
        assert!(!life.table_ordered(id, venue));
        assert!(life.outing_memory().unwrap().residents[0].active.is_none());
        let events = life.take_outing_events();
        assert!(events.iter().any(|e| e["event"] == "outing_cancelled"
            && e["reason"] == "order_unavailable" && e["place"] == 0));
    }
    assert_eq!(life.resident_balance_cents(id), Some(900));
}

#[test]
fn a_full_lunch_room_at_departure_records_the_change_without_overwriting_the_usual_trip() {
    let (mut life, net) = town();
    let offer = finish(survey(&life, &net), &life, &net, 0).unwrap();
    let selected = offer.options.iter().position(|p| p.place != offer.usual).unwrap();
    let id = life.citizens[0].id;
    let goal = offer.options[selected].place;
    let usual = offer.usual;
    let v = life.venues.by_building(&life.places.get(goal).unwrap().building_id).unwrap();
    let room = life.venues.get_mut(v).unwrap();
    for s in &mut room.slots {
        if s.kind == SmartSlotKind::CafeSeat { s.occupant = id + 1; }
    }
    let outings = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    outings.residents[0].plan = Some((offer, selected));
    assert_eq!(life.outing_target(&net, 0, 1, usual, 12., 43200.), None);
    assert_eq!(life.outing_memory().unwrap().residents[0].active, Some((0,1,usual)));
    assert_eq!(life.outing_memory().unwrap().full_lunch(&life,&life.citizens[0],0),Some((goal,usual)));
    let events = life.take_outing_events();
    assert_eq!(events.iter().filter(|e| e["event"] == "outing_cancelled"
        && e["place"] == goal && e["reason"] == "no_free_seat"
        && e["fallback"] == usual && e["free_seats"] == 0).count(), 1);
    assert_eq!(life.resident_balance_cents(id), Some(900));
}

#[test]
fn menus_require_an_affordable_current_price_and_free_chairs_at_departure() {
    let (mut life, net) = town();
    let offer = finish(survey(&life, &net), &life, &net, 0).unwrap();
    let mut menu = offer.menu.unwrap();
    let i = offer.options.iter().position(|p| p.place == 0).unwrap();
    let id = life.citizens[0].id;
    assert!(menu.current(&life, &net, &life.citizens[0], 0, i));
    menu.details[i].0 -= 1;
    assert!(!menu.current(&life, &net, &life.citizens[0], 0, i));
    menu.details[i].0 += 1;
    assert!(life.set_cafe_balance(id, 299));
    assert!(!menu.current(&life, &net, &life.citizens[0], 0, i));
    assert!(finish(survey(&life, &net), &life, &net, 0).is_none());
    assert!(life.set_cafe_balance(id, 900));
    let venue = life.venues.by_building("cafe").unwrap();
    let room = life.venues.get_mut(venue).unwrap();
    for slot in &mut room.slots {
        if slot.kind == SmartSlotKind::CafeSeat {
            slot.occupant = id;
        }
    }
    assert!(!menu.current(&life, &net, &life.citizens[0], 0, i));
    let smaller = finish(survey(&life, &net), &life, &net, 0).unwrap();
    assert_eq!(smaller.options.len(), 2);
    assert!(smaller.options.iter().all(|p| p.place != 0));
}

#[test]
fn a_replaced_surface_or_expired_break_discards_the_inflight_survey() {
    let (mut life, mut net) = town();
    life.set_dining_choices(0).unwrap();
    let mut planner = life.planner.take().unwrap();
    let o = planner.outings.as_mut().unwrap();
    for action in 0..3 {
        o.dining.as_mut().unwrap().survey = Some(survey_from(o, &life, &net));
        assert!(o.survey_next(&life, &net, HOUR, TIME).is_none());
        assert!(o.dining.as_ref().unwrap().survey.is_some());
        match action {
            0 => net.walk_map = Some(Arc::new(WalkMap::default())),
            1 => net.walk_delivery = Arc::new(()),
            _ => {}
        }
        let (hour, time) = if action == 2 {
            (12., 43200.)
        } else {
            (HOUR, TIME)
        };
        assert!(o.survey_next(&life, &net, hour, time).is_none());
        assert!(o.dining.as_ref().unwrap().survey.is_none());
        if action == 0 {
            let (_, replacement) = town();
            net.walk_map = replacement.walk_map;
            Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places =
                Some(life.places.clone());
        }
    }
}

fn survey_from(o: &Outings, life: &LifeSim, net: &Network) -> Survey {
    let offer = o.offer(life, net, &life.citizens[0], HOUR, TIME).unwrap();
    Survey::new(life, net, 0, offer).unwrap()
}
