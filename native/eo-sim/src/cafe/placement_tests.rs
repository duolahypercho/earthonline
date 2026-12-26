//! Real buildings can have several independent doors and tenants. Exercise
//! them through the same registered venue, trips and fixed-step arrivals as play.
use super::{
    tests::{record, town_seed},
    *,
};
use crate::vehicles::Fleet;
use std::sync::Arc;

fn mixed_block(life: &mut LifeSim) -> [u32; 4] {
    let mut place = life.places.get(0).unwrap().clone();
    place.building_id = "mixed-use".into();
    let index = Arc::make_mut(&mut life.places);
    [
        (PlaceKind::Restaurant, 64.0),
        (PlaceKind::Cafe, 77.0),
        (PlaceKind::Home, 70.0),
        (PlaceKind::Cafe, 85.0),
    ]
    .map(|(kind, x)| {
        place.kind = kind;
        place.door.pos = [x, 1.0];
        index.push_place(place.clone())
    })
}

fn fit(life: &mut LifeSim) -> VenueId {
    let shop = record();
    let at = Placing {
        origin: [87.0 - shop.door[0], 1.5, shop.door[1]],
        into: [0.0, -1.0],
        mirrored: false,
    };
    life.venues
        .register(shop.layout("mixed-use", "West cafe", &at))
}

fn guest(life: &mut LifeSim, place: u32) -> usize {
    let idx = life
        .citizens
        .iter()
        .position(|c| c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused)
        .unwrap();
    let destination = life.places.get(place).unwrap();
    let c = &mut life.citizens[idx];
    c.schedule = vec![ScheduleBlock {
        start_hour: 0.0,
        place_id: place,
        place_kind: destination.kind,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];
    c.active_block = 0;
    c.pos = [destination.door.pos[0], 3.0];
    c.materialized = true;
    idx
}

fn tick(life: &mut LifeSim, net: &Network, n: usize) {
    let t = n as f64 * 0.1;
    life.step(
        net,
        &Fleet::default(),
        [85.0, 0.0],
        9.0 + t / 3600.0,
        t,
        0.1,
        &[],
    );
}

#[test]
fn record_and_street_identifiers_open_the_same_tenant_door() {
    let (net, mut life, _, _) = town_seed(9.0, 5);
    life.enable_cafe_life = true;
    let places = mixed_block(&mut life);
    let record_id = "sf-building-mixed-use";
    let shop = record();
    let at = Placing {
        origin: [87.0 - shop.door[0], 1.5, shop.door[1]],
        into: [0.0, -1.0],
        mirrored: false,
    };
    // The shop retains its authored record ID. Its tenants come from the
    // street index with unqualified building IDs.
    let vid = life
        .venues
        .register(shop.layout(record_id, "West cafe", &at));
    let place = places[3];
    let idx = guest(&mut life, place);
    let id = life.citizens[idx].id;
    assert_eq!(life.venues.get(vid).unwrap().building_id, record_id);
    assert_eq!(
        decision::cafe_place(&life.places, life.venues.get(vid).unwrap()),
        Some(place)
    );
    assert!(life.dispatch_citizen_to(&net, id, place));
    for n in 0..150 {
        tick(&mut life, &net, n);
        match life.citizens[idx].leg {
            CitizenLeg::InVenue {
                venue_id, place_id, ..
            } => {
                assert_eq!((venue_id, place_id), (vid, place));
                assert!(life.cafe_active(id));
                break;
            }
            CitizenLeg::EnterBuilding { .. } => panic!("fitted tenant entered a generic portal"),
            _ if n == 149 => panic!("never reached the shop"),
            _ => {}
        }
    }
    assert!(life.fitted_cafe(places[1]).is_none());
    assert_eq!(life.venues.by_building("mixed-use"), Some(vid));
    assert_eq!(life.venues.by_building(record_id), Some(vid));
    let count = life.venues.len();
    assert_eq!(fit(&mut life), vid);
    assert_eq!(life.venues.len(), count);
    assert_eq!(life.venues.by_building(record_id), Some(vid));
}

#[test]
fn mixed_use_arrivals_respect_each_tenants_door() {
    for tenant in 0..4 {
        let (net, mut life, _, _) = town_seed(9.0, 5);
        life.enable_cafe_life = true;
        let places = mixed_block(&mut life);
        let vid = fit(&mut life);
        let place = places[tenant];
        let idx = guest(&mut life, place);
        let id = life.citizens[idx].id;
        let v = life.venues.get(vid).unwrap();
        let fitted = [v.door_center[0], v.door_center[2]];
        assert!(life.dispatch_citizen_to(&net, id, place));
        let CitizenLeg::Walking { goal, .. } = life.citizens[idx].leg else {
            panic!("no walk")
        };
        let expected = if tenant == 3 {
            fitted
        } else {
            life.places.get(place).unwrap().door.pos
        };
        assert_eq!(goal, expected);
        for n in 0..150 {
            tick(&mut life, &net, n);
            match life.citizens[idx].leg {
                CitizenLeg::InVenue {
                    venue_id, place_id, ..
                } => {
                    assert_eq!(tenant, 3, "another tenant was routed into the cafe");
                    assert_eq!((venue_id, place_id), (vid, place));
                    assert!(life.cafe_active(id));
                    break;
                }
                CitizenLeg::EnterBuilding { place_id, .. } => {
                    assert_ne!(tenant, 3, "the fitted cafe used an ordinary portal");
                    assert_eq!(place_id, place);
                    assert!(!life.cafe_active(id));
                    break;
                }
                _ if n == 149 => panic!("resident never reached tenant {tenant}"),
                _ => {}
            }
        }
    }
}

#[test]
fn mixed_use_late_fit_retargets_an_existing_trip_before_entry() {
    let (net, mut life, _, _) = town_seed(9.0, 5);
    life.enable_cafe_life = true;
    let place = mixed_block(&mut life)[3];
    let idx = guest(&mut life, place);
    let id = life.citizens[idx].id;
    let old = life.places.get(place).unwrap().door.pos;
    life.citizens[idx].pos = old;
    assert!(life.dispatch_citizen_to(&net, id, place));
    let vid = fit(&mut life);
    let v = life.venues.get(vid).unwrap();
    let fitted = [v.door_center[0], v.door_center[2]];
    // Simulate the old survey point on a neighboring storefront.
    // Registration can arrive while the resident is already at that point.
    assert!(geom::hypot(old[0] - fitted[0], old[1] - fitted[1]) > 1.25);
    tick(&mut life, &net, 0);
    let CitizenLeg::Walking { goal, .. } = life.citizens[idx].leg else {
        panic!("entered from the wrong doorway")
    };
    assert_eq!(goal, fitted);
    assert_eq!(life.cafe_decision(id).unwrap().venue, vid);
    assert_eq!(life.citizens[idx].pos, old);
}

/// The street's walk line is a few metres from a recessed shopfront.
/// The actual approach mark sits outside the door, across the sidewalk.
fn approach_scene(obstruction: bool, late_leaf: bool) -> (Network, LifeSim, VenueId, usize) {
    use crate::interaction::DoorLeaf;
    use crate::network::{FootEndBuild, FootwayBuild, NetworkBuild};

    let (mut net, mut life, _, _) = town_seed(9.0, 5);
    life.enable_cafe_life = true;
    life.enable_behavior = true;
    life.citizens.truncate(1);
    let place = mixed_block(&mut life)[3];
    let vid = fit(&mut life);
    let idx = guest(&mut life, place);
    let v = life.venues.get(vid).unwrap();
    let [x, y, z] = v.door_center;
    let [nx, nz] = v.door_normal;
    let latch = [x + 0.35 * nz, y + 1.0, z - 0.35 * nx];
    let leaf = DoorLeaf {
        latch,
        closed_latch: latch,
        normal: [nx, 0.0, nz],
        clearance: 1.0,
        blocked: false,
        locked: false,
        pulls_out: false,
    };
    if !late_leaf {
        life.interactions.present_door(vid, Some(leaf));
    }
    let walk_z = z + 4.6;
    let end = FootEndBuild {
        kerb_trim: 0.0,
        crossing_arc: 0.0,
        no_crossing: true,
        zebra_only: false,
    };
    let mut walls = vec![[[x - 4.0, z], [x + 4.0, z]]];
    if obstruction {
        walls.push([[x - 4.0, z + 2.4], [x + 4.0, z + 2.4]]);
    }
    let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
    map.blocked = Some(Arc::new(move |p| p[1] < z || obstruction && p[1] < z + 2.4));
    map.pavement = Some(Arc::new(move |p| p[1] < walk_z + 1.6));
    net.add(NetworkBuild {
        footways: vec![FootwayBuild {
            points: vec![[x - 10.0, walk_z], [x + 10.0, walk_z]],
            highway: "residential".into(),
            segment: "block".into(),
            road_side: 1,
            node_keys: Some(["west".into(), "east".into()]),
            normal: [0.0, -1.0],
            cross_index: [None; 2],
            original_arc_start: None,
            ends: [end.clone(), end],
            tile: None,
        }],
        occluders: walls,
        ..Default::default()
    });
    let c = &mut life.citizens[idx];
    c.pos = [x - 3.0, walk_z];
    let cid = c.id;
    assert!(life.dispatch_citizen_to(&net, cid, place));
    let CitizenLeg::Walking {
        goal, ref route, ..
    } = life.citizens[idx].leg
    else {
        panic!("no pedestrian trip")
    };
    assert!(route.is_some());
    assert_eq!(goal, if late_leaf { [x, z] } else { [x, z + 1.2] });
    if late_leaf {
        life.interactions.present_door(vid, Some(leaf));
    }
    (net, life, vid, idx)
}

#[test]
fn fitted_approach_leaves_the_walk_line_to_reach_a_real_door() {
    for late_leaf in [false, true] {
        let (net, mut life, vid, idx) = approach_scene(false, late_leaf);
        let mut prev = life.citizens[idx].pos;
        let mut crossed_sidewalk = false;
        for n in 0..160 {
            tick(&mut life, &net, n);
            let c = &life.citizens[idx];
            let step = (c.pos[0] - prev[0]).hypot(c.pos[1] - prev[1]);
            assert!(step < 0.4, "jumped {step:.2} m on frame {n}");
            prev = c.pos;
            if let CitizenLeg::InVenue { venue_id, .. } = c.leg {
                assert_eq!(venue_id, vid);
                assert!(crossed_sidewalk);
                assert!(life.cafe_active(c.id));
                break;
            }
            assert!(c.pos[1] >= 0.0 && c.pos[1] < 6.2);
            crossed_sidewalk |= c.pos[1] < 3.0;
        }
        assert!(
            matches!(life.citizens[idx].leg, CitizenLeg::InVenue { venue_id, .. } if venue_id == vid),
            "resident never reached the fitted entrance, last position {prev:?}"
        );
    }
}

#[test]
fn a_late_fit_replans_before_the_obstructed_survey_point() {
    let (mut net, mut life, vid, idx) = approach_scene(false, false);
    let v = life.venues.get(vid).unwrap();
    let mark = [v.entrance_outside[0], v.entrance_outside[2]];
    let place = life.citizens[idx].schedule[0].place_id;
    let old = life.places.get(place).unwrap().door.pos;
    let CitizenLeg::Walking { goal, .. } = &mut life.citizens[idx].leg else { unreachable!() };
    *goal = old;
    // A wall covers the old survey point on an adjacent storefront but
    // leaves the real shop entrance reachable from the same walk line.
    let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
    map.blocked = Some(Arc::new(move |p| p[1] < 0.0 || p[0] < old[0] + 0.5 && p[1] < 2.4));
    let mut prev = life.citizens[idx].pos;
    for n in 0..160 {
        tick(&mut life, &net, n);
        let c = &life.citizens[idx];
        assert!(geom::hypot(c.pos[0] - prev[0], c.pos[1] - prev[1]) < 0.4);
        prev = c.pos;
        if let CitizenLeg::InVenue { venue_id, .. } = c.leg {
            assert_eq!(venue_id, vid);
            assert!(life.cafe_active(c.id));
            return;
        }
        assert!(!net.walk_map.as_ref().unwrap().blocked.as_ref().unwrap()(c.pos));
        let CitizenLeg::Walking { goal, .. } = c.leg else { panic!("lost the trip") };
        assert_eq!(goal, mark);
    }
    panic!("the resident never reached the fitted entrance");
}

#[test]
fn obstructed_final_approach_releases_the_visit_and_resumes_the_previous_trip() {
    for detour in [false, true] {
        let (net, mut life, vid, idx) = approach_scene(true, false);
        let id = life.citizens[idx].id;
        let back = if detour { 41 } else { life.citizens[idx].home_place };
        if detour {
            let p = life.places.get(back).unwrap();
            life.after_exit.insert(id, (back, p.kind, p.door.pos));
        }
        let mut patience = None;
        for n in 0..2_000 {
            tick(&mut life, &net, n);
            let c = &life.citizens[idx];
            assert!(c.pos[1] >= 2.4);
            if life.cafe_active(id) {
                patience = Some(life.cafe_decision(id).unwrap().patience_s);
                continue;
            }
            let Some(wait) = patience else { continue };
            assert!(n as f64 * 0.1 >= wait);
            assert!(matches!(c.leg, CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(place), .. } if place == back));
            assert!(!life.after_exit.contains_key(&id));
            assert!(life.venues.get(vid).unwrap().slots.iter().all(|s| s.occupant != id));
            assert_eq!(life.cafe_diagnostics().payments, 0);
            break;
        }
        assert_eq!(life.cafe_diagnostics().changed_minds, 1);
    }
}

#[test]
fn fitted_approach_cannot_pass_through_an_intervening_wall() {
    let (net, mut life, _, idx) = approach_scene(true, false);
    for n in 0..160 {
        tick(&mut life, &net, n);
        let c = &life.citizens[idx];
        assert!(matches!(c.leg, CitizenLeg::Walking { .. }));
        assert!(c.pos[1] >= 2.4 && c.pos[1] < 6.2);
    }
}

/// Manual edits shift the local day, not the elapsed simulation clock. A room
/// can be opened after a clock scrub without repopulating the district.
#[test]
fn explicit_resident_hour_controls_opening_and_preserves_clock_progress() {
    let (net, mut life, vid, _) = town_seed(9.0, 5);
    let population = life.citizens.len();
    life.enable_cafe_life = true;
    life.set_resident_hour(20.0, 0.0);
    tick(&mut life, &net, 0);
    assert_eq!(
        life.venues.get(vid).unwrap().counter.as_ref().unwrap().day,
        Day::Shut
    );
    assert_eq!(life.citizens.len(), population);
    life.set_resident_hour(9.0, 0.1);
    tick(&mut life, &net, 1);
    assert_eq!(
        life.venues.get(vid).unwrap().counter.as_ref().unwrap().day,
        Day::Open
    );
    assert_eq!(life.citizens.len(), population + 1);
    let now = life.resident_hour(20.0, 0.1);
    assert_eq!(now, 9.0);
    assert_eq!(life.resident_hour(5.0, 0.1), now, "paused time moved");
    assert!((life.resident_hour(20.0, 3600.1) - 10.0).abs() < 1e-10);
    life.set_resident_hour(f64::NAN, 0.1);
    assert_eq!(life.resident_hour(12.0, 0.1), now);
    life.set_resident_hour(23.5, 100.0);
    assert!((life.resident_hour(11.0, 3700.0) - 0.5).abs() < 1e-10);
    life.enable_cafe_life = false;
    assert_eq!(life.resident_hour(11.0, 3700.0), 11.0);
}
