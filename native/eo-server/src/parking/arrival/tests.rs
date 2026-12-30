use super::{land, load, starter};
use crate::tiles::SharedTiles;
use eo_net::game::{ArrivalParking, GameWorld, rebuild_player, spawn_configured_player, step_player};
use eo_net::wire::{NetInput, read_player_state, write_player_state};
use eo_player::vehicle::{VehicleConfig, VehicleModel};
use eo_player::world::STEP_RADIUS_M;
use glam::DVec3;

#[test]
fn waiting_for_parking_keeps_other_players_live_and_accepts_only_after_the_map_replies() {
    use crate::{Destination, proto};
    use std::sync::Arc;

    let (mut server, _clients) = crate::travel_tests::arrival_group(2, 12.);
    let at = server.viewpoints[0].arrival(&server.gf, 0);
    let start = server.sessions[0].player.character.feet();
    let requested = server.tick;
    let plan = Arc::new(super::BayPlan::new(at));
    server.sessions[0].bays = Some(plan.clone());
    server.sessions[0].preparing = Some(Destination { viewpoint: 0, at, requested });
    for elapsed in 0..=4 * proto::TICK_HZ {
        server.tick = requested.wrapping_add(elapsed);
        if elapsed == 3 * proto::TICK_HZ {
            server.sessions[1].inbox.push(vec![proto::msg::EMOTE, crate::Emote::Wave as u8]);
        }
        server.commands();
        server.land_trips();
        let s = &server.sessions[0];
        assert!(s.preparing.is_some() && s.travel.is_none());
        assert_eq!(s.player.character.feet(), start);
        assert_eq!((s.stats.arrivals, s.stats.travel_refused), (0, 0));
    }
    assert_eq!(server.sessions[1].stats.emotes, 1);
    assert!(plan.choices.set(vec![]).is_ok());
    server.commands();
    server.land_trips();
    let s = &server.sessions[0];
    assert!(s.bays.is_none() && !s.travelling());
    assert_eq!(s.stats.arrivals, 1);
    let feet = s.player.character.feet();
    assert!((feet.x - at[0]).hypot(feet.z - at[1]) < 0.01);
}

#[test]
fn boarding_before_the_parking_map_is_ready_releases_the_request() {
    use std::sync::Arc;

    let (mut server, _clients) = crate::travel_tests::arrival_group(1, 12.);
    let at = server.viewpoints[0].arrival(&server.gf, 0);
    let s = &mut server.sessions[0];
    s.bays = Some(Arc::new(super::BayPlan::new(at)));
    let worker = Arc::downgrade(s.bays.as_ref().unwrap());
    s.preparing = Some(crate::Destination { viewpoint: 0, at, requested: server.tick });
    s.player.mode = eo_player::Mode::Driving(0);
    server.commands();
    server.land_trips();
    let s = &server.sessions[0];
    assert!(worker.upgrade().is_none() && !s.travelling());
    assert_eq!((s.stats.arrivals, s.stats.travel_refused), (0, 1));
}

/// Players joining at the same entrance must not inherit the same car
/// position. A late client recreates the accepted parking pose exactly.
#[test]
fn joining_on_foot_preserves_a_safe_start_and_separates_the_following_cars() {
    let game = GameWorld::load(&eo_data::DataPaths::discover().unwrap(), true).unwrap();
    let map = load(&game).unwrap().unwrap();
    let tiles = SharedTiles::start(game.ground.clone(), game.buildings.clone(), 2);
    let [x, z, yaw] = crate::ServerConfig::default().default_spawn;
    let mut parking = ArrivalParking::default();
    let mut parked = Vec::<(DVec3, f64)>::new();
    for slot in 0..5 {
        let mut sw = game.server_collision_world(tiles.clone());
        let (mut server, mut cars) = spawn_configured_player(&mut sw, x, z, yaw, false, VehicleConfig::default());
        let before = server.state(&sw);
        let original = cars.clone();
        starter(Some(&map), &mut server, &mut sw, &mut cars, &mut parking);
        let initial = server.state(&sw);
        assert_eq!(initial.character, before.character);
        if slot == 0 {
            assert_eq!(initial, before);
            assert_eq!(cars, original);
        }
        let car = &server.vehicles[0];
        let here = car.datum(&sw);
        let radius = 0.5 * car.spec.length.hypot(car.spec.width);
        assert!((here.x - x).hypot(here.z - z) > radius + eo_player::tuning::capsule::RADIUS_M);
        assert!((here.x - cars[0][0] as f64).hypot(here.z - cars[0][1] as f64) < 0.001);
        assert!((car.yaw(&sw) - cars[0][2] as f64).cos() > 0.99999);
        let mut bytes = Vec::new();
        write_player_state(&initial, &mut bytes);
        let mut cw = game.collision_world(2);
        let mut peer = rebuild_player(&mut cw, &read_player_state(&bytes).unwrap(), &cars);
        for tick in 1..=120 {
            step_player(&mut server, &mut sw, &NetInput::default());
            step_player(&mut peer, &mut cw, &NetInput::default());
            assert_eq!(server.state(&sw), peer.state(&cw), "starter {slot}, tick {tick}");
            let at = server.vehicles[0].datum(&sw);
            assert!((at.x - here.x).hypot(at.z - here.z) < 0.05);
            for &(other, extent) in &parked {
                assert!((at.x - other.x).hypot(at.z - other.z) > radius + extent);
            }
            assert_eq!(server.vehicles[0].wheels_in_contact(), 4);
            assert_eq!(peer.vehicles[0].wheels_in_contact(), 4);
        }
        parked.push((server.vehicles[0].datum(&sw), radius));
    }
}

/// Same destination for all twelve arrivals. Each entrance has to stay
/// open, every borrowed space must be free in Play and no other car may
/// be teleported to an arbitrary patch of pavement when spaces run out.
#[test]
fn ferry_group_uses_real_bays_and_holds_overflow_at_the_departure_pose() {
    let game = GameWorld::load(&eo_data::DataPaths::discover().unwrap(), true).unwrap();
    let map = load(&game).unwrap().unwrap();
    let site = eo_net::presence::viewpoints()
        .unwrap()
        .into_iter()
        .find(|s| s.id == "ferry-building")
        .unwrap();
    let frame = eo_data::geo::GeoFrame::of_city(&game.city.meta);
    let tiles = SharedTiles::start(game.ground.clone(), game.buildings.clone(), 2);
    let mut parking = ArrivalParking::default();
    let targets = (0..crate::ARRIVAL_SLOTS)
        .map(|n| site.arrival(&frame, n))
        .collect::<Vec<_>>();
    for &[x, z, _] in &targets {
        parking.keep_walk_clear(x, z);
    }
    // Six models at curb weight and again at full load. These are the
    // street plan's stable identities. None means keep the old transform.
    let expected: [Option<u64>; 12] = [
        Some(0xdd7ffbf891d0aeb1),
        Some(0xc1e9f97ce09f19a5),
        Some(0x801a412a561e5424),
        None,
        Some(0x39bb30590c62cdab),
        Some(0x7d7aa800e8066b42),
        Some(0x8ed477f27bf1d714),
        Some(0xfada9da81e45d933),
        Some(0x3d854ff03b9af220),
        None,
        None,
        Some(0x89aed75725bfb7a2),
    ];
    assert_eq!(targets.len(), expected.len());
    let mut cars_here = Vec::<(DVec3, f64)>::new();
    for (slot, &at) in targets.iter().enumerate() {
        let model = VehicleModel::from_code([0, 1, 2, 3, 5, 6][slot % 6]).unwrap();
        let cargo_kg = if slot < 6 {
            0
        } else {
            match model {
                VehicleModel::DeliveryVan => 1420,
                VehicleModel::Hatchback | VehicleModel::MetroSport => 320,
                _ => 370,
            }
        };
        let config = VehicleConfig {
            model,
            occupants_kg: 80,
            cargo_kg,
        }
        .validated()
        .unwrap();
        let mut sw = game.server_collision_world(tiles.clone());
        assert!(sw.lockstep);
        let [x, z] = eo_data::groundscale::plan([1539. + 7. * slot as f64, -366.]);
        let (mut server, cars) = spawn_configured_player(&mut sw, x, z, 0., false, config);
        let original = server.vehicles[0].state(&sw);
        parking.keep_player_clear(&server, &sw);
        let bays = super::BayPlan::new(at);
        bays.load(&map);
        assert!(bays.ready());
        let state = land(Some((&map, &bays)), &server, &mut sw, at, &mut parking);
        let v = state.vehicles[0];
        assert_eq!(v.config, config);
        assert!(v.handbrake && v.linvel == [0.; 3] && v.angvel == [0.; 3]);
        server.set_state(&mut sw, &state);
        let car = &server.vehicles[0];
        let here = car.datum(&sw);
        let radius = 0.5 * car.spec.length.hypot(car.spec.width);
        let clear = |p: DVec3| {
            for &(other, extent) in &cars_here {
                assert!((p.x - other.x).hypot(p.z - other.z) > radius + extent);
            }
            for &[x, z, _] in &targets {
                assert!((p.x - x).hypot(p.z - z) > radius + eo_player::tuning::capsule::RADIUS_M);
            }
        };
        if let Some(id) = expected[slot] {
            let stall = map
                .legal_stalls_near([at[0], at[1]], STEP_RADIUS_M)
                .into_iter()
                .find(|s| s.stall_id == id)
                .expect("missing surveyed space");
            assert!(!stall.static_occupied && stall.length >= car.spec.length && stall.width >= car.spec.width);
            assert!(
                (stall.pos[0] - here.x).hypot(stall.pos[2] - here.z) < 0.001,
                "wrong space for car {slot}: {here:?}"
            );
            assert!((here.x - at[0]).hypot(here.z - at[1]) + radius <= STEP_RADIUS_M);
            let nose = car.pose(&sw).1 * DVec3::Z;
            assert!((nose.x.atan2(nose.z) - stall.heading).cos() > 0.99999);
        } else {
            assert_eq!(
                (v.translation, v.rotation),
                (original.translation, original.rotation),
                "car {slot}"
            );
        }
        let mut bytes = Vec::new();
        write_player_state(&server.state(&sw), &mut bytes);
        let mut cw = game.collision_world(2);
        let mut peer = rebuild_player(&mut cw, &read_player_state(&bytes).unwrap(), &cars);
        for tick in 1..=120 {
            step_player(&mut server, &mut sw, &NetInput::default());
            step_player(&mut peer, &mut cw, &NetInput::default());
            assert_eq!(server.state(&sw), peer.state(&cw), "car {slot}, tick {tick}");
            let pos = server.vehicles[0].datum(&sw);
            clear(pos);
            let contacts = if expected[slot].is_some() {
                assert!((pos.x - here.x).hypot(pos.z - here.z) < 0.05);
                4
            } else {
                assert_eq!(pos, here);
                0 // departure tiles are not resident at the destination
            };
            assert_eq!(server.vehicles[0].wheels_in_contact(), contacts);
            assert_eq!(peer.vehicles[0].wheels_in_contact(), contacts);
        }
        cars_here.push((server.vehicles[0].datum(&sw), radius));
    }
}
