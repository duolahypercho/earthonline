use eo_player::train_cab::{BODY_R, CarPose, CarShell, WALL_M};
use glam::{DQuat, DVec3};
use std::sync::Arc;

/// The game's own player at its own fixed step on the game's own car
/// meshes, alignments and timetable: in at Embarcadero through the open
/// doors, about the car while it runs, out at the next station; and late,
/// as the doors close. The cars are posed as eo-app `Line::car` does (the
/// chord between the two trucks).
#[test]
fn a_player_boards_rides_to_the_next_station_and_gets_out() {
    use eo_player::player::{Player, StepInput};
    use eo_agents::library::Library;
    use eo_agents::rail::{self, lrv4};
    use eo_landmarks::trains::{Alignment, Datum, routes};
    use eo_sim::rail::Service;
    const DT: f64 = 1.0 / 60.0;
    struct Flat(f64);
    impl eo_player::world::GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            self.0
        }
    }
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let built = eo_landmarks::subway_deck::build_on_terrain(eo_landmarks::subway::station("Embarcadero").unwrap(), eo_landmarks::subway::dimensions().unwrap(), &|_, _| 0.).unwrap();
    let datum = Datum::from_deck(&built);
    let mut lib = Library::default();
    let models = rail::install(&mut lib, &root, None, true).unwrap();
    let muni = lrv4::install(&mut lib, &root, None, true).unwrap();
    // every car the game draws has a way in and a floor at boarding height
    for (name, m) in ["BART", "Muni", "Caltrain"].iter().zip(&models) {
        for model in [m.cab, m.coach] {
            let s = CarShell::from_triangles(rail::car_triangles(&lib, model)).unwrap_or_else(|| panic!("{name}: no doors"));
            eprintln!("{name}: floor {:.3}, {} doorways, half {:.2} m", s.floor, s.doors.len(), s.half_width);
            let both = [1.0, -1.0].iter().all(|side| s.doors.iter().any(|d| d.side == *side && s.stands(s.inside_of(d).0, s.inside_of(d).1, 0.0)));
            assert!(both && (0.4..1.4).contains(&s.floor), "{name}: {:?}", s.doors);
        }
    }
    for (wanted, cab, coach, cars) in [("N", muni, muni, 2usize), ("BART", models[0].cab, models[0].coach, 8)] {
        let shells: Vec<Arc<CarShell>> = [cab, coach].iter().map(|&m| Arc::new(CarShell::from_triangles(rail::car_triangles(&lib, m)).expect("doors in the mesh"))).collect();
        let length = 2.0 * (shells[1].half_length + 0.25);
        let (route, idx) = routes()
            .unwrap()
            .iter()
            .filter(|r| r.line == wanted)
            .find_map(|r| Some((r, r.stops.iter().position(|s| s.name == "Embarcadero").filter(|i| i + 1 < r.stops.len())?)))
            .expect("a direction going on from Embarcadero");
        let path = Alignment::new(route, &datum, &|_, _| 0.);
        // the calls' chainage, as the alignment measures the route's own nodes
        let at: Vec<f64> = route.stops.iter().map(|s| path.d[s.index]).collect();
        let service = Service::new(&route.line, route.direction == 1, &at, idx);
        let (trip, mut t) = (0..40_000)
            .find_map(|k| {
                let t = f64::from(k) * 0.5;
                service.trips(t).find(|(_, s)| s.stop == idx && s.speed == 0.0 && s.doors > 0.99).map(|(trip, _)| (trip, t))
            })
            .expect("a dwell at Embarcadero");
        let n = 1usize;
        let state = |t: f64| service.trips(t).find(|(k, _)| *k == trip).map(|(_, s)| s);
        let pose = |t: f64| -> CarPose {
            let s = state(t).expect("the trip runs on");
            let mid = s.distance + length * cars as f64 * 0.5 - length * n as f64 - length * 0.5;
            let truck = if wanted == "N" { f64::from(lrv4::TRUCK) } else { length * 0.32 };
            let point = |d: f64| DVec3::from(path.point(d, &|_, _| 0.));
            let (a, b) = (point(mid - truck), point(mid + truck));
            let dir = (b - a).normalize();
            let side = if route.stops[s.stop].side == "left" { 1.0 } else { -1.0 };
            CarPose {
                id: 7,
                shell: shells[1].clone(),
                origin: (a + b) * 0.5,
                rotation: DQuat::from_rotation_y(dir.x.atan2(dir.z)) * DQuat::from_rotation_x(-dir.y.asin()),
                doors: s.doors as f32 * side,
                speed: s.speed as f32,
            }
        };
        let shell = shells[1].clone();
        // the meshes' own floors: the light rail's as its maker states it
        let stated = if wanted == "N" { f64::from(lrv4::FLOOR) } else { 0.99 };
        assert!((shell.floor - stated).abs() < 0.05, "{wanted}: floor {}", shell.floor);
        let first = pose(t);
        let side = first.open_side();
        assert!(side != 0.0, "{wanted}: doors {}", first.doors);
        let door = *shell.doors.iter().filter(|d| d.side == side).min_by(|a, b| a.middle().abs().total_cmp(&b.middle().abs())).expect("a door that side");
        eprintln!("{wanted}: car half {:.2} x {:.2} m, floor {:.3}, {} doorways, the one taken {:.2}..{:.2}", shell.half_width, shell.half_length, shell.floor, shell.doors.len(), door.z0, door.z1);
        let start = first.to_world(DVec3::new(side * (shell.half_width + 0.35), shell.floor, door.middle()));
        let mut cw = eo_player::world::CollisionWorld::new(Arc::new(Flat(start.y)), Arc::new(eo_player::BuildingSet::empty()), 1);
        let toward = |p: &mut Player, to: DVec3| {
            let d = to - p.position_now();
            p.yaw = d.x.atan2(d.z);
            d.x.hypot(d.z)
        };
        let walk = StepInput { move_y: 1.0, ..Default::default() };
        let stand = StepInput::default();
        let mut player = Player::new(start, 0.0);
        player.step_blend = true;
        let (mut max_jump, mut last, mut boarded, mut left_stop, mut in_wall): (f64, Option<DVec3>, f64, bool, f64) = (0.0, None, 0.0, false, 0.0);
        let (mut phase, mut walked, mut ranged) = (0, 0.0, 0.0f64);
        let enter = t;
        while t < enter + 600.0 {
            t += DT;
            player.set_train_cars(vec![pose(t)]);
            let s = state(t).unwrap();
            left_stop |= s.stop != idx || s.speed > 0.1;
            let mut input = stand;
            if let Some(a) = player.aboard.clone() {
                if boarded == 0.0 {
                    boarded = t - enter;
                }
                ranged = ranged.max((a.local.z - door.middle()).abs());
                let open = a.car.open_side();
                match phase {
                    0 => {
                        if toward(&mut player, a.car.to_world(DVec3::new(0.0, shell.floor, door.middle()))) > 0.15 { input = walk } else { phase = 1 }
                    }
                    1 | 2 => {
                        let z = door.middle() + if phase == 1 { 2.0 } else { 0.0 };
                        walked += DT;
                        if toward(&mut player, a.car.to_world(DVec3::new(0.0, shell.floor, z))) > 0.15 && walked < 4.0 * f64::from(phase) { input = walk } else { phase += 1 }
                    }
                    3 => {
                        if left_stop && s.speed == 0.0 && s.stop == idx + 1 && open != 0.0 && s.doors > 0.99 {
                            phase = 4;
                        }
                    }
                    _ => {
                        let out = *shell.doors.iter().filter(|d| d.side == open).min_by(|p, q| (p.middle() - a.local.z).abs().total_cmp(&(q.middle() - a.local.z).abs())).expect("a way out");
                        let goal = if (a.local.z - out.middle()).abs() > 0.2 && a.local.x.abs() < 0.4 {
                            DVec3::new(0.0, shell.floor, out.middle())
                        } else {
                            DVec3::new(open * (shell.half_width + 1.5), shell.floor, out.middle())
                        };
                        toward(&mut player, a.car.to_world(goal));
                        input = walk;
                    }
                }
            } else if boarded == 0.0 {
                toward(&mut player, first.to_world(DVec3::new(0.0, shell.floor, door.middle())));
                input = walk;
            } else {
                break;
            }
            player.advance(&mut cw, &input, DT);
            if let Some(a) = &player.aboard {
                let now = a.car.to_local(player.drawn_feet());
                if let Some(before) = last {
                    max_jump = max_jump.max(now.distance(before));
                }
                last = Some(now);
                if a.car.open_side() == 0.0 {
                    in_wall = in_wall.max(a.local.x.abs() - (shell.half_width - WALL_M - BODY_R));
                }
            }
        }
        let s = state(t).unwrap();
        let end = pose(t).to_local(player.position_now());
        eprintln!("{wanted}: aboard after {boarded:.2} s, {} -> {} in {:.0} s, walked {ranged:.1} m along; out at car-local ({:.2}, {:.2}, {:.2}); largest frame jump in the car {max_jump:.4} m", route.stops[idx].name, route.stops[s.stop].name, t - enter, end.x, end.y, end.z);
        assert!(player.aboard.is_none() && boarded > 0.0 && s.stop == idx + 1, "{wanted}: phase {phase}, aboard {:?}", player.aboard.as_ref().map(|a| a.local));
        assert!(end.x.abs() > shell.half_width && (end.y - shell.floor).abs() < 0.15, "{wanted}: on the platform {end}");
        assert!(max_jump < 0.12 && in_wall <= 1e-6, "{wanted}: {max_jump} {in_wall}");

        let mut shut = enter;
        while state(shut).is_some_and(|s| s.doors > 0.99) {
            shut += DT;
        }
        for early in [1.2, 0.6, 0.3, 0.0, -0.3] {
            let mut t = shut - early;
            let mut player = Player::new(start, 0.0);
            let into = first.rotation * DVec3::new(-side, 0.0, 0.0);
            player.yaw = into.x.atan2(into.z);
            for k in 0..420 {
                t += DT;
                player.set_train_cars(vec![pose(t)]);
                let inside = player.aboard.as_ref().is_some_and(|a| a.local.x * side < shell.half_width - 0.8);
                player.advance(&mut cw, if inside || k > 180 { &stand } else { &walk }, DT);
            }
            let x = pose(t).to_local(player.position_now()).x.abs();
            eprintln!("{wanted}: walking in {early} s before the doors close: aboard {}, |x| {x:.2} of {:.2}", player.aboard.is_some(), shell.half_width);
            assert!(if player.aboard.is_some() { x <= shell.half_width - WALL_M - BODY_R + 1e-6 } else { x >= shell.half_width + 0.19 }, "{wanted} {early}: in the leaves at {x}");
        }
    }
}
