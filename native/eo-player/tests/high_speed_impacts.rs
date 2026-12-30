//! Regression for a traffic pose whose route pitch disagrees with its collision floor.
use eo_player::traffic::{TrafficBodies, TrafficChassis, TrafficPose};
use eo_player::traffic_contact::{ContactTraffic, TrafficModel, TrafficTarget};
use eo_player::vehicle::{Cabin, VehicleConfig, VehicleModel};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::{DVec3, Vec3};
use std::sync::Arc;

struct LevelRoad;

impl GroundProvider for LevelRoad {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

#[test]
fn promoted_traffic_uses_the_road_pose_before_exchanging_impact_momentum() {
    let cases = [
        (TrafficModel::Road(VehicleModel::Sedan), 30.0, 4.3, 0.0, 0.30),
        (TrafficModel::Road(VehicleModel::Sedan), 30.0, 5.8, 0.3, -0.30),
        (TrafficModel::Pickup, 35.0, 11.0, 0.0, 0.30),
    ];
    // As boxes to the roof, and with a cabin on each (`--car-body-shape`).
    let cases = cases.into_iter().flat_map(|c| [(c, false), (c, true)]);
    for ((model, speed, distance, height, pitch), shaped) in cases {
        let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 78.0);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        player.spawn_config = VehicleConfig {
            model: VehicleModel::Sedan,
            ..Default::default()
        };
        let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
        player.enter_vehicle(car);
        for _ in 0..60 {
            player.fixed_step(&mut world, &StepInput::default());
        }

        let cabin = |foot_y: f32, roof_y: f32| Cabin { foot_y, roof_y, foot: [-1.8, 0.9, 0.84], roof: [-1.0, 0.2, 0.6], nose_y: foot_y - 0.23 };
        if shaped {
            assert!(player.vehicles[car].fit_cabin(&mut world, cabin(0.95, 1.45)));
        }
        let (length, width, floor, roof) = match model {
            TrafficModel::Pickup => (5.89, 2.06, 0.43, 1.92),
            _ => (4.85, 1.84, 0.20, 1.45),
        };
        let target = TrafficTarget {
            model,
            speed: 0.0,
            parked: true,
            pose: TrafficPose {
                id: 17,
                datum: [0.0, height, distance],
                yaw: 0.0,
                pitch,
                chassis: TrafficChassis::Mesh {
                    min: Vec3::new(-width / 2.0, floor, -length / 2.0),
                    max: Vec3::new(width / 2.0, roof, length / 2.0),
                    wheels: [
                        [width * 0.43, length * 0.30],
                        [-width * 0.43, length * 0.30],
                        [width * 0.43, -length * 0.28],
                        [-width * 0.43, -length * 0.28],
                    ],
                    wheel_radius: 0.34,
                    cabin: shaped.then(|| cabin(0.5 * (floor + roof) + 0.1, roof)),
                },
            },
        };
        let player_chassis = &player.vehicles[car];
        world.physics.bodies[player_chassis.body].set_linvel([0.0, 0.0, speed].into(), true);
        let start_y = player_chassis.pose(&world).0.y;
        let mut scripted = TrafficBodies::default();
        let mut peak_rise = 0.0_f64;
        let mut airborne_ticks = 0;
        let mut target_speed = 0.0_f32;
        let mut player_speed = f64::from(speed);
        for _ in 0..100 {
            let near = player.vehicles[car].datum(&world);
            ContactTraffic::sync(
                &mut world, &mut scripted, near, f64::from(speed), Default::default(), [target],
            );
            player.fixed_step(&mut world, &StepInput::default());
            let chassis = &player.vehicles[car];
            peak_rise = peak_rise.max(chassis.pose(&world).0.y - start_y);
            player_speed = player_speed.min(chassis.forward_speed(&world));
            airborne_ticks += usize::from(chassis.wheels_in_contact() == 0);
            let (_, _, _, speed) = world.contact_traffic.poses(&world).next().unwrap();
            target_speed = target_speed.max(speed);
        }

        println!(
            "{model:?} (cabin {shaped}) at {speed:.0} m/s with the route pose {height:.1} m high and {pitch:+.2} rad pitched:              peak rise {peak_rise:.3} m, {airborne_ticks} airborne ticks, target reached {target_speed:.2} m/s"
        );
        assert!(
            target_speed > 2.0 && player_speed < f64::from(speed) - 5.0,
            "the collision must still transfer momentum to the other car"
        );
        assert!(
            peak_rise < 0.25 && airborne_ticks == 0,
            "the route pose launched the chassis: peak rise {peak_rise:.3} m, {airborne_ticks} airborne ticks"
        );
    }
}

/// A car driven into one that has no body yet, already reaching into it, still meets a body:
/// at 30, 70 and 120 km/h it is slowed and the other is pushed away, not driven through.
#[test]
fn a_car_hit_before_it_has_a_body_is_not_driven_through() {
    for kmh in [30.0_f32, 70.0, 120.0] {
        let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 78.0);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        player.spawn_config = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
        let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
        player.enter_vehicle(car);
        for _ in 0..60 {
            player.fixed_step(&mut world, &StepInput::default());
        }
        let speed = kmh / 3.6;
        world.physics.bodies[player.vehicles[car].body].set_linvel([0.0, 0.0, speed].into(), true);
        let (length, width) = (4.85_f32, 1.84_f32);
        let target = TrafficTarget {
            model: TrafficModel::Road(VehicleModel::Sedan),
            speed: 0.0,
            parked: true,
            pose: TrafficPose {
                id: 17,
                // 0.35 m into the player's nose
                datum: [0.0, 0.0, length - 0.35],
                yaw: 0.0,
                pitch: 0.0,
                chassis: TrafficChassis::Mesh {
                    min: Vec3::new(-width / 2.0, 0.20, -length / 2.0),
                    max: Vec3::new(width / 2.0, 1.45, length / 2.0),
                    wheels: [[width * 0.43, length * 0.30], [-width * 0.43, length * 0.30], [width * 0.43, -length * 0.28], [-width * 0.43, -length * 0.28]],
                    wheel_radius: 0.34,
                    cabin: None,
                },
            },
        };
        let mut scripted = TrafficBodies::default();
        let (mut theirs, mut ours) = (0.0_f32, f64::from(speed));
        for tick in 0..60 {
            let near = player.vehicles[car].datum(&world);
            ContactTraffic::sync(&mut world, &mut scripted, near, f64::from(speed), Default::default(), [target]);
            player.fixed_step(&mut world, &StepInput::default());
            let body = world.contact_traffic.poses(&world).next();
            assert!(body.is_some(), "{kmh} km/h: no body at step {tick}: driven through");
            theirs = theirs.max(body.unwrap().3);
            ours = ours.min(player.vehicles[car].forward_speed(&world));
        }
        println!("{kmh} km/h into a car without a body: it leaves at {theirs:.1} m/s, ours slows to {ours:.1} from {speed:.1}");
        assert!(theirs > 0.3 * speed && ours < 0.8 * f64::from(speed), "{kmh}: {theirs} {ours}");
    }
}

/// Route traffic drives through a car left in the lane while it has no body. Woken deep inside it,
/// it gets none until it is clear: neither is thrown on its side.
#[test]
fn a_car_woken_deep_inside_a_standing_one_is_not_thrown() {
    let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 78.0);
    let mut player = Player::new(DVec3::ZERO, 0.0);
    player.spawn_config = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
    let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
    player.enter_vehicle(car);
    for _ in 0..60 {
        player.fixed_step(&mut world, &StepInput { handbrake: true, ..Default::default() });
    }
    let (length, width, speed) = (4.85_f32, 1.84_f32, 5.0_f32);
    let mut scripted = TrafficBodies::default();
    let lean = |rotation: glam::DQuat| (rotation * DVec3::X).y.abs().asin().to_degrees();
    let (mut most, mut z) = (0.0_f64, -(length - 1.5));
    let mut body = false;
    for _ in 0..180 {
        z += speed / 60.0;
        let target = TrafficTarget {
            model: TrafficModel::Road(VehicleModel::Sedan),
            speed,
            parked: false,
            pose: TrafficPose {
                id: 17,
                datum: [0.0, 0.0, z],
                yaw: 0.0,
                pitch: 0.0,
                chassis: TrafficChassis::Mesh {
                    min: Vec3::new(-width / 2.0, 0.20, -length / 2.0),
                    max: Vec3::new(width / 2.0, 1.45, length / 2.0),
                    wheels: [[width * 0.43, length * 0.30], [-width * 0.43, length * 0.30], [width * 0.43, -length * 0.28], [-width * 0.43, -length * 0.28]],
                    wheel_radius: 0.34,
                    cabin: None,
                },
            },
        };
        let near = player.vehicles[car].datum(&world);
        ContactTraffic::sync(&mut world, &mut scripted, near, 0.0, Default::default(), [target]);
        player.fixed_step(&mut world, &StepInput { handbrake: true, ..Default::default() });
        most = most.max(lean(player.vehicles[car].pose(&world).1));
        body = world.contact_traffic.bodies().next().is_some();
        if let Some((_, c, _, _)) = world.contact_traffic.bodies().next() {
            most = most.max(lean(c.pose(&world).1));
        }
    }
    println!("woken at {speed} m/s, 1.5 m inside a standing car: leans {most:.1} deg at most, a body at the end: {body}");
    assert!(most < 15.0 && body, "{most} {body}");
}

/// The editor is told there is no room where a car is half a metre inside another.
#[test]
fn a_place_inside_another_car_is_no_room() {
    let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 78.0);
    let mut player = Player::new(DVec3::new(20.0, 0.0, 0.0), 0.0);
    player.spawn_config = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
    let spec = TrafficModel::Road(VehicleModel::Sedan).reference();
    player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
    for _ in 0..60 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    assert!(!world.car_fits(&spec, DVec3::new(spec.width - 0.5, 0.0, 0.0), 0.0), "half a metre in is no room");
    assert!(world.car_fits(&spec, DVec3::new(spec.width + 0.3, 0.0, 0.0), 0.0), "beside it is room");
    // a house wall
    let wall = rapier3d::prelude::ColliderBuilder::cuboid(0.2, 2.0, 4.0)
        .translation(rapier3d::prelude::Vector::new(12.0, 2.0, 0.0))
        .collision_groups(rapier3d::prelude::InteractionGroups::new(eo_player::world::layer::WORLD, eo_player::world::layer::VEHICLE, rapier3d::prelude::InteractionTestMode::And));
    world.physics.insert_collider(wall, None);
    world.physics.detect_collisions(&(), &());
    assert!(!world.car_fits(&spec, DVec3::new(11.5, 0.0, 0.0), 0.0), "in a wall is no room");
}

/// The launch seen on 35th Avenue (26 Dec): a van set down across two cars parked at the kerb,
/// the player coming up to them. Printed: the highest it goes and how fast, and what touches it
/// and what its wheels stand on at the step that throws it.
#[test]
fn a_van_set_down_into_parked_cars_stays_on_the_road() {
    let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::new(0.0, 0.0, 40.0), 140.0);
    let mut player = Player::new(DVec3::ZERO, 0.0);
    player.spawn_config = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
    let ours = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
    player.enter_vehicle(ours);
    let (length, width) = (4.85_f32, 1.84_f32);
    let parked = |id: u64, z: f32| TrafficTarget {
        model: TrafficModel::Road(VehicleModel::Sedan),
        speed: 0.0,
        parked: true,
        pose: TrafficPose {
            id,
            datum: [-6.0, 0.0, z],
            yaw: 0.0,
            pitch: 0.0,
            chassis: TrafficChassis::Mesh {
                min: Vec3::new(-width / 2.0, 0.20, -length / 2.0),
                max: Vec3::new(width / 2.0, 1.45, length / 2.0),
                wheels: [[width * 0.43, length * 0.30], [-width * 0.43, length * 0.30], [width * 0.43, -length * 0.28], [-width * 0.43, -length * 0.28]],
                wheel_radius: 0.34,
                cabin: None,
            },
        },
    };
    let targets = [parked(31, 75.2), parked(32, 80.8)];
    let mut scripted = TrafficBodies::default();
    let mut step = |world: &mut CollisionWorld, player: &mut Player, throttle: f64| {
        let near = player.vehicles[ours].datum(world);
        ContactTraffic::sync(world, &mut scripted, near, 15.0, Default::default(), targets);
        player.fixed_step(world, &StepInput { throttle, ..Default::default() });
    };
    for _ in 0..30 {
        step(&mut world, &mut player, 0.0);
    }
    // across the lane and into both
    let van = player.vehicles.len();
    let spec = TrafficModel::Road(VehicleModel::DeliveryVan).reference();
    player.vehicles.push(eo_player::vehicle::Vehicle::spawn(&mut world, spec, DVec3::new(-5.0, 0.0, 78.0), std::f64::consts::FRAC_PI_2));
    let (mut highest, mut fastest, mut told) = (0.0_f64, 0.0_f64, 0);
    let (rest, mut up) = (player.vehicles[van].datum(&world).y, 0.0_f32);
    for tick in 0..300 {
        step(&mut world, &mut player, if tick < 240 { 0.6 } else { 0.0 });
        let v = &player.vehicles[van];
        let body = &world.physics.bodies[v.body];
        let speed = body.linvel();
        highest = highest.max(v.datum(&world).y - rest);
        fastest = fastest.max(f64::from(speed.length()));
        if speed.y - up > 0.3 && told < 6 {
            told += 1;
            println!("step {tick}: up {:.2} -> {:.2} m/s, at {:.2} m", up, speed.y, v.datum(&world).y - rest);
            for &c in body.colliders() {
                for pair in world.physics.narrow_phase.contact_pairs_with(c) {
                    if !pair.has_any_active_contact() {
                        continue;
                    }
                    let other = if pair.collider1 == c { pair.collider2 } else { pair.collider1 };
                    let kind = world.physics.colliders[other].parent().map(|b| world.physics.bodies[b].body_type());
                    for m in pair.solver_manifolds() {
                        let (j, deep) = m.points.iter().fold((0.0_f32, 0.0_f32), |(j, d), p| (j + p.data.impulse, d.min(p.dist)));
                        println!("   against {kind:?}: normal {:?}, impulse {j:.0} N s, deepest {deep:.2} m", m.data.normal);
                    }
                }
            }
            for (k, w) in v.controller.wheels().iter().enumerate() {
                let r = w.raycast_info();
                let ground = r.ground_object.map(|g| world.physics.colliders[g].collision_groups().memberships);
                println!("   wheel {k}: down {}, on {ground:?}, spring {:.2} m, force {:.0} N", r.is_in_contact, r.suspension_length, w.wheel_suspension_force);
            }
        }
        up = speed.y;
    }
    println!("the van: at most {fastest:.2} m/s and {highest:.2} m up");
    assert!(highest < 1.0, "thrown {highest} m up at {fastest} m/s");
}
