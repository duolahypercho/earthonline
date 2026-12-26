//! The numbers moved into the vehicle profiles (eo-data data/vehicle-profiles) are the ones the
//! cars have been driven and drawn by: the move changes nothing.

use eo_data::vehicle_profile;
use eo_player::traffic_contact::TrafficModel;
use eo_player::vehicle::settings::Car;
use eo_player::vehicle::{VehicleConfig, VehicleModel, VehicleSpec};

#[test]
fn profile_sizes_wheels_and_payload_are_the_cars_own() {
    for (body, model) in [("sedan", VehicleModel::Sedan), ("sedanLuxe", VehicleModel::EmeraldLuxe), ("deliveryVan", VehicleModel::DeliveryVan)] {
        let p = vehicle_profile::get(body).unwrap();
        let car = model.car().unwrap();
        assert_eq!(p.driving.record, car.record(), "{body}");
        let spec = VehicleSpec::of(car, VehicleConfig { model, ..Default::default() });
        assert_eq!(p.driving.size_m.unwrap(), [spec.length, spec.width, spec.height], "{body}");
        assert_eq!(p.driving.wheels_m.unwrap(), [spec.wheel_radius, spec.front_axle_z, spec.rear_axle_z, spec.track_front, spec.track_rear], "{body}");
        assert_eq!(p.driving.clearance_m.unwrap(), spec.sill_y, "{body}");
        let limit = p.driving.payload_kg.unwrap();
        let loaded = |cargo_kg| VehicleConfig { model, cargo_kg, occupants_kg: 0 }.validated();
        assert!(loaded(limit).is_ok() && loaded(limit + 1).is_err(), "{body}");
    }
}

#[test]
fn every_profile_drives_by_a_record_there_is_and_the_one_its_body_had() {
    let records: Vec<&str> = eo_player::vehicle::settings::CARS.iter().map(|(_, r)| *r).collect();
    for (body, p) in vehicle_profile::all().iter() {
        assert!(records.contains(&p.driving.record.as_str()), "{body}: {}", p.driving.record);
    }
    for (body, traffic, car) in [("wagon", TrafficModel::Wagon, Car::Wagon), ("patrolSedan", TrafficModel::PatrolSedan, Car::PatrolSedan), ("cityBus", TrafficModel::CityBus, Car::CityBus), ("pickup", TrafficModel::Pickup, Car::Pickup), ("compactSuv", TrafficModel::CompactSuv, Car::CompactSuv)] {
        assert_eq!(TrafficModel::from_body(body), traffic, "{body}");
        assert_eq!(vehicle_profile::get(body).unwrap().driving.record, car.record(), "{body}");
    }
}

/// A made-up car from a file's text alone drives: no entry in `Car`, no record of its own.
#[test]
fn a_new_car_is_a_file_and_no_code() {
    use eo_data::vehicle_profile::Profile;
    use eo_player::vehicle::{Vehicle, profiled};
    use eo_player::{BuildingSet, CollisionWorld, GroundProvider};
    use glam::DVec3;
    use std::sync::Arc;

    struct Level;
    impl GroundProvider for Level {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }
    let text = r#"{"schema": "eo-vehicle-profile/1", "body": "madeUp", "type": "sedan",
        "driving": {"record": "vehicle/sedan", "size_m": [4.4, 1.8, 1.4], "wheels_m": [0.32, 1.3, -1.3, 1.56, 1.55], "clearance_m": 0.15,
                    "params": {"curb_lb": 2900, "power_hp": 310, "torque_lb_ft": 300, "brake_mps2": 10.5, "spring": 28,
                               "gears": [4.1, 2.6, 1.8, 1.3, 1.0, 0.8]}}}"#;
    let profile = Profile::parse("madeUp", text).unwrap();
    let new = profiled::spec_of(&profile, VehicleConfig::default()).unwrap();
    assert_eq!([new.length, new.width, new.height], [4.4, 1.8, 1.4]);
    assert_eq!(new.wheelbase, 2.6);
    assert!((new.engine_power_w / 745.699872 - 310.0).abs() < 1e-9);
    assert!((new.curb_mass_kg - 2900.0 * 0.453_592_37).abs() < 1e-9);
    assert_eq!(new.service_brake_decel_mps2, 10.5);
    let sedan = VehicleSpec::of(Car::Sedan, VehicleConfig::default());
    // ten seconds of full throttle on the flat: it goes, and goes harder than the sedan
    let run = |spec: VehicleSpec| {
        let mut world = CollisionWorld::new(Arc::new(Level), Arc::new(BuildingSet::empty()), 1);
        let start = DVec3::new(8.0, 0.0, 0.0);
        world.load_blocking(start, 260.0);
        let mut car = Vehicle::spawn(&mut world, spec, start, 0.0);
        for tick in 0..400 {
            car.pre_step(&mut world, 0.0, if tick < 90 { 0.0 } else { 1.0 }, 0.0, false, true);
            world.step_physics();
        }
        car.forward_speed(&world)
    };
    let (fast, plain) = (run(new), run(sedan));
    assert!(fast > 15.0 && fast > plain + 1.0, "{fast} {plain}");

    let bad = text.replace("\"spring\"", "\"sprung\"");
    let e = profiled::spec_of(&Profile::parse("madeUp", &bad).unwrap(), VehicleConfig::default()).unwrap_err();
    assert!(format!("{e:#}").contains("sprung"), "{e:#}");
}

/// The owner's cars: each is put down, boarded with the car key, driven 20 m, stopped and left.
#[test]
fn every_car_of_the_list_is_placed_boarded_driven_and_left() {
    use eo_player::vehicle::{Vehicle, profiled};
    use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Mode, Player, StepInput};
    use glam::DVec3;
    use std::sync::Arc;

    struct Level;
    impl GroundProvider for Level {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }
    for body in ["sedan", "deliveryVan", "wagon", "sedanLuxe", "sedanSport", "patrolSedan", "cityBus"] {
        let spec = profiled::player_spec(body).unwrap_or_else(|e| panic!("{body}: {e:#}"));
        let mut world = CollisionWorld::new(Arc::new(Level), Arc::new(BuildingSet::empty()), 1);
        let at = DVec3::new(8.0, 0.0, 0.0);
        world.load_blocking(at, 260.0);
        // on foot at the driver's side (+x), by the front door
        let mut player = Player::new(at + DVec3::new(spec.width / 2.0 + 0.6, 0.0, 0.3), 0.0);
        player.vehicles.push(Vehicle::spawn(&mut world, spec, at, 0.0));
        let i = player.vehicles.len() - 1;
        let step = |player: &mut Player, world: &mut CollisionWorld, input: StepInput| player.fixed_step(world, &input);
        for _ in 0..60 {
            step(&mut player, &mut world, StepInput::default());
        }
        step(&mut player, &mut world, StepInput { vehicle_toggle: true, ..Default::default() });
        assert_eq!(player.mode, Mode::Driving(i), "{body}: boarded");
        let from = player.vehicles[i].pose(&world).0;
        let mut far = 0.0;
        for _ in 0..60 * 20 {
            step(&mut player, &mut world, StepInput { throttle: 1.0, ..Default::default() });
            far = player.vehicles[i].pose(&world).0.distance(from);
            if far >= 20.0 {
                break;
            }
        }
        assert!(far >= 20.0, "{body}: drove {far:.1} m");
        for _ in 0..60 * 20 {
            if player.vehicles[i].forward_speed(&world).abs() < 0.2 {
                break;
            }
            step(&mut player, &mut world, StepInput { brake: 1.0, ..Default::default() });
        }
        for _ in 0..60 {
            step(&mut player, &mut world, StepInput { handbrake: true, ..Default::default() });
        }
        step(&mut player, &mut world, StepInput { vehicle_toggle: true, handbrake: true, ..Default::default() });
        for _ in 0..30 {
            step(&mut player, &mut world, StepInput::default());
        }
        assert_eq!(player.mode, Mode::OnFoot, "{body}: left");
    }
}
