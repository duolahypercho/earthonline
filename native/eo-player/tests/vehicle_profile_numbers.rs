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
