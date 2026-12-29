//! What a clip's `player_car` asks of the physics: a car already under way, and a crash into a
//! parked one that both cars' records keep.
use eo_player::damage::{DamageMode, PLAYER_KEY};
use eo_player::vehicle::{VehicleConfig, VehicleModel};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::DVec3;
use std::sync::Arc;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

#[test]
fn a_launched_car_keeps_its_way_and_a_parked_one_in_it_is_dented() {
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    world.damage.set_mode(DamageMode::Record);
    let start = DVec3::new(8.0, 0.0, 8.0);
    world.load_blocking(start, 180.0);
    let mut player = Player::new(start, 0.0);
    player.spawn_config = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
    let car = player.spawn_vehicle(&mut world, start.x, start.z, 0.0);
    // parked across the way, 25 m ahead (yaw 0 faces +z)
    let parked = player.spawn_vehicle_with_config(&mut world, player.spawn_config, start + DVec3::Z * 25.0, std::f64::consts::FRAC_PI_2);
    player.enter_vehicle(car);
    for _ in 0..60 {
        player.fixed_step(&mut world, &StepInput { handbrake: true, ..Default::default() });
    }
    let before = player.vehicles[parked].datum(&world);
    player.vehicles[car].launch(&mut world, 19.4);
    assert!((player.vehicles[car].forward_speed(&world) - 19.4).abs() < 0.1);
    for _ in 0..30 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    let gone = player.vehicles[car].datum(&world).z - start.z;
    assert!(gone > 8.0, "half a second at 70 km/h: {gone:.1} m");
    for _ in 0..150 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    assert!(player.vehicles[parked].datum(&world).distance(before) > 1.0, "the parked car was not struck");
    for i in [car, parked] {
        assert!(world.damage.book.get(PLAYER_KEY | i as u64).is_some(), "car {i} has no record");
    }
}
