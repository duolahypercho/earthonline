//! Cars that collide as a lower body and a cabin (`--car-body-shape`).
use eo_player::vehicle::{Cabin, Vehicle, VehicleConfig, VehicleModel, resolve_peer_contact_hit};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::{DVec3, Vec3};
use std::sync::Arc;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

const MIN: Vec3 = Vec3::new(-0.92, 0.2, -2.4);
const MAX: Vec3 = Vec3::new(0.92, 1.45, 2.4);
const CABIN: Cabin = Cabin { foot_y: 0.95, roof_y: 1.45, foot: [-1.9, 0.9, 0.86], roof: [-1.0, 0.1, 0.6], nose_y: 0.72 };

fn world() -> CollisionWorld {
    let mut w = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    w.load_blocking(DVec3::ZERO, 80.0);
    w
}

fn car(w: &mut CollisionWorld, at: DVec3, yaw: f64, shaped: bool) -> Vehicle {
    let spec = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }.spec();
    let mut car = Vehicle::spawn_with_bounds(w, spec, at, yaw, MIN, MAX);
    assert_eq!(shaped && car.fit_cabin(w, CABIN), shaped);
    for _ in 0..90 {
        car.pre_step(w, 0.0, 0.0, 1.0, false, true);
        w.step_physics();
    }
    car
}

/// The body rests, brakes and weighs the same with a cabin on it.
#[test]
fn a_cabin_does_not_change_how_the_car_stands() {
    let stand = |shaped| {
        let mut w = world();
        let car = car(&mut w, DVec3::ZERO, 0.0, shaped);
        let body = &w.physics.bodies[car.body];
        (car.pose(&w), body.mass(), car.wheels_in_contact())
    };
    assert_eq!(stand(false), stand(true));
}

/// A walker is stopped by the box in the air before the windscreen. With the cabin a walker
/// dropped over the bonnet lands on it.
#[test]
fn a_walker_lands_on_the_bonnet() {
    let feet = |shaped| {
        let mut w = world();
        let car = car(&mut w, DVec3::ZERO, 0.0, shaped);
        let mut walker = Player::new(DVec3::new(0.0, 1.75, 1.75), 0.0);
        // The walker's step also keeps the parked car on its springs.
        walker.vehicles.push(car);
        for _ in 0..90 {
            walker.fixed_step(&mut w, &StepInput::default());
        }
        walker.character.feet().y
    };
    let (roof, bonnet) = (feet(false), feet(true));
    assert!((1.35..1.55).contains(&roof), "the box: {roof}");
    // It falls from 0.95 m under the windscreen to 0.72 m at the front, 0.65 m ahead of here.
    assert!((0.77..0.87).contains(&bonnet), "the bonnet: {bonnet}");
}

/// Two players' cars live in worlds of their own; their impulse is solved between the parts.
#[test]
fn cars_of_two_worlds_meet_with_their_parts() {
    let head_on = |shaped: [bool; 2]| {
        let (mut wa, mut wb) = (world(), world());
        let a = car(&mut wa, DVec3::ZERO, 0.0, shaped[0]);
        let b = car(&mut wb, DVec3::new(0.3, 0.0, 4.95), std::f64::consts::PI, shaped[1]);
        wa.physics.bodies[a.body].set_linvel([0.0, 0.0, 12.0].into(), true);
        let mut hit = None;
        for _ in 0..30 {
            hit = resolve_peer_contact_hit(&a, &mut wa, &b, &mut wb);
            if hit.is_some() {
                break;
            }
            wa.step_physics();
            wb.step_physics();
        }
        let hit = hit.expect("they meet");
        let speed = |w: &CollisionWorld, c: &Vehicle| w.physics.bodies[c.body].linvel().z * w.physics.bodies[c.body].mass();
        (hit.normal.z, speed(&wa, &a) + speed(&wb, &b), f64::from(hit.magnitude), f64::from(hit.at.y))
    };
    let whole = head_on([false; 2]);
    for shaped in [[true, false], [false, true], [true, true]] {
        let (normal, momentum, impulse, height) = head_on(shaped);
        assert!(normal > 0.95 && (momentum / whole.1 - 1.0).abs() < 0.01, "{shaped:?}: {normal} {momentum}, was {}", whole.1);
        // The lower bodies meet lower than two boxes to the roof do, nearer the mass centre.
        assert!((impulse / whole.2 - 1.0).abs() < 0.25 && height < whole.3, "{shaped:?}: {impulse} N s at {height} m, was {} at {}", whole.2, whole.3);
    }
}

/// What the second part costs: forty cars at rest in a row, bumper to bumper.
#[test]
fn the_cost_of_a_cabin() {
    let cost = |shaped| {
        let mut w = world();
        let mut cars: Vec<_> = (0..40).map(|i| car(&mut w, DVec3::new(f64::from(i % 5) * 3.0 - 6.0, 0.0, f64::from(i / 5) * 4.9 - 18.0), 0.0, shaped)).collect();
        let start = std::time::Instant::now();
        for _ in 0..120 {
            for c in &mut cars {
                c.pre_step(&mut w, 0.0, 0.0, 0.0, true, true);
            }
            w.step_physics();
        }
        start.elapsed().as_secs_f64() * 1000.0 / 120.0
    };
    let (whole, parts) = (cost(false), cost(true));
    eprintln!("forty parked cars, ms a step: boxes {whole:.3}, with cabins {parts:.3}");
    assert!(parts < whole + 1.0);
}
