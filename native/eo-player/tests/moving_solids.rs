//! Trains and cyclists a car can hit (`--solid-traffic`).
use eo_player::impacts::{Impact, Impacts, Struck};
use eo_player::moving_solids::{CYCLIST_USER_DATA, CyclistTarget, MovingSolids, Riders, TrainBox};
use eo_player::tuning::FIXED_STEP_S;
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::{DVec3, Quat, Vec3};
use std::sync::Arc;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

fn sedan() -> (CollisionWorld, Player, usize) {
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 100.0);
    let mut player = Player::new(DVec3::ZERO, 0.0);
    let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
    player.enter_vehicle(car);
    for _ in 0..60 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    (world, player, car)
}

/// A light rail car (22.87 m, `trains.rs`) across the car's way, `velocity` along itself.
fn train(at: Vec3, velocity: Vec3) -> TrainBox {
    TrainBox { id: 1, centre: at + Vec3::Y * 2.15, rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2), half: Vec3::new(1.38, 2.15, 11.4), velocity }
}

fn velocity(world: &CollisionWorld, player: &Player, car: usize) -> Vec3 {
    Vec3::from_array(world.physics.bodies[player.vehicles[car].body].linvel().to_array())
}

#[test]
fn a_car_stops_at_a_trains_side() {
    let run = |solid: bool| {
        let (mut world, mut player, car) = sedan();
        let mut solids = MovingSolids::default();
        let at = Vec3::new(0.0, 0.0, 14.0);
        for _ in 0..240 {
            if solid {
                solids.sync_trains(&mut world, [train(at, Vec3::ZERO)]);
            }
            player.fixed_step(&mut world, &StepInput { throttle: 1.0, ..Default::default() });
        }
        player.vehicles[car].datum(&world).z
    };
    let (open, held) = (run(false), run(true));
    println!("full throttle for 4 s: {open:.1} m on an open road, {held:.2} m with a train's side at 12.62 m");
    assert!(open > 20.0);
    assert!((9.0..10.8).contains(&held), "its nose is at the train: {held}");
}

#[test]
fn a_moving_train_pushes_the_car_and_does_not_feel_it() {
    let (mut world, mut player, car) = sedan();
    let mut solids = MovingSolids::default();
    // Along -X, its nose reaching the parked car after a second.
    let speed = 8.0;
    let mut fastest = 0.0_f32;
    for i in 0..180 {
        let at = Vec3::new(20.4 - speed * i as f32 * FIXED_STEP_S as f32, 0.0, 0.0);
        solids.sync_trains(&mut world, [train(at, Vec3::NEG_X * speed)]);
        player.fixed_step(&mut world, &StepInput::default());
        fastest = fastest.max(-velocity(&world, &player, car).x);
        let body = world.physics.bodies.iter().find(|(_, b)| b.is_kinematic()).unwrap().1;
        let along = body.translation().x - (at.x - speed * FIXED_STEP_S as f32);
        assert!(along.abs() < 0.02, "the train keeps its time: {along}");
    }
    let x = player.vehicles[car].datum(&world).x;
    println!("a train at {speed} m/s took the parked car to {fastest:.2} m/s and {x:.2} m along");
    assert!(fastest > 0.9 * speed && x < -8.0);
    // It leaves the list: nothing is left of it.
    solids.sync_trains(&mut world, []);
    assert!(solids.is_empty() && !world.physics.bodies.iter().any(|(_, b)| b.is_kinematic()));
}

fn cyclist(z: f32, speed: f32) -> CyclistTarget {
    CyclistTarget { id: 9, datum: Vec3::new(0.0, 0.0, z), yaw: 0.0, pitch: 0.0, speed }
}

#[test]
fn a_cyclist_takes_momentum_falls_and_rides_on() {
    let _turn = crate::impacts::on();
    let (mut world, mut player, car) = sedan();
    let mut solids = MovingSolids::default();
    let mut impacts = Impacts::default();
    // Nobody driven near: no body.
    solids.sync_cyclists(&mut world, 0.0, [cyclist(40.0, 4.0)]);
    assert!(solids.is_empty());
    let mass = world.physics.bodies[player.vehicles[car].body].mass();
    world.physics.bodies[player.vehicles[car].body].set_linvel([0.0, 0.0, 14.0].into(), true);
    let mut hits: Vec<Impact> = vec![];
    // The car's speed a few steps before the hit came out, clear of the blow, and at it.
    let (mut speeds, mut lost, mut down, mut flung) = (vec![], 0.0, 0, 0.0_f32);
    let dt = FIXED_STEP_S as f32;
    let route = |i: usize| 12.0 + 4.0 * dt * i as f32;
    // Where and when it was last drawn off its route.
    let mut last = (0, Vec3::ZERO);
    for i in 0..900 {
        solids.sync_cyclists(&mut world, dt, [cyclist(route(i), 4.0)]);
        speeds.push(velocity(&world, &player, car).z);
        impacts.advance(&mut player, &mut world, StepInput { brake: if hits.is_empty() { 0.0 } else { 1.0 }, ..Default::default() }, FIXED_STEP_S, |p, w, i, dt| {
            p.advance(w, &i, dt);
        });
        if hits.is_empty() && !impacts.hits().is_empty() {
            lost = mass * (speeds[speeds.len() - 4] - velocity(&world, &player, car).z);
        }
        hits.extend(impacts.hits());
        if let Some((id, at, turn, speed)) = solids.cyclist_poses(&world.physics).next() {
            assert_eq!(id, 9);
            last = (i, Vec3::from_array(at));
            flung = flung.max(speed.abs());
            down += usize::from((Quat::from_array(turn) * Vec3::Y).y < 0.5);
            assert!((-0.5..2.5).contains(&at[1]), "over the road: {at:?}");
        }
    }
    println!("the car lost {lost:.0} N s of {:.0}, hits {hits:?}, down for {down} steps, back on its route after {} steps at {:.1} m", mass * 14.0, last.0, last.1.z);
    assert_eq!(hits.iter().filter(|h| h.struck == Struck::Person).count(), hits.len());
    let hit = hits[0];
    assert!((8.0..10.1).contains(&hit.closing_mps), "a little under 14 against 4 m/s: {}", hit.closing_mps);
    // 90 kg taken from 4 m/s to about the car's speed.
    assert!((500.0..1400.0).contains(&hit.impulse_ns) && (f64::from(lost) / hit.impulse_ns - 1.0).abs() < 0.25, "{lost} {}", hit.impulse_ns);
    assert!(down > 30, "it fell");
    assert!(flung > 5.0);
    assert!(last.0 < 600 && last.1.distance(Vec3::Z * route(last.0)) < 0.3, "it rode back to its route: {last:?}");
    assert!(solids.is_empty(), "and on, without a body");
}

/// (`traffic/solid`) Each number changes the blow, and clearing the edit restores it to the bit.
#[test]
fn an_edited_cyclist_takes_the_blow_differently() {
    let own = Riders { rider_kg: 75.0, bicycle_kg: 15.0, knock_mps: 1.5, down_s: 1.5, fall_friction: 0.6 };
    assert_eq!(Riders::default(), own, "the table holds what the code had before there was one");
    struct Blow {
        /// The car's speed a second on, how far along the cyclist was flung after 1.7 s and the
        /// steps it first lay for.
        car: f32,
        far: f32,
        lay: usize,
        trace: Vec<u32>,
    }
    // The edit is made with the cyclist already beside the car, as someone tuning it would.
    let run = |edit: Option<(&str, f64)>| {
        let (mut world, mut player, car) = sedan();
        let mut solids = MovingSolids::default();
        world.physics.bodies[player.vehicles[car].body].set_linvel([0.0, 0.0, 10.0].into(), true);
        let mut out = Blow { car: 0.0, far: 0.0, lay: 0, trace: vec![] };
        let settings = crate::impacts::settings(edit);
        let mut up_again = false;
        for i in 0..360 {
            let dt = FIXED_STEP_S as f32;
            solids.sync_cyclists(&mut world, dt, [cyclist(5.0 + 2.0 * dt * i as f32, 2.0)]);
            if i == 2 {
                assert_eq!(solids.len(), 1);
                solids.tune(1, || Riders::of(&settings));
            }
            solids.tune(1.max(i as u64 / 3), || Riders::of(&settings));
            player.fixed_step(&mut world, &StepInput { brake: if i > 40 { 1.0 } else { 0.0 }, ..Default::default() });
            if i == 60 {
                out.car = velocity(&world, &player, car).z;
            }
            if let Some((_, at, ..)) = solids.cyclist_poses(&world.physics).next() {
                let body = world.physics.colliders.iter().find(|(_, c)| c.user_data == CYCLIST_USER_DATA).unwrap().1.parent().unwrap();
                let lies = !world.physics.bodies[body].is_rotation_locked()[0];
                up_again |= out.lay > 0 && !lies;
                out.lay += usize::from(lies && !up_again);
                if i == 100 {
                    out.far = at[2];
                }
                out.trace.extend(at.map(f32::to_bits));
            }
        }
        out
    };
    let table = run(None);
    println!("by the table: the car at {:.2} m/s, flung to {:.1} m, lay for {} steps", table.car, table.far, table.lay);
    let mut edited = std::collections::BTreeMap::new();
    for (name, value) in [("rider_kg", 200.0), ("bicycle_kg", 150.0), ("knock_mps", 40.0), ("down_s", 4.0), ("fall_friction", 0.05)] {
        let b = run(Some((&format!("traffic/solid.{name}"), value)));
        println!("{name} {value}: the car at {:.2} m/s, flung to {:.1} m, lay for {} steps", b.car, b.far, b.lay);
        assert_ne!(b.trace, table.trace, "{name}");
        assert_eq!(run(None).trace, table.trace, "{name} is cleared");
        edited.insert(name, b);
    }
    assert!(edited["rider_kg"].car < table.car - 0.2 && edited["bicycle_kg"].car < table.car - 0.2, "a heavier one takes more from the car");
    assert!(edited["knock_mps"].lay == 0 && table.lay >= 89, "it keeps its seat");
    assert!(edited["down_s"].lay >= 239, "it lies longer");
    assert!(edited["fall_friction"].far > table.far + 0.5, "it slides farther");
    assert_eq!(edited.len(), crate::impacts::settings(None).settings().filter(|(n, ..)| n.starts_with("traffic/solid.")).count(), "every setting is tried");
}

/// Riding beside a car that does not touch it, a cyclist keeps to its route and is drawn by it.
#[test]
fn an_undisturbed_cyclist_keeps_its_route() {
    let (mut world, mut player, _) = sedan();
    let mut solids = MovingSolids::default();
    let dt = FIXED_STEP_S as f32;
    let mut made = 0;
    for i in 0..240 {
        let at = Vec3::new(1.9, 0.0, -8.0 + 5.0 * dt * i as f32);
        solids.sync_cyclists(&mut world, dt, [CyclistTarget { datum: at, ..cyclist(0.0, 5.0) }]);
        made += solids.len();
        assert_eq!(solids.cyclist_poses(&world.physics).count(), 0);
        player.fixed_step(&mut world, &StepInput::default());
    }
    assert!(made > 30, "it had a body beside the car");
    assert!(solids.is_empty(), "and none once past it");
}
