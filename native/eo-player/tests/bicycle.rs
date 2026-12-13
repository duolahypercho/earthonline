use eo_player::bicycle::{FRONT_AXLE_Z, SADDLE, WHEEL_RADIUS};
use eo_player::input::{ActionMap, RawInput};
use eo_player::tuning::FIXED_STEP_S;
use eo_player::world::layer;
use eo_player::{
    BuildingSet, CollisionWorld, GroundProvider, Mode, Player, StepInput, WeatherPhysics,
};
use glam::DVec3;
use rapier3d::prelude::*;
use std::sync::Arc;

struct Ground(f64);

impl GroundProvider for Ground {
    fn ground_y(&self, _: f64, z: f64) -> f64 {
        self.0 * z
    }
}

fn scene(slope: f64) -> (Player, CollisionWorld) {
    let mut world = CollisionWorld::new(Arc::new(Ground(slope)), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 70.0);
    let mut player = Player::new(DVec3::new(0.9, slope * SADDLE.z, SADDLE.z), 0.0);
    assert_eq!(
        player.spawn_bicycle(&mut world, DVec3::ZERO, 0.0, 0x385f73ff),
        Some(0)
    );
    (player, world)
}

fn keys(
    player: &mut Player,
    world: &mut CollisionWorld,
    map: &mut ActionMap,
    held: &[&str],
    frames: usize,
) {
    let mut raw = RawInput::default();
    raw.held.extend(held.iter().map(|k| (*k).to_owned()));
    for _ in 0..frames {
        let state = map.resolve(&mut raw, FIXED_STEP_S, false);
        player.fixed_step(world, &StepInput::from_frame(&state));
    }
}

fn mount(player: &mut Player, world: &mut CollisionWorld, map: &mut ActionMap) {
    keys(player, world, map, &[], 12);
    assert_eq!(player.nearby_bicycle(world), Some(0));
    keys(player, world, map, &["KeyF"], 1);
    assert_eq!(player.mode, Mode::Cycling(0));
    let rider = player.bicycle_rider().unwrap();
    assert!(rider.mount_fraction > 0.0 && rider.mount_fraction < 0.05);
    assert_eq!(rider.side, 1.0);
    keys(player, world, map, &["KeyW"], 24);
    assert!((0.3..0.6).contains(&player.bicycle_rider().unwrap().mount_fraction));
    assert!(player.bicycles[0].speed.abs() < 0.15);
    keys(player, world, map, &[], 45);
    assert_eq!(player.bicycle_rider().unwrap().mount_fraction, 1.0);
}

fn wall(world: &mut CollisionWorld, p: [f32; 3], half: [f32; 3]) {
    let shape = ColliderBuilder::cuboid(half[0], half[1], half[2])
        .translation(p.into())
        .collision_groups(InteractionGroups::new(
            layer::WORLD,
            Group::ALL,
            InteractionTestMode::And,
        ));
    world.physics.insert_collider(shape, None);
    world.physics.detect_collisions(&(), &());
}

#[test]
fn local_bicycle_mount_pedal_coast_steer_brake_and_dismount() {
    let (mut p, mut w) = scene(0.0);
    let mut map = ActionMap::default();
    mount(&mut p, &mut w, &mut map);
    assert!(p.camera(&w, FIXED_STEP_S, 16.0 / 9.0).body_visible);
    keys(&mut p, &mut w, &mut map, &["KeyW"], 240);
    let bike = &p.bicycles[0];
    assert!(
        bike.speed > 3.0 && bike.datum.z > 7.0,
        "speed {} at {}",
        bike.speed,
        bike.datum
    );
    let (crank, wheel) = (bike.crank_angle, bike.wheel_angle);
    keys(&mut p, &mut w, &mut map, &[], 20);
    assert_eq!(p.bicycles[0].crank_angle, crank);
    assert_ne!(p.bicycles[0].wheel_angle, wheel);
    keys(&mut p, &mut w, &mut map, &["KeyF"], 1);
    assert_eq!(p.bicycle_rider().unwrap().mount_fraction, 1.0);
    keys(&mut p, &mut w, &mut map, &["KeyW", "KeyA"], 30);
    let bike = &p.bicycles[0];
    assert!(bike.yaw > 0.20 && bike.lean > 0.08 && bike.steer > 0.0);
    keys(&mut p, &mut w, &mut map, &["KeyW", "KeyD"], 45);
    assert!(p.bicycles[0].lean < -0.08 && p.bicycles[0].steer < 0.0);
    keys(&mut p, &mut w, &mut map, &["KeyS"], 140);
    assert!(p.bicycles[0].speed.abs() < 0.03);
    keys(&mut p, &mut w, &mut map, &["KeyF"], 1);
    keys(&mut p, &mut w, &mut map, &[], 20);
    assert!((0.40..0.75).contains(&p.bicycle_rider().unwrap().mount_fraction));
    keys(&mut p, &mut w, &mut map, &[], 40);
    assert_eq!(p.mode, Mode::OnFoot);
    assert!(p.bicycle_rider().is_none() && p.character.grounded);
    assert_eq!(p.nearby_bicycle(&w), Some(0));
    assert_eq!(p.bicycles[0].paint, 0x385f73ff);
}

#[test]
fn coasting_drag_follows_signed_airspeed_along_the_bicycle() {
    let (mut p, mut w) = scene(0.0);
    let mut map = ActionMap::default();
    mount(&mut p, &mut w, &mut map);
    let body = p.bicycles[0].body;
    // At 4 m/s a 10 m/s effective wind gives either 14 m/s of headwind
    // or 6 m/s of overtaking tailwind. Only rolling loss remains at airspeed zero.
    for (speed, wind, gust, acceleration) in [
        (4.0, [0.0, 0.0], 1.0, -0.1174),
        (4.0, [0.0, 4.0], 1.0, -0.055),
        (4.0, [0.0, -8.0], 1.25, -0.8194),
        (4.0, [0.0, 8.0], 1.25, 0.0854),
        (-4.0, [0.0, 10.0], 1.0, 0.8194),
        (-4.0, [0.0, -10.0], 1.0, -0.0854),
        (4.0, [10.0, 0.0], 1.0, -0.1174),
    ] {
        w.physics.bodies[body].set_linvel(Vector::Z * speed as f32, true);
        p.set_weather(WeatherPhysics {
            wind,
            gust,
            ..Default::default()
        });
        p.fixed_step(&mut w, &StepInput::default());
        let expected = speed + acceleration * FIXED_STEP_S;
        let actual = p.bicycles[0].speed;
        assert!(
            (actual - expected).abs() < 1e-6,
            "from {speed} m/s in wind {wind:?} with gust {gust}: {actual} vs {expected}"
        );
    }

    // Turning east puts that same crosswind behind the rider.
    p.set_weather(WeatherPhysics {
        wind: [10.0, 0.0],
        ..Default::default()
    });
    p.bicycles[0].yaw = std::f64::consts::FRAC_PI_2;
    w.physics.bodies[body].set_linvel(Vector::X * 4.0, true);
    p.fixed_step(&mut w, &StepInput::default());
    assert!((p.bicycles[0].speed - (4.0 + 0.0854 * FIXED_STEP_S)).abs() < 1e-6);
}

#[test]
fn wind_projects_onto_the_grade_and_brakes_hold_against_it() {
    let slope = 0.20;
    let coast = |wind_z| {
        let (mut p, mut w) = scene(slope);
        p.set_weather(WeatherPhysics {
            wind: [0.0, wind_z],
            ..Default::default()
        });
        let mut map = ActionMap::default();
        keys(&mut p, &mut w, &mut map, &["KeyF", "KeyS"], 70);
        assert_eq!(p.bicycle_rider().unwrap().mount_fraction, 1.0);
        assert!(p.bicycles[0].speed.abs() < 0.01);
        keys(&mut p, &mut w, &mut map, &[], 1);
        p.bicycles[0].speed
    };
    // Both bicycles roll back. The horizontal wind's component along the
    // climbing frame is scaled by cos(pitch), and drag is quadratic in it.
    let expected_delta = 0.0039 * 16.0 * 16.0 / (1.0 + slope * slope) * FIXED_STEP_S;
    let calm = coast(0.0);
    let assisted = coast(16.0);
    assert!(
        assisted < 0.0 && (assisted - calm - expected_delta).abs() < 1e-4,
        "wind {assisted} vs calm {calm}, expected a change of {expected_delta} m/s"
    );
}

#[test]
fn collider_blocks_mounts_and_wheels_and_rider_stop_at_a_thin_wall() {
    let (mut p, mut w) = scene(0.0);
    let body = p.bicycles[0].body;
    w.physics.bodies[body].set_linvel(Vector::new(1.5, 0.0, 0.0), true);
    assert!(p.nearby_bicycle(&w).is_none());
    w.physics.bodies[body].set_linvel(Vector::ZERO, true);
    wall(&mut w, [0.49, 0.9, -0.20], [0.025, 0.88, 0.4]);
    assert_eq!(p.nearby_bicycle(&w), None);
    assert!(p.spawn_bicycle(&mut w, DVec3::ZERO, 0.0, 1).is_none());
    p.character.teleport_feet(DVec3::new(-0.80, 0.0, SADDLE.z));
    let mut map = ActionMap::default();
    keys(&mut p, &mut w, &mut map, &["KeyF"], 1);
    assert_eq!(p.bicycle_rider().unwrap().side, -1.0);
    keys(&mut p, &mut w, &mut map, &[], 65);
    wall(&mut w, [0.0, 1.1, 5.0], [2.0, 1.10, 0.014]);
    keys(&mut p, &mut w, &mut map, &["KeyW"], 450);
    let bike = &p.bicycles[0];
    assert!(
        bike.datum.z > 3.8 && bike.datum.z + FRONT_AXLE_Z + WHEEL_RADIUS < 5.1,
        "datum {}",
        bike.datum
    );
    assert!(
        bike.datum.y.abs() < 0.08 && bike.speed.abs() < 0.10,
        "wall impact {} at {}",
        bike.speed,
        bike.datum
    );
}

#[test]
fn both_tires_stay_on_a_triangle_road_while_mounting_and_pedalling() {
    let start = DVec3::new(1526.43, 38.93, -2178.25);
    let yaw = 1.34;
    let corner = |x, z| (start + DVec3::new(x, 0.012 * x + 0.028 * z, z)).to_array();
    let [a, b, c, d] = [
        corner(-90.0, -90.0),
        corner(-90.0, 90.0),
        corner(90.0, 90.0),
        corner(90.0, -90.0),
    ];
    let part = eo_player::world::DeckPart {
        walk: vec![[a, b, c], [a, c, d]],
        ..Default::default()
    };
    let scene = BuildingSet::empty().with_decks(eo_player::world::Decks {
        parts: vec![part],
        ..Default::default()
    });
    let mut w = CollisionWorld::new(Arc::new(Ground(0.0)), Arc::new(scene), 1);
    w.load_blocking(start, 60.0);
    let side = start + glam::DQuat::from_rotation_y(yaw) * DVec3::new(0.9, 0.03, SADDLE.z);
    let mut p = Player::new(side, yaw);
    p.spawn_bicycle(&mut w, start, yaw, 0).unwrap();
    for i in 0..310 {
        p.fixed_step(
            &mut w,
            &StepInput {
                vehicle_toggle: i == 90,
                keyboard_forward: i >= 155,
                ..Default::default()
            },
        );
        if i < 30 {
            continue;
        }
        let bike = &p.bicycles[0];
        for z in [FRONT_AXLE_Z, eo_player::bicycle::REAR_AXLE_Z] {
            let hub = bike.datum + bike.rotation() * DVec3::new(0.0, WHEEL_RADIUS, z);
            let road = w.surface_below(hub.x, hub.z, hub.y + 0.55);
            let gap = hub.y - WHEEL_RADIUS - road;
            assert!(
                gap.abs() < 0.035,
                "step {i} axle {z} gap {gap} datum {:?}",
                bike.datum
            );
        }
    }
    assert_eq!(p.mode, Mode::Cycling(0));
}

#[test]
fn spawn_fits_both_tires_on_grade_and_checks_clearance_at_the_requested_level() {
    let (mut p, mut w) = scene(0.12);
    assert!((p.bicycles[0].pitch - 0.12f64.atan()).abs() < 0.015);
    assert!(
        p.spawn_bicycle(&mut w, DVec3::new(5.0, 12.0, 0.0), 0.0, 0)
            .is_none()
    );
    assert_eq!(
        p.spawn_bicycle(&mut w, DVec3::new(-5.0, 0.0, 0.0), 0.0, 0x884422ff),
        Some(1)
    );
    assert_eq!(p.bicycles[1].paint, 0x884422ff);
    let mut map = ActionMap::default();
    keys(&mut p, &mut w, &mut map, &["KeyF"], 1);
    keys(&mut p, &mut w, &mut map, &[], 70);
    keys(&mut p, &mut w, &mut map, &["KeyW", "ShiftLeft"], 240);
    let bike = &p.bicycles[0];
    assert!(
        bike.datum.z > 1.5 && bike.pitch > 0.09,
        "grade {} at {}",
        bike.pitch,
        bike.datum
    );
    assert!((bike.datum.y - 0.12 * bike.datum.z).abs() < 0.08);
    assert!(p.bicycles[1].datum.x < -4.8);
}

#[test]
fn releasing_the_brake_allows_hill_rollback_and_the_brake_holds_again() {
    let (mut p, mut w) = scene(0.14);
    let mut map = ActionMap::default();
    keys(&mut p, &mut w, &mut map, &["KeyF", "KeyS"], 70);
    let start = p.bicycles[0].datum;
    assert_eq!(p.bicycle_rider().unwrap().mount_fraction, 1.0);
    keys(&mut p, &mut w, &mut map, &[], 120);
    assert!(p.bicycles[0].datum.z < start.z - 1.0 && p.bicycles[0].speed < -1.0);
    assert_eq!(p.bicycles[0].crank_angle, 0.0);
    keys(&mut p, &mut w, &mut map, &["KeyS"], 150);
    let stopped = p.bicycles[0].datum;
    keys(&mut p, &mut w, &mut map, &["KeyS"], 120);
    assert!(p.bicycles[0].speed.abs() < 0.05 && p.bicycles[0].datum.distance(stopped) < 0.07);
}

#[test]
fn dismount_uses_a_clear_side_and_stays_on_if_both_sides_are_blocked() {
    let (mut p, mut w) = scene(0.0);
    let mut map = ActionMap::default();
    mount(&mut p, &mut w, &mut map);
    wall(&mut w, [0.82, 1.0, SADDLE.z as f32], [0.10, 1.0, 0.46]);
    keys(&mut p, &mut w, &mut map, &["KeyF"], 1);
    assert_eq!(p.bicycle_rider().unwrap().side, -1.0);
    keys(&mut p, &mut w, &mut map, &[], 60);
    assert_eq!(p.mode, Mode::OnFoot);
    assert!(p.character.feet().x < -0.6);
    keys(&mut p, &mut w, &mut map, &["KeyF"], 1);
    keys(&mut p, &mut w, &mut map, &[], 65);
    wall(&mut w, [-0.82, 1.0, SADDLE.z as f32], [0.10, 1.0, 0.46]);
    keys(&mut p, &mut w, &mut map, &["KeyF"], 1);
    assert_eq!(p.bicycle_rider().unwrap().mount_fraction, 1.0);
    keys(&mut p, &mut w, &mut map, &[], 60);
    assert_eq!(p.mode, Mode::Cycling(0));
}

#[test]
fn short_f_tap_and_held_inputs_share_one_fixed_step_timeline() {
    fn run(chunk: f64, frames: usize) -> (DVec3, f64, f64, f64) {
        let (mut p, mut w) = scene(0.0);
        let tap = StepInput {
            vehicle_toggle: true,
            ..Default::default()
        };
        assert_eq!(p.advance(&mut w, &tap, 0.25 * FIXED_STEP_S), 0);
        assert_eq!(p.mode, Mode::OnFoot);
        p.advance(&mut w, &StepInput::default(), 0.75 * FIXED_STEP_S);
        assert_eq!(p.mode, Mode::Cycling(0));
        let ride = StepInput {
            keyboard_forward: true,
            steer: 0.4,
            ..Default::default()
        };
        for _ in 0..frames {
            p.advance(&mut w, &ride, chunk * FIXED_STEP_S);
        }
        let bike = &p.bicycles[0];
        (bike.datum, bike.speed, bike.crank_angle, bike.yaw)
    }
    let at_30 = run(2.0, 150);
    let at_120 = run(0.5, 600);
    assert_eq!(at_30, at_120);
    assert!(at_30.1 > 2.8);
}

#[test]
fn a_parked_bicycle_waits_for_its_floor_to_stream_back() {
    let (mut p, mut w) = scene(0.0);
    for _ in 0..30 {
        p.fixed_step(&mut w, &StepInput::default());
    }
    let parked = p.bicycles[0].datum;
    let other = DVec3::new(800.0, 0.0, 800.0);
    p.character.teleport_feet(other);
    w.load_blocking(other, 80.0);
    for _ in 0..48 {
        w.pump(other);
    }
    assert!(!w.is_resident(parked.x, parked.z));
    for _ in 0..120 {
        p.fixed_step(&mut w, &StepInput::default());
    }
    assert!(p.bicycles[0].datum.distance(parked) < 0.01);
    p.character.teleport_feet(parked + DVec3::X * 0.85);
    w.load_blocking(parked, 80.0);
    for _ in 0..15 {
        p.fixed_step(&mut w, &StepInput::default());
    }
    assert_eq!(p.nearby_bicycle(&w), Some(0));
    assert!(w.physics.bodies[p.bicycles[0].body].is_enabled());
}

#[test]
fn leaving_a_pier_releases_the_rider_to_swim() {
    struct Bay;
    impl GroundProvider for Bay {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            -5.0
        }
        fn water_column(&self, _: f64, _: f64) -> Option<(f64, f64)> {
            Some((-5.0, 0.0))
        }
    }
    let mut w = CollisionWorld::new(Arc::new(Bay), Arc::new(BuildingSet::empty()), 1);
    w.load_blocking(DVec3::ZERO, 50.0);
    w.physics.insert_collider(
        ColliderBuilder::cuboid(2.0, 0.2, 4.0)
            .translation([0.0, 0.1, 0.0].into())
            .collision_groups(InteractionGroups::new(
                layer::STREET,
                Group::ALL,
                InteractionTestMode::And,
            )),
        None,
    );
    w.physics.detect_collisions(&(), &());
    let mut p = Player::new(DVec3::new(0.9, 0.3, SADDLE.z), 0.0);
    assert_eq!(p.spawn_bicycle(&mut w, DVec3::Y * 0.3, 0.0, 0), Some(0));
    assert!(
        p.spawn_bicycle(&mut w, DVec3::new(5.0, -5.0, 0.0), 0.0, 0)
            .is_none()
    );
    let mut map = ActionMap::default();
    mount(&mut p, &mut w, &mut map);
    keys(&mut p, &mut w, &mut map, &["KeyW"], 450);
    assert_eq!(
        p.mode,
        Mode::OnFoot,
        "bike {}, player {}",
        p.bicycles[0].datum,
        p.character.feet()
    );
    assert!(p.is_swimming(&w));
}
