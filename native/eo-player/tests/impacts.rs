//! The strikes and scrapes the crash sound is made of (`--crash-sound`).
use eo_data::material_live::LiveRecords;
use eo_data::scoped::Layer;
use eo_player::damage::PRESS_SPEED_MPS;
use eo_player::impacts::{Contacts, Impact, Impacts, Struck, set_contacts, set_crash_sound};
use eo_player::tuning::FIXED_STEP_S;
use eo_player::world::layer;
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::DVec3;
use rapier3d::prelude::*;
use std::sync::{Arc, Mutex, MutexGuard};

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

/// The switch is one for the process: the tests here take turns.
static TURN: Mutex<()> = Mutex::new(());

pub fn on() -> MutexGuard<'static, ()> {
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    set_crash_sound(true);
    turn
}

/// A sedan at the origin facing +Z, at rest on its springs, driven by the player.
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

fn wall(world: &mut CollisionWorld, half: [f32; 3], at: [f32; 3], yaw: f32) {
    let groups = InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And);
    world.physics.insert_collider(
        ColliderBuilder::cuboid(half[0], half[1], half[2]).translation(Vector::from_array(at)).rotation(Vector::Y * yaw).collision_groups(groups),
        None,
    );
}

fn launch(world: &mut CollisionWorld, player: &Player, car: usize, v: [f32; 3]) {
    world.physics.bodies[player.vehicles[car].body].set_linvel(v.into(), true);
}

fn frame(impacts: &mut Impacts, player: &mut Player, world: &mut CollisionWorld, dt: f64) {
    impacts.advance(player, world, StepInput::default(), dt, |player, world, input, dt| {
        player.advance(world, &input, dt);
    });
}

#[test]
fn a_wall_is_struck_once_with_the_momentum_the_car_lost() {
    let _turn = on();
    for rate in [30.0, 60.0, 144.0] {
        let (mut world, mut player, car) = sedan();
        wall(&mut world, [10.0, 3.0, 0.5], [0.0, 3.0, 12.0], 0.0);
        launch(&mut world, &player, car, [0.0, 0.0, 14.0]);
        let mut impacts = Impacts::default();
        let mut hits: Vec<Impact> = vec![];
        let speed = |world: &CollisionWorld, player: &Player| f64::from(world.physics.bodies[player.vehicles[car].body].linvel().z);
        let mass = f64::from(world.physics.bodies[player.vehicles[car].body].mass());
        // The speed on the last frame clear of the wall, and at the frame the hit came out.
        let (mut before, mut after) = (0.0, 0.0);
        for _ in 0..(3.0 * rate) as usize {
            let now = speed(&world, &player);
            if hits.is_empty() && now > 10.0 {
                before = now;
            }
            frame(&mut impacts, &mut player, &mut world, 1.0 / rate);
            if hits.is_empty() && !impacts.hits().is_empty() {
                after = speed(&world, &player);
            }
            hits.extend(impacts.hits());
        }
        assert_eq!(hits.len(), 1, "{rate} Hz: {hits:?}");
        let (hit, lost) = (hits[0], mass * (before - after));
        println!("{rate} Hz: closing {:.2} m/s, impulse {:.0} N s, momentum lost {lost:.0} N s", hit.closing_mps, hit.impulse_ns);
        assert!((hit.impulse_ns / lost - 1.0).abs() < 0.05, "{rate} Hz: {} against {lost}", hit.impulse_ns);
        assert!((13.0..14.1).contains(&hit.closing_mps) && hit.struck == Struck::Building);
        assert!(hit.normal.z < -0.99 && (hit.pos.z - 11.5).abs() < 0.3 && hit.pos.y > 0.0, "{hit:?}");
        assert!(impacts.scrapes().is_empty(), "it stands at the wall");
    }
}

#[test]
fn a_parked_car_and_a_kerb_make_no_sound() {
    let _turn = on();
    let (mut world, mut player, car) = sedan();
    let mut impacts = Impacts::default();
    for _ in 0..300 {
        frame(&mut impacts, &mut player, &mut world, FIXED_STEP_S);
        assert!(impacts.hits().is_empty() && impacts.scrapes().is_empty());
    }
    // Nose against a wall, engine pushing.
    wall(&mut world, [10.0, 3.0, 0.5], [0.0, 3.0, 3.2], 0.0);
    let push = StepInput { throttle: 0.3, ..Default::default() };
    let mut hits = 0;
    for _ in 0..600 {
        impacts.advance(&mut player, &mut world, push, FIXED_STEP_S, |p, w, i, dt| {
            p.advance(w, &i, dt);
        });
        hits += impacts.hits().len();
        assert!(impacts.scrapes().is_empty());
    }
    assert!(hits <= 1, "at most the first touch, not the push: {hits}");
    // Over a 15 cm kerb at 5 m/s: the wheels climb it, the body does not touch.
    let (mut world, mut player, car2) = sedan();
    assert_eq!(car, car2);
    let kerb = InteractionGroups::new(layer::STREET, Group::ALL, InteractionTestMode::And);
    world.physics.insert_collider(ColliderBuilder::cuboid(10.0, 0.075, 3.0).translation(Vector::new(0.0, 0.075, 9.0)).collision_groups(kerb), None);
    launch(&mut world, &player, car, [0.0, 0.0, 5.0]);
    for _ in 0..180 {
        frame(&mut impacts, &mut player, &mut world, FIXED_STEP_S);
        assert!(impacts.hits().is_empty(), "{:?}", impacts.hits());
    }
    assert!(player.vehicles[car].datum(&world).z > 6.0, "it reached the kerb");
}

#[test]
fn a_car_along_a_wall_strikes_once_and_then_scrapes() {
    let _turn = on();
    let (mut world, mut player, car) = sedan();
    // A wall on the left, 80 m long, turned 4 degrees into the car's way: they meet 10 m on.
    wall(&mut world, [0.5, 3.0, 40.0], [0.1, 3.0, 30.0], -0.07);
    launch(&mut world, &player, car, [0.0, 0.0, 14.0]);
    let mut impacts = Impacts::default();
    let (mut hits, mut frames, mut ids) = (vec![], 0, vec![]);
    let mut longest = 0;
    let mut run = 0;
    for _ in 0..120 {
        frame(&mut impacts, &mut player, &mut world, FIXED_STEP_S);
        hits.extend(impacts.hits().iter().copied());
        run = if impacts.scrapes().is_empty() { 0 } else { run + 1 };
        longest = longest.max(run);
        for s in impacts.scrapes() {
            frames += 1;
            ids.push(s.id);
            assert!(s.slide_mps > 1.0 && s.force_n >= 0.0);
        }
    }
    ids.dedup();
    println!("hits {hits:?}, scraping on {frames} frames, longest run {longest}, ids {ids:?}");
    assert_eq!(hits.len(), 1);
    assert!(longest >= 30, "the scrape runs on: {longest} frames");
    assert_eq!(ids, [hits[0].id], "the scrape is the strike's own pair");
    assert!(hits[0].slide_mps > 5.0 * hits[0].closing_mps);
}

/// The live settings with this one set everywhere, or as the table has them.
pub fn settings(edit: Option<(&str, f64)>) -> LiveRecords {
    let mut s = LiveRecords::default();
    s.add_settings().unwrap();
    let at = edit.map(|(name, value)| ("world".to_owned(), serde_json::from_value(serde_json::json!({ name: value })).unwrap()));
    s.set_layer(Layer { at: at.into_iter().collect(), ..Default::default() }).unwrap();
    s
}

/// (`crash/contacts`) Each speed decides what is heard, and clearing the edit restores it.
#[test]
fn an_edited_speed_changes_what_counts_as_a_strike() {
    let _turn = on();
    // The table holds what the code had before there was one.
    // (Reading a decimal may miss by the last bit of an f64; the speeds compared are f32s.)
    let table = Contacts::default();
    for (now, was) in [(table.hit_mps, 2.0 * PRESS_SPEED_MPS), (table.rehit_mps, 4.0 * PRESS_SPEED_MPS), (table.slide_mps, 0.5)] {
        assert!((now - was).abs() < 1e-12, "{now} {was}");
    }
    // Into a wall at 4 m/s and sent at it again at 2 m/s while it still leans on it; and another
    // car along the wall of `a_car_along_a_wall_strikes_once_and_then_scrapes`.
    let run = |edit: Option<(&str, f64)>| {
        set_contacts(Contacts::of(&settings(edit)).unwrap());
        let (mut world, mut player, car) = sedan();
        wall(&mut world, [40.0, 3.0, 0.5], [0.0, 3.0, 4.0], 0.0);
        let mut impacts = Impacts::default();
        let mut hits = vec![];
        for i in 0..200 {
            match i {
                0 => launch(&mut world, &player, car, [0.0, 0.0, 4.0]),
                // pressed against it all the while
                20..150 => launch(&mut world, &player, car, [0.0, 0.0, 0.5]),
                150 => launch(&mut world, &player, car, [0.0, 0.0, 2.0]),
                _ => (),
            }
            frame(&mut impacts, &mut player, &mut world, FIXED_STEP_S);
            hits.extend(impacts.hits().iter().map(|h| (i, h.closing_mps)));
        }
        let (mut world, mut player, car) = sedan();
        wall(&mut world, [0.5, 3.0, 40.0], [0.1, 3.0, 30.0], -0.07);
        launch(&mut world, &player, car, [0.0, 0.0, 14.0]);
        let mut impacts = Impacts::default();
        let mut scrapes = 0;
        for _ in 0..90 {
            frame(&mut impacts, &mut player, &mut world, FIXED_STEP_S);
            scrapes += impacts.scrapes().len();
        }
        (hits, scrapes)
    };
    let own = run(None);
    println!("by the table: hits {:?}, sliding on {} frames", own.0, own.1);
    assert!(own.0.len() == 2 && own.1 > 10);
    for (edit, hits, slides) in [("hit_mps", 1, true), ("rehit_mps", 1, true), ("slide_mps", 2, false)] {
        let value = if edit == "hit_mps" { 3.0 } else { 20.0 };
        let got = run(Some((&format!("crash/contacts.{edit}"), value)));
        println!("{edit} {value}: hits {:?}, sliding on {} frames", got.0, got.1);
        assert_eq!((got.0.len(), got.1 > 0), (hits, slides), "{edit}");
        assert_eq!(run(None), own, "{edit} is cleared");
    }
}

#[test]
fn switched_off_the_frame_is_the_players_own() {
    let _turn = on();
    set_crash_sound(false);
    let drive = |wrapped: bool| {
        let (mut world, mut player, car) = sedan();
        wall(&mut world, [10.0, 3.0, 0.5], [0.0, 3.0, 12.0], 0.0);
        launch(&mut world, &player, car, [0.3, 0.0, 14.0]);
        let mut impacts = Impacts::default();
        let mut trace = vec![];
        for i in 0..200 {
            let dt = [1.0 / 60.0, 0.031, 0.004, 0.0231][i % 4];
            let input = StepInput { throttle: 0.6, steer: 0.1, ..Default::default() };
            if wrapped {
                let mut calls = 0;
                impacts.advance(&mut player, &mut world, input, dt, |p, w, i, dt| {
                    calls += 1;
                    p.advance(w, &i, dt);
                });
                assert_eq!(calls, 1);
                assert!(impacts.hits().is_empty() && impacts.scrapes().is_empty());
            } else {
                player.advance(&mut world, &input, dt);
            }
            let b = &world.physics.bodies[player.vehicles[car].body];
            trace.push((b.translation().to_array().map(f32::to_bits), b.rotation().to_array().map(f32::to_bits), b.linvel().to_array().map(f32::to_bits), player.ticks));
        }
        trace
    };
    assert_eq!(drive(false), drive(true));
}

/// On, the world is the same too: only how the frame is cut changes, not the steps in it.
#[test]
fn listening_does_not_move_the_car() {
    let _turn = on();
    let drive = |listen: bool| {
        let (mut world, mut player, car) = sedan();
        wall(&mut world, [10.0, 3.0, 0.5], [0.0, 3.0, 12.0], 0.0);
        launch(&mut world, &player, car, [0.3, 0.0, 14.0]);
        set_crash_sound(listen);
        let mut impacts = Impacts::default();
        for _ in 0..60 {
            impacts.advance(&mut player, &mut world, StepInput { throttle: 0.6, ..Default::default() }, 2.0 / 60.0, |p, w, i, dt| {
                p.advance(w, &i, dt);
            });
        }
        let b = &world.physics.bodies[player.vehicles[car].body];
        (player.ticks, b.translation().to_array().map(f32::to_bits), b.linvel().to_array().map(f32::to_bits))
    };
    assert_eq!(drive(false), drive(true));
}

/// What a step costs with the player's car on open road and with it on a wall.
#[test]
fn reading_the_contacts_is_cheap() {
    let _turn = on();
    let (mut world, mut player, car) = sedan();
    let mut impacts = Impacts::default();
    // Turning on full lock, or pushing: awake either way.
    let input = StepInput { throttle: 0.4, steer: 1.0, ..Default::default() };
    let mut time = |world: &mut CollisionWorld, player: &mut Player, listen: bool| {
        set_crash_sound(listen);
        let t = std::time::Instant::now();
        for _ in 0..2000 {
            impacts.advance(player, world, input, FIXED_STEP_S, |p, w, i, dt| {
                p.advance(w, &i, dt);
            });
        }
        t.elapsed().as_secs_f64() * 1e6 / 2000.0
    };
    let mut report = |what: &str, world: &mut CollisionWorld, player: &mut Player| {
        let (mut off, mut on) = (f64::MAX, f64::MAX);
        for _ in 0..4 {
            off = off.min(time(world, player, false));
            on = on.min(time(world, player, true));
        }
        println!("{what}: {off:.2} us a step without, {on:.2} us with");
        on - off
    };
    report("clear", &mut world, &mut player);
    // Boxed in on four sides, so it leans on one of them.
    let at = player.vehicles[car].datum(&world).as_vec3();
    for (half, side) in [([9.0, 3.0, 0.5], [0.0, 6.0]), ([9.0, 3.0, 0.5], [0.0, -6.0]), ([0.5, 3.0, 9.0], [6.0, 0.0]), ([0.5, 3.0, 9.0], [-6.0, 0.0])] {
        wall(&mut world, half, [at.x + side[0], 3.0, at.z + side[1]], 0.0);
    }
    let more = report("against a wall", &mut world, &mut player);
    assert!(more < 100.0, "{more} us");
}

/// Any body can be watched, whatever it is made of: here a 5 t hull of two parts, with no car
/// in the world.
#[test]
fn a_body_that_is_no_car_is_heard_when_it_is_watched() {
    let _turn = on();
    for watched in [true, false] {
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 100.0);
        let mut player = Player::new(DVec3::new(30.0, 0.0, 0.0), 0.0);
        wall(&mut world, [10.0, 3.0, 0.5], [0.0, 3.0, 12.0], 0.0);
        let hull = world.physics.insert_body(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 1.5, 0.0)).gravity_scale(0.0).linvel(Vector::Z * 4.0));
        let groups = InteractionGroups::new(layer::BOAT_HULL, Group::ALL, InteractionTestMode::And);
        for x in [-1.0, 1.0] {
            let part = ColliderBuilder::cuboid(1.0, 0.5, 3.0).translation(Vector::X * x).mass(2_500.0).collision_groups(groups);
            world.physics.insert_collider(part, Some(hull));
        }
        let mut impacts = Impacts::default();
        let mut hits: Vec<Impact> = vec![];
        for _ in 0..240 {
            if watched {
                impacts.watch(hull);
            }
            frame(&mut impacts, &mut player, &mut world, FIXED_STEP_S);
            hits.extend(impacts.hits());
        }
        let after = f64::from(world.physics.bodies[hull].linvel().z);
        println!("watched {watched}: {hits:?}, left at {after:.2} m/s");
        assert_eq!(hits.len(), usize::from(watched));
        if let [hit] = hits[..] {
            assert!(hit.body == hull && (hit.closing_mps - 4.0).abs() < 0.05);
            let lost = 5_000.0 * (4.0 - after);
            assert!((hit.impulse_ns / lost - 1.0).abs() < 0.05, "{} against {lost}", hit.impulse_ns);
        }
    }
}
