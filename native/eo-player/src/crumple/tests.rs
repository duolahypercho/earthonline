use crate::crash_marks::{Dent, Uneven, folded_offsets};
use crate::damage::{DamageMode, PLAYER_KEY};
use crate::vehicle::{VehicleConfig, VehicleModel};
use crate::world::layer;
use crate::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::DVec3;
use rapier3d::prelude::*;
use std::sync::Arc;

struct Flat;

impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

/// The wall's face, m ahead of the car's middle.
const WALL_Z: f64 = 6.0;

struct Scene {
    world: CollisionWorld,
    player: Player,
}

impl Scene {
    /// The player's sedan at rest on flat ground, facing +z.
    fn new(crumple: Option<bool>) -> Self {
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 60.0);
        world.damage.set_mode(DamageMode::Record);
        world.damage.crumple.force = crumple;
        let mut scene = Self { world, player: Player::new(DVec3::new(-5.0, 0.0, 0.0), 0.0) };
        scene.car(DVec3::ZERO, 0.0);
        scene.player.enter_vehicle(0);
        scene.run(60, |_, _| {});
        scene
    }

    fn car(&mut self, at: DVec3, yaw: f64) {
        let sedan = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
        self.player.spawn_vehicle_with_config(&mut self.world, sedan, at, yaw);
    }

    fn wall(&mut self) {
        let wall = ColliderBuilder::cuboid(8.0, 1.5, 0.5).translation(Vector::new(0.0, 1.5, WALL_Z as f32 + 0.5));
        self.world.physics.insert_collider(wall.collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And)), None);
    }

    fn go(&mut self, car: usize, kmh: f64) {
        let body = &mut self.world.physics.bodies[self.player.vehicles[car].body];
        let v = *body.rotation() * Vector::Z * (kmh / 3.6) as f32;
        body.set_linvel(v, true);
    }

    fn run(&mut self, steps: usize, mut see: impl FnMut(usize, &Self)) {
        for k in 0..steps {
            self.player.fixed_step(&mut self.world, &StepInput::default());
            see(k, self);
        }
    }

    fn speed(&self, car: usize) -> DVec3 {
        DVec3::from(self.world.physics.bodies[self.player.vehicles[car].body].linvel().to_array().map(f64::from))
    }

    /// How far the car's box is in the wall.
    fn past(&self) -> f64 {
        self.player.vehicles[0].datum(&self.world).z + self.player.vehicles[0].spec.length / 2.0 - WALL_Z
    }

    fn dent(&self) -> f64 {
        self.world.damage.book.get(PLAYER_KEY).map_or(0.0, |r| r.dents.iter().map(|d| d.depth_m).fold(0.0, f64::max))
    }
}

/// The published figures are Docs/VEHICLE-PHYSICS.md's, "What a crash should do".
#[test]
fn a_wall_folds_a_car_and_gives_it_back_as_measured() {
    for (kmh, crush, bounce) in [(15.0, None, [0.24, 0.38]), (40.0, Some(0.27), [0.13, 0.31]), (48.0, Some(0.37), [0.11, 0.22]), (56.0, Some(0.47), [0.11, 0.21])] {
        let mut scene = Scene::new(Some(true));
        scene.wall();
        scene.go(0, kmh);
        let (mut deepest, mut rise, mut slowing, mut shown) = (0.0f64, 0.0f64, 0, None);
        let (mut hit, mut hit_mps, mut back) = (None, 0.0, 0.0f64);
        let mut last = kmh / 3.6;
        scene.run(90, |k, s| {
            let v = s.speed(0).z;
            if hit.is_none() && s.past() > 0.0 {
                (hit, hit_mps) = (Some(k), last);
            }
            slowing += usize::from(last - v > 1.0);
            last = v;
            deepest = deepest.max(s.past());
            rise = rise.max(s.player.vehicles[0].datum(&s.world).y);
            back = back.min(v);
            if shown.is_none() && s.dent() > 0.0 {
                shown = Some(k);
            }
        });
        let (hit, dent, bounced) = (hit.expect("it reaches the wall"), scene.dent(), -back / hit_mps);
        println!("{kmh} km/h: {deepest:.3} m in, dent {dent:.3} m, back {bounced:.3}, up {rise:.3} m, slows over {slowing} steps");
        if let Some(crush) = crush {
            assert!((dent - crush).abs() < 0.06, "{kmh} km/h: a dent of {dent:.3} m, {crush} measured");
            assert!((deepest - dent).abs() < 0.08, "{kmh} km/h: folded {deepest:.3} m, dented {dent:.3} m");
            assert!(slowing >= 2, "{kmh} km/h: stopped at once");
        }
        assert!((bounce[0]..bounce[1]).contains(&bounced), "{kmh} km/h: gives back {bounced:.3}");
        assert!(rise < 0.12, "{kmh} km/h: up {rise:.3} m");
        assert!(shown.is_some_and(|k| k <= hit + 3), "{kmh} km/h: hit at step {hit}, dented at {shown:?}");
    }
}

#[test]
fn a_dent_is_where_the_car_was_hit_and_as_wide() {
    // What it hits, from and to across the car, m, and how far off that middle the dent may be.
    let hit = |from: f64, to: f64, round: bool| {
        let mut scene = Scene::new(Some(true));
        let half = (to - from) / 2.0;
        let shape = if round { ColliderBuilder::cylinder(3.0, half as f32) } else { ColliderBuilder::cuboid(half as f32, 1.5, 0.5) };
        let deep = if round { half } else { 0.5 };
        let at = Vector::new((from + half) as f32, 1.5, (WALL_Z + deep) as f32);
        scene.world.physics.insert_collider(shape.translation(at).collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And)), None);
        scene.go(0, 40.0);
        scene.run(40, |_, _| {});
        scene.world.damage.book.get(PLAYER_KEY).expect("dented").dents[0]
    };
    let side = Scene::new(None).player.vehicles[0].spec.width / 2.0;
    let [whole, left, right, pole] = [hit(-8.0, 8.0, false), hit(0.2, 8.0, false), hit(-8.0, -0.2, false), hit(0.25, 0.55, true)];
    println!("half the car is {side:.2} m: dents at {:.2}, {:.2}, {:.2}, {:.2} m across, reaching {:.2}, {:.2}, {:.2}, {:.2} m", whole.point.x, left.point.x, right.point.x, pole.point.x, whole.radius_m, left.radius_m, right.radius_m, pole.radius_m);
    let half = (0.2 + side) / 2.0;
    for (dent, at) in [(whole, 0.0), (left, half), (right, -half), (pole, 0.4)] {
        assert!((dent.point.x - at).abs() < 0.12, "at {:.2} m across, hit at {at:.2}", dent.point.x);
    }
    assert!(pole.radius_m < left.radius_m && left.radius_m < whole.radius_m);
    assert!(pole.depth_m > left.depth_m && left.depth_m > whole.depth_m, "{} {} {}", pole.depth_m, left.depth_m, whole.depth_m);
}

/// A car folds up to 0.7 m into what it hits, and a thrown person has no contacts foreseen
/// (people_contact.rs `off_feet`): neither comes out behind a wall thinner than that.
#[test]
fn nothing_goes_through_a_thin_wall() {
    use crate::people_contact::{WalkerTarget, WalkingBodies};
    let mut through = vec![];
    for mesh in [false, true] {
        for thick in [0.02, 0.1] {
            let wall = |s: &mut Scene| {
                let half = Vector::new(8.0, 1.5, (thick / 2.0) as f32);
                let shape = if mesh {
                    let (points, faces) = Cuboid::new(half).to_trimesh();
                    ColliderBuilder::trimesh(points, faces).unwrap()
                } else {
                    ColliderBuilder::cuboid(half.x, half.y, half.z)
                };
                let at = Vector::new(0.0, 1.5, (WALL_Z + thick / 2.0) as f32);
                s.world.physics.insert_collider(shape.translation(at).friction(0.6).collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And)), None);
            };
            for kmh in [50.0, 100.0, 200.0] {
                for folds in [false, true] {
                    let mut scene = Scene::new(Some(folds));
                    wall(&mut scene);
                    scene.go(0, kmh);
                    let mut deepest = f64::NEG_INFINITY;
                    scene.run(120, |_, s| deepest = deepest.max(s.past()));
                    let case = format!("mesh {mesh} {thick} m, car at {kmh} km/h, folds {folds}: {deepest:.2} m past its face, then {:.2} m", scene.past());
                    println!("{case}");
                    if deepest > 0.9 || scene.past() > 0.1 {
                        through.push(case);
                    }
                }
                // Someone 1.2 m before the wall.
                let mut scene = Scene::new(Some(true));
                wall(&mut scene);
                scene.go(0, kmh);
                let feet = [0.0, 0.0, WALL_Z as f32 - 1.2];
                let target = WalkerTarget { id: 7, model: 1, feet, drawn: feet, scale: 1.0, heading: 1.57, phase: 0.0, stride_m: 1.2, speed: 0.0 };
                let mut far = f64::NEG_INFINITY;
                for _ in 0..180 {
                    WalkingBodies::sync(&mut scene.world, [target]);
                    scene.player.fixed_step(&mut scene.world, &StepInput { brake: 1.0, ..Default::default() });
                    // They have a body once the car is near.
                    let Some(body) = scene.world.walking_bodies.body_handle(7) else { continue };
                    far = far.max(f64::from(scene.world.physics.bodies[body].translation().z) - WALL_Z);
                }
                assert!(far > -1.1, "nobody was struck: {far:.2} m");
                let case = format!("mesh {mesh} {thick} m, a person struck at {kmh} km/h: their middle {far:.2} m past its face");
                println!("{case}");
                if far > 0.0 {
                    through.push(case);
                }
            }
        }
    }
    assert!(through.is_empty(), "{through:#?}");
}

#[test]
fn two_cars_meeting_half_over_half_turn_and_stay_down() {
    let mut scene = Scene::new(Some(true));
    scene.car(DVec3::new(0.9, 0.0, 9.0), std::f64::consts::PI);
    scene.run(30, |_, _| {});
    scene.go(0, 50.0);
    scene.go(1, 50.0);
    let (mut rise, mut level) = (0.0f64, 1.0f64);
    scene.run(150, |_, s| {
        for car in &s.player.vehicles {
            rise = rise.max(car.datum(&s.world).y);
            level = level.min((car.pose(&s.world).1 * DVec3::Y).y);
        }
    });
    let lean = level.acos().to_degrees();
    let turned: Vec<f64> = scene.player.vehicles.iter().map(|c| c.yaw(&scene.world).to_degrees()).collect();
    println!("up {rise:.3} m, leaning {lean:.1} degrees, facing {turned:.0?}");
    assert!(rise < 0.15 && lean < 10.0, "up {rise:.3} m, leaning {lean:.1} degrees");
    assert!(turned[0].abs() > 5.0 && (turned[1].abs() - 180.0).abs() > 5.0, "both turn: {turned:?}");
    let uneven = Uneven { lean: 0.09, bow: 0.19, point: 0.05 };
    let folded = [0, 1].map(|k| {
        let dent = Dent { point: DVec3::ZERO, ..scene.world.damage.book.get(PLAYER_KEY | k).expect("dented").dents[0] };
        let across: Vec<[f32; 3]> = (-4..=4).map(|x| [x as f32 * 0.1, 0.0, 0.0]).collect();
        folded_offsets(&across, &[dent], &uneven).iter().map(|o| o[2]).collect::<Vec<_>>()
    });
    let unlike = folded[0].iter().zip(&folded[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(unlike > 0.01, "two cars in one crash fold alike: {folded:?}");
}

#[test]
fn a_folded_front_stands_where_it_is_drawn_and_folds_no_further_for_a_nudge() {
    let mut scene = Scene::new(Some(true));
    scene.wall();
    scene.go(0, 50.0);
    // The crash is over and its dent has settled.
    scene.run(150, |_, _| {});
    let dent = scene.dent();
    assert!(dent > 0.3, "{dent}");
    let mut closest = f64::NEG_INFINITY;
    for _ in 0..240 {
        scene.go(0, 5.0);
        scene.run(1, |_, _| {});
        closest = closest.max(scene.past());
    }
    println!("dent {dent:.3} m, then {:.3} m, {closest:.3} m in", scene.dent());
    assert!(closest > 0.15, "a gap before the folded front: {closest:.3} m");
    assert!(scene.dent() < dent + 0.03, "{} from {dent}", scene.dent());
}

#[test]
fn a_car_repaired_while_it_folds_starts_whole() {
    let mut scene = Scene::new(Some(true));
    scene.wall();
    scene.go(0, 50.0);
    scene.run(25, |_, _| {});
    assert!(scene.dent() > 0.2, "still folding, and shown: {}", scene.dent());
    let of = |s: &Scene| s.world.damage.book.get(PLAYER_KEY).map_or(vec![], |r| r.dents.clone());
    assert_eq!(of(&scene).len(), 1);
    scene.world.damage.book.repair(PLAYER_KEY);
    scene.run(120, |_, _| {});
    assert_eq!(of(&scene), [], "nothing of it comes back");
    let there = scene.player.vehicles[0].datum(&scene.world).z;
    for hit in 1..=2 {
        let put = |s: &mut Scene| {
            let body = &mut s.world.physics.bodies[s.player.vehicles[0].body];
            let at = body.translation();
            body.set_translation(Vector::new(at.x, at.y, (WALL_Z - 6.0) as f32), true);
        };
        put(&mut scene);
        scene.go(0, 30.0 + 12.0 * hit as f64);
        scene.run(150, |_, _| {});
        assert!((1..=hit).contains(&of(&scene).len()), "hit {hit} from {there:.1}: {:?}", of(&scene));
    }
}

#[test]
fn switched_off_again_a_crash_is_the_one_it_always_was() {
    let crash = |was_on: bool| {
        let mut scene = Scene::new(was_on.then_some(true));
        scene.world.damage.crumple.force = Some(false);
        scene.wall();
        scene.car(DVec3::new(-20.0, 0.0, 0.0), 0.0);
        scene.run(2, |_, _| {});
        scene.go(0, 50.0);
        let mut way = vec![];
        scene.run(90, |_, s| way.push(s.player.vehicles[0].pose(&s.world)));
        way
    };
    assert_eq!(crash(true), crash(false));
}
