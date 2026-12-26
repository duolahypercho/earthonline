//! Tyre marks, smoke and dust come from sliding tyres only, by surface, from fixed pools.
use super::*;
use eo_player::tyre_marks::{MARKS, PUFFS, PuffKind, TyreMarks};

fn run(ground: Arc<dyn GroundProvider>, seconds: f64, speed: f32, input: StepInput, wet: f64) -> TyreMarks {
    let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 200.0);
    let mut player = Player::new(DVec3::ZERO, 0.0);
    player.vehicles.push(Vehicle::spawn(&mut world, TrafficModel::Road(VehicleModel::Sedan).reference(), DVec3::ZERO, 0.0));
    player.enter_vehicle(0);
    for _ in 0..90 {
        player.fixed_step(&mut world, &StepInput { brake: 1.0, ..Default::default() });
    }
    world.physics.bodies[player.vehicles[0].body].set_linvel([0.0, 0.0, speed].into(), true);
    let mut marks = TyreMarks::default();
    for _ in 0..(seconds * 60.0) as usize {
        player.fixed_step(&mut world, &input);
        marks.step(&world, 0, &player.vehicles[0], wet, eo_player::tuning::FIXED_STEP_S);
    }
    marks
}

#[test]
fn marks_come_from_sliding_tyres_by_surface() {
    let _lock = settings_lock();
    settings::set_tyre_slip(true);
    settings::set_drive_feel(true);
    let road = || Arc::new(Paved) as Arc<dyn GroundProvider>;
    let rolling = run(road(), 3.0, 20.0, StepInput { throttle: 0.2, ..Default::default() }, 0.0);
    let turn = StepInput { handbrake: true, steer: 1.0, ..Default::default() };
    let slide = run(road(), 3.0, 20.0, turn, 0.0);
    let wet = run(road(), 3.0, 20.0, turn, 1.0);
    let grass = run(Arc::new(Flat), 3.0, 15.0, StepInput { throttle: 0.5, ..Default::default() }, 0.0);
    let kinds = |m: &TyreMarks, k| m.puffs().iter().filter(|p| p.kind == k).count();
    println!(
        "marks: rolling {} and {} puffs; handbrake turn {} and {} smoke; wet {}; grass {} and {} dust",
        rolling.marks().len(), rolling.puffs().len(), slide.marks().len(), kinds(&slide, PuffKind::Smoke), wet.marks().len(), grass.marks().len(), kinds(&grass, PuffKind::Dust)
    );
    assert!(rolling.marks().is_empty() && rolling.puffs().is_empty(), "a rolling tyre leaves nothing");
    assert!(!slide.marks().is_empty() && kinds(&slide, PuffKind::Smoke) > 0 && kinds(&slide, PuffKind::Dust) == 0);
    assert!(wet.marks().is_empty() && wet.puffs().is_empty(), "none on a wet road");
    assert!(grass.marks().is_empty() && kinds(&grass, PuffKind::Dust) > 0, "dust and no rubber off the road");
    assert!(slide.marks().len() <= MARKS && slide.puffs().len() <= PUFFS);
}

/// A part lying in the road is solid while it is named, and gone when it is not.
#[test]
fn marks_loose_boxes_are_solid_while_named() {
    let _lock = settings_lock();
    let mut world = CollisionWorld::new(Arc::new(Paved), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 60.0);
    let mut boxes = eo_player::loose_boxes::LooseBoxes::default();
    let hit = |w: &CollisionWorld| w.raycast(DVec3::new(0.0, 2.0, 5.0), DVec3::NEG_Y, 4.0, eo_player::world::layer::WORLD, None).is_some_and(|h| h.point.y > 0.05);
    world.step_physics();
    assert!(!hit(&world));
    boxes.sync(&mut world, [(1, DVec3::new(0.0, 0.05, 5.0), glam::DQuat::IDENTITY, DVec3::new(0.5, 0.05, 0.7))]);
    world.step_physics();
    assert!(hit(&world) && boxes.len() == 1);
    boxes.sync(&mut world, []);
    world.step_physics();
    assert!(!hit(&world) && boxes.is_empty());
}
