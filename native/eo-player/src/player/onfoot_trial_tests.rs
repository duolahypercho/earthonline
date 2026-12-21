use super::*;
use crate::world::{BuildingSet, GroundProvider, SurfaceMesh, TileKey};
use std::sync::Arc;

struct FlatGround;
impl GroundProvider for FlatGround {
    fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
    fn surface_tile(&self, _: TileKey) -> Option<SurfaceMesh> { None }
}

fn fixture() -> (Player, CollisionWorld) {
    let mut world = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 40.);
    let mut p = Player::new(DVec3::ZERO, 0.32);
    for _ in 0..4 {
        p.fixed_step(&mut world, &StepInput::default());
    }
    assert!(p.character.grounded);
    (p, world)
}

#[test]
fn stationary_onfoot_trial_preserves_owner_and_vehicle_timeline() {
    let (mut p, mut world) = fixture();
    p.spawn_vehicle(&mut world, -6., 0., 0.);
    p.step_blend = true;
    p.pitch = 0.11;
    p.facing_yaw = -0.24;
    let owner = p.character.state();
    let owner_cam = p.camera(&world, 0., 16. / 9.);
    let owner_feet = p.character.feet();
    let original_accumulator = p.accumulator_s();
    let original_ticks = p.ticks;
    let anchor = p.arm_on_foot_trial(&world).expect("idle grounded trial");
    assert!(p.on_foot_trial_active());
    assert!(p.arm_on_foot_trial(&world).is_none());
    assert_eq!(p.character.feet(), owner_feet);
    assert_eq!(p.facing_yaw, p.yaw);
    assert_eq!(p.accumulator_s(), original_accumulator);
    assert_eq!(p.ticks, original_ticks);
    let input = StepInput { move_y: 0.75, ..Default::default() };
    for _ in 0..30 {
        assert_eq!(p.advance(&mut world, &input, tuning::FIXED_STEP_S), 1);
        assert_eq!(p.drawn_feet(), p.character.feet());
    }
    assert!(p.character.feet().distance(owner_feet) > 0.1);
    let tick_after = p.ticks;
    let accumulator_after = p.accumulator_s();
    let vehicles = p.state(&world).vehicles;
    assert!(p.restore_on_foot_trial(&world, anchor));
    assert!(!p.on_foot_trial_active());
    assert_eq!(p.character.state(), owner);
    assert_eq!(p.drawn_feet(), owner_feet);
    assert_eq!(p.yaw, 0.32);
    assert_eq!(p.pitch, 0.11);
    assert_eq!(p.facing_yaw, -0.24);
    assert_eq!(p.ticks, tick_after);
    assert_eq!(p.accumulator_s(), accumulator_after);
    assert_eq!(p.state(&world).vehicles, vehicles);
    let back = p.camera(&world, 0., 16. / 9.);
    assert!(back.eye.distance(owner_cam.eye) < 1e-6);
    assert!(back.forward.distance(owner_cam.forward) < 1e-6);
}

#[test]
fn onfoot_trial_steps_match_despite_distinct_substep_remainders() {
    let (mut a, mut wa) = fixture();
    let (mut b, mut wb) = fixture();
    a.step_blend = true;
    b.step_blend = true;
    assert_eq!(a.advance(&mut wa, &StepInput::default(), tuning::FIXED_STEP_S * 0.25), 0);
    assert_eq!(b.advance(&mut wb, &StepInput::default(), tuning::FIXED_STEP_S * 0.75), 0);
    assert_ne!(a.accumulator_s(), b.accumulator_s());
    let anchor_a = a.arm_on_foot_trial(&wa).unwrap();
    let anchor_b = b.arm_on_foot_trial(&wb).unwrap();
    let input = StepInput { move_y: 0.75, ..Default::default() };
    for _ in 0..30 {
        assert_eq!(a.advance(&mut wa, &input, tuning::FIXED_STEP_S), 1);
        assert_eq!(b.advance(&mut wb, &input, tuning::FIXED_STEP_S), 1);
        assert_eq!(a.drawn_feet(), b.drawn_feet());
        assert_eq!(a.facing_yaw, b.facing_yaw);
    }
    assert!(!a.restore_on_foot_trial(&wa, anchor_b));
    assert!(a.on_foot_trial_active());
    assert!(a.restore_on_foot_trial(&wa, anchor_a));
    b.cancel_on_foot_trial();
    assert!(!b.on_foot_trial_active());
}

#[test]
fn onfoot_trial_rejects_pending_input_floating_or_occupied_capsule() {
    let (mut p, mut world) = fixture();
    p.pending_jump = true;
    assert!(p.arm_on_foot_trial(&world).is_none());
    p.clear_pending_taps();
    p.character.support_velocity = DVec3::new(f64::NAN, 0., 0.);
    assert!(p.arm_on_foot_trial(&world).is_none());
    p.character.support_velocity = DVec3::ZERO;
    p.character.grounded = false;
    assert!(p.arm_on_foot_trial(&world).is_none());
    p.character.grounded = true;
    let anchor = p.arm_on_foot_trial(&world).unwrap();
    let origin = anchor.feet;
    p.character.stand_at(origin + DVec3::X);
    p.character.grounded = true;
    // Register a real static collider in the old capsule's space.
    world.physics.colliders.insert(ColliderBuilder::cuboid(0.4, 0.6, 0.4)
        .translation(Vector::new(origin.x as f32, origin.y as f32 + 0.9, origin.z as f32))
        .collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And))
        .build());
    world.physics.detect_collisions(&(), &());
    let before = p.character.position;
    assert!(!p.restore_on_foot_trial(&world, anchor));
    assert_eq!(p.character.position, before);
    assert!(!p.on_foot_trial_active());
}

#[test]
fn onfoot_trial_restore_rejects_and_preserves_pending_local_input() {
    let (mut p, world) = fixture();
    let anchor = p.arm_on_foot_trial(&world).unwrap();
    p.pending_jump = true;
    let before = p.character.state();
    assert!(!p.restore_on_foot_trial(&world, anchor));
    assert!(p.has_pending_local_taps());
    assert_eq!(p.character.state(), before);
    assert!(!p.on_foot_trial_active());
}
