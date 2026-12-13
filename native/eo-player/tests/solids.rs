//! The drawn solids besides the ground, the street and the prisms (solids.rs)
//! collide as drawn: a capsule cannot walk through a landmark's mesh, a prop's
//! box or a kit stoop's cheek, and climbs a stoop's treads; a car's chassis
//! stops at a prop and at a landmark's wall; the solids are told apart from
//! the ground (`collider_kind`); a late source's tiles are cooked again once it
//! arrives.

use eo_player::solids::{LateSolids, MeshSolids, SolidBox, SolidSource, TileSolids};
use eo_player::world::{BuildingSet, CollisionWorld, GroundProvider, TileKey};
use eo_player::{Mode, Player, StepInput};
use glam::DVec3;
use std::sync::Arc;

struct Flat;

impl GroundProvider for Flat {
    fn ground_y(&self, _x: f64, _z: f64) -> f64 {
        0.0
    }
}

/// A closed box mesh (its six faces) from `lo` to `hi`, as a landmark draws a shed.
fn box_mesh(lo: [f32; 3], hi: [f32; 3]) -> (Vec<f32>, Vec<u32>) {
    let mut p = vec![];
    for i in 0..8 {
        p.extend([if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] }]);
    }
    let q = |a: u32, b: u32, c: u32, d: u32| [a, b, c, a, c, d];
    let mut idx = vec![];
    for f in [q(0, 1, 3, 2), q(4, 6, 7, 5), q(0, 4, 5, 1), q(2, 3, 7, 6), q(0, 2, 6, 4), q(1, 5, 7, 3)] {
        idx.extend(f);
    }
    (p, idx)
}

/// Boxes as a source (a prop's or a kit part's).
struct Boxes(Vec<SolidBox>);

impl SolidSource for Boxes {
    fn tile(&self, key: TileKey, _: &[u32]) -> TileSolids {
        let boxes = self.0.iter().filter(|b| TileKey::of(b.center[0], b.center[2]) == key).copied().collect();
        TileSolids { boxes, ..Default::default() }
    }
}

/// Walk +x from x = 0 for `seconds`; the largest x the feet reached, the feet at the
/// end and the highest the feet stood while between `x0` and `x1`.
fn walk_east_over(world: &mut CollisionWorld, seconds: f64, x0: f64, x1: f64) -> (f64, DVec3, f64) {
    let mut player = Player::new(DVec3::new(0.0, 0.0, 0.0), std::f64::consts::FRAC_PI_2);
    let input = StepInput { move_y: 1.0, ..Default::default() };
    let mut max_x = f64::NEG_INFINITY;
    let mut top = f64::NEG_INFINITY;
    for _ in 0..(seconds * 60.0) as usize {
        player.fixed_step(world, &input);
        let feet = player.character.feet();
        max_x = max_x.max(feet.x);
        if (x0..x1).contains(&feet.x) {
            top = top.max(feet.y);
        }
    }
    (max_x, player.character.feet(), top)
}

fn walk_east(world: &mut CollisionWorld, seconds: f64) -> (f64, DVec3) {
    let (max_x, feet, _) = walk_east_over(world, seconds, 0.0, 0.0);
    (max_x, feet)
}

#[test]
fn a_capsule_cannot_walk_through_a_landmark_mesh() {
    // a shed's walls from x = 6 to 10, 4 m tall
    let (p, i) = box_mesh([6.0, 0.0, -5.0], [10.0, 4.0, 5.0]);
    let mut mesh = MeshSolids::new();
    mesh.push(&p, &i);
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(mesh)]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::ZERO, 150.0);
    let (max_x, feet) = walk_east(&mut world, 10.0);
    assert!(max_x < 6.0 - 0.3, "walked into the shed: x {max_x:.3}, feet {feet:?}");
    assert!(max_x > 6.0 - 0.45, "stopped short of the shed: x {max_x:.3}");
}

#[test]
fn without_the_landmark_source_the_same_walk_goes_through() {
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 150.0);
    let (max_x, _) = walk_east(&mut world, 10.0);
    assert!(max_x > 10.0, "the control walk stopped at {max_x:.3}");
}

#[test]
fn a_capsule_cannot_walk_through_a_prop() {
    // a bollard: 0.18 m square, 0.92 m tall (bollard-v1.glb's bounds), at x = 5
    let pole = SolidBox { center: [5.0, 0.46, 0.0], half: [0.09, 0.46, 0.09], yaw: 0.0, support: false };
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(Boxes(vec![pole]))]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::ZERO, 150.0);
    let (max_x, feet) = walk_east(&mut world, 8.0);
    assert!(max_x < 5.0 - 0.09 - 0.3, "walked through the bollard: x {max_x:.3}, feet {feet:?}");
}

/// Treads of `rise` each, `run` deep, the first at x = 4: each a block from the
/// ground to its top, as the kit stoop's source gives them (`support`).
fn stoop(rise: f64, run: f64, n: usize) -> Vec<SolidBox> {
    let back = 4.0 + run * n as f64;
    (1..=n)
        .map(|k| {
            let (top, front) = (rise * k as f64, 4.0 + run * (k - 1) as f64);
            SolidBox { center: [(front + back) * 0.5, top * 0.5, 0.0], half: [(back - front) * 0.5, top * 0.5, 0.8], yaw: 0.0, support: true }
        })
        .collect()
}

/// A stoop's riser and tread (fixtures: San Francisco's common 7 in riser, 11 in tread).
const RISER_M: f64 = 0.178;
const TREAD_M: f64 = 0.279;

#[test]
fn a_capsule_climbs_a_kit_stoop() {
    let n = 4;
    let steps = stoop(RISER_M, TREAD_M, n);
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(Boxes(steps))]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::ZERO, 150.0);
    let back = 4.0 + TREAD_M * n as f64;
    let (max_x, feet, stood) = walk_east_over(&mut world, 8.0, back - TREAD_M + 0.05, back - 0.05);
    let top = RISER_M * n as f64;
    assert!(max_x > back, "did not climb the stoop: x {max_x:.3}, feet {feet:?}");
    assert!((stood - top).abs() < 0.05, "on the top tread the feet stood at {stood:.3}, its top is {top:.3}");
}

#[test]
fn a_capsule_cannot_walk_through_a_stoop_cheek() {
    // a cheek wall beside the stoop: 0.12 m thick, 0.9 m tall, not a step
    let cheek = SolidBox { center: [4.0, 0.45, 0.0], half: [0.06, 0.45, 1.0], yaw: 0.0, support: false };
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(Boxes(vec![cheek]))]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::ZERO, 150.0);
    let (max_x, feet) = walk_east(&mut world, 8.0);
    assert!(max_x < 4.0 - 0.06 - 0.3, "walked through the cheek: x {max_x:.3}, feet {feet:?}");
}

#[test]
fn a_car_stops_at_a_prop() {
    // a hydrant-sized box in the car's path, 20 m ahead along +z
    let hydrant = SolidBox { center: [-60.0, 0.39, 20.0], half: [0.25, 0.39, 0.22], yaw: 0.0, support: false };
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(Boxes(vec![hydrant]))]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::new(-60.0, 0.0, 0.0), 150.0);
    let mut player = Player::new(DVec3::new(-60.0, 0.0, -3.0), 0.0);
    player.spawn_vehicle(&mut world, -60.0, 0.0, 0.0);
    for _ in 0..60 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    player.fixed_step(&mut world, &StepInput { vehicle_toggle: true, ..Default::default() });
    assert_eq!(player.mode, Mode::Driving(0));
    let mut max_z = f64::NEG_INFINITY;
    for _ in 0..(60 * 6) {
        player.fixed_step(&mut world, &StepInput { throttle: 0.4, ..Default::default() });
        max_z = max_z.max(player.vehicles[0].datum(&world).z);
    }
    // the car's centre never passes the hydrant (the body is over 3.5 m long)
    assert!(max_z < 20.0, "drove through the hydrant: datum z {max_z:.2}");
    assert!(max_z > 15.0, "stopped far short of the hydrant: datum z {max_z:.2}");
}

#[test]
fn a_car_stops_at_a_landmark_wall() {
    // a quay shed's wall across the car's path, 20 m ahead along +z
    let (p, i) = box_mesh([-66.0, 0.0, 20.0], [-54.0, 4.0, 24.0]);
    let mut mesh = MeshSolids::new();
    mesh.push(&p, &i);
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(mesh)]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::new(-60.0, 0.0, 0.0), 150.0);
    let mut player = Player::new(DVec3::new(-60.0, 0.0, -3.0), 0.0);
    player.spawn_vehicle(&mut world, -60.0, 0.0, 0.0);
    for _ in 0..60 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    player.fixed_step(&mut world, &StepInput { vehicle_toggle: true, ..Default::default() });
    assert_eq!(player.mode, Mode::Driving(0));
    let mut max_z = f64::NEG_INFINITY;
    for _ in 0..(60 * 6) {
        player.fixed_step(&mut world, &StepInput { throttle: 0.4, ..Default::default() });
        max_z = max_z.max(player.vehicles[0].datum(&world).z);
    }
    assert!(max_z < 20.0, "drove into the shed: datum z {max_z:.2}");
    assert!(max_z > 15.0, "stopped far short of the shed: datum z {max_z:.2}");
}

#[test]
fn the_drawn_solids_are_told_from_the_ground_and_the_prisms() {
    // a landmark's mesh and a prop's box, each named by `collider_kind`
    let (p, i) = box_mesh([6.0, 0.0, -5.0], [10.0, 4.0, 5.0]);
    let mut mesh = MeshSolids::new();
    mesh.push(&p, &i);
    let pole = SolidBox { center: [-5.0, 0.46, 0.0], half: [0.09, 0.46, 0.09], yaw: 0.0, support: false };
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(mesh), Arc::new(Boxes(vec![pole]))]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.load_blocking(DVec3::ZERO, 150.0);
    world.step_physics();
    let kind = |dir: DVec3| world.raycast(DVec3::new(0.0, 0.5, 0.0), dir, 10.0, eo_player::world::layer::WORLD, None).map(|h| world.collider_kind(h.collider));
    assert_eq!(kind(DVec3::X), Some("drawn_solid_mesh"));
    assert_eq!(kind(DVec3::NEG_X), Some("drawn_solid_box"));
    assert_eq!(kind(DVec3::NEG_Y), Some("terrain"));
    // the box names its source, and the ray finds the pole's box itself
    let origin = DVec3::new(0.0, 0.5, 0.0);
    let hit = world.raycast(origin, DVec3::NEG_X, 10.0, eo_player::world::layer::WORLD, None).unwrap();
    assert_eq!(world.solid_source_name(hit.collider), Some("solids"));
    let (centre, half, _) = world.solid_box_hit(hit.collider, origin, DVec3::NEG_X, 10.0).unwrap();
    assert!((centre[0] + 5.0).abs() < 1e-3 && (half[1] - 0.46).abs() < 1e-3, "{centre:?} {half:?}");
    // the boxes round a point: the pole beside it, and none where nothing stands
    let near = world.solid_boxes_near(DVec3::new(-4.7, 0.9, 0.0), DVec3::new(0.45, 1.0, 0.45));
    assert_eq!(near.len(), 1, "{near:?}");
    assert!((near[0].1[0] + 5.0).abs() < 1e-3);
    assert!(world.solid_boxes_near(DVec3::new(-2.0, 0.9, 0.0), DVec3::new(0.45, 1.0, 0.45)).is_empty());
}

#[test]
fn a_late_source_cooks_its_tiles_again_once_it_arrives() {
    let late = LateSolids::new();
    let buildings = Arc::new(BuildingSet::empty().with_solids(vec![Arc::new(late.clone())]));
    buildings.open_late_solids();
    let mut world = CollisionWorld::new(Arc::new(Flat), buildings, 1);
    world.load_blocking(DVec3::ZERO, 150.0);
    let pole = SolidBox { center: [5.0, 0.46, 0.0], half: [0.09, 0.46, 0.09], yaw: 0.0, support: false };
    let hits = |w: &CollisionWorld| w.raycast(DVec3::new(0.0, 0.5, 0.0), DVec3::X, 10.0, eo_player::world::layer::WORLD, None).is_some();
    assert!(!hits(&world), "nothing before the props arrive");
    late.set(Arc::new(Boxes(vec![pole])));
    for _ in 0..600 {
        world.pump(DVec3::ZERO);
        world.step_physics(); // (queries see a collider once a step has indexed it)
        if hits(&world) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(hits(&world), "the prop's tile was not cooked again");
    assert!(world.stats.tiles_refreshed >= 1);
}

#[test]
fn a_lockstep_world_leaves_a_late_source_out() {
    let late = LateSolids::new();
    let buildings = Arc::new(BuildingSet::empty().with_solids(vec![Arc::new(late.clone())]));
    buildings.open_late_solids();
    let mut world = CollisionWorld::new(Arc::new(Flat), buildings, 1);
    world.lockstep = true;
    world.load_blocking(DVec3::ZERO, 150.0);
    world.pump(DVec3::ZERO);
    let pole = SolidBox { center: [5.0, 0.46, 0.0], half: [0.09, 0.46, 0.09], yaw: 0.0, support: false };
    late.set(Arc::new(Boxes(vec![pole])));
    for _ in 0..50 {
        world.pump(DVec3::ZERO);
        world.step_physics();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(world.raycast(DVec3::new(0.0, 0.5, 0.0), DVec3::X, 10.0, eo_player::world::layer::WORLD, None).is_none());
    assert_eq!(world.stats.tiles_refreshed, 0);
}
