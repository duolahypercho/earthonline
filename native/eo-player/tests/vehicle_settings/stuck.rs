//! A nose against something and the throttle held, as play runs it: a light thing is shoved away,
//! another car creeps or the driven wheels break loose, a wall gives wheelspin, and reverse
//! always gets out. At 30 and 60 drawn frames a second.
use super::*;
use eo_player::solids::{SolidBox, SolidSource, TileSolids};
use eo_player::traffic_contact::TrafficModel;

/// Props standing in the road, by kind: (kind, x, z).
struct Props(Vec<(&'static str, f64, f64)>);

impl SolidSource for Props {
    fn tile(&self, key: TileKey, _: &[u32]) -> TileSolids {
        let mut out = TileSolids::default();
        for (index, &(kind, x, z)) in self.0.iter().enumerate().filter(|(_, p)| TileKey::of(p.1, p.2) == key) {
            let block = |x: f64, z: f64| SolidBox { center: [x, 0.55, z], half: [0.3, 0.55, 0.3], yaw: 0.0, support: false };
            out.add_object(kind, index as u32, [x, 0.0, z], 0.0, [block(x, z)], || vec![block(0.0, 0.0)]);
        }
        out
    }
}

/// What the nose stands against.
#[derive(Clone, Copy, Debug)]
enum Ahead {
    /// Two household waste carts, nothing holding them.
    Carts,
    /// Two litter bins bolted down (37 kN of anchors): a wall to this car.
    BoltedBins,
    /// A sedan of the player's left facing this one, its parking brake on.
    Facing,
    /// A pickup left across the nose.
    Pickup,
    Wall,
}

/// Full throttle for 8 s, then reverse for 5: the metres forward, the most a tyre's tread ran
/// ahead of the road, and the metres come back.
fn run(model: VehicleModel, ahead: Ahead, fps: f64) -> (f64, f64, f64) {
    let car = TrafficModel::Road(model).reference();
    let nose = car.length / 2.0;
    let props = match ahead {
        Ahead::Carts => vec![("wasteCarts", -0.5, nose + 0.35), ("wasteCarts", 0.5, nose + 0.35)],
        Ahead::BoltedBins => vec![("wasteBin", -0.5, nose + 0.35), ("wasteBin", 0.5, nose + 0.35)],
        _ => vec![],
    };
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(Props(props))]);
    let mut world = CollisionWorld::new(Arc::new(Paved), Arc::new(buildings), 1);
    world.breakaway.set_on(true);
    world.load_blocking(DVec3::ZERO, 120.0);
    world.damage.set_mode(eo_player::damage::DamageMode::Record);
    let mut player = Player::new(DVec3::ZERO, 0.0);
    player.vehicles.push(Vehicle::spawn(&mut world, car, DVec3::ZERO, 0.0));
    player.enter_vehicle(0);
    let mut other = |world: &mut CollisionWorld, player: &mut Player, model: TrafficModel, z: f64, yaw: f64| {
        player.vehicles.push(Vehicle::spawn(world, model.reference(), DVec3::new(0.0, 0.0, z), yaw));
    };
    match ahead {
        Ahead::Facing => other(&mut world, &mut player, TrafficModel::Road(VehicleModel::Sedan), nose + 4.85 / 2.0 + 0.05, std::f64::consts::PI),
        Ahead::Pickup => other(&mut world, &mut player, TrafficModel::Pickup, nose + 1.1, std::f64::consts::FRAC_PI_2),
        Ahead::Wall => {
            let wall = rapier3d::prelude::ColliderBuilder::cuboid(3.0, 1.0, 0.3)
                .translation(rapier3d::prelude::Vector::new(0.0, 1.0, (nose + 0.35) as f32))
                .collision_groups(rapier3d::prelude::InteractionGroups::new(eo_player::world::layer::WORLD, eo_player::world::layer::VEHICLE, rapier3d::prelude::InteractionTestMode::And))
                .build();
            world.physics.insert_collider(wall, None);
        }
        _ => {}
    }
    for _ in 0..90 {
        player.fixed_step(&mut world, &StepInput { handbrake: true, ..Default::default() });
    }
    let start = player.vehicles[0].datum(&world).z;
    let mut slip: f64 = 0.0;
    let ahead_keys = StepInput { keyboard_forward: true, ..Default::default() };
    for _ in 0..(8.0 * fps) as usize {
        player.advance(&mut world, &ahead_keys, 1.0 / fps);
        slip = slip.max(player.vehicles[0].telemetry(&world).wheels.iter().map(|w| w.slip_mps).fold(0.0, f64::max));
    }
    let forward = player.vehicles[0].datum(&world).z;
    // one that got going is stopped first
    for _ in 0..600 {
        if player.vehicles[0].forward_speed(&world).abs() < 0.2 {
            break;
        }
        player.fixed_step(&mut world, &StepInput { brake: 1.0, ..Default::default() });
    }
    let stopped = player.vehicles[0].datum(&world).z;
    let back_keys = StepInput { keyboard_reverse: true, ..Default::default() };
    for _ in 0..(5.0 * fps) as usize {
        player.advance(&mut world, &back_keys, 1.0 / fps);
    }
    (forward - start, slip, stopped - player.vehicles[0].datum(&world).z)
}

#[test]
fn stuck_nose_against_something_shoves_or_spins_and_reverse_gets_out() {
    let _lock = settings_lock();
    let _play = boxed::Play::on();
    let mut failed = Vec::new();
    for (name, model) in [("sedan", VehicleModel::Sedan), ("deliveryVan", VehicleModel::DeliveryVan)] {
        for ahead in [Ahead::Carts, Ahead::BoltedBins, Ahead::Facing, Ahead::Pickup, Ahead::Wall] {
            for fps in [30.0, 60.0] {
                let (forward, slip, back) = run(model, ahead, fps);
                println!("{name} {ahead:?} {fps} fps: {forward:.2} m forward in 8 s, tread ran ahead {slip:.1} m/s, {back:.2} m back in 5 s");
                let fine = match ahead {
                    Ahead::Carts => forward > 3.0,
                    Ahead::BoltedBins | Ahead::Wall => slip > 1.0,
                    Ahead::Facing | Ahead::Pickup => forward > 1.0 || slip > 1.0,
                };
                if !fine || back < 3.0 {
                    failed.push(format!("{name} {ahead:?} {fps}: forward {forward:.2} m, slip {slip:.1}, back {back:.2} m"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
