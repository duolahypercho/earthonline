//! Transfer the car the player actually sees, including displaced parked cars.
use super::{GpuAgent, Library, PlayerVisual, TrafficBodies, TrafficChassis, TrafficModels};
use crate::{boarding::Transfer, car_access::CarAccess};
use eo_agents::feed::{TrafficPoses, VehicleSlot};
use eo_agents::npc_live_motion::pull_out::{self, DoorSpec, PullOut, Resist};
use eo_sim::crime::pull_out::{DoorReaction, Spot, react, unnamed_driver};
use eo_player::{
    CollisionWorld, Player, character::Character,
    traffic_contact::TrafficModel,
    tuning::VEHICLE_INTERACT_RANGE_M,
    vehicle::{Vehicle, VehicleConfig, VehicleModel},
};
use glam::{DVec3, Quat, Vec3};
use std::collections::HashSet;

pub(super) struct Choice {
    pub(super) driver: Option<GpuAgent>,
    pub(super) id: u64,
    car: GpuAgent,
    chassis: TrafficChassis,
    min: Vec3,
    max: Vec3,
    distance: f32,
}

pub(super) fn nearby(
    models: &TrafficModels,
    feet: DVec3,
    physical: &TrafficPoses,
    candidates: impl Iterator<Item = (u64, GpuAgent)>,
    animate: bool,
) -> Vec<Choice> {
    let mut found = Vec::new();
    for (id, mut car) in candidates {
        if let Some(&pose) = physical.get(&id) {
            (car.pos, car.rot, car.speed) = pose;
        }
        if car.speed.abs() > if animate { 0.5 } else { 4.5 } {
            continue;
        }
        // This table contains motor vehicles only. Use the same measured box
        // as contact physics so a bus can be reached from beside its cab.
        let Some(Some(chassis @ TrafficChassis::Mesh { min, max, .. })) =
            models.chassis.get(car.model as usize).copied()
        else {
            continue;
        };
        let delta = feet.as_vec3() - Vec3::from_array(car.pos);
        if delta.y.abs() > 2.5 {
            continue;
        }
        let local = Quat::from_array(car.rot).inverse() * delta;
        let gap = local - local.clamp(min, max);
        let distance = gap.x.hypot(gap.z);
        if f64::from(distance) <= VEHICLE_INTERACT_RANGE_M {
            found.push(Choice {
                driver: None,
                id,
                car,
                chassis,
                min,
                max,
                distance,
            });
        }
    }
    found.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
    found
}

impl Choice {
    pub(super) fn claim(
        self,
        lib: &Library,
        player: &mut Player,
        cw: &mut CollisionWorld,
        visual: &mut PlayerVisual,
        traffic: &mut TrafficBodies,
        access: Option<&mut CarAccess>,
    ) -> bool {
        // Nobody pulls a child out of a car.
        if self.driver.is_some_and(|d| lib.meta.child_models.contains(&d.model)) {
            return false;
        }
        let body = &lib.meta.model_names[self.car.model as usize];
        // (`--vehicle-check`) a car that fails its profile's check stays in traffic
        if !eo_agents::vehicle_rig::may_enter(lib, body) {
            return false;
        }
        let model = TrafficModel::from_body(body);
        let mut spec = match body.as_str() {
            "sedanLuxe" => VehicleConfig { model: VehicleModel::EmeraldLuxe, ..Default::default() }.spec(),
            "compactHatchSport" => VehicleConfig { model: VehicleModel::MetroSport, ..Default::default() }.spec(),
            _ => model.reference(),
        };
        // a profile with numbers of its own is the car it describes
        if let Some(own) = eo_data::vehicle_profile::get(body).filter(|p| !p.driving.params.is_empty()) {
            match eo_player::vehicle::profiled::spec_of(&own, VehicleConfig::default()) {
                Ok(s) => spec = s,
                Err(e) => eprintln!("vehicle {body}: {e:#}"),
            }
        }
        // (`--car-own-drive`) Its own gears give their speeds only on its own wheels.
        if eo_player::vehicle::settings::own_drive() {
            spec = model.on_body(spec, self.chassis);
        }
        // (`--car-pull-out`) The door's marks and what this driver does about it.
        let script = (pull_out::enabled() && self.driver.is_some()).then(|| door_script(lib, self.car.model, self.id)).flatten();
        let datum = Vec3::from_array(self.car.pos).as_dvec3();
        let forward = Quat::from_array(self.car.rot) * Vec3::Z;
        let yaw = f64::from(forward.x.atan2(forward.z));
        traffic.handoff(cw, self.id, |cw| {
            let idx = player.vehicles.len();
            let car = Vehicle::spawn_with_bounds(cw, spec, datum, yaw, self.min, self.max);
            player.vehicles.push(car);
            let accepted = if let Some(access) =
                access.filter(|_| lib.meta.driver_cabins.contains_key(&self.car.model))
            {
                if player.nearby_vehicle(cw) == Some(idx)
                    && let Some(transfer) = Transfer::start(player, cw, lib, Some(body)).and_then(|t| match self.driver {
                        Some(body) => t.with_driver(body, player, cw),
                        None => Some(t),
                    }).map(|t| match script.and_then(|take| clear_landing(take, player, cw, idx)) {
                        Some(take) => t.with_pull_out(take),
                        None => t,
                    })
                {
                    access.boarding = Some(transfer);
                    true
                } else {
                    false
                }
            } else {
                player.finish_entry(cw, idx)
            };
            if !accepted {
                let car = player.vehicles.pop().unwrap();
                cw.physics.remove_body(car.body);
                return None;
            }
            let [r, g, b, _] = self.car.color.to_le_bytes();
            visual.set_vehicle_override(idx, body.clone(), format!("#{r:02x}{g:02x}{b:02x}"));
            visual.paint.bind(idx, format!("traffic/{body}/{:016x}", self.id));
            visual.mark_fitted_chassis(idx, body.clone());
            Some(idx)
        })
    }
}

/// The pull-out on this body's driver door, for the driver known by the car's key.
fn door_script(lib: &Library, model: u32, key: u64) -> Option<PullOut> {
    let cabin = lib.meta.driver_cabins.get(&model)?;
    let scale = eo_data::groundscale::vehicles() as f32;
    let [x, y, z, _] = lib.models.get(model as usize)?.driver_door;
    let hinge = Vec3::new(x, y, z) * scale;
    let (seat, lo, hi) = (Vec3::from_array(cabin.seat) * scale, Vec3::from_array(cabin.min) * scale, Vec3::from_array(cabin.max) * scale);
    let side = if hinge.x < 0.0 { -1.0 } else { 1.0 };
    let edge = if side > 0.0 { hi.x } else { lo.x };
    // A body with no handle node has one a little behind the seat's shoulder.
    let handle = cabin.handle.map_or(Vec3::new(edge, seat.y + 0.43, seat.z), |h| Vec3::from_array(h) * scale);
    let spot = Spot { engine_running: true, lane_clear: false, armed: false };
    let (door, _) = react(unnamed_driver(key), spot)?;
    let resist = match door {
        DoorReaction::GiveUp => Resist::GiveUp,
        DoorReaction::FightBack => Resist::FightBack,
        // Locking and driving off need the car to stay the driver's: not wired yet.
        DoorReaction::HoldOn | DoorReaction::LockDoor | DoorReaction::DriveOff => Resist::HoldOn,
    };
    let spec = DoorSpec { side, hinge, handle, seat, roof_y: hi.y, half_width: hi.x.max(-lo.x), open_rad: 1.10 };
    Some(PullOut::new(spec, resist))
}

/// The take with its driver put down where there is room: footing, and no
/// wall, pole or other car between the door and the spot.
fn clear_landing(mut take: PullOut, player: &Player, world: &CollisionWorld, index: usize) -> Option<PullOut> {
    let car = player.vehicles.get(index)?;
    let (datum, rotation) = (car.datum(world), car.pose(world).1);
    let footing = |p: Vec3| player.vehicle_footing(world, index, datum + rotation * p.as_dvec3());
    take.choose_landing(|from, to| {
        let (Some(from), Some(to)) = (footing(from), footing(to)) else { return false };
        let chest = from + DVec3::Y * 0.82;
        let way = to - from;
        way.length() < 0.001 || world.sphere_cast(chest, way.normalize(), way.length(),
            eo_player::tuning::capsule::RADIUS_M, Character::filter(), None).is_none()
    })?;
    Some(take)
}

/// The worker may publish a frame made before the command was consumed.
pub(super) fn without_taken(
    base: &[GpuAgent],
    slots: &[VehicleSlot],
    taken: &HashSet<u64>,
    drivers: &std::collections::HashMap<u64,usize>,
) -> (Vec<GpuAgent>, Vec<usize>) {
    // Keep the original indices removed by this pass for the damage table.
    let mut indices: Vec<_> = taken.iter().filter_map(|id| drivers.get(id).copied()).collect();
    indices.extend(slots.iter().filter(|s| taken.contains(&s.id)).map(|s| s.index));
    indices.retain(|&i| i < base.len());
    indices.sort_unstable();
    indices.dedup();
    let mut kept = base.to_vec();
    for &i in indices.iter().rev() {
        kept.remove(i);
    }
    (kept, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::library::{CookOptions, PeopleSource};
    use eo_player::{BuildingSet, GroundProvider, Mode, StepInput};
    use std::sync::Arc;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    fn complete(transfer: Transfer, player: &mut Player, world: &mut CollisionWorld) {
        while !transfer.expired(player) {
            player.fixed_step(world, &crate::boarding::hold());
        }
        transfer.finish(player, world);
    }

    #[test]
    fn takeover_every_catalog_body_keeps_paint_drives_and_exits() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions {
            vehicle_poses: true,
            fleet_v4: true,
            studio_cars: true,
            ..Default::default()
        };
        let lib = Library::load_opts(
            &repo,
            Some(&eo_assets::default_cache_dir()),
            &PeopleSource::Off,
            opts,
        )
        .unwrap();
        let models = TrafficModels::load(&lib).unwrap();
        assert!(models.catalog.vehicles.len() >= 23);
        for requested in models.catalog.vehicles.keys() {
            // Start at the same lookup as curb, lot and filling-station cars.
            let model = crate::props::parked_model(&lib, requested).unwrap();
            let name = &lib.meta.model_names[model as usize];
            assert_eq!(model, lib.meta.vehicle_models[name]);
            if lib.model(requested).is_some() {
                assert_eq!(name, requested);
            } else {
                assert!(
                    models.catalog.vehicles[requested]
                        .lods
                        .iter()
                        .all(|lod| !repo
                            .join("public")
                            .join(lod.url.trim_start_matches('/'))
                            .exists()),
                    "a shipped model failed verification: {requested}"
                );
                assert_eq!(name, "sedan");
            }
            let car = GpuAgent {
                model,
                rot: Quat::IDENTITY.to_array(),
                scale: 1.0,
                color: eo_agents::hex_packed("#105540"),
                ..Default::default()
            };
            for animate in [false, true] {
                let id = if animate {
                    super::super::parked_id(&car)
                } else {
                    72
                };
                let mut world =
                    CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
                world.load_blocking(DVec3::ZERO, 60.0);
                let mut player = Player::new(DVec3::new(2.0, 0.0, 0.05), 0.0);
                let mut visual = PlayerVisual::default();
                let mut traffic = TrafficBodies::default();
                let mut access = CarAccess::default();
                let mut choices = nearby(
                    &models,
                    player.character.feet(),
                    &TrafficPoses::default(),
                    [(id, car)].into_iter(),
                    animate,
                );
                let choice = choices
                    .pop()
                    .unwrap_or_else(|| panic!("unreachable {name}"));
                let before = world.physics.bodies.len();
                traffic.sync(
                    &mut world,
                    [super::super::TrafficPose {
                        id,
                        datum: car.pos,
                        pitch: 0.0,
                        yaw: 0.0,
                        chassis: models.chassis[model as usize].unwrap(),
                    }],
                );
                assert!(
                    choice.claim(
                        &lib,
                        &mut player,
                        &mut world,
                        &mut visual,
                        &mut traffic,
                        animate.then_some(&mut access)
                    ),
                    "claim {name} animate={animate}"
                );
                assert_eq!(world.physics.bodies.len(), before + 1, "duplicate {name}");
                assert_eq!(
                    visual.vehicle_overrides[0],
                    Some((name.clone(), "#105540".to_owned()))
                );
                if animate && lib.meta.driver_cabins.contains_key(&model) {
                    complete(access.boarding.take().unwrap(), &mut player, &mut world);
                }
                assert_eq!(player.mode, Mode::Driving(0), "enter {name}");
                if matches!(name.as_str(), "compactHatchSport" | "sedanLuxe") {
                    assert_eq!(player.vehicles[0].spec.config.model.body(), name);
                }
                let mut drawn = Vec::new();
                visual.instances(&lib, &player, &world, false, 0.0, &mut drawn);
                let owned: Vec<_> = drawn.iter().filter(|a| a.model == model).collect();
                assert_eq!(owned.len(), 1, "one player instance of {name}");
                assert_eq!(owned[0].color, car.color, "paint of {name}");
                if animate && lib.meta.driver_cabins.contains_key(&model) {
                    let exit = Transfer::start(&player, &world, &lib, Some(name))
                        .unwrap_or_else(|| panic!("exit {name}"));
                    complete(exit, &mut player, &mut world);
                } else {
                    assert!(player.try_exit(&world), "exit {name}");
                }
                assert_eq!(player.mode, Mode::OnFoot, "leave {name}");
                assert!(player.try_enter(&world), "re-enter {name}");
                let gas = StepInput {
                    throttle: 1.0,
                    ..Default::default()
                };
                for _ in 0..120 {
                    player.fixed_step(&mut world, &gas);
                }
                assert!(
                    player.vehicles[0].forward_speed(&world) > 0.1,
                    "drive {name}"
                );
            }
        }
    }

    #[test]
    fn takeover_uses_the_current_pose_and_rejects_fast_or_unreachable_cars() {
        let mut models = TrafficModels {
            catalog: eo_agents::catalog::AgentsJs::load().unwrap(),
            chassis: vec![None; 2],
        };
        models.chassis[0] = Some(TrafficChassis::Mesh {
            min: Vec3::new(-1.2, 0.2, -6.0),
            max: Vec3::new(1.2, 3.0, 6.0),
            wheels: [[0.0; 2]; 4],
            wheel_radius: 0.45,
            cabin: None,
        });
        let car = GpuAgent {
            rot: Quat::IDENTITY.to_array(),
            scale: 1.0,
            ..Default::default()
        };
        let feet = DVec3::new(2.0, 0.0, 5.0);
        let poses = TrafficPoses::from([
            (2, ([50.0, 0.0, 0.0], car.rot, 0.0)),
            (3, ([0.0, 5.0, 0.0], car.rot, 0.0)),
            (4, (car.pos, car.rot, 8.0)),
            (5, (car.pos, car.rot, 1.0)),
        ]);
        let cars = [
            (1, car),
            (2, car),
            (3, car),
            (4, car),
            (5, car),
            (6, GpuAgent { model: 1, ..car }),
        ];
        let ids = |animate| {
            nearby(&models, feet, &poses, cars.into_iter(), animate)
                .into_iter()
                .map(|c| c.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(true), [1]);
        assert_eq!(ids(false), [1, 5]);
    }

    #[test]
    fn takeover_filters_only_the_exact_slot_in_a_stale_frame() {
        let mut drawn = [GpuAgent::default(); 4];
        for (i, a) in drawn.iter_mut().enumerate() {
            a.model = i as u32;
        }
        let slots = [
            VehicleSlot { id: 5, index: 0 },
            VehicleSlot {
                id: (1 << 32) | 5,
                index: 2,
            },
            VehicleSlot {
                id: (1 << 63) | 5,
                index: 3,
            },
        ];
        let (kept, removed) = without_taken(&drawn, &slots, &HashSet::from([slots[1].id, slots[2].id]), &Default::default());
        assert_eq!(kept, drawn[..2]);
        assert_eq!(removed, [2, 3]);
    }
}
