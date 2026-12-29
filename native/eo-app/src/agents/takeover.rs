//! Transfer the car the player actually sees, including displaced parked cars.
use super::{GpuAgent, Library, PlayerVisual, TrafficBodies, TrafficChassis, TrafficModels, parked_id};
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
        mut access: Option<&mut CarAccess>,
    ) -> bool {
        // Already at another door this press.
        if access.as_ref().is_some_and(|a| a.boarding.is_some()) {
            return false;
        }
        // Only a driver from the registered resident pool can be displaced.
        // Never use a child, the lead or an unregistered model for this action.
        if self.driver.is_some_and(|d| !(0..lib.meta.resident_count()).any(|i|
            lib.meta.resident_pool(i).is_some_and(|slot| lib.meta.people_models[slot] == d.model))) {
            return false;
        }
        let body = &lib.meta.model_names[self.car.model as usize];
        // (`--vehicle-check`) a car that fails its profile's check stays in traffic
        if !eo_agents::vehicle_rig::may_enter(lib, body) {
            return false;
        }
        // (`--car-pull-out`) The door's marks and what this driver does about it.
        let script = (pull_out::enabled() && self.driver.is_some()).then(|| door_script(lib, self.car.model, self.id)).flatten();
        // A locked door is only tried: the car is not claimed and stays in traffic.
        if let Some(take) = script.filter(|take| take.resist == Resist::Locked) && let Some(access) = access.as_deref_mut() {
            access.boarding = self.try_handle(take, player, cw);
            eprintln!("take {body}: locked, {}", if access.boarding.is_some() { "the handle is tried" } else { "no way to reach the handle" });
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
        let datum = Vec3::from_array(self.car.pos).as_dvec3();
        let forward = Quat::from_array(self.car.rot) * Vec3::Z;
        let yaw = f64::from(forward.x.atan2(forward.z));
        let taken = traffic.handoff(cw, self.id, |cw| {
            let idx = player.vehicles.len();
            let car = Vehicle::spawn_with_bounds(cw, spec, datum, yaw, self.min, self.max);
            player.vehicles.push(car);
            let accepted = if let Some(access) =
                access.as_deref_mut().filter(|_| lib.meta.driver_cabins.contains_key(&self.car.model))
            {
                // this car, also where another of the player's own stands nearer
                let take = script.and_then(|take| clear_landing(take, player, cw, idx));
                if player.in_reach(cw, idx)
                    && let Some(transfer) = Transfer::start_at(player, cw, lib, body, idx).and_then(|t| match self.driver {
                        Some(body) => t.with_driver(body, player, cw, take.is_some()),
                        None => Some(t),
                    }).map(|t| match take {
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
        });
        // No room for the two people: the player still tries the handle, so F answers.
        if !taken && let Some(access) = access.filter(|a| a.boarding.is_none()) {
            let tried = script.and_then(|take| self.try_handle(take.locked(), player, cw));
            eprintln!("take {body}: no room at its door, {}", if tried.is_some() { "the handle is tried" } else { "nor to reach the handle" });
            access.boarding = tried;
        }
        taken
    }

    /// The player at this car's front door on their own side of it, trying a handle that does not
    /// give (the driver's is behind the whole car from the passenger's).
    fn try_handle(&self, take: PullOut, player: &Player, cw: &CollisionWorld) -> Option<Transfer> {
        let rotation = Quat::from_array(self.car.rot);
        let across = rotation.inverse() * (player.character.feet() - Vec3::from_array(self.car.pos).as_dvec3()).as_vec3();
        let take = if across.x * take.door.side < 0.0 { take.far_door() } else { take };
        let station = (Vec3::from_array(self.car.pos) + rotation * take.station()).as_dvec3().with_y(player.character.feet().y);
        let look = (rotation * Vec3::new(-take.door.side, 0.0, 0.0)).as_dvec3();
        let transfer = Transfer::try_door(player, cw, station, look, take)?;
        eo_audio::car::lock();
        Some(transfer)
    }
}

/// Which door `F` is for, from each one's distance to its handle and whether
/// it is in front of the player: the nearest, one behind counting a metre more.
fn traffic_beats(own: Option<(f64, bool)>, traffic: Option<(f64, bool)>) -> bool {
    let score = |(distance, ahead): (f64, bool)| distance + if ahead { 0.0 } else { 1.0 };
    match (own, traffic) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(own), Some(traffic)) => score(traffic) < score(own),
    }
}

/// A body's driver handle in the car's own space (world scale).
fn handle_of(lib: &Library, model: u32) -> Option<Vec3> {
    let cabin = lib.meta.driver_cabins.get(&model)?;
    let scale = eo_data::groundscale::vehicles() as f32;
    let edge = if lib.models.get(model as usize)?.driver_door[0] < 0.0 { cabin.min[0] } else { cabin.max[0] };
    Some(Vec3::from_array(cabin.handle.unwrap_or([edge, cabin.seat[1] + 0.43, cabin.seat[2]])) * scale)
}

/// The driver's handle and its twin on the passenger side: from either the
/// player means this car, and walks round to the driver.
fn front_doors(handle: Vec3) -> [Vec3; 2] {
    [handle, Vec3::new(-handle.x, handle.y, handle.z)]
}

/// The handle's distance over the ground and whether the player faces it.
fn toward(player: &Player, handle: DVec3) -> (f64, bool) {
    let way = handle - player.character.feet();
    let (x, z) = player.facing_yaw.sin_cos();
    (way.x.hypot(way.z), way.x * x + way.z * z > 0.0)
}

/// `F`'s own order over the cars in reach: the nearest driver's handle, one
/// behind the player counting a metre more. (`nearby` orders by the bodywork,
/// which puts a car at the player's back ahead of the door they face.)
pub(super) fn by_handle(choices: &mut Vec<Choice>, lib: &Library, player: &Player) {
    let score = |c: &Choice| handle_of(lib, c.car.model).map_or(f64::MAX, |handle| {
        front_doors(handle).into_iter().map(|handle| {
            let at = Vec3::from_array(c.car.pos) + Quat::from_array(c.car.rot) * handle;
            let (distance, ahead) = toward(player, at.as_dvec3());
            distance + if ahead { 0.0 } else { 1.0 }
        }).fold(f64::MAX, f64::min)
    });
    choices.sort_by(|a, b| score(a).total_cmp(&score(b)).then(a.id.cmp(&b.id)));
    // A door at hand is the only one `F` means: should it refuse (no room),
    // nothing happens rather than the player walking off to another car.
    if choices.first().is_some_and(|c| score(c) <= VEHICLE_INTERACT_RANGE_M) {
        choices.truncate(1);
    }
}

impl super::AgentRuntime {
    /// The handle of the stopped traffic or kerb car `F` would take (none is passing).
    fn traffic_handle(&self, player: &Player) -> Option<(f64, bool)> {
        let (lib, models) = (self.lib.as_deref()?, self.traffic_models.as_ref()?);
        let drawn = self.last.as_deref().map_or(&[][..], |a| a.as_slice());
        let moving = self.vehicle_slots.iter().filter_map(|slot| {
            if self.sim.is_none() || self.stolen_sim_vehicles.contains(&slot.id) { return None; }
            Some((slot.id, *drawn.get(slot.index)?))
        });
        let parked = self.parked.iter().map(|a| (parked_id(a), *a));
        nearby(models, player.character.feet(), &self.physical_traffic, moving.chain(parked), true)
            .into_iter()
            .filter_map(|c| {
                let handle = handle_of(lib, c.car.model)?;
                Some(front_doors(handle).map(|handle| {
                    let at = Vec3::from_array(c.car.pos) + Quat::from_array(c.car.rot) * handle;
                    toward(player, at.as_dvec3())
                }))
            })
            .flatten()
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Is the traffic car's door the one `F` means, over any car of the player's within reach?
    pub(crate) fn door_beats_own(&self, player: &Player, world: &CollisionWorld) -> bool {
        let own = player.nearby_vehicle(world).map(|i| {
            let car = &player.vehicles[i];
            let handle = self.lib.as_deref()
                .and_then(|lib| handle_of(lib, lib.model(car.spec.config.model.body())?))
                .unwrap_or(Vec3::ZERO);
            toward(player, car.datum(world) + car.pose(world).1 * handle.as_dvec3())
        });
        traffic_beats(own, self.traffic_handle(player))
    }

    /// The prompt for a stopped car at hand; a passing one gives none.
    pub(crate) fn door_prompt(&self, player: &Player, world: &CollisionWorld) -> Option<&'static str> {
        (player.mode == eo_player::Mode::OnFoot && self.traffic_handle(player).is_some() && self.door_beats_own(player, world))
            .then_some("Take car")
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
        DoorReaction::HoldOn => Resist::HoldOn,
        // Driving off needs the traffic car to be driven away, which nothing
        // does yet: that driver locks up and stays.
        DoorReaction::LockDoor | DoorReaction::DriveOff => Resist::Locked,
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
            fleet_v5: true,
            sf_patrol_sedan: true,
            sf_city_bus: true,
            ..Default::default()
        };
        let lib = Library::load_opts(
            &repo,
            Some(&eo_assets::default_cache_dir()),
            &PeopleSource::Off,
            opts,
        )
        .unwrap();
        // the newest sedan (fleet-v5, 430 k triangles), not the old one
        let sedan = lib.model("sedan").unwrap() as usize;
        assert!(lib.meshes[lib.models[sedan].meshes[0] as usize].index_count / 3 > 300_000);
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

    /// Between a traffic car with its driver and a car of the player's own that stands nearer, a
    /// lane's gap apart: F means the traffic car, and it is that one that is entered.
    #[test]
    fn takeover_takes_the_car_meant_with_ones_own_nearer() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { vehicle_poses: true, fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() };
        let mut lib = Library::load_opts(&repo, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, opts).unwrap();
        let driver = lib.models.len() as u32;
        lib.models.push(eo_agents::GpuModel { class: eo_agents::CLASS_PERSON, ..Default::default() });
        lib.meta.model_names.push("resident-driver".into());
        lib.meta.resident_slots = Some(vec![lib.meta.people_models.len()]);
        lib.meta.people_models.push(driver);
        lib.meta.family_heights.push(1.79);
        let models = TrafficModels::load(&lib).unwrap();
        let model = lib.model("sedan").unwrap();
        let Some(TrafficChassis::Mesh { min, max, .. }) = models.chassis[model as usize] else { panic!("a measured sedan") };
        let car = GpuAgent { model, rot: Quat::IDENTITY.to_array(), scale: 1.0, ..Default::default() };
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 60.0);
        let mut player = Player::new(DVec3::new(2.0, 0.0, 0.05), 0.0);
        let own = Vehicle::spawn_with_bounds(&mut world, TrafficModel::from_body("sedan").reference(), DVec3::new(3.45, 0.0, 0.0), 0.0, min, max);
        player.vehicles.push(own);
        let (mut visual, mut traffic, mut access) = (PlayerVisual::default(), TrafficBodies::default(), CarAccess::default());
        let target = |feet| nearby(&models, feet, &TrafficPoses::default(), [(72, car)].into_iter(), true).pop().unwrap();
        let mut invalid = target(player.character.feet());
        invalid.driver = Some(car);
        assert!(!invalid.claim(&lib, &mut player, &mut world, &mut visual, &mut traffic, Some(&mut access)));
        assert!(access.boarding.is_none());
        let mut choice = target(player.character.feet());
        choice.driver = Some(GpuAgent { model: driver, ..car });
        assert_eq!(player.nearby_vehicle(&world), Some(0), "the player's own is nearer");
        assert!(choice.claim(&lib, &mut player, &mut world, &mut visual, &mut traffic, Some(&mut access)));
        complete(access.boarding.take().unwrap(), &mut player, &mut world);
        assert_eq!(player.mode, Mode::Driving(1));
    }

    /// Wedged by a locked door, with no room to take a step: the handle is tried from there.
    #[test]
    fn takeover_tries_a_locked_door_from_where_one_is_wedged() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { vehicle_poses: true, fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() };
        let lib = Library::load_opts(&repo, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, opts).unwrap();
        let model = lib.model("sedan").unwrap();
        let Some(TrafficChassis::Mesh { min, max, .. }) = TrafficModels::load(&lib).unwrap().chassis[model as usize] else { panic!("a measured sedan") };
        let take = (0..64).find_map(|key| door_script(&lib, model, key)).unwrap().locked();
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 60.0);
        let station = take.station().as_dvec3().with_y(0.0);
        let out = station.x.signum();
        let look = DVec3::new(-out, 0.0, 0.0);
        let mut player = Player::new(station + DVec3::new(0.0, 0.0, 0.5), 0.0);
        // another car across the step to the door's spot
        player.vehicles.push(Vehicle::spawn_with_bounds(&mut world, TrafficModel::from_body("sedan").reference(), DVec3::new(station.x + out * 1.1, 0.0, 0.0), 0.0, min, max));
        world.physics.step();
        world.physics.step();
        let feet = player.character.feet();
        assert!(!crate::boarding::clear_walk(&world, feet, station), "no room for the step");
        let tried = Transfer::try_door(&player, &world, station, look, take).expect("the handle, from here");
        let at = tried.frame(&player, &world).unwrap().position;
        assert!(at.distance(feet) < 0.05, "{at} from {feet}");
        player.character.teleport_feet(station + DVec3::new(0.0, 0.0, 3.0));
        assert!(Transfer::try_door(&player, &world, station, look, take).is_none(), "out of reach");
    }

    /// A locked car walked up to from its passenger's side: the door there is tried, not nothing.
    #[test]
    fn takeover_tries_the_door_on_the_side_one_stands_on() {
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { vehicle_poses: true, fleet_v4: true, studio_cars: true, fleet_v5: true, sf_patrol_sedan: true, sf_city_bus: true, ..Default::default() };
        let lib = Library::load_opts(&repo, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, opts).unwrap();
        let models = TrafficModels::load(&lib).unwrap();
        for body in ["sedan", "wagon", "deliveryVan"] {
            let model = lib.model(body).unwrap();
            let car = GpuAgent { model, rot: Quat::IDENTITY.to_array(), scale: 1.0, ..Default::default() };
            let take = (0..64).find_map(|key| door_script(&lib, model, key)).unwrap().locked();
            let handle = handle_of(&lib, model).unwrap().as_dvec3();
            for side in [1.0, -1.0] {
                let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
                world.load_blocking(DVec3::ZERO, 60.0);
                let mut player = Player::new(DVec3::new(side * (handle.x.abs() + 1.0), 0.0, handle.z), 0.0);
                TrafficBodies::default().sync(&mut world, [super::super::TrafficPose { id: 72, datum: car.pos, pitch: 0.0, yaw: 0.0, chassis: models.chassis[model as usize].unwrap() }]);
                world.physics.step();
                let choice = nearby(&models, player.character.feet(), &TrafficPoses::default(), [(72, car)].into_iter(), true).pop().unwrap();
                let tried = choice.try_handle(take, &player, &world).unwrap_or_else(|| panic!("{body} from side {side}: nothing happened"));
                player.ticks += 180;
                let at = tried.frame(&player, &world).unwrap().position;
                assert!(at.x * side > 0.0 && (at.z - handle.z).abs() < 0.6 && at.x.abs() < handle.x.abs() + 0.9, "{body} from side {side}: tried at {at}, its handle {handle}");
            }
        }
    }

    #[test]
    fn door_pick_counts_either_front_door() {
        let [driver, passenger] = front_doors(Vec3::new(0.9, 0.9, 0.05));
        assert_eq!((passenger.x, passenger.y, passenger.z), (-driver.x, driver.y, driver.z));
    }

    #[test]
    fn door_pick_takes_the_nearest_handle_in_front() {
        assert!(traffic_beats(None, None));
        assert!(!traffic_beats(Some((1.0, true)), None));
        assert!(traffic_beats(Some((2.0, true)), Some((1.2, true))));
        assert!(!traffic_beats(Some((1.0, true)), Some((1.5, true))));
        // A car left behind the back does not beat the door in front.
        assert!(traffic_beats(Some((0.9, false)), Some((1.5, true))));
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
