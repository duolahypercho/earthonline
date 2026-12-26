//! Near the player, a traffic chassis can exchange momentum through Rapier.
//! The traffic route supplies the driver's target. Only the solver moves the body.
use crate::traffic::{TrafficBodies, TrafficChassis, TrafficPose};
use crate::vehicle::settings::Car;
use crate::vehicle::{Vehicle, VehicleConfig, VehicleModel, VehicleSpec};
use crate::world::layer;
use crate::{CollisionWorld, WeatherPhysics};
use glam::{DMat3, DQuat, DVec3};
use rapier3d::prelude::{ColliderHandle, Cuboid, Group, InteractionGroups, InteractionTestMode, Pose, QueryFilter, Rotation, Vector};
use std::collections::{BTreeMap, BTreeSet};

const QUIET_STEPS: u32 = (0.5 / crate::tuning::FIXED_STEP_S) as u32;
const REJOIN_DISTANCE_M: f64 = 0.20;
const REJOIN_SPEED_MPS: f64 = 0.5;
const REJOIN_ANGLE_COS: f64 = 0.999;
const RELEASE_HYSTERESIS_M: f64 = 8.0;
/// Room a chassis may share with another and not be thrown: touching paint.
const TOUCH_M: f64 = 0.05;
/// Faster than this, what reaches into a car is hitting it, not standing there (m/s).
const HITTING_MPS: f32 = 1.0;
/// How far a driving car's nose may be into a standing one and still be given a body, m.
const SHALLOW_M: f64 = 0.6;
/// Slower than this a body has come to rest (m/s).
const SETTLED_MPS: f32 = 0.15;
const OFF_ROUTE_RECOVERY_DISTANCE_M: f64 = 25.0;

#[derive(Clone, Copy)]
pub struct TrafficTarget {
    pub pose: TrafficPose,
    pub speed: f32,
    pub model: TrafficModel,
    pub parked: bool,
}

/// Curb configurations for the fictional fleet, with reference vehicles and sources
/// in Docs/VEHICLE-PHYSICS.md. Cosmetic trims share their base mechanical setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrafficModel {
    Road(VehicleModel),
    Wagon,
    Coupe,
    MidEngineCoupe,
    CompactSuv,
    FullSizeSuv,
    Minivan,
    Pickup,
    Taxi,
    PatrolSedan,
    PatrolSuv,
    BoxTruck,
    CityBus,
}

impl TrafficModel {
    pub fn from_body(name: &str) -> Self {
        match name {
            "compactHatch" | "compactHatchSport" | "compactHatchCross" => Self::Road(VehicleModel::Hatchback),
            "deliveryVan" => Self::Road(VehicleModel::DeliveryVan),
            "wagon" => Self::Wagon,
            "coupe" => Self::Coupe,
            "exoticCoupe" => Self::MidEngineCoupe,
            "compactSuv" => Self::CompactSuv,
            "fullSizeSuv" => Self::FullSizeSuv,
            "minivan" => Self::Minivan,
            "pickup" => Self::Pickup,
            "taxi" | "taxiAdBoard" | "taxiCheckered" => Self::Taxi,
            "patrolSedan" => Self::PatrolSedan,
            "patrolSuv" => Self::PatrolSuv,
            "boxTruck" => Self::BoxTruck,
            "cityBus" => Self::CityBus,
            _ => Self::Road(VehicleModel::Sedan),
        }
    }

    /// The settings it drives by.
    pub fn car(self) -> Car {
        match self {
            Self::Road(model) => model.car().unwrap_or(Car::Sedan),
            Self::Wagon => Car::Wagon,
            Self::Coupe => Car::Coupe,
            Self::MidEngineCoupe => Car::MidEngineCoupe,
            Self::CompactSuv => Car::CompactSuv,
            Self::FullSizeSuv => Car::FullSizeSuv,
            Self::Minivan => Car::Minivan,
            Self::Pickup => Car::Pickup,
            Self::Taxi => Car::Taxi,
            Self::PatrolSedan => Car::PatrolSedan,
            Self::PatrolSuv => Car::PatrolSuv,
            Self::BoxTruck => Car::BoxTruck,
            Self::CityBus => Car::CityBus,
        }
    }

    /// At the curb, on the body its mechanical setup was fitted on.
    pub fn reference(self) -> VehicleSpec {
        let model = match self {
            Self::Road(model) => model,
            Self::Pickup | Self::FullSizeSuv | Self::BoxTruck | Self::CityBus => VehicleModel::DeliveryVan,
            _ => VehicleModel::Sedan,
        };
        VehicleSpec::of(self.car(), VehicleConfig { model, ..Default::default() })
    }
}

impl TrafficModel {
    /// `reference`, a car of this model, on a drawn body: its size, and a mesh's wheels.
    pub fn on_body(self, reference: VehicleSpec, chassis: TrafficChassis) -> VehicleSpec {
        let mut spec = reference;
        let (offset, half) = chassis.road_box(&spec);
        let (length, width) = (half.z * 2.0, half.x * 2.0);
        let mut height = match self {
            Self::BoxTruck => 2.85,
            Self::CityBus => 3.15,
            _ => spec.height,
        };
        let (sx, sz) = (width / spec.width, length / spec.length);
        spec.front_axle_z *= sz;
        spec.rear_axle_z *= sz;
        spec.wheelbase *= sz;
        spec.track_front *= sx;
        spec.track_rear *= sx;
        if let TrafficChassis::Mesh { wheels, wheel_radius, .. } = chassis {
            height = offset.y + half.y;
            spec.sill_y = offset.y - half.y;
            let [fl, fr, rl, rr] = wheels;
            let front = f64::from(fl[1] + fr[1]) / 2.0;
            let rear = f64::from(rl[1] + rr[1]) / 2.0;
            let front_track = f64::from((fl[0] - fr[0]).abs());
            let rear_track = f64::from((rl[0] - rr[0]).abs());
            if front > rear && front_track > 0.0 && rear_track > 0.0 && wheel_radius > 0.0 {
                spec.front_axle_z = front;
                spec.rear_axle_z = rear;
                spec.wheelbase = front - rear;
                spec.track_front = front_track;
                spec.track_rear = rear_track;
                spec.wheel_radius = f64::from(wheel_radius);
            }
        }
        spec.length = length;
        spec.width = width;
        spec.height = height;
        spec.mass_follows_body = true;
        let fitted = spec;
        spec = reference;
        spec.take_body(&fitted);
        spec
    }
}

impl TrafficTarget {
    fn spec(&self) -> VehicleSpec {
        self.model.on_body(self.model.reference(), self.pose.chassis)
    }

    fn spawn(&self, world: &mut CollisionWorld, datum: DVec3) -> Vehicle {
        let spec = self.spec();
        let (datum, rot) = self
            .supported_pose(world, &spec, datum)
            .unwrap_or_else(|| (datum, self.rotation()));
        let half_height = DVec3::Y * (spec.height / 2.0);
        let (offset, half) = self.pose.chassis.road_box(&spec);
        let mut car = Vehicle::spawn_chassis(
            world, spec, (datum + rot * half_height, rot), offset - half_height, half,
        );
        if let Some(cabin) = self.pose.chassis.cabin() {
            car.fit_cabin(world, cabin);
        }
        car
    }

    /// Whether a body may be made at `datum`: not deep inside a car that stands there, or the
    /// solver throws it out, onto its side (a bus or a van most). What a moving car reaches into
    /// gets its body however far in it is: without one it is driven through. A woken car that
    /// drives gets one while only its nose is in (`SHALLOW_M`); further in it glides on, as it
    /// did, until it is clear.
    fn has_room(&self, world: &CollisionWorld, datum: DVec3) -> bool {
        let spec = self.spec();
        let (datum, rot) = self.supported_pose(world, &spec, datum).unwrap_or_else(|| (datum, self.rotation()));
        let (offset, half) = self.pose.chassis.road_box(&spec);
        let half = (half - DVec3::splat(TOUCH_M)).max(DVec3::splat(TOUCH_M));
        // what reaches into its box with `nose` m taken off the front: (anything, anything moving)
        let reaching = |nose: f64| {
            let centre = datum + rot * (offset - DVec3::Z * (0.5 * nose));
            let pose = Pose::from_parts(Vector::from_array(centre.as_vec3().to_array()), Rotation::from_array(rot.as_quat().to_array()));
            let shape = Cuboid::new(Vector::new(half.x as f32, half.y as f32, (half.z - 0.5 * nose).max(TOUCH_M) as f32));
            // moving bodies only: the route's own boxes, this car's among them, are not in the way
            let filter = QueryFilter::only_dynamic().groups(InteractionGroups::new(Group::ALL, layer::VEHICLE, InteractionTestMode::And));
            let (mut inside, mut hit) = (false, false);
            for (_, other) in world.physics.intersect_shape(pose, &shape, filter) {
                inside = true;
                hit |= other.parent().and_then(|h| world.physics.bodies.get(h)).is_some_and(|b| b.linvel().length() >= HITTING_MPS);
            }
            (inside, hit)
        };
        let (inside, hit) = reaching(0.0);
        !inside || hit || self.speed >= HITTING_MPS && !reaching(SHALLOW_M).0
    }

    /// Initialise a promoted traffic body on the same support its wheel rays
    /// will see. The route samples can straddle a grade seam differently from
    /// the resident collision mesh, placing a tilted cuboid in an oncoming car.
    fn supported_pose(
        &self,
        world: &CollisionWorld,
        spec: &VehicleSpec,
        datum: DVec3,
    ) -> Option<(DVec3, DQuat)> {
        let forward = self.rotation() * DVec3::Z;
        let (max_forward_y, min_normal_y) = crate::tuning::capsule::MAX_SLOPE_DEGREES
            .to_radians()
            .sin_cos();
        let support = |axle: f64| {
            let along = forward * axle;
            // Stay near the route's level, allowing the predicted rise or
            // drop to disagree with the road by up to the suspension travel.
            let reach = along.y.abs() + spec.max_suspension_travel;
            let at = datum + DVec3::new(along.x, 0.0, along.z);
            let hit = world.raycast(
                at + DVec3::Y * reach,
                DVec3::NEG_Y,
                2.0 * reach,
                layer::STREET | layer::WORLD,
                None,
            )?;
            (hit.normal.y >= min_normal_y).then_some(hit)
        };
        let front = support(spec.front_axle_z)?;
        let rear = support(spec.rear_axle_z)?;
        let forward = (front.point - rear.point).try_normalize()?;
        if forward.y.abs() > max_forward_y {
            return None;
        }
        let right = (front.normal + rear.normal).cross(forward).try_normalize()?;
        let rot = DQuat::from_mat3(&DMat3::from_cols(right, forward.cross(right), forward));
        let y = rear.point.y + (front.point.y - rear.point.y) * (-spec.rear_axle_z / spec.wheelbase);
        Some((DVec3::new(datum.x, y, datum.z), rot))
    }

    pub fn rotation(&self) -> DQuat {
        DQuat::from_rotation_y(f64::from(self.pose.yaw)) * DQuat::from_rotation_x(-f64::from(self.pose.pitch))
    }

    pub fn approaching(&self, other: &Vehicle, world: &CollisionWorld) -> bool {
        let (offset, half) = self.pose.chassis.road_box(&self.spec());
        let rotation = self.rotation();
        let centre = DVec3::from(self.pose.datum.map(f64::from)) + rotation * offset;
        let velocity = rotation * DVec3::Z * f64::from(self.speed);
        crate::vehicle::approaching_traffic(other, world, centre, rotation, half, velocity)
    }
}

pub struct TrafficDriver {
    pub car: Vehicle,
    pub target: TrafficTarget,
    quiet_ticks: u32,
    /// The body's pose before the newest physics step (`ContactTraffic::poses_at`).
    before_step: Option<(DVec3, DQuat)>,
}

fn has_actor_contact(world: &CollisionWorld, collider: ColliderHandle) -> bool {
    let actors = layer::VEHICLE | layer::CHARACTER | layer::PEDESTRIAN;
    world.physics.narrow_phase.contact_pairs_with(collider).any(|pair| {
        if !pair.has_any_active_contact() {
            return false;
        }
        let other = if pair.collider1 == collider { pair.collider2 } else { pair.collider1 };
        world
            .physics
            .colliders
            .get(other)
            .is_some_and(|c| c.collision_groups().memberships.intersects(actors))
            && pair.manifolds().iter().any(|m| m.points.iter().any(|p| p.dist <= 0.02))
    })
}

fn has_forward_block_contact(
    world: &CollisionWorld,
    collider: ColliderHandle,
    forward: DVec3,
) -> bool {
    let blockers = layer::VEHICLE | layer::CHARACTER | layer::PEDESTRIAN | layer::WORLD;
    let fwd = rapier3d::prelude::Vector::from_array(forward.as_vec3().to_array());
    world.physics.narrow_phase.contact_pairs_with(collider).any(|pair| {
        if !pair.has_any_active_contact() {
            return false;
        }
        let (other, sign) = if pair.collider1 == collider {
            (pair.collider2, 1.0_f32)
        } else {
            (pair.collider1, -1.0_f32)
        };
        let is_blocker = world
            .physics
            .colliders
            .get(other)
            .is_some_and(|c| c.collision_groups().memberships.intersects(blockers));
        if !is_blocker {
            return false;
        }
        pair.manifolds().iter().any(|m| {
            let outward = m.data.normal * sign;
            outward.y.abs() < 0.7
                && outward.dot(fwd) > 0.35
                && m.points.iter().any(|p| p.dist <= 0.02)
        })
    })
}

fn rejoined(world: &CollisionWorld, car: &Vehicle, target: &TrafficTarget) -> bool {
    let rotation = target.rotation();
    let agreement = car.pose(world).1.dot(rotation);
    let velocity = DVec3::from(
        world.physics.bodies[car.body]
            .linvel()
            .to_array()
            .map(f64::from),
    );
    let desired = rotation * DVec3::Z * f64::from(target.speed);
    let goal = DVec3::from(target.pose.datum.map(f64::from));
    car.datum(world).distance(goal) <= REJOIN_DISTANCE_M
        && 2.0 * agreement * agreement - 1.0 >= REJOIN_ANGLE_COS
        && velocity.distance(desired) <= REJOIN_SPEED_MPS
}

impl TrafficDriver {
    pub fn spawn(world: &mut CollisionWorld, target: TrafficTarget) -> Self {
        let datum = DVec3::from(target.pose.datum.map(f64::from));
        let car = target.spawn(world, datum);
        let forward = car.pose(world).1 * DVec3::Z;
        world.physics.bodies[car.body].set_linvel((forward * f64::from(target.speed)).as_vec3().to_array().into(), true);
        Self { car, target, quiet_ticks: QUIET_STEPS, before_step: None }
    }

    pub fn drive(&mut self, world: &mut CollisionWorld, weather: &WeatherPhysics) {
        let t = &self.target;
        let car = &mut self.car;
        if t.parked {
            car.pre_step_with_weather(world, 0.0, 0.0, 0.0, true, false, weather);
            return;
        }
        if car.wrecked() {
            // Its driver stops where it is.
            let speed = car.forward_speed(world);
            car.pre_step_with_weather(world, 0.0, 0.0, if speed > 0.4 { 1.0 } else { 0.0 }, speed.abs() < 0.5, true, weather);
            return;
        }
        let dir = DQuat::from_rotation_y(f64::from(t.pose.yaw)) * DVec3::Z;
        let at = car.datum(world);
        let goal = DVec3::from(t.pose.datum.map(f64::from));
        let speed = car.forward_speed(world);
        let car_yaw = car.yaw(world);
        let yaw_err = f64::from(t.pose.yaw) - car_yaw;
        let yaw_diff = yaw_err.sin().atan2(yaw_err.cos()).abs();
        let turn_cap = if yaw_diff > 0.08 {
            (3.2 / (1.0 + 2.0 * yaw_diff)).max(1.6)
        } else {
            12.0
        };
        let lookahead = (1.8 + 0.4 * speed.max(0.0)).min(turn_cap);
        let rel = goal - at;
        let along = rel.dot(dir);
        let lateral = rel - dir * along;
        let to = lateral + dir * (lookahead + along.clamp(0.0, lookahead));
        let error = to.x.atan2(to.z) - car_yaw;
        let heading_error = error.sin().atan2(error.cos());
        let steer = (heading_error / car.spec.max_steer_rad).clamp(-1.0, 1.0);

        let car_fwd = car.pose(world).1 * DVec3::Z;
        let blocked_contact = has_forward_block_contact(world, car.collider, car_fwd);
        let target_speed = f64::from(t.speed.max(0.0));
        let lagging_slow = speed < 0.8 && along > 1.5;
        let hold_ff = |desired: f64, dv: f64| -> f64 {
            if desired <= 0.2 || dv <= -0.2 {
                return 0.0;
            }
            let drive_force = car.spec.tractive_force(speed, false);
            if drive_force <= 1.0 {
                return 0.0;
            }
            let resist = car.spec.resistance_force(speed.abs().max(0.5), 0.1);
            let grade = car.spec.mass_kg * crate::tuning::GRAVITY_MPS2 * car_fwd.y.max(0.0);
            ((resist + grade) / drive_force).clamp(0.0, 0.75)
        };

        let (throttle, brake, park) = if blocked_contact {
            let brake = if speed > 0.2 { 1.0 } else { 0.0 };
            let park = speed.abs() < 0.5;
            (0.0, brake, park)
        } else if lagging_slow {
            // Lagging behind the route cursor at low speed: cap creep/recovery speed
            // and incremental throttle smoothly instead of flooring straight into a
            // blocking car, while preserving resistance + uphill grade feedforward so
            // heavy or uphill vehicles never stall or roll backwards on hills.
            let lag_blend = ((along - 1.5) / 2.5).clamp(0.0, 1.0);
            let creep_cap = if target_speed < 0.2 {
                0.6
            } else {
                (1.6 - 0.5 * lag_blend).min(target_speed)
            };
            let desired = (target_speed + 0.35 * along).clamp(0.0, creep_cap);
            let dv = desired - speed;
            let ff = hold_ff(desired, dv);
            let drive_force = car.spec.tractive_force(speed, false);
            let creep_accel = (0.75 - 0.20 * lag_blend) * dv.clamp(0.0, 1.0);
            let creep_inc = if drive_force > 1.0 {
                (car.spec.mass_kg * creep_accel / drive_force).clamp(0.0, 0.45)
            } else {
                (dv / 4.0).clamp(0.0, 0.22)
            };
            let throttle = if dv > -0.15 {
                (ff + creep_inc).clamp(0.0, 0.95)
            } else {
                0.0
            };
            // Brake demand at rest can select reverse under player controls.
            let brake = if speed > 0.4 { (-dv / 4.0).clamp(0.0, 1.0) } else { 0.0 };
            let park = desired < 0.2 && speed.abs() < 0.5;
            (throttle, brake, park)
        } else {
            let catchup_cap = if target_speed < 0.2 { 0.8 } else { target_speed + 2.0 };
            let desired = (target_speed + 0.65 * along).clamp(0.0, catchup_cap);
            let dv = desired - speed;
            let ff = hold_ff(desired, dv);
            let throttle = if dv > -0.15 {
                (ff + dv / 3.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Brake demand at rest can select reverse under player controls.
            let brake = if speed > 0.4 { (-dv / 4.0).clamp(0.0, 1.0) } else { 0.0 };
            let park = desired < 0.2 && speed.abs() < 0.5;
            (throttle, brake, park)
        };
        car.pre_step_with_weather(world, steer, throttle, brake, park, true, weather);
    }
}

#[derive(Default)]
pub struct ContactTraffic {
    drivers: BTreeMap<u64, TrafficDriver>,
    weather: WeatherPhysics,
    displaced: BTreeMap<u64, (crate::vehicle::VehicleState, PosedTraffic, f64, f64)>,
    /// (`--parked-knock`, eo-app) A parked car is a body when something struck comes at it, not
    /// only when the player does, and one its driver takes on again leaves where it was pushed.
    parked_knock: bool,
    /// (`--walk-in-vehicles`) This body brakes and stands: its doors are open (walk_in.rs).
    pub held: Option<u64>,
}

/// A physical pose for the existing traffic instance, absolute game metres.
pub type PosedTraffic = (u64, [f32; 3], [f32; 4], f32);

impl ContactTraffic {
    /// A player-owned car must not reappear as a displaced parking obstacle.
    pub(crate) fn take_body(&mut self, id: u64) -> Option<rapier3d::prelude::RigidBodyHandle> {
        self.displaced.remove(&id);
        self.drivers.remove(&id).map(|driver| driver.car.body)
    }

    pub(crate) fn body(&self, id: u64) -> Option<rapier3d::prelude::RigidBodyHandle> {
        self.drivers.get(&id).map(|driver| driver.car.body)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.drivers.is_empty()
    }

    /// Each driven body: its id, chassis and model (the crash record names them, damage.rs).
    pub(crate) fn cars(&self) -> impl Iterator<Item = (u64, &Vehicle, TrafficModel)> {
        self.drivers.iter().map(|(&id, d)| (id, &d.car, d.target.model))
    }

    /// Each driven body: its id, its model and whether it is parked.
    pub fn bodies(&self) -> impl Iterator<Item = (u64, &Vehicle, TrafficModel, bool)> {
        self.drivers.iter().map(|(&id, d)| (id, &d.car, d.target.model, d.target.parked))
    }

    pub fn set_parked_knock(&mut self, on: bool) {
        self.parked_knock = on;
    }

    #[cfg(test)]
    pub(crate) fn set_crash_drive(&mut self, on: bool) {
        for d in self.drivers.values_mut() {
            d.car.spec.settings.as_mut().expect("traffic has settings").crash_drive = on;
        }
    }

    /// (`--crash-drive`) The cars on the road that a crash stopped for good.
    pub fn wrecks(&self) -> impl Iterator<Item = u64> + '_ {
        self.drivers.iter().filter(|(_, d)| !d.target.parked && d.car.wrecked()).map(|(&id, _)| id)
    }

    /// The traffic body whose chassis is `collider` (a report): its id, whether
    /// it is parked, and its target speed (m/s).
    pub fn driver_of(&self, collider: rapier3d::prelude::ColliderHandle) -> Option<(u64, bool, f32)> {
        self.drivers.iter().find(|(_, d)| d.car.collider == collider).map(|(id, d)| (*id, d.target.parked, d.target.speed))
    }

    pub fn poses<'a>(
        &'a self,
        world: &'a CollisionWorld,
    ) -> impl Iterator<Item = PosedTraffic> + 'a {
        self.poses_at(world, None)
    }

    /// `poses`, each driven body drawn `alpha` (0..1, `Player::step_alpha`) of the way from its
    /// pose before the newest physics step to its pose now (None: now, as `poses`). A body that
    /// jumped further in the step was placed and is drawn where it is.
    pub fn poses_at<'a>(
        &'a self,
        world: &'a CollisionWorld,
        alpha: Option<f64>,
    ) -> impl Iterator<Item = PosedTraffic> + 'a {
        self.drivers
            .iter()
            .map(move |(&id, d)| {
                let (p, r) = d.car.pose(world);
                let (p, r) = match (alpha, d.before_step) {
                    (Some(a), Some((bp, br))) if bp.distance(p) < 3.0 && br.angle_between(r) < 0.6 => (bp.lerp(p, a), br.slerp(r, a)),
                    _ => (p, r),
                };
                let datum = p - r * DVec3::new(0.0, d.car.spec.height / 2.0, 0.0);
                (
                    id,
                    datum.as_vec3().to_array(),
                    r.as_quat().to_array(),
                    d.car.forward_speed(world) as f32,
                )
            })
            .chain(self.displaced.values().map(|(_, pose, _, _)| *pose))
    }

    /// Active dynamic drivers and displaced parked cars as
    /// `(id, datum_xyz, yaw, length, width)` for simulation traffic observations.
    pub fn active_observations(&self, world: &CollisionWorld) -> Vec<(u64, [f64; 3], f64, f64, f64)> {
        let mut out = Vec::with_capacity(self.drivers.len() + self.displaced.len());
        for (&id, d) in &self.drivers {
            let at = d.car.datum(world);
            out.push((
                id,
                [at.x, at.y, at.z],
                d.car.yaw(world),
                d.car.spec.length,
                d.car.spec.width,
            ));
        }
        for (&id, (_, pose, length, width)) in &self.displaced {
            let q = DQuat::from_xyzw(
                f64::from(pose.2[0]),
                f64::from(pose.2[1]),
                f64::from(pose.2[2]),
                f64::from(pose.2[3]),
            );
            let fwd = q * DVec3::Z;
            out.push((
                id,
                pose.1.map(f64::from),
                fwd.x.atan2(fwd.z),
                *length,
                *width,
            ));
        }
        out
    }

    pub(crate) fn step(&mut self, world: &mut CollisionWorld) {
        for (id, driver) in &mut self.drivers {
            driver.car.follow_crash(world.damage.book.get(*id), driver.target.model);
            driver.before_step = Some(driver.car.pose(world));
            if has_actor_contact(world, driver.car.collider) {
                driver.quiet_ticks = 0;
            } else {
                driver.quiet_ticks = driver.quiet_ticks.saturating_add(1);
            }
            if self.held == Some(*id) {
                let speed = driver.car.forward_speed(world);
                driver.car.pre_step_with_weather(world, 0.0, 0.0, if speed > 0.4 { 1.0 } else { 0.0 }, speed.abs() < 0.5, true, &self.weather);
            } else {
                driver.drive(world, &self.weather);
            }
        }
    }

    pub fn sync(
        world: &mut CollisionWorld,
        scripted: &mut TrafficBodies,
        near: DVec3,
        actor_speed: f64,
        weather: WeatherPhysics,
        targets: impl IntoIterator<Item = TrafficTarget>,
    ) {
        let mut fleet = std::mem::take(&mut world.contact_traffic);
        fleet.weather = weather;
        let mut scripted_poses = Vec::new();
        let mut seen = BTreeSet::new();
        // (`--parked-knock`) the bodies just struck and still moving: where, how fast, how long
        let knocked: Vec<(DVec3, f64, f64)> = fleet
            .drivers
            .values()
            .filter(|d| fleet.parked_knock && d.quiet_ticks < QUIET_STEPS)
            .filter_map(|d| {
                let speed = world.physics.bodies[d.car.body].linvel().length();
                (speed >= SETTLED_MPS).then(|| (d.car.datum(world), f64::from(speed), d.car.spec.length))
            })
            .collect();
        for mut t in targets {
            let id = t.pose.id;
            let parked_state = fleet.displaced.get(&id).copied();
            let physical_at = parked_state.map_or(t.pose.datum, |(_, p, _, _)| p.1);
            let datum = DVec3::from(physical_at.map(f64::from));
            let reach = 3.5
                + 0.5 * f64::from(t.pose.chassis.length())
                + 0.3 * (actor_speed.abs() + f64::from(t.speed.abs()));
            // the same reach about each struck body, with its own half length, for a parked car
            let length = f64::from(t.pose.chassis.length());
            let struck_near = |at: DVec3, margin: f64| {
                t.parked && knocked.iter().any(|&(p, speed, other)| {
                    (p.y - at.y).abs() < 2.5 && p.distance(at) < 3.5 + 0.5 * (length + other) + 0.3 * speed + margin
                })
            };
            let existing_compatible = fleet.drivers.get(&id).is_some_and(|d| {
                d.target.pose.chassis == t.pose.chassis
                    && d.target.model == t.model
                    && (d.target.parked == t.parked || fleet.parked_knock)
            });
            if existing_compatible {
                let should_release = {
                    let d = &fleet.drivers[&id];
                    let actual = d.car.datum(world);
                    let dist_actual = actual.distance(near);
                    let dist_datum = datum.distance(near);
                    let beyond_hysteresis = dist_actual > reach + RELEASE_HYSTERESIS_M
                        && dist_datum > reach + RELEASE_HYSTERESIS_M;
                    let undisturbed =
                        d.quiet_ticks >= QUIET_STEPS && !has_actor_contact(world, d.car.collider);
                    if t.parked {
                        beyond_hysteresis
                            && undisturbed
                            && !struck_near(actual, RELEASE_HYSTERESIS_M)
                            && (rejoined(world, &d.car, &t)
                                || world.physics.bodies[d.car.body].linvel().length() < SETTLED_MPS)
                    } else {
                        let recovery_dist = OFF_ROUTE_RECOVERY_DISTANCE_M.max(reach + RELEASE_HYSTERESIS_M);
                        (beyond_hysteresis && undisturbed && rejoined(world, &d.car, &t))
                            || (dist_actual > recovery_dist
                                && dist_datum > recovery_dist
                                && undisturbed)
                    }
                };
                if should_release {
                    let d = fleet.drivers.remove(&id).unwrap();
                    let at = d.car.datum(world);
                    if d.target.parked
                        && at.distance(DVec3::from(d.target.pose.datum.map(f64::from))) > 0.15
                    {
                        let rot = d.car.pose(world).1.as_quat().to_array();
                        let pose = (id, at.as_vec3().to_array(), rot, 0.0);
                        fleet.displaced.insert(
                            id,
                            (d.car.state(world), pose, d.car.spec.length, d.car.spec.width),
                        );
                        let fwd = glam::Quat::from_array(rot) * glam::Vec3::Z;
                        t.pose.datum = pose.1;
                        t.pose.yaw = fwd.x.atan2(fwd.z);
                        t.pose.pitch = fwd.y.clamp(-1.0, 1.0).asin();
                    }
                    world.physics.remove_body(d.car.body);
                    scripted_poses.push(t.pose);
                    continue;
                }
                let d = fleet.drivers.get_mut(&id).unwrap();
                d.target = t;
                seen.insert(id);
                continue;
            }
            if let Some(d) = fleet.drivers.remove(&id) {
                world.physics.remove_body(d.car.body);
            }
            if (datum.distance(near) < reach && (datum.y - near.y).abs() < 2.5 || struck_near(datum, 0.0))
                && world.is_resident(datum.x, datum.z)
            {
                // another car stands there: no body of either kind until it has gone
                if !t.has_room(world, datum) {
                    continue;
                }
                let mut car = t.spawn(world, datum);
                let forward = car.pose(world).1 * DVec3::Z;
                world.physics.bodies[car.body].set_linvel(
                    (forward * f64::from(t.speed)).as_vec3().to_array().into(),
                    true,
                );
                if let Some((state, _, _, _)) = fleet.displaced.remove(&id) {
                    car.set_state(world, &state);
                }
                fleet.drivers.insert(id, TrafficDriver { car, target: t, quiet_ticks: QUIET_STEPS, before_step: None });
                seen.insert(id);
            } else {
                // pushed while parked and since driven off: it is where its route has it
                if fleet.parked_knock && !t.parked && fleet.displaced.remove(&id).is_some() {
                } else if let Some((_, p, _, _)) = parked_state {
                    let fwd = glam::Quat::from_array(p.2) * glam::Vec3::Z;
                    t.pose.datum = p.1;
                    t.pose.yaw = fwd.x.atan2(fwd.z);
                    t.pose.pitch = fwd.y.clamp(-1.0, 1.0).asin();
                }
                scripted_poses.push(t.pose);
            }
        }
        fleet.drivers.retain(|id, d| {
            if seen.contains(id) {
                return true;
            }
            let at = d.car.datum(world);
            if d.target.parked
                && at.distance(DVec3::from(d.target.pose.datum.map(f64::from))) > 0.15
            {
                let pose = (
                    *id,
                    at.as_vec3().to_array(),
                    d.car.pose(world).1.as_quat().to_array(),
                    0.0,
                );
                fleet.displaced.insert(
                    *id,
                    (d.car.state(world), pose, d.car.spec.length, d.car.spec.width),
                );
            }
            world.physics.remove_body(d.car.body);
            false
        });
        scripted.sync(world, scripted_poses);
        world.contact_traffic = fleet;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuildingSet, GroundProvider, tuning::GRAVITY_MPS2};
    use std::sync::Arc;

    struct Flat;

    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
    }

    fn world() -> CollisionWorld {
        CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1)
    }

    fn target(model: TrafficModel, length: f32) -> TrafficTarget {
        TrafficTarget {
            model,
            speed: 0.0,
            parked: true,
            pose: TrafficPose {
                id: 1, datum: [0.; 3], yaw: 0., pitch: 0.,
                chassis: TrafficChassis::Class { length, width: 2.0 },
            },
        }
    }

    #[test]
    fn a_struck_parked_car_strikes_the_next_one() {
        let run = |knock: bool| {
            let mut world = world();
            world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
            world.contact_traffic.set_parked_knock(knock);
            let mut scripted = TrafficBodies::default();
            let cars = [(1, 0.0), (2, 5.9)].map(|(id, z)| {
                let mut car = target(TrafficModel::Road(VehicleModel::Sedan), 4.85);
                (car.pose.id, car.pose.datum) = (id, [0.0, 0.0, z]);
                car
            });
            // the player behind the first car, out of the second one's reach
            let near = DVec3::new(0.0, 0.0, -5.0);
            let mut frame = |world: &mut CollisionWorld| {
                ContactTraffic::sync(world, &mut scripted, near, 0.0, WeatherPhysics::default(), cars);
                world.step_physics();
            };
            for _ in 0..60 { frame(&mut world); }
            assert!(world.contact_traffic.body(1).is_some() && world.contact_traffic.body(2).is_none());
            let first = world.contact_traffic.body(1).unwrap();
            world.physics.bodies[first].set_linvel([0.0, 0.0, 8.0].into(), true);
            world.contact_traffic.drivers.get_mut(&1).unwrap().quiet_ticks = 0;
            for _ in 0..120 { frame(&mut world); }
            let at = |id| world.contact_traffic.drivers.get(&id).map(|d| d.car.datum(&world).z)
                .or_else(|| world.contact_traffic.displaced.get(&id).map(|d| f64::from(d.1.1[2])));
            (at(1).unwrap(), at(2))
        };
        let (first, second) = run(false);
        // off, the second is a route's box that nothing moves: the first stops dead against it
        assert!(second.is_none() && first < 1.3, "off: {first:.2} {second:?}");
        let (first, second) = run(true);
        let second = second.expect("the second car is a body");
        assert!(second > 6.1 && second - first > 4.4, "it is pushed and they do not overlap: {first:.2} {second:.2}");
    }

    #[test]
    fn a_parked_car_of_every_body_type_is_pushed_and_slows_its_striker() {
        use TrafficModel::*;
        for model in [Road(VehicleModel::Sedan), Road(VehicleModel::Hatchback), Road(VehicleModel::DeliveryVan),
            Wagon, Coupe, MidEngineCoupe, CompactSuv, FullSizeSuv, Minivan, Pickup, Taxi, PatrolSedan, PatrolSuv, BoxTruck, CityBus] {
            let length = model.reference().length as f32;
            let mut world = world();
            world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
            let mut scripted = TrafficBodies::default();
            let mut parked = target(model, length);
            parked.pose.datum = [0.0, 0.0, 0.5 * (4.85 + length) + 0.2];
            let mut striker = target(Road(VehicleModel::Sedan), 4.85);
            striker.pose.id = 2;
            ContactTraffic::sync(&mut world, &mut scripted, DVec3::Z * 3.0, 30.0, WeatherPhysics::default(), [parked, striker]);
            for _ in 0..30 { world.step_physics(); }
            let start = world.contact_traffic.drivers[&1].car.datum(&world).z;
            let body = world.contact_traffic.drivers[&2].car.body;
            world.physics.bodies[body].set_linvel([0.0, 0.0, 10.0].into(), true);
            for _ in 0..60 { world.step_physics(); }
            let moved = world.contact_traffic.drivers[&1].car.datum(&world).z - start;
            let left = world.physics.bodies[body].linvel().z;
            assert!(moved > 0.05 && left < 8.0, "{model:?}: moved {moved:.3} m, striker left at {left:.2} m/s");
        }
    }

    #[test]
    fn takeover_restores_a_blocked_car_and_retires_an_accepted_one() {
        let mut world = world();
        world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
        let mut scripted = TrafficBodies::default();
        let car = target(TrafficModel::Coupe, 4.5);
        let id = car.pose.id;
        ContactTraffic::sync(&mut world, &mut scripted, DVec3::ZERO, 0.0, WeatherPhysics::default(), [car]);
        let original = world.contact_traffic.body(id).unwrap();
        let collider = world.physics.bodies[original].colliders()[0];
        let groups = world.physics.colliders[collider].collision_groups();
        assert!(!scripted.handoff(&mut world, id, |_| None));
        assert_eq!(world.contact_traffic.body(id), Some(original));
        assert_eq!(world.physics.colliders[collider].collision_groups(), groups);
        assert!(scripted.handoff(&mut world, id, |_| Some(0)));
        assert!(world.contact_traffic.body(id).is_none());
        assert!(world.physics.bodies.get(original).is_none());
        assert!(world.physics.colliders.get(collider).is_none());
    }

    #[test]
    fn settled_traffic_wheels_carry_the_reference_axle_weights() {
        let mut world = world();
        world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
        for (model, length, front_lb, rear_lb) in [
            (TrafficModel::CityBus, 12.2, 8750., 18980.),
            (TrafficModel::Pickup, 5.89, 2588., 1877.),
            (TrafficModel::Coupe, 4.5, 0.53 * 2815., 0.47 * 2815.),
        ] {
            let mut target = target(model, length);
            // An offset wheelbase exercises the mesh path as well as the weight distribution.
            target.pose.chassis = TrafficChassis::Mesh {
                min: glam::Vec3::new(-1., 0.35, -length / 2.),
                max: glam::Vec3::new(1., 2., length / 2.),
                wheels: [[0.8, 0.31 * length], [-0.8, 0.31 * length],
                         [0.8, -0.27 * length], [-0.8, -0.27 * length]],
                wheel_radius: 0.38,
                cabin: None,
            };
            let mut vehicle = target.spawn(&mut world, DVec3::ZERO);
            for _ in 0..360 {
                vehicle.pre_step(&mut world, 0., 0., 0., true, false);
                world.step_physics();
            }
            let wheel = vehicle.controller.wheels();
            let axle_kg = |i: usize| f64::from(wheel[i].wheel_suspension_force + wheel[i + 1].wheel_suspension_force) / GRAVITY_MPS2;
            let (front, rear) = (axle_kg(0), axle_kg(2));
            eprintln!("{model:?} supported front/rear {front:.1}/{rear:.1} kg");
            for (actual, reference_lb) in [(front, front_lb), (rear, rear_lb)] {
                let expected = reference_lb * 0.453_592_37;
                assert!((actual - expected).abs() < expected * 0.015, "{model:?}: {actual} kg vs {expected} kg");
            }
            world.physics.remove_body(vehicle.body);
        }
    }

    #[test]
    fn traffic_impact_conserves_horizontal_momentum_under_gravity() {
        let impact = |model, length| {
            // Both chassis are in free fall so the road cannot supply a horizontal impulse.
            let mut world = world();
            let striking = target(TrafficModel::Road(VehicleModel::Sedan), 4.85);
            let struck = target(model, length);
            let datum = DVec3::Y * 20.;
            let a = striking.spawn(&mut world, datum);
            let b = struck.spawn(&mut world, datum + DVec3::Z * (0.5 * (4.85 + f64::from(length)) + 0.2));
            world.physics.bodies[a.body].set_linvel([0., 0., 10.].into(), true);
            for _ in 0..15 { world.step_physics(); }
            let (a, b) = (&world.physics.bodies[a.body], &world.physics.bodies[b.body]);
            let transferred = b.mass() * b.linvel().z;
            let lost = a.mass() * (10.0 - a.linvel().z);
            eprintln!("{model:?} struck at 10 m/s: target {:.3} m/s, impulse {transferred:.1} N s, momentum residual {:.3} N s", b.linvel().z, lost - transferred);
            assert!(b.linvel().z > 0.5 && a.linvel().z < 9.5, "chassis must collide");
            assert!((lost - transferred).abs() < 0.0001 * a.mass() * 10., "unequal impulses");
            b.linvel().z
        };
        let coupe = impact(TrafficModel::Coupe, 4.5);
        let pickup = impact(TrafficModel::Pickup, 5.89);
        let bus = impact(TrafficModel::CityBus, 12.2);
        assert!(coupe > pickup && pickup > bus);
    }

    #[test]
    fn contact_traffic_demotes_cleanly_on_hysteresis_rejoin_and_off_route_recovery() {
        let mut world = world();
        world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
        let mut scripted = TrafficBodies::default();
        let dt = crate::tuning::FIXED_STEP_S;
        let speed = 8.0_f32;
        let make_target = |id: u64, z: f32, speed: f32| TrafficTarget {
            model: TrafficModel::Road(VehicleModel::Sedan),
            speed,
            parked: false,
            pose: TrafficPose {
                id,
                datum: [0.0, 0.0, z],
                yaw: 0.0,
                pitch: 0.0,
                chassis: TrafficChassis::Class { length: 4.85, width: 1.84 },
            },
        };

        // 1) Car enters reach -> promoted to dynamic driver and reported in active_observations.
        let mut z = 2.0_f32;
        ContactTraffic::sync(&mut world, &mut scripted, DVec3::ZERO, 0.0, WeatherPhysics::default(), [make_target(11, z, speed)]);
        assert_eq!(world.contact_traffic.drivers.len(), 1);
        let obs = world.contact_traffic.active_observations(&world);
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].0, 11);
        assert!((obs[0].3 - 4.85).abs() < 1e-3 && (obs[0].4 - 1.84).abs() < 1e-3);

        // Drive smoothly along the route past reach (~8.3 m) and hysteresis (+8 m = ~16.3 m),
        // well short of the 25 m off-route recovery radius, verifying seamless pose/vel rejoin.
        let mut demoted_at = None;
        for _ in 0..240 {
            z += speed * dt as f32;
            ContactTraffic::sync(
                &mut world,
                &mut scripted,
                DVec3::ZERO,
                0.0,
                WeatherPhysics::default(),
                [make_target(11, z, speed)],
            );
            world.step_physics();
            if world.contact_traffic.drivers.is_empty() {
                demoted_at = Some(z);
                break;
            }
        }
        let demoted_z = demoted_at.expect("undisturbed cruising car must rejoin kinematic mode");
        assert!(
            demoted_z > 15.0 && demoted_z < 24.5,
            "expected hysteresis rejoin between 15 m and 24.5 m, got z = {demoted_z:.2}"
        );
        assert!(world.contact_traffic.active_observations(&world).is_empty());

        // 2) Off-route recovery: promote a car, displace it off-route laterally by 3 m,
        // move player > 25 m away; once undisturbed, it returns cleanly to kinematic mode.
        ContactTraffic::sync(
            &mut world,
            &mut scripted,
            DVec3::ZERO,
            0.0,
            WeatherPhysics::default(),
            [make_target(22, 3.0, 0.0)],
        );
        assert_eq!(world.contact_traffic.drivers.len(), 1);
        {
            let h = world.contact_traffic.drivers[&22].car.body;
            let p = world.physics.bodies[h].translation();
            world.physics.bodies[h].set_translation([p.x + 3.0, p.y, p.z].into(), true);
        }
        // Within 18 m, still off-route -> must remain dynamic.
        ContactTraffic::sync(
            &mut world,
            &mut scripted,
            DVec3::new(0.0, 0.0, -15.0),
            0.0,
            WeatherPhysics::default(),
            [make_target(22, 3.0, 0.0)],
        );
        assert_eq!(world.contact_traffic.drivers.len(), 1);
        // Past 25 m and undisturbed -> off-route recovery demotes it cleanly.
        ContactTraffic::sync(
            &mut world,
            &mut scripted,
            DVec3::new(0.0, 0.0, -30.0),
            0.0,
            WeatherPhysics::default(),
            [make_target(22, 3.0, 0.0)],
        );
        assert!(world.contact_traffic.drivers.is_empty());

        // 3) Displaced parked car survives demotion in active_observations with its size.
        let parked = TrafficTarget {
            model: TrafficModel::Road(VehicleModel::Sedan),
            speed: 0.0,
            parked: true,
            pose: TrafficPose {
                id: 33,
                datum: [0.0, 0.0, 2.0],
                yaw: 0.0,
                pitch: 0.0,
                chassis: TrafficChassis::Class { length: 4.85, width: 1.84 },
            },
        };
        ContactTraffic::sync(&mut world, &mut scripted, DVec3::ZERO, 0.0, WeatherPhysics::default(), [parked]);
        {
            let h = world.contact_traffic.drivers[&33].car.body;
            let p = world.physics.bodies[h].translation();
            world.physics.bodies[h].set_translation([p.x + 1.5, p.y, p.z + 1.0].into(), true);
        }
        ContactTraffic::sync(&mut world, &mut scripted, DVec3::new(0.0, 0.0, -40.0), 0.0, WeatherPhysics::default(), [parked]);
        assert!(world.contact_traffic.drivers.is_empty());
        let obs = world.contact_traffic.active_observations(&world);
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].0, 33);
        assert!((obs[0].1[0] - 1.5).abs() < 0.05 && (obs[0].1[2] - 3.0).abs() < 0.05);
        assert!((obs[0].3 - 4.85).abs() < 1e-3 && (obs[0].4 - 1.84).abs() < 1e-3);
    }

    #[test]
    fn traffic_driver_caps_throttle_and_does_not_ram_when_blocked() {
        let mut world = world();
        world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
        let weather = WeatherPhysics::default();

        // 1) Lagging far behind goal while slow (no contact yet): must cap throttle smoothly
        // rather than flooring full throttle at t.speed + 2.0.
        let mut driver = TrafficDriver::spawn(
            &mut world,
            TrafficTarget {
                model: TrafficModel::Road(VehicleModel::Sedan),
                speed: 0.0,
                parked: false,
                pose: TrafficPose {
                    id: 1,
                    datum: [0.0, 0.0, 0.0],
                    yaw: 0.0,
                    pitch: 0.0,
                    chassis: TrafficChassis::Class { length: 4.85, width: 1.84 },
                },
            },
        );
        driver.target.pose.datum = [0.0, 0.0, 6.0];
        driver.target.speed = 10.0;
        driver.drive(&mut world, &weather);
        assert!(
            driver.car.controls.throttle <= 0.25,
            "lagging slow car must not floor throttle, got {}",
            driver.car.controls.throttle
        );

        // 2) Physically blocked by a stationary vehicle directly ahead: must stop without
        // ramming/shoving the blocker even as the route cursor runs far ahead.
        let mut blocker = Vehicle::spawn(
            &mut world,
            VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }.spec(),
            DVec3::new(0.0, 0.0, 5.2),
            0.0,
        );
        let initial_blocker_z = blocker.datum(&world).z;
        for step in 0..150 {
            driver.target.pose.datum = [0.0, 0.0, 6.0 + step as f32 * 0.12];
            driver.target.speed = 10.0;
            driver.drive(&mut world, &weather);
            blocker.park(&mut world);
            world.step_physics();
        }
        let pushed = blocker.datum(&world).z - initial_blocker_z;
        assert!(
            pushed < 0.35,
            "blocked traffic driver should not shove stationary car ahead, pushed {pushed:.3} m"
        );
        assert!(
            driver.car.controls.throttle <= 0.25,
            "blocked traffic driver throttle should stay low/zero, got {}",
            driver.car.controls.throttle
        );
    }

    #[test]
    fn lagging_slow_vehicles_climb_uphill_grade_without_stalling_or_rolling_back() {
        struct Slope(f64);
        impl GroundProvider for Slope {
            fn ground_y(&self, _: f64, z: f64) -> f64 {
                self.0 * z
            }
        }
        let weather = WeatherPhysics::default();
        for (model, length, width, grade) in [
            (TrafficModel::Road(VehicleModel::Sedan), 4.85_f32, 1.84_f32, 0.10_f64),
            (TrafficModel::CityBus, 12.2_f32, 2.58_f32, 0.05_f64),
        ] {
            let mut world = CollisionWorld::new(Arc::new(Slope(grade)), Arc::new(BuildingSet::empty()), 1);
            world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
            let pitch = grade.atan() as f32;
            let mut driver = TrafficDriver::spawn(
                &mut world,
                TrafficTarget {
                    model,
                    speed: 0.0,
                    parked: false,
                    pose: TrafficPose {
                        id: 1,
                        datum: [0.0, 0.0, 0.0],
                        yaw: 0.0,
                        pitch,
                        chassis: TrafficChassis::Class { length, width },
                    },
                },
            );
            // Let the suspension settle on the slope before releasing the car to climb.
            driver.target.parked = true;
            for _ in 0..60 {
                driver.drive(&mut world, &weather);
                world.step_physics();
            }
            driver.target.parked = false;
            let start_z = driver.car.datum(&world).z;
            let mut min_z = start_z;
            for step in 0..240 {
                let gz = (start_z + 5.0 + step as f64 * 0.12) as f32;
                driver.target.pose.datum = [0.0, (grade * f64::from(gz)) as f32, gz];
                driver.target.speed = 8.0;
                driver.drive(&mut world, &weather);
                world.step_physics();
                min_z = min_z.min(driver.car.datum(&world).z);
            }
            let climbed = driver.car.datum(&world).z - start_z;
            let end_speed = driver.car.forward_speed(&world);
            assert!(
                min_z >= start_z - 0.15,
                "{model:?} on {:.0}% grade rolled back by {:.3} m",
                grade * 100.0,
                start_z - min_z
            );
            assert!(
                climbed > 1.5 && end_speed > 0.8,
                "{model:?} on {:.0}% grade stalled: climbed {climbed:.3} m, speed {end_speed:.3} m/s",
                grade * 100.0
            );
        }
    }

    struct Kerb;
    impl GroundProvider for Kerb {
        fn ground_y(&self, x: f64, _: f64) -> f64 { if x > 0.0 { 0.18 } else { 0.0 } }
    }
    struct Camber;
    impl GroundProvider for Camber {
        fn ground_y(&self, x: f64, _: f64) -> f64 { 0.2 * x }
    }

    /// A traffic car woken on a kerb edge, a slope or where another car stands does not roll
    /// onto its side.
    #[test]
    fn a_woken_car_is_never_thrown_on_its_side() {
        let run = |label: &str, ground: Arc<dyn GroundProvider>, moving: bool, under: Option<(f64, f64)>, most: f64| {
            for model in [TrafficModel::Road(VehicleModel::Sedan), TrafficModel::CityBus, TrafficModel::Road(VehicleModel::DeliveryVan), TrafficModel::Road(VehicleModel::Hatchback)] {
                let mut world = CollisionWorld::new(ground.clone(), Arc::new(BuildingSet::empty()), 1);
                world.load_blocking(DVec3::ZERO, crate::world::STEP_RADIUS_M);
                let mut scripted = TrafficBodies::default();
                let mut t = target(model, 4.85);
                t.parked = !moving;
                t.speed = if moving { 8.0 } else { 0.0 };
                if let Some((x, z)) = under {
                    let _ = Vehicle::spawn(&mut world, VehicleSpec::sedan(), DVec3::new(x, 0.0, z), 0.0);
                    for _ in 0..60 { world.step_physics(); }
                }
                let (mut worst, mut z) = (0.0_f64, 0.0_f32);
                let mut woke = false;
                for _ in 0..240 {
                    z += t.speed / 60.0;
                    let mut now = t;
                    now.pose.datum = [0.0, 0.0, z];
                    ContactTraffic::sync(&mut world, &mut scripted, DVec3::new(0.0, 0.0, f64::from(z) - 4.0), 8.0, WeatherPhysics::default(), [now]);
                    world.step_physics();
                    if let Some(d) = world.contact_traffic.drivers.get(&1) {
                        woke = true;
                        let up = d.car.pose(&world).1 * DVec3::Y;
                        worst = worst.max(up.y.clamp(-1.0, 1.0).acos().to_degrees());
                    }
                }
                assert!(worst < most, "{label} {model:?} moving={moving}: {worst:.0} deg");
                // clear road, or a car it has driven past: it has a body
                assert!(woke || under.is_some(), "{label} {model:?}: never woken");
            }
        };
        for moving in [false, true] {
            run("kerb", Arc::new(Kerb), moving, None, 8.0);
            run("camber", Arc::new(Camber), moving, None, 18.0);
            for (name, at) in [("same place", (0.0, 0.0)), ("half beside", (1.0, 0.0)), ("nose on", (0.0, 2.5)), ("quarter", (0.9, 1.5))] {
                run(name, Arc::new(Flat), moving, Some(at), 20.0);
            }
        }
    }
}

