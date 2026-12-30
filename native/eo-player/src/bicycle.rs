//! A local commuter bicycle. The two tyre contacts support one CCD rigid body.
//! Steering follows the single-track wheelbase. The rider balances roll into
//! the turn, and the freewheel disconnects the cranks while coasting.
//!
//! The power balance uses rolling resistance, gravity and quadratic air drag
//! (Martin et al., J. Appl. Biomech. 14, 276–291, doi:10.1123/jab.14.3.276).
//! Rider power, grip and control response are gameplay tuning for this bicycle.

use crate::camera::DriveCamera;
use crate::character::Character;
use crate::tuning::{FIXED_STEP_S, GRAVITY_MPS2, capsule};
use crate::world::{CollisionWorld, RayHit, layer};
use crate::{Mode, Player, StepInput, WeatherPhysics};
use glam::{DQuat, DVec3};
use rapier3d::prelude::*;

// Body-space geometry of the shipped commuter. +Z faces forward, +X is left.
pub const FRONT_AXLE_Z: f64 = 0.55;
pub const REAR_AXLE_Z: f64 = -0.53;
pub const WHEEL_RADIUS: f64 = 0.349;
pub const WHEELBASE: f64 = FRONT_AXLE_Z - REAR_AXLE_Z;
pub const SADDLE: DVec3 = DVec3::new(0.0, 0.945, -0.245);
const LEFT_GRIP: DVec3 = DVec3::new(0.265, 1.025, 0.245);
const MOUNT_TICKS: u16 = 52;
const DISMOUNT_TICKS: u16 = 48;
const STEP_OFF_SPEED: f64 = 0.40;
const AXLE_PROBE_GAP: f64 = 0.115;
const WEIGHT_KG: f64 = 90.0; // rider and a 15 kg equipped city bicycle
const STEP_OVER_M: f64 = 0.82;

#[derive(Clone, Copy, Debug)]
pub struct BicycleRider {
    pub index: usize,
    /// Zero at the starting foot position, one at the saddle.
    pub mount_fraction: f64,
    pub standing_feet: DVec3,
    pub standing_yaw: f64,
    pub side: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Transfer {
    feet: DVec3,
    yaw: f64,
    side: f64,
    tick: u16,
    leaving: bool,
}

impl Transfer {
    fn fraction(self) -> f64 {
        if self.leaving {
            1.0 - f64::from(self.tick) / f64::from(DISMOUNT_TICKS)
        } else {
            f64::from(self.tick) / f64::from(MOUNT_TICKS)
        }
    }
}

pub struct Bicycle {
    pub body: RigidBodyHandle,
    tires: ColliderHandle,
    rider: ColliderHandle,
    /// Road datum below the frame, in world coordinates.
    pub datum: DVec3,
    pub yaw: f64,
    /// Positive climbing, positive lean/steer turns left.
    pub pitch: f64,
    pub lean: f64,
    pub steer: f64,
    /// Positive rotation in radians as the bike rolls and pedals forward.
    pub wheel_angle: f64,
    pub crank_angle: f64,
    pub speed: f64,
    /// The frame enamel in the renderer's packed RGBA representation.
    pub paint: u32,
}

struct TireSupport {
    pitch: f64,
    normal: DVec3,
    clearance: f64,
}

fn rapier_vec(v: DVec3) -> Vector {
    Vector::from_array(v.as_vec3().to_array())
}
fn world_vec(v: Vector) -> DVec3 {
    DVec3::from_array(v.to_array().map(f64::from))
}
fn pose(p: DVec3, r: DQuat) -> Pose {
    Pose::from_parts(rapier_vec(p), Rotation::from_array(r.as_quat().to_array()))
}

fn groups() -> InteractionGroups {
    InteractionGroups::new(
        layer::VEHICLE,
        Character::filter() | layer::CHARACTER | layer::BOAT_HULL,
        InteractionTestMode::And,
    )
}

fn clearance(
    world: &CollisionWorld,
    at: Pose,
    shape: &dyn Shape,
    omit: Option<RigidBodyHandle>,
) -> bool {
    let mut filter = QueryFilter::default().groups(InteractionGroups::new(
        Group::ALL,
        Character::filter() | layer::BOAT_HULL,
        InteractionTestMode::And,
    ));
    if let Some(body) = omit {
        filter = filter.exclude_rigid_body(body);
    }
    world
        .physics
        .intersect_shape(at, shape, filter)
        .next()
        .is_none()
}

fn floor(world: &CollisionWorld, origin: DVec3, reach: f64) -> Option<RayHit> {
    let hit = world.raycast(
        origin,
        DVec3::NEG_Y,
        reach,
        layer::STREET | layer::WORLD,
        None,
    )?;
    let c = &world.physics.colliders[hit.collider];
    let supported = c.collision_groups().memberships.contains(layer::STREET)
        || c.shape().as_heightfield().is_some();
    (supported && hit.normal.y >= capsule::MAX_SLOPE_DEGREES.to_radians().cos()).then_some(hit)
}

fn above_water(world: &CollisionWorld, ground: DVec3) -> bool {
    world
        .ground
        .water_column(ground.x, ground.z)
        .is_none_or(|(_, surface)| ground.y >= surface - 0.10)
}

// The actual wheel envelopes catch kerbs and thin walls. The swept upper frame
// and handlebars catch cross bars. A separate rider capsule adds head clearance.
fn frame_shape() -> SharedShape {
    let tyre = SharedShape::round_cylinder(0.010, (WHEEL_RADIUS - 0.012) as f32, 0.012);
    let axle = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    SharedShape::compound(vec![
        (
            pose(DVec3::new(0.0, WHEEL_RADIUS, FRONT_AXLE_Z), axle),
            tyre.clone(),
        ),
        (pose(DVec3::new(0.0, WHEEL_RADIUS, REAR_AXLE_Z), axle), tyre),
        (
            pose(DVec3::new(0.0, 0.56, -0.02), DQuat::IDENTITY),
            SharedShape::round_cuboid(0.07, 0.20, 0.35, 0.035),
        ),
        (
            pose(DVec3::new(0.0, LEFT_GRIP.y, LEFT_GRIP.z), DQuat::IDENTITY),
            SharedShape::round_cuboid(LEFT_GRIP.x as f32, 0.016, 0.025, 0.018),
        ),
    ])
}

impl Bicycle {
    pub fn rotation(&self) -> DQuat {
        self.upright() * DQuat::from_rotation_z(-self.lean)
    }

    fn upright(&self) -> DQuat {
        DQuat::from_rotation_y(self.yaw) * DQuat::from_rotation_x(-self.pitch)
    }

    /// At least one tyre has a rideable surface within its contact probe.
    pub fn grounded(&self, world: &CollisionWorld) -> bool {
        self.support(world).is_some()
    }

    fn stable_for_transfer(&self, world: &CollisionWorld) -> bool {
        world.physics.bodies[self.body].linvel().length_squared() <= (STEP_OFF_SPEED as f32).powi(2)
            && self.grounded(world)
    }

    fn support(&self, world: &CollisionWorld) -> Option<TireSupport> {
        let rot = self.upright();
        let axle = rot * DVec3::X;
        let wheel = |z| {
            let hub = self.datum + rot * DVec3::new(0.0, WHEEL_RADIUS, z);
            let hit = floor(
                world,
                hub,
                WHEEL_RADIUS / self.pitch.cos().max(0.70) + AXLE_PROBE_GAP,
            )?;
            let rim = WHEEL_RADIUS * (1.0 - axle.dot(hit.normal).powi(2)).max(0.0).sqrt();
            let gap = (hub - hit.point).dot(hit.normal) - rim;
            Some((hit, gap))
        };
        let (pitch, (contact, clearance)) = match (wheel(FRONT_AXLE_Z), wheel(REAR_AXLE_Z)) {
            (Some(front), Some(rear)) => {
                let delta = front.0.point - rear.0.point;
                let pitch = delta.y.atan2(delta.with_y(0.0).length());
                (pitch, if front.1 < rear.1 { front } else { rear })
            }
            (Some(hit), None) | (None, Some(hit)) => (self.pitch, hit),
            _ => return None,
        };
        Some(TireSupport {
            pitch,
            normal: contact.normal,
            clearance,
        })
    }

    fn set_ridden(&self, world: &mut CollisionWorld, ridden: bool) {
        // Locked collision tyres carry the contacts. Tangential grip and rolling
        // losses come from the wheel model while ridden; Coulomb friction on
        // a non-spinning collision cylinder would also apply a sliding brake.
        world.physics.colliders[self.tires].set_friction(if ridden { 0.0 } else { 0.90 });
        world.physics.colliders[self.rider].set_enabled(ridden);
        world.physics.bodies[self.body].wake_up(true);
    }

    fn ride(&mut self, world: &mut CollisionWorld, input: &StepInput, weather: &WeatherPhysics) {
        let Some(contact) = self.support(world) else {
            return;
        };
        let dt = FIXED_STEP_S;
        let traction = 1.0 - 0.36 * weather.wetness.clamp(0.0, 1.0);
        let pedal = if input.keyboard_forward {
            1.0
        } else {
            input.throttle.clamp(0.0, 1.0)
        };
        let brake = if input.keyboard_reverse || input.handbrake {
            1.0
        } else {
            input.brake.clamp(0.0, 1.0)
        };
        let power = if input.sprint { 470.0 } else { 230.0 };
        let prev = self.upright() * DVec3::Z;
        let vel = world_vec(world.physics.bodies[self.body].linvel());
        let speed = vel.dot(prev);

        let cruise_accel = (power / (WEIGHT_KG * speed.max(1.0))).min(1.75);
        // Project gusts onto the pitched frame. An overtaking tailwind can
        // accelerate the rider, while rolling resistance always opposes travel.
        let [wx, wz] = weather.effective_wind();
        let air = wx * prev.x + wz * prev.z - speed;
        let air_accel = 0.0039 * air * air.abs();
        let drive = if brake > 0.0 {
            0.0
        } else {
            pedal * cruise_accel
        };
        // Apply braking against motion in either direction. Account for the
        // gravity impulse Rapier is about to add so a held brake also holds a hill.
        let gravity = world_vec(world.physics.gravity) * dt;
        let gravity_step = gravity.dot(prev);
        let free_speed = speed + (drive + air_accel) * dt + gravity_step;
        let resistance = (0.055 + 4.8 * traction * brake) * dt;
        let next = free_speed - free_speed.clamp(-resistance, resistance);

        let lateral_limit = 4.8 * traction;
        let lock = (lateral_limit * WHEELBASE / speed.abs().max(0.1).powi(2))
            .atan()
            .min(0.73);
        let target_steer = input.steer.clamp(-1.0, 1.0) * lock;
        self.steer += (target_steer - self.steer) * (1.0 - (-dt / 0.115).exp());
        let yaw_rate = (next / WHEELBASE) * self.steer.tan();
        self.yaw += yaw_rate * dt;
        self.pitch += (contact.pitch - self.pitch) * (1.0 - (-dt / 0.065).exp());
        let lean_target = (next * yaw_rate / GRAVITY_MPS2).atan().clamp(-0.67, 0.67);
        self.lean += (lean_target - self.lean) * (1.0 - (-dt / 0.18).exp());
        let orientation = self.upright();
        let forward = orientation * DVec3::Z;
        let up = orientation * DVec3::Y;
        // The rear contact follows its wheel plane. The reference point between
        // the axles moves with a small sideslip during a tight turn.
        let left = orientation * DVec3::X;
        let target_lateral = -REAR_AXLE_Z * yaw_rate;
        let slip = vel.dot(left);
        let lateral =
            slip + (target_lateral - slip).clamp(-7.5 * traction * dt, 7.5 * traction * dt);
        let normal_speed = vel.dot(up);
        let mut velocity = forward * (next - gravity_step) + left * lateral + up * normal_speed;
        // Enforce the rolling tyre contact even on a zero-thickness road triangle.
        // A free gap allows downward motion, an absent contact leaves gravity alone.
        let allowed_inward = (-contact.clearance / dt).min(0.70);
        let correction = (allowed_inward - (velocity + gravity).dot(contact.normal)).max(0.0);
        velocity += contact.normal * correction;
        let body = &mut world.physics.bodies[self.body];
        body.set_rotation(Rotation::from_array(orientation.as_quat().to_array()), true);
        body.set_linvel(rapier_vec(velocity), true);
        if drive > 0.0 {
            // A freewheel leaves both pedals where the rider stopped pushing.
            // At riding speed the rider selects a gear to stay near 75 rpm.
            let cadence = (speed.max(0.0) / (WHEEL_RADIUS * 2.55)).min(8.3);
            self.crank_angle = (self.crank_angle + cadence * dt).rem_euclid(std::f64::consts::TAU);
        }
    }

    /// A bicycle left behind waits at its last physical pose while its floor
    /// is out of the tile stream. Returning to the area restores its contacts.
    pub(crate) fn stream_parked(&self, world: &mut CollisionWorld) {
        let resident = world.is_resident(self.datum.x, self.datum.z);
        let body = &mut world.physics.bodies[self.body];
        if resident != body.is_enabled() {
            body.set_enabled(resident);
        }
    }

    pub(crate) fn sync(&mut self, world: &CollisionWorld) {
        let body = &world.physics.bodies[self.body];
        let forward = self.upright() * DVec3::Z;
        let at = world_vec(body.translation());
        let travelled = (at - self.datum).dot(forward);
        self.wheel_angle =
            (self.wheel_angle + travelled / WHEEL_RADIUS).rem_euclid(std::f64::consts::TAU);
        self.datum = at;
        self.speed = world_vec(body.linvel()).dot(forward);
    }
}

impl Player {
    /// Place a bicycle on a clear, supported surface at the requested level.
    pub fn spawn_bicycle(
        &mut self,
        world: &mut CollisionWorld,
        at: DVec3,
        yaw: f64,
        paint: u32,
    ) -> Option<usize> {
        if !at.is_finite() || !yaw.is_finite() {
            return None;
        }
        let heading = DQuat::from_rotation_y(yaw);
        let wheel = |z| floor(world, at + heading * DVec3::Z * z + DVec3::Y * 0.75, 1.50);
        let (front, rear) = (wheel(FRONT_AXLE_Z)?, wheel(REAR_AXLE_Z)?);
        if !above_water(world, front.point) || !above_water(world, rear.point) {
            return None;
        }
        let pitch = (front.point.y - rear.point.y).atan2(WHEELBASE);
        let datum = rear.point.lerp(front.point, -REAR_AXLE_Z / WHEELBASE) + DVec3::Y * 0.025;
        let rotation = heading * DQuat::from_rotation_x(-pitch);
        let frame = frame_shape();
        let pos = pose(datum, rotation);
        if !clearance(world, pos, frame.as_ref(), None) {
            return None;
        }
        let body = world.physics.insert_body(
            RigidBodyBuilder::dynamic()
                .pose(pos)
                .ccd_enabled(true)
                .lock_rotations(),
        );
        let tires = world.physics.insert_collider(
            ColliderBuilder::new(frame)
                .mass(15.0)
                .restitution(0.0)
                .friction(0.90)
                .friction_combine_rule(CoefficientCombineRule::Min)
                .collision_groups(groups()),
            Some(body),
        );
        let rider = world.physics.insert_collider(
            ColliderBuilder::capsule_y(0.26, 0.20)
                .translation(Vector::new(0.0, 1.37, -0.15))
                .mass((WEIGHT_KG - 15.0) as f32)
                .collision_groups(groups())
                .enabled(false),
            Some(body),
        );
        world.physics.detect_collisions(&(), &());
        let i = self.bicycles.len();
        self.bicycles.push(Bicycle {
            body,
            tires,
            rider,
            datum,
            yaw,
            pitch,
            lean: 0.0,
            steer: 0.0,
            wheel_angle: 0.0,
            crank_angle: 0.0,
            speed: 0.0,
            paint,
        });
        Some(i)
    }

    fn bicycle_path(&self, world: &CollisionWorld, bike: &Bicycle, feet: DVec3) -> bool {
        let saddle = bike.datum + bike.upright() * SADDLE;
        let from = feet + DVec3::Y * (capsule::HALF_HEIGHT_M + capsule::RADIUS_M);
        let to = saddle + DVec3::Y * 0.15;
        let delta = to - from;
        let reach = delta.length();
        if reach > 0.001
            && world
                .sphere_cast(
                    from,
                    delta / reach,
                    reach,
                    capsule::RADIUS_M,
                    Character::filter(),
                    Some(bike.body),
                )
                .is_some()
        {
            return false;
        }
        let upper = pose(
            bike.datum + bike.upright() * DVec3::new(0.0, 1.37, -0.15),
            bike.upright(),
        );
        clearance(world, upper, &Capsule::new_y(0.26, 0.20), Some(bike.body))
    }

    /// A bike near enough to reach the saddle from the player's current level.
    pub fn nearby_bicycle(&self, world: &CollisionWorld) -> Option<usize> {
        let pinned = match self.mount_target {
            Some(crate::player::MountTarget::Bicycle(i)) => Some(i),
            Some(_) => return None,
            None => None,
        };
        self.reachable_bicycles(world)
            .filter(|(i, _, _)| pinned.is_none_or(|id| id == *i))
            .min_by(|a, b| a.2.total_cmp(&b.2)).map(|v| v.0)
    }

    pub fn reachable_bicycles<'a>(&'a self, world: &'a CollisionWorld) -> impl Iterator<Item = (usize, DVec3, f64)> + 'a {
        let feet = self.character.feet();
        let eligible = self.mode == Mode::OnFoot && self.lift.is_none() && !self.bicycles.is_empty() && !self.is_swimming(world);
        self.bicycles.iter().enumerate().filter_map(move |(i, bike)| {
            let local = bike.upright().inverse() * (feet - bike.datum);
            let reach = local.x.hypot(local.z - SADDLE.z);
            (eligible && reach <= 1.55 && local.y.abs() <= 0.52
                && bike.stable_for_transfer(world) && self.bicycle_path(world, bike, feet))
                .then(|| (i, bike.datum + bike.upright() * SADDLE, reach))
        })
    }

    pub(crate) fn try_mount_bicycle(&mut self, world: &mut CollisionWorld) -> bool {
        let Some(i) = self.nearby_bicycle(world) else {
            return false;
        };
        let bike = &self.bicycles[i];
        let feet = self.character.feet();
        let local = bike.upright().inverse() * (feet - bike.datum);
        let side = if local.x >= 0.0 { 1.0 } else { -1.0 };
        self.bicycle_transfer = Some(Transfer {
            feet,
            yaw: self.facing_yaw,
            side,
            tick: 0,
            leaving: false,
        });
        self.mode = Mode::Cycling(i);
        self.drive_cam = DriveCamera::default();
        self.momentum.reset();
        true
    }

    fn bicycle_footing(&self, world: &CollisionWorld, bike: &Bicycle, at: DVec3) -> Option<DVec3> {
        let hit = floor(world, at + DVec3::Y * 0.50, 1.10)?;
        let radius = capsule::RADIUS_M;
        let feet = hit.point + DVec3::Y * radius * (1.0 / hit.normal.y - 1.0);
        if !above_water(world, feet) || !self.bicycle_path(world, bike, feet) {
            return None;
        }
        let half = (capsule::HALF_HEIGHT_M + capsule::RADIUS_M);
        let center = feet + DVec3::Y * (half + capsule::CONTROLLER_OFFSET_M + 0.01);
        clearance(
            world,
            pose(center, DQuat::IDENTITY),
            &Capsule::new_y((half - radius) as f32, radius as f32),
            None,
        )
        .then_some(feet)
    }

    pub(crate) fn try_leave_bicycle(&mut self, world: &CollisionWorld, i: usize) {
        let bike = &self.bicycles[i];
        if self.bicycle_transfer.is_some() || !bike.stable_for_transfer(world) {
            return;
        }
        for side in [1.0, -1.0] {
            let at = bike.datum + bike.upright() * DVec3::new(side * STEP_OVER_M, 0.0, SADDLE.z);
            if let Some(feet) = self.bicycle_footing(world, bike, at) {
                self.bicycle_transfer = Some(Transfer {
                    feet,
                    yaw: bike.yaw,
                    side,
                    tick: 0,
                    leaving: true,
                });
                break;
            }
        }
    }

    pub fn bicycle_rider(&self) -> Option<BicycleRider> {
        let Mode::Cycling(index) = self.mode else {
            return None;
        };
        let bike = self.bicycles.get(index)?;
        let t = self.bicycle_transfer;
        Some(BicycleRider {
            index,
            mount_fraction: t.map_or(1.0, Transfer::fraction),
            standing_feet: t.map_or(bike.datum, |t| t.feet),
            standing_yaw: t.map_or(bike.yaw, |t| t.yaw),
            side: t.map_or(1.0, |t| t.side),
        })
    }

    pub(crate) fn cycle_step(&mut self, world: &mut CollisionWorld, input: &StepInput, i: usize) {
        if self.bicycle_transfer.is_some() {
            let brake = StepInput {
                handbrake: true,
                ..Default::default()
            };
            self.bicycles[i].ride(world, &brake, &self.weather);
        } else {
            self.bicycles[i].ride(world, input, &self.weather);
        }
    }

    pub(crate) fn follow_bicycle(
        &mut self,
        world: &mut CollisionWorld,
        i: usize,
        look_behind: bool,
    ) {
        let bike = &self.bicycles[i];
        // If both wheels have gone into deep water, the rider lets go beside
        // the bicycle. Use the same feet depth as the ordinary swim entry.
        if let Some((floor, surface)) = world.ground.water_column(bike.datum.x, bike.datum.z)
            && surface - floor > crate::swim::ENTER_DEPTH_M
            && bike.datum.y < surface - WHEEL_RADIUS * 2.0
        {
            for side in [1.0, -1.0] {
                let at =
                    bike.datum + DQuat::from_rotation_y(bike.yaw) * DVec3::X * (side * STEP_OVER_M);
                let Some((bed, water)) = world.ground.water_column(at.x, at.z) else {
                    continue;
                };
                if water - bed <= crate::swim::ENTER_DEPTH_M {
                    continue;
                }
                let feet = at.with_y((water - crate::swim::DRAFT_M).max(bed + 0.03));
                let center = feet + DVec3::Y * (capsule::HALF_HEIGHT_M + capsule::RADIUS_M);
                let shape = Capsule::new_y(
                    ((capsule::HALF_HEIGHT_M + capsule::RADIUS_M) - capsule::RADIUS_M) as f32,
                    capsule::RADIUS_M as f32,
                );
                let from = bike.datum + DVec3::Y * 1.1;
                let delta = center - from;
                if clearance(world, pose(center, DQuat::IDENTITY), &shape, None)
                    && world
                        .sphere_cast(
                            from,
                            delta.normalize_or_zero(),
                            delta.length(),
                            capsule::RADIUS_M,
                            Character::filter(),
                            Some(bike.body),
                        )
                        .is_none()
                {
                    let yaw = bike.yaw;
                    self.release_bicycle(world);
                    self.leave_vehicle(feet, yaw);
                    return;
                }
            }
        }
        if let Some(mut t) = self.bicycle_transfer {
            t.tick += 1;
            let end = if t.leaving {
                DISMOUNT_TICKS
            } else {
                MOUNT_TICKS
            };
            if t.tick >= end {
                self.bicycle_transfer = None;
                let local = bike.upright().inverse() * (t.feet - bike.datum);
                let reachable = local.x.hypot(local.z - SADDLE.z) <= 1.70
                    && local.y.abs() <= 0.55
                    && bike.stable_for_transfer(world);
                if t.leaving {
                    if reachable && let Some(feet) = self.bicycle_footing(world, bike, t.feet) {
                        bike.set_ridden(world, false);
                        self.leave_vehicle(feet, bike.yaw);
                        return;
                    }
                } else if reachable && self.bicycle_path(world, bike, t.feet) {
                    bike.set_ridden(world, true);
                } else {
                    self.leave_vehicle(t.feet, t.yaw);
                    return;
                }
            } else {
                self.bicycle_transfer = Some(t);
            }
        }
        self.character.teleport_feet(bike.datum);
        self.facing_yaw = bike.yaw;
        self.ground_speed = bike.speed.abs();
        self.drive_cam.update(FIXED_STEP_S, look_behind);
    }

    pub(crate) fn release_bicycle(&mut self, world: &mut CollisionWorld) {
        if let Mode::Cycling(i) = self.mode {
            self.bicycles[i].set_ridden(world, false);
            self.bicycle_transfer = None;
        }
    }
}
