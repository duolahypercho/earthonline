//! Trains and cyclists a car can hit (`--solid-traffic`).
//!
//! - A train car is a box that follows its drawn pose and feels nothing: it is some 20 times a
//!   car's mass or more. It moves by its velocity, so a contact pushes a car at the train's own
//!   speed however many physics steps a frame has.
//! - A cyclist is a 90 kg body (the player's own bicycle and rider, `bicycle.rs`) held upright
//!   on the route by a bounded force. A blow lets go of it: it tumbles, gets up and rides back.
//!   It exists only while a driven vehicle is near, as the walkers' bodies do
//!   (`people_contact.rs`), and is drawn from its body only once it has left its route.
//!
//! Both sit in the boat hulls' layer, which the player's car, the promoted traffic and the
//! player's bicycle meet. Scripted traffic does not: its boxes follow the simulation and may
//! pass closer to a cyclist than two solid bodies can. Nor does anyone on foot, so a rider can
//! still board a train.
//!
//! What a cyclist weighs and how they take a blow are the live settings `traffic/solid` (eo-data
//! `scoped`); [`Riders`] is them as they are now.

use crate::bicycle::{FRONT_AXLE_Z, REAR_AXLE_Z, WHEEL_RADIUS, WHEELBASE};
use crate::world::{CollisionWorld, layer};
use anyhow::Result;
use eo_data::material_live::LiveRecords;
use eo_data::scoped::Here;
use glam::{DVec3, Quat, Vec3};
use rapier3d::prelude::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

static SOLID_TRAFFIC: AtomicBool = AtomicBool::new(false);

/// (`--solid-traffic`) Set before the collision world is made (its yard fences are cooked with
/// the tiles). Off by default.
pub fn set_solid_traffic(on: bool) {
    SOLID_TRAFFIC.store(on, Ordering::Relaxed);
}

pub fn solid_traffic() -> bool {
    SOLID_TRAFFIC.load(Ordering::Relaxed)
}

/// Marks a cyclist's colliders, for a reader of contacts (`impacts.rs`).
pub const CYCLIST_USER_DATA: u128 = 0x4359_434c_4953_54; // "CYCLIST"

/// How fast a body closes on its drawn place, 1/s, and the most it adds to its velocity for it,
/// m/s. Estimate: a tenth of a second, a few frames.
const FOLLOW_RATE: f32 = 10.0;
const FOLLOW_MPS: f32 = 3.0;

/// The settings' record.
pub const RECORD: &str = "traffic/solid";

/// The numbers of the record [`RECORD`], which says what each is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Riders {
    pub rider_kg: f32,
    pub bicycle_kg: f32,
    pub knock_mps: f32,
    pub down_s: f32,
    pub fall_friction: f32,
}

impl Riders {
    /// As `s` has them now, everywhere in the world.
    pub fn of(s: &LiveRecords) -> Result<Self> {
        let get = |name| s.resolve_number(&format!("{RECORD}.{name}"), &Here::default(), f64::NAN).map(|v| v as f32);
        Ok(Self { rider_kg: get("rider_kg")?, bicycle_kg: get("bicycle_kg")?, knock_mps: get("knock_mps")?, down_s: get("down_s")?, fall_friction: get("fall_friction")? })
    }
}

/// The table's own.
impl Default for Riders {
    fn default() -> Self {
        let mut s = LiveRecords::default();
        // As with the cars' numbers, a broken table is an edit to fix.
        s.add_settings().and_then(|()| Self::of(&s)).unwrap_or_else(|e| panic!("{RECORD}: {e:#}"))
    }
}

/// The hardest a cyclist pulls, brakes or swerves, m/s2: the walkers' own limit. Estimate.
const RIDE_ACCEL: f32 = 7.0;
/// Further than this from the route, m, a cyclist is drawn from its body. Estimate: more than
/// the simulation's own step moves one between two frames.
const OFF_ROUTE_M: f32 = 0.6;
/// Closer than this, m, and upright, it is on it again. Estimate.
const ON_ROUTE_M: f32 = 0.15;
/// A cyclist gets a body when a driven vehicle's box is within this, m. Estimate: 45 m/s for one
/// frame at 15 Hz.
const NEAR_M: f32 = 3.0;

/// One car of a train as it is drawn: its box and how it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainBox {
    pub id: u64,
    pub centre: Vec3,
    pub rotation: Quat,
    /// Across, up, along.
    pub half: Vec3,
    pub velocity: Vec3,
}

/// A cyclist of the simulation: the bicycle's road datum, heading and speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CyclistTarget {
    pub id: u64,
    pub datum: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub speed: f32,
}

impl CyclistTarget {
    fn rotation(&self) -> Rotation {
        Rotation::from_rotation_y(self.yaw) * Rotation::from_rotation_x(-self.pitch)
    }
}

struct Train {
    body: RigidBodyHandle,
    half: Vec3,
    seen: u64,
}

struct Cyclist {
    body: RigidBodyHandle,
    target: CyclistTarget,
    riders: Riders,
    seen: u64,
    /// The velocity the last frame left it with.
    was: Vector,
    down_s: f32,
    off_route: bool,
}

/// The moving solids of one collision world.
#[derive(Default)]
pub struct MovingSolids {
    trains: BTreeMap<u64, Train>,
    cyclists: BTreeMap<u64, Cyclist>,
    generation: u64,
    /// None: the table's own, read for the first cyclist.
    riders: Option<Riders>,
    /// The revision `riders` was read at.
    tuned: Option<u64>,
}

fn vector(v: Vec3) -> Vector {
    Vector::from_array(v.to_array())
}

impl MovingSolids {
    pub fn len(&self) -> usize {
        self.trains.len() + self.cyclists.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trains.is_empty() && self.cyclists.is_empty()
    }

    /// Take the cyclists' numbers `read` gives, asked for again only when `at`, the settings'
    /// revision, is another than the last time.
    pub fn tune(&mut self, at: u64, read: impl FnOnce() -> Result<Riders>) {
        if self.tuned == Some(at) {
            return;
        }
        self.tuned = Some(at);
        match read() {
            Ok(riders) => self.riders = Some(riders),
            Err(e) => eprintln!("{RECORD}: {e:#}"),
        }
    }

    /// The train cars near the player, once a frame before the physics. A car not in the list
    /// is gone; one that jumped is placed anew, so nothing is swept across the street.
    pub fn sync_trains(&mut self, world: &mut CollisionWorld, boxes: impl IntoIterator<Item = TrainBox>) {
        self.generation += 1;
        let physics = &mut world.physics;
        for car in boxes {
            let (centre, rotation) = (vector(car.centre), Rotation::from_array(car.rotation.to_array()));
            if let Some(t) = self.trains.get_mut(&car.id) {
                let body = &mut physics.bodies[t.body];
                let error = centre - body.translation();
                if t.half == car.half && error.length() < car.half.z {
                    body.set_linvel(vector(car.velocity) + (error * FOLLOW_RATE).clamp_length_max(FOLLOW_MPS), true);
                    let turn = rotation * body.rotation().inverse();
                    let turn = if turn.w < 0.0 { -turn } else { turn }; // the short way round
                    body.set_angvel(turn.to_scaled_axis() * FOLLOW_RATE, true);
                    t.seen = self.generation;
                    continue;
                }
                physics.remove_body(t.body);
            }
            let body = physics.insert_body(
                RigidBodyBuilder::kinematic_velocity_based().pose(Pose::from_parts(centre, rotation)).linvel(vector(car.velocity)),
            );
            let groups = InteractionGroups::new(layer::BOAT_HULL, layer::VEHICLE, InteractionTestMode::And);
            physics.insert_collider(ColliderBuilder::cuboid(car.half.x, car.half.y, car.half.z).collision_groups(groups), Some(body));
            self.trains.insert(car.id, Train { body, half: car.half, seen: self.generation });
        }
        let generation = self.generation;
        self.trains.retain(|_, t| {
            if t.seen != generation {
                physics.remove_body(t.body);
            }
            t.seen == generation
        });
    }

    /// The cyclists near the player, once a frame before the physics (`dt`: the frame, s).
    pub fn sync_cyclists(&mut self, world: &mut CollisionWorld, dt: f32, targets: impl IntoIterator<Item = CyclistTarget>) {
        self.generation += 1;
        for target in targets {
            if let Some(c) = self.cyclists.get_mut(&target.id) {
                // the walkers' own limit for a target that jumped
                if c.target.datum.distance(target.datum) < 6.0 {
                    c.target = target;
                    c.seen = self.generation;
                    continue;
                }
                world.physics.remove_body(c.body);
                self.cyclists.remove(&target.id);
            }
            if driven_near(world, vector(target.datum)) && world.is_resident(target.datum.x.into(), target.datum.z.into()) {
                let riders = *self.riders.get_or_insert_with(Riders::default);
                self.cyclists.insert(target.id, Cyclist::new(&mut world.physics, target, riders, self.generation));
            }
        }
        let (generation, riders) = (self.generation, self.riders);
        self.cyclists.retain(|_, c| {
            let at = world.physics.bodies[c.body].translation();
            let keep = c.seen == generation && (c.off_route || driven_near(world, at));
            if keep {
                if let Some(now) = riders.filter(|now| *now != c.riders) {
                    c.weigh(&mut world.physics, now);
                }
                c.ride(world, dt);
            } else {
                world.physics.remove_body(c.body);
            }
            keep
        });
    }

    /// The cyclists off their route: id, road datum, rotation and speed along the bicycle, to
    /// draw instead of the simulation's. One riding on undisturbed is not among them.
    pub fn cyclist_poses<'a>(&'a self, physics: &'a PhysicsWorld) -> impl Iterator<Item = (u64, [f32; 3], [f32; 4], f32)> + 'a {
        self.cyclists.iter().filter(|(_, c)| c.off_route).map(|(&id, c)| {
            let b = &physics.bodies[c.body];
            (id, b.translation().to_array(), b.rotation().to_array(), b.linvel().dot(*b.rotation() * Vector::Z))
        })
    }
}

/// Whether a vehicle that moves by forces (the player's, or traffic promoted to a driven body)
/// is near a cyclist at `datum`.
fn driven_near(world: &CollisionWorld, datum: Vector) -> bool {
    let bounds = Aabb::from_half_extents(datum + Vector::Y, Vector::new(NEAR_M, 2.0, NEAR_M));
    let vehicles = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, layer::VEHICLE, InteractionTestMode::And));
    world.physics.intersect_aabb_conservative(bounds, vehicles).any(|(_, c)| {
        c.parent().and_then(|b| world.physics.bodies.get(b)).is_some_and(|b| b.is_dynamic()) && c.compute_aabb().intersects(&bounds)
    })
}

impl Cyclist {
    fn new(physics: &mut PhysicsWorld, target: CyclistTarget, riders: Riders, seen: u64) -> Self {
        let velocity = target.rotation() * Vector::Z * target.speed;
        let body = physics.insert_body(
            RigidBodyBuilder::dynamic()
                .pose(Pose::from_parts(vector(target.datum), target.rotation()))
                .linvel(velocity)
                .gravity_scale(0.0)
                .lock_rotations()
                // Predict contact across the narrow half-width of the
                // frame before a fast bumper crosses the rider.
                .soft_ccd_prediction(0.10)
                .ccd_enabled(true),
        );
        let groups = InteractionGroups::new(layer::BOAT_HULL, layer::WORLD | layer::STREET | layer::VEHICLE, InteractionTestMode::And);
        // From 10 cm over the road, so a grade does not catch the wheels, to the handlebar.
        let frame = ColliderBuilder::cuboid(0.10, 0.45, (WHEELBASE * 0.5 + WHEEL_RADIUS) as f32)
            .translation(Vector::new(0.0, 0.55, ((FRONT_AXLE_Z + REAR_AXLE_Z) * 0.5) as f32))
            .mass(riders.bicycle_kg);
        // The rider's upper body, as on the player's bicycle.
        let rider = ColliderBuilder::capsule_y(0.26, 0.20).translation(Vector::new(0.0, 1.37, -0.15)).mass(riders.rider_kg);
        for part in [frame, rider] {
            physics.insert_collider(part.collision_groups(groups).user_data(CYCLIST_USER_DATA), Some(body));
        }
        Self { body, target, riders, seen, was: velocity, down_s: 0.0, off_route: false }
    }

    /// Give the body it has the numbers a new one would get.
    fn weigh(&mut self, physics: &mut PhysicsWorld, now: Riders) {
        self.riders = now;
        for (&part, kg) in physics.bodies[self.body].colliders().iter().zip([now.bicycle_kg, now.rider_kg]) {
            physics.colliders[part].set_mass(kg);
            if self.down_s > 0.0 {
                physics.colliders[part].set_friction(now.fall_friction);
            }
        }
    }

    /// Hold the body on its route, let it fall when it was struck, and get it up again.
    fn ride(&mut self, world: &mut CollisionWorld, dt: f32) {
        let body = &world.physics.bodies[self.body];
        let (at, turned, velocity) = (body.translation(), *body.rotation(), body.linvel());
        if (velocity - self.was).length() > self.riders.knock_mps && self.down_s <= 0.0 {
            // The route constrained the rider upright during the impact.
            // Carry the off-centre part of the impulse into the first free
            // step, accounting for rotation in the mass at the contact.
            let body = &mut world.physics.bodies[self.body];
            body.lock_rotations(false, true);
            let com = body.center_of_mass();
            let mut torque = Vector::ZERO;
            for &part in body.colliders() {
                for pair in world.physics.narrow_phase.contact_pairs_with(part) {
                    let first = pair.collider1 == part;
                    for manifold in pair.solver_manifolds() {
                        let normal = if first { -manifold.data.normal } else { manifold.data.normal };
                        for p in &manifold.points {
                            let local = if first { p.local_p1 } else { p.local_p2 };
                            let arm = (world.physics.colliders[part].position() * local - com).cross(normal);
                            let spin = body.mass_properties().effective_world_inv_inertia * arm;
                            torque += arm * (p.data.impulse / (1.0 + body.mass() * arm.dot(spin)));
                        }
                    }
                }
            }
            body.apply_torque_impulse(torque, true);
            self.down_s = self.riders.down_s;
            self.off_route = true;
            // The sliding coefficient belongs to the fallen rider. Applying
            // it upright changes the collision that starts the fall.
            for &part in body.colliders() {
                let surface = &mut world.physics.colliders[part];
                surface.set_friction(self.riders.fall_friction);
                surface.set_friction_combine_rule(CoefficientCombineRule::Min);
            }
            body.set_gravity_scale(1.0, true);
            body.reset_forces(true);
        }
        self.was = velocity;
        if self.down_s > 0.0 {
            self.down_s -= dt;
            // it lies where it slid to until it is still
            if self.down_s > 0.0 || velocity.length() > 1.0 {
                self.down_s = self.down_s.max(1.0e-3);
                return;
            }
            let body = &mut world.physics.bodies[self.body];
            for &part in body.colliders() {
                let surface = &mut world.physics.colliders[part];
                surface.set_friction(ColliderBuilder::default_friction());
                surface.set_friction_combine_rule(CoefficientCombineRule::Average);
            }
            body.lock_rotations(true, true);
            body.set_gravity_scale(0.0, true);
        }
        let flat = Vector::new(1.0, 0.0, 1.0);
        let target = vector(self.target.datum);
        let gap = (target - at) * flat;
        let forward = self.target.rotation() * Vector::Z;
        self.off_route |= gap.length() > OFF_ROUTE_M;
        let (mut heading, mut road) = (self.target.rotation(), target.y);
        let mut wanted = forward * self.target.speed + (gap * 2.0).clamp_length_max(self.target.speed.max(2.0));
        if self.off_route {
            // away from the route the road under the body carries it, and it looks where it goes
            let probe = DVec3::new(at.x.into(), f64::from(at.y) + 1.0, at.z.into());
            if let Some(hit) = world.raycast(probe, DVec3::NEG_Y, 3.0, layer::WORLD | layer::STREET, None) {
                road = hit.point.y as f32;
            }
            if (wanted * flat).length() > 0.5 {
                heading = Rotation::from_rotation_y(wanted.x.atan2(wanted.z)) * Rotation::from_rotation_x(-self.target.pitch);
            }
            let upright = turned.dot(heading).abs() > 0.995;
            self.off_route = !(upright && gap.length() < ON_ROUTE_M);
        }
        wanted.y = ((road - at.y) * FOLLOW_RATE).clamp(-FOLLOW_MPS, FOLLOW_MPS) + if self.off_route { 0.0 } else { forward.y * self.target.speed };
        let mut pull = (wanted - velocity) * 8.0;
        let across = (pull * flat).clamp_length_max(RIDE_ACCEL);
        pull = Vector::new(across.x, pull.y.clamp(-RIDE_ACCEL, RIDE_ACCEL), across.z);
        let body = &mut world.physics.bodies[self.body];
        let turn = if self.off_route { 1.0 - (-4.0 * dt).exp() } else { 1.0 };
        body.set_rotation(turned.slerp(heading, turn), true);
        body.reset_forces(true);
        body.add_force(pull * (self.riders.rider_kg + self.riders.bicycle_kg), true);
    }
}
