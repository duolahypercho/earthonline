//! Realistic rigid-body physics for companion dogs (`--npc-life`, `--dog-physics`).
//!
//! Models each nearby companion dog (adult French bulldog, *Canis familiaris*)
//! as a dynamic Rapier rigid body with physically grounded mass, quadruped
//! proportions, paw traction, slope alignment, vehicle/player momentum transfer,
//! knockdown/recovery, and a taut-leash spring-damper attached at the collar.
//!
//! Dimensions come from `public/assets/animals/bulldog-lod0.provenance.json`
//! (`boundsM`: 0.184 m wide, 0.428 m tall at the ears, 0.499 m nose to rump).
//! The torso collider is a horizontal longitudinal capsule (`capsule_z`) with
//! radius 0.16 m and half-length 0.095 m (0.51 m total length, 0.32 m height —
//! above `capsule::MAX_STEP_HEIGHT_M` = 0.30 m so an on-foot player cannot
//! autostep onto the dog's back).

use crate::{CollisionWorld, people_contact::around_vehicle, tuning, world::layer};
use rapier3d::prelude::*;
use std::collections::{BTreeMap, HashSet};

/// Adult French bulldog mass at 1:1 scale, kg (AKC/FCI range 9–13 kg).
pub const DOG_MASS_KG: f32 = 11.5;
/// Reference on-foot human mass for player-vs-dog momentum transfer, kg.
pub const PLAYER_MASS_KG: f32 = 75.0;
/// Horizontal capsule radius at 1:1 scale, m (diameter 0.32 m > 0.30 m autostep).
pub const DOG_RADIUS_M: f32 = 0.16;
/// Horizontal capsule cylinder half-length along +Z at 1:1 scale, m (total length 0.51 m).
pub const DOG_HALF_LENGTH_M: f32 = 0.095;
/// Capsule centre height above the paws when upright on level ground, m.
pub const DOG_CENTER_FROM_FEET_M: f32 = DOG_RADIUS_M;
/// Paw-pad friction against asphalt/concrete.
pub const DOG_FRICTION: f32 = 0.55;
/// Soft-body restitution (low rebound).
pub const DOG_RESTITUTION: f32 = 0.06;
/// Maximum active horizontal paw acceleration, m/s^2.
pub const DOG_GAIT_ACCEL_MPS2: f32 = 8.5;
/// Default collar position in the dog's body-centre local frame when unprovided, m.
pub const DOG_DEFAULT_COLLAR_LOCAL: [f32; 3] = [0.0, 0.12, 0.16];
/// Maximum terrain slope angle the dog's spine tilts to match, degrees.
const MAX_SPINE_SLOPE_DEG: f32 = 28.0;
/// Dynamic-body activation radius around the player, m.
pub const DOG_SYNC_RADIUS_M: f32 = 24.0;
/// Hysteresis keep radius before an upright dog drops its dynamic body, m.
pub const DOG_KEEP_RADIUS_M: f32 = 28.0;
/// How far past its lead a dog's body may fall behind where it is drawn walking (stuck on an
/// escalator step it cannot climb, behind a bollard) before it is put back beside its owner, m.
/// Past it the drawn lead stretched taut from the owner's hand into a long straight line.
pub const DOG_LOST_SLACK_M: f32 = 2.0;
/// Cap on simultaneous dynamic dog rigid bodies near the player.
pub const MAX_DOG_BODIES: usize = 16;

/// Target state supplied each frame from the simulation/feed for one drawn dog.
#[derive(Clone, Copy, Debug)]
pub struct DogTarget {
    /// Stable identity `((region as u64) << 32) | walker_id as u64`.
    pub id: u64,
    /// Owner's `WalkingBodies` identity (for Newton's 3rd-law taut-leash tug), or `0` if none.
    pub owner_id: u64,
    /// Rendered model index (used to detect recycled slots).
    pub model: u32,
    /// Unadjusted route/sim feet position.
    pub feet: [f32; 3],
    /// Drawn grounded feet position.
    pub drawn: [f32; 3],
    /// Instance scale (`game_scale * people_scale`).
    pub scale: f32,
    /// Target yaw heading in radians (+Z forward, rotation about +Y).
    pub heading: f32,
    /// Current animation phase (0..1).
    pub phase: f32,
    /// One walk/run cycle stride length in metres (already scaled).
    pub stride_m: f32,
    /// Desired ground speed from the simulation, m/s.
    pub speed: f32,
    /// True while performing an in-place action (Bark, Pee, Poop, Crouch, Flip, SlideDown).
    pub action_in_place: bool,
    /// World position of the owner's right hand (leash anchor), if leashed.
    pub leash_anchor: Option<[f32; 3]>,
    /// Owner's horizontal velocity (m/s) for taut-leash relative velocity damping.
    pub owner_vel: [f32; 3],
    /// Collar attachment offset relative to the dog's feet in local space (already scaled).
    pub collar_from_feet: [f32; 3],
    /// Maximum taut leash length in metres (already scaled; <= 0 disables leash constraint).
    pub leash_length: f32,
}

impl DogTarget {
    fn travel(&self) -> Vector {
        if self.action_in_place || self.speed <= 0.0 {
            return Vector::ZERO;
        }
        Rotation::from_rotation_y(self.heading) * Vector::Z * self.speed
    }

    /// Collar offset relative to the dog's rigid-body centre in local space.
    fn collar_from_center(&self) -> Vector {
        let c = self.collar_from_feet;
        if c == [0.0, 0.0, 0.0] {
            Vector::from_array(DOG_DEFAULT_COLLAR_LOCAL) * self.scale
        } else {
            Vector::new(c[0], c[1] - DOG_CENTER_FROM_FEET_M * self.scale, c[2])
        }
    }
}

/// Physical pose read back each frame after Rapier steps.
#[derive(Clone, Copy, Debug)]
pub struct DogPose {
    pub model: u32,
    pub route_feet: [f32; 3],
    pub feet: [f32; 3],
    pub rotation: [f32; 4],
    pub velocity: [f32; 3],
    pub walking_speed: f32,
    pub phase: f32,
    /// True while knocked off balance by a vehicle or brisk player impact.
    pub unbalanced: bool,
    /// Instantaneous taut-leash pull force in Newtons (0 when slack).
    pub leash_tension_n: f32,
    /// Real rigid-body mass in kg.
    pub mass_kg: f32,
}

struct DogBody {
    handle: RigidBodyHandle,
    collider: ColliderHandle,
    target: DogTarget,
    seen: u64,
    unbalanced: u16,
    player_bump_cooldown: u16,
    struck: bool,
    phase: f32,
    walking_speed: f32,
    leash_tension_n: f32,
}

/// Dynamic Rapier rigid bodies for companion dogs near the local player.
#[derive(Default)]
pub struct DogBodies {
    bodies: BTreeMap<u64, DogBody>,
    colliders: HashSet<ColliderHandle>,
    pub vehicle_impacts: u64,
    pub player_bumps: u64,
    generation: u64,
}

impl DogBody {
    fn extent(&self) -> f32 {
        DOG_CENTER_FROM_FEET_M * self.target.scale
    }

    fn pose(&self, physics: &PhysicsWorld) -> DogPose {
        let body = &physics.bodies[self.handle];
        let extent = self.extent();
        DogPose {
            model: self.target.model,
            route_feet: self.target.feet,
            feet: (body.translation() - body.rotation() * Vector::Y * extent).to_array(),
            rotation: body.rotation().to_array(),
            velocity: body.linvel().to_array(),
            walking_speed: self.walking_speed,
            phase: self.phase,
            unbalanced: self.unbalanced > 0,
            leash_tension_n: self.leash_tension_n,
            mass_kg: body.mass(),
        }
    }

    /// Compute the desired quadruped spine "up" vector aligned to the terrain normal,
    /// clamped to `MAX_SPINE_SLOPE_DEG` so curb lips never tip the dog over.
    fn slope_up(ground_normal: Vector) -> Vector {
        let n = ground_normal.normalize_or_zero();
        if n == Vector::ZERO || n.y <= 0.55 {
            return Vector::Y;
        }
        let max_rad = MAX_SPINE_SLOPE_DEG.to_radians();
        let cos_angle = n.y.clamp(-1.0, 1.0);
        let angle = cos_angle.acos();
        if angle <= max_rad {
            return n;
        }
        let horiz = Vector::new(n.x, 0.0, n.z).normalize_or_zero();
        if horiz == Vector::ZERO {
            return Vector::Y;
        }
        (Vector::Y * max_rad.cos() + horiz * max_rad.sin()).normalize()
    }

    fn step(&mut self, world: &mut CollisionWorld) {
        let physics = &world.physics;
        let mut ground_normal = Vector::ZERO;
        self.struck = false;
        self.leash_tension_n = 0.0;
        self.player_bump_cooldown = self.player_bump_cooldown.saturating_sub(1);
        let mass = physics.bodies[self.handle].mass();
        for pair in physics.narrow_phase.contact_pairs_with(self.collider) {
            if !pair.has_any_active_contact() {
                continue;
            }
            let first = pair.collider1 == self.collider;
            let other = if first { pair.collider2 } else { pair.collider1 };
            // A collider removed since the last physics step keeps its pair until
            // the next one: skip it, as traffic_contact does.
            let Some(other) = physics.colliders.get(other) else { continue };
            let groups = other.collision_groups().memberships;
            // A dog returning to its owner can push against a stopped car.
            // A fresh knockdown needs a moving vehicle as well as an impulse.
            if groups.contains(layer::VEHICLE) && pair.total_impulse_magnitude() > mass * 1.1
                && other.parent().is_some_and(|h| {
                    physics.bodies[h].velocity_at_point(physics.bodies[self.handle].translation()).length() > 1.1
                })
            {
                self.struck |= self.unbalanced == 0;
                self.unbalanced = 90;
            }
            if groups.intersects(layer::WORLD | layer::STREET | layer::BOAT) {
                let sign = if first { -1.0 } else { 1.0 };
                for manifold in pair.manifolds() {
                    let normal = sign * manifold.data.normal;
                    if normal.y > ground_normal.y {
                        ground_normal = normal;
                    }
                }
            }
        }

        let dt = tuning::FIXED_STEP_S as f32;

        // Taut-leash constraint acts even while airborne or briefly unbalanced,
        // keeping the dog realistically tethered to the owner's hand.
        self.apply_leash_constraint(world, mass, dt);

        self.walking_speed = 0.0;
        if self.unbalanced > 0 {
            self.unbalanced -= 1;
            return;
        }
        if ground_normal.y <= 0.55 {
            return;
        }

        let extent = self.extent();
        let radius = DOG_RADIUS_M * self.target.scale;
        let body = &world.physics.bodies[self.handle];
        let route_heading = Rotation::from_rotation_y(self.target.heading);
        let upright = body.rotation() * Vector::Y;
        let target_up = Self::slope_up(ground_normal);
        let centre = body.translation();
        let horizontal_plane = Vector::new(1.0, 0.0, 1.0);
        let stance = Vector::from_array(self.target.drawn);
        let mut delta = (stance - centre) * horizontal_plane;
        if self.target.speed == 0.0 || self.target.action_in_place {
            let weight = (1.0 - delta.length() / radius.max(0.05)).clamp(0.0, 1.0);
            delta += upright * horizontal_plane * (extent * weight * 0.5);
        }
        let horizontal = body.linvel() * horizontal_plane;
        let correction_rate = if self.target.speed == 0.0 || self.target.action_in_place { 4.5 } else { 2.5 };
        let max_catchup = if self.target.action_in_place {
            1.4
        } else {
            self.target.speed.max(2.4) + 1.0
        };
        let mut goal = (self.target.travel() + delta * correction_rate).clamp_length_max(max_catchup);
        let feet = centre - upright * extent;

        // Steer around a blocking vehicle when catching up to the owner/route.
        let aligned = upright.dot(target_up);
        if delta.length_squared() > radius * radius && aligned >= 0.80 {
            goal = around_vehicle(&world.physics, centre, goal, radius, delta.length());
        }

        // Prevent blindly stepping off an unsupported sheer ledge (allows 15 cm SF curbs).
        let direction = goal.normalize_or_zero();
        if direction != Vector::ZERO && aligned >= 0.80 {
            let speed = horizontal.dot(direction).max(0.0);
            let stop_distance = speed * dt + speed * speed / (2.0 * DOG_GAIT_ACCEL_MPS2);
            let step = (0.24 * f64::from(self.target.scale)).max(0.18);
            let slope_limit = tuning::capsule::MAX_SLOPE_DEGREES.to_radians().cos();
            for distance in [radius, radius + stop_distance] {
                let ahead = direction * distance;
                let along_floor =
                    feet + ahead - Vector::Y * (ground_normal.dot(ahead) / ground_normal.y);
                let at = glam::DVec3::from(along_floor.to_array().map(f64::from));
                let support = world.raycast(
                    at + glam::DVec3::Y * step,
                    glam::DVec3::NEG_Y,
                    2.0 * step,
                    layer::STREET | layer::WORLD | layer::BOAT,
                    None,
                );
                if !support.is_some_and(|hit| hit.normal.y + 1e-5 >= slope_limit) {
                    goal = Vector::ZERO;
                    break;
                }
                if stop_distance < 0.01 {
                    break;
                }
            }
        }

        let body = &mut world.physics.bodies[self.handle];
        let facing = if !self.target.action_in_place && goal.length_squared() > 0.18 * 0.18 {
            Rotation::from_rotation_y(goal.x.atan2(goal.z))
        } else {
            route_heading
        };

        // Quadruped righting & slope-alignment PD torque controller.
        let tilt = upright.cross(target_up);
        let lean = tilt.length().atan2(upright.dot(target_up));
        let axis = if tilt.length_squared() > 1.0e-8 {
            tilt.normalize()
        } else {
            *body.rotation() * Vector::X
        };
        let spin = body.angvel();
        let spin_up = target_up * spin.dot(target_up);
        let tilt_speed = spin - spin_up;
        let tilt_accel = axis * (lean * 32.0) - tilt_speed * 10.0;

        let forward = *body.rotation() * Vector::Z;
        let wanted = facing * Vector::Z;
        let yaw_error = (forward.z * wanted.x - forward.x * wanted.z)
            .atan2(forward.x * wanted.x + forward.z * wanted.z);
        let yaw_accel =
            target_up * ((yaw_error * 18.0 - spin.dot(target_up) * 8.0) * aligned.max(0.0));

        let inertia = body.mass_properties().effective_angular_inertia();
        let lever = extent;
        let gravity = tuning::GRAVITY_MPS2 as f32;
        let torque = inertia * (tilt_accel + yaw_accel)
            + mass * lever * lever * tilt_accel
            + mass * gravity * lever * tilt;
        let torque_impulse = torque.clamp_length_max(mass * gravity * extent * 2.4) * dt;
        if torque_impulse.length_squared() > 1.0e-10 {
            body.apply_torque_impulse(torque_impulse, true);
        }

        if aligned < 0.80 {
            return;
        }

        // Paw traction impulse + slope gravity hold so the dog stands firm on SF hills.
        let gravity_along_floor = gravity * ground_normal.y * (ground_normal * horizontal_plane);
        let impulse = ((goal - horizontal).clamp_length_max(DOG_GAIT_ACCEL_MPS2 * dt)
            - gravity_along_floor * dt)
            * mass;
        if impulse.length_squared() > 1.0e-10 {
            body.apply_impulse(impulse, true);
        }

        let dir_goal = goal.normalize_or_zero();
        self.walking_speed = if dir_goal != Vector::ZERO {
            horizontal.dot(dir_goal).clamp(0.0, goal.length())
        } else {
            0.0
        };
        if self.target.stride_m > 0.05 {
            self.phase = (self.phase + self.walking_speed * dt / self.target.stride_m).rem_euclid(1.0);
        }
    }

    /// Spring-damper tether when the collar stretches past `leash_length` from the owner's hand.
    /// Applies impulse at the collar point (pulling the nose toward the owner) and applies an
    /// equal-and-opposite reaction tug to the owner if the owner has a dynamic `WalkingBody`.
    fn apply_leash_constraint(&mut self, world: &mut CollisionWorld, mass: f32, dt: f32) {
        let Some(anchor) = self.target.leash_anchor else {
            return;
        };
        let max_len = self.target.leash_length;
        if max_len <= 0.1 {
            return;
        }
        let hand = Vector::from_array(anchor);
        let owner_vel = Vector::from_array(self.target.owner_vel);
        let collar_local = self.target.collar_from_center();
        let (collar_world, v_collar) = {
            let body = &world.physics.bodies[self.handle];
            let cw = body.translation() + body.rotation() * collar_local;
            (cw, body.velocity_at_point(cw))
        };
        let to_hand = hand - collar_world;
        let dist = to_hand.length();
        if dist <= max_len || !dist.is_finite() {
            return;
        }
        let dir = to_hand / dist;
        let over = dist - max_len;
        let v_out = -(v_collar - owner_vel).dot(dir);
        // Stiff nylon/leather lead: snappy check with critical damping and safe acceleration cap.
        const LEASH_STIFFNESS: f32 = 42.0;
        const LEASH_DAMPING: f32 = 9.0;
        const LEASH_MAX_ACCEL_MPS2: f32 = 24.0;
        let accel = (over * LEASH_STIFFNESS + v_out.max(0.0) * LEASH_DAMPING).clamp(0.0, LEASH_MAX_ACCEL_MPS2);
        if accel <= 1.0e-5 {
            return;
        }
        let impulse = dir * (mass * accel * dt);
        self.leash_tension_n = mass * accel;
        if let Some(body) = world.physics.bodies.get_mut(self.handle) {
            body.apply_impulse_at_point(impulse, collar_world, true);
        }
        // Newton's 3rd law: equal and opposite gentle tug on the owner's dynamic body if active.
        if self.target.owner_id != 0
            && let Some(owner_bh) = world.walking_bodies.body_handle(self.target.owner_id)
            && let Some(owner_body) = world.physics.bodies.get_mut(owner_bh)
            && owner_body.is_dynamic()
        {
            let reaction = (-impulse).clamp_length_max(owner_body.mass() * 2.5 * dt);
            owner_body.apply_impulse(reaction, true);
        }
    }
}

impl DogBodies {
    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    pub fn contains(&self, id: u64) -> bool {
        self.bodies.contains_key(&id)
    }

    pub fn contains_collider(&self, collider: ColliderHandle) -> bool {
        self.colliders.contains(&collider)
    }

    /// Actual Rapier rigid-body mass for dog `id`, in kg.
    pub fn mass_of(&self, physics: &PhysicsWorld, id: u64) -> Option<f32> {
        let b = self.bodies.get(&id)?;
        Some(physics.bodies[b.handle].mass())
    }

    pub fn poses<'a>(&'a self, physics: &'a PhysicsWorld) -> impl Iterator<Item = (u64, DogPose)> + 'a {
        self.bodies.iter().map(move |(&id, body)| (id, body.pose(physics)))
    }

    /// Apply a realistic two-body momentum impulse when the on-foot player walks or runs
    /// into a dynamic dog. Uses the dog's real mass (~11.5 kg) vs `PLAYER_MASS_KG` (75 kg)
    /// and clamps against the dog's existing velocity along `push_dir` so continuous contact
    /// nudges smoothly instead of stacking velocity across frames.
    pub(crate) fn apply_player_bump(
        &mut self,
        physics: &mut PhysicsWorld,
        collider: ColliderHandle,
        body_handle: RigidBodyHandle,
        push_dir: Vector,
        horiz_speed: f32,
    ) {
        let Some(dog) = self.bodies.values_mut().find(|d| d.collider == collider) else {
            return;
        };
        let Some(body) = physics.bodies.get_mut(body_handle) else {
            return;
        };
        if !body.is_dynamic() {
            return;
        }
        let dog_mass = body.mass().max(1.0);
        // Semi-inelastic momentum transfer (e = 0.15) with human stride yield (0.55).
        let reduced = (1.0 + 0.15) * PLAYER_MASS_KG / (PLAYER_MASS_KG + dog_mass);
        let target_speed = (horiz_speed * 0.55 * reduced).clamp(0.45, 3.6);
        let current_along = body.linvel().dot(push_dir);
        let dv = (target_speed - current_along).max(0.0);
        if dv > 1.0e-3 {
            let contact = body.translation() + Vector::Y * (0.04 * dog.target.scale);
            body.apply_impulse_at_point(push_dir * (dog_mass * dv), contact, true);
        }
        if dog.player_bump_cooldown == 0 {
            dog.player_bump_cooldown = 45;
            self.player_bumps += 1;
            if horiz_speed >= 3.0 {
                dog.unbalanced = dog.unbalanced.max(28);
            }
        }
    }

    pub(crate) fn step(&mut self, world: &mut CollisionWorld) {
        for body in self.bodies.values_mut() {
            body.step(world);
            self.vehicle_impacts += u64::from(body.struck);
        }
    }

    /// Synchronise dynamic dog bodies for all drawn dogs within `DOG_SYNC_RADIUS_M` of `focus`
    /// (up to `MAX_DOG_BODIES` nearest; existing bodies kept to `DOG_KEEP_RADIUS_M` or while
    /// unbalanced). Pass an empty iterator to tear down all dog bodies cleanly.
    pub fn sync_with_focus(
        world: &mut CollisionWorld,
        targets: impl IntoIterator<Item = DogTarget>,
        focus: Option<glam::DVec3>,
    ) {
        let mut dogs = std::mem::take(&mut world.dog_bodies);
        dogs.generation += 1;
        let targets: Vec<DogTarget> = targets.into_iter().collect();
        let wanted_ids: HashSet<u64> = if let Some(fp) = focus {
            let mut ranked: Vec<(f32, u64)> = targets
                .iter()
                .filter_map(|t| {
                    let dx = t.drawn[0] - fp.x as f32;
                    let dz = t.drawn[2] - fp.z as f32;
                    let d2 = dx * dx + dz * dz;
                    (d2 <= DOG_SYNC_RADIUS_M * DOG_SYNC_RADIUS_M).then_some((d2, t.id))
                })
                .collect();
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
            ranked.into_iter().take(MAX_DOG_BODIES).map(|(_, id)| id).collect()
        } else {
            targets.iter().take(MAX_DOG_BODIES).map(|t| t.id).collect()
        };

        for target in targets {
            let scale = target.scale.max(0.25);
            let extent = DOG_CENTER_FROM_FEET_M * scale;
            let feet = Vector::from_array(target.drawn);
            let centre = feet + Vector::Y * extent;

            if let Some(dog) = dogs.bodies.get_mut(&target.id) {
                let in_keep = match focus {
                    None => true,
                    Some(fp) => {
                        let dx = target.drawn[0] - fp.x as f32;
                        let dz = target.drawn[2] - fp.z as f32;
                        dx * dx + dz * dz <= DOG_KEEP_RADIUS_M * DOG_KEEP_RADIUS_M
                            || dog.unbalanced > 0
                    }
                };
                // the body still near where its walk draws it: within its lead and some slack
                let lost_m = target.leash_length.max(1.0) + DOG_LOST_SLACK_M;
                let body_feet = world.physics.bodies.get(dog.handle).map(|b| b.translation() - Vector::Y * extent);
                let with_owner = body_feet.is_some_and(|f| f.distance_squared(feet) <= lost_m * lost_m);
                if in_keep
                    && with_owner
                    && dog.target.model == target.model
                    && (target.scale - dog.target.scale).abs() < 1e-4
                    && Vector::from_array(dog.target.feet)
                        .distance_squared(Vector::from_array(target.feet))
                        < 36.0
                {
                    dog.target = target;
                    dog.seen = dogs.generation;
                    continue;
                }
                dogs.colliders.remove(&dog.collider);
                world.physics.remove_body(dog.handle);
                dogs.bodies.remove(&target.id);
                if !in_keep {
                    continue;
                }
            }

            if !wanted_ids.contains(&target.id) {
                continue;
            }
            if !world.is_resident(feet.x.into(), feet.z.into()) {
                continue;
            }
            let at = glam::DVec3::from(target.drawn.map(f64::from));
            if world
                .raycast(
                    at + glam::DVec3::Y * 0.30,
                    glam::DVec3::NEG_Y,
                    0.65,
                    layer::WORLD | layer::STREET | layer::BOAT,
                    None,
                )
                .is_none()
            {
                continue;
            }

            let heading = Rotation::from_rotation_y(target.heading);
            let radius = DOG_RADIUS_M * scale;
            let half_len = DOG_HALF_LENGTH_M * scale;
            let mass_kg = DOG_MASS_KG * scale.powi(3);
            let handle = world.physics.insert_body(
                RigidBodyBuilder::dynamic()
                    .additional_solver_iterations(6)
                    .angular_damping(0.35)
                    .pose(Pose::from_parts(centre, heading))
                    .linvel(target.travel())
                    .soft_ccd_prediction(radius)
                    .ccd_enabled(true)
                    .build(),
            );
            let collider = ColliderBuilder::capsule_z(half_len, radius)
                .mass(mass_kg)
                .friction(DOG_FRICTION)
                .restitution(DOG_RESTITUTION)
                .collision_groups(InteractionGroups::new(
                    layer::PEDESTRIAN,
                    layer::WORLD
                        | layer::STREET
                        | layer::VEHICLE
                        | layer::BOAT
                        | layer::CHARACTER
                        | layer::PEDESTRIAN,
                    InteractionTestMode::And,
                ));
            let collider = world.physics.insert_collider(collider, Some(handle));
            dogs.colliders.insert(collider);
            dogs.bodies.insert(
                target.id,
                DogBody {
                    handle,
                    collider,
                    target,
                    seen: dogs.generation,
                    unbalanced: 0,
                    player_bump_cooldown: 0,
                    struck: false,
                    phase: target.phase,
                    walking_speed: target.travel().length(),
                    leash_tension_n: 0.0,
                },
            );
        }

        dogs.bodies.retain(|_, dog| {
            if dog.seen == dogs.generation {
                return true;
            }
            dogs.colliders.remove(&dog.collider);
            world.physics.remove_body(dog.handle);
            false
        });
        world.dog_bodies = dogs;
    }

    pub fn sync(world: &mut CollisionWorld, targets: impl IntoIterator<Item = DogTarget>) {
        Self::sync_with_focus(world, targets, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuildingSet, GroundProvider, Player, StepInput};
    use glam::DVec3;
    use std::sync::Arc;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// A 15-degree San Francisco hillside rising along +Z.
    struct Hill {
        slope: f64,
    }
    impl GroundProvider for Hill {
        fn ground_y(&self, _: f64, z: f64) -> f64 {
            z * self.slope
        }
    }

    fn dog_target(id: u64, pos: [f32; 3], scale: f32) -> DogTarget {
        DogTarget {
            id,
            owner_id: 0,
            model: 42,
            feet: pos,
            drawn: pos,
            scale,
            heading: 0.0,
            phase: 0.0,
            stride_m: 0.42 * scale,
            speed: 0.0,
            action_in_place: false,
            leash_anchor: None,
            owner_vel: [0.0; 3],
            collar_from_feet: [0.0, 0.28 * scale, 0.16 * scale],
            leash_length: 1.8 * scale,
        }
    }

    fn flat_world() -> CollisionWorld {
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 0);
        cw.lockstep = true;
        cw.prepare_support(DVec3::ZERO, DVec3::new(0.0, 0.0, 14.0), 16.0);
        cw
    }

    #[test]
    fn dog_body_has_realistic_french_bulldog_mass_and_scales_cubically() {
        let mut world = flat_world();
        DogBodies::sync(&mut world, [dog_target(1, [0.0, 0.0, 0.0], 1.0), dog_target(2, [2.0, 0.0, 0.0], 1.25)]);
        let m1 = world.dog_bodies.mass_of(&world.physics, 1).expect("dog 1 body");
        let m2 = world.dog_bodies.mass_of(&world.physics, 2).expect("dog 2 body");
        assert!((m1 - DOG_MASS_KG).abs() < 0.05, "expected ~{DOG_MASS_KG} kg, got {m1}");
        let expected_m2 = DOG_MASS_KG * 1.25f32.powi(3);
        assert!((m2 - expected_m2).abs() < 0.1, "expected cubic scaling ~{expected_m2} kg, got {m2}");
    }

    /// A dog's body held back from its walk (on a step it cannot climb) is put back beside its
    /// owner once it is a lead and some slack behind, instead of trailing a taut lead metres long.
    #[test]
    fn a_dog_left_behind_its_walk_is_put_back_beside_its_owner() {
        let mut world = flat_world();
        let mut target = dog_target(5, [0.0, 0.0, 0.0], 1.0);
        DogBodies::sync(&mut world, [target]);
        let first = world.dog_bodies.bodies[&5].handle;
        // the walk moves on a little each frame while the body stays held where it was
        for i in 1..=40 {
            let z = i as f32 * 0.15;
            target.feet = [0.0, 0.0, z];
            target.drawn = target.feet;
            if let Some(b) = world.dog_bodies.bodies.get(&5).map(|d| d.handle) {
                world.physics.bodies[b].set_translation(Vector::new(0.0, DOG_CENTER_FROM_FEET_M, 0.0), true);
                world.physics.bodies[b].set_linvel(Vector::ZERO, true);
            }
            DogBodies::sync(&mut world, [target]);
            world.step_physics();
            let pose = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 5).unwrap().1;
            let behind = target.drawn[2] - pose.feet[2];
            assert!(behind <= target.leash_length + DOG_LOST_SLACK_M + 0.2, "frame {i}: dog {behind:.2} m behind its walk");
        }
        assert_ne!(world.dog_bodies.bodies[&5].handle, first, "the held body was replaced beside its owner");
    }

    #[test]
    fn dog_stands_grounded_under_gravity_and_recovers_after_drop() {
        let mut world = flat_world();
        // Spawn standing on flat ground, then drop from 0.25 m above pavement.
        DogBodies::sync(&mut world, [dog_target(7, [0.0, 0.0, 0.0], 1.0)]);
        let bh = world.dog_bodies.bodies[&7].handle;
        world.physics.bodies[bh].set_translation(Vector::new(0.0, DOG_CENTER_FROM_FEET_M + 0.25, 0.0), true);
        for _ in 0..90 {
            world.step_physics();
        }
        let pose = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 7).unwrap().1;
        assert!(pose.feet[1].abs() < 0.03, "dog should settle flush on pavement, feet_y={}", pose.feet[1]);
        let up = glam::Quat::from_array(pose.rotation) * glam::Vec3::Y;
        assert!(up.y > 0.97, "dog should stay upright on all fours, up={up:?}");
    }

    #[test]
    fn on_foot_player_collides_with_and_nudges_dog_without_stepping_on_it() {
        let mut world = flat_world();
        let mut player = Player::new(DVec3::ZERO, 0.0);
        // Dog directly ahead of the player at z = +1.3 m (yaw 0 walks toward +Z).
        let target = dog_target(11, [0.0, 0.0, 1.3], 1.0);
        let input = StepInput { move_y: 1.0, sprint: true, ..Default::default() };
        let mut max_player_y = 0.0f64;
        for _ in 0..60 {
            DogBodies::sync_with_focus(&mut world, [target], Some(player.character.feet()));
            player.fixed_step(&mut world, &input);
            max_player_y = max_player_y.max(player.character.feet().y);
        }
        let pose = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 11).unwrap().1;
        assert!(world.dog_bodies.player_bumps > 0, "player should physically bump the dog");
        assert!(pose.feet[2] > 1.55, "dog should be realistically nudged forward along +Z, z={}", pose.feet[2]);
        assert!(max_player_y < 0.08, "player must not autostep onto the dog's back, max_y={max_player_y}");
    }

    #[test]
    fn taut_leash_pulls_dog_back_within_lead_length_with_realistic_tension() {
        let mut world = flat_world();
        let mut t = dog_target(21, [0.0, 0.0, 0.0], 1.0);
        t.leash_anchor = Some([0.0, 0.95, 0.0]);
        t.leash_length = 1.8;
        DogBodies::sync(&mut world, [t]);
        // Give the dog a strong shove outward past the 1.8 m leash limit.
        let bh = world.dog_bodies.bodies[&21].handle;
        world.physics.bodies[bh].set_translation(Vector::new(2.35, DOG_CENTER_FROM_FEET_M, 0.0), true);
        world.physics.bodies[bh].set_linvel(Vector::new(2.5, 0.0, 0.0), true);

        let mut peak_tension = 0.0f32;
        for _ in 0..90 {
            DogBodies::sync(&mut world, [t]);
            world.step_physics();
            let pose = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 21).unwrap().1;
            peak_tension = peak_tension.max(pose.leash_tension_n);
        }
        let pose = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 21).unwrap().1;
        assert!(peak_tension > 20.0 && peak_tension < 400.0, "expected realistic leash tension (N), got {peak_tension}");
        let dist_from_hand = glam::Vec3::from(pose.feet).distance(glam::Vec3::new(0.0, 0.0, 0.0));
        assert!(dist_from_hand < 1.95, "taut leash should arrest and reel the dog back, dist={dist_from_hand}");
    }

    #[test]
    fn dog_aligns_to_sf_hill_slope_and_holds_position_against_gravity() {
        let slope = 15.0f64.to_radians().tan();
        let mut world = CollisionWorld::new(Arc::new(Hill { slope }), Arc::new(BuildingSet::empty()), 0);
        world.lockstep = true;
        world.prepare_support(DVec3::ZERO, DVec3::new(0.0, 0.0, 4.0), 12.0);
        let t = dog_target(31, [0.0, 0.0, 0.0], 1.0);
        DogBodies::sync(&mut world, [t]);
        for _ in 0..120 {
            DogBodies::sync(&mut world, [t]);
            world.step_physics();
        }
        let pose = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 31).unwrap().1;
        // Dog holds position on the 15-degree hill without sliding downhill.
        assert!(pose.feet[2].abs() < 0.25, "dog slid down the hill: z={}", pose.feet[2]);
        // Spine tilts to match the hillside normal (tilted toward -Z as hill rises in +Z).
        let up = glam::Quat::from_array(pose.rotation) * glam::Vec3::Y;
        assert!(up.z < -0.15, "dog's spine should align with the 15-deg slope, up={up:?}");
    }

    #[test]
    fn moving_vehicle_knocks_dog_off_balance_and_dog_recovers() {
        let mut world = flat_world();
        let mut player = Player::new(DVec3::ZERO, 0.0);
        let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
        player.enter_vehicle(car);
        let target = dog_target(41, [0.0, 0.0, 9.0], 1.0);
        let mut drive = StepInput { throttle: 1.0, ..Default::default() };
        let mut saw_unbalanced = false;
        for step in 0..220 {
            if step == 100 {
                drive.throttle = 0.0;
                drive.brake = 1.0;
            }
            let focus = player.position(&world);
            DogBodies::sync_with_focus(&mut world, [target], Some(focus));
            player.fixed_step(&mut world, &drive);
            if let Some((_, p)) = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 41) {
                saw_unbalanced |= p.unbalanced;
            }
        }
        assert!(world.dog_bodies.vehicle_impacts > 0, "car impact should register on the dog");
        assert!(saw_unbalanced, "vehicle strike should knock the dog off balance");
        // Keep stepping with the car stopped until the dog recovers upright.
        for _ in 0..120 {
            let focus = player.position(&world);
            DogBodies::sync_with_focus(&mut world, [target], Some(focus));
            world.step_physics();
        }
        let pose = world.dog_bodies.poses(&world.physics).find(|(id, _)| *id == 41).unwrap().1;
        let up = glam::Quat::from_array(pose.rotation) * glam::Vec3::Y;
        assert!(!pose.unbalanced && up.y > 0.85, "dog should recover upright after knockdown, unbalanced={} up={up:?}", pose.unbalanced);
    }

    /// A car that keeps its throttle down pushes the dog along: it must not spring off the road
    /// from edge to edge of the ground's triangles ([`crate::world`]).
    #[test]
    fn a_struck_dog_stays_low() {
        for off in [0.0, 0.5] {
            for kmh in [15.0, 30.0, 50.0] {
                let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
                world.load_blocking(DVec3::ZERO, 90.0);
                let mut player = Player::new(DVec3::ZERO, 0.0);
                let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
                player.enter_vehicle(car);
                for _ in 0..60 {
                    player.fixed_step(&mut world, &StepInput::default());
                }
                let body = player.vehicles[car].body;
                world.physics.bodies.get_mut(body).unwrap().set_linvel(Vector::new(0.0, 0.0, kmh / 3.6), true);
                let target = dog_target(9, [off, 0.0, 6.0], 1.0);
                let mut top = 0f32;
                for _ in 0..360 {
                    DogBodies::sync_with_focus(&mut world, [target], None);
                    player.fixed_step(&mut world, &StepInput { throttle: 1.0, ..Default::default() });
                    let Some(dog) = world.dog_bodies.bodies.get(&9) else { continue };
                    top = top.max(world.physics.bodies[dog.handle].translation().y);
                }
                println!("dog, off {off}, {kmh} km/h: up to {top:.2} m");
                assert!(top < 0.5, "{kmh} km/h, {off} m off the middle: the dog's middle went {top:.2} m up");
            }
        }
    }
}
