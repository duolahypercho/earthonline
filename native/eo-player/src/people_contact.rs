//! Query colliders for the people shown near the local on-foot player.
use crate::people_joints::{self, Drawn, Figure, JointedPose, Limp, MOST_JOINTED, Rise, Stance, TRUNK};
use crate::{CollisionWorld, tuning::capsule, world::layer};
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::prelude::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Default)]
pub struct PeopleBodies {
    handles: BTreeMap<usize, (ColliderHandle, u64, f32)>,
    generation: u64,
}

impl PeopleBodies {
    /// A drawn slot may change identity after a crowd handoff. Update its
    /// current shape directly so recycling it never sweeps through a street.
    pub fn sync(
        &mut self,
        world: &mut CollisionWorld,
        feet: impl IntoIterator<Item = (usize, [f32; 3], f32)>,
    ) {
        self.generation += 1;
        for (id, point, scale) in feet {
            let radius = capsule::RADIUS_M as f32 * scale;
            let half = capsule::HALF_HEIGHT_M as f32 * scale;
            let centre = Vector::from_array(point) + Vector::Y * (half + radius);
            if let Some((handle, seen, last_scale)) = self.handles.get_mut(&id) {
                let collider = &mut world.physics.colliders[*handle];
                collider.set_translation(centre);
                if *last_scale != scale {
                    collider.set_shape(SharedShape::capsule_y(half, radius));
                }
                *last_scale = scale;
                *seen = self.generation;
            } else {
                let collider = ColliderBuilder::capsule_y(half, radius)
                    .translation(centre)
                    .collision_groups(InteractionGroups::new(
                        layer::PEDESTRIAN,
                        layer::CHARACTER,
                        InteractionTestMode::And,
                    ));
                let handle = world.physics.insert_collider(collider, None);
                self.handles.insert(id, (handle, self.generation, scale));
            }
        }
        self.handles.retain(|_, (handle, seen, _)| {
            if *seen == self.generation {
                return true;
            }
            world.physics.remove_collider(*handle);
            false
        });
    }
}

/// A struck person who comes down by this much in a step lands (3 m/s, a drop of 0.46 m).
const LEAST_FALL_M: f32 = 0.05;

/// The height of someone of scale 1, m: the taller of the two published figures the crowd is drawn at.
const STATURE_M: f32 = 1.78;

static STRUCK_PEOPLE: AtomicBool = AtomicBool::new(true);

/// (`--struck-people`, on) Set before the world is made. Off: a person whom a car hits can catch
/// on the ground's inner edges and fly metres up, as before.
pub fn set_struck_people(on: bool) {
    STRUCK_PEOPLE.store(on, Ordering::Relaxed);
}

pub fn struck_people() -> bool {
    STRUCK_PEOPLE.load(Ordering::Relaxed)
}

/// The unadjusted route identifies the walker across frames. The feed's
/// supported foot position is the walking target at handoff and afterwards.
#[derive(Clone, Copy)]
pub struct WalkerTarget {
    pub id: u64,
    pub model: u32,
    pub feet: [f32; 3],
    pub drawn: [f32; 3],
    pub scale: f32,
    pub heading: f32,
    pub phase: f32,
    pub stride_m: f32,
    pub speed: f32,
}

impl WalkerTarget {
    /// Keep the tangential gait when the crowd has moved the stance clear of an obstacle.
    fn travel(&self) -> Vector {
        let mut velocity = Rotation::from_rotation_y(self.heading) * Vector::Z * self.speed;
        let mut clearance = Vector::from_array(self.drawn) - Vector::from_array(self.feet);
        clearance.y = 0.;
        let outward = clearance.normalize_or_zero();
        velocity -= outward * velocity.dot(outward).min(0.);
        velocity
    }
}

/// How a person's clothes and shoes grip what they lie or stand on.
const GRIP: f32 = 0.32;

#[derive(Clone, Copy)]
pub struct WalkerPose {
    pub model: u32,
    pub route_feet: [f32; 3],
    pub feet: [f32; 3],
    pub rotation: [f32; 4],
    pub walking_speed: f32,
    pub phase: f32,
}

struct WalkingBody {
    handle: RigidBodyHandle,
    collider: ColliderHandle,
    target: WalkerTarget,
    seen: u64,
    unbalanced: u16,
    /// (`--npc-interact`) steps before another player bump of this walker is reported.
    player_bump_cooldown: u16,
    struck: bool,
    /// Steps until this person counts as walking again: a car touched them or they are not upright.
    off_feet: u16,
    phase: f32,
    walking_speed: f32,
    /// (`--struck-joints`) Where they stood and how they moved, about their middle, before the last
    /// physics step.
    before: (Pose, Vector, Vector),
    /// (`--struck-joints`) On joints after a car's blow, or getting up from there. The capsule is
    /// out of the world meanwhile, or as tall as they are by now.
    down: Option<Box<Down>>,
}

/// How a car knocks someone down: with a blow to the capsule in the last step, or it reaches them in
/// the next.
#[derive(Clone, Copy, PartialEq)]
enum Fell {
    Struck,
    Reached,
}

enum Down {
    Limp(Limp),
    Rising(Rise),
}

/// Steps that someone on joints lies still before they get up.
const LIE_STILL: u16 = 30;

/// The way of a car in a step, m, up to which its blow to the capsule is always seen before it is in
/// their legs: half of what the capsule stands out before a leg.
const SEEN_WAY_M: f32 = 0.08;

#[derive(Default)]
pub struct WalkingBodies {
    bodies: BTreeMap<u64, WalkingBody>,
    pub vehicle_impacts: u64,
    /// (`--npc-interact`) the walkers the on-foot player bumped since the last take: (id, speed).
    recent_player_bumps: Vec<(u64, f32)>,
    generation: u64,
    /// (`--struck-joints`) Whether those a car knocks down fall as a body with joints, whatever
    /// the switch says.
    pub joints: Option<bool>,
    /// How the crowd draws a person; without it they fall from standing straight.
    pub drawn: Option<Drawn>,
}

impl WalkingBody {
    fn extent(&self) -> f32 {
        capsule::CENTER_FROM_FEET_M as f32 * self.target.scale
    }

    /// The fastest this person goes on foot, m/s.
    fn fastest_step(&self) -> f32 {
        self.target.speed.max(1.6) + 0.6
    }

    /// The feet and the turn of the whole figure; of someone who is down, as their trunk has it.
    fn root(&self, physics: &PhysicsWorld) -> (Vector, Rotation) {
        let Some((figure, stance)) = self.down(physics) else {
            let body = &physics.bodies[self.handle];
            return (body.translation() - body.rotation() * Vector::Y * self.extent(), *body.rotation());
        };
        let turn = stance.turns[TRUNK];
        (figure.places(&stance)[TRUNK] - turn * figure.joint[TRUNK], turn)
    }

    fn down(&self, physics: &PhysicsWorld) -> Option<(&Figure, Stance)> {
        Some(match &**self.down.as_ref()? {
            Down::Limp(limp) => (&limp.figure, limp.stance(physics)),
            Down::Rising(rise) => (&rise.figure, rise.stance()),
        })
    }

    /// Whether a car changed the capsule's speed by more than 1 m/s in the last step.
    fn hit(&self, physics: &PhysicsWorld) -> bool {
        let mass = physics.colliders[self.collider].mass();
        physics.narrow_phase.contact_pairs_with(self.collider).any(|pair| {
            let other = if pair.collider1 == self.collider { pair.collider2 } else { pair.collider1 };
            let car = physics.colliders.get(other).is_some_and(|c| c.collision_groups().memberships.contains(layer::VEHICLE));
            car && pair.total_impulse_magnitude() > mass
        })
    }

    fn remove(&self, physics: &mut PhysicsWorld) {
        if let Some(Down::Limp(limp)) = self.down.as_deref() {
            limp.remove(physics);
        }
        physics.remove_body(self.handle);
    }

    fn pose(&self, physics: &PhysicsWorld, joints: bool) -> WalkerPose {
        let (mut feet, mut rotation) = self.root(physics);
        // Whom a car has just struck falls in the next step from where they stood before. The
        // capsule is already on its way in one piece.
        if joints && self.down.is_none() && self.unbalanced == 0 && self.hit(physics) {
            rotation = self.before.0.rotation;
            feet = self.before.0.translation - rotation * Vector::Y * self.extent();
        }
        WalkerPose {
            model: self.target.model,
            route_feet: self.target.feet,
            feet: feet.to_array(),
            rotation: rotation.to_array(),
            walking_speed: self.walking_speed,
            phase: self.phase,
        }
    }

    /// Whether a car knocks this person down now and `joints` are to carry them from here.
    fn step(&mut self, world: &mut CollisionWorld, joints: bool, drawn: Option<&Drawn>) -> Option<Fell> {
        self.struck = false;
        let mut reached = false;
        let fell = match self.down.as_deref() {
            Some(Down::Limp(_)) => {
                self.lie(world);
                return None;
            }
            Some(Down::Rising(_)) => self.rise(world),
            None => {
                let steady = self.unbalanced == 0;
                self.walk(world);
                if joints && steady && !self.struck && self.reached(&world.physics, drawn) {
                    (reached, self.struck, self.unbalanced) = (true, true, 90);
                }
                joints && steady && self.struck
            }
        };
        // (Of someone whose capsule took a blow, `fall` needs it as it was before that.)
        if joints && (!fell || reached) {
            let body = &world.physics.bodies[self.handle];
            self.before = (*body.position(), body.linvel(), body.angvel());
        }
        fell.then_some(if reached { Fell::Reached } else { Fell::Struck })
    }

    /// Whether a car reaches them in the step that comes, so fast that it could run through the
    /// capsule and into their legs before the solver sees it.
    fn reached(&self, physics: &PhysicsWorld, drawn: Option<&Drawn>) -> bool {
        let body = &physics.bodies[self.handle];
        let cars = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, layer::VEHICLE, InteractionTestMode::And));
        let near = Aabb::from_half_extents(body.translation(), Vector::splat(self.extent()));
        let mut stands = None;
        let mut asked = None;
        physics.intersect_aabb_conservative(near, cars).filter_map(|(_, c)| c.parent()).any(|car| {
            let way = (physics.bodies[car].velocity_at_point(body.translation()) - body.linvel()) * Vector::new(1., 0., 1.) * crate::tuning::FIXED_STEP_S as f32;
            if asked.replace(car) == Some(car) || way.length() < SEEN_WAY_M {
                return false;
            }
            let (figure, stance) = stands.get_or_insert_with(|| self.stands(*body.position(), drawn));
            people_joints::in_the_way(physics, car, figure, stance, way)
        })
    }

    /// Their figure as it is drawn, with the capsule at `at`.
    fn stands(&self, at: Pose, drawn: Option<&Drawn>) -> (Figure, Stance) {
        let (figure, about_feet) = drawn.and_then(|d| d(&self.target)).unwrap_or_else(|| {
            let figure = Figure::of_height(STATURE_M * self.target.scale);
            (figure, figure.standing())
        });
        let feet = at.translation - at.rotation * Vector::Y * self.extent();
        (figure, Stance { pelvis: feet + at.rotation * about_feet.pelvis, turns: about_feet.turns.map(|t| at.rotation * t) })
    }

    /// On joints: count until they may get up, by the rules of [`Self::walk`].
    fn lie(&mut self, world: &mut CollisionWorld) {
        // (A body that is out of the world has no mass of its own.)
        let mass = world.physics.colliders[self.collider].mass();
        let fastest = self.fastest_step();
        let Some(Down::Limp(limp)) = self.down.as_deref_mut() else { return };
        let touch = limp.touched(&world.physics);
        let (middle, moves) = limp.middle(&world.physics);
        if touch.car > mass || (moves * Vector::new(1., 0., 1.)).length() > fastest {
            self.unbalanced = 90;
        }
        self.unbalanced = self.unbalanced.saturating_sub(1);
        limp.still = if touch.ground && moves.length() < 0.25 { limp.still + 1 } else { 0 };
        (self.off_feet, self.walking_speed) = (60, 0.0);
        if !middle.is_finite() {
            limp.remove(&mut world.physics);
            self.down = None;
            world.physics.bodies[self.handle].set_enabled(true);
            return;
        }
        if self.unbalanced == 0 && limp.still >= LIE_STILL && limp.still % LIE_STILL == 0 {
            self.get_up(world);
        }
        if let Some(Down::Limp(limp)) = self.down.as_deref_mut() {
            limp.prepare(&mut world.physics);
            let (feet, turn) = self.root(&world.physics);
            let at = Pose::from_parts(feet + turn * Vector::Y * self.extent(), turn);
            world.physics.bodies[self.handle].set_position(at, false);
        }
    }

    /// From lying on joints to getting up, if there is room to stand beside them.
    fn get_up(&mut self, world: &mut CollisionWorld) -> bool {
        let Some(Down::Limp(limp)) = self.down.as_deref() else { return false };
        let lying = limp.stance(&world.physics);
        let room = |at| people_joints::room_to_stand(world, lying.pelvis, at, self.target.scale);
        let Some(rise) = Rise::new(limp.figure, lying, room) else { return false };
        limp.remove(&mut world.physics);
        let body = &mut world.physics.bodies[self.handle];
        body.set_position(Pose::from_parts(rise.place + Vector::Y * self.extent(), Rotation::from_rotation_y(rise.yaw)), true);
        body.set_vels(Default::default(), true);
        body.lock_rotations(true, true);
        body.set_enabled(true);
        self.stand_tall(&mut world.physics, rise.tall());
        self.unbalanced = 0;
        self.down = Some(Box::new(Down::Rising(rise)));
        true
    }

    /// The capsule as tall as someone who is getting up: from a ball about them to all of it.
    fn stand_tall(&self, physics: &mut PhysicsWorld, tall: f32) {
        let radius = capsule::RADIUS_M as f32 * self.target.scale;
        let half = (tall * self.extent() - radius).max(0.01);
        let collider = &mut physics.colliders[self.collider];
        collider.set_shape(SharedShape::capsule_y(half, radius));
        collider.set_translation_wrt_parent(Vector::Y * (half + radius - self.extent()));
    }

    /// Getting up. Whether a car has knocked them down again.
    fn rise(&mut self, world: &mut CollisionWorld) -> bool {
        let Some(Down::Rising(rise)) = self.down.as_deref_mut() else { return false };
        let physics = &mut world.physics;
        rise.steps += 1;
        let (done, tall) = (rise.done(), rise.steps.is_multiple_of(6).then(|| rise.tall()));
        (self.off_feet, self.walking_speed) = (60, 0.0);
        self.struck = self.hit(physics);
        if done || self.struck {
            self.stand_tall(physics, 1.0);
            physics.bodies[self.handle].lock_rotations(false, true);
        } else if let Some(tall) = tall {
            self.stand_tall(physics, tall);
        }
        let body = &mut physics.bodies[self.handle];
        body.set_linvel(Vector::Y * body.linvel().y, true);
        if self.struck {
            self.unbalanced = 90;
            return true;
        }
        if done {
            self.down = None;
            self.unbalanced = 0;
        }
        false
    }

    /// Put them on joints as they stood before the blow. What the capsule took of it goes back to
    /// the car, for the legs, which are inside the capsule, take their own in the next steps. (The
    /// capsule turns and flies off in one piece, and whoever went on from there would never bend.)
    fn fall(&mut self, world: &mut CollisionWorld, drawn: Option<&Drawn>, how: Fell) {
        let physics = &mut world.physics;
        let (at, linear, spin) = self.before;
        let mut back = Vec::new();
        let pairs = physics.narrow_phase.contact_pairs_with(self.collider);
        for pair in pairs.filter(|_| how == Fell::Struck) {
            let first = pair.collider1 == self.collider;
            let (Some(a), Some(b)) = (physics.colliders.get(pair.collider1), physics.colliders.get(pair.collider2)) else { continue };
            let car = if first { b } else { a };
            if !car.collision_groups().memberships.contains(layer::VEHICLE) {
                continue;
            }
            let Some(car) = car.parent() else { continue };
            for manifold in pair.solver_manifolds() {
                // The normal points from the first collider to the second and pushes the second.
                let away = if first { -manifold.data.normal } else { manifold.data.normal };
                for point in &manifold.points {
                    back.push((car, away * point.data.impulse, b.position() * manifold.subshape_pos2().map_or(point.local_p2, |p| p * point.local_p2)));
                }
            }
        }
        // The capsule is wider than they are. Of a car that only brushes past them its blow is all
        // they get.
        let place = |at: Pose| self.down(physics).map_or_else(|| self.stands(at, drawn), |(figure, stance)| (*figure, stance));
        let (mut figure, mut stance) = place(at);
        let brushed = !back.is_empty()
            && back.iter().all(|&(car, _, at)| {
                let way = ((physics.bodies[car].velocity_at_point(at) - linear) * Vector::new(1., 0., 1.)).normalize_or_zero();
                way == Vector::ZERO || !people_joints::in_the_way(physics, car, &figure, &stance, way)
            });
        let (at, linear, spin) = if brushed {
            let body = &physics.bodies[self.handle];
            (figure, stance) = place(*body.position());
            (*body.position(), body.linvel(), body.angvel())
        } else {
            (at, linear, spin)
        };
        for (car, impulse, at) in back {
            let car = &mut physics.bodies[car];
            if car.is_dynamic() && !brushed {
                car.apply_impulse_at_point(impulse, at, true);
            }
        }
        let mass = physics.colliders[self.collider].mass();
        let mut limp = Limp::new(physics, figure, &stance, mass, |p| linear + spin.cross(p - at.translation), spin);
        limp.prepare(physics);
        physics.bodies[self.handle].set_enabled(false);
        self.down = Some(Box::new(Down::Limp(limp)));
        self.off_feet = 60;
    }

    fn walk(&mut self, world: &mut CollisionWorld) {
        let physics = &world.physics;
        let mut ground_normal = Vector::ZERO;
        let mut touched = false;
        self.player_bump_cooldown = self.player_bump_cooldown.saturating_sub(1);
        let mass = physics.bodies[self.handle].mass();
        for pair in physics.narrow_phase.contact_pairs_with(self.collider) {
            if !pair.has_any_active_contact() {
                continue;
            }
            let first = pair.collider1 == self.collider;
            let other = if first {
                pair.collider2
            } else {
                pair.collider1
            };
            // A collider removed since the last physics step keeps its pair until
            // the next one: skip it, as traffic_contact does.
            let Some(other) = physics.colliders.get(other) else { continue };
            let groups = other.collision_groups().memberships;
            touched |= groups.contains(layer::VEHICLE);
            if groups.contains(layer::VEHICLE) && pair.total_impulse_magnitude() > mass {
                // A contact impulse changing speed by over 1 m/s interrupts the gait.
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
        // Contacts foreseen under a person whom a car throws or pushes along spring them metres up
        // off the road, so they are for those who walk, and for one who falls: as far as they fall
        // in this step, or a hip goes into the road.
        let body = &mut world.physics.bodies[self.handle];
        let upright = (*body.rotation() * Vector::Y).y >= 0.85;
        self.off_feet = if touched || self.unbalanced > 0 || !upright { 60 } else { self.off_feet.saturating_sub(1) };
        // Nobody finds their balance while a car pushes them, or they slide, faster than their legs
        // can go: they would stand up straight before the bumper and ride along like that.
        let along = (body.linvel() * Vector::new(1., 0., 1.)).length();
        if self.off_feet > 0 && along > self.fastest_step() && struck_people() {
            self.unbalanced = self.unbalanced.max(90);
        }
        let radius = capsule::RADIUS_M as f32 * self.target.scale;
        let foreseen = if self.off_feet > 0 && struck_people() {
            // A tumbling capsule can have a nearly stationary centre while
            // the head or feet strike the ground at speed.
            let axis = *body.rotation() * Vector::Y;
            let end = axis * (capsule::HALF_HEIGHT_M as f32 * self.target.scale);
            let descent = -body.linvel().y + body.angvel().cross(end).y.abs();
            let falls = descent * crate::tuning::FIXED_STEP_S as f32;
            if falls > LEAST_FALL_M { falls.min(radius) } else { 0.0 }
        } else {
            radius
        };
        if body.soft_ccd_prediction() != foreseen {
            body.set_soft_ccd_prediction(foreseen);
        }
        // Legs carry who walks: the gait below is all that moves them, and a floor that dragged at
        // the capsule's foot meanwhile bent them 21 degrees over it at any pace. The grip is there
        // for who stands, falls or lies.
        let walks = self.target.speed > 0.0 && self.off_feet == 0 && ground_normal.y > 0.55;
        let (grip, rule) = if walks { (0.0, CoefficientCombineRule::Min) } else { (GRIP, CoefficientCombineRule::Average) };
        if let Some(collider) = world.physics.colliders.get_mut(self.collider)
            && collider.friction() != grip
        {
            collider.set_friction(grip);
            collider.set_friction_combine_rule(rule);
        }
        let physics = &world.physics;
        self.walking_speed = 0.0;
        if self.unbalanced > 0 {
            self.unbalanced -= 1;
            return;
        }
        if ground_normal.y <= 0.55 {
            return;
        }
        let extent = self.extent();
        let body = &physics.bodies[self.handle];
        let dt = crate::tuning::FIXED_STEP_S as f32;
        let route_heading = Rotation::from_rotation_y(self.target.heading);
        let upright = body.rotation() * Vector::Y;
        // Drive the centre of mass over the stance. Chasing a tilting foot
        // feeds the balance error back into horizontal acceleration.
        let centre = body.translation();
        let horizontal_plane = Vector::new(1., 0., 1.);
        let stance = Vector::from_array(self.target.drawn);
        let mut delta = (stance - centre) * horizontal_plane;
        // At a stop the sole can still lag the centre as the capsule balances.
        // Blend in its actual position over the final capsule radius.
        if self.target.speed == 0. {
            let radius = capsule::RADIUS_M as f32 * self.target.scale;
            let weight = (1. - delta.length() / radius).clamp(0., 1.);
            delta += upright * horizontal_plane * (extent * weight);
        }
        let horizontal = body.linvel() * horizontal_plane;
        let correction_rate = if self.target.speed == 0. { 4. } else { 2. };
        let mut goal = (self.target.travel() + delta * correction_rate)
            .clamp_length_max(self.fastest_step());
        // A route can pass across two valid but disconnected floor triangles.
        // Brake while the leading foot still has support, allowing for traction
        // and the contact velocity. A real external shove remains a rigid-body impulse.
        const GAIT_ACCEL: f32 = 7.;
        let radius = capsule::RADIUS_M as f32 * self.target.scale;
        let feet = centre - upright * extent;
        // A struck walker may recover on the opposite side of the stopped car.
        // Choose the nearest end of the blocking face with enough room for the capsule.
        if delta.length_squared() > radius * radius && upright.y >= 0.85 {
            goal = around_vehicle(physics, centre, goal, radius, delta.length());
        }
        let direction = goal.normalize_or_zero();
        if direction != Vector::ZERO && upright.y >= 0.85 {
            let speed = horizontal.dot(direction).max(0.);
            let stop_distance = speed * dt + speed * speed / (2. * GAIT_ACCEL);
            let step = capsule::MAX_STEP_HEIGHT_M;
            let slope_limit = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
            for distance in [radius, radius + stop_distance] {
                let ahead = direction * distance;
                let along_floor =
                    feet + ahead - Vector::Y * (ground_normal.dot(ahead) / ground_normal.y);
                let at = glam::DVec3::from(along_floor.to_array().map(f64::from));
                let support = world.raycast(
                    at + glam::DVec3::Y * step,
                    glam::DVec3::NEG_Y,
                    2. * step,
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
        let facing = if goal.length_squared() > 0.15 * 0.15 {
            Rotation::from_rotation_y(goal.x.atan2(goal.z))
        } else {
            route_heading
        };
        // Balance about the point of support. Standing up lifts the centre
        // of mass over the end of the capsule against gravity.
        let tilt = upright.cross(Vector::Y);
        let lean = tilt.length().atan2(upright.y);
        let axis = if tilt.length_squared() > 1.0e-8 {
            tilt.normalize()
        } else {
            *body.rotation() * Vector::X
        };
        let spin = body.angvel();
        let tilt_speed = spin - Vector::Y * spin.y;
        let tilt_accel = axis * (lean * 22.0) - tilt_speed * 8.0;
        let forward = *body.rotation() * Vector::Z;
        let wanted = facing * Vector::Z;
        let yaw_error = (forward.z * wanted.x - forward.x * wanted.z)
            .atan2(forward.x * wanted.x + forward.z * wanted.z);
        let yaw_accel = Vector::Y * ((yaw_error * 14.0 - spin.y * 7.0) * upright.y.max(0.0));
        let inertia = body.mass_properties().effective_angular_inertia();
        let lever = capsule::HALF_HEIGHT_M as f32 * self.target.scale;
        let gravity = crate::tuning::GRAVITY_MPS2 as f32;
        let torque = inertia * (tilt_accel + yaw_accel)
            + mass * lever * lever * tilt_accel
            + mass * gravity * lever * tilt;
        let impulse = torque.clamp_length_max(mass * gravity * extent * 1.45) * dt;
        if impulse.length_squared() > 1.0e-8 {
            body.apply_torque_impulse(impulse, true);
        }
        if upright.y < 0.85 {
            return;
        }
        let gravity_along_floor = gravity * ground_normal.y * (ground_normal * horizontal_plane);
        let impulse = ((goal - horizontal).clamp_length_max(GAIT_ACCEL * dt)
            - gravity_along_floor * dt)
            * mass;
        if impulse.length_squared() > 1.0e-8 {
            body.apply_impulse(impulse, true);
        }
        self.walking_speed = horizontal
            .dot(goal.normalize_or_zero())
            .clamp(0.0, goal.length());
        self.phase = (self.phase + self.walking_speed * dt / self.target.stride_m.max(0.2)).fract();
    }
}

pub(crate) fn around_vehicle(
    physics: &PhysicsWorld,
    centre: Vector,
    goal: Vector,
    radius: f32,
    remaining: f32,
) -> Vector {
    let direction = goal.normalize_or_zero();
    if direction == Vector::ZERO {
        return goal;
    }
    let vehicles = QueryFilter::default().groups(InteractionGroups::new(
        Group::ALL,
        layer::VEHICLE,
        InteractionTestMode::And,
    ));
    let travel = remaining.min(3. * radius);
    let probe = Ball::new(radius);
    let options = ShapeCastOptions {
        max_time_of_impact: travel,
        target_distance: 0.,
        stop_at_penetration: true,
        compute_impact_geometry_on_penetration: true,
    };
    let Some((handle, _)) = physics.cast_shape(
        &Pose::from_translation(centre),
        direction,
        &probe,
        options,
        vehicles,
    ) else {
        return goal;
    };
    let car = &physics.colliders[handle];
    let pose = car.position();
    let bounds = car.shape().compute_local_aabb();
    let local = pose.rotation.inverse() * (centre - pose.translation) - bounds.center();
    let half = bounds.half_extents() + Vector::splat(radius);
    let (normal, tangent) = if local.x.abs() - half.x > local.z.abs() - half.z {
        (Vector::X, Vector::Z)
    } else {
        (Vector::Z, Vector::X)
    };
    if (pose.rotation.inverse() * goal).dot(normal) * local.dot(normal) > 0. {
        return goal;
    }
    let offset = local.dot(tangent);
    let forward = (pose.rotation * tangent * Vector::new(1., 0., 1.)).normalize_or_zero();
    let along = goal.dot(forward);
    let sign = if along.abs() > goal.length() * 0.5 {
        along.signum()
    } else if offset < 0. {
        -1.
    } else {
        1.
    };
    forward * sign * goal.length()
}

impl WalkingBodies {
    pub fn len(&self) -> usize {
        self.bodies.len()
    }
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }
    pub fn contains(&self, id: u64) -> bool {
        self.bodies.contains_key(&id)
    }
    pub(crate) fn body_handle(&self, id: u64) -> Option<RigidBodyHandle> {
        self.bodies.get(&id).map(|b| b.handle)
    }

    /// (`--npc-interact`) The walkers the on-foot player bumped since the last call: (id, speed).
    pub fn take_player_bumps(&mut self) -> Vec<(u64, f32)> {
        std::mem::take(&mut self.recent_player_bumps)
    }

    pub(crate) fn record_player_contact(&mut self, collider: ColliderHandle, impulse_speed: f32) {
        for (&id, body) in &mut self.bodies {
            if body.collider == collider {
                if body.player_bump_cooldown == 0 {
                    body.player_bump_cooldown = 90;
                    if impulse_speed >= 3.2 {
                        body.unbalanced = body.unbalanced.max(24);
                    }
                    self.recent_player_bumps.push((id, impulse_speed));
                }
                break;
            }
        }
    }

    pub fn poses<'a>(
        &'a self,
        physics: &'a PhysicsWorld,
    ) -> impl Iterator<Item = (u64, WalkerPose)> + 'a {
        let joints = self.jointed_falls();
        self.bodies
            .iter()
            .map(move |(&id, body)| (id, body.pose(physics, joints)))
    }

    pub fn jointed_falls(&self) -> bool {
        self.joints.unwrap_or_else(people_joints::struck_joints)
    }

    /// (`--struck-joints`) Those a car knocked down, on joints or getting up.
    pub fn jointed<'a>(&'a self, physics: &'a PhysicsWorld) -> impl Iterator<Item = (u64, JointedPose)> + 'a {
        self.bodies.iter().filter_map(|(&id, body)| {
            let (_, stance) = body.down(physics)?;
            let resumed = if let Some(Down::Rising(rise)) = body.down.as_deref() { rise.resumed() } else { 0.0 };
            Some((id, JointedPose { stance, resumed }))
        })
    }

    pub(crate) fn step(&mut self, world: &mut CollisionWorld) {
        let joints = self.jointed_falls();
        let mut fell = Vec::new();
        for (&id, body) in &mut self.bodies {
            if let Some(how) = body.step(world, joints, self.drawn.as_ref()) {
                fell.push((id, how));
            }
            self.vehicle_impacts += u64::from(body.struck);
        }
        for (id, how) in fell {
            if self.on_joints().count() >= MOST_JOINTED {
                // The one who has lain longest gets up early; if all still tumble, this one falls in one piece.
                let longest = self.on_joints().filter(|(_, limp)| limp.still > 0).max_by_key(|(_, limp)| limp.steps).map(|(id, _)| id);
                if !longest.is_some_and(|id| self.bodies.get_mut(&id).is_some_and(|b| b.get_up(world))) {
                    continue;
                }
            }
            if let Some(body) = self.bodies.get_mut(&id) {
                body.fall(world, self.drawn.as_ref(), how);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn limp(&self, id: u64) -> Option<&Limp> {
        self.on_joints().find(|(on, _)| *on == id).map(|(_, limp)| limp)
    }

    fn on_joints(&self) -> impl Iterator<Item = (u64, &Limp)> {
        self.bodies.iter().filter_map(|(&id, body)| if let Some(Down::Limp(limp)) = body.down.as_deref() { Some((id, limp)) } else { None })
    }

    pub fn sync(world: &mut CollisionWorld, targets: impl IntoIterator<Item = WalkerTarget>) {
        Self::sync_with_focus(world, targets, None);
    }

    /// `sync`, and (`--npc-interact`, `player_feet` Some) the 24 nearest walkers within
    /// 14 m of the on-foot player made dynamic bodies too (kept to 16.5 m), so the player
    /// can bump them. With `player_feet` None exactly `sync`: a body only near a vehicle.
    pub fn sync_with_focus(world: &mut CollisionWorld, targets: impl IntoIterator<Item = WalkerTarget>, player_feet: Option<glam::DVec3>) {
        const NEAR_PLAYER_RADIUS_M: f32 = 14.0;
        const NEAR_PLAYER_KEEP_M: f32 = 16.5;
        const MAX_NEAR_PLAYER_BODIES: usize = 24;
        let near_vehicle = |world: &CollisionWorld, bounds: &Aabb| {
            let vehicles = QueryFilter::default().groups(InteractionGroups::new(
                Group::ALL,
                layer::VEHICLE,
                InteractionTestMode::And,
            ));
            world
                .physics
                .intersect_aabb_conservative(*bounds, vehicles)
                .any(|(_, c)| c.compute_aabb().intersects(bounds))
        };
        let Some(pf) = player_feet else {
            return Self::sync_inner(world, targets, &std::collections::HashSet::new(), None, near_vehicle);
        };
        // (`--npc-interact`) the walkers near the player.
        let targets: Vec<WalkerTarget> = targets.into_iter().collect();
        let mut ranked: Vec<(f32, u64)> = targets
            .iter()
            .filter_map(|t| {
                let (dx, dz) = (t.drawn[0] - pf.x as f32, t.drawn[2] - pf.z as f32);
                let d2 = dx * dx + dz * dz;
                (d2 <= NEAR_PLAYER_RADIUS_M * NEAR_PLAYER_RADIUS_M).then_some((d2, t.id))
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let near_player = ranked.iter().take(MAX_NEAR_PLAYER_BODIES).map(|&(_, id)| id).collect();
        Self::sync_inner(world, targets, &near_player, Some((pf, NEAR_PLAYER_KEEP_M)), near_vehicle)
    }

    fn sync_inner(
        world: &mut CollisionWorld,
        targets: impl IntoIterator<Item = WalkerTarget>,
        near_player: &std::collections::HashSet<u64>,
        keep: Option<(glam::DVec3, f32)>,
        near_vehicle: impl Fn(&CollisionWorld, &Aabb) -> bool,
    ) {
        let mut walkers = std::mem::take(&mut world.walking_bodies);
        walkers.generation += 1;
        for target in targets {
            let feet = Vector::from_array(target.drawn);
            let extent = capsule::CENTER_FROM_FEET_M as f32 * target.scale;
            let centre = feet + Vector::Y * extent;
            // Includes the distance a vehicle can cover in the next fixed tick.
            let bounds = Aabb::from_half_extents(centre, Vector::new(2.0, extent + 0.4, 2.0));
            if let Some(walker) = walkers.bodies.get_mut(&target.id) {
                // (`--npc-interact`) one kept for the player and now far from it, by no vehicle, upright, goes.
                let wanted = match keep {
                    None => true,
                    Some((pf, keep_m)) => {
                        let (dx, dz) = (target.drawn[0] - pf.x as f32, target.drawn[2] - pf.z as f32);
                        dx * dx + dz * dz <= keep_m * keep_m || walker.unbalanced > 0 || walker.down.is_some() || near_vehicle(world, &bounds)
                    }
                };
                if wanted
                    && walker.target.model == target.model
                    && target.scale == walker.target.scale
                    && Vector::from_array(walker.target.feet)
                        .distance_squared(Vector::from_array(target.feet))
                        < 36.0
                {
                    walker.target = target;
                    walker.seen = walkers.generation;
                    continue;
                }
                walker.remove(&mut world.physics);
                walkers.bodies.remove(&target.id);
                if !wanted {
                    continue;
                }
            }
            if !world.is_resident(feet.x.into(), feet.z.into()) {
                continue;
            }
            if !near_player.contains(&target.id) && !near_vehicle(world, &bounds) {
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
            let handle = world.physics.insert_body(
                RigidBodyBuilder::dynamic()
                    .additional_solver_iterations(6)
                    .pose(Pose::from_parts(centre, heading))
                    .linvel(target.travel())
                    // Anticipate the first road contact as the capsule rotates after a hit.
                    .soft_ccd_prediction(capsule::RADIUS_M as f32 * target.scale)
                    .ccd_enabled(true)
                    .build(),
            );
            let collider = ColliderBuilder::capsule_y(
                capsule::HALF_HEIGHT_M as f32 * target.scale,
                capsule::RADIUS_M as f32 * target.scale,
            )
            .mass(75.0 * target.scale.powi(3))
            .friction(GRIP)
            .restitution(0.0)
            .collision_groups(InteractionGroups::new(
                if walkers.jointed_falls() { layer::PEDESTRIAN | layer::WALKER } else { layer::PEDESTRIAN },
                layer::WORLD
                    | layer::STREET
                    | layer::VEHICLE
                    | layer::BOAT
                    | layer::CHARACTER
                    | layer::PEDESTRIAN,
                InteractionTestMode::And,
            ));
            let collider = world.physics.insert_collider(collider, Some(handle));
            walkers.bodies.insert(
                target.id,
                WalkingBody {
                    handle,
                    collider,
                    target,
                    seen: walkers.generation,
                    unbalanced: 0,
                    player_bump_cooldown: 0,
                    struck: false,
                    off_feet: 0,
                    phase: target.phase,
                    walking_speed: target.travel().length(),
                    before: (Pose::from_parts(centre, heading), target.travel(), Vector::ZERO),
                    down: None,
                },
            );
        }
        walkers.bodies.retain(|_, walker| {
            if walker.seen == walkers.generation {
                return true;
            }
            walker.remove(&mut world.physics);
            false
        });
        world.walking_bodies = walkers;
    }
}

/// The ways from `at` to the people within `reach` m, across the ground (those on this floor).
pub fn people_about(world: &CollisionWorld, at: glam::DVec3, reach: f64) -> Vec<glam::DVec2> {
    let filter = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, layer::PEDESTRIAN, InteractionTestMode::And));
    let middle = Vector::new(at.x as f32, at.y as f32 + 0.9, at.z as f32);
    let bounds = Aabb::from_half_extents(middle, Vector::new(reach as f32, 0.6, reach as f32));
    world
        .physics
        .intersect_aabb_conservative(bounds, filter)
        .filter_map(|(_, c)| {
            let p = c.translation();
            let off = glam::DVec2::new(f64::from(p.x) - at.x, f64::from(p.z) - at.z);
            (off.length() < reach && (f64::from(p.y) - at.y - 0.9).abs() < 1.0).then_some(off)
        })
        .collect()
}

/// Walking `way` (unit, across the ground) pressed against someone: the way bends round them,
/// to the side the walker is already on (the right when dead on), so it slides past.
pub fn slide_past(way: glam::DVec2, people: &[glam::DVec2]) -> glam::DVec2 {
    const CLOSE_M: f64 = 1.0;
    let Some(p) = people
        .iter()
        .filter(|p| p.length() < CLOSE_M && p.dot(way) > 0.5 * p.length())
        .min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
    else {
        return way;
    };
    // across the way, turned from the person (x east, z south: right of (x, z) is (-z, x))
    let right = glam::DVec2::new(-way.y, way.x);
    let side = if p.dot(right) > 0.02 { -1.0 } else { 1.0 };
    let how_near = ((CLOSE_M - p.length()) / 0.3).clamp(0.0, 1.0);
    (way * (1.0 - 0.7 * how_near) + right * side * (0.4 + 0.6 * how_near)).normalize_or(way)
}

/// A walker looking `look` m ahead: the bend from `way` (rad, positive to the right) to the
/// nearest free side, and the pace (1 none in the way, less the nearer they are).
pub fn steer_round(way: glam::DVec2, people: &[glam::DVec2], look: f64) -> (f64, f64) {
    const ROOM_M: f64 = 0.75;
    let blocked = |d: glam::DVec2| {
        let right = glam::DVec2::new(-d.y, d.x);
        people.iter().filter(|p| p.dot(d) > 0.0 && p.dot(d) < look && p.dot(right).abs() < ROOM_M).map(|p| p.dot(d)).min_by(f64::total_cmp)
    };
    let Some(ahead) = blocked(way) else { return (0.0, 1.0) };
    let pace = (ahead / 2.5).clamp(0.35, 1.0);
    for k in 1..=6 {
        for side in [1.0, -1.0] {
            let bend = side * f64::from(k) * 0.22;
            let (s, c) = bend.sin_cos();
            let d = glam::DVec2::new(way.x * c - way.y * s, way.x * s + way.y * c);
            if blocked(d).is_none() {
                return (bend, pace.max(0.6));
            }
        }
    }
    (0.0, pace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuildingSet, GroundProvider, Player, StepInput};
    use glam::DVec3;

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// A person who stands in the road is struck by a sedan at `kmh`, `off_middle` metres from its
    /// middle. `pedals` (brake, throttle) go by the person's fastest speed so far and the step;
    /// `see` gets the person, their body and the car's middle after every step.
    fn strike(kmh: f32, off_middle: f32, cabin: bool, steps: u32, pedals: impl Fn(f32, u32) -> (f64, f64), mut see: impl FnMut(&WalkingBody, &RigidBody, Vector)) {
        use std::sync::Arc;
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 90.0);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
        player.enter_vehicle(car);
        if cabin {
            // The fleet's sedan as eo-agents `the_fleets_cabins_are_measured_on_their_bodies` has it.
            let sedan = crate::vehicle::Cabin { foot_y: 1.0, roof_y: 1.44, foot: [-2.1, 0.95, 0.815], roof: [-1.0, 0.44, 0.625], nose_y: 0.72 };
            assert!(player.vehicles[car].fit_cabin(&mut world, sedan));
        }
        for _ in 0..60 {
            player.fixed_step(&mut world, &StepInput::default());
        }
        let body = player.vehicles[car].body;
        world.physics.bodies.get_mut(body).unwrap().set_linvel(Vector::new(0.0, 0.0, kmh / 3.6), true);
        let at = [off_middle, 0.0, 6.0];
        let target = WalkerTarget { id: 7, model: 1, feet: at, drawn: at, scale: 1.0, heading: 1.57, phase: 0.0, stride_m: 1.2, speed: 0.0 };
        let mut fastest = 0f32;
        for step in 0..steps {
            WalkingBodies::sync(&mut world, [target]);
            let (brake, throttle) = pedals(fastest, step);
            player.fixed_step(&mut world, &StepInput { brake, throttle, ..Default::default() });
            let Some(walker) = world.walking_bodies.bodies.get(&7) else { continue };
            let b = &world.physics.bodies[walker.handle];
            fastest = fastest.max(b.linvel().z);
            see(walker, b, world.physics.bodies[body].translation());
        }
    }

    /// How high the middle of someone struck gets, how far they are thrown, how deep they ever dip
    /// into the road, m, for how many steps they are more than 4 cm in it, and whether the car is
    /// past them 5 s after it struck them.
    fn struck(kmh: f32, off_middle: f32, brakes: bool, cabin: bool) -> ([f32; 3], u32, bool) {
        let [mut top, mut far, mut deep] = [0f32; 3];
        let (mut sunk, mut past) = (0, false);
        let pedals = |fastest: f32, _| if brakes { (f64::from(u8::from(fastest > 1.0)), 0.0) } else { (0.0, 1.0) };
        strike(kmh, off_middle, cabin, 360, pedals, |_, b, car| {
            let (p, lean) = (b.translation(), (*b.rotation() * Vector::Y).y.abs());
            let half = (capsule::HALF_HEIGHT_M as f32) * lean + capsule::RADIUS_M as f32;
            (top, far, deep) = (top.max(p.y), far.max(p.z - 6.0), deep.max(half - p.y));
            sunk += u32::from(half - p.y > 0.04);
            past = p.z < car.z - 2.0;
        });
        ([top, far, deep], sunk, past)
    }

    /// A car that drives on, gently or hard, after it has struck someone. They stood up before its
    /// bumper once 1.5 s had gone by, and slid along the road like that at up to 60 km/h.
    #[test]
    fn a_walker_goes_round_a_person_and_slides_off_one() {
        use glam::DVec2;
        let east = DVec2::X;
        assert_eq!(steer_round(east, &[], 3.5), (0.0, 1.0));
        assert_eq!(steer_round(east, &[DVec2::new(-2.0, 0.0), DVec2::new(3.0, 2.0)], 3.5), (0.0, 1.0), "behind or aside");
        let (bend, pace) = steer_round(east, &[DVec2::new(2.0, 0.0)], 3.5);
        assert!(bend.abs() > 0.3 && bend.abs() < 0.9 && pace >= 0.6, "{bend} {pace}");
        // someone a little to the right (+z): round them on the left
        assert!(steer_round(east, &[DVec2::new(2.0, 0.5)], 3.5).0 < 0.0);
        assert_eq!(slide_past(east, &[DVec2::new(2.0, 0.0)]), east);
        let off = slide_past(east, &[DVec2::new(0.7, 0.1)]);
        assert!(off.y < -0.5 && off.x > 0.0, "left of one on the right: {off}");
        assert!(slide_past(east, &[DVec2::new(0.6, 0.0)]).y > 0.5, "dead on: to the right");
    }

    #[test]
    fn nobody_stands_before_a_car_that_pushes_them() {
        let mut wrong = Vec::new();
        for throttle in [0.2, 0.4, 1.0] {
            for kmh in [10.0, 15.0, 20.0, 25.0, 30.0] {
                for off in [0.0, 0.2, 0.6] {
                    let (mut standing, mut steps, mut seconds) = (0, 0, [0f32; 2]);
                    strike(kmh, off, true, 600, |_, _| (0.0, throttle), |walker, body, car| {
                        let along = (body.linvel() * Vector::new(1., 0., 1.)).length();
                        let up = (*body.rotation() * Vector::Y).y;
                        let ahead = (body.translation() - car).length() < 4.0;
                        steps += u32::from(ahead && along > 3.0);
                        // From the step after the first touch, and not while they still fall over.
                        if ahead && along > 3.0 && up > 0.9 && walker.off_feet > 0 && walker.unbalanced < 60 {
                            standing += 1;
                        }
                        seconds = [seconds[0] + f32::from(u8::from(ahead)) / 60.0, along];
                    });
                    let case = format!("throttle {throttle} {kmh} km/h off {off}: {standing} of {steps} steps on their feet, {:.1} s at the car", seconds[0]);
                    println!("{case}");
                    if standing > 0 {
                        wrong.push(case);
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Without the ground's edges ([`crate::world`]) and with contacts foreseen (soft CCD), a person
    /// went up to 16 m into the air. The throws are Toor and Araszewski's for wrap throws, 15th to
    /// 85th percentile, and the heights the spread between simulations (Docs/VEHICLE-PHYSICS.md).
    /// A box to the roof throws them as far but not as high. With the throttle held it pushes them
    /// along; over a bonnet they go. Nothing is published for that.
    #[test]
    fn a_struck_person_is_thrown_as_far_as_published_and_stays_low() {
        let published = |kmh: f32| match kmh as u32 {
            20 => Some(([1.9, 5.4], [1.0, 1.1])),
            30 => Some(([4.8, 9.6], [1.05, 1.5])),
            40 => Some(([8.9, 14.9], [1.2, 1.9])),
            50 => Some(([14.0, 21.0], [1.5, 2.2])),
            _ => None,
        };
        let within = |v: f32, [least, most]: [f32; 2], by: f32| (least - by..=most + by).contains(&v);
        let mut wrong = Vec::new();
        for cabin in [false, true] {
            for (brakes, off) in [(true, 0.0), (true, 0.6), (false, 0.0), (false, 0.6)] {
                for kmh in [15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0] {
                    let ([top, far, deep], sunk, past) = struck(kmh, off, brakes, cabin);
                    let case = format!("cabin {cabin} brakes {brakes} off {off} {kmh} km/h: up to {top:.2} m, thrown {far:.1} m, {deep:.3} m in the road, {sunk} steps over 4 cm");
                    println!("{case}");
                    // Over the roof (1.45 m) they still lie on it. A shoulder or a hip that comes down
                    // hard dips in for a moment.
                    let most = match (cabin, brakes) {
                        (false, true) => 1.6,
                        (false, false) => 2.4,
                        (true, _) => 3.2,
                    };
                    // A box whose driver keeps the throttle down pushes them along at 120 km/h after
                    // 5 s, and there they dip in again and again.
                    let dips = if !cabin && !brakes { 12 } else { 3 };
                    let low = top < most && deep < 0.1 && sunk <= dips;
                    let as_published = !brakes || published(kmh).is_none_or(|(throw, rise)| within(far, throw, 0.0) && (!cabin || within(top, rise, 0.05)));
                    let over = !cabin || brakes || kmh < 30.0 || past;
                    if !(low && as_published && over) {
                        wrong.push(case);
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// (`--npc-interact`) Near the on-foot player a walker gets a dynamic body, and
    /// running into it shoves it and reports the bump; without the switch neither.
    #[test]
    fn near_player_walkers_promote_to_dynamic_bodies_and_report_bumps() {
        use std::sync::Arc;
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 0);
        cw.lockstep = true;
        cw.prepare_support(DVec3::ZERO, DVec3::new(0.0, 0.0, 6.0), 12.0);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        let target = WalkerTarget {
            id: 42,
            model: 1,
            feet: [0.0, 0.0, 1.3],
            drawn: [0.0, 0.0, 1.3],
            scale: 1.0,
            heading: std::f32::consts::PI,
            phase: 0.0,
            stride_m: 1.2,
            speed: 0.0,
        };
        // Without the player's feet (and no vehicle) no body, as before.
        WalkingBodies::sync(&mut cw, [target]);
        assert!(cw.walking_bodies.is_empty());
        // Without the switch the player queues no shove even beside a dynamic body.
        WalkingBodies::sync_with_focus(&mut cw, [target], Some(player.character.feet()));
        assert_eq!(cw.walking_bodies.len(), 1);
        assert!(cw.walking_bodies.contains(42));
        for _ in 0..45 {
            WalkingBodies::sync_with_focus(&mut cw, [target], Some(player.character.feet()));
            player.fixed_step(&mut cw, &StepInput { move_y: 1.0, sprint: true, ..Default::default() });
        }
        assert!(cw.walking_bodies.take_player_bumps().is_empty(), "no bump is reported without push_pedestrians");

        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 0);
        cw.lockstep = true;
        cw.prepare_support(DVec3::ZERO, DVec3::new(0.0, 0.0, 6.0), 12.0);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        player.character.push_pedestrians = true;
        WalkingBodies::sync_with_focus(&mut cw, [target], Some(player.character.feet()));
        let mut got_bump = false;
        let initial_z = cw.walking_bodies.poses(&cw.physics).next().unwrap().1.feet[2];
        for _ in 0..45 {
            WalkingBodies::sync_with_focus(&mut cw, [target], Some(player.character.feet()));
            player.fixed_step(&mut cw, &StepInput { move_y: 1.0, sprint: true, ..Default::default() });
            for (wid, spd) in cw.walking_bodies.take_player_bumps() {
                if wid == 42 && spd > 0.5 {
                    got_bump = true;
                }
            }
        }
        let pushed_z = cw.walking_bodies.poses(&cw.physics).next().unwrap().1.feet[2];
        assert!(got_bump, "sprinting into the walker's body reports a bump");
        assert!(pushed_z > initial_z + 0.05, "the walker's body moves when shoved ({initial_z:.3} -> {pushed_z:.3})");
    }

    /// People who walk are carried by their legs: the floor does not drag at their feet, or they
    /// lean into every step like someone who pushes a cart. Walked for 4 s on a street and on a
    /// landmark's floor, which is a drawn mesh.
    #[test]
    fn a_person_who_walks_stands_straight() {
        use std::sync::Arc;
        let mesh = || {
            let mut m = crate::solids::MeshSolids::new();
            let (p, i): (Vec<f32>, Vec<u32>) = (vec![-20.0, 0.008, -20.0, -20.0, 0.008, 20.0, 20.0, 0.008, 20.0, 20.0, 0.008, -20.0], vec![0, 1, 2, 0, 2, 3]);
            m.push(&p, &i);
            m
        };
        let mut out = vec![];
        for (floor, drawn) in [("street", false), ("drawn floor", true)] {
            for speed in [0.0f32, 0.8, 1.4, 1.9, 3.0] {
                let buildings = if drawn { BuildingSet::empty().with_solids(vec![Arc::new(mesh())]) } else { BuildingSet::empty() };
                let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
                world.load_blocking(DVec3::ZERO, 90.0);
                let mut player = Player::new(DVec3::new(0.0, 0.0, -6.0), 0.0);
                let (mut most, mut off) = (0f32, 0f32);
                for step in 0..240 {
                    let at = [2.0, 0.0, -4.0 + speed * step as f32 / 60.0];
                    let target = WalkerTarget { id: 7, model: 1, feet: at, drawn: at, scale: 1.0, heading: 0.0, phase: 0.0, stride_m: 1.2, speed };
                    WalkingBodies::sync_with_focus(&mut world, [target], Some(player.character.feet()));
                    player.fixed_step(&mut world, &StepInput::default());
                    let Some(w) = world.walking_bodies.bodies.get(&7) else { continue };
                    let b = &world.physics.bodies[w.handle];
                    if step > 60 {
                        most = most.max((*b.rotation() * Vector::Y).y.clamp(-1.0, 1.0).acos().to_degrees());
                        off = off.max((w.root(&world.physics).0 - Vector::from_array(at)).length());
                    }
                }
                out.push((floor, speed, most, off));
            }
        }
        assert!(out.iter().all(|o| o.2 < 5.0 && o.3 < 0.25), "floor, m/s, most degrees off upright, most metres off the route: {out:.2?}");
    }

    /// A collider removed between physics steps keeps its contact pair until the
    /// next step; the walker step skips it instead of indexing a freed collider.
    #[test]
    fn a_collider_removed_between_steps_does_not_panic_the_walker_step() {
        use std::sync::Arc;
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 0);
        cw.lockstep = true;
        cw.prepare_support(DVec3::ZERO, DVec3::new(0.0, 0.0, 6.0), 12.0);
        let walker = |id: u64, z: f32| WalkerTarget {
            id,
            model: 1,
            feet: [0.0, 0.0, z],
            drawn: [0.0, 0.0, z],
            scale: 1.0,
            heading: 0.0,
            phase: 0.0,
            stride_m: 1.2,
            speed: 0.0,
        };
        let targets = [walker(1, 1.3), walker(2, 1.6)];
        let focus = Some(DVec3::ZERO);
        for _ in 0..10 {
            WalkingBodies::sync_with_focus(&mut cw, targets, focus);
            cw.step_physics();
        }
        let gone = cw.walking_bodies.bodies[&2].collider;
        let touching = cw.physics.narrow_phase.contact_pairs_with(cw.walking_bodies.bodies[&1].collider).any(|p| {
            p.has_any_active_contact() && (p.collider1 == gone || p.collider2 == gone)
        });
        assert!(touching, "the two walkers touch before the removal");
        cw.physics.remove_collider(gone);
        cw.step_physics();
    }
}
