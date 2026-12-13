//! The on-foot body: a kinematic capsule swept by Rapier's character
//! controller, ported from `createPhysicsPlayerController(...).move()`
//! (src/player/physics-player-controller.js) with the JS configuration
//! (`registerKinematicMotor`, `createCharacterController`): offset 0.01 m,
//! autostep 0.3 m / 0.2 m including dynamic bodies, 45 deg climb, 50 deg slide,
//! snap 0.15 m, normal nudge 1 mm; capsule radius 0.35 m, half height 0.55 m.
//!
//! Ported from `move()`, in its order: gravity into a banked vertical velocity;
//! the analytic building-sweep guard (`limitExteriorBuildingSweep`, which never
//! lets the capsule advance into a footprint prism even where a collider is
//! missing); the floor clamp (the target never below the ground under it,
//! `containmentFloorY`; with decks, the ground only where it is under the
//! body, `CollisionWorld::floor_under`); the perch lift (`PERCH_*`); the kerb step-up lift and
//! hold (`KERB_STEP_*`, `kerbContactToward`, `probeKerbRise`, `kerbStandsOnTop`);
//! the swept move with snap-to-ground off while lifting or holding; landing,
//! and the refused-fall press. `jump()` and crouch are ported.
//!
//! Not ported: the impact hand-off to a dynamic body, mantles and
//! the open-water hazard, interiors, loose-prop pushes, vehicle-contact events,
//! obstacle steering round poles (there are no street props here yet).
//!
//! Positions are f64; Rapier runs f32.

use glam::DVec3;
use rapier3d::control::{CharacterAutostep, CharacterCollision, CharacterLength, KinematicCharacterController};
use rapier3d::prelude::*;

use crate::tuning::{self, capsule, kerb};
use crate::world::{CollisionWorld, distance_to_ring, layer, point_in_ring};

#[derive(Clone, Copy, Debug, Default)]
pub struct MoveResult {
    /// The movement Rapier applied (after every guard).
    pub moved: DVec3,
    pub grounded: bool,
    pub support_motion: DVec3,
    pub building_limited: bool,
    pub kerb_lift: bool,
}

/// Point on a supporting body at the start of one fixed tick.
pub struct FloorStep {
    body: RigidBodyHandle,
    pose: Pose,
    point: Vector,
    velocity: DVec3,
}

#[derive(Clone, Copy)]
struct SoleContact {
    collider: ColliderHandle,
    point: Vector,
    normal: DVec3,
    edge: bool,
}

#[derive(Clone, Copy)]
struct SmoothCurbContact {
    /// Horizontal unit vector pointing into the curb/step face.
    into_x: f64,
    into_z: f64,
    /// Contact point on the curb/step face or top edge.
    witness: DVec3,
    /// Cosine of contact normal angle from +Y (`normal.y / |normal|`).
    normal_y: f64,
    /// Dot product of inward horizontal normal with unit horizontal move direction.
    along: f64,
}

impl FloorStep {
    fn displacement(&self, next: &Pose) -> DVec3 {
        let offset = self.point - self.pose.translation;
        let rotation = next.rotation * self.pose.rotation.inverse();
        let delta = (next.translation - self.pose.translation) + (rotation * offset - offset);
        DVec3::from_array(delta.to_array().map(f64::from))
    }

    /// Carry the rider after the world's rigid bodies have advanced once.
    pub fn finish(self, rider: &mut Character, world: &mut CollisionWorld) {
        let Some(body) = world.physics.bodies.get(self.body) else {
            return;
        };
        let delta = self.displacement(body.position());
        if rider.grounded {
            let point = self.point + Vector::from_array(delta.as_vec3().to_array());
            rider.support_velocity =
                DVec3::from_array(body.velocity_at_point(point).to_array().map(f64::from));
        }
        if !world.lockstep && (delta.x != 0.0 || delta.z != 0.0) {
            world.prepare_support(rider.position, rider.position + delta, capsule::RADIUS_M);
        }
        rider.carry(world, self.body, delta);
    }
}

pub struct Character {
    pub(crate) support_velocity: DVec3,
    /// Capsule centre.
    pub position: DVec3,
    pub vertical_velocity: f64,
    pub grounded: bool,
    pub crouched: bool,
    half_height: f64,
    controller: KinematicCharacterController,
    perched_steps: u32,
    perch_lift_cooldown: u32,
    kerb_step_lift: f64,
    kerb_hold_steps: u32,
    kerb_blocked_steps: u32,
    /// Counters (diagnostics, tests).
    pub kerb_steps: u32,
    pub perch_lifts: u32,
    pub last_kerb_rise_m: f64,
    /// (`--npc-interact`; false by default) the body shoves a walker's dynamic body it
    /// runs into and reports the bump (`apply_pedestrian_pushes`); off, nothing is queued.
    pub push_pedestrians: bool,
    /// (`--smooth-curb-step`; false by default) smooth angled curb traversal without
    /// jumping or airborne step-down hitches; off restores exact legacy curb behavior.
    pub smooth_curb_step: bool,
    /// (`--jump-assist`; false by default) coyote time and a jump buffer (`jump_step`,
    /// `tuning::jump_assist`); off, a Jump starts only from the ground on the step it is
    /// pressed, as before, and the two windows below stay 0.
    pub jump_assist: bool,
    /// (`jump_assist`) Fixed steps in the air left in which a body that walked off its ground
    /// without jumping may still jump; refilled while it stands, 0 after a jump.
    coyote_steps: u32,
    /// (`jump_assist`) Fixed steps left in which a Jump pressed in the air still starts on
    /// landing.
    jump_buffer_steps: u32,
    /// The shoves queued during `step_before_physics`, applied before the world steps.
    pending_ped_pushes: Vec<(ColliderHandle, RigidBodyHandle, Vector, f32)>,
}

/// How a Jump started (`Character::jump_step`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpStart {
    /// From the ground on the step it was pressed: the only kind with `jump_assist` off.
    Pressed,
    /// (`jump_assist`) In the coyote window, after the body walked off its ground.
    Coyote,
    /// (`jump_assist`) On landing, from a press held in the jump buffer.
    Buffered,
}

/// `Character::state` (plain data: a network peer sends it, a client rewinds to it).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterState {
    pub support_velocity: [f64; 3],
    pub position: [f64; 3],
    pub vertical_velocity: f64,
    pub grounded: bool,
    pub crouched: bool,
    pub half_height: f64,
    pub perched_steps: u32,
    pub perch_lift_cooldown: u32,
    pub kerb_step_lift: f64,
    pub kerb_hold_steps: u32,
    pub kerb_blocked_steps: u32,
    /// (`jump_assist`) the coyote window and the jump buffer, fixed steps left (0 with it off).
    pub coyote_steps: u32,
    pub jump_buffer_steps: u32,
}

/// Crouched half height: `Math.min(0.25, halfHeightM)`.
pub const CROUCHED_HALF_HEIGHT_M: f64 = 0.25;

impl Character {
    /// A body standing with its feet at `feet`.
    pub fn new(feet: DVec3) -> Self {
        let controller = KinematicCharacterController {
            up: Vector::Y,
            offset: CharacterLength::Absolute(capsule::CONTROLLER_OFFSET_M as f32),
            slide: true,
            autostep: Some(CharacterAutostep {
                max_height: CharacterLength::Absolute(capsule::MAX_STEP_HEIGHT_M as f32),
                min_width: CharacterLength::Absolute(capsule::MIN_STEP_WIDTH_M as f32),
                include_dynamic_bodies: true,
            }),
            max_slope_climb_angle: (capsule::MAX_SLOPE_DEGREES as f32).to_radians(),
            min_slope_slide_angle: (capsule::MIN_SLIDE_DEGREES as f32).to_radians(),
            snap_to_ground: Some(CharacterLength::Absolute(capsule::SNAP_TO_GROUND_M as f32)),
            normal_nudge_factor: capsule::NORMAL_NUDGE_M as f32,
        };
        let mut c = Self {
            support_velocity: DVec3::ZERO,
            position: DVec3::ZERO,
            vertical_velocity: 0.0,
            grounded: false,
            crouched: false,
            half_height: capsule::HALF_HEIGHT_M,
            controller,
            perched_steps: 0,
            perch_lift_cooldown: 0,
            kerb_step_lift: 0.0,
            kerb_hold_steps: 0,
            kerb_blocked_steps: 0,
            kerb_steps: 0,
            perch_lifts: 0,
            last_kerb_rise_m: 0.0,
            push_pedestrians: false,
            smooth_curb_step: false,
            jump_assist: false,
            coyote_steps: 0,
            jump_buffer_steps: 0,
            pending_ped_pushes: Vec::new(),
        };
        c.teleport_feet(feet);
        c
    }

    pub fn half_extent_y(&self) -> f64 {
        self.half_height + capsule::RADIUS_M
    }

    /// Feet: capsule bottom minus the controller offset (as main.js mirrors the pose).
    pub fn feet(&self) -> DVec3 {
        DVec3::new(self.position.x, self.position.y - self.half_extent_y() - capsule::CONTROLLER_OFFSET_M, self.position.z)
    }

    /// `capsuleCenterPosition`: feet + centre height + offset.
    pub fn teleport_feet(&mut self, feet: DVec3) {
        self.support_velocity = DVec3::ZERO;
        self.position = DVec3::new(feet.x, feet.y + self.half_extent_y() + capsule::CONTROLLER_OFFSET_M, feet.z);
        self.vertical_velocity = 0.0;
        self.kerb_step_lift = 0.0;
        self.kerb_hold_steps = 0;
        self.perched_steps = 0;
        // (`jump_assist`) a placed body has no ledge it walked off and no press to land on
        self.coyote_steps = 0;
        self.jump_buffer_steps = 0;
    }

    /// Stand upright and relocate the capsule to a verified landing,
    /// discarding any prior crouch, floor-carry, or kerb-step state.
    pub fn stand_at(&mut self, feet: DVec3) {
        self.crouched = false;
        self.half_height = capsule::HALF_HEIGHT_M;
        self.teleport_feet(feet);
        self.grounded = false;
        self.perch_lift_cooldown = 0;
        self.kerb_blocked_steps = 0;
        self.pending_ped_pushes.clear();
    }

    /// Sweep the same body used on foot, with no stair assist or downward snap.
    pub(crate) fn swim(&mut self, world: &CollisionWorld, delta: DVec3, dt: f64) {
        let mut controller = self.controller;
        controller.snap_to_ground = None;
        controller.autostep = None;
        let filter = QueryFilter::default().groups(InteractionGroups::new(layer::CHARACTER, Self::filter(), InteractionTestMode::And));
        let queries = world.physics.query_pipeline_with_filter(filter);
        let pose = Pose::from_translation(Vector::new(self.position.x as f32, self.position.y as f32, self.position.z as f32));
        let result = controller.move_shape(dt as f32, &queries, &self.shape(), &pose, Vector::new(delta.x as f32, delta.y as f32, delta.z as f32), |_| {});
        self.position += DVec3::new(result.translation.x as f64, result.translation.y as f64, result.translation.z as f64);
        self.support_velocity = DVec3::ZERO;
        self.vertical_velocity = 0.;
        self.grounded = false;
        self.perched_steps = 0;
        self.kerb_step_lift = 0.;
        self.kerb_hold_steps = 0;
        self.coyote_steps = 0;
        self.jump_buffer_steps = 0;
    }

    fn shape(&self) -> Capsule {
        Capsule::new_y(self.half_height as f32, capsule::RADIUS_M as f32)
    }

    pub fn filter() -> Group {
        layer::WORLD | layer::STREET | layer::VEHICLE | layer::BOAT | layer::PEDESTRIAN
    }

    /// the body between steps: everything `step` reads and writes.
    pub fn state(&self) -> CharacterState {
        CharacterState {
            support_velocity: self.support_velocity.to_array(),
            position: self.position.to_array(),
            vertical_velocity: self.vertical_velocity,
            grounded: self.grounded,
            crouched: self.crouched,
            half_height: self.half_height,
            perched_steps: self.perched_steps,
            perch_lift_cooldown: self.perch_lift_cooldown,
            kerb_step_lift: self.kerb_step_lift,
            kerb_hold_steps: self.kerb_hold_steps,
            kerb_blocked_steps: self.kerb_blocked_steps,
            coyote_steps: self.coyote_steps,
            jump_buffer_steps: self.jump_buffer_steps,
        }
    }

    /// put the body back in a state `state` returned (here or on a server).
    pub fn set_state(&mut self, s: &CharacterState) {
        self.support_velocity = DVec3::from_array(s.support_velocity);
        self.position = DVec3::from_array(s.position);
        self.vertical_velocity = s.vertical_velocity;
        self.grounded = s.grounded;
        self.crouched = s.crouched;
        self.half_height = s.half_height;
        self.perched_steps = s.perched_steps;
        self.perch_lift_cooldown = s.perch_lift_cooldown;
        self.kerb_step_lift = s.kerb_step_lift;
        self.kerb_hold_steps = s.kerb_hold_steps;
        self.kerb_blocked_steps = s.kerb_blocked_steps;
        self.coyote_steps = s.coyote_steps;
        self.jump_buffer_steps = s.jump_buffer_steps;
    }

    /// `jump(speed)`: only from the ground, never crouched.
    pub fn jump(&mut self, speed: f64) -> bool {
        if !self.grounded || self.crouched || !(speed > 0.0) {
            return false;
        }
        self.launch(speed);
        true
    }

    /// (`jump_assist`) Drop a press held for a landing (the player's latched taps are dropped
    /// with it: a pause, a hand-off of the controls).
    pub fn clear_jump_buffer(&mut self) {
        self.jump_buffer_steps = 0;
    }

    fn launch(&mut self, speed: f64) {
        self.grounded = false;
        self.vertical_velocity = speed + self.support_velocity.y;
        self.support_velocity.y = 0.0;
        // (`jump_assist`) a jump closes both windows, so no second jump starts in the air
        self.coyote_steps = 0;
        self.jump_buffer_steps = 0;
    }

    /// One fixed step's Jump, called once per walking step before the body moves; `pressed` is
    /// the step's Jump tap (the caller refuses it while crouched). Off (`jump_assist`): `jump`,
    /// as before. On, counted in fixed steps (`tuning::jump_assist`):
    /// - coyote time: a body that walked off its ground without jumping may still jump on its
    ///   first `COYOTE_STEPS` steps in the air;
    /// - the jump buffer: a press that cannot start a jump is held for `BUFFER_STEPS` steps and
    ///   starts the jump on the first step that can, the step after the landing, as a press on
    ///   that step would.
    pub fn jump_step(&mut self, pressed: bool, speed: f64) -> Option<JumpStart> {
        use tuning::jump_assist::{BUFFER_STEPS, COYOTE_STEPS};
        if !self.jump_assist {
            return (pressed && self.jump(speed)).then_some(JumpStart::Pressed);
        }
        // full while the body stands; each step in the air spends one
        let coyote = if self.grounded {
            self.coyote_steps = COYOTE_STEPS;
            false
        } else {
            let open = self.coyote_steps > 0;
            self.coyote_steps = self.coyote_steps.saturating_sub(1);
            open
        };
        let buffered = !pressed && self.jump_buffer_steps > 0;
        if (pressed || buffered) && (self.grounded || coyote) && !self.crouched && speed > 0.0 {
            let start = if !self.grounded {
                JumpStart::Coyote
            } else if buffered {
                JumpStart::Buffered
            } else {
                JumpStart::Pressed
            };
            self.launch(speed);
            return Some(start);
        }
        self.jump_buffer_steps = if pressed { BUFFER_STEPS } else { self.jump_buffer_steps.saturating_sub(1) };
        None
    }

    /// `setCrouched`: the capsule shortens about its feet; standing up again
    /// needs the taller capsule's room.
    pub fn set_crouched(&mut self, world: &CollisionWorld, crouched: bool) -> bool {
        if crouched == self.crouched {
            return true;
        }
        let next = if crouched { CROUCHED_HALF_HEIGHT_M } else { capsule::HALF_HEIGHT_M };
        let pos = DVec3::new(self.position.x, self.position.y + next - self.half_height, self.position.z);
        if !crouched {
            let shape = Capsule::new_y(next as f32, capsule::RADIUS_M as f32);
            let pose = Pose::from_translation(Vector::new(pos.x as f32, pos.y as f32, pos.z as f32));
            let f = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, Self::filter(), InteractionTestMode::And));
            if world.physics.intersect_shape(pose, &shape, f).next().is_some() {
                return false;
            }
        }
        self.position = pos;
        self.half_height = next;
        self.crouched = crouched;
        true
    }

    fn ray_down(world: &CollisionWorld, origin: DVec3, max: f64) -> Option<crate::world::RayHit> {
        world.raycast(origin, DVec3::NEG_Y, max, layer::WORLD | layer::STREET | layer::BOAT, None)
    }

    /// `kerbStandsOnTop`.
    fn kerb_stands_on_top(&self, world: &CollisionWorld, center: DVec3) -> bool {
        Self::ray_down(world, center, self.half_extent_y() + capsule::CONTROLLER_OFFSET_M + kerb::STEP_CLEARANCE_M + 0.04).is_some()
    }

    /// `probeKerbRise`: the rise of a walkable step just ahead, or None when
    /// what blocks the body is not a step.
    fn probe_kerb_rise(&self, world: &CollisionWorld, center: DVec3, dx: f64, dz: f64) -> Option<f64> {
        let feet_y = center.y - self.half_extent_y() - capsule::CONTROLLER_OFFSET_M;
        // On a short tread the rounded sole can be grounded on its leading
        // edge while the centre ray passes behind it to the step below.
        let foot_y = if self.grounded {
            feet_y
        } else {
            let under = Self::ray_down(world, center, self.half_extent_y() + capsule::CONTROLLER_OFFSET_M + 0.08)?;
            feet_y.min(under.point.y)
        };
        let reach = capsule::RADIUS_M + 0.12;
        let origin = DVec3::new(center.x + dx * reach, foot_y + kerb::STEP_MAX_RISE_M + 0.05, center.z + dz * reach);
        let top = Self::ray_down(world, origin, kerb::STEP_MAX_RISE_M + 0.05 + 0.02)?;
        if !(top.distance > 1e-3) || top.normal.y < 0.7 {
            return None;
        }
        let rise = top.point.y - foot_y;
        if !(kerb::STEP_MIN_RISE_M..=kerb::STEP_MAX_RISE_M).contains(&rise) {
            return None;
        }
        // Check ankle clearance up to the sampled tread. Looking past it
        // rejects the next riser of a staircase as an obstacle to this step.
        // At torso height the full clearance check still applies.
        for (lift, distance) in [(0.04, reach), (0.45, capsule::RADIUS_M + 0.3)] {
            let o = DVec3::new(center.x, foot_y + rise + lift, center.z);
            if world.raycast(o, DVec3::new(dx, 0.0, dz), distance, Self::filter(), None).is_some() {
                return None;
            }
        }
        Some(rise)
    }

    /// (`--smooth-curb-step`) Probe for a walkable curb/step top along both the
    /// inverted contact normal and the intended horizontal move direction,
    /// measuring the step above the local supporting floor plane so continuous
    /// hillside grades never trigger false curb hops and walls/vehicles are
    /// strictly rejected.
    fn probe_smooth_curb_rise(
        &self,
        world: &CollisionWorld,
        start: DVec3,
        d: DVec3,
        curb: SmoothCurbContact,
    ) -> Option<f64> {
        let horiz_len = d.x.hypot(d.z);
        if !(horiz_len > 1e-6) {
            return None;
        }
        let (mx, mz) = (d.x / horiz_len, d.z / horiz_len);
        let feet_y = start.y - self.half_extent_y() - capsule::CONTROLLER_OFFSET_M;
        let walkable_cos = capsule::MAX_SLOPE_DEGREES.to_radians().cos();

        // Match Rapier's `autostep.max_height` (`MAX_STEP_HEIGHT_M`, 0.30 m) so steep
        // street transitions (e.g. 24th St 29.5% hill) step cleanly like legacy autostep
        // while keeping retaining walls (0.60 m+), vehicles, and buildings strictly blocked.
        let max_step_rise = kerb::STEP_MAX_RISE_M.max(capsule::MAX_STEP_HEIGHT_M);
        // Supporting floor plane directly under the capsule's feet (start the ray just
        // above `feet_y`, NOT at capsule centre `start.y`, so an upper street/curb sheet
        // hovering inside the lower hemisphere is never mistaken for the current floor).
        let floor_probe_origin = DVec3::new(start.x, feet_y + 0.05, start.z);
        let floor_probe_reach = max_step_rise + 0.13;
        let (floor_pt, floor_n) = world
            .raycast(
                floor_probe_origin,
                DVec3::NEG_Y,
                floor_probe_reach,
                layer::WORLD | layer::STREET,
                None,
            )
            .filter(|h| {
                h.normal.y >= walkable_cos
                    && h.point.y <= feet_y + 0.04
                    && feet_y - h.point.y <= kerb::STEP_MAX_RISE_M
            })
            .map_or((DVec3::new(start.x, feet_y, start.z), DVec3::Y), |h| {
                (h.point, h.normal)
            });
        let base_foot_y = feet_y.min(floor_pt.y);
        let reach = capsule::RADIUS_M + 0.12;
        let edge_inset = 0.08;

        // Probe near the exact contact point (minimizes hillside grade skew and works
        // at 5 deg grazing angles) as well as full reach along normal and move dir.
        let candidates = [
            (
                curb.witness.x + d.x + curb.into_x * edge_inset,
                curb.witness.z + d.z + curb.into_z * edge_inset,
                curb.into_x,
                curb.into_z,
            ),
            (
                start.x + curb.into_x * reach,
                start.z + curb.into_z * reach,
                curb.into_x,
                curb.into_z,
            ),
            (
                curb.witness.x + d.x + mx * edge_inset,
                curb.witness.z + d.z + mz * edge_inset,
                mx,
                mz,
            ),
            (
                start.x + mx * reach,
                start.z + mz * reach,
                mx,
                mz,
            ),
        ];

        for (px, pz, dir_x, dir_z) in candidates {
            let plane_y = floor_pt.y
                - ((px - floor_pt.x) * floor_n.x + (pz - floor_pt.z) * floor_n.z) / floor_n.y;
            let probe_top_y = feet_y.max(plane_y) + max_step_rise + 0.05;
            let probe_depth =
                max_step_rise + 0.08 + (feet_y - plane_y).abs().min(max_step_rise);
            let Some(top) = world.raycast(
                DVec3::new(px, probe_top_y, pz),
                DVec3::NEG_Y,
                probe_depth,
                Self::filter(),
                None,
            ) else {
                continue;
            };
            let Some(co) = world.physics.colliders.get(top.collider) else {
                continue;
            };
            let groups = co.collision_groups().memberships;
            if groups.intersects(layer::VEHICLE | layer::BOAT | layer::PEDESTRIAN)
                || !groups.intersects(layer::WORLD | layer::STREET)
            {
                continue;
            }
            if !(top.distance > 1e-3) || top.normal.y < walkable_cos {
                continue;
            }
            let step_above_plane = top.point.y - plane_y;
            let raw_rise = top.point.y - base_foot_y;
            if step_above_plane < kerb::STEP_MIN_RISE_M
                || step_above_plane.min(raw_rise) > max_step_rise
                || raw_rise > max_step_rise + 0.12
            {
                continue;
            }
            let remaining = top.point.y - feet_y;
            if !(remaining > 1e-3 && remaining <= max_step_rise + 0.06) {
                continue;
            }
            // Verify ankle and torso clearance into the step along the curb normal
            // (and move direction if distinct) so walls/vehicles behind the curb block cleanly.
            // Ignore walkable uphill pavement (`normal.y >= walkable_cos` on WORLD|STREET)
            // so a steep 29.5% SF hill rising > 4 cm over `probe_dist` is never mistaken for a wall.
            let probe_dist = (px - start.x).hypot(pz - start.z).max(reach);
            let mut clear = true;
            for (cx, cz) in [(curb.into_x, curb.into_z), (dir_x, dir_z)] {
                for (lift, distance) in [(0.04, probe_dist), (0.45, capsule::RADIUS_M + 0.3)] {
                    let o = DVec3::new(start.x, top.point.y + lift, start.z);
                    if let Some(hit) = world.raycast(
                        o,
                        DVec3::new(cx, 0.0, cz),
                        distance,
                        Self::filter(),
                        None,
                    ) {
                        let is_vehicle = world
                            .physics
                            .colliders
                            .get(hit.collider)
                            .is_some_and(|co| {
                                co.collision_groups()
                                    .memberships
                                    .intersects(layer::VEHICLE | layer::BOAT | layer::PEDESTRIAN)
                            });
                        if is_vehicle || hit.normal.y < walkable_cos {
                            clear = false;
                            break;
                        }
                    }
                }
                if !clear {
                    break;
                }
            }
            if clear {
                return Some(remaining);
            }
        }
        None
    }

    /// (`--smooth-curb-step`) Execute a single-tick Up -> Horizontal -> Settle-Down
    /// micro-sweep so the capsule glides smoothly across a verified curb edge at any
    /// angle (5 deg to 90 deg) without losing horizontal velocity or micro-hopping.
    #[allow(clippy::too_many_arguments)]
    fn try_smooth_curb_step(
        &self,
        world: &CollisionWorld,
        start: DVec3,
        d: DVec3,
        curb: SmoothCurbContact,
        remaining_rise: f64,
        base_into_made: f64,
        queries: &QueryPipeline,
        shape: &Capsule,
        friction_dt: f32,
    ) -> Option<(DVec3, Vec<CharacterCollision>)> {
        let max_step_rise = kerb::STEP_MAX_RISE_M.max(capsule::MAX_STEP_HEIGHT_M);
        let grade_allowance = (d.x.hypot(d.z) * 0.4).min(0.06);
        let up_lift = (remaining_rise + kerb::STEP_CLEARANCE_M + grade_allowance).clamp(
            kerb::STEP_CLEARANCE_M,
            max_step_rise + kerb::STEP_CLEARANCE_M + 0.08,
        );

        let mut step_ctl = self.controller;
        step_ctl.autostep = None;
        step_ctl.snap_to_ground = None;

        // 1. Lift straight up (no slide) to clear the curb edge, respecting ceilings.
        step_ctl.slide = false;
        let pose0 = Pose::from_translation(Vector::new(
            start.x as f32,
            start.y as f32,
            start.z as f32,
        ));
        let mut up_cols = Vec::new();
        let r_up = step_ctl.move_shape(
            0.0,
            queries,
            shape,
            &pose0,
            Vector::new(0.0, up_lift as f32, 0.0),
            |c| up_cols.push(c),
        );
        let mut up_y = f64::from(r_up.translation.y);
        // If `move_shape` stalled at `toi == 0` on an upward-facing step edge (`n.y >= 0`)
        // gripping the lower hemisphere (e.g. a narrow hillside street seam), verify true
        // overhead headroom by casting the upper hemisphere sphere straight up.
        if up_y < remaining_rise && up_cols.iter().all(|c| c.hit.normal1.y >= -0.05) {
            let head_r = (capsule::RADIUS_M - 0.01).max(0.05) as f32;
            let head_center_y = start.y + self.half_extent_y() - f64::from(head_r);
            let head_pose = Pose::from_translation(Vector::new(
                start.x as f32,
                head_center_y as f32,
                start.z as f32,
            ));
            let head_filter = QueryFilter::default().groups(InteractionGroups::new(
                layer::CHARACTER,
                Self::filter(),
                InteractionTestMode::And,
            ));
            let head_shape = Ball::new(head_r);
            let ceiling_hit = world.physics.cast_shape(
                &head_pose,
                Vector::Y,
                &head_shape,
                rapier3d::parry::query::ShapeCastOptions::with_max_time_of_impact(
                    (up_lift + capsule::CONTROLLER_OFFSET_M) as f32,
                ),
                head_filter,
            );
            let clear_up = match ceiling_hit {
                Some((_, hit)) => (f64::from(hit.time_of_impact) - capsule::CONTROLLER_OFFSET_M).max(0.0),
                None => up_lift,
            };
            up_y = up_y.max(clear_up.min(up_lift));
        }
        if !(up_y > 1e-4) {
            return None;
        }

        // 2. Sweep horizontally along the full intended stride at the cleared elevation.
        let lifted = start + DVec3::Y * up_y;
        step_ctl.slide = true;
        let pose1 = Pose::from_translation(Vector::new(
            lifted.x as f32,
            lifted.y as f32,
            lifted.z as f32,
        ));
        let mut step_cols = Vec::new();
        let r_h = step_ctl.move_shape(
            friction_dt,
            queries,
            shape,
            &pose1,
            Vector::new(d.x as f32, 0.0, d.z as f32),
            |c| step_cols.push(c),
        );
        let hx = f64::from(r_h.translation.x);
        let hz = f64::from(r_h.translation.z);
        let new_into = hx * curb.into_x + hz * curb.into_z;
        if !(new_into > base_into_made + 1e-5) {
            return None;
        }
        let after_h = lifted + DVec3::new(hx, 0.0, hz);
        let prisms = world.prisms_near(after_h.x, after_h.z, 2.0);
        if !prisms.is_empty() && self.building_blocked(world, &prisms, after_h) {
            return None;
        }

        // 3. Settle straight down (no slide) onto the curb arc or walkable top so
        //    the lower hemisphere rises smoothly without sliding back into the gutter.
        //    Clamp descent so stepping up a curb can never plunge beneath the starting floor.
        step_ctl.slide = false;
        let pose2 = Pose::from_translation(Vector::new(
            after_h.x as f32,
            after_h.y as f32,
            after_h.z as f32,
        ));
        let mut down_cols = Vec::new();
        let down_dist = -(up_y + 0.04);
        let r_down = step_ctl.move_shape(
            0.0,
            queries,
            shape,
            &pose2,
            Vector::new(0.0, down_dist as f32, 0.0),
            |c| down_cols.push(c),
        );
        if down_cols.is_empty() {
            return None;
        }
        for c in &down_cols {
            if let Some(co) = world.physics.colliders.get(c.handle)
                && co
                    .collision_groups()
                    .memberships
                    .intersects(layer::VEHICLE | layer::BOAT | layer::PEDESTRIAN)
            {
                return None;
            }
        }
        let net_y = up_y + f64::from(r_down.translation.y);
        if net_y > remaining_rise + grade_allowance + 0.02 || net_y < -0.04 {
            return None;
        }
        step_cols.extend(down_cols);
        Some((DVec3::new(hx, net_y, hz), step_cols))
    }

    /// `exteriorBuildingBlocked`.
    fn building_blocked(&self, world: &CollisionWorld, prisms: &[std::sync::Arc<Vec<crate::world::Prism>>], p: DVec3) -> bool {
        let vmin = p.y - self.half_extent_y();
        let vmax = p.y + self.half_extent_y();
        let clearance = capsule::RADIUS_M + capsule::CONTROLLER_OFFSET_M;
        for set in prisms {
            for b in set.iter() {
                // (`--enterable-houses`) a building standing open: its shell's colliders stand for it
                if vmax <= b.base_y || vmin >= b.top_y || world.is_open(b.building) {
                    continue;
                }
                if p.x < b.min[0] - clearance || p.x > b.max[0] + clearance || p.z < b.min[1] - clearance || p.z > b.max[1] + clearance {
                    continue;
                }
                if point_in_ring(p.x, p.z, &b.ring) || distance_to_ring(p.x, p.z, &b.ring) <= clearance {
                    return true;
                }
            }
        }
        false
    }

    /// `limitExteriorBuildingSweep`.
    fn limit_building_sweep(&self, world: &CollisionWorld, d: DVec3) -> (f64, f64, bool) {
        let distance = d.x.hypot(d.z);
        if distance <= 1e-12 {
            return (d.x, d.z, false);
        }
        let prisms = world.prisms_near(self.position.x, self.position.z, distance + 2.0);
        if prisms.is_empty() {
            return (d.x, d.z, false);
        }
        let sample = (capsule::RADIUS_M * 0.5).max(0.025);
        let samples = ((distance / sample).ceil() as usize).max(1);
        let mut previous_t = 0.0;
        for s in 1..=samples {
            let t = s as f64 / samples as f64;
            if !self.building_blocked(world, &prisms, self.position + d * t) {
                previous_t = t;
                continue;
            }
            let (mut low, mut high) = (previous_t, t);
            for _ in 0..14 {
                let mid = (low + high) / 2.0;
                if self.building_blocked(world, &prisms, self.position + d * mid) {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            let safe = (low - capsule::CONTROLLER_OFFSET_M / distance.max(capsule::CONTROLLER_OFFSET_M)).max(0.0);
            return (d.x * safe, d.z * safe, true);
        }
        (d.x, d.z, false)
    }

    fn support_contact(&self, world: &CollisionWorld, planting: bool) -> Option<SoleContact> {
        let reach = capsule::CONTROLLER_OFFSET_M + kerb::GROUND_CONTACT_TOLERANCE_M;
        let origin = self.feet() + DVec3::Y * reach;
        if let Some(hit) = world
            .raycast(origin, DVec3::NEG_Y, 2.0 * reach, Self::filter(), None)
            .filter(|hit| hit.normal.y > 0.5)
        {
            return Some(SoleContact {
                collider: hit.collider,
                point: Vector::from_array(hit.point.as_vec3().to_array()),
                normal: hit.normal,
                edge: false,
            });
        }
        // The middle of the shoe can clear the edge before the rounded sole does.
        if self.support_velocity == DVec3::ZERO && !planting {
            return None;
        }
        let pose = Pose::from_translation(Vector::from_array(
            (self.position + DVec3::Y * reach).as_vec3().to_array(),
        ));
        let filter = QueryFilter::default().groups(InteractionGroups::new(
            layer::CHARACTER,
            Self::filter(),
            InteractionTestMode::And,
        ));
        let (handle, hit) = world.physics.cast_shape(
            &pose,
            Vector::NEG_Y,
            &self.shape(),
            rapier3d::parry::query::ShapeCastOptions::with_max_time_of_impact((2. * reach) as f32),
            filter,
        )?;
        (hit.normal1.y > 0.5).then_some(SoleContact {
            collider: handle,
            point: hit.witness1,
            normal: DVec3::from_array(hit.normal1.to_array().map(f64::from)),
            edge: true,
        })
    }

    pub(crate) fn supporting_body(&self, world: &CollisionWorld) -> Option<RigidBodyHandle> {
        let hit = self.support_contact(world, self.grounded)?;
        world.physics.colliders.get(hit.collider)?.parent()
    }

    /// When the rounded sole lands across two treads, place the resting stance
    /// over its actual contact. A ledge with open space below has no lower tread.
    fn plant_on_tread(&self, world: &CollisionWorld, handle: ColliderHandle, point: Vector) -> DVec3 {
        let feet = self.feet();
        let toward = DVec3::new(f64::from(point.x) - feet.x, 0., f64::from(point.z) - feet.z);
        let distance = toward.length();
        let skin = capsule::CONTROLLER_OFFSET_M;
        let collider = &world.physics.colliders[handle];
        if distance < 1e-6 || distance > capsule::RADIUS_M || collider.parent().is_some()
            || !collider.collision_groups().memberships.contains(layer::STREET)
        {
            return DVec3::ZERO;
        }
        let rise = capsule::MAX_STEP_HEIGHT_M;
        let reach = skin + kerb::GROUND_CONTACT_TOLERANCE_M;
        let inside = toward * (1. + skin / distance);
        let lower = Self::ray_down(world, feet + DVec3::Y * reach, rise + reach);
        let upper = Self::ray_down(world, feet + inside + DVec3::Y * rise, rise + reach);
        let walkable = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
        if let (Some(lo), Some(hi)) = (lower, upper)
            && lo.normal.y >= walkable && hi.normal.y >= walkable
            && feet.y - lo.point.y > reach
            && (hi.point.y - feet.y).abs() <= reach
            && (reach..=rise).contains(&(hi.point.y - lo.point.y))
        {
            return inside.clamp_length_max(tuning::speed::WALK_MPS * tuning::FIXED_STEP_S);
        }
        DVec3::ZERO
    }

    /// Displacement and departure velocity at the point touched by the sole.
    fn moving_floor(
        world: &CollisionWorld,
        handle: ColliderHandle,
        point: Vector,
    ) -> Option<FloorStep> {
        let collider = &world.physics.colliders[handle];
        if !collider
            .collision_groups()
            .memberships
            .intersects(layer::WORLD | layer::STREET | layer::VEHICLE | layer::BOAT)
        {
            return None;
        }
        let handle = collider.parent()?;
        let body = &world.physics.bodies[handle];
        if body.is_fixed() {
            return None;
        }
        let dt = tuning::FIXED_STEP_S as f32;
        let scripted = body.body_type() == RigidBodyType::KinematicPositionBased;
        let velocity = if scripted {
            RigidBodyPosition {
                position: *body.position(),
                next_position: *body.next_position(),
            }
            .interpolate_velocity(dt.recip(), body.local_center_of_mass())
            .velocity_at_point(point, body.center_of_mass())
        } else {
            body.velocity_at_point(point)
        };
        Some(FloorStep {
            body: handle,
            pose: *body.position(),
            point,
            velocity: DVec3::from_array(velocity.to_array().map(f64::from)),
        })
    }

    fn carry(
        &mut self,
        world: &CollisionWorld,
        body: RigidBodyHandle,
        delta: DVec3,
    ) -> (DVec3, bool) {
        if delta == DVec3::ZERO {
            return (DVec3::ZERO, false);
        }
        let (x, z, limited) = self.limit_building_sweep(world, delta);
        let filter = QueryFilter::default()
            .groups(InteractionGroups::new(
                layer::CHARACTER,
                Self::filter(),
                InteractionTestMode::And,
            ))
            .exclude_rigid_body(body);
        let queries = world.physics.query_pipeline_with_filter(filter);
        let mut ctl = self.controller;
        ctl.snap_to_ground = None;
        ctl.autostep = None;
        let pose = Pose::from_translation(Vector::from_array(self.position.as_vec3().to_array()));
        let carried = ctl.move_shape(
            0.0,
            &queries,
            &self.shape(),
            &pose,
            Vector::new(x as f32, delta.y as f32, z as f32),
            |_| {},
        );
        let moved = DVec3::from_array(carried.translation.to_array().map(f64::from));
        self.position += moved;
        (moved, limited)
    }

    /// Carry the body by `delta` (a running escalator's belt, eo-landmarks `Conveyor`), swept against the
    /// world as a moving floor carries it (no snap, no step-up); returns the motion made.
    pub fn ride(&mut self, world: &CollisionWorld, delta: DVec3) -> DVec3 {
        if delta == DVec3::ZERO {
            return DVec3::ZERO;
        }
        let (x, z, _) = self.limit_building_sweep(world, delta);
        let filter = QueryFilter::default().groups(InteractionGroups::new(layer::CHARACTER, Self::filter(), InteractionTestMode::And));
        let queries = world.physics.query_pipeline_with_filter(filter);
        let mut ctl = self.controller;
        ctl.snap_to_ground = None;
        ctl.autostep = None;
        let pose = Pose::from_translation(Vector::from_array(self.position.as_vec3().to_array()));
        let carried = ctl.move_shape(0.0, &queries, &self.shape(), &pose, Vector::new(x as f32, delta.y as f32, z as f32), |_| {});
        let moved = DVec3::from_array(carried.translation.to_array().map(f64::from));
        self.position += moved;
        moved
    }

    /// Advance a standalone controller using the current floor motion.
    pub fn step(
        &mut self,
        world: &CollisionWorld,
        desired_x: f64,
        desired_z: f64,
        apply_gravity: bool,
    ) -> MoveResult {
        let (mut result, floor) =
            self.step_before_physics(world, desired_x, desired_z, apply_gravity);
        if let Some(floor) = floor {
            let body = &world.physics.bodies[floor.body];
            let next = if body.body_type() == RigidBodyType::KinematicPositionBased {
                *body.next_position()
            } else {
                body.predict_position_using_velocity(tuning::FIXED_STEP_S as f32)
            };
            let (motion, limited) = self.carry(world, floor.body, floor.displacement(&next));
            result.moved += motion;
            result.support_motion = motion;
            result.building_limited |= limited;
        }
        result
    }

    /// Resolve the stride on the present floor. Complete the returned floor step
    /// after the shared physics tick so suspension and collision impulses carry the rider.
    pub fn step_before_physics(&mut self, world: &CollisionWorld, desired_x: f64, desired_z: f64, apply_gravity: bool) -> (MoveResult, Option<FloorStep>) {
        let step = tuning::FIXED_STEP_S;
        let was_grounded = self.grounded;
        let planting = desired_x == 0. && desired_z == 0. && self.support_velocity == DVec3::ZERO;
        // The swept capsule can already be bearing weight at a sharp edge
        // while the controller still reports the refused-fall pressure.
        let perched = planting && self.vertical_velocity == -kerb::PERCHED_FALL_PRESS_MPS;
        let contact = if apply_gravity && (was_grounded || perched) { self.support_contact(world, planting) } else { None };
        let harbour = world.harbour.as_ref().filter(|h| h.has_decks());
        let authored = |c: SoleContact| {
            let body = world.physics.colliders.get(c.collider)?.parent()?;
            harbour?.interior_index(body)
        };
        let contact = contact.or_else(|| {
            // On a sloped deck the rounded sole may rest uphill of its centre ray.
            if harbour.is_none() || !apply_gravity || self.vertical_velocity > 0.0 || planting {
                return None;
            }
            self.support_contact(world, true).filter(|&c| authored(c).is_some())
        });
        let floor = contact.filter(|_| was_grounded).and_then(|c| Self::moving_floor(world, c.collider, c.point));
        if !apply_gravity {
            self.support_velocity = DVec3::ZERO;
        } else if contact.is_some() {
            self.support_velocity = floor.as_ref().map_or(DVec3::ZERO, |f| f.velocity);
        }
        let mut support_motion = DVec3::ZERO;
        let mut d = DVec3::new(desired_x, 0.0, desired_z);
        let plant = if planting && let Some(c) = contact.filter(|c| c.edge) {
            self.plant_on_tread(world, c.collider, c.point)
        } else {
            DVec3::ZERO
        };
        d += plant;
        if contact.is_none() {
            support_motion = self.support_velocity * step;
            d += support_motion;
        }
        if apply_gravity {
            let uphill = contact.filter(|&c| {
                self.vertical_velocity <= 0.0
                    && c.normal.y >= capsule::MAX_SLOPE_DEGREES.to_radians().cos()
                    && authored(c).is_some()
            }).map_or(0.0, |c| -d.dot(c.normal) / c.normal.y);
            if uphill > 0.0 {
                // Move along the deck before sweeping the capsule. Projecting each
                // horizontal step up the ramp would repeatedly exhaust its momentum.
                self.vertical_velocity = 0.0;
                d.y += uphill;
            } else {
                self.vertical_velocity -= tuning::GRAVITY_MPS2 * step;
                d.y += self.vertical_velocity * step;
            }
        }
        // On steep walkable mountain slopes (22-45 deg), align a grounded
        // horizontal stride along the slope plane instead of driving the
        // capsule horizontally into the bank with downward gravity. Without
        // this, Rapier's slide projection reduces horizontal progress by
        // cos^2(theta) minus gravity*sin(theta), causing `Momentum::settle` to
        // mistake the slope for a wall and stall walking speed to ~0.1 m/s.
        if was_grounded && apply_gravity && self.vertical_velocity <= 0.0 && d.x.hypot(d.z) > 1e-6 && floor.is_none() {
            let feet = self.feet();
            let walkable_cos = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
            let steep_cos = 22.0_f64.to_radians().cos();
            if let Some(hit) = world.raycast(
                feet + DVec3::Y * 0.05,
                DVec3::NEG_Y,
                0.25,
                layer::WORLD | layer::STREET,
                None,
            ) && hit.normal.y >= walkable_cos
                && hit.normal.y < steep_cos
            {
                let slope_dy = -(d.x * hit.normal.x + d.z * hit.normal.z) / hit.normal.y;
                d.y = if slope_dy >= 0.0 {
                    slope_dy
                } else {
                    slope_dy - 0.002
                };
            }
        }
        let (bx, bz, building_limited) = self.limit_building_sweep(world, d);
        d.x = bx;
        d.z = bz;
        // (the floor under the body: one level, the ground; with decks the
        // ground only where it is under the body, `CollisionWorld::floor_under`.)
        // Guard against vertical cliff teleports: when standing above our own
        // floor and stepping toward a sheer wall/cliff whose floor rises above
        // our capsule centre, clamp to our current floor so Rapier collides and
        // slides against the cliff instead of vaulting vertically up it.
        let cur_floor = world.floor_under(self.position.x, self.position.z, self.position.y);
        let target_ground = world.floor_under(self.position.x + d.x, self.position.z + d.z, self.position.y);
        let clamp_floor = if cur_floor <= self.position.y && target_ground > self.position.y {
            cur_floor
        } else {
            target_ground
        };
        d.y = d.y.max(clamp_floor + self.half_extent_y() - self.position.y);
        // KERB LIP: a perched capsule still driven forward gets one lift, then a cooldown.
        if self.perch_lift_cooldown > 0 {
            self.perch_lift_cooldown -= 1;
        } else if self.perched_steps >= kerb::PERCH_LIFT_AFTER_STEPS && d.x.hypot(d.z) > 1e-4 {
            d.y = d.y.max(kerb::PERCH_STEP_LIFT_M);
            self.vertical_velocity = 0.0;
            self.perch_lifts += 1;
            self.perched_steps = 0;
            self.perch_lift_cooldown = kerb::PERCH_LIFT_COOLDOWN_STEPS;
        }
        // KERB STEP-UP: the lift decided on the previous refused step, straight up.
        let mut kerb_lifting = false;
        if self.kerb_step_lift > 0.0 {
            d = DVec3::new(0.0, d.y.max(self.kerb_step_lift), 0.0);
            self.vertical_velocity = 0.0;
            self.kerb_steps += 1;
            kerb_lifting = true;
            self.kerb_hold_steps = kerb::STEP_HOLD_STEPS;
        } else if self.kerb_hold_steps > 0 {
            self.kerb_hold_steps -= 1;
            if self.kerb_stands_on_top(world, self.position) {
                self.kerb_hold_steps = 0;
            } else if d.y < 0.0 {
                d.y = 0.0;
                self.vertical_velocity = 0.0;
            }
        }
        self.kerb_step_lift = 0.0;

        let ascending = self.vertical_velocity > 0.0;
        let snap = !ascending && !kerb_lifting && self.kerb_hold_steps == 0 && floor.is_none();
        let mut ctl = self.controller;
        if self.smooth_curb_step {
            ctl.autostep = None;
            // Keep Rapier's built-in `snap_to_ground` at the safe legacy reach (`SNAP_TO_GROUND_M`)
            // so a downhill stride across a thin `STREET` trimesh seam on a steep SF hill can
            // never tunnel straight onto the bare terrain heightfield `-0.25 m` below. Deeper
            // curb step-downs (`0.15..=STEP_MAX_RISE_M + STEP_CLEARANCE_M`) are handled below
            // via an explicit `STREET`-first verified settle.
        }
        if planting && contact.is_some() && floor.is_none() {
            // Repeated lateral normal nudges can push a resting sole off its
            // tread. An adjustment of the stance must not climb another riser.
            ctl.normal_nudge_factor = 0.;
            ctl.autostep = None;
        }
        if !snap {
            ctl.snap_to_ground = None;
        }
        let shape = self.shape();
        let start = self.position;
        let pose = Pose::from_translation(Vector::new(start.x as f32, start.y as f32, start.z as f32));
        let mut filter = QueryFilter::default().groups(InteractionGroups::new(layer::CHARACTER, Self::filter(), InteractionTestMode::And));
        // (`--enterable-houses`) inside an open building its own shell carries the body, not the fixed world
        let inside = world.open_at(start.x, start.z).map(|e| e.0);
        let own = |h: ColliderHandle, c: &Collider| inside.is_none_or(|b| world.meets_inside(b, h, c));
        if inside.is_some() {
            filter = filter.predicate(&own);
        }
        let queries = world.physics.query_pipeline_with_filter(filter);
        let mut collisions: Vec<CharacterCollision> = vec![];
        // Resolve the stride against the present floor. With a moving floor we
        // apply its motion separately, so Rapier's kinematic friction needs no time advance.
        let friction_dt = if floor.is_some() { 0.0 } else { step as f32 };
        let r = ctl.move_shape(friction_dt, &queries, &shape, &pose, Vector::new(d.x as f32, d.y as f32, d.z as f32), |c| collisions.push(c));
        let mut moved = DVec3::from_array(r.translation.to_array().map(f64::from));
        let mut sweep_grounded = r.grounded;
        // (`--smooth-curb-step`) When Rapier hits a coplanar floor triangle seam at
        // toi == 0 (sub-mm skin overlap), it can nudge +normal_nudge_factor upward
        // and abort the horizontal stride with zero wall contact. Complete the
        // stride from the nudged pose so flat sidewalks/gutters never stall speed.
        if self.smooth_curb_step
            && !ascending
            && !kerb_lifting
            && plant == DVec3::ZERO
            && !collisions.is_empty()
        {
            let d_horiz = d.x.hypot(d.z);
            let moved_horiz = moved.x.hypot(moved.z);
            let walkable_cos = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
            let all_walkable = collisions.iter().all(|c| {
                let n = c.hit.normal1;
                let len = f64::from(n.length());
                len > 1e-9 && f64::from(n.y) >= walkable_cos * len
            });
            let all_flat = all_walkable
                && collisions.iter().all(|c| {
                    let n = c.hit.normal1;
                    let len = f64::from(n.length());
                    len > 1e-9 && f64::from(n.y) >= 0.95 * len
                });
            let aborted_share = if all_flat { 0.90 } else { 0.25 };
            if d_horiz > 1e-4
                && moved_horiz < d_horiz * aborted_share
                && all_walkable
                && (all_flat || moved.y > 0.0)
            {
                let extra_y = if moved.y > 0.0 {
                    0.0
                } else {
                    capsule::NORMAL_NUDGE_M
                };
                let nudged = start + moved + DVec3::Y * extra_y;
                let pose_n = Pose::from_translation(Vector::new(
                    nudged.x as f32,
                    nudged.y as f32,
                    nudged.z as f32,
                ));
                let rem = Vector::new(
                    (d.x - moved.x) as f32,
                    (d.y.min(0.0) - extra_y) as f32,
                    (d.z - moved.z) as f32,
                );
                let mut retry_cols = Vec::new();
                let mut retry_ctl = ctl;
                retry_ctl.snap_to_ground = None;
                let r2 = retry_ctl.move_shape(friction_dt, &queries, &shape, &pose_n, rem, |c| {
                    retry_cols.push(c);
                });
                let moved2 = DVec3::from_array(r2.translation.to_array().map(f64::from));
                let max_slope_drop = d_horiz * capsule::MAX_SLOPE_DEGREES.to_radians().tan() + 0.03;
                if moved2.x.hypot(moved2.z) > 1e-5
                    && extra_y + moved2.y <= 0.015
                    && extra_y + moved2.y >= -max_slope_drop
                {
                    moved += moved2 + DVec3::Y * extra_y;
                    sweep_grounded |= r2.grounded;
                    collisions = retry_cols;
                }
            }
        }
        let mut smooth_stepped = false;
        if self.smooth_curb_step
            && !ascending
            && !kerb_lifting
            && plant == DVec3::ZERO
            && !collisions.is_empty()
            && d.x.hypot(d.z) > 1e-6
        {
            let feet_y = start.y - self.half_extent_y() - capsule::CONTROLLER_OFFSET_M;
            for curb in smooth_curb_contacts(world, &collisions, d, feet_y) {
                let into_req = d.x * curb.into_x + d.z * curb.into_z;
                let into_made = moved.x * curb.into_x + moved.z * curb.into_z;
                if into_req > 1e-5 && into_made < into_req * 0.85 {
                    if let Some(remaining_rise) = self.probe_smooth_curb_rise(world, start, d, curb)
                        && let Some((step_moved, step_cols)) = self.try_smooth_curb_step(
                            world,
                            start,
                            d,
                            curb,
                            remaining_rise,
                            into_made,
                            &queries,
                            &shape,
                            friction_dt,
                        )
                    {
                        moved = step_moved;
                        collisions = step_cols;
                        smooth_stepped = true;
                        self.last_kerb_rise_m = (remaining_rise * 1000.0).round() / 1000.0;
                        self.kerb_blocked_steps = 0;
                        self.perched_steps = 0;
                        break;
                    }
                }
            }
        }
        // (`--smooth-curb-step`) Verified curb step-down & thin-street-mesh floor guard:
        // 1. When stepping off a walkable curb deeper than `SNAP_TO_GROUND_M` (`0.15 m`) up to
        //    `STEP_MAX_RISE_M + STEP_CLEARANCE_M`, settle cleanly onto the top walkable `STREET`
        //    (or `WORLD` when no street covers `(x, z)`) without an airborne hitch or tunneling
        //    through a thin street trimesh onto bare terrain underneath.
        // 2. If a steep-hill sweep/seam slipped below a walkable `STREET` surface that was at or
        //    below the starting feet height, clamp back up onto that street surface so the capsule
        //    never penetrates the route floor.
        if self.smooth_curb_step && !ascending && !kerb_lifting && floor.is_none() {
            let walkable_cos = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
            let start_feet_y = start.y - self.half_extent_y() - capsule::CONTROLLER_OFFSET_M;
            let end_pos = start + moved;
            let end_feet_y = end_pos.y - self.half_extent_y() - capsule::CONTROLLER_OFFSET_M;
            let max_step_down = kerb::STEP_MAX_RISE_M + kerb::STEP_CLEARANCE_M;
            let ray_origin = DVec3::new(end_pos.x, start_feet_y.max(end_feet_y) + 0.08, end_pos.z);
            let ray_len = (ray_origin.y - end_feet_y).max(0.0) + max_step_down + 0.08;
            let street_hit = world
                .raycast(ray_origin, DVec3::NEG_Y, ray_len, layer::STREET, None)
                .filter(|h| h.normal.y >= walkable_cos && h.point.y <= start_feet_y + 0.06);

            if let Some(sh) = street_hit {
                if end_feet_y < sh.point.y - 0.005 {
                    // Prevent penetration beneath the walkable street surface on steep hills.
                    let target_y = sh.point.y + self.half_extent_y() + capsule::CONTROLLER_OFFSET_M;
                    moved.y = target_y - start.y;
                    sweep_grounded = true;
                } else if was_grounded && !sweep_grounded && !smooth_stepped {
                    let drop = end_feet_y - sh.point.y;
                    if drop > 1e-4 && drop <= max_step_down {
                        let mut down_ctl = ctl;
                        down_ctl.autostep = None;
                        down_ctl.snap_to_ground = None;
                        down_ctl.slide = false;
                        let pose_d = Pose::from_translation(Vector::new(
                            end_pos.x as f32,
                            end_pos.y as f32,
                            end_pos.z as f32,
                        ));
                        let r_d = down_ctl.move_shape(
                            0.0,
                            &queries,
                            &shape,
                            &pose_d,
                            Vector::new(0.0, -(drop as f32), 0.0),
                            |_| {},
                        );
                        let dy = f64::from(r_d.translation.y);
                        let min_y = sh.point.y + self.half_extent_y() + capsule::CONTROLLER_OFFSET_M;
                        let new_y = (end_pos.y + dy).max(min_y);
                        moved.y = new_y - start.y;
                        sweep_grounded = true;
                    }
                }
            } else if was_grounded && !sweep_grounded && !smooth_stepped {
                if let Some(wh) = world
                    .raycast(ray_origin, DVec3::NEG_Y, ray_len, layer::WORLD, None)
                    .filter(|h| h.normal.y >= walkable_cos && h.point.y <= start_feet_y + 0.06)
                {
                    let drop = end_feet_y - wh.point.y;
                    if drop > 1e-4 && drop <= max_step_down {
                        let mut down_ctl = ctl;
                        down_ctl.autostep = None;
                        down_ctl.snap_to_ground = None;
                        down_ctl.slide = false;
                        let pose_d = Pose::from_translation(Vector::new(
                            end_pos.x as f32,
                            end_pos.y as f32,
                            end_pos.z as f32,
                        ));
                        let r_d = down_ctl.move_shape(
                            0.0,
                            &queries,
                            &shape,
                            &pose_d,
                            Vector::new(0.0, -(drop as f32), 0.0),
                            |_| {},
                        );
                        let dy = f64::from(r_d.translation.y);
                        let min_y = wh.point.y + self.half_extent_y() + capsule::CONTROLLER_OFFSET_M;
                        let new_y = (end_pos.y + dy).max(min_y);
                        moved.y = new_y - start.y;
                        sweep_grounded = true;
                    }
                }
            }
        }
        self.pending_ped_pushes.clear();
        if (self.push_pedestrians || !world.dog_bodies.is_empty()) && !collisions.is_empty() {
            // Dynamic dogs always take realistic momentum transfer when bumped; human walkers
            // only when `--npc-interact` (`push_pedestrians`) is active.
            let horiz_vel = Vector::new((d.x / step) as f32, 0.0, (d.z / step) as f32);
            let horiz_speed = horiz_vel.length();
            if horiz_speed > 0.25 {
                let move_dir = horiz_vel / horiz_speed;
                for c in &collisions {
                    let col = &world.physics.colliders[c.handle];
                    if !col.collision_groups().memberships.contains(layer::PEDESTRIAN) {
                        continue;
                    }
                    let is_dog = world.dog_bodies.contains_collider(c.handle);
                    if !is_dog && (!self.push_pedestrians || horiz_speed <= 0.45) {
                        continue;
                    }
                    if let Some(bh) = col.parent().filter(|&bh| world.physics.bodies[bh].is_dynamic()) {
                        let outward = Vector::new(-c.hit.normal1.x, 0.0, -c.hit.normal1.z);
                        let push_dir = (outward * 0.65 + move_dir * 0.35).normalize_or_zero();
                        if push_dir.length_squared() > 1e-4 {
                            self.pending_ped_pushes.push((c.handle, bh, push_dir, horiz_speed));
                        }
                    }
                }
            }
        }
        if ascending && moved.y < d.y {
            // Lose the inward component of a jump on the actual underside.
            // A moving ceiling constrains velocity relative to its contact point.
            let velocity = Vector::from_array((d / step).as_vec3().to_array());
            let mut vertical = self.vertical_velocity;
            for c in &collisions {
                let normal = c.hit.normal1;
                if normal.y >= 0.0 { continue; }
                let surface = world.physics.colliders[c.handle].parent()
                    .map_or(Vector::ZERO, |body| world.physics.bodies[body].velocity_at_point(c.hit.witness1));
                let inward = (velocity - surface).dot(normal).min(0.0);
                vertical = vertical.min(self.vertical_velocity - f64::from(inward * normal.y));
            }
            self.vertical_velocity = vertical;
        }
        self.position += moved;
        // The sweep can still report the departure surface on the first jump tick.
        self.grounded = (sweep_grounded || smooth_stepped) && !ascending;
        if self.smooth_curb_step && !self.grounded && was_grounded && !ascending && floor.is_none() {
            // When descending a curb edge, the capsule side can graze the edge a few mm
            // above flat pavement so Rapier reports a steep contact normal. Confirm
            // whether walkable pavement is directly beneath the sole.
            let walkable_cos = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
            let reach = self.half_extent_y()
                + capsule::CONTROLLER_OFFSET_M
                + kerb::GROUND_CONTACT_TOLERANCE_M;
            if let Some(hit) = world.raycast(
                self.position,
                DVec3::NEG_Y,
                reach,
                layer::WORLD | layer::STREET,
                None,
            ) && hit.normal.y >= walkable_cos
            {
                self.grounded = true;
            }
        }
        if self.grounded && self.vertical_velocity < 0.0 {
            self.vertical_velocity = 0.0;
        } else if !self.grounded && self.vertical_velocity < -kerb::PERCHED_FALL_PRESS_MPS && d.y < 0.0 && moved.y > d.y * 0.25 {
            // A fall the world refuses is not a fall: keep only a light press.
            self.vertical_velocity = -kerb::PERCHED_FALL_PRESS_MPS;
            // A triangle seam can refuse gravity while the full horizontal
            // stride succeeds. Only a blocked stride can build up a curb lift.
            let requested = d.x * d.x + d.z * d.z;
            if requested > 1e-8 && moved.x * d.x + moved.z * d.z < requested * kerb::STEP_REFUSED_SHARE {
                self.perched_steps += 1;
            } else {
                self.perched_steps = 0;
            }
        } else if self.grounded || moved.y <= d.y * 0.25 {
            self.perched_steps = 0;
        }
        if !self.smooth_curb_step && !ascending && !kerb_lifting && plant == DVec3::ZERO && !collisions.is_empty() {
            let feet_y = start.y - self.half_extent_y() - capsule::CONTROLLER_OFFSET_M;
            let toward = kerb_contact_toward(world, &collisions, d, feet_y);
            let into = toward.map(|t| d.x * t.0 + d.z * t.1).unwrap_or(0.0);
            let made = toward.map(|t| moved.x * t.0 + moved.z * t.1).unwrap_or(0.0);
            let refused = toward.is_some() && into > 1e-4 && made < into * kerb::STEP_REFUSED_SHARE;
            let rise = if refused { toward.and_then(|t| self.probe_kerb_rise(world, start, t.0, t.1)) } else { None };
            self.kerb_blocked_steps = if rise.is_none() { 0 } else { self.kerb_blocked_steps + 1 };
            if let Some(rise) = rise {
                if self.kerb_blocked_steps >= kerb::STEP_AFTER_BLOCKED_STEPS {
                    self.kerb_step_lift = rise + kerb::STEP_CLEARANCE_M;
                    self.last_kerb_rise_m = (rise * 1000.0).round() / 1000.0;
                    self.kerb_blocked_steps = 0;
                }
            }
        } else {
            self.kerb_blocked_steps = 0;
        }
        if was_grounded && !self.grounded {
            self.vertical_velocity += self.support_velocity.y;
            self.support_velocity.y = 0.0;
        }
        (MoveResult { moved, grounded: self.grounded, support_motion, building_limited, kerb_lift: kerb_lifting }, floor)
    }

    /// Apply the shoves queued during `step_before_physics` to dynamic dog bodies (realistic
    /// mass-based momentum transfer) and (`--npc-interact`) walkers' dynamic bodies.
    pub fn apply_pedestrian_pushes(&mut self, world: &mut CollisionWorld) {
        for (col_handle, body_handle, push_dir, horiz_speed) in self.pending_ped_pushes.drain(..) {
            if world.dog_bodies.contains_collider(col_handle) {
                world.dog_bodies.apply_player_bump(&mut world.physics, col_handle, body_handle, push_dir, horiz_speed);
                continue;
            }
            if let Some(body) = world.physics.bodies.get_mut(body_handle) {
                if body.is_dynamic() {
                    let mass = body.mass().max(40.0);
                    let dv = (horiz_speed * 0.42).clamp(0.55, 2.6);
                    body.apply_impulse(push_dir * (mass * dv), true);
                }
            }
            world.walking_bodies.record_player_contact(col_handle, horiz_speed);
        }
    }
}

/// `kerbContactToward`: the horizontal direction of the kerb face the sweep
/// presses into most, or None. Vehicles are never kerbs.
fn kerb_contact_toward(world: &CollisionWorld, contacts: &[CharacterCollision], desired: DVec3, feet_y: f64) -> Option<(f64, f64)> {
    let length = desired.x.hypot(desired.z);
    if !(length > 1e-6) {
        return None;
    }
    let walkable_cos = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
    let mut best: Option<(f64, f64, f64)> = None;
    for c in contacts {
        let Some(co) = world.physics.colliders.get(c.handle) else {
            continue;
        };
        if co.collision_groups().memberships.intersects(layer::VEHICLE | layer::BOAT | layer::PEDESTRIAN) {
            continue;
        }
        let n = c.hit.normal1;
        let (nx, ny, nz) = (n.x as f64, n.y as f64, n.z as f64);
        let rise = c.hit.witness1.y as f64 - feet_y;
        if !(-0.02..=kerb::STEP_MAX_RISE_M + 0.04).contains(&rise) {
            continue;
        }
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if !(len > 1e-9) {
            continue;
        }
        // Walkable hillsides (<= MAX_SLOPE_DEGREES) and heightfield terrain banks
        // are slopes, not vertical street kerbs; treating them as kerbs triggers
        // false kerb-lift hops and disables `snap_to_ground` on 20-45 deg grades.
        if ny >= walkable_cos * len || (co.shape().as_heightfield().is_some() && ny >= 0.5 * len) {
            continue;
        }
        let h = nx.hypot(nz);
        if !(h > 0.3 * len) {
            continue;
        }
        let (mut tx, mut tz) = (nx / h, nz / h);
        if tx * desired.x + tz * desired.z < 0.0 {
            tx = -tx;
            tz = -tz;
        }
        let along = (tx * desired.x + tz * desired.z) / length;
        if along < 0.3 || best.map(|b| along <= b.2).unwrap_or(false) {
            continue;
        }
        best = Some((tx, tz, along));
    }
    best.map(|b| (b.0, b.1))
}

/// (`--smooth-curb-step`) Candidate curb/step contacts opposing `desired`, including
/// shallow grazing approaches down to ~2.3 deg (`sin >= 0.04`). Vehicles, boats,
/// pedestrians, and heightfield slopes are never kerbs.
fn smooth_curb_contacts(
    world: &CollisionWorld,
    contacts: &[CharacterCollision],
    desired: DVec3,
    feet_y: f64,
) -> Vec<SmoothCurbContact> {
    let length = desired.x.hypot(desired.z);
    if !(length > 1e-6) {
        return Vec::new();
    }
    let walkable_cos = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
    let mut out: Vec<SmoothCurbContact> = Vec::new();
    for c in contacts {
        let Some(co) = world.physics.colliders.get(c.handle) else {
            continue;
        };
        if co
            .collision_groups()
            .memberships
            .intersects(layer::VEHICLE | layer::BOAT | layer::PEDESTRIAN)
        {
            continue;
        }
        let n = c.hit.normal1;
        let (nx, ny, nz) = (f64::from(n.x), f64::from(n.y), f64::from(n.z));
        let witness = DVec3::new(
            f64::from(c.hit.witness1.x),
            f64::from(c.hit.witness1.y),
            f64::from(c.hit.witness1.z),
        );
        let rise = witness.y - feet_y;
        let max_step_rise = kerb::STEP_MAX_RISE_M.max(capsule::MAX_STEP_HEIGHT_M);
        if !(-0.03..=max_step_rise + 0.05).contains(&rise) {
            continue;
        }
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if !(len > 1e-9) {
            continue;
        }
        let normal_y = ny / len;
        if co.shape().as_heightfield().is_some() && normal_y >= 0.5 {
            continue;
        }
        let h = nx.hypot(nz);
        if !(h > 0.08 * len) {
            continue;
        }
        let (into_x, into_z) = (-nx / h, -nz / h);
        let along = (into_x * desired.x + into_z * desired.z) / length;
        if along < 0.04 {
            continue;
        }
        // Deduplicate near-identical face normals so a multi-triangle curb seam is probed once.
        let dup = out.iter_mut().find(|existing| {
            existing.into_x * into_x + existing.into_z * into_z > 0.98
                && (existing.witness.y - witness.y).abs() < 0.03
        });
        let cand = SmoothCurbContact { into_x, into_z, witness, normal_y, along };
        if let Some(existing) = dup {
            if cand.normal_y < existing.normal_y {
                *existing = cand;
            }
        } else {
            out.push(cand);
        }
    }
    // Prefer steep curb contacts (< walkable_cos) first, then strongest alignment with travel.
    out.sort_by(|a, b| {
        let a_steep = a.normal_y < walkable_cos;
        let b_steep = b.normal_y < walkable_cos;
        b_steep
            .cmp(&a_steep)
            .then_with(|| b.along.total_cmp(&a.along))
    });
    out
}
