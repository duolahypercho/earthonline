//! Kinematic chassis for nearby traffic in local play.

use std::collections::BTreeMap;

use glam::DVec3;
use rapier3d::prelude::*;

use crate::vehicle::{Cabin, VehicleSpec, chassis_shape};
use crate::world::{CollisionWorld, layer};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrafficChassis {
    /// Proxy for an actor without a measured mesh, or for a parked catalogue body.
    Class { length: f32, width: f32 },
    /// Chassis bounds and wheel placement in metres relative to the drawn road datum.
    /// `cabin`: the body's own (`--car-body-shape`), for a car that is not a box to its roof.
    Mesh { min: glam::Vec3, max: glam::Vec3, wheels: [[f32; 2]; 4], wheel_radius: f32, cabin: Option<Cabin> },
}

impl TrafficChassis {
    pub fn length(self) -> f32 {
        match self {
            Self::Class { length, .. } => length,
            Self::Mesh { min, max, .. } => max.z - min.z,
        }
    }

    pub(crate) fn cabin(self) -> Option<Cabin> {
        match self {
            Self::Class { .. } => None,
            Self::Mesh { cabin, .. } => cabin,
        }
    }

    /// Centre and half extents of the contact box, relative to the road datum.
    pub(crate) fn road_box(self, spec: &VehicleSpec) -> (DVec3, DVec3) {
        match self {
            Self::Class { length, width } => (
                DVec3::Y * ((spec.sill_y + spec.height) / 2.0),
                DVec3::new(width as f64, spec.height - spec.sill_y, length as f64) / 2.0,
            ),
            Self::Mesh { min, max, .. } => {
                let mut min = min.as_dvec3();
                let max = max.as_dvec3();
                if min.y <= 0.0 {
                    min.y = spec.sill_y.min(max.y / 2.0);
                }
                ((min + max) / 2.0, (max - min) / 2.0)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct TrafficPose {
    pub id: u64,
    pub datum: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub chassis: TrafficChassis,
}

#[derive(Default)]
pub struct TrafficBodies {
    bodies: BTreeMap<u64, (RigidBodyHandle, TrafficChassis, u64)>,
    generation: u64,
}

impl TrafficBodies {
    /// Test and commit a local handoff while the old traffic chassis and the
    /// proposed player chassis occupy the same space. Keep the original
    /// collidable if the driver door or the walk to it is blocked. `accept`
    /// answers with the index in `Player::vehicles` of the car that takes its
    /// place, or None; the car's crash record (`--car-damage`) moves to it.
    pub fn handoff(&mut self, world: &mut CollisionWorld, id: u64, accept: impl FnOnce(&mut CollisionWorld) -> Option<usize>) -> bool {
        let body = world.contact_traffic.body(id).or_else(|| self.bodies.get(&id).map(|b| b.0));
        let model = world.contact_traffic.cars().find(|&(key, _, _)| key == id).map(|(_, _, model)| model);
        let mut groups = Vec::new();
        if let Some(body) = body.and_then(|h| world.physics.bodies.get(h)) {
            for &handle in body.colliders() {
                let collider = &mut world.physics.colliders[handle];
                groups.push((handle, collider.collision_groups()));
                collider.set_collision_groups(InteractionGroups::none());
            }
        }
        let accepted = accept(world);
        if let Some(index) = accepted {
            if let Some(h) = world.contact_traffic.take_body(id) {
                world.physics.remove_body(h);
            }
            if let Some((h, _, _)) = self.bodies.remove(&id) {
                world.physics.remove_body(h);
            }
            world.damage.adopt(id, index, model);
        } else {
            for (handle, previous) in groups {
                world.physics.colliders[handle].set_collision_groups(previous);
            }
        }
        accepted.is_some()
    }

    /// Apply a batch from the traffic clock. A discontinuity starts a new
    /// collider, so a camera cut cannot sweep a chassis across the player.
    pub fn sync(
        &mut self,
        world: &mut CollisionWorld,
        poses: impl IntoIterator<Item = TrafficPose>,
    ) {
        self.generation += 1;
        let spec = VehicleSpec::sedan();
        for car in poses {
            let rot = Rotation::from_rotation_y(car.yaw) * Rotation::from_rotation_x(-car.pitch);
            let (offset, half) = car.chassis.road_box(&spec);
            let centre = Vector::from_array(car.datum) + rot * Vector::from_array(offset.as_vec3().to_array());
            let pose = Pose::from_parts(centre, rot);
            if let Some((handle, chassis, generation)) = self.bodies.get_mut(&car.id) {
                let body = &mut world.physics.bodies[*handle];
                if *chassis == car.chassis && (body.translation() - centre).length() < car.chassis.length() / 2.0 {
                    body.set_next_kinematic_position(pose);
                    *generation = self.generation;
                    continue;
                }
                world.physics.remove_body(*handle);
            }
            let body = world.physics.insert_body(
                RigidBodyBuilder::kinematic_position_based()
                    .pose(pose)
                    .build(),
            );
            let collider = ColliderBuilder::new(chassis_shape(offset, half, car.chassis.cabin()))
                .collision_groups(InteractionGroups::new(
                    layer::VEHICLE,
                    layer::VEHICLE | layer::CHARACTER | layer::PEDESTRIAN,
                    InteractionTestMode::And,
                ))
                .build();
            world.physics.insert_collider(collider, Some(body));
            self.bodies.insert(car.id, (body, car.chassis, self.generation));
        }
        self.bodies.retain(|_, (body, _, generation)| {
            if *generation == self.generation {
                true
            } else {
                world.physics.remove_body(*body);
                false
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::DVec3;

    use super::*;
    use crate::{BuildingSet, GroundProvider, Player, StepInput};

    #[test]
    fn a_local_driver_hits_a_traffic_chassis_and_can_drive_on_after_it_leaves() {
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 {
                0.0
            }
        }
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 60.0);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
        player.enter_vehicle(car);
        let driveway = TrafficPose {
            id: 1,
            datum: [0.0, 0.0, 14.0],
            yaw: 0.0,
            pitch: 0.0,
            chassis: TrafficChassis::Class { length: 5.0, width: 2.0 },
        };
        let mut traffic = TrafficBodies::default();
        traffic.sync(&mut world, [driveway]);
        let input = StepInput {
            throttle: 1.0,
            ..Default::default()
        };
        for _ in 0..180 {
            player.fixed_step(&mut world, &input);
        }
        let stopped = player.vehicles[car].datum(&world).z;
        assert!(
            (8.0..10.0).contains(&stopped),
            "player front should reach the traffic car, z = {stopped}"
        );
        traffic.sync(&mut world, []);
        for _ in 0..120 {
            player.fixed_step(&mut world, &input);
        }
        assert!(player.vehicles[car].datum(&world).z > 15.0);
    }

    #[test]
    fn rounded_chassis_collider_matches_outer_bounds_and_rejects_corner_air_grazing() {
        use crate::vehicle::Vehicle;

        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 {
                0.0
            }
        }
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 60.0);

        // Tight body bounds (excluding side-mirror overhang: 1.88 m wide, 4.84 m long,
        // asymmetric longitudinal overhang).
        let min = glam::Vec3::new(-0.94, 0.22, -2.38);
        let max = glam::Vec3::new(0.94, 1.44, 2.46);
        let chassis = TrafficChassis::Mesh {
            min,
            max,
            wheels: [[0.78, 1.45], [-0.78, 1.45], [0.78, -1.35], [-0.78, -1.35]],
            wheel_radius: 0.34,
            cabin: None,
        };
        let mut traffic = TrafficBodies::default();
        traffic.sync(
            &mut world,
            [TrafficPose {
                id: 7,
                datum: [0.0, 0.0, 0.0],
                yaw: 0.0,
                pitch: 0.0,
                chassis,
            }],
        );
        let (handle, _, _) = traffic.bodies[&7];
        let collider_handle = world.physics.bodies[handle].colliders()[0];
        let collider = &world.physics.colliders[collider_handle];
        let round = collider
            .shape()
            .as_round_cuboid()
            .expect("traffic collider must be a RoundCuboid");
        assert!(round.border_radius >= 0.14 && round.border_radius <= 0.18);
        let aabb = collider.shape().compute_local_aabb();
        let half_extents = aabb.half_extents();
        let expected_half = ((max - min) * 0.5).to_array();
        for axis in 0..3 {
            assert!(
                (half_extents[axis] - expected_half[axis]).abs() < 1e-4,
                "axis {axis}: outer half {} != measured {}",
                half_extents[axis],
                expected_half[axis]
            );
        }

        // Empty corner air inside the sharp AABB corner (within 2 cm of the square corner)
        // must NOT trigger a phantom hit against the rounded bumper corner.
        let corner_air = Vector::new(max.x - 0.015, (min.y + max.y) * 0.5, max.z - 0.015);
        assert!(
            !collider.shape().contains_point(collider.position(), corner_air),
            "sharp square corner air must not collide"
        );
        // Mirror-air outside the trimmed body width (where an un-trimmed 2.18 m AABB
        // previously placed solid hitbox) must not collide.
        let mirror_air = Vector::new(1.04, (min.y + max.y) * 0.5, max.z - 0.30);
        assert!(
            !collider.shape().contains_point(collider.position(), mirror_air),
            "mirror-air beside bumper must not collide"
        );
        // Actual bumper face at x = 0 must still register contact right up to max.z.
        let bumper_center = Vector::new(0.0, (min.y + max.y) * 0.5, max.z - 0.01);
        assert!(
            collider.shape().contains_point(collider.position(), bumper_center),
            "center bumper face must collide"
        );

        // Verify Vehicle::spawn_with_bounds sizes a player vehicle collider to the exact
        // road-datum mesh bounds (including asymmetric z offset).
        let mut player_car = Vehicle::spawn_with_bounds(
            &mut world,
            VehicleSpec::sedan(),
            DVec3::new(10.0, 0.0, 0.0),
            0.0,
            min,
            max,
        );
        let pc = &world.physics.colliders[player_car.collider];
        assert!(pc.shape().as_round_cuboid().is_some());
        let world_aabb = pc.compute_aabb();
        assert!((world_aabb.mins.x - (10.0 + min.x)).abs() < 1e-3);
        assert!((world_aabb.maxs.x - (10.0 + max.x)).abs() < 1e-3);
        assert!((world_aabb.mins.z - min.z).abs() < 1e-3);
        assert!((world_aabb.maxs.z - max.z).abs() < 1e-3);

        // Verify fit_chassis_bounds resizes an existing vehicle collider in place.
        let narrower_min = glam::Vec3::new(-0.88, 0.20, -2.10);
        let narrower_max = glam::Vec3::new(0.88, 1.44, 2.10);
        assert!(player_car.fit_chassis_bounds(&mut world, narrower_min, narrower_max));
        let fitted = world.physics.colliders[player_car.collider].compute_aabb();
        assert!((fitted.maxs.x - fitted.mins.x - 1.76).abs() < 1e-3);
        assert!((fitted.maxs.z - fitted.mins.z - 4.20).abs() < 1e-3);
    }
}
