//! Boxes lying in the world that are solid while they are named: a car part that came off and
//! lies still (eo-app car_strike.rs). Fixed bodies of the world layer, so a car hits or drives
//! over them as it does a kerb.

use crate::world::{CollisionWorld, layer};
use glam::{DQuat, DVec3};
use rapier3d::prelude::*;
use std::collections::BTreeMap;

#[derive(Debug, Default)]
pub struct LooseBoxes(BTreeMap<u64, ColliderHandle>);

impl LooseBoxes {
    /// Make exactly `boxes` (name, centre, turn, half sizes) solid. A name kept keeps its place.
    pub fn sync(&mut self, world: &mut CollisionWorld, boxes: impl IntoIterator<Item = (u64, DVec3, DQuat, DVec3)>) {
        let mut wanted = BTreeMap::new();
        for (name, at, turn, half) in boxes {
            wanted.insert(name, (at, turn, half));
        }
        self.0.retain(|name, collider| {
            let kept = wanted.contains_key(name);
            if !kept {
                world.physics.remove_collider(*collider);
            }
            kept
        });
        for (name, (at, turn, half)) in wanted {
            self.0.entry(name).or_insert_with(|| {
                let (at, turn, half) = (at.as_vec3(), turn.as_quat(), half.as_vec3());
                let collider = ColliderBuilder::cuboid(half.x, half.y, half.z)
                    .position(Pose::from_parts(Vector::new(at.x, at.y, at.z), Rotation::from_array(turn.to_array())))
                    .friction(0.6)
                    .collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And))
                    .build();
                world.physics.insert_collider(collider, None)
            });
        }
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
