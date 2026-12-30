use glam::{DQuat, DVec3};
use rapier3d::prelude::*;

use super::{Mode, Player, StepInput};
use crate::camera::DriveCamera;
use crate::character::Character;
use crate::harbour::{BoatPose, DeckPose, Motor};
use crate::swim;
use crate::tuning::{VEHICLE_INTERACT_RANGE_M, capsule};
use crate::world::{CollisionWorld, layer};

const ACCESS_SPEED_MPS: f64 = 1.5;
const ACCESS_VERTICAL_M: f64 = 2.5;
const ACCESS_PATH_RADIUS_M: f64 = 0.2;
const EXIT_CLEARANCE_M: f64 = 0.25;
const STATION_REACH_M: f64 = 1.15;
const STATION_HEIGHT_M: f64 = 0.65;

#[derive(Clone, Copy)]
enum Access {
    Board(DVec3),
    Helm,
    Leave(DVec3),
}

/// Destination selected by the same collision checks as the F interaction.
/// Deck and helm targets move with the hull. A shore target stays in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoardingTarget {
    Deck(DVec3),
    Helm(DVec3),
    Shore(DVec3),
}

fn heading(boat: &DeckPose) -> f64 {
    let bow = boat.rotation * DVec3::Z;
    bow.x.atan2(bow.z)
}

fn deck(boat: &DeckPose) -> DVec3 {
    boat.position + boat.rotation * DVec3::Y * boat.hull.freeboard()
}

fn upright(boat: &DeckPose) -> bool {
    (boat.rotation * DVec3::Y).y >= capsule::MAX_SLOPE_DEGREES.to_radians().cos()
}

fn accessible(boat: &DeckPose) -> bool {
    upright(boat) && boat.velocity.x.hypot(boat.velocity.z) <= ACCESS_SPEED_MPS
}

fn path_clear(world: &CollisionWorld, from: DVec3, to: DVec3, exclude: Option<RigidBodyHandle>) -> bool {
    let delta = to - from;
    let distance = delta.length();
    distance <= f64::EPSILON
        || world.sphere_cast(
            from,
            delta / distance,
            distance,
            ACCESS_PATH_RADIUS_M,
            Character::filter(),
            exclude,
        ).is_none()
}

fn station_in_reach(local: DVec3, mark: DVec3) -> bool {
    let d = local - mark;
    d.x.hypot(d.z) <= STATION_REACH_M && d.y.abs() <= STATION_HEIGHT_M
}

impl Player {
    /// The local harbour boat this player is currently piloting.
    pub fn piloted_boat(&self, world: &CollisionWorld) -> Option<BoatPose> {
        let Mode::Boating(index) = self.mode else { return None };
        world.harbour.as_ref()?.boat(&world.physics, index)
    }

    /// The authored boat supporting the player while walking or standing aboard.
    pub fn aboard_boat(&self, world: &CollisionWorld) -> Option<usize> {
        let harbour = world.harbour.as_ref()?;
        if self.mode != Mode::OnFoot || self.lift.is_some() || !harbour.has_decks() {
            return None;
        }
        harbour.interior_index(self.character.supporting_body(world)?)
    }

    fn boat_entry_distance(&self, world: &CollisionWorld, boat: &DeckPose) -> Option<f64> {
        if !accessible(boat) {
            return None;
        }
        let local = boat.rotation.inverse() * (self.character.feet() - boat.position);
        let near = DVec3::new(
            local.x.clamp(-boat.hull.beam * 0.5, boat.hull.beam * 0.5),
            boat.hull.freeboard(),
            local.z.clamp(-boat.hull.loa * 0.5, boat.hull.loa * 0.5),
        );
        let distance = (local.x - near.x).hypot(local.z - near.z);
        let center = boat.position + boat.rotation * near + DVec3::Y * self.character.half_extent_y();
        (distance <= VEHICLE_INTERACT_RANGE_M
            && (local.y - near.y).abs() <= ACCESS_VERTICAL_M
            && path_clear(world, self.character.position, center, Some(boat.body))).then_some(distance)
    }

    fn boarding_distance(&self, world: &CollisionWorld, boat: &DeckPose, mark: DVec3) -> Option<(f64, DVec3)> {
        let local = boat.rotation.inverse() * (self.character.feet() - boat.position);
        let delta = local - mark;
        let distance = delta.x.hypot(delta.z);
        // Side gates and stern recovery steps are approached from the water or dock.
        let (outward, _) = boat.hull.station_outward(mark);
        let outside = delta.dot(outward) >= -capsule::RADIUS_M;
        if !outside || distance > VEHICLE_INTERACT_RANGE_M || delta.y.abs() > ACCESS_VERTICAL_M {
            return None;
        }
        let feet = boat.point(mark);
        let from = self.character.position;
        let center = self.boat_standing_center(feet);
        let exclude = Some(boat.body);
        if !self.boat_feet_clear(world, feet) {
            return None;
        }
        if path_clear(world, from, center, exclude) {
            return Some((distance, feet));
        }
        // A swimmer can climb up beside the gate before moving inboard.
        // Keep the staging movement clear of docks, roofs and neighboring hulls.
        let raised = from.with_y(center.y);
        (raised.y > from.y && self.is_swimming(world)
            && path_clear(world, from, raised, exclude)
            && path_clear(world, raised, center, exclude)).then_some((distance, feet))
    }

    pub fn boat_hint(&self, world: &CollisionWorld) -> Option<(usize, DVec3, &'static str)> {
        let (i, access) = self.available_boat(world)?;
        let (at, label) = match access {
            Access::Board(at) => (at, "Board"),
            Access::Leave(at) => (at, "Step ashore"),
            Access::Helm => (Self::helm_feet(world, i)?.1 + DVec3::Y, "Take helm"),
        };
        Some((i, at, label))
    }

    fn boat_access(&self, world: &CollisionWorld) -> Option<(usize, Access)> {
        let access = self.available_boat(world)?;
        self.mount_target.is_none_or(|t| t == super::MountTarget::Boat(access.0)).then_some(access)
    }

    fn available_boat(&self, world: &CollisionWorld) -> Option<(usize, Access)> {
        let harbour = world.harbour.as_ref()?;
        if self.mode != Mode::OnFoot || self.lift.is_some() {
            return None;
        }
        if let Some(index) = self.aboard_boat(world) {
            let boat = harbour.deck_boat(&world.physics, index).filter(upright)?;
            let interior = harbour.interior(index)?;
            let local = boat.rotation.inverse() * (self.character.feet() - boat.position);
            if let Some(helm) = interior.helm
                && station_in_reach(local, helm)
                && self.boat_feet_clear(world, boat.point(helm))
                && path_clear(world, self.character.position, boat.point(helm) + DVec3::Y * self.character.half_extent_y(), None)
            {
                return Some((index, Access::Helm));
            }
            if !accessible(&boat) {
                return None;
            }
            let yaw = heading(&boat);
            let flat = DQuat::from_rotation_y(yaw);
            let clearance = capsule::RADIUS_M + EXIT_CLEARANCE_M;
            let stations: Vec<_> = interior.boarding.iter().copied()
                .filter(|&mark| station_in_reach(local, mark))
                .flat_map(|mark| {
                    let (outward, half_span) = boat.hull.station_outward(mark);
                    let gap = (half_span - mark.dot(outward)).max(0.0) + clearance;
                    let edge = boat.point(mark) + flat * outward * gap;
                    [edge, edge + flat * outward * 0.9]
                }).collect();
            return self.boat_exit(world, &boat, &stations).map(|feet| (index, Access::Leave(feet)));
        }

        harbour.boardable_indices()
            .filter_map(|index| {
                let boat = harbour.deck_boat(&world.physics, index).filter(accessible)?;
                let Some(interior) = harbour.interior(index) else {
                    return Some((index, self.boat_entry_distance(world, &boat)?, Access::Helm));
                };
                let (distance, feet) = interior.boarding.iter().copied()
                    .filter_map(|mark| self.boarding_distance(world, &boat, mark))
                    .min_by(|(a, _), (b, _)| a.total_cmp(b))?;
                let action = if boat.motor == Some(Motor::Jet) { Access::Helm } else { Access::Board(feet) };
                Some((index, distance, action))
            })
            .min_by(|(a, da, _), (b, db, _)| da.total_cmp(db).then(a.cmp(b)))
            .map(|(index, _, action)| (index, action))
    }

    /// The boat affected by the next boarding, helm or disembarking action.
    pub fn nearby_boat(&self, world: &CollisionWorld) -> Option<usize> {
        self.boat_access(world).map(|(index, _)| index)
    }

    pub fn boarding_target(&self, world: &CollisionWorld) -> Option<(usize, BoardingTarget)> {
        if let Mode::Boating(i) = self.mode { return Some((i, self.helm_exit(world, i)?)); }
        let (i, access) = self.boat_access(world)?;
        let boat = world.harbour.as_ref()?.deck_boat(&world.physics, i)?;
        let local = |point| boat.rotation.inverse() * (point - boat.position);
        let target = match access {
            Access::Board(at) => BoardingTarget::Deck(local(at)),
            Access::Helm => BoardingTarget::Helm(local(Self::helm_feet(world, i)?.1)),
            Access::Leave(at) => BoardingTarget::Shore(at),
        };
        Some((i, target))
    }

    /// Recheck reach, hull, station and clearance before handing over the controls.
    pub fn finish_boarding(&mut self, world: &mut CollisionWorld, i: usize, planned: BoardingTarget) -> bool {
        let Some((now, target)) = self.boarding_target(world) else { return false };
        let same = match (planned, target) {
            (BoardingTarget::Deck(a), BoardingTarget::Deck(b)) |
            (BoardingTarget::Helm(a), BoardingTarget::Helm(b)) => a.distance(b) < 0.05,
            (BoardingTarget::Shore(a), BoardingTarget::Shore(b)) => a.distance(b) < 0.65,
            _ => false,
        };
        i == now && same && if self.mode == Mode::Boating(i) { self.try_leave_boat(world) } else { self.try_board_boat(world) }
    }

    pub fn try_board_boat(&mut self, world: &mut CollisionWorld) -> bool {
        let Some((index, action)) = self.boat_access(world) else { return false };
        match action {
            Access::Helm => self.take_helm(world, index),
            Access::Board(feet) | Access::Leave(feet) => {
                self.leave_vehicle(feet, self.yaw);
                true
            }
        }
    }

    /// Take the helm of a specified boat when its deck is in reach.
    pub fn try_board_boat_id(&mut self, world: &mut CollisionWorld, index: usize) -> bool {
        if self.mode != Mode::OnFoot || self.lift.is_some() {
            return false;
        }
        let Some(harbour) = world.harbour.as_ref() else { return false };
        let Some(boat) = harbour.deck_boat(&world.physics, index).filter(accessible) else {
            return false;
        };
        let in_reach = if let Some(interior) = harbour.interior(index) {
            let local = boat.rotation.inverse() * (self.character.feet() - boat.position);
            interior.helm.is_some_and(|helm| station_in_reach(local, helm))
        } else {
            self.boat_entry_distance(world, &boat).is_some()
        };
        in_reach && self.take_helm(world, index)
    }

    fn take_helm(&mut self, world: &mut CollisionWorld, index: usize) -> bool {
        let Some((boat, feet)) = Self::helm_feet(world, index) else { return false };
        if !world.harbour.as_mut().is_some_and(|h| h.claim(&mut world.physics, index)) {
            return false;
        }
        self.leave_vehicle(feet, heading(&boat));
        self.drive_cam = DriveCamera::default();
        self.mode = Mode::Boating(index);
        true
    }

    fn helm_feet(world: &CollisionWorld, index: usize) -> Option<(DeckPose, DVec3)> {
        let harbour = world.harbour.as_ref()?;
        let boat = harbour.deck_boat(&world.physics, index)?;
        let feet = if let Some(interior) = harbour.interior(index) {
            boat.point(interior.helm?)
        } else {
            deck(&boat)
        };
        Some((boat, feet))
    }

    pub(super) fn steer_boat(&self, world: &mut CollisionWorld, input: &StepInput, index: usize) {
        let thrust = if input.handbrake {
            0.0
        } else {
            match (input.keyboard_forward, input.keyboard_reverse) {
                (true, false) => 1.0,
                (false, true) => -1.0,
                (true, true) => 0.0,
                (false, false) => input.throttle - input.brake,
            }
        };
        if let Some(harbour) = &mut world.harbour {
            harbour.control(index, thrust, input.steer);
        }
    }

    pub(super) fn follow_boat(&mut self, world: &mut CollisionWorld, dt: f64, look_behind: bool) {
        let Mode::Boating(index) = self.mode else { return };
        let Some((boat, feet)) = Self::helm_feet(world, index) else {
            self.release_boat(world);
            self.leave_vehicle(self.character.feet(), self.facing_yaw);
            return;
        };
        self.character.teleport_feet(feet);
        self.facing_yaw = heading(&boat);
        self.ground_speed = boat.velocity.x.hypot(boat.velocity.z);
        self.drive_cam.update(dt, look_behind);
    }

    pub(crate) fn release_boat(&self, world: &mut CollisionWorld) {
        if let (Mode::Boating(index), Some(harbour)) = (self.mode, &mut world.harbour) {
            harbour.release(index);
        }
    }

    pub(super) fn try_leave_boat(&mut self, world: &mut CollisionWorld) -> bool {
        let Mode::Boating(index) = self.mode else { return false };
        let Some(target) = self.helm_exit(world, index) else { return false };
        let Some((boat, _)) = Self::helm_feet(world, index) else { return false };
        let feet = match target {
            BoardingTarget::Deck(local) => boat.point(local),
            BoardingTarget::Shore(point) => point,
            BoardingTarget::Helm(_) => return false,
        };
        self.release_boat(world);
        self.leave_vehicle(feet, heading(&boat));
        true
    }

    fn helm_exit(&self, world: &CollisionWorld, index: usize) -> Option<BoardingTarget> {
        let (boat, start) = Self::helm_feet(world, index)?;
        let yaw = heading(&boat);
        if boat.motor != Some(Motor::Jet) && world.harbour.as_ref().is_some_and(|h| h.interior(index).is_some()) {
            return (upright(&boat) && self.boat_exit_clear(world, &boat, start))
                .then(|| BoardingTarget::Deck(boat.rotation.inverse() * (start - boat.position)));
        }
        if !accessible(&boat) {
            return None;
        }
        let clearance = capsule::RADIUS_M + EXIT_CLEARANCE_M;
        let side = boat.hull.beam / 2.0 + clearance;
        let stern = boat.hull.loa / 2.0 + clearance;
        let flat = DQuat::from_rotation_y(yaw);
        let stations = [
            DVec3::new(side, 0.0, 0.0),
            DVec3::new(-side, 0.0, 0.0),
            DVec3::new(side + 0.9, 0.0, 0.0),
            DVec3::new(-side - 0.9, 0.0, 0.0),
            DVec3::new(0.0, 0.0, -stern),
        ].map(|local| deck(&boat) + flat * local);
        self.boat_exit(world, &boat, &stations).map(BoardingTarget::Shore)
    }

    fn boat_exit(&self, world: &CollisionWorld, boat: &DeckPose, stations: &[DVec3]) -> Option<DVec3> {
        stations.iter().find_map(|&at| self.boat_exit_footing(world, boat, at))
            .or_else(|| stations.iter().find_map(|&at| self.boat_exit_water(world, boat, at)))
    }

    fn boat_exit_footing(&self, world: &CollisionWorld, boat: &DeckPose, at: DVec3) -> Option<DVec3> {
        let hit = world.raycast(
            at + DVec3::Y * ACCESS_VERTICAL_M,
            DVec3::NEG_Y,
            ACCESS_VERTICAL_M * 2.0,
            layer::WORLD | layer::STREET | layer::BOAT,
            Some(boat.body),
        )?;
        let walkable = capsule::MAX_SLOPE_DEGREES.to_radians().cos();
        if hit.normal.y < walkable || world.ground.water_column(at.x, at.z)
            .is_some_and(|(_, surface)| hit.point.y < surface - 0.5)
        {
            return None;
        }
        let feet = hit.point + DVec3::Y * capsule::RADIUS_M * (1.0 / hit.normal.y - 1.0);
        self.boat_exit_clear(world, boat, feet).then_some(feet)
    }

    fn boat_exit_water(&self, world: &CollisionWorld, boat: &DeckPose, at: DVec3) -> Option<DVec3> {
        let (floor, still) = world.ground.water_column(at.x, at.z)?;
        if still - floor <= swim::ENTER_DEPTH_M {
            return None;
        }
        let feet = DVec3::new(at.x, still - swim::DRAFT_M, at.z);
        self.boat_exit_clear(world, boat, feet).then_some(feet)
    }

    fn boat_exit_clear(&self, world: &CollisionWorld, boat: &DeckPose, feet: DVec3) -> bool {
        // A side gate or boarding stair can cross the boat's gunwale. Still test the
        // destination against every collider and the approach against other bodies.
        path_clear(world, self.character.position, self.boat_standing_center(feet), Some(boat.body))
            && self.boat_feet_clear(world, feet)
    }

    fn boat_standing_center(&self, feet: DVec3) -> DVec3 {
        feet + DVec3::Y * ((capsule::HALF_HEIGHT_M + capsule::RADIUS_M) + 2.0 * capsule::CONTROLLER_OFFSET_M)
    }

    fn boat_feet_clear(&self, world: &CollisionWorld, feet: DVec3) -> bool {
        let radius = capsule::RADIUS_M;
        let half_extent = (capsule::HALF_HEIGHT_M + capsule::RADIUS_M);
        let center = self.boat_standing_center(feet);
        let shape = Capsule::new_y((half_extent - radius) as f32, radius as f32);
        let pose = Pose::from_translation(Vector::new(center.x as f32, center.y as f32, center.z as f32));
        let filter = QueryFilter::default()
            .groups(InteractionGroups::new(Group::ALL, Character::filter(), InteractionTestMode::And));
        world.physics.intersect_shape(pose, &shape, filter).next().is_none()
    }
}
