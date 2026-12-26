//! A placed leaf is advanced by the normal building physics. The fixed
//! step reads the actual latch and clearance, then returns a request for
//! the next physics step. Unstreamed venues have no physical barrier.
use super::{Citizen, Claim, Contact, DOOR, HeldPropKind, Interactions, Point, Use, Venue, fixture};
use crate::geom::P2;
use crate::life::{CitizenLeg, VenueStage};

#[derive(Clone, Copy, Debug)]
pub struct DoorLeaf {
    pub latch: Point,
    pub closed_latch: Point,
    pub normal: Point,
    /// Width of the passage currently clear of the swept leaf, metres.
    pub clearance: f64,
    pub pulls_out: bool,
    pub locked: bool,
    pub blocked: bool,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct DoorRequest {
    pub actor: Option<u32>,
    pub open: bool,
    pub staff: bool,
    /// This actor is leaving this venue from the inside of the closed leaf.
    pub egress: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Doorway {
    leaf: DoorLeaf,
    actor: Option<u32>,
    held_s: f64,
    staff: bool,
    egress: bool,
}

const BODY_WIDTH: f64 = 0.66;
const OPEN_GRIP_S: f64 = 0.24;

impl DoorLeaf {
    fn valid(&self) -> bool {
        self.latch
            .iter()
            .chain(&self.closed_latch)
            .chain(&self.normal)
            .all(|x| x.is_finite())
            && self.clearance.is_finite()
            && self.clearance >= 0.
            && (0.99..=1.01).contains(&self.normal[0].hypot(self.normal[2]))
    }
    pub fn passable(&self) -> bool {
        self.clearance >= BODY_WIDTH && !self.blocked
    }
}

impl Interactions {
    /// Retain a grasp across physics samples. Removing a streamed leaf
    /// discards the stale world constraint as soon as the room unloads.
    pub fn present_door(&mut self, venue: u32, leaf: Option<DoorLeaf>) -> DoorRequest {
        let Some(leaf) = leaf.filter(DoorLeaf::valid) else {
            self.doorways.remove(&venue);
            return DoorRequest::default();
        };
        self.move_handle(venue, leaf.latch, leaf.normal);
        let state = self.doorways.entry(venue).or_insert(Doorway {
            leaf,
            actor: None,
            held_s: 0.0,
            staff: false,
            egress: false,
        });
        state.leaf = leaf;
        self.door_request(venue).unwrap_or_default()
    }

    pub fn door_request(&self, venue: u32) -> Option<DoorRequest> {
        let state = self.doorways.get(&venue)?;
        let grasp = self.get(fixture(venue, DOOR)).filter(|h| !h.suspended);
        let actor = grasp
            .and_then(|h| h.occupant)
            .filter(|&id| Some(id) == state.actor);
        Some(DoorRequest {
            actor,
            open: actor.is_some()
                && state.held_s >= OPEN_GRIP_S
                && (!state.leaf.locked || state.staff || state.egress),
            staff: actor.is_some() && state.staff,
            egress: actor.is_some() && state.egress,
        })
    }

    pub fn door_leaf(&self, venue: u32) -> Option<DoorLeaf> {
        self.doorways.get(&venue).map(|s| s.leaf)
    }

    /// A closed shop still admits a departing occupant or an opening employee.
    /// An outside guest waiting on the latch must not hold either one inside.
    fn can_displace(&self, venue: u32, cid: u32, authorized: bool) -> bool {
        self.doorways.get(&venue).is_some_and(|state| {
            state.leaf.locked && authorized && !state.staff && !state.egress
                && state.actor.is_some_and(|id| id != cid)
        })
    }

    pub(super) fn grasp_door(
        &mut self, venue: &Venue, c: &Citizen, staff: bool, grasp: Point, dt: f64,
    ) {
        let cid = c.id;
        let door = fixture(venue.id, DOOR);
        let egress = self.door_leaf(venue.id).is_some_and(|leaf| {
            matches!(c.leg, CitizenLeg::InVenue {
                venue_id, stage: VenueStage::ExitVenue, ..
            } if venue_id == venue.id) && inside_leaf(venue, leaf, c.pos)
        });
        if self.can_displace(venue.id, cid, staff || egress)
            && let Some(handle) = self.objects.get_mut(&door)
            && handle.occupant == self.doorways[&venue.id].actor
            && !handle.suspended && handle.reachable(grasp)
            && let Some(waiting) = handle.occupant
        {
            // The denied grip gives way only on this locked leaf. Keep its
            // place in line, behind the actor who can actually open the door.
            handle.waiting.retain(|&id| id != cid);
            handle.waiting.push_front(waiting);
            handle.occupant = None;
            handle.reserved = Some(cid);
        }
        if self.request(cid, door, Use::Open) != Claim::Ready
            || self.engage(cid, door, grasp) != Claim::Ready
        {
            return;
        }
        if let Some(state) = self.doorways.get_mut(&venue.id) {
            if state.actor != Some(cid) {
                state.actor = Some(cid);
                state.held_s = 0.;
            }
            state.staff = staff;
            state.egress = egress;
            state.held_s += dt;
        }
    }

    pub(super) fn release_door(&mut self, venue: u32, cid: u32) {
        self.release(cid, fixture(venue, DOOR));
        if let Some(state) = self.doorways.get_mut(&venue)
            && state.actor == Some(cid)
        {
            state.actor = None;
            state.held_s = 0.;
            state.staff = false;
            state.egress = false;
        }
    }

    /// Stop at the free edge until the opening clears the body. Leave
    /// room for the swept arc when pulling from this side. The opposite
    /// side of the doorway can use the same leaf and grip.
    pub(crate) fn waiting_mark(
        &self,
        venue: &Venue,
        c: &Citizen,
        wp: Point,
        entering: bool,
        staff: bool,
    ) -> Option<(P2, f64)> {
        let leaf = self.door_leaf(venue.id)?;
        // A temporarily open exit is not permission to enter a closed shop.
        if leaf.passable() && (!entering || staff || !leaf.locked) {
            return None;
        }
        let [nx, nz] = venue.door_normal;
        let side = if entering { 1. } else { -1. };
        let project = |p: P2| {
            side * (nx * (p[0] - leaf.closed_latch[0]) + nz * (p[1] - leaf.closed_latch[2]))
        };
        let depth = project(c.pos);
        if !(-0.05..=1.25).contains(&depth) || project([wp[0], wp[2]]) > 0.40 {
            return None;
        }
        let tangent =
            (c.pos[0] - venue.door_center[0]) * nz - (c.pos[1] - venue.door_center[2]) * nx;
        if tangent.abs() > 1.45 {
            return None;
        }
        let pulls = entering == leaf.pulls_out;
        let edge = (leaf.closed_latch[0] - venue.door_center[0]) * nz
            - (leaf.closed_latch[2] - venue.door_center[2]) * nx;
        // The leading shoulder is slightly closer to the latch than the
        // trunk. On the pull side leave a body radius beside the arc.
        let lateral = edge.signum() * if pulls { 0.38 } else { -0.15 };
        let stand = if pulls { 0.38 } else { 0.47 };
        let mut mark = [
            leaf.closed_latch[0] + nx * side * stand + nz * lateral,
            leaf.closed_latch[2] + nz * side * stand - nx * lateral,
        ];
        let owner = self.get(fixture(venue.id, DOOR)).and_then(|h| h.reserved);
        let authorized = staff || (!entering && inside_leaf(venue, leaf, c.pos));
        if owner.is_some_and(|id| id != c.id) && !self.can_displace(venue.id, c.id, authorized) {
            mark[0] += nx * side * 0.63;
            mark[1] += nz * side * 0.63;
        }
        let yaw = (-side * nx).atan2(-side * nz);
        Some((mark, yaw))
    }
}

fn inside_leaf(venue: &Venue, leaf: DoorLeaf, pos: P2) -> bool {
    let [nx, nz] = venue.door_normal;
    (pos[0] - leaf.closed_latch[0]) * nx + (pos[1] - leaf.closed_latch[2]) * nz < 0.
}

fn shoulder(c: &Citizen, floor: f64, left: bool) -> Point {
    let (sin, cos) = c.yaw.sin_cos();
    let side = if left { 0.18 } else { -0.18 };
    [c.pos[0] + side * cos, floor + 1.37, c.pos[1] - side * sin]
}

pub(super) fn reaching_shoulder(c: &Citizen, floor: f64, latch: &Contact) -> (Point, bool) {
    let (sin, cos) = c.yaw.sin_cos();
    let left = c.held_prop == HeldPropKind::CoffeeCup
        || (latch.point[0] - c.pos[0]) * cos - (latch.point[2] - c.pos[1]) * sin > 0.;
    (shoulder(c, floor, left), left)
}

/// An arriving guest may need the right hand for a cup on the very next
/// pose. Keep walking to the latch mark until a transfer is within reach.
/// Continue using the nearer hand, and preserve existing grips and exits.
pub(super) fn approach_grip(c: &Citizen, floor: f64, latch: &Contact, entering: bool) -> Option<Point> {
    let (point, left) = reaching_shoulder(c, floor, latch);
    if entering && !left && latch.occupant != Some(c.id)
        && !latch.reachable(shoulder(c, floor, true))
    {
        return None;
    }
    latch.reachable(point).then_some(point)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_grip_reaches_with_the_spare_hand_before_a_cup_transfer() {
        let (_, life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let mut c = life.citizens[0].clone();
        c.held_prop = HeldPropKind::None;
        c.pos = [0.; 2];
        let floor = 3.;
        let mut latch = Contact::new(
            fixture(vid, DOOR), vid, Use::Open, [0., floor + 1., 0.],
            [0., 0., 1.], 0.022, 0.83,
        );
        for yaw in [0., std::f64::consts::FRAC_PI_2, std::f64::consts::PI, -1.27] {
            c.yaw = yaw;
            let at = |side: f64, depth: f64| [
                side * yaw.cos() + depth * yaw.sin(),
                depth * yaw.cos() - side * yaw.sin(),
            ];
            // The right shoulder alone can reach on this oblique approach.
            let [x, z] = at(-0.36, 0.68);
            latch.point = [x, floor + 1., z];
            let (near, left) = reaching_shoulder(&c, floor, &latch);
            assert!(!left && latch.reachable(near));
            assert!(!latch.reachable(shoulder(&c, floor, true)));
            assert!(approach_grip(&c, floor, &latch, true).is_none());
            assert_eq!(approach_grip(&c, floor, &latch, false), Some(near));

            // At the handle, the near hand stays preferred and the left
            // shoulder can take over immediately without an artificial reach.
            for (side, depth) in [(-0.15, 0.47), (0., 0.47), (0.38, 0.38)] {
                let [x, z] = at(side, depth);
                latch.point = [x, floor + 1., z];
                let (preferred, _) = reaching_shoulder(&c, floor, &latch);
                assert_eq!(approach_grip(&c, floor, &latch, true), Some(preferred));
                c.held_prop = HeldPropKind::CoffeeCup;
                let (free, left) = reaching_shoulder(&c, floor, &latch);
                assert!(left && latch.reachable(free));
                assert_eq!(approach_grip(&c, floor, &latch, true), Some(free));
                c.held_prop = HeldPropKind::None;
            }
        }
    }

    #[test]
    fn locked_leaf_egress_preempts_a_denied_grip_and_waits_for_clearance() {
        let (_, life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let v = life.venues.get(vid).unwrap();
        let [x, y, z] = v.door_center;
        let [nx, nz] = v.door_normal;
        let latch = [x + 0.36 * nz, y + 1., z - 0.36 * nx];
        let mut leaf = DoorLeaf {
            latch,
            closed_latch: latch,
            normal: [nx, 0., nz],
            clearance: 0.,
            pulls_out: false,
            locked: true,
            blocked: false,
        };
        let mut objects = Interactions::default();
        objects.sync_venue(v);
        objects.present_door(vid, Some(leaf));
        let actor = |index: usize, side: f64, stage: VenueStage| {
            let mut c = life.citizens[index].clone();
            c.pos = [latch[0] + side * nx, latch[2] + side * nz];
            c.leg = CitizenLeg::InVenue {
                venue_id: vid, place_id: 0, stage, nav_path: vec![], nav_idx: 0,
                slot_id: None, dwell_s: 0., shelves_left: 0, checkout_lane: None,
            };
            c
        };
        let outside = actor(0, 0.45, VenueStage::CafeEnter);
        let leaving = actor(1, -0.45, VenueStage::ExitVenue);
        let through = [x, y, z];
        let grasp = |c: &Citizen| [c.pos[0], latch[1], c.pos[1]];

        objects.grasp_door(v, &outside, false, grasp(&outside), 1.);
        let denied = objects.door_request(vid).unwrap();
        assert_eq!(denied.actor, Some(outside.id));
        assert!(!denied.open && !denied.egress);
        assert!(objects.waiting_mark(v, &leaving, through, false, false).is_some());
        objects.grasp_door(v, &leaving, false, grasp(&leaving), 0.1);
        let opening = objects.door_request(vid).unwrap();
        assert_eq!(opening.actor, Some(leaving.id));
        assert!(opening.egress && !opening.staff && !opening.open);
        objects.grasp_door(v, &leaving, false, grasp(&leaving), 0.2);
        assert!(objects.door_request(vid).unwrap().open);

        leaf.clearance = 0.9;
        leaf.blocked = true;
        objects.present_door(vid, Some(leaf));
        assert!(objects.waiting_mark(v, &leaving, through, false, false).is_some());
        leaf.blocked = false;
        objects.present_door(vid, Some(leaf));
        assert!(objects.waiting_mark(v, &leaving, through, false, false).is_none());
        assert!(objects.waiting_mark(v, &outside, through, true, false).is_some());
        assert!(objects.waiting_mark(v, &outside, through, true, true).is_none());
        objects.release_door(vid, leaving.id);
        assert!(!objects.door_request(vid).unwrap().open);

        // An outside actor cannot unlock the door by carrying a stale exit stage.
        let wrong_side = actor(0, 0.45, VenueStage::ExitVenue);
        objects.grasp_door(v, &wrong_side, false, grasp(&wrong_side), 1.);
        let denied = objects.door_request(vid).unwrap();
        assert!(!denied.open && !denied.egress);
        objects.grasp_door(v, &outside, true, grasp(&outside), 0.25);
        let staff = objects.door_request(vid).unwrap();
        assert!(staff.staff && staff.open && !staff.egress);
        objects.interrupt(outside.id);
        assert_eq!(objects.door_request(vid).unwrap(), DoorRequest::default());
    }
}
