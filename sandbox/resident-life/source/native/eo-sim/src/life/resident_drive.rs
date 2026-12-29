//! Opt-in resident driving. The owner still uses LifeSim's route, controls,
//! following distances and stall claims. A junction consumes actual metres
//! from the driver's advance budget, using the same movement as Fleet.
use super::{LifeSim, OwnedVehicle};
use crate::geom::{P2, Plan};
use crate::network::{LaneId, MovementPose, Network};
use crate::routing::LaneRoute;
use crate::vehicles::movement_surface;
use std::collections::HashMap;

mod preflight;

#[derive(Default)]
pub(super) struct ResidentDrive {
    enabled: bool,
    road: Option<super::park_walk::Surface>,
    poses: HashMap<u32, Sample>,
    turns: HashMap<u32, Turn>,
}

struct Turn {
    from: LaneId,
    to: LaneId,
    progress: f64,
    plan: Plan,
}

struct Sample {
    pos: P2,
    lane: LaneId,
    y: Option<f64>,
    blocked: Option<&'static str>,
}

impl LifeSim {
    /// Enable before stepping. Existing callers retain their original cursor.
    pub fn enable_resident_drive(&mut self) {
        self.resident_drive.enabled = true;
    }

    /// Current movement, in world metres. Only valid for the exact owner pose
    /// last evaluated by the motion solver.
    pub fn resident_motion(&self, car: &OwnedVehicle) -> Option<ResidentMotion> {
        let drive = &self.resident_drive;
        let s = drive.sample(car)?;
        let corner = drive.turns.get(&car.vehicle_id)
            .map(|t| (t.from, t.progress, t.plan.arc_len));
        Some(ResidentMotion { y: s.y, corner, blocked: s.blocked })
    }
}

#[derive(Clone, Copy, serde::Serialize)]
pub struct ResidentMotion {
    pub y: Option<f64>,
    /// Incoming lane, metres travelled along movement, total movement length.
    pub corner: Option<(LaneId, f64, f64)>,
    pub blocked: Option<&'static str>,
}

impl ResidentDrive {
    pub(super) fn set_road(&mut self, road: Option<super::park_walk::Surface>) {
        self.road = road;
    }

    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn reset(&mut self, id: u32) {
        self.turns.remove(&id);
        self.poses.remove(&id);
    }

    pub(super) fn clear(&mut self) {
        self.turns.clear();
        self.poses.clear();
    }

    fn sample(&self, car: &OwnedVehicle) -> Option<&Sample> {
        self.poses.get(&car.vehicle_id)
            .filter(|s| s.lane == car.lane && s.pos == car.pos)
    }

    pub(super) fn height(&self, car: &OwnedVehicle) -> Option<f64> {
        self.sample(car)?.y
    }

    fn record(&mut self, car: &OwnedVehicle, y: Option<f64>, blocked: Option<&'static str>) {
        self.poses.insert(car.vehicle_id, Sample {
            pos: car.pos,
            lane: car.lane,
            y: y.filter(|y| y.is_finite()),
            blocked,
        });
    }

    // A lateral parking manoeuvre needs physical support at its own XZ,
    // even when the centreline alone has a surveyed grade.
    pub(super) fn stall_pose(&mut self, net: &Network, car: &OwnedVehicle) {
        if self.enabled {
            self.turns.remove(&car.vehicle_id);
            let y = net.lanes.get(car.lane as usize)
                .filter(|lane| lane.alive)
                .and_then(|lane| preflight::ground(lane, self.road.as_ref(), car.pos));
            self.record(car, y, y.is_none().then_some("missing_stall_surface"));
        }
    }

    pub(super) fn speed_limit(
        &self, net: &Network, car: &OwnedVehicle, route: &LaneRoute, idx: usize, speed: f64,
    ) -> f64 {
        let lane = &net.lanes[car.lane as usize];
        if let Some(t) = self.turns.get(&car.vehicle_id) {
            let cap = speed.min(t.plan.speed_cap);
            return if net.bend_braking {
                lane.bend_speed_target(t.plan.exit_arc, car.len, cap)
            } else {
                cap
            };
        }
        let speed = if net.bend_braking {
            lane.bend_speed_target(car.arc, car.len, speed)
        } else {
            speed
        };
        let Some(plan) = lane.links.get(route.steps[idx].next_link as usize)
            .and_then(|l| l.plan.as_ref()) else { return speed };
        let remaining = (lane.length - plan.entry_setback - car.arc).max(0.0);
        speed.min((plan.speed_cap.powi(2) + 2.0 * super::APPROACH_COMFORT_DECEL * remaining).sqrt())
    }

    fn stop(&mut self, car: &mut OwnedVehicle, reason: &'static str) -> bool {
        let y = self.height(car);
        car.speed = 0.0;
        car.braking = true;
        self.record(car, y, Some(reason));
        false
    }

    /// Returns true only at the actual final lane station. The receiving
    /// lane is claimed at entry, as in Fleet; a negative cursor there means
    /// the body is still inside the link. The route may never jump ahead.
    pub(super) fn advance(
        &mut self, net: &Network, car: &mut OwnedVehicle, route: &LaneRoute,
        idx: &mut usize, adv: f64, can_enter: bool, dt: f64,
    ) -> bool {
        let lane = &net.lanes[car.lane as usize];
        if self.turns.contains_key(&car.vehicle_id) {
            return self.follow_turn(net, car, adv, dt);
        }
        if car.arc < -1e-6 {
            return self.stop(car, "lost_turn");
        }
        let Some(next) = route.steps.get(*idx + 1) else {
            let goal = route.goal_arc.clamp(0.0, lane.length);
            if goal < car.arc - 1e-6 {
                return self.stop(car, "goal_behind");
            }
            self.follow_lane(net, car, adv.min((goal - car.arc).max(0.0)), dt);
            return car.arc >= goal - 1e-6;
        };
        let link_id = route.steps[*idx].next_link as usize;
        let Some(link) = lane.links.get(link_id).filter(|l| l.drivable && l.to == next.lane) else {
            return self.stop(car, "missing_link");
        };
        let Some(plan) = link.plan.as_ref() else {
            return self.stop(car, "missing_plan");
        };
        let entry = (lane.length - plan.entry_setback).clamp(0.0, lane.length);
        let approach = (entry - car.arc).max(0.0);
        if adv < approach || !can_enter || adv <= 0.0 {
            self.follow_lane(net, car, adv.min(approach), dt);
            return false;
        }
        let Some(to) = net.lanes.get(next.lane as usize)
            .filter(|l| l.alive && l.allows_vehicle(car.kind.into(), car.len, car.wid)) else {
            return self.stop(car, "unavailable_exit");
        };
        let Some(plan) = net.plan_from_arc(car.lane, link_id, car.arc) else {
            return self.stop(car, "late_entry");
        };
        if *idx + 2 == route.steps.len() && plan.exit_arc > route.goal_arc + 1e-6 {
            return self.stop(car, "exit_past_goal");
        }
        let movement = MovementPose::new(lane, to, &plan, car.len);
        let (x, z, _) = lane.vehicle_pose(car.arc + approach, car.len);
        let (sx, sz, _) = movement.at(0.0);
        let (ex, ez, _) = movement.at(plan.arc_len);
        let (tx, tz, _) = to.vehicle_pose(plan.exit_arc, car.len);
        if (x - sx).hypot(z - sz) > 0.01 || (tx - ex).hypot(tz - ez) > 0.01 {
            return self.stop(car, "disconnected_plan");
        }
        let turn = Turn { from: car.lane, to: next.lane, progress: 0.0, plan };
        car.lane = next.lane;
        car.stop_hold_s = 0.0;
        car.stop_released = false;
        car.travelled += approach;
        *idx += 1;
        self.turns.insert(car.vehicle_id, turn);
        self.follow_turn(net, car, adv - approach, dt)
    }

    fn follow_lane(&mut self, net: &Network, car: &mut OwnedVehicle, distance: f64, dt: f64) {
        let lane = &net.lanes[car.lane as usize];
        car.arc += distance;
        car.travelled += distance;
        let (x, z, yaw) = lane.vehicle_pose(car.arc, car.len);
        car.pos = [x, z];
        car.heading = yaw;
        Self::limit_speed(car, distance, dt);
        self.record(car, lane.surface_at_position(car.arc, car.pos), None);
    }

    fn follow_turn(&mut self, net: &Network, car: &mut OwnedVehicle, distance: f64, dt: f64) -> bool {
        let turn = self.turns.get_mut(&car.vehicle_id).expect("active turn");
        let (Some(from), Some(to)) = (net.lanes.get(turn.from as usize), net.lanes.get(turn.to as usize)) else {
            return self.stop(car, "missing_turn_lane");
        };
        if car.lane != turn.to || !from.alive || !to.alive {
            return self.stop(car, "changed_turn");
        }
        let moved = distance.min((turn.plan.arc_len - turn.progress).max(0.0));
        turn.progress += moved;
        car.travelled += moved;
        car.arc = turn.plan.exit_arc - (turn.plan.arc_len - turn.progress);
        car.turn_side = turn.plan.turn_side;
        let movement = MovementPose::new(from, to, &turn.plan, car.len);
        let (x, z, yaw) = movement.at(turn.progress);
        car.pos = [x, z];
        car.heading = yaw;
        let y = movement_surface(from, to, &turn.plan, car.pos, turn.progress);
        if turn.progress >= turn.plan.arc_len {
            self.turns.remove(&car.vehicle_id);
            Self::limit_speed(car, moved, dt);
        }
        self.record(car, y, None);
        false
    }

    fn limit_speed(car: &mut OwnedVehicle, distance: f64, dt: f64) {
        if dt > 0.0 && distance < car.speed * dt - 1e-6 {
            car.speed = distance / dt;
            car.braking = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::LaneRole;
    use crate::network::{ControlKind, LaneBuild, NetworkBuild};
    use crate::output::VehicleBodyHint;
    use crate::routing::{DEFAULT_MAX_EXPANSIONS, find_lane_route};

    fn case() -> (Network, OwnedVehicle, LaneRoute) {
        let (town, _, _, _) = crate::cafe::tests::town(9.0);
        let mut net = Network::new(town.timing);
        let lane = |name: &str, a: P2, b: P2| LaneBuild {
            key: name.into(), segment: name.into(), street: name.into(),
            highway: "residential".into(), role: LaneRole::Through,
            painted_through_mapped: false, width: 3.5, points: vec![a, b],
            start_node: a, end_node: b, max_speed: 10.0, control: ControlKind::None,
            outgoing: None, legal: None, tile: Some(crate::TileKey::of(0., 0.)), level: 0,
        };
        net.add(NetworkBuild {
            lanes: vec![lane("in", [0., 0.], [40., 0.]), lane("out", [40., 0.], [40., 40.])],
            lane_surfaces: vec![(0, vec![[0., 13.], [40., 13.]]), (1, vec![[0., 13.], [40., 13.]])],
            ..Default::default()
        });
        let route = find_lane_route(&net, 0, 5., 1, 32., 4.6, 1.9, DEFAULT_MAX_EXPANSIONS).unwrap();
        let car = OwnedVehicle {
            vehicle_id: 1, kind: 0, body_hint: VehicleBodyHint::Sedan, len: 4.6, wid: 1.9,
            home_stall: None, current_stall: None, pos: [5., 0.], heading: std::f64::consts::FRAC_PI_2,
            speed: 3., travelled: 0., lane: 0, arc: 5., braking: false, turn_side: 0,
            driver_door_open: 0., passenger_door_open: 0., lock_flash: false, parked: false,
            stop_hold_s: 0., stop_released: false, horn_timer_s: 0.,
        };
        (net, car, route)
    }

    fn bays() -> (Network, LifeSim) {
        use crate::navigation::WalkMap;
        use crate::stalls::{StallInput, StallKind};
        use std::sync::Arc;
        let (mut net, mut car, _) = case();
        let (_, mut life, _, _) = crate::cafe::tests::town(0.);
        let mut map = WalkMap::default();
        map.blocked = Some(Arc::new(|_| false));
        net.walk_map = Some(Arc::new(map));
        life.citizens.truncate(1);
        let owner = life.citizens[0].id;
        let bay = |id,x| StallInput {
            stall_id:id, pos:[x,3.], heading:std::f64::consts::FRAC_PI_2,
            length:6., width:2.5, kind:StallKind::CurbParallel, street_key:"in".into(),
        };
        assert_eq!(life.stalls.ingest_stalls(&net,&[bay(1,5.),bay(2,30.)]),2);
        assert!(life.stalls.occupy(1,owner,car.vehicle_id));
        car.pos = [5.,3.];
        car.home_stall = Some(1);
        car.current_stall = Some(1);
        car.speed = 0.;
        car.parked = true;
        life.citizens[0].owned_car = Some(car);
        life.enable_resident_drive();
        life.park_walk.vehicle_surface = Some(Arc::new(|_| Some(13.)));
        (net,life)
    }

    #[test]
    fn surveyed_off_centre_height_and_interior_gap_are_independent_of_lane_grade() {
        use std::sync::Arc;
        let (net,mut life) = bays();
        let route = life.preflight_resident_drive(&net,0,1,2).unwrap();
        assert_eq!(route.steps.len(),1);
        let car = life.citizens[0].owned_car.clone().unwrap();
        life.resident_drive.set_road(life.park_walk.vehicle_surface.clone());
        life.resident_drive.stall_pose(&net,&car);
        assert_eq!(life.resident_motion(&car).unwrap().y,Some(13.));
        life.park_walk.vehicle_surface = Some(Arc::new(|[x,z]| {
            (!(29.8..=30.2).contains(&x) || !(1.2..=1.8).contains(&z)).then_some(13.)
        }));
        assert_eq!(life.preflight_resident_drive(&net,0,1,2).err(),Some("vehicle_off_road"));
        life.park_walk.vehicle_surface = None;
        assert_eq!(life.preflight_resident_drive(&net,0,1,2).err(),Some("missing_stall_surface"));
        assert_eq!(life.stalls.claimed_stall_ids().len(),1);
        assert!(life.stalls.get(2).unwrap().is_free());
    }

    #[test]
    fn a_claim_or_vehicle_in_the_sweep_blocks_a_still_free_route() {
        let (net,mut life) = bays();
        assert!(life.stalls.reserve(2,99,77));
        assert_eq!(life.preflight_resident_drive(&net,0,1,2).err(),Some("occupied_destination"));
        assert!(life.stalls.release(2,99));
        let mut other = life.citizens[0].clone();
        other.id += 1;
        let car = other.owned_car.as_mut().unwrap();
        car.vehicle_id += 1;
        car.pos = [30.,1.5];
        life.citizens.push(other);
        assert_eq!(life.preflight_resident_drive(&net,0,1,2).err(),Some("vehicle_overlap"));
        assert!(life.stalls.get(2).unwrap().is_free());
        assert_eq!(life.stalls.claimed_stall_ids().len(),1);
    }

    #[test]
    fn a_non_motor_lane_or_unsupported_turn_is_not_a_commute() {
        let (mut net,life) = bays();
        net.lanes[0].role = LaneRole::BikeOnly;
        assert_eq!(life.preflight_resident_drive(&net,0,1,2).err(),Some("unavailable_lane"));
        net.lanes[0].role = LaneRole::Through;
        net.lanes[0].control = ControlKind::RailGate { crossing_id:1,stop_offset_m:1. };
        assert_eq!(life.preflight_resident_drive(&net,0,1,2).err(),Some("unavailable_lane"));
    }

    #[test]
    fn held_approach_then_graded_turn_spends_only_the_tick_budget() {
        let (net, mut car, route) = case();
        let mut drive = ResidentDrive::default();
        assert!(!drive.enabled());
        drive.enabled = true;
        let mut idx = 0;
        let mut corner_ticks = 0;
        let mut finished = false;
        let mut held = false;
        for _ in 0..2000 {
            let start = car.pos;
            let before = car.travelled;
            let yaw = car.heading;
            let may_enter = held;
            finished = drive.advance(&net, &mut car, &route, &mut idx, 0.05, may_enter, 1. / 60.);
            assert!(drive.sample(&car).unwrap().blocked.is_none());
            assert!((drive.height(&car).unwrap() - 13.).abs() < 1e-6);
            assert!((car.pos[0] - start[0]).hypot(car.pos[1] - start[1]) <= 0.050001);
            assert!(crate::geom::wrap_pi(car.heading - yaw).abs() < 0.1);
            assert!(car.travelled - before <= 0.050001);
            if !may_enter {
                assert_eq!(car.lane, 0);
                held = car.travelled == before;
            }
            corner_ticks += usize::from(drive.turns.contains_key(&car.vehicle_id));
            if finished { break; }
        }
        assert!(held && finished && corner_ticks > 10);
        assert_eq!(idx, 1);
        assert!((car.arc - route.goal_arc).abs() < 1e-6);
        assert!((car.pos[1] - 32.).abs() < 1e-6);
        car.pos[0] += 0.001;
        assert!(drive.height(&car).is_none());
    }

    #[test]
    fn unavailable_movement_never_claims_the_next_lane_or_completes_the_drive() {
        let (mut net, mut car, route) = case();
        net.lanes[0].links[route.steps[0].next_link as usize].plan = None;
        let mut drive = ResidentDrive::default();
        drive.enabled = true;
        let mut idx = 0;
        assert!(!drive.advance(&net, &mut car, &route, &mut idx, 0.05, true, 1. / 60.));
        assert_eq!(idx, 0);
        assert_eq!(car.pos, [5., 0.]);
        assert_eq!(drive.sample(&car).unwrap().blocked, Some("missing_plan"));
        drive.clear();
        assert!(drive.sample(&car).is_none());
    }
}
