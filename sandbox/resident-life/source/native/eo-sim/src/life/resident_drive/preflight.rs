//! Dry-run the same lane cursor and stall geometry the real trip will use.
//! The pedestrian connections remain the responsibility of park_walk.
use super::{LifeSim, OwnedVehicle, P2, LaneRoute, MovementPose, Network};
use crate::{
    geom::{self, Plan, normalize_angle},
    life::park_walk::Surface,
    network::{ControlKind, Lane},
    routing::{DEFAULT_MAX_EXPANSIONS, find_lane_route},
    stalls::{ParkingStall, StallId, StallStatus},
};

mod support;

const GRID: f64 = 0.20;
const HEIGHT_TOLERANCE: f64 = 0.015;
const MAX_SWEEP: f64 = 12.;

/// Only an authoritative road sample or an actual drawn triangle can
/// support the off-centre vehicle. Never extend a lane grade to the curb.
pub(super) fn ground(lane: &Lane, road: Option<&Surface>, point: P2) -> Option<f64> {
    let patch = lane.pavement_height_at(point).filter(|y| y.is_finite());
    let Some(probe) = road else { return patch };
    let y = probe(point).filter(|y| y.is_finite())?;
    if patch.is_some_and(|v| (v-y).abs() > HEIGHT_TOLERANCE) { return None; }
    Some(y)
}

fn directed_route(net: &Network, car: &OwnedVehicle, from: &ParkingStall, to: &ParkingStall)
    -> Result<(LaneRoute, Vec<(f64, Plan)>), &'static str>
{
    let route = find_lane_route(net, from.lane, from.lane_arc, to.lane, to.lane_arc,
        car.len, car.wid, DEFAULT_MAX_EXPANSIONS).ok_or("no_lane_route")?;
    let mut turns = Vec::with_capacity(route.steps.len().saturating_sub(1));
    let mut arc = route.start_arc;
    for (i, step) in route.steps.iter().enumerate() {
        let lane = &net.lanes[step.lane as usize];
        if lane.level != 0 || !lane.allows_vehicle(car.kind.into(), car.len, car.wid)
            || !matches!(lane.control, ControlKind::None | ControlKind::Signal{..}
                | ControlKind::Stop{..} | ControlKind::MappedStop{..})
        {
            return Err("unavailable_lane");
        }
        let Some(next) = route.steps.get(i+1) else {
            if arc > route.goal_arc + 1e-6 { return Err("exit_past_goal"); }
            break;
        };
        let k = step.next_link as usize;
        let link = lane.links.get(k).filter(|l| l.drivable && l.legal && l.to == next.lane)
            .ok_or("invalid_turn")?;
        let plan = link.plan.as_ref().ok_or("missing_plan")?;
        let entry = (lane.length - plan.entry_setback).max(arc);
        let plan = net.plan_from_arc(step.lane,k,entry).ok_or("late_entry")?;
        let exit = &net.lanes[next.lane as usize];
        let motion = MovementPose::new(lane,exit,&plan,car.len);
        let (x,z,_) = lane.vehicle_pose(entry,car.len);
        let (sx,sz,_) = motion.at(0.);
        let (u,v,_) = exit.vehicle_pose(plan.exit_arc,car.len);
        let (ex,ez,_) = motion.at(plan.arc_len);
        if (x-sx).hypot(z-sz) > 0.01 || (ex-u).hypot(ez-v) > 0.01 {
            return Err("disconnected_plan");
        }
        arc = plan.exit_arc;
        turns.push((entry, plan));
    }
    Ok((route, turns))
}

/// The engine interpolates the chassis between these two poses with a
/// monotone smoothstep. Sample the full sweep, including rotational travel,
/// rather than testing just the parked box and the receiving lane.
fn sweep(life: &LifeSim, net: &Network, car: &OwnedVehicle, stall: &ParkingStall)
    -> Result<(), &'static str>
{
    let lane = net.lanes.get(stall.lane as usize)
        .filter(|l| l.alive && l.level == 0 && (0. ..=l.length).contains(&stall.lane_arc))
        .ok_or("missing_lane")?;
    let map = net.walk_map.as_deref().ok_or("missing_map")?;
    let blocked = map.blocked.as_ref().ok_or("missing_map")?;
    let road = life.park_walk.vehicle_surface.as_ref();
    let (x,z,yaw) = lane.vehicle_pose(stall.lane_arc,car.len);
    let dyaw = normalize_angle(yaw - stall.heading);
    let dx = x - stall.pos[0];
    let dz = z - stall.pos[1];
    let length = dx.hypot(dz) + dyaw.abs()*0.5*car.len.hypot(car.wid);
    if !length.is_finite() || length > MAX_SWEEP { return Err("invalid_bay_geometry"); }
    let grade = lane.surface_at_position(stall.lane_arc, [x,z])
        .filter(|y| y.is_finite()).ok_or("missing_lane_height")?;
    let height = ground(lane,road,[x,z]).ok_or("missing_stall_surface")?;
    if (height-grade).abs() > HEIGHT_TOLERANCE { return Err("stall_grade_mismatch"); }
    let steps = (length/GRID).ceil().max(1.) as usize;
    let rows = (car.wid/GRID).ceil() as usize;
    let cols = (car.len/GRID).ceil() as usize;
    let mut prior = vec![None::<f64>; (rows+1)*(cols+1)];
    for k in 0..=steps {
        let t = k as f64/steps as f64;
        let p = [stall.pos[0] + dx*t, stall.pos[1] + dz*t];
        let angle = stall.heading + dyaw*t;
        let (s,c) = angle.sin_cos();
        let body = (p[0],p[1],angle,car.len,car.wid);
        if life.citizens.iter().filter_map(|r| r.owned_car.as_ref()).any(|other| {
            other.vehicle_id != car.vehicle_id
                && geom::obb_penetration(body,(other.pos[0],other.pos[1],other.heading,other.len,other.wid)) > 0.
        }) {
            return Err("vehicle_overlap");
        }
        for row in 0..=rows {
            let lateral = car.wid*(row as f64/rows as f64 - 0.5);
            let point = |along: f64| [p[0]+s*along+c*lateral,p[1]+c*along-s*lateral];
            let a = point(-car.len*0.5);
            let b = point(car.len*0.5);
            if !map.clear(a,b) || net.occluded_2d(a,b) { return Err("vehicle_wall"); }
            for col in 0..=cols {
                let q = point(car.len*(col as f64/cols as f64 - 0.5));
                if blocked(q) { return Err("vehicle_building"); }
                let y = ground(lane,road,q).ok_or("vehicle_off_road")?;
                let i = row*(cols+1)+col;
                if prior[i].is_some_and(|h| (h-y).abs() > 0.16) {
                    return Err("vehicle_surface_break");
                }
                prior[i] = Some(y);
            }
        }
    }
    Ok(())
}

impl LifeSim {
    /// Pure preflight. The destination must still be unclaimed when the
    /// resident reaches the car, so the caller also checks at departure.
    pub(in crate::life) fn preflight_resident_drive(&self, net: &Network, idx: usize,
        from: StallId, to: StallId) -> Result<LaneRoute, &'static str>
    {
        let owner = self.citizens.get(idx).ok_or("missing_owner")?;
        let car = owner.owned_car.as_ref().ok_or("no_vehicle")?;
        let origin = self.stalls.get(from).ok_or("missing_stall")?;
        let goal = self.stalls.get(to).ok_or("missing_stall")?;
        if !car.parked || car.current_stall != Some(from) || car.pos != origin.pos
            || car.heading != origin.heading
            || !car.speed.is_finite() || car.speed.abs() > 1e-6
            || origin.status != (StallStatus::Occupied { citizen_id:owner.id, vehicle_id:car.vehicle_id })
        {
            return Err("unclaimed_origin");
        }
        if !goal.is_free() || from == to { return Err("occupied_destination"); }
        if !(0.1..=8.).contains(&car.len) || !(0.1..=3.).contains(&car.wid)
            || [origin,goal].into_iter().any(|s| !(s.length >= car.len && s.width >= car.wid)
                || !s.pos.into_iter().all(f64::is_finite) || !s.heading.is_finite())
        {
            return Err("vehicle_does_not_fit");
        }
        let (route, turns) = directed_route(net,car,origin,goal)?;
        sweep(self,net,car,origin)?;
        sweep(self,net,car,goal)?;
        support::route(net, car, self.park_walk.vehicle_surface.as_ref(), &route, &turns)?;
        Ok(route)
    }
}
