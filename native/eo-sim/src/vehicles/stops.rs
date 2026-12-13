//! Full stops, YIELD/roundabout right-of-way, turn-on-red clearance, and
//! handedness-mirrored tie-breaks (`DrivingSide::Right` and `DrivingSide::Left`).
//! California Driver's Handbook, section 7; California Vehicle Code §§ 21453(b),
//! 21800, 21801, 21802, 21803, and 22450; UN Vienna / Japan MLIT / CROW equivalents.

use super::*;

/// Numerical tolerance at the surveyed station's millimetre precision.
const STOP_POSITION_EPS_M: f64 = 0.001;
/// Minimum complete-stop dwell (seconds) at a red signal before a legal curb-side turn-on-red.
const TURN_ON_RED_STOP_DWELL_S: f64 = 0.5;

pub(super) fn stop_station(net: &Network, car: &Car) -> Option<f64> {
    let lane = &net.lanes[car.lane as usize];
    let ControlKind::MappedStop { stop_offset_m, bar_depth_m, .. } = lane.control else { return None };
    let entry = lane.links.get(car.next as usize).and_then(|l| l.plan.as_ref()).map_or(0.0, |p| p.entry_setback);
    Some((lane.length - (stop_offset_m + bar_depth_m * 0.5 + car.len / 2.0).max(entry)).max(0.0))
}

/// Time to clear a movement at the fleet's acceleration and speed caps.
fn travel_time(distance: f64, speed: f64, cap: f64) -> f64 {
    let accel_time = ((cap - speed) / ACCEL).max(0.0);
    let ramp = speed * accel_time + ACCEL * accel_time * accel_time / 2.0;
    if distance <= ramp {
        ((speed * speed + 2.0 * ACCEL * distance).sqrt() - speed) / ACCEL
    } else {
        accel_time + (distance - ramp) / speed.max(cap).max(f64::EPSILON)
    }
}

/// Mirrored all-way stop / equal-priority tie-break driven strictly by `net.driving_side`:
/// - `DrivingSide::Right` (RHT): priority-to-the-right (`side < 0.0`), opposing median-turn (`Left`/`UTurn`) yields.
/// - `DrivingSide::Left` (LHT): priority-to-the-left (`side > 0.0`), opposing median-turn (`Right`/`UTurn`) yields.
/// IDs give a stable deterministic order for remaining symmetric ties.
pub(super) fn yields_at_tie(net: &Network, a: &Car, b: &Car) -> bool {
    let direction = |car: &Car| {
        let lane = &net.lanes[car.lane as usize];
        let [u, v] = [lane.pts[lane.pts.len() - 2], lane.pts[lane.pts.len() - 1]];
        let direction = [v[0] - u[0], v[1] - u[1]];
        let turn = lane.links.get(car.next as usize).map(|l| l.movement);
        (direction, turn)
    };
    let ((a_dir, a_turn), (b_dir, b_turn)) = (direction(a), direction(b));
    let side = a_dir[0] * b_dir[1] - a_dir[1] * b_dir[0];
    let dot = a_dir[0] * b_dir[0] + a_dir[1] * b_dir[1];
    let median_turn = net.driving_side.median_turn();
    let steering_median = |m| m == Some(median_turn) || m == Some(Movement::UTurn);
    if side.abs() > dot.abs() * net.timing.axis_tolerance_rad.tan() {
        side * net.driving_side.sign() < 0.0
    } else if dot < 0.0 && steering_median(a_turn) != steering_median(b_turn) {
        steering_median(a_turn)
    } else {
        b.id < a.id
    }
}

/// Sample 5 points along a movement's path through a junction for trimmed-mouth conflict checks.
fn movement_samples(net: &Network, from_id: LaneId, link_idx: usize) -> [P2; 5] {
    let lane = &net.lanes[from_id as usize];
    let link = &lane.links[link_idx];
    let out = &net.lanes[link.to as usize];
    let mut pts = [[0.0; 2]; 5];
    for (i, dst) in pts.iter_mut().enumerate() {
        let u = i as f64 / 4.0;
        *dst = match &link.plan {
            Some(p) => {
                let (x, z, _) = p.pose_at(u * p.arc_len);
                [x, z]
            }
            None => {
                let a = *lane.pts.last().unwrap_or(&[0.0, 0.0]);
                let b = *out.pts.first().unwrap_or(&[0.0, 0.0]);
                [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
            }
        };
    }
    pts
}

/// True when two approaches (either sharing `node` or sharing a `StreetContract` `junction_id`
/// with trimmed mouths) have conflicting trajectories.
fn approaches_conflict(
    net: &Network,
    node: NodeId,
    car_lane: LaneId,
    car_next: u16,
    movement: usize,
    other: &Car,
) -> bool {
    let approach = &net.lanes[other.lane as usize];
    if approach.end_node == node {
        return approach.links.iter().enumerate().any(|(ix, link)| {
            (other.next == NO_LINK || other.next as usize == ix)
                && link.legal
                && link.drivable
                && net
                    .movement_index(node, other.lane, ix as u16)
                    .is_some_and(|m| net.movements_conflict(node, movement, m))
        });
    }
    // Trimmed-mouth `StreetContract` approaches at the same `junction_id`.
    let my_lane = &net.lanes[car_lane as usize];
    let Some(my_link) = my_lane.links.get(car_next as usize) else {
        return false;
    };
    let my_samples = movement_samples(net, car_lane, car_next as usize);
    let my_cid = my_lane.contract_id;
    let my_to_cid = net.lanes[my_link.to as usize].contract_id;
    approach.links.iter().enumerate().any(|(ix, link)| {
        if (other.next != NO_LINK && other.next as usize != ix) || !link.legal || !link.drivable {
            return false;
        }
        if link.to == my_link.to {
            return true;
        }
        if let (Some(fa), Some(ta), Some(fb), Some(tb)) = (
            my_cid,
            my_to_cid,
            approach.contract_id,
            net.lanes[link.to as usize].contract_id,
        ) && net.contract_arcs_conflict(fa, ta, fb, tb)
        {
            return true;
        }
        let other_samples = movement_samples(net, other.lane, ix);
        for i in 0..4 {
            for j in 0..4 {
                if geom::segments_cross(
                    my_samples[i],
                    my_samples[i + 1],
                    other_samples[j],
                    other_samples[j + 1],
                ) {
                    return true;
                }
            }
        }
        for pa in &my_samples {
            for pb in &other_samples {
                if geom::hypot(pa[0] - pb[0], pa[1] - pb[1]) < 3.6 {
                    return true;
                }
            }
        }
        false
    })
}

/// All candidate incoming lanes at `lane`'s junction (same `end_node`, plus any
/// trimmed-mouth sibling approaches sharing `lane.contract_junction_id`).
fn junction_incoming_lanes(net: &Network, lane: &Lane) -> Vec<LaneId> {
    let mut out = net.nodes[lane.end_node as usize].incoming.clone();
    if let Some(jid) = lane.contract_junction_id {
        for &sib in net.junction_approaches(jid) {
            if net.lanes[sib as usize].alive && !out.contains(&sib) {
                out.push(sib);
            }
        }
    }
    out
}

impl Fleet {
    pub(super) fn record_stops(&mut self, net: &Network, time: f64) {
        // Publish arrivals together so an exact tie never depends on act order.
        for car in &mut self.cars {
            if car.cornering() {
                continue;
            }
            let lane = &net.lanes[car.lane as usize];
            if car.stop_arrival.is_none()
                && car.speed == 0.0
                && stop_station(net, car).is_some_and(|station| car.arc >= station - STOP_POSITION_EPS_M)
            {
                car.stop_arrival = Some(time);
                car.stop_released = true;
                self.stats.stop_sign_stops += 1;
                continue;
            }
            // Regional Turn-on-Red after full stop: record stop arrival behind a RED bar when
            // `turn_on_red` is permitted on this approach and the vehicle intends a curb-side turn.
            if let ControlKind::Signal {
                junction,
                axis,
                stop_offset_m,
                bar_depth_m,
                turn_on_red: true,
                ..
            } = lane.control
            {
                let aspect = net.junctions[junction as usize].aspect_at(axis as usize, time);
                if aspect == GREEN {
                    car.stop_arrival = None;
                } else if aspect == RED && car.stop_arrival.is_none() && car.speed == 0.0 {
                    let link_ok = lane.links.get(car.next as usize).is_some_and(|l| {
                        l.legal
                            && l.drivable
                            && !l.protected_arrow_only
                            && l.movement == net.driving_side.curb_turn()
                    });
                    if link_ok {
                        let entry = lane
                            .links
                            .get(car.next as usize)
                            .and_then(|l| l.plan.as_ref())
                            .map_or(0.0, |p| p.entry_setback);
                        let bar_hold = stop_offset_m + bar_depth_m * 0.5 + car.len * 0.5;
                        let line_stop = bar_hold.max(lane.hold_for(car.kind)).max(entry).min(lane.length);
                        let remaining = lane.length - car.arc;
                        if remaining <= line_stop + 0.6 {
                            car.stop_arrival = Some(time);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn mapped_stop_clear(&self, ctx: &StepCtx, i: usize, movement: usize) -> bool {
        let net = ctx.net;
        let car = &self.cars[i];
        let Some(arrival) = car.stop_arrival else { return false };
        let lane = &net.lanes[car.lane as usize];
        let node = lane.end_node;
        let plan = lane.links[car.next as usize].plan.as_ref();
        let entry = plan.map_or(0.0, |p| p.entry_setback);
        let cap = plan.map_or(LOCAL_CORNER_SPEED_MPS, |p| LOCAL_CORNER_SPEED_MPS.min(p.speed_cap.max(1.2)));
        let distance = (lane.length - car.arc - entry).max(0.0)
            + plan.map_or(0.0, |p| p.arc_len) + car.len / 2.0 + CLAIM_RELEASE_MARGIN_M;
        if self.crossing_hold[i] <= distance || self.person_gap[i] <= distance {
            return false;
        }
        let clearance_time = travel_time(distance, car.speed, cap);

        let conflicts = |other: &Car| approaches_conflict(net, node, car.lane, car.next, movement, other);
        let incoming = junction_incoming_lanes(net, lane);
        let mut ties = Vec::new();
        for &other_lane in &incoming {
            let Some(j) = self.last_on_lane(other_lane) else { continue };
            let other = &self.cars[j];
            let approach = &net.lanes[other_lane as usize];
            if other_lane == car.lane || other.lane != other_lane || other.cornering()
                || !net.shares_surface(self.surface(i), self.surface(j))
            {
                continue;
            }
            match approach.control {
                ControlKind::MappedStop { .. } => {
                    if let Some(at) = other.stop_arrival {
                        if at < arrival && conflicts(other) {
                            return false;
                        }
                        if at == arrival {
                            ties.push(j);
                        }
                    }
                }
                ControlKind::Stop { enforced: true, .. } if !other.stop_released => continue,
                ControlKind::Signal { junction, axis, .. }
                    if net.junctions[junction as usize].aspect_at(axis as usize, ctx.time) != GREEN => continue,
                ControlKind::RailGate { crossing_id, .. } if net.rail_gate_closed(crossing_id, ctx.time) => continue,
                ControlKind::RampMeter { meter_id, .. }
                    if net.ramp_meter_cycle(meter_id, ctx.time).is_some_and(|(_, g, _)| !g) => continue,
                _ if conflicts(other) => {
                    // A priority approach can enter before this vehicle has
                    // cleared, using the actual separation and driving caps.
                    // Do not treat a priority car sitting stopped in a queue
                    // upstream of the entry as about to accelerate immediately,
                    // which otherwise starves stop-sign approaches indefinitely.
                    let entry = approach.links.get(other.next as usize).and_then(|link| link.plan.as_ref())
                        .map_or(0.0, |plan| plan.entry_setback);
                    let gap = (approach.length - other.arc - entry - other.len / 2.0).max(0.0);
                    if other.speed <= STALL_SPEED_MS && gap > 0.0 && other.claim_node != node {
                        continue;
                    }
                    if travel_time(gap, other.speed, other.max_speed) <= clearance_time {
                        return false;
                    }
                }
                _ => (),
            }
        }
        if !ties.iter().any(|&j| conflicts(&self.cars[j]) && yields_at_tie(net, car, &self.cars[j])) {
            return true;
        }
        // If every tied approach owes priority to a conflicting driver,
        // give one driver the first movement so the group can clear.
        ties.push(i);
        let cycle = ties.iter().all(|&j| {
            let other = &self.cars[j];
            let o_lane = &net.lanes[other.lane as usize];
            net.movement_index(o_lane.end_node, other.lane, other.next).is_some_and(|m| {
                ties.iter().any(|&k| {
                    k != j
                        && approaches_conflict(net, o_lane.end_node, other.lane, other.next, m, &self.cars[k])
                        && yields_at_tie(net, other, &self.cars[k])
                })
            })
        });
        cycle && ties.iter().all(|&j| car.id <= self.cars[j].id)
    }

    /// True when a YIELD / GIVE WAY or roundabout `YieldToRing` entry is clear to proceed
    /// without a mandatory dead stop. Works identically for CW LHT and CCW RHT roundabouts.
    pub(super) fn yield_clear(
        &self,
        ctx: &StepCtx,
        i: usize,
        movement: usize,
        to_ring: bool,
        roundabout_id: u64,
    ) -> bool {
        let net = ctx.net;
        let car = &self.cars[i];
        let lane = &net.lanes[car.lane as usize];
        let Some(link) = lane.links.get(car.next as usize) else {
            return true;
        };
        let plan = link.plan.as_ref();
        let entry = plan.map_or(0.0, |p| p.entry_setback);
        let cap = plan.map_or(LOCAL_CORNER_SPEED_MPS, |p| LOCAL_CORNER_SPEED_MPS.min(p.speed_cap.max(1.5)));
        let distance = (lane.length - car.arc - entry).max(0.0)
            + plan.map_or(0.0, |p| p.arc_len)
            + car.len * 0.5
            + CLAIM_RELEASE_MARGIN_M;
        if self.crossing_hold[i] <= distance || self.person_gap[i] <= distance {
            return false;
        }
        let clearance_time = travel_time(distance, car.speed, cap).max(2.0);

        if to_ring {
            return self.roundabout_ring_clear(net, i, link.to, roundabout_id, clearance_time + 1.0);
        }

        let node = lane.end_node;
        let incoming = junction_incoming_lanes(net, lane);
        for &other_lane in &incoming {
            if other_lane == car.lane {
                continue;
            }
            let Some(j) = self.last_on_lane(other_lane) else { continue };
            let other = &self.cars[j];
            let approach = &net.lanes[other_lane as usize];
            if other.lane != other_lane
                || other.cornering()
                || !net.shares_surface(self.surface(i), self.surface(j))
            {
                continue;
            }
            match approach.control {
                ControlKind::MappedStop { .. } if other.stop_arrival.is_none() => continue,
                ControlKind::Stop { enforced: true, .. } if !other.stop_released => continue,
                ControlKind::Signal { junction, axis, .. }
                    if net.junctions[junction as usize].aspect_at(axis as usize, ctx.time) != GREEN => continue,
                ControlKind::RailGate { crossing_id, .. } if net.rail_gate_closed(crossing_id, ctx.time) => continue,
                ControlKind::RampMeter { meter_id, .. }
                    if net.ramp_meter_cycle(meter_id, ctx.time).is_some_and(|(_, g, _)| !g) => continue,
                ControlKind::Yield { .. } => {
                    if !approaches_conflict(net, node, car.lane, car.next, movement, other) {
                        continue;
                    }
                    let o_entry = approach.links.get(other.next as usize).and_then(|l| l.plan.as_ref())
                        .map_or(0.0, |p| p.entry_setback);
                    let gap = (approach.length - other.arc - o_entry - other.len * 0.5).max(0.0);
                    if other.speed <= STALL_SPEED_MS && gap > 0.5 && other.claim_node != node {
                        continue;
                    }
                    if travel_time(gap, other.speed, other.max_speed) <= clearance_time
                        && yields_at_tie(net, car, other)
                    {
                        return false;
                    }
                }
                _ => {
                    if !approaches_conflict(net, node, car.lane, car.next, movement, other) {
                        continue;
                    }
                    let o_entry = approach.links.get(other.next as usize).and_then(|l| l.plan.as_ref())
                        .map_or(0.0, |p| p.entry_setback);
                    let gap = (approach.length - other.arc - o_entry - other.len * 0.5).max(0.0);
                    if other.speed <= STALL_SPEED_MS && gap > 0.5 && other.claim_node != node {
                        continue;
                    }
                    if travel_time(gap, other.speed, other.max_speed) <= clearance_time {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// True when no circulating vehicle on `roundabout_id` is occupying or approaching
    /// the entry conflict zone onto `exit_ring_lane` within `entry_clear_time`.
    /// Purely topological + directional, so CW (LHT) and CCW (RHT) rings behave symmetrically.
    fn roundabout_ring_clear(
        &self,
        net: &Network,
        i: usize,
        exit_ring_lane: LaneId,
        roundabout_id: u64,
        entry_clear_time: f64,
    ) -> bool {
        let car = &self.cars[i];
        let approach = &net.lanes[car.lane as usize];
        let exit_lane = &net.lanes[exit_ring_lane as usize];
        let entry_pt = *approach.pts.last().unwrap_or(&net.nodes[approach.end_node as usize].pos);
        let conflict_pt = exit_lane.pts.first().copied().unwrap_or(entry_pt);
        let (entry_s, _) = geom::project_arc(&exit_lane.pts, &exit_lane.cum, entry_pt);
        let entry_node = approach.end_node;

        let ring_distance_to_entry = |start_lane: LaneId, start_arc: f64| -> Option<f64> {
            let sl = &net.lanes[start_lane as usize];
            if start_lane == exit_ring_lane {
                return (start_arc <= entry_s + 2.5).then(|| (entry_s - start_arc).max(0.0));
            }
            // Trace up to 4 circulating ring hops upstream -> downstream toward `exit_ring_lane` / `entry_node`.
            let mut cur = start_lane;
            let mut dist = (sl.length - start_arc).max(0.0);
            for _ in 0..4 {
                let l = &net.lanes[cur as usize];
                if l.end_node == entry_node || l.links.iter().any(|k| k.drivable && k.to == exit_ring_lane) {
                    return Some(dist + entry_s.max(0.0));
                }
                if dist > 45.0 {
                    return None;
                }
                let next_ring = l.links.iter().find(|k| {
                    k.drivable
                        && net.lanes[k.to as usize].in_roundabout
                        && net.lanes[k.to as usize].roundabout_id == Some(roundabout_id)
                });
                let Some(next_link) = next_ring else { break };
                cur = next_link.to;
                if cur == start_lane {
                    break;
                }
                dist += net.lanes[cur as usize].length;
            }
            None
        };

        for (j, other) in self.cars.iter().enumerate() {
            if j == i || !net.shares_surface(self.surface(i), self.surface(j)) {
                continue;
            }
            let o_lane = &net.lanes[other.lane as usize];
            let on_ring = (o_lane.in_roundabout && o_lane.roundabout_id == Some(roundabout_id))
                || (other.cornering()
                    && net.lanes[other.corner_from as usize].in_roundabout
                    && net.lanes[other.corner_from as usize].roundabout_id == Some(roundabout_id));
            if !on_ring {
                continue;
            }
            let direct_dist = geom::hypot(self.x[j] - conflict_pt[0], self.z[j] - conflict_pt[1]);
            // If `other` is already downstream on `exit_ring_lane` past our entry, it cleared the conflict zone.
            if other.lane == exit_ring_lane && !other.cornering() && other.arc > entry_s + other.len * 0.5 + 2.5 {
                continue;
            }
            let dist_opt = ring_distance_to_entry(other.lane, other.arc.max(0.0)).or_else(|| {
                if direct_dist <= other.len * 0.5 + car.len * 0.5 + 3.5 {
                    return Some(0.0);
                }
                if direct_dist <= 24.0 {
                    let (ofx, ofz) = self.yaw[j].sin_cos();
                    let dot = ((conflict_pt[0] - self.x[j]) * ofx + (conflict_pt[1] - self.z[j]) * ofz)
                        / direct_dist.max(1e-6);
                    if dot > 0.25 {
                        return Some(direct_dist);
                    }
                }
                None
            });
            let Some(dist) = dist_opt else { continue };
            let immediate_zone = other.len * 0.5 + car.len * 0.5 + 3.5;
            if dist <= immediate_zone || direct_dist <= immediate_zone {
                return false;
            }
            if other.speed <= STALL_SPEED_MS && dist > 10.0 && other.claim_node != entry_node {
                continue;
            }
            let effective_speed = other.speed.max(3.5);
            if travel_time(dist, effective_speed, other.max_speed.max(effective_speed)) <= entry_clear_time {
                return false;
            }
        }
        true
    }

    /// True when a vehicle stopped behind a RED signal with `turn_on_red == true`
    /// has completed its full stop and all conflicting cross-traffic / crosswalk /
    /// crossbike paths are clear for a legal curb-side turn-on-red.
    pub(super) fn turn_on_red_clear(&self, ctx: &StepCtx, i: usize, movement: usize) -> bool {
        let net = ctx.net;
        let car = &self.cars[i];
        let Some(arrival) = car.stop_arrival else {
            return false;
        };
        if ctx.time - arrival < TURN_ON_RED_STOP_DWELL_S {
            return false;
        }
        let lane = &net.lanes[car.lane as usize];
        let Some(link) = lane.links.get(car.next as usize) else {
            return false;
        };
        if !link.legal
            || !link.drivable
            || link.protected_arrow_only
            || link.movement != net.driving_side.curb_turn()
        {
            return false;
        }
        let plan = link.plan.as_ref();
        let entry = plan.map_or(0.0, |p| p.entry_setback);
        let cap = plan.map_or(LOCAL_CORNER_SPEED_MPS, |p| LOCAL_CORNER_SPEED_MPS.min(p.speed_cap.max(1.2)));
        let distance = (lane.length - car.arc - entry).max(0.0)
            + plan.map_or(0.0, |p| p.arc_len)
            + car.len * 0.5
            + CLAIM_RELEASE_MARGIN_M;
        if self.crossing_hold[i] <= distance
            || self.person_gap[i] <= distance
            || self.crossbike_turn_conflict(net, i)
            || self.cyclist_curb_turn_conflict(net, i)
        {
            return false;
        }
        let clearance_time = travel_time(distance, car.speed, cap) + 1.5;
        let node = lane.end_node;
        let incoming = junction_incoming_lanes(net, lane);
        for &other_lane in &incoming {
            if other_lane == car.lane {
                continue;
            }
            let Some(j) = self.last_on_lane(other_lane) else { continue };
            let other = &self.cars[j];
            let approach = &net.lanes[other_lane as usize];
            if other.lane != other_lane
                || !net.shares_surface(self.surface(i), self.surface(j))
            {
                continue;
            }
            if other.cornering() {
                return false;
            }
            match approach.control {
                ControlKind::Signal { junction, axis, .. }
                    if net.junctions[junction as usize].aspect_at(axis as usize, ctx.time) != GREEN => continue,
                ControlKind::MappedStop { .. } if other.stop_arrival.is_none() => continue,
                ControlKind::Stop { enforced: true, .. } if !other.stop_released => continue,
                ControlKind::RailGate { crossing_id, .. } if net.rail_gate_closed(crossing_id, ctx.time) => continue,
                _ => {
                    if !approaches_conflict(net, node, car.lane, car.next, movement, other) {
                        continue;
                    }
                    let o_entry = approach.links.get(other.next as usize).and_then(|l| l.plan.as_ref())
                        .map_or(0.0, |p| p.entry_setback);
                    let gap = (approach.length - other.arc - o_entry - other.len * 0.5).max(0.0);
                    if other.speed <= STALL_SPEED_MS && gap > 1.0 && other.claim_node != node {
                        continue;
                    }
                    if travel_time(gap, other.speed, other.max_speed) <= clearance_time {
                        return false;
                    }
                }
            }
        }
        true
    }
}
