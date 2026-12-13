//! Opt-in Emergency Services Director: police, ambulance, and tow dispatch,
//! forward siren pull-over corridors (curb pull-over & *Rettungsgasse*),
//! upstream dynamic lane-bypass around stalled/crash scenes, and guaranteed
//! scene clearance & lane reopening.
//!
//! Strictly gated behind `enabled` (`--traffic-emergencies`, OFF by default) so
//! baseline runs pay zero frame-time cost and preserve zero unintended collisions.

use crate::consts::MIN_BUMPER_GAP;
use crate::contract::EmergencyCorridorRule;
use crate::geom::{self, P2};
use crate::incidents::{IncidentAudioEvent, IncidentDirector, LaneBlockage};
use crate::network::{Lane, LaneId, Network};
use crate::output::{KIND_AMBULANCE, KIND_POLICE, KIND_TOW_TRUCK};
use crate::vehicles::Fleet;

/// Forward siren corridor perception reach ahead of an approaching emergency unit (m).
const SIREN_REACH_M: f64 = 85.0;
/// Clearance margin behind a passing emergency unit before civilians rejoin (m).
const SIREN_REAR_CLEAR_M: f64 = 18.0;
/// Maximum lateral pull-over / rejoin steering speed (m/s).
const PULLOVER_LAT_RATE_MPS: f64 = 1.6;
/// Safety inset from a curbed carriageway edge when no paved shoulder exists (m).
const CURB_EDGE_INSET_M: f64 = 0.15;

/// Lifecycle phase of a dispatched emergency unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponderPhase {
    EnRoute,
    OnScene,
    Completed,
}

/// One active emergency vehicle (`KIND_POLICE`, `KIND_AMBULANCE`, or `KIND_TOW_TRUCK`).
#[derive(Clone, Debug)]
pub struct ResponderUnit {
    pub car_id: u32,
    pub kind: u16,
    pub incident_id: u32,
    pub target_lane: LaneId,
    pub target_arc: f64,
    pub target_pos: P2,
    pub phase: ResponderPhase,
    pub service_elapsed_s: f64,
    pub service_required_s: f64,
}

/// Summary metrics for deterministic verification of emergency response.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmergencyStats {
    pub units_dispatched: u64,
    pub units_arrived: u64,
    pub scenes_cleared: u64,
    pub bypasses_completed: u64,
    /// Must stay 0: counts any civilian pull-over exceeding carriageway + verified shoulder bounds.
    pub sidewalk_pullover_violations: u64,
}

/// Opt-in emergency response & siren-corridor director on the single 60 Hz clock.
#[derive(Clone, Debug, Default)]
pub struct EmergencyDirector {
    pub enabled: bool,
    pub units: Vec<ResponderUnit>,
    pub stats: EmergencyStats,
    pub audio_events: Vec<IncidentAudioEvent>,
    bypassed_pairs: Vec<(u32, u32)>,
}

impl EmergencyDirector {
    pub fn new(enabled: bool) -> Self {
        Self { enabled, ..Default::default() }
    }

    pub fn drain_audio_events(&mut self) -> Vec<IncidentAudioEvent> {
        std::mem::take(&mut self.audio_events)
    }

    /// Compute the maximum legally paved lateral shift (metres, non-negative) from `lane`'s
    /// center toward side `want_left` (`true` = left of travel, `false` = right of travel)
    /// without mounting a sidewalk or crossing a bridge parapet.
    ///
    /// - Uses verified `lane.shoulder` if present on that side.
    /// - Otherwise strictly stays inside `(lane.width - car_wid) * 0.5 - CURB_EDGE_INSET_M`.
    pub fn max_safe_pullover_m(lane: &Lane, car_wid: f64, want_left: bool) -> f64 {
        let in_lane_room = ((lane.width - car_wid) * 0.5 - CURB_EDGE_INSET_M).max(0.0);
        if let Some(sh) = lane.shoulder {
            let shoulder_on_left = sh.curb_side < 0;
            if shoulder_on_left == want_left && sh.width_m > 0.0 {
                // Keep outer tire strictly inside shoulder outer edge: center <= offset + (sh.width - car_wid)/2.
                let outer_limit = (sh.offset_m + (sh.width_m - car_wid) * 0.5 - CURB_EDGE_INSET_M).max(in_lane_room);
                return outer_limit.min(sh.offset_m + sh.width_m * 0.5 - car_wid * 0.5);
            }
        }
        in_lane_room
    }

    /// Determine the pull-over direction in left-normal coordinates (`+1.0` left, `-1.0` right)
    /// for a civilian car on `lane` under `net.driving_side` and `net.emergency_rule`.
    pub fn pull_direction_left_sign(net: &Network, lane: &Lane) -> f64 {
        // Curb side in left-normal coordinates: -1.0 (right) in RHT, +1.0 (left) in LHT.
        let toward_curb = -net.driving_side.curb_side_sign();
        match net.emergency_rule {
            EmergencyCorridorRule::CurbPullOver => toward_curb,
            EmergencyCorridorRule::CenterRettungsgasse => {
                // Median-most lane pulls toward the median (+passing side); all others pull toward curb.
                let is_median_lane = lane.outer_lane_side < 0 || lane.passing.is_none();
                if is_median_lane && lane.outer_lane_side <= 0 {
                    net.driving_side.passing_side_sign()
                } else {
                    toward_curb
                }
            }
        }
    }

    /// Dispatch a responder of `unit_kind` upstream of `(target_lane, target_arc)`.
    pub fn dispatch_unit(
        &mut self,
        net: &Network,
        fleet: &mut Fleet,
        incident_id: u32,
        unit_kind: u16,
        target_lane: LaneId,
        target_arc: f64,
        seed: u32,
    ) -> Option<u32> {
        let target = net.lanes.get(target_lane as usize)?;
        if !target.alive {
            return None;
        }
        let (tx, tz, ..) = geom::at_arc(&target.pts, &target.cum, target_arc.clamp(0.0, target.length));

        // Prefer spawning upstream on the same lane (or a direct predecessor lane), staggered
        // behind any already-dispatched responder so multi-unit convoys never overlap.
        let mut spawn_lane = target_lane;
        let existing_for_inc = self.units.iter().filter(|u| u.incident_id == incident_id).count() as f64;
        let mut spawn_arc = (target_arc - 55.0 - existing_for_inc * 14.0).max(4.0);
        if target_arc < 22.0 {
            if let Some(&pred) = net.nodes[target.start_node as usize]
                .incoming
                .iter()
                .find(|&&l| net.lanes[l as usize].alive && net.lanes[l as usize].level == target.level)
            {
                spawn_lane = pred;
                spawn_arc = (net.lanes[pred as usize].length - 28.0 - existing_for_inc * 14.0).max(4.0);
            }
        }

        let idx = fleet.spawn_kind(net, spawn_lane, spawn_arc, 9.0, unit_kind, seed)?;
        let car = &mut fleet.cars[idx];
        car.emergency_strobe = true;
        car.emergency_red_override = true;
        car.max_speed = (net.lanes[spawn_lane as usize].max_speed * 1.25).max(12.0);
        let car_id = car.id;

        let service_required_s = match unit_kind {
            KIND_POLICE => 4.0,
            KIND_AMBULANCE => 5.0,
            KIND_TOW_TRUCK => 5.0,
            _ => 4.0,
        };
        self.units.push(ResponderUnit {
            car_id,
            kind: unit_kind,
            incident_id,
            target_lane,
            target_arc,
            target_pos: [tx, tz],
            phase: ResponderPhase::EnRoute,
            service_elapsed_s: 0.0,
            service_required_s,
        });
        self.stats.units_dispatched += 1;
        Some(car_id)
    }

    /// Advance emergency dispatch, forward siren pull-over corridor, upstream dynamic
    /// blockage bypass, and bounded scene clearance on the single 60 Hz clock.
    pub fn step(
        &mut self,
        net: &Network,
        fleet: &mut Fleet,
        incidents: &mut IncidentDirector,
        dt: f64,
        seed: u32,
    ) {
        if !self.enabled {
            return;
        }

        // 1. Dispatch units for any pending incident requests.
        for need in incidents.pending_dispatches() {
            let Some(inc) = incidents.active.iter().find(|i| i.id == need.incident_id) else {
                continue;
            };
            let (lane, arc) = (inc.lane, inc.arc);
            for (wanted, kind) in [
                (need.needs_police, KIND_POLICE),
                (need.needs_ambulance, KIND_AMBULANCE),
                (need.needs_tow, KIND_TOW_TRUCK),
            ] {
                if wanted
                    && self
                        .dispatch_unit(net, fleet, need.incident_id, kind, lane, arc, seed.wrapping_add(u32::from(kind)))
                        .is_some()
                {
                    incidents.mark_dispatched(need.incident_id, kind);
                }
            }
        }

        // 2. Advance active responder units (EnRoute -> OnScene -> Completed).
        let mut enroute_corridors: Vec<(LaneId, f64, P2, i8, u16)> = Vec::new();
        let on_scene_counts: Vec<(u32, usize)> = {
            let mut counts: std::collections::HashMap<u32, usize> = Default::default();
            for u in &self.units {
                if u.phase == ResponderPhase::OnScene {
                    *counts.entry(u.incident_id).or_default() += 1;
                }
            }
            counts.into_iter().collect()
        };
        for unit in &mut self.units {
            if unit.phase == ResponderPhase::Completed {
                continue;
            }
            let Some(ci) = fleet.cars.iter().position(|c| c.id == unit.car_id) else {
                continue;
            };
            let pos = [fleet.x[ci], fleet.z[ci]];
            let dist_to_scene = geom::hypot(pos[0] - unit.target_pos[0], pos[1] - unit.target_pos[1]);
            let already_staged = on_scene_counts
                .iter()
                .find(|&&(id, _)| id == unit.incident_id)
                .map_or(0, |&(_, n)| n) as f64;
            // Multi-unit nose-to-tail staging line behind the scene (12 m per staged vehicle).
            let staging_reach_m = 12.0 + already_staged * 12.0;
            match unit.phase {
                ResponderPhase::EnRoute => {
                    self.audio_events.push(IncidentAudioEvent::SirenActive { pos, kind: unit.kind });
                    let same_lane_near = fleet.cars[ci].lane == unit.target_lane
                        && (unit.target_arc - fleet.cars[ci].arc).abs() <= staging_reach_m;
                    if dist_to_scene <= staging_reach_m || same_lane_near {
                        unit.phase = ResponderPhase::OnScene;
                        unit.service_elapsed_s = 0.0;
                        self.stats.units_arrived += 1;
                        let car = &mut fleet.cars[ci];
                        car.speed = 0.0;
                        car.braking = true;
                        car.hazards = true;
                        car.emergency_strobe = true;
                    } else {
                        enroute_corridors.push((
                            fleet.cars[ci].lane,
                            fleet.cars[ci].arc,
                            pos,
                            fleet.level[ci],
                            unit.kind,
                        ));
                    }
                }
                ResponderPhase::OnScene => {
                    let car = &mut fleet.cars[ci];
                    car.speed = 0.0;
                    car.braking = true;
                    car.hazards = true;
                    car.emergency_strobe = true;
                    unit.service_elapsed_s += dt;
                    if unit.service_elapsed_s >= unit.service_required_s {
                        incidents.complete_responder_task(unit.incident_id, unit.kind, fleet);
                        unit.phase = ResponderPhase::Completed;
                        let car = &mut fleet.cars[ci];
                        car.hazards = false;
                        car.emergency_strobe = false;
                        car.emergency_red_override = false;
                        car.braking = false;
                        if incidents.active.iter().any(|i| i.id == unit.incident_id && i.resolved) {
                            self.stats.scenes_cleared += 1;
                        }
                    }
                }
                ResponderPhase::Completed => {}
            }
        }

        // 3. Forward siren pull-over corridor for civilian vehicles.
        self.apply_siren_corridor(net, fleet, incidents, &enroute_corridors, dt);

        // 4. Upstream dynamic lane bypass around active non-cleared blockages.
        let blockages = incidents.active_blockages();
        self.apply_blockage_bypass(net, fleet, incidents, &blockages, dt);
    }

    fn apply_siren_corridor(
        &mut self,
        net: &Network,
        fleet: &mut Fleet,
        incidents: &IncidentDirector,
        corridors: &[(LaneId, f64, P2, i8, u16)],
        dt: f64,
    ) {
        let step_lat = PULLOVER_LAT_RATE_MPS * dt;
        for i in 0..fleet.cars.len() {
            let c = &fleet.cars[i];
            if c.emergency_strobe || incidents.is_vehicle_involved(c.id) {
                continue;
            }
            // Clear intersections first: NEVER stop or pull over inside a corner/intersection box!
            if c.cornering() {
                continue;
            }
            let lane = &net.lanes[c.lane as usize];
            let my_pos = [fleet.x[i], fleet.z[i]];
            let my_level = fleet.level[i];

            let in_siren_corridor = corridors.iter().any(|&(e_lane, e_arc, e_pos, e_level, _)| {
                if e_level != my_level {
                    return false;
                }
                if e_lane == c.lane {
                    let ahead = c.arc - e_arc;
                    ahead >= -SIREN_REAR_CLEAR_M && ahead <= SIREN_REACH_M
                } else {
                    // Parallel lane on the same street segment within siren reach.
                    net.lanes[e_lane as usize].segment == lane.segment
                        && geom::hypot(my_pos[0] - e_pos[0], my_pos[1] - e_pos[1]) <= SIREN_REACH_M
                }
            });

            if in_siren_corridor {
                let dir_left = Self::pull_direction_left_sign(net, lane);
                let want_left = dir_left > 0.0;
                let max_safe = Self::max_safe_pullover_m(lane, c.wid, want_left);
                let target_lat = dir_left * max_safe;
                let car = &mut fleet.cars[i];
                car.turn_side = if want_left { 1 } else { -1 };
                let delta = (target_lat - car.lateral_offset).clamp(-step_lat, step_lat);
                car.lateral_offset += delta;
                if car.lateral_offset.abs() > max_safe + 1e-6 {
                    self.stats.sidewalk_pullover_violations += 1;
                }
                car.yielding_to_siren = true;
                fleet.write_pose(net, i);
            } else if fleet.cars[i].yielding_to_siren {
                // Smoothly signal traffic-side blinker and rejoin lane center once emergency unit clears.
                let car = &mut fleet.cars[i];
                let prev = car.lateral_offset;
                if prev.abs() > 1e-4 {
                    car.turn_side = if prev > 0.0 { -1 } else { 1 };
                    let delta = (-prev).clamp(-step_lat, step_lat);
                    car.lateral_offset += delta;
                    if car.lateral_offset.abs() <= 1e-4 {
                        car.lateral_offset = 0.0;
                        car.turn_side = 0;
                        car.yielding_to_siren = false;
                    }
                } else {
                    car.turn_side = 0;
                    car.yielding_to_siren = false;
                }
                fleet.write_pose(net, i);
            }
        }
    }

    fn apply_blockage_bypass(
        &mut self,
        net: &Network,
        fleet: &mut Fleet,
        incidents: &IncidentDirector,
        blockages: &[LaneBlockage],
        dt: f64,
    ) {
        if blockages.is_empty() {
            return;
        }
        let step_lat = PULLOVER_LAT_RATE_MPS * dt;
        for &blk in blockages {
            let lane = &net.lanes[blk.lane as usize];
            if !lane.alive {
                continue;
            }
            for i in 0..fleet.cars.len() {
                let c = &fleet.cars[i];
                if c.lane != blk.lane || c.cornering() || c.emergency_strobe || c.yielding_to_siren || incidents.is_vehicle_involved(c.id) {
                    continue;
                }
                let in_bypass_zone = c.arc >= blk.arc_start - 32.0 && c.arc <= blk.arc_end + 8.0;
                if !in_bypass_zone {
                    continue;
                }
                // Option 1: adjacent same-direction lane (lane.passing) -> clean tangent lane shift!
                if let Some(pass) = lane.passing {
                    let to = &net.lanes[pass.to as usize];
                    if to.alive
                        && to.allows_vehicle(u16::from(c.kind), c.len, c.wid)
                        && c.arc < blk.arc_start - MIN_BUMPER_GAP
                    {
                        let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, c.arc);
                        let (to_s, to_lat) = geom::project_arc(&to.pts, &to.cum, [x, z]);
                        let dist = geom::passing_distance(to_lat.abs().max(lane.width));
                        let to_end = (to_s + dist).min(to.length - 1.0);
                        let (tx, tz, ..) = geom::at_arc(&to.pts, &to.cum, to_end);
                        let clear_on_to = !fleet.cars.iter().enumerate().any(|(j, o)| {
                            j != i && o.lane == pass.to && (o.arc - to_s).abs() < (c.len + o.len) * 0.5 + 4.0
                        });
                        if clear_on_to
                            && let Some(plan) = geom::passing_plan([x, z], [tx, tz], [dx, dz], lane.length - c.arc, to_end)
                        {
                            let car = &mut fleet.cars[i];
                            car.turn_side = plan.turn_side;
                            car.corner_from = car.lane;
                            car.corner_link = crate::vehicles::NO_LINK;
                            car.corner_s = 0.0;
                            car.arc = to_end - plan.arc_len;
                            car.lane = pass.to;
                            car.corner_replan = Some(Box::new(plan));
                            let pair = (car.id, blk.incident_id);
                            if !self.bypassed_pairs.contains(&pair) {
                                self.bypassed_pairs.push(pair);
                                self.stats.bypasses_completed += 1;
                            }
                            continue;
                        }
                    }
                }
                // Option 2: single-lane road bypass on passing side when opposing sightline is clear.
                let pass_dir = net.driving_side.passing_side_sign(); // +1 left in RHT, -1 right in LHT
                let bypass_lat = pass_dir * (lane.width * 0.95);
                let oncoming_blocked = fleet.cars.iter().enumerate().any(|(j, o)| {
                    j != i
                        && o.lane != blk.lane
                        && net.lanes[o.lane as usize].segment == lane.segment
                        && geom::hypot(fleet.x[j] - blk.pos[0], fleet.z[j] - blk.pos[1]) < 45.0
                });
                if c.arc <= blk.arc_end + 4.0 && !oncoming_blocked {
                    let car = &mut fleet.cars[i];
                    car.turn_side = if pass_dir > 0.0 { 1 } else { -1 };
                    let delta = (bypass_lat - car.lateral_offset).clamp(-step_lat, step_lat);
                    car.lateral_offset += delta;
                    fleet.write_pose(net, i);
                } else if c.arc > blk.arc_end + 4.0 {
                    let car = &mut fleet.cars[i];
                    let delta = (-car.lateral_offset).clamp(-step_lat, step_lat);
                    car.lateral_offset += delta;
                    if car.lateral_offset.abs() <= 0.05 {
                        car.lateral_offset = 0.0;
                        car.turn_side = 0;
                        let pair = (car.id, blk.incident_id);
                        if !self.bypassed_pairs.contains(&pair) {
                            self.bypassed_pairs.push(pair);
                            self.stats.bypasses_completed += 1;
                        }
                    }
                    fleet.write_pose(net, i);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::{FIXED_STEP_S, PERSON_CELL_M};
    use crate::contract::{
        ContractLaneRole, DrivableLane, DrivingSide, EmergencyShoulder, StreetContract, StripKind,
        TrafficGraph, VehicleEnvelope,
    };
    use crate::grid::Grid;
    use crate::incidents::{IncidentConfig, IncidentKind};
    use crate::rng::Mulberry32;
    use crate::standards::{SignalTiming, Standards, StreetDims};
    use crate::vehicles::StepCtx;

    fn dims_timing() -> (StreetDims, SignalTiming) {
        let paths = eo_data::DataPaths::discover().unwrap();
        let standards = Standards::load(&paths).unwrap();
        (StreetDims::from_standards(&standards).unwrap(), SignalTiming::from_standards(&standards).unwrap())
    }

    fn corridor_contract(side: DrivingSide, rule: EmergencyCorridorRule, with_shoulder: bool, two_lanes: bool, d: &StreetDims) -> StreetContract {
        let w = d.state_lane_m;
        let s = side.sign();
        let env = VehicleEnvelope { max_length_m: 13.0, max_width_m: d.vehicle_width_max_m, max_height_m: 4.2, min_turn_radius_m: 12.0 };
        let mut lanes = vec![
            DrivableLane {
                id: 1, corridor_id: 1, way_id: "Corridor".into(), level_id: 0,
                kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                centerline_3d: vec![[0.0, 0.0, 0.0], [260.0, 0.0, 0.0]],
                width_m: w, speed_limit_mps: 13.0, envelope: env,
                left_change_legal: two_lanes && side == DrivingSide::Right,
                right_change_legal: two_lanes && side == DrivingSide::Left,
                approach_control: Default::default(),
                in_roundabout: false,
                roundabout_id: None,
                no_lane_change_zones: vec![],
            },
            DrivableLane {
                id: 3, corridor_id: 2, way_id: "Corridor".into(), level_id: 0,
                kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                centerline_3d: vec![[260.0, 0.0, 0.0], [420.0, 0.0, 0.0]],
                width_m: w, speed_limit_mps: 13.0, envelope: env,
                left_change_legal: false, right_change_legal: false,
                approach_control: Default::default(),
                in_roundabout: false,
                roundabout_id: None,
                no_lane_change_zones: vec![],
            },
        ];
        if two_lanes {
            // Passing/median lane on passing side (-z in RHT, +z in LHT).
            lanes.push(DrivableLane {
                id: 2, corridor_id: 1, way_id: "Corridor".into(), level_id: 0,
                kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                centerline_3d: vec![[0.0, 0.0, -w * s], [260.0, 0.0, -w * s]],
                width_m: w, speed_limit_mps: 13.0, envelope: env,
                left_change_legal: false, right_change_legal: false,
                approach_control: Default::default(),
                in_roundabout: false,
                roundabout_id: None,
                no_lane_change_zones: vec![],
            });
            lanes.push(DrivableLane {
                id: 4, corridor_id: 2, way_id: "Corridor".into(), level_id: 0,
                kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                centerline_3d: vec![[260.0, 0.0, -w * s], [420.0, 0.0, -w * s]],
                width_m: w, speed_limit_mps: 13.0, envelope: env,
                left_change_legal: false, right_change_legal: false,
                approach_control: Default::default(),
                in_roundabout: false,
                roundabout_id: None,
                no_lane_change_zones: vec![],
            });
        }
        let shoulders = if with_shoulder {
            let sh_w = d.shoulder_right_m;
            vec![EmergencyShoulder {
                lane_id: 1,
                curb_side: if side == DrivingSide::Right { 1 } else { -1 },
                offset_m: w * 0.5 + sh_w * 0.5,
                width_m: sh_w,
                level_id: 0,
            }]
        } else {
            vec![]
        };
        StreetContract {
            driving_side: side,
            rulebook_id: "emg-test".into(),
            traffic_graph: TrafficGraph {
                lanes,
                turn_arcs: vec![],
                tapers: vec![],
                merges: vec![],
                conflicts: vec![],
                emergency_corridor: rule,
                emergency_shoulders: shoulders,
                ..Default::default()
            },
            parking_map: Default::default(),
            pedestrian_graph: Default::default(),
            signal_plans: vec![],
            signs: vec![],
            signal_heads: vec![],
        }
    }

    #[test]
    fn emergency_dispatch_siren_pullover_and_scene_recovery_succeed_in_rht_and_lht() {
        let (d, timing) = dims_timing();
        for side in [DrivingSide::Right, DrivingSide::Left] {
            let contract = corridor_contract(side, EmergencyCorridorRule::CurbPullOver, true, false, &d);
            let mut net = Network::new(timing.clone());
            let ids = net.add_contract(&contract, &d);
            let lane = ids[&1];

            let mut fleet = Fleet::default();
            let mut rng = Mulberry32::new(91);
            // Incident victim cars at 140 m, civilian ahead of responder at 105 m.
            let _v0 = fleet.spawn_kind(&net, lane, 144.0, 6.0, crate::output::KIND_SEDAN, 91).unwrap();
            let _v1 = fleet.spawn_kind(&net, lane, 136.0, 6.0, crate::output::KIND_TAXI, 91).unwrap();
            let civ = fleet.spawn_kind(&net, lane, 105.0, 7.0, crate::output::KIND_SEDAN, 91).unwrap();

            let mut inc = IncidentDirector::new(IncidentConfig {
                incidents: true,
                emergencies: true,
                injury_fx: true,
                seed: 91,
                spawn_interval_s: f64::INFINITY,
                ..Default::default()
            });
            let mut emg = EmergencyDirector::new(true);
            let id = inc
                .trigger_incident(IncidentKind::SevereCrash, lane, 140.0, &mut fleet, &net, 0.0, false)
                .unwrap();

            let grid = Grid::new(PERSON_CELL_M);
            let expected_curb_sign: i8 = if side == DrivingSide::Right { -1 } else { 1 };
            let mut civ_pulled_over = false;
            let mut civ_signaled_curb = false;

            for step in 1..=2400 {
                let time = step as f64 * FIXED_STEP_S;
                let ctx = StepCtx { net: &net, time, seed_int: 91, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
                fleet.sense(&net, &[], &[], &grid, &[]);
                fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
                fleet.settle_claims(&net);
                inc.step(&net, &mut fleet, time, FIXED_STEP_S);
                emg.step(&net, &mut fleet, &mut inc, FIXED_STEP_S, 91);

                if fleet.cars[civ].lateral_offset * (expected_curb_sign as f64) > 1.0 {
                    civ_pulled_over = true;
                }
                if fleet.cars[civ].yielding_to_siren && fleet.cars[civ].turn_side == expected_curb_sign {
                    civ_signaled_curb = true;
                }
                if inc.active.iter().all(|i| i.resolved) && fleet.cars[civ].lateral_offset.abs() < 0.05 {
                    break;
                }
            }
            assert!(civ_signaled_curb, "{side:?} civilian must signal curb-side blinker for siren");
            assert!(civ_pulled_over, "{side:?} civilian must pull onto verified shoulder");
            assert_eq!(emg.stats.sidewalk_pullover_violations, 0, "{side:?} zero sidewalk pull-overs");
            assert_eq!(emg.stats.units_dispatched, 3, "{side:?} severe crash dispatches police + EMS + tow");
            assert_eq!(emg.stats.units_arrived, 3, "{side:?} 100% dispatch arrival");
            assert!(inc.active.iter().find(|i| i.id == id).unwrap().resolved, "{side:?} 100% scene recovery");
            assert!(inc.active_blockages().is_empty(), "{side:?} lane guaranteed reopened");
        }
    }

    #[test]
    fn narrow_curbed_street_and_rettungsgasse_never_mount_sidewalks() {
        let (d, timing) = dims_timing();
        // 1. Narrow curbed street WITHOUT shoulder -> lateral pull-over strictly bounded inside lane!
        let narrow = corridor_contract(DrivingSide::Right, EmergencyCorridorRule::CurbPullOver, false, false, &d);
        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&narrow, &d);
        let lane = &net.lanes[ids[&1] as usize];
        let sedan_w = 2.03;
        let max_pull = EmergencyDirector::max_safe_pullover_m(lane, sedan_w, false);
        assert!(
            max_pull + sedan_w * 0.5 <= lane.width * 0.5 - CURB_EDGE_INSET_M + 1e-6,
            "narrow curbed pull-over {max_pull:.2}m must remain strictly inside carriageway (zero sidewalk mount)"
        );

        // 2. European multi-lane CenterRettungsgasse -> median lane pulls left (+), outer lane pulls right (-).
        let eu = corridor_contract(DrivingSide::Right, EmergencyCorridorRule::CenterRettungsgasse, true, true, &d);
        let mut eu_net = Network::new(timing);
        let eu_ids = eu_net.add_contract(&eu, &d);
        eu_net.lanes[eu_ids[&2] as usize].outer_lane_side = -1; // median lane
        eu_net.lanes[eu_ids[&1] as usize].outer_lane_side = 1;  // curb lane
        assert_eq!(EmergencyDirector::pull_direction_left_sign(&eu_net, &eu_net.lanes[eu_ids[&2] as usize]), 1.0);
        assert_eq!(EmergencyDirector::pull_direction_left_sign(&eu_net, &eu_net.lanes[eu_ids[&1] as usize]), -1.0);
    }

    #[test]
    fn mid_road_breakdown_triggers_dynamic_lane_bypass_and_tow_reopening() {
        let (d, timing) = dims_timing();
        let contract = corridor_contract(DrivingSide::Right, EmergencyCorridorRule::CurbPullOver, true, true, &d);
        let mut net = Network::new(timing);
        let ids = net.add_contract(&contract, &d);
        let slow_lane = ids[&1];
        let pass_lane = ids[&2];

        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(101);
        let _stalled = fleet.spawn_kind(&net, slow_lane, 120.0, 0.0, crate::output::KIND_SEDAN, 101).unwrap();
        let follower = fleet.spawn_kind(&net, slow_lane, 75.0, 9.0, crate::output::KIND_TAXI, 101).unwrap();

        let mut inc = IncidentDirector::new(IncidentConfig {
            incidents: true,
            emergencies: true,
            injury_fx: true,
            seed: 101,
            ..Default::default()
        });
        let mut emg = EmergencyDirector::new(true);
        let id = inc
            .trigger_incident(IncidentKind::MidRoadBreakdown, slow_lane, 120.0, &mut fleet, &net, 0.0, false)
            .unwrap();

        let grid = Grid::new(PERSON_CELL_M);
        for step in 1..=2400 {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx { net: &net, time, seed_int: 101, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
            fleet.sense(&net, &[], &[], &grid, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            inc.step(&net, &mut fleet, time, FIXED_STEP_S);
            emg.step(&net, &mut fleet, &mut inc, FIXED_STEP_S, 101);
            // Zero overlaps between stalled car and bypassing follower.
            let p0 = (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid);
            let p1 = (fleet.x[follower], fleet.z[follower], fleet.yaw[follower], fleet.cars[follower].len, fleet.cars[follower].wid);
            assert_eq!(geom::obb_penetration(p0, p1), 0.0, "bypass overlap at {time:.2}s");
            if inc.active.iter().all(|i| i.resolved) && fleet.x[follower] > 160.0 {
                break;
            }
        }
        assert!(emg.stats.bypasses_completed >= 1, "upstream car must dynamically bypass stalled breakdown");
        assert_eq!(fleet.cars[follower].lane, pass_lane, "follower bypassed smoothly via adjacent lane");
        assert_eq!(emg.stats.units_arrived, 1, "tow truck arrived at breakdown");
        assert!(inc.active.iter().find(|i| i.id == id).unwrap().resolved, "tow cleared breakdown and reopened lane");
        assert!(inc.active_blockages().is_empty());
    }
}
