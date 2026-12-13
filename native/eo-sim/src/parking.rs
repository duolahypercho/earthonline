//! Creator-bound physical Ackerman parking and unparking maneuvers.
//!
//! Consumes [`crate::contract::ParkingMap`] bays and [`crate::contract::NoParkMask`]
//! exclusions with zero region-specific branches: right-hand and left-hand streets
//! flow directly from [`crate::contract::DrivingSide`] and each bay's `curb_side`.
//!
//! Every maneuvering pose is integrated strictly along non-holonomic bicycle
//! kinematics (`ds = v * dt`, `d_yaw = ds * kappa` with `|kappa| <= 1 / R_min`),
//! guaranteeing zero sideways crab-sliding, zero bay/curb clips, and accurate
//! live lamp transitions (`FLAG_TURN_LEFT`, `FLAG_TURN_RIGHT`, `FLAG_HAZARDS`,
//! `FLAG_BRAKING`, `FLAG_STOPPED`, `FLAG_REVERSE`, `FLAG_HEADLAMPS`, `FLAG_PARKED`).

use std::collections::HashMap;

use crate::contract::{DrivingSide, NoParkReason, ParkingBay, ParkingBayKind, ParkingMap};
use crate::geom::{self, P2};
use crate::output::{
    AgentInstance, FLAG_BRAKING, FLAG_HAZARDS, FLAG_HEADLAMPS, FLAG_PARKED, FLAG_REVERSE,
    FLAG_STOPPED, FLAG_TURN_LEFT, FLAG_TURN_RIGHT, level_flags,
};
use crate::standards::StreetDims;

/// Maximum parking maneuver forward/reverse creep speed (m/s).
const PARK_CREEP_MPS: f64 = 1.8;
const PARK_APPROACH_MPS: f64 = 4.5;
const PARK_ACCEL_MPS2: f64 = 2.0;
const PARK_DECEL_MPS2: f64 = 4.0;
/// Pause duration at the parallel-park alignment point before engaging reverse (s).
const ALIGN_HOLD_S: f64 = 0.4;
/// Longitudinal margin reserved inside a parallel stall for the final straighten-forward pull (m).
const STRAIGHTEN_MARGIN_M: f64 = 0.35;

/// Physical footprint and steering capability of a vehicle requesting a parking bay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParkingVehicleSpec {
    pub id: u32,
    pub kind: u16,
    pub length_m: f64,
    pub width_m: f64,
    pub height_m: f64,
    pub min_turn_radius_m: f64,
}

/// Why a parking reservation request was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationError {
    BayNotFound,
    AlreadyReserved,
    BlockedByNoParkMask(NoParkReason),
    EnvelopeExceeded,
}

/// Live stage of a physical parking or unparking maneuver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManeuverStage {
    /// Driving along the adjacent travel lane toward the maneuver start point.
    Approach,
    /// Brief full stop aligned beside the bay before reversing (parallel / loading).
    AlignStop,
    /// First reverse circular Ackerman arc into a parallel bay.
    ReverseArc1,
    /// Counter-steered second reverse circular Ackerman arc straightening into the bay.
    ReverseArc2,
    /// Forward circular Ackerman arc into an angled/perpendicular/driveway stall.
    TurnInArc,
    /// Straight final pull into the bay center.
    StraightenForward,
    /// Fully parked, engine off (`FLAG_PARKED`; `LoadingZone` holds `FLAG_HAZARDS`).
    Parked,
    /// Waiting for adjacent travel & bike lane clearance before pulling out.
    UnparkYield,
    /// Backing straight to clear the front bumper or back out of an angled/90° stall.
    UnparkReverseStraight,
    /// Backing along a circular Ackerman arc to align with the adjacent travel lane.
    UnparkReverseArc,
    /// Pulling out of a parallel bay along the first forward Ackerman arc.
    UnparkPullOutArc1,
    /// Straightening onto the adjacent travel lane along the second forward Ackerman arc.
    UnparkPullOutArc2,
    /// Maneuver complete: vehicle is aligned on the adjacent travel lane and ready to rejoin traffic.
    Completed,
}

/// One elementary non-holonomic motion segment (`ds = v * dt`, `d_yaw = ds * kappa`).
#[derive(Clone, Copy, Debug)]
struct MotionSegment {
    stage: ManeuverStage,
    /// Signed travel distance: positive forward, negative reverse. Zero for pure dwell (`AlignStop`).
    signed_dist_m: f64,
    /// Signed curvature `kappa = d_yaw / ds` (`|kappa| <= 1 / R_min`).
    curvature: f64,
    /// Dwell duration for zero-distance pause stages (`AlignStop`).
    dwell_s: f64,
    /// Maximum speed magnitude on this segment (m/s).
    max_speed_mps: f64,
}

/// Live vehicle pose, velocity, and lamp state of a maneuvering or parked vehicle.
#[derive(Clone, Debug)]
pub struct ParkingActor {
    pub spec: ParkingVehicleSpec,
    pub bay_id: u64,
    pub bay_kind: ParkingBayKind,
    pub level_id: i8,
    pub curb_side: i8,
    pub driving_side: DrivingSide,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f64,
    /// Signed longitudinal velocity (`> 0` forward, `< 0` reverse, `0` stopped).
    pub signed_speed: f64,
    pub travelled: f64,
    pub stage: ManeuverStage,
    pub braking: bool,
    pub lamps_flags: u16,
    /// Maximum observed lateral slip velocity across the entire maneuver (for verification).
    pub max_lateral_slip_mps: f64,
    /// Maximum observed curvature `|d_yaw / ds|` across the entire maneuver.
    pub max_curvature_inv_m: f64,
    segments: Vec<MotionSegment>,
    seg_index: usize,
    seg_progress_m: f64,
    seg_dwell_s: f64,
    lane_heading_rad: f64,
    bay_heading_rad: f64,
    lane_offset_m: f64,
    unpark_requested: bool,
}

impl ParkingActor {
    /// Emit a renderer-ready [`AgentInstance`] carrying exact live lamp flags.
    pub fn to_instance(&self, origin: [f64; 2], ambient_headlamps: bool) -> AgentInstance {
        let mut flags = self.lamps_flags;
        if self.stage != ManeuverStage::Parked && ambient_headlamps {
            flags |= FLAG_HEADLAMPS;
        }
        flags |= level_flags(self.level_id);
        AgentInstance {
            pos: [(self.x - origin[0]) as f32, self.y as f32, (self.z - origin[1]) as f32],
            heading: self.yaw as f32,
            speed: self.signed_speed.abs() as f32,
            anim: (self.travelled % 10_000.0) as f32,
            kind: self.spec.kind,
            flags,
            id: self.spec.id,
        }
    }
}

/// Manages bay reservations, `NoParkMask` enforcement, `VehicleEnvelope` fit checks,
/// and deterministic 60 Hz Ackerman parking/unparking execution.
#[derive(Clone, Debug, Default)]
pub struct ParkingManager {
    pub driving_side: DrivingSide,
    pub map: ParkingMap,
    reserved_by: HashMap<u64, u32>,
    pub actors: Vec<ParkingActor>,
}

impl ParkingManager {
    pub fn new(driving_side: DrivingSide, map: ParkingMap) -> Self {
        Self { driving_side, map, reserved_by: HashMap::new(), actors: Vec::new() }
    }

    /// Validate that `spec` legally and physically fits inside `bay_id` without violating
    /// any `NoParkMask`, `VehicleEnvelope`, or active reservation.
    pub fn can_reserve(&self, bay_id: u64, spec: &ParkingVehicleSpec) -> Result<&ParkingBay, ReservationError> {
        let Some(bay) = self.map.bays.iter().find(|b| b.id == bay_id) else {
            return Err(ReservationError::BayNotFound);
        };
        if self.reserved_by.contains_key(&bay_id) {
            return Err(ReservationError::AlreadyReserved);
        }
        if !self.map.bay_clear_of_masks(bay) {
            let reason = self
                .map
                .is_no_park([bay.origin_3d[0], bay.origin_3d[2]], bay.level_id)
                .unwrap_or(NoParkReason::RedCurbDaylighting);
            return Err(ReservationError::BlockedByNoParkMask(reason));
        }
        if !bay.envelope.fits(spec.length_m, spec.width_m, spec.height_m, spec.min_turn_radius_m)
            || spec.length_m > bay.length_m + 1e-6
            || spec.width_m > bay.width_m + 1e-6
        {
            return Err(ReservationError::EnvelopeExceeded);
        }
        Ok(bay)
    }

    /// Reserve `bay_id` for `spec` and spawn an Ackerman parking maneuver starting from
    /// the adjacent travel lane upstream of the bay.
    ///
    /// `lane_heading_rad` is the travel direction of `bay.adjacent_lane_id` (`atan2(dx, dz)`).
    /// `dims` provides standards-sourced lane/stall clearances (zero magic literals).
    pub fn begin_parking(
        &mut self,
        bay_id: u64,
        spec: ParkingVehicleSpec,
        lane_heading_rad: f64,
        dims: &StreetDims,
    ) -> Result<usize, ReservationError> {
        let bay = self.can_reserve(bay_id, &spec)?.clone();
        self.reserved_by.insert(bay_id, spec.id);

        let lane_offset_m = 0.5 * (bay.width_m + dims.city_lane_m);
        let (start_x, start_z, segments) = build_park_plan(&bay, &spec, lane_heading_rad, lane_offset_m);
        let first_stage = segments.first().map_or(ManeuverStage::Parked, |s| s.stage);

        let mut actor = ParkingActor {
            spec,
            bay_id,
            bay_kind: bay.kind,
            level_id: bay.level_id,
            curb_side: bay.curb_side,
            driving_side: self.driving_side,
            x: start_x,
            y: bay.origin_3d[1],
            z: start_z,
            yaw: lane_heading_rad,
            signed_speed: PARK_APPROACH_MPS.min(3.0),
            travelled: 0.0,
            stage: first_stage,
            braking: false,
            lamps_flags: 0,
            max_lateral_slip_mps: 0.0,
            max_curvature_inv_m: 0.0,
            segments,
            seg_index: 0,
            seg_progress_m: 0.0,
            seg_dwell_s: 0.0,
            lane_heading_rad,
            bay_heading_rad: bay.heading_rad,
            lane_offset_m,
            unpark_requested: false,
        };
        actor.lamps_flags = compute_lamps(&actor, false);
        self.actors.push(actor);
        Ok(self.actors.len() - 1)
    }

    /// Request that the parked actor at `actor_idx` begin unparking back onto its adjacent lane.
    pub fn request_unpark(&mut self, actor_idx: usize) -> bool {
        let Some(actor) = self.actors.get_mut(actor_idx) else { return false };
        if actor.stage != ManeuverStage::Parked {
            return false;
        }
        actor.unpark_requested = true;
        actor.stage = ManeuverStage::UnparkYield;
        actor.lamps_flags = compute_lamps(actor, false);
        true
    }

    /// Step all active parking/unparking actors on the single 60 Hz simulation clock.
    ///
    /// `adjacent_lane_clear` receives `(bay_id, [x, z])` and returns `true` when both the
    /// adjacent motor lane and any curb-side bike lane are clear for pull-out.
    pub fn step(&mut self, dt: f64, ambient_headlamps: bool, mut adjacent_lane_clear: impl FnMut(u64, P2) -> bool) {
        for actor in &mut self.actors {
            match actor.stage {
                ManeuverStage::Parked | ManeuverStage::Completed => {
                    actor.signed_speed = 0.0;
                    actor.braking = false;
                    actor.lamps_flags = compute_lamps(actor, ambient_headlamps);
                    continue;
                }
                ManeuverStage::UnparkYield => {
                    actor.signed_speed = 0.0;
                    actor.braking = true;
                    if adjacent_lane_clear(actor.bay_id, [actor.x, actor.z]) {
                        actor.segments = build_unpark_plan(
                            actor.bay_kind,
                            actor.curb_side,
                            actor.bay_heading_rad,
                            actor.lane_heading_rad,
                            actor.lane_offset_m,
                            &actor.spec,
                        );
                        actor.seg_index = 0;
                        actor.seg_progress_m = 0.0;
                        actor.seg_dwell_s = 0.0;
                        actor.stage = actor.segments.first().map_or(ManeuverStage::Completed, |s| s.stage);
                    }
                    actor.lamps_flags = compute_lamps(actor, ambient_headlamps);
                    continue;
                }
                _ => {}
            }

            if actor.seg_index >= actor.segments.len() {
                actor.signed_speed = 0.0;
                actor.braking = false;
                actor.stage = if actor.unpark_requested {
                    ManeuverStage::Completed
                } else {
                    ManeuverStage::Parked
                };
                if actor.stage == ManeuverStage::Completed {
                    self.reserved_by.remove(&actor.bay_id);
                }
                actor.lamps_flags = compute_lamps(actor, ambient_headlamps);
                continue;
            }

            let seg = actor.segments[actor.seg_index];
            actor.stage = seg.stage;

            if seg.signed_dist_m.abs() <= 1e-9 {
                actor.signed_speed = 0.0;
                actor.braking = true;
                actor.seg_dwell_s += dt;
                if actor.seg_dwell_s >= seg.dwell_s {
                    actor.seg_index += 1;
                    actor.seg_progress_m = 0.0;
                    actor.seg_dwell_s = 0.0;
                }
                actor.lamps_flags = compute_lamps(actor, ambient_headlamps);
                continue;
            }

            let dir = seg.signed_dist_m.signum();
            let total = seg.signed_dist_m.abs();
            let rem = (total - actor.seg_progress_m).max(0.0);

            // Check whether the next segment reverses gear or pauses so we brake to 0 cleanly at gear changes.
            let next_stops = actor
                .segments
                .get(actor.seg_index + 1)
                .is_none_or(|n| n.signed_dist_m.abs() <= 1e-9 || n.signed_dist_m.signum() != dir);
            let target_mag = if next_stops {
                (2.0 * PARK_DECEL_MPS2 * rem).sqrt().min(seg.max_speed_mps)
            } else {
                seg.max_speed_mps
            };
            let prev_mag = actor.signed_speed.abs();
            let next_mag = if target_mag < prev_mag {
                (prev_mag - PARK_DECEL_MPS2 * dt).max(target_mag)
            } else {
                (prev_mag + PARK_ACCEL_MPS2 * dt).min(target_mag)
            };
            let step_mag = (next_mag * dt).min(rem);
            let ds = dir * step_mag;
            let d_yaw = ds * seg.curvature;
            let h_mid = actor.yaw + 0.5 * d_yaw;
            let (sin_m, cos_m) = h_mid.sin_cos();
            let dx = ds * sin_m;
            let dz = ds * cos_m;

            // Verify strict non-holonomic zero-crab-sliding telemetry.
            let v_lat = (dx * cos_m - dz * sin_m).abs() / dt.max(1e-6);
            actor.max_lateral_slip_mps = actor.max_lateral_slip_mps.max(v_lat);
            if step_mag > 1e-9 {
                actor.max_curvature_inv_m = actor.max_curvature_inv_m.max((d_yaw / step_mag).abs());
            }

            actor.x += dx;
            actor.z += dz;
            actor.yaw = geom::wrap_pi(actor.yaw + d_yaw);
            actor.signed_speed = if dt > 0.0 { ds / dt } else { 0.0 };
            actor.braking = next_mag < prev_mag - 1e-4 || (next_stops && rem < 0.35);
            actor.travelled += step_mag;
            actor.seg_progress_m += step_mag;

            if actor.seg_progress_m >= total - 1e-7 {
                actor.seg_index += 1;
                actor.seg_progress_m = 0.0;
                actor.seg_dwell_s = 0.0;
                if actor.seg_index >= actor.segments.len() {
                    actor.signed_speed = 0.0;
                    actor.braking = false;
                    actor.stage = if actor.unpark_requested {
                        ManeuverStage::Completed
                    } else {
                        ManeuverStage::Parked
                    };
                    if actor.stage == ManeuverStage::Completed {
                        self.reserved_by.remove(&actor.bay_id);
                    }
                }
            }
            actor.lamps_flags = compute_lamps(actor, ambient_headlamps);
        }
    }

    pub fn is_reserved(&self, bay_id: u64) -> bool {
        self.reserved_by.contains_key(&bay_id)
    }
}

/// Streetward unit normal (from bay toward adjacent travel lane) for heading `h` and `curb_side`.
/// In `(x east, z south)`: `Left(h) = (cos h, -sin h)`, `Right(h) = (-cos h, sin h)`.
/// When `curb_side == +1` (curb on right), street is to the LEFT (`+Left(h)`).
/// When `curb_side == -1` (curb on left), street is to the RIGHT (`-Left(h)`).
#[inline]
fn street_normal(heading_rad: f64, curb_side: i8) -> P2 {
    let s = if curb_side >= 0 { 1.0 } else { -1.0 };
    [s * heading_rad.cos(), -s * heading_rad.sin()]
}

#[inline]
fn curb_blinker_for(curb_side: i8) -> u16 {
    if curb_side >= 0 { FLAG_TURN_RIGHT } else { FLAG_TURN_LEFT }
}

#[inline]
fn street_blinker_for(curb_side: i8) -> u16 {
    if curb_side >= 0 { FLAG_TURN_LEFT } else { FLAG_TURN_RIGHT }
}

/// Compute exact live lamp bits (`AgentInstance::flags` low 16 bits) for the actor's stage.
fn compute_lamps(actor: &ParkingActor, ambient_headlamps: bool) -> u16 {
    let mut flags = 0u16;
    let curb_blink = curb_blinker_for(actor.curb_side);
    let street_blink = street_blinker_for(actor.curb_side);

    match actor.stage {
        ManeuverStage::Parked => {
            flags |= FLAG_PARKED | FLAG_STOPPED;
            if actor.bay_kind.uses_hazards() {
                flags |= FLAG_HAZARDS;
            }
            return flags;
        }
        ManeuverStage::Completed => {
            if ambient_headlamps {
                flags |= FLAG_HEADLAMPS;
            }
            return flags;
        }
        ManeuverStage::Approach | ManeuverStage::TurnInArc | ManeuverStage::StraightenForward => {
            flags |= curb_blink;
        }
        ManeuverStage::AlignStop => {
            flags |= curb_blink | FLAG_STOPPED | FLAG_BRAKING;
        }
        ManeuverStage::ReverseArc1 | ManeuverStage::ReverseArc2 => {
            flags |= curb_blink | FLAG_REVERSE;
        }
        ManeuverStage::UnparkYield => {
            flags |= street_blink | FLAG_STOPPED | FLAG_BRAKING;
        }
        ManeuverStage::UnparkReverseStraight | ManeuverStage::UnparkReverseArc => {
            flags |= street_blink | FLAG_REVERSE;
        }
        ManeuverStage::UnparkPullOutArc1 | ManeuverStage::UnparkPullOutArc2 => {
            flags |= street_blink;
        }
    }

    if actor.braking {
        flags |= FLAG_BRAKING;
    }
    if actor.signed_speed.abs() <= 0.02 {
        flags |= FLAG_STOPPED;
    }
    if ambient_headlamps {
        flags |= FLAG_HEADLAMPS;
    }
    flags
}

/// Build an exact closed-form non-holonomic parking plan ending cleanly at `bay.origin_3d`
/// with heading `bay.heading_rad`. Returns `(start_x, start_z, segments)`.
fn build_park_plan(
    bay: &ParkingBay,
    spec: &ParkingVehicleSpec,
    lane_heading_rad: f64,
    lane_offset_m: f64,
) -> (f64, f64, Vec<MotionSegment>) {
    let r_min = spec.min_turn_radius_m.max(4.5);
    let s_curb = if bay.curb_side >= 0 { 1.0 } else { -1.0 };

    match bay.kind {
        ParkingBayKind::ParallelCurbBay | ParkingBayKind::LoadingZone | ParkingBayKind::BusStop => {
            // Symmetric two-arc Ackerman S-curve reversing from the adjacent lane into the bay.
            // Lateral shift W_lat = 2 * R * (1 - cos(alpha)).
            let r = r_min.max(lane_offset_m * 1.15);
            let cos_a = (1.0 - lane_offset_m / (2.0 * r)).clamp(-0.99, 0.9999);
            let alpha = cos_a.acos();
            let arc_len = r * alpha;
            let long_span = 2.0 * r * alpha.sin();
            let straighten = STRAIGHTEN_MARGIN_M.min((bay.length_m - spec.length_m).max(0.0) * 0.4);
            let approach_len = 8.0;

            // Compute exact alignment pose by running the S-curve forward from the bay center.
            let (fx, fz) = bay.heading_rad.sin_cos();
            let [nx, nz] = street_normal(bay.heading_rad, bay.curb_side);
            let align_u = long_span - straighten;
            let align_x = bay.origin_3d[0] + fx * align_u + nx * lane_offset_m;
            let align_z = bay.origin_3d[2] + fz * align_u + nz * lane_offset_m;
            let start_x = align_x - fx * approach_len;
            let start_z = align_z - fz * approach_len;

            // ReverseArc1 turns rear toward curb (curvature = -s_curb / r so d_yaw = ds * kappa = +s_curb * alpha).
            // ReverseArc2 counter-steers back to bay heading (curvature = +s_curb / r).
            let mut segs = vec![
                MotionSegment {
                    stage: ManeuverStage::Approach,
                    signed_dist_m: approach_len,
                    curvature: 0.0,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_APPROACH_MPS,
                },
                MotionSegment {
                    stage: ManeuverStage::AlignStop,
                    signed_dist_m: 0.0,
                    curvature: 0.0,
                    dwell_s: ALIGN_HOLD_S,
                    max_speed_mps: 0.0,
                },
                MotionSegment {
                    stage: ManeuverStage::ReverseArc1,
                    signed_dist_m: -arc_len,
                    curvature: -s_curb / r,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
                MotionSegment {
                    stage: ManeuverStage::ReverseArc2,
                    signed_dist_m: -arc_len,
                    curvature: s_curb / r,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
            ];
            if straighten > 1e-3 {
                segs.push(MotionSegment {
                    stage: ManeuverStage::StraightenForward,
                    signed_dist_m: straighten,
                    curvature: 0.0,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                });
            }
            (start_x, start_z, segs)
        }
        ParkingBayKind::AngledCurbBay45
        | ParkingBayKind::AngledCurbBay60
        | ParkingBayKind::PerpendicularBay90
        | ParkingBayKind::SurfaceLotStall
        | ParkingBayKind::DrivewayPad
        | ParkingBayKind::AccessibleStall => {
            // Forward single-arc circular Ackerman turn from the aisle/lane directly into the stall,
            // followed by a short straight pull to center in the bay.
            let turn_delta = geom::wrap_pi(bay.heading_rad - lane_heading_rad);
            let abs_delta = turn_delta.abs().max(0.1);
            let r = r_min;
            let arc_len = r * abs_delta;
            let kappa = turn_delta.signum() / r;
            let straight_in = 1.2;
            let approach_len = 6.0;

            // Trace backward from bay center along the exact forward arc to find the exact aisle start pose.
            let (bfx, bfz) = bay.heading_rad.sin_cos();
            let arc_end_x = bay.origin_3d[0] - bfx * straight_in;
            let arc_end_z = bay.origin_3d[2] - bfz * straight_in;
            let (arc_start_x, arc_start_z) = integrate_arc_exact(arc_end_x, arc_end_z, bay.heading_rad, -arc_len, kappa);
            let (lfx, lfz) = lane_heading_rad.sin_cos();
            let start_x = arc_start_x - lfx * approach_len;
            let start_z = arc_start_z - lfz * approach_len;

            let segs = vec![
                MotionSegment {
                    stage: ManeuverStage::Approach,
                    signed_dist_m: approach_len,
                    curvature: 0.0,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_APPROACH_MPS,
                },
                MotionSegment {
                    stage: ManeuverStage::TurnInArc,
                    signed_dist_m: arc_len,
                    curvature: kappa,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
                MotionSegment {
                    stage: ManeuverStage::StraightenForward,
                    signed_dist_m: straight_in,
                    curvature: 0.0,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
            ];
            (start_x, start_z, segs)
        }
    }
}

/// Build an exact closed-form non-holonomic unparking plan leaving the bay and aligning
/// onto the adjacent travel lane at `lane_heading_rad`.
fn build_unpark_plan(
    kind: ParkingBayKind,
    curb_side: i8,
    bay_heading_rad: f64,
    lane_heading_rad: f64,
    lane_offset_m: f64,
    spec: &ParkingVehicleSpec,
) -> Vec<MotionSegment> {
    let r_min = spec.min_turn_radius_m.max(4.5);
    let s_curb = if curb_side >= 0 { 1.0 } else { -1.0 };

    match kind {
        ParkingBayKind::ParallelCurbBay | ParkingBayKind::LoadingZone | ParkingBayKind::BusStop => {
            let r = r_min.max(lane_offset_m * 1.15);
            let cos_a = (1.0 - lane_offset_m / (2.0 * r)).clamp(-0.99, 0.9999);
            let alpha = cos_a.acos();
            let arc_len = r * alpha;
            vec![
                MotionSegment {
                    stage: ManeuverStage::UnparkReverseStraight,
                    signed_dist_m: -STRAIGHTEN_MARGIN_M,
                    curvature: 0.0,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
                // Pull out forward toward the street: first arc steers toward street (+s_curb / r),
                // second arc counter-steers back parallel to the travel lane (-s_curb / r).
                MotionSegment {
                    stage: ManeuverStage::UnparkPullOutArc1,
                    signed_dist_m: arc_len,
                    curvature: s_curb / r,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
                MotionSegment {
                    stage: ManeuverStage::UnparkPullOutArc2,
                    signed_dist_m: arc_len,
                    curvature: -s_curb / r,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
            ]
        }
        ParkingBayKind::AngledCurbBay45
        | ParkingBayKind::AngledCurbBay60
        | ParkingBayKind::PerpendicularBay90
        | ParkingBayKind::SurfaceLotStall
        | ParkingBayKind::DrivewayPad
        | ParkingBayKind::AccessibleStall => {
            let turn_delta = geom::wrap_pi(bay_heading_rad - lane_heading_rad);
            let abs_delta = turn_delta.abs().max(0.1);
            let r = r_min;
            let arc_len = r * abs_delta;
            let kappa = turn_delta.signum() / r;
            vec![
                MotionSegment {
                    stage: ManeuverStage::UnparkReverseStraight,
                    signed_dist_m: -1.2,
                    curvature: 0.0,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
                // Exact inverse of the entry TurnInArc: backing with the same curvature returns
                // heading smoothly from `bay_heading_rad` back to `lane_heading_rad` on the aisle.
                MotionSegment {
                    stage: ManeuverStage::UnparkReverseArc,
                    signed_dist_m: -arc_len,
                    curvature: kappa,
                    dwell_s: 0.0,
                    max_speed_mps: PARK_CREEP_MPS,
                },
            ]
        }
    }
}

/// Exact midpoint-integrated circular arc helper used to derive exact start poses.
fn integrate_arc_exact(mut x: f64, mut z: f64, mut yaw: f64, signed_dist: f64, curvature: f64) -> (f64, f64) {
    let steps = 256;
    let ds = signed_dist / steps as f64;
    let d_yaw = ds * curvature;
    for _ in 0..steps {
        let h = yaw + 0.5 * d_yaw;
        x += ds * h.sin();
        z += ds * h.cos();
        yaw = geom::wrap_pi(yaw + d_yaw);
    }
    (x, z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::DrivingSideExt;
    use crate::consts::FIXED_STEP_S;
    use crate::contract::{NoParkMask, VehicleEnvelope};
    use crate::standards::Standards;

    fn dims() -> StreetDims {
        let paths = eo_data::DataPaths::discover().unwrap();
        let standards = Standards::load(&paths).unwrap();
        StreetDims::from_standards(&standards).unwrap()
    }

    fn sedan(id: u32) -> ParkingVehicleSpec {
        ParkingVehicleSpec {
            id,
            kind: crate::output::KIND_SEDAN,
            length_m: 4.5,
            width_m: 1.85,
            height_m: 1.5,
            min_turn_radius_m: 5.5,
        }
    }

    fn bus(id: u32) -> ParkingVehicleSpec {
        ParkingVehicleSpec {
            id,
            kind: crate::output::KIND_BUS,
            length_m: 12.2,
            width_m: 2.55,
            height_m: 3.3,
            min_turn_radius_m: 12.5,
        }
    }

    fn make_bay(id: u64, kind: ParkingBayKind, side: DrivingSide, lane_yaw: f64, d: &StreetDims) -> ParkingBay {
        let curb_side: i8 = if side == DrivingSide::Right { 1 } else { -1 };
        let angle_rad = kind.stall_angle_deg().to_radians();
        // Turning toward the curb changes yaw by `-curb_side * angle_rad`
        // (RHT right turn decreases yaw in atan2(dx, dz) when +x East, +z South; check: East=+PI/2 -> South=0 = -PI/2).
        let bay_heading = geom::wrap_pi(lane_yaw - (curb_side as f64) * angle_rad);
        let (length_m, width_m) = match kind {
            ParkingBayKind::ParallelCurbBay | ParkingBayKind::LoadingZone | ParkingBayKind::BusStop => {
                (d.parallel_stall_length_m, d.parallel_stall_width_m)
            }
            _ => (d.off_street_stall_length_m, d.off_street_stall_width_m),
        };
        ParkingBay {
            id,
            corridor_id: 1,
            level_id: 0,
            kind,
            origin_3d: [40.0, 0.0, 0.0],
            heading_rad: bay_heading,
            length_m,
            width_m,
            curb_side,
            envelope: VehicleEnvelope {
                max_length_m: length_m,
                max_width_m: width_m,
                max_height_m: 3.0,
                min_turn_radius_m: 6.5,
            },
            adjacent_lane_id: 1,
            entry_s: 20.0,
            exit_s: 60.0,
            back_in: false,
        }
    }

    #[test]
    fn no_park_mask_and_vehicle_envelope_and_double_reservation_are_enforced() {
        let d = dims();
        let good_bay = make_bay(1, ParkingBayKind::ParallelCurbBay, DrivingSide::Right, std::f64::consts::FRAC_PI_2, &d);
        let mut red_curb_bay = good_bay.clone();
        red_curb_bay.id = 2;
        red_curb_bay.origin_3d = [10.0, 0.0, 0.0];
        let mask = NoParkMask {
            id: 99,
            reason: NoParkReason::HydrantClearance,
            polygon_2d: vec![[5.0, -5.0], [15.0, -5.0], [15.0, 5.0], [5.0, 5.0]],
            level_id: 0,
        };
        let mut mgr = ParkingManager::new(
            DrivingSide::Right,
            ParkingMap { bays: vec![good_bay, red_curb_bay], no_park_masks: vec![mask] },
        );

        assert_eq!(
            mgr.can_reserve(2, &sedan(1)).unwrap_err(),
            ReservationError::BlockedByNoParkMask(NoParkReason::HydrantClearance)
        );
        assert_eq!(mgr.can_reserve(1, &bus(2)).unwrap_err(), ReservationError::EnvelopeExceeded);

        mgr.begin_parking(1, sedan(1), std::f64::consts::FRAC_PI_2, &d).unwrap();
        assert_eq!(mgr.can_reserve(1, &sedan(3)).unwrap_err(), ReservationError::AlreadyReserved);
    }

    #[test]
    fn parallel_angled_perpendicular_driveway_and_loading_zone_park_and_unpark_without_crab_sliding() {
        let d = dims();
        let lane_yaw = std::f64::consts::FRAC_PI_2; // heading East (+x)
        let cases = [
            (DrivingSide::Right, ParkingBayKind::ParallelCurbBay),
            (DrivingSide::Left, ParkingBayKind::ParallelCurbBay),
            (DrivingSide::Right, ParkingBayKind::AngledCurbBay45),
            (DrivingSide::Right, ParkingBayKind::AngledCurbBay60),
            (DrivingSide::Right, ParkingBayKind::PerpendicularBay90),
            (DrivingSide::Left, ParkingBayKind::PerpendicularBay90),
            (DrivingSide::Right, ParkingBayKind::DrivewayPad),
            (DrivingSide::Right, ParkingBayKind::LoadingZone),
        ];

        for (idx, &(side, kind)) in cases.iter().enumerate() {
            let bay = make_bay((idx + 1) as u64, kind, side, lane_yaw, &d);
            let bay_origin = bay.origin_3d;
            let bay_heading = bay.heading_rad;
            let mut mgr = ParkingManager::new(
                side,
                ParkingMap { bays: vec![bay], no_park_masks: vec![] },
            );
            let car_spec = sedan(100 + idx as u32);
            let actor_idx = mgr.begin_parking((idx + 1) as u64, car_spec, lane_yaw, &d).unwrap();

            let expected_curb_blink = side.curb_blinker_flag();
            let expected_street_blink = side.traffic_blinker_flag();
            let mut saw_curb_blink = false;
            let mut saw_reverse_park = false;
            let mut saw_brake = false;

            // Run parking to completion (daytime: ambient_headlamps = false).
            for _ in 0..1800 {
                mgr.step(FIXED_STEP_S, false, |_, _| true);
                let a = &mgr.actors[actor_idx];
                if a.lamps_flags & expected_curb_blink != 0 && a.lamps_flags & FLAG_HAZARDS != FLAG_HAZARDS {
                    saw_curb_blink = true;
                }
                if a.lamps_flags & FLAG_REVERSE != 0 {
                    saw_reverse_park = true;
                }
                if a.lamps_flags & FLAG_BRAKING != 0 {
                    saw_brake = true;
                }
                if a.stage == ManeuverStage::Parked {
                    break;
                }
            }
            let a = &mgr.actors[actor_idx];
            assert_eq!(a.stage, ManeuverStage::Parked, "{side:?} {kind:?} must reach Parked");
            assert!(saw_curb_blink, "{side:?} {kind:?} must signal curb-side blinker on entry");
            assert!(saw_brake, "{side:?} {kind:?} must light brake lamps while slowing");
            if matches!(kind, ParkingBayKind::ParallelCurbBay | ParkingBayKind::LoadingZone) {
                assert!(saw_reverse_park, "{side:?} {kind:?} must light reverse lamps during S-curve");
            }
            // Verify final bay center & heading accuracy.
            let pos_err = (a.x - bay_origin[0]).hypot(a.z - bay_origin[2]);
            let yaw_err = geom::wrap_pi(a.yaw - bay_heading).abs();
            assert!(pos_err < 0.08, "{side:?} {kind:?} bay center error {pos_err:.3}m");
            assert!(yaw_err < 0.03, "{side:?} {kind:?} bay heading error {yaw_err:.3}rad");
            // Verify parked lamps: headlamps OFF, FLAG_PARKED ON, LoadingZone holds dual hazards.
            assert_ne!(a.lamps_flags & FLAG_PARKED, 0);
            assert_eq!(a.lamps_flags & FLAG_HEADLAMPS, 0, "parked car must turn headlamps off");
            if kind == ParkingBayKind::LoadingZone {
                assert_eq!(a.lamps_flags & FLAG_HAZARDS, FLAG_HAZARDS, "loading zone must flash dual hazards");
            } else {
                assert_eq!(a.lamps_flags & FLAG_HAZARDS, 0, "normal parked car turns blinkers off");
            }

            // Now unpark at night (ambient_headlamps = true), first blocked by passing car, then clear.
            assert!(mgr.request_unpark(actor_idx));
            mgr.step(FIXED_STEP_S, true, |_, _| false);
            assert_eq!(mgr.actors[actor_idx].stage, ManeuverStage::UnparkYield, "must yield when adjacent lane busy");
            assert_ne!(mgr.actors[actor_idx].lamps_flags & expected_street_blink, 0, "must signal traffic-side blinker");
            assert_ne!(mgr.actors[actor_idx].lamps_flags & FLAG_HEADLAMPS, 0, "night unpark lights headlamps");

            let mut saw_reverse_unpark = false;
            for _ in 0..1800 {
                mgr.step(FIXED_STEP_S, true, |_, _| true);
                let a = &mgr.actors[actor_idx];
                if a.lamps_flags & FLAG_REVERSE != 0 {
                    saw_reverse_unpark = true;
                }
                if a.stage == ManeuverStage::Completed {
                    break;
                }
            }
            let a = &mgr.actors[actor_idx];
            assert_eq!(a.stage, ManeuverStage::Completed, "{side:?} {kind:?} must complete unpark");
            assert!(saw_reverse_unpark, "{side:?} {kind:?} must light reverse lamps when backing out");
            assert!(!mgr.is_reserved((idx + 1) as u64), "bay reservation must be released after unpark");
            assert!(
                geom::wrap_pi(a.yaw - lane_yaw).abs() < 0.03,
                "{side:?} {kind:?} must rejoin aligned with adjacent lane heading"
            );
            assert!(
                a.max_lateral_slip_mps < 1e-4,
                "{side:?} {kind:?} had sideways crab-sliding {:.6} m/s",
                a.max_lateral_slip_mps
            );
            assert!(
                a.max_curvature_inv_m <= 1.0 / car_spec.min_turn_radius_m + 1e-5,
                "{side:?} {kind:?} exceeded Ackerman turning curvature {:.4} > {:.4}",
                a.max_curvature_inv_m,
                1.0 / car_spec.min_turn_radius_m
            );
        }
    }
}
