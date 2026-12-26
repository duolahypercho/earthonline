//! Moving traffic: a port of the driving model of `TrafficSim`
//! (src/citygen/traffic.js) - `advanceAiCar`, `updateCarSpacing`,
//! `updateCrossConflictGaps`, `chooseNextEdge`, `spawnCar`,
//! `separateQueuedCars`, `respawnCar`, `relieveGridlock`, the junction claims -
//! restructured for data:
//!
//!   * The pose every other system reads (x, z, yaw, speed) is held in flat
//!     arrays (`Fleet::x` ...). The planner state of each car is a compact
//!     plain struct. Nothing in the step allocates once the scratch buffers
//!     have grown to the fleet's size (the one exception is a corner opened
//!     late, which stores its re-planned arc).
//!   * A step is SENSE then ACT. Sense reads the fleet as the previous step
//!     left it and writes each car's gaps (leader, cross corridor, person,
//!     occupied crossing); every car's sense is independent. Act runs the cars
//!     in id order, because the one shared decision - who may enter a
//!     junction box - must be resolved in a fixed order to replay.
//!
//! The speed law is the JS one term for term: the target speed is the minimum
//! of every limit (class limit x driver pace, turn cap, signal / stop bar,
//! junction admission, dead end, leader at the settle gap, cross corridor,
//! box-clear hold at the bar, person, occupied crossing), the speed moves
//! toward it at `ACCEL` / `DECEL`, and the advance is then clamped so a body
//! can never tunnel through a leader, a crossing car or a person in one step.
//!
//! What it does NOT do (the JS does): the static-blocker bypass (no parked
//! bodies or wrecks exist here), ride dispatch and resident rides, combat
//! damage and impact holds, the population budget, destinations, the
//! occlusion-tested visibility (a cone test stands in), parked cars (the JS
//! places them in the render pass, `planParkedVehicles`, not in TrafficSim),
//! and the hold-overrun and claim-path refinements of the approach. See README
//! "Simulation core".

use std::collections::HashMap;

use crate::consts::*;
use crate::contract::DrivingSideExt;
use crate::corridor::{Params, idm_accel};
use crate::geom::{self, Movement, P2, Plan, PlanKind, js_clamp};
use crate::grid::Grid;
use crate::network::{ControlKind, Lane, LaneId, MovementPose, NONE, Network, NodeId};
use crate::rng::{Mulberry32, driver_pace};
use crate::signals::{GREEN, RED, YELLOW};

pub const NO_LINK: u16 = u16::MAX;
pub const KIND_NAMES: [&str; 4] = ["sedan", "taxi", "truck", "bus"];
const LOCAL_CORNER_SPEED_MPS: f64 = 4.0;
/// Dry-asphalt ABS emergency braking limit (m/s^2, ~0.92 g), engaged ONLY when
/// a sudden pedestrian hazard lies strictly inside service braking distance `v^2 / (2 * DECEL)`.
const ABS_EMERGENCY_DECEL: f64 = 9.0;
/// Spatial radius within which split-junction nodes check each other's active claims
/// (matches `native::SPLIT_JUNCTION_M`).
const NEARBY_CLAIM_NODE_M: f64 = 20.0;
/// Time stopped behind a bypassable obstacle before initiating a lane-change or lateral bypass.
const BYPASS_WAIT_S: f64 = 2.5;
/// Turn-signal lead duration before pulling out into an adjacent lane or lateral bypass.
const BYPASS_SIGNAL_S: f64 = 0.6;
/// Safe nominal bypass speed used when planning a lane change from rest.
const BYPASS_SPEED_MPS: f64 = 3.0;
/// Smooth lateral shift speed (m/s) when easing around a stopped obstacle.
const BYPASS_LAT_RATE_MPS: f64 = 1.8;
/// Required oncoming sightline clearance (m) before a single-lane lateral bypass.
const BYPASS_ONCOMING_CLEAR_M: f64 = 45.0;
/// Stall duration (s) while laterally shifted off-lane before aborting bypass and recentering.
const BYPASS_STALL_ABORT_S: f64 = 2.0;
/// Sudden hard-braking deceleration threshold (m/s^2) that triggers a cut-off warning horn.
const CUTOFF_HARD_BRAKE_DECEL: f64 = 3.5;
/// Junction stall duration (s) before the local deadlock-breaker tries an alternate clear exit.
const DEADLOCK_BREAK_S: f64 = 12.0;

/// Deterministic unit-interval hash in `[0.0, 1.0]` keyed by vehicle id and salt.
#[inline]
fn det_unit(id: u32, salt: u32) -> f64 {
    let mut x = id.wrapping_mul(0x9e37_79b9) ^ salt.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f64) / (u32::MAX as f64)
}

/// True when `lane_id` is a terminus or every legal drivable exit reachable by `(kind, len, wid)`
/// leads directly into a terminus lane (a 1-hop dead end).
fn is_dead_end_lane(net: &Network, lane_id: LaneId, kind: u16, len: f64, wid: f64) -> bool {
    let lane = &net.lanes[lane_id as usize];
    if lane.terminus {
        return true;
    }
    let mut any_legal = false;
    let mut any_drivable = false;
    for link in &lane.links {
        if !link.drivable || !net.lanes[link.to as usize].allows_vehicle(kind, len, wid) {
            continue;
        }
        any_drivable = true;
        if link.legal {
            any_legal = true;
        }
    }
    if !any_drivable {
        return true;
    }
    !lane.links.iter().any(|link| {
        link.drivable
            && (!any_legal || link.legal)
            && net.lanes[link.to as usize].allows_vehicle(kind, len, wid)
            && !net.lanes[link.to as usize].terminus
    })
}

/// Even-odd point-in-polygon test in XZ plan space.
fn point_in_polygon(p: P2, ring: &[P2]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Minimum Euclidean distance from point `p` to segment `[a, b]`.
fn dist_to_segment(p: P2, a: P2, b: P2) -> f64 {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    let l2 = dx * dx + dz * dz;
    if l2 <= 1e-12 {
        return geom::hypot(p[0] - a[0], p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0);
    geom::hypot(a[0] + dx * t - p[0], a[1] + dz * t - p[1])
}

/// Exact `[enter_s, leave_s]` arc interval where a polyline intersects `ring` (if at all).
fn polyline_polygon_span(pts: &[P2], cum: &[f64], ring: &[P2]) -> Option<(f64, f64)> {
    if pts.len() < 2 || ring.len() < 3 {
        return None;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut hit = |s: f64| {
        lo = lo.min(s);
        hi = hi.max(s);
    };
    for (i, &p) in pts.iter().enumerate() {
        if point_in_polygon(p, ring) {
            hit(cum[i]);
        }
    }
    for (seg_idx, w) in pts.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        let seg_len = cum[seg_idx + 1] - cum[seg_idx];
        if seg_len <= 1e-9 {
            continue;
        }
        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        if point_in_polygon(mid, ring) {
            hit(cum[seg_idx] + seg_len * 0.5);
        }
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        for e in 0..ring.len() {
            let (c, d) = (ring[e], ring[(e + 1) % ring.len()]);
            let (ex, ez) = (d[0] - c[0], d[1] - c[1]);
            let den = dx * ez - dz * ex;
            if den.abs() <= 1e-12 {
                continue;
            }
            let (qx, qz) = (c[0] - a[0], c[1] - a[1]);
            let t = (qx * ez - qz * ex) / den;
            let u = (qx * dz - qz * dx) / den;
            if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                hit(cum[seg_idx] + t * seg_len);
            }
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

mod stops;

#[derive(Clone, Debug)]
pub struct Car {
    pub id: u32,
    pub kind: u8,
    pub len: f64,
    pub wid: f64,
    pub pace: f64,
    pub lane: LaneId,
    /// Arc of the car's centre along `lane`. While cornering, the arc on the
    /// outgoing lane the car's centre will reach (`exit_arc - (arc_len - s)`).
    pub arc: f64,
    pub speed: f64,
    pub max_speed: f64,
    pub next: u16,
    pub corner_from: LaneId,
    pub corner_link: u16,
    pub corner_s: f64,
    /// A corner opened late (`cornerFilletAt`): the re-planned arc that starts
    /// where the car stood. Allocated only on that rare event.
    pub corner_replan: Option<Box<Plan>>,
    pub claim_node: NodeId,
    pub claim_move: u32,
    /// The exit arc of the claimed movement on the lane it lands on.
    pub claim_exit: f64,
    pub claim_stall: f64,
    pub claim_yield: f64,
    pub junction_wait: f64,
    pub stop_released: bool,
    pub stop_hold: f64,
    pub stop_arrival: Option<f64>,
    pub terminal_timer: f64,
    pub gridlock_stall: f64,
    pub cross_wait: f64,
    pub person_hold: f64,
    pub travelled: f64,
    pub braking: bool,
    pub turn_side: i8,
    /// Dual amber hazard flashers active (`FLAG_HAZARDS`).
    pub hazards: bool,
    /// White reverse lamps active while backing (`FLAG_REVERSE`).
    pub reversing: bool,
    /// Parked engine-off state (`FLAG_PARKED`, suppresses headlamps).
    pub parked: bool,
    /// Emergency lightbar strobe active (`FLAG_EMERGENCY_STROBE`).
    pub emergency_strobe: bool,
    /// Temporary signed left-normal lateral pull-over / lane-bypass offset (m, 0.0 normally).
    pub lateral_offset: f64,
    /// Civilian car actively yielding inside an emergency siren corridor.
    pub yielding_to_siren: bool,
    /// Active emergency unit permitted cautious red-light crossing once cross traffic is clear.
    pub emergency_red_override: bool,
    horn_until: f64,
    horn_ready_at: f64,
    horn_count: u32,
    impatience_timer: f64,
    blocked_timer: f64,
    pass_signal_at: Option<f64>,
    bypass_signal_at: Option<f64>,
    bypass_target: Option<LaneId>,
    bypass_lat_target: f64,
    bypass_end_arc: f64,
    bypass_lane: LaneId,
    bypass_stall_timer: f64,
    bypass_aborting: bool,
    /// Upstream turn intent for 1->2 turn-pocket pre-selection and junction routing.
    pub intended_movement: Option<Movement>,
    /// Level of detail: stepped every `SIM_TIER_FAR_EVERY` steps with the summed time.
    pub far: bool,
    pub lod_debt: f64,
}

impl Car {
    #[inline]
    pub fn cornering(&self) -> bool {
        self.corner_from != NONE
    }

    pub fn passing(&self) -> bool {
        self.cornering() && self.corner_link == NO_LINK && self.corner_replan.is_some()
    }

    /// The plan of the corner being driven.
    #[inline]
    pub fn corner_plan<'a>(&'a self, net: &'a Network) -> Option<&'a Plan> {
        if let Some(p) = &self.corner_replan {
            return Some(p);
        }
        net.lanes[self.corner_from as usize].links.get(self.corner_link as usize).and_then(|l| l.plan.as_ref())
    }
}

/// An occupied crosswalk: a walker's crossing leg.
#[derive(Clone, Copy, Debug, Default)]
pub struct Band {
    pub a: [f64; 2],
    pub b: [f64; 2],
}

/// An externally driven vehicle occupying a lane or junction.
#[derive(Clone, Copy, Debug)]
pub struct TrafficObstacle {
    pub pos: [f64; 2],
    pub yaw: f64,
    pub length: f64,
    pub width: f64,
    pub level: i8,
}

/// A chassis supplied by the authoritative collision world.
#[derive(Clone, Copy, Debug)]
pub struct TrafficObservation {
    pub fleet_id: Option<u32>,
    pub obstacle: TrafficObstacle,
    pub surface_y: f64,
}

/// An external obstacle or person sensed during the current step.
#[derive(Clone, Copy, Debug)]
struct ExternalBody {
    obstacle: TrafficObstacle,
    person: bool,
    fleet_id: Option<u32>,
    surface_y: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct ClaimSlot {
    node: NodeId,
    n: u8,
    car: [u32; 6],
    movement: [u32; 6],
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct MovementFootprint {
    node: NodeId,
    movement: usize,
    length: u64,
    width: u64,
}

impl MovementFootprint {
    fn new(node: NodeId, movement: usize, car: &Car) -> Self {
        Self { node, movement, length: car.len.to_bits(), width: car.wid.to_bits() }
    }

    fn dimensions(self) -> (f64, f64) {
        (f64::from_bits(self.length), f64::from_bits(self.width))
    }
}

/// The fleet of one region.
#[derive(Default)]
pub struct Fleet {
    pub cars: Vec<Car>,
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    pub yaw: Vec<f64>,
    pub spd: Vec<f64>,
    /// The structure level of each car's lane (`Lane::level`; the lane it
    /// is turning onto while cornering): cars on different levels never
    /// block or see each other, and only cars at grade meet people.
    pub level: Vec<i8>,
    /// Height of the occupied road surface, NaN for legacy lane builds.
    pub surface_y: Vec<f64>,
    leader_gap: Vec<f64>,
    leader_len: Vec<f64>,
    leader_speed: Vec<f64>,
    leader_car: Vec<u32>,
    cross_gap: Vec<f64>,
    overlap_escape: Vec<bool>,
    external_gap: Vec<f64>,
    external_blocker: Vec<Option<TrafficObstacle>>,
    external_obstacles: Vec<ExternalBody>,
    person_gap: Vec<f64>,
    crossing_hold: Vec<f64>,
    // Per-step route advance allowed by the position of a contacted chassis.
    physical_advance: Vec<f64>,
    pass_clear: Vec<bool>,
    pass_clear_right: Vec<bool>,
    shift_clear: Vec<bool>,
    pass_bounds: Option<[[f64; 2]; 2]>,
    order: Vec<(u64, u32)>,
    grid: Option<Grid>,
    claims: Vec<ClaimSlot>,
    /// Last station on the holder's path that still conflicts with the proposal.
    sweep_conflicts: HashMap<[MovementFootprint; 2], Option<f64>>,
    /// Per-(meter_id, lane_id) ramp-meter release state: `(cycle_idx, released_count, released_car_ids)`.
    meter_releases: HashMap<(u64, LaneId), (u64, u32, Vec<u32>)>,
    gridlock_cooldown: f64,
    pub stats: FleetStats,
    weights: Vec<(u16, f64)>,
    respawn_scratch: Vec<LaneId>,
    /// the id the next spawned car takes (0, 1, 2... as the JS numbers
    /// its entities; a server starts each region at its own base so ids stay
    /// unique when cars are handed between regions).
    pub next_id: u32,
}

/// a car leaving one region's fleet for another's (`Fleet::take` / `Fleet::adopt`).
#[derive(Clone, Debug)]
pub struct CarHandoff {
    pub car: Car,
    /// x, z, yaw, speed as the last step left them.
    pub pose: [f64; 4],
}

#[derive(Clone, Debug, Default)]
pub struct FleetStats {
    pub respawns: u64,
    pub terminus_respawns: u64,
    pub gridlock_respawns: u64,
    pub stop_sign_stops: u64,
    pub claims_granted: u64,
    pub claims_expired: u64,
    pub late_corners: u64,
    pub hazard_horns: u64,
    pub passes_started: u64,
    pub pocket_entries: u64,
    pub merges_completed: u64,
    /// Junction entries from a signalised lane showing red by a car not already past its bar (must stay 0).
    pub red_entries: u64,
    /// Entries on red by a car committed past the bar when the light changed (legal: it entered on yellow).
    pub committed_on_red: u64,
    /// Legal curb-side turns on red completed after a full stop (`turn_on_red == true`).
    pub turn_on_red_entries: u64,
}

/// What a car's step reads from the world besides the fleet.
pub struct StepCtx<'a> {
    pub net: &'a Network,
    pub time: f64,
    pub seed_int: u32,
    /// The focus the homing bias steers toward (`localLifeFocus`), if any; a
    /// respawn then lands within `LOCAL_RECYCLE_RADIUS` of it (the JS window
    /// is the whole network, so there it lands anywhere).
    pub homing_focus: Option<[f64; 2]>,
    /// Is a world point currently on camera (recycling and gridlock relief leave those alone)?
    pub visible: &'a dyn Fn(f64, f64) -> bool,
    /// Is the replacement's full chassis clear of people at its landing pose?
    pub landing_clear: &'a dyn Fn(TrafficObstacle) -> bool,
}

pub(crate) fn presented(kind: u8) -> (f64, f64) {
    match u16::from(kind) {
        0..=3 => (PRESENTED_LENGTH[kind as usize] as f64, PRESENTED_WIDTH[kind as usize] as f64),
        crate::output::KIND_BICYCLE => (crate::bikes::BICYCLE_PROFILE.length_m, crate::bikes::BICYCLE_PROFILE.width_m),
        crate::output::KIND_MOTORCYCLE => (crate::bikes::MOTORCYCLE_PROFILE.length_m, crate::bikes::MOTORCYCLE_PROFILE.width_m),
        crate::output::KIND_POLICE => (PRESENTED_LENGTH[0] as f64, PRESENTED_WIDTH[0] as f64),
        crate::output::KIND_AMBULANCE | crate::output::KIND_TOW_TRUCK => (PRESENTED_LENGTH[2] as f64, PRESENTED_WIDTH[2] as f64),
        _ => (PRESENTED_LENGTH[0] as f64, PRESENTED_WIDTH[0] as f64),
    }
}

#[inline]
fn kind_accel(kind: u8) -> f64 {
    match u16::from(kind) {
        crate::output::KIND_BICYCLE => crate::bikes::BICYCLE_PROFILE.accel_mps2,
        crate::output::KIND_MOTORCYCLE => crate::bikes::MOTORCYCLE_PROFILE.accel_mps2,
        _ => ACCEL,
    }
}

#[inline]
fn kind_decel(kind: u8) -> f64 {
    match u16::from(kind) {
        crate::output::KIND_BICYCLE => crate::bikes::BICYCLE_PROFILE.decel_mps2,
        crate::output::KIND_MOTORCYCLE => crate::bikes::MOTORCYCLE_PROFILE.decel_mps2,
        _ => DECEL,
    }
}

fn model_dimensions(net: &Network, seed: u32, id: u32, kind: u8) -> (f64, f64) {
    if kind >= 4 {
        return presented(kind);
    }
    net.driving_model(seed, id, kind).and_then(|model| model.driving_dimensions())
        .unwrap_or_else(|| presented(kind))
}

#[derive(Clone, Copy)]
pub(crate) struct Landing {
    car: usize,
    kind: u8,
    len: f64,
    wid: f64,
}

impl Landing {
    /// Keep the whole vehicle on the receiving lane.
    pub(crate) fn arc(self, lane: &Lane, preferred: f64) -> Option<f64> {
        (lane.length >= self.len).then(|| preferred.clamp(self.len / 2.0, lane.length - self.len / 2.0))
    }

    pub(crate) fn body(self, lane: &Lane, arc: f64) -> TrafficObstacle {
        let (x, z, yaw) = lane.vehicle_pose(arc, self.len);
        TrafficObstacle { pos: [x, z], yaw, length: self.len, width: self.wid, level: lane.level }
    }

    fn hold(self, lane: &Lane) -> f64 {
        let hold = lane.hold_for(self.kind);
        match lane.control {
            ControlKind::MappedStop { stop_offset_m, bar_depth_m, .. } => {
                hold.max(stop_offset_m + bar_depth_m * 0.5 + self.len / 2.0)
            }
            ControlKind::Signal { stop_offset_m, bar_depth_m, drawn: true, .. } => {
                hold.max(stop_offset_m + bar_depth_m * 0.5 + self.len / 2.0)
            }
            ControlKind::RailGate { stop_offset_m, .. } => {
                hold.max(stop_offset_m + self.len / 2.0)
            }
            _ => hold,
        }
    }

    pub(crate) fn unfit(self, net: &Network, lane: LaneId, arc: f64, speed: f64) -> bool {
        if arc < self.len / 2.0 || !net.any_reachable_for_kind(lane, arc, u16::from(self.kind), self.len, self.wid) {
            return true;
        }
        let lane = &net.lanes[lane as usize];
        let brake = speed * speed / (2.0 * APPROACH_COMFORT_DECEL) + 1.0;
        lane.length - arc < self.hold(lane) + TURN_APPROACH_M / 2.0 + brake
    }
}

/// `pickTrafficKind(roll)`.
pub fn pick_kind(roll: f64) -> u8 {
    let mut c = 0.0;
    for (i, share) in TRAFFIC_KIND_MIX.iter().enumerate() {
        c += share;
        if roll < c {
            return i as u8;
        }
    }
    (TRAFFIC_KIND_MIX.len() - 1) as u8
}

/// Transit-arterial vehicle mixes for major SF Muni bus corridors (vs default 2% bus citywide):
/// - Route 22 Fillmore St & Route 38/38R Geary Blvd surface frontage/local stops (`tertiary`):
///   sedan 82%, taxi 2%, truck 6%, bus 10% (in real SF, Muni 38/38R exits the Geary expressway
///   trench onto the surface frontage lanes to serve the Fillmore St transfer stops).
/// - Depressed Geary Blvd expressway (`primary`): keeps default 2% bus share so through-traffic
///   cars dominate the underpass bore as surveyed.
const FILLMORE_BUS_CORRIDOR_KIND_MIX: [f64; 4] = [0.82, 0.02, 0.06, 0.10];
const GEARY_FRONTAGE_BUS_KIND_MIX: [f64; 4] = [0.82, 0.02, 0.06, 0.10];

/// Surveyed 1:1 SF Muni arterial bus corridor centerlines (`[start_xz, end_xz]`):
/// Geary Blvd (38/38R, Gough/Laguna -> Fillmore -> Masonic -> Presidio) and Fillmore St (22).
const GEARY_BUS_CORRIDOR_SEGS: [([f64; 2], [f64; 2]); 2] = [
    ([-520.0, -810.0], [-1500.0, -654.5]),
    ([-1500.0, -654.5], [-2200.0, -514.0]),
];
const FILLMORE_BUS_CORRIDOR_SEG: ([f64; 2], [f64; 2]) = ([-1285.0, -1290.0], [-1085.0, -45.0]);

#[inline]
fn lane_aligns_corridor(
    mid_raw: [f64; 2],
    dir: [f64; 2],
    seg: ([f64; 2], [f64; 2]),
    max_perp_m: f64,
    min_align: f64,
) -> bool {
    let (a, b) = seg;
    let sdx = b[0] - a[0];
    let sdz = b[1] - a[1];
    let sl = sdx.hypot(sdz);
    if sl <= 1e-6 {
        return false;
    }
    let sux = sdx / sl;
    let suz = sdz / sl;
    let vx = mid_raw[0] - a[0];
    let vz = mid_raw[1] - a[1];
    let along = vx * sux + vz * suz;
    if along < -5.0 || along > sl + 5.0 {
        return false;
    }
    let perp = (vx * -suz + vz * sux).abs();
    let align = (dir[0] * sux + dir[1] * suz).abs();
    perp <= max_perp_m && align >= min_align
}

/// Returns the corridor-specific Muni transit mix when `lane` lies along a surveyed SF Muni
/// arterial bus corridor (Geary Boulevard 38/38R -> 5% bus, Fillmore Street 22 -> 10% bus)
/// and physically accepts buses. Leaves all other SF streets and synthetic test networks unchanged.
fn muni_transit_corridor_mix(lane: &Lane) -> Option<&'static [f64; 4]> {
    if lane.pts.len() < 2
        || !lane.allows_vehicle(
            crate::output::KIND_BUS,
            PRESENTED_LENGTH[3] as f64,
            PRESENTED_WIDTH[3] as f64,
        )
    {
        return None;
    }
    let is_geary_class = matches!(
        lane.highway.as_str(),
        "primary" | "secondary" | "tertiary" | "primary_link" | "secondary_link"
    );
    let is_fillmore_class = is_geary_class || lane.highway == "residential";
    if !is_fillmore_class {
        return None;
    }
    let inv_s = 1.0 / eo_data::groundscale::scale().max(0.5);
    let n = lane.pts.len() as f64;
    let (mut sx, mut sz) = (0.0, 0.0);
    for p in &lane.pts {
        sx += p[0];
        sz += p[1];
    }
    let mid_raw = [(sx / n) * inv_s, (sz / n) * inv_s];
    let first = lane.pts[0];
    let last = *lane.pts.last().unwrap();
    let dx = last[0] - first[0];
    let dz = last[1] - first[1];
    let len = dx.hypot(dz);
    if len <= 1e-3 {
        return None;
    }
    let dir = [dx / len, dz / len];

    if is_geary_class
        && lane.highway != "primary"
        && GEARY_BUS_CORRIDOR_SEGS
            .iter()
            .any(|&seg| lane_aligns_corridor(mid_raw, dir, seg, 24.0, 0.93))
    {
        return Some(&GEARY_FRONTAGE_BUS_KIND_MIX);
    }
    if lane_aligns_corridor(mid_raw, dir, FILLMORE_BUS_CORRIDOR_SEG, 13.0, 0.94) {
        return Some(&FILLMORE_BUS_CORRIDOR_KIND_MIX);
    }
    None
}

/// True when `lane` lies along a surveyed SF Muni bus arterial corridor
/// (Geary Boulevard 38/38R or Fillmore Street 22) and physically accepts buses.
/// Leaves all other SF streets and synthetic test networks completely unchanged.
#[cfg(test)]
pub(crate) fn is_muni_transit_corridor_lane(lane: &Lane) -> bool {
    muni_transit_corridor_mix(lane).is_some()
}

/// Select a traffic vehicle kind for `lane` from uniform `roll` in `[0, 1)`.
/// Dedicated `LaneRole::BusOnly` transit lanes (e.g. Geary Rapid `38/38R` red lanes
/// and Fillmore `22` bus-only boarding lanes) spawn `KIND_BUS` directly; mixed Muni
/// arterial corridors use `GEARY_FRONTAGE_BUS_KIND_MIX` / `FILLMORE_BUS_CORRIDOR_KIND_MIX`
/// (10% Muni bus); all other SF streets use exact default `pick_kind(roll)`.
pub(crate) fn pick_kind_for_lane(lane: &Lane, roll: f64) -> u8 {
    if (lane.role == geom::LaneRole::BusOnly
        || crate::stalls::is_fillmore_geary_north_red_bus_lane(&lane.pts))
        && lane.allows_vehicle(
            crate::output::KIND_BUS,
            PRESENTED_LENGTH[3] as f64,
            PRESENTED_WIDTH[3] as f64,
        )
    {
        return crate::output::KIND_BUS as u8;
    }
    if let Some(mix) = muni_transit_corridor_mix(lane) {
        let mut c = 0.0;
        for (i, share) in mix.iter().enumerate() {
            c += share;
            if roll < c {
                return i as u8;
            }
        }
        return (mix.len() - 1) as u8;
    }
    pick_kind(roll)
}

/// `crossLookahead(speed)`.
#[inline]
fn cross_lookahead(speed: f64) -> f64 {
    js_clamp(speed * CROSS_LOOKAHEAD_S, CROSS_LOOK_MIN, CROSS_LOOK_MAX)
}

/// When the path curves, the nose, flanks and tail follow different arcs.
/// Use the same chassis heading and corner splice as the simulation step.
fn curved_person_motion<'a>(
    net: &'a Network, car: &'a Car, reach: f64,
) -> Option<impl Fn(f64) -> (f64, f64, f64) + 'a> {
    let lane = &net.lanes[car.lane as usize];
    let corner = if car.cornering() {
        car.corner_plan(net).map(|plan| {
            let from = &net.lanes[car.corner_from as usize];
            (-car.corner_s, MovementPose::new(from, lane, plan, car.len))
        })
    } else {
        lane.links.get(car.next as usize).filter(|link| link.drivable).and_then(|link| {
            let plan = link.plan.as_ref()?;
            let to = &net.lanes[link.to as usize];
            let start = lane.length - plan.entry_setback - car.arc;
            let short_line = plan.is_measured_short_line();
            if car.claim_node != lane.end_node && !short_line {
                return None;
            }
            let leaves_ray = short_line && (plan.lateral_step > 1e-6 || plan.theta.abs() > 1e-6);
            // A straight seam can still lead directly into a curved lane.
            (lane.level == to.level && (0.0..reach).contains(&start)
                && (plan.kind != PlanKind::Line || leaves_ray || to.bend_within(plan.exit_arc, reach - start, car.len)))
                .then(|| (start, MovementPose::new(lane, to, plan, car.len)))
        })
    };
    (corner.is_some() || (!car.cornering() && lane.bend_within(car.arc, reach, car.len)))
        .then(move || move |distance: f64| {
            if let Some((start, motion)) = &corner && distance >= *start {
                motion.at(distance - start)
            } else {
                lane.vehicle_pose((car.arc + distance).clamp(0.0, lane.length), car.len)
            }
        })
}

fn person_sweep_gap(
    point: P2, radius: f64, car: &Car, reach: f64, pose: &impl Fn(f64) -> (f64, f64, f64),
) -> f64 {
    let count = ((reach / JUNCTION_SWEEP_STEP_M).ceil() as usize).max(1);
    let step = reach / count as f64;
    let limit = car.len.hypot(car.wid) / 2.0 + radius;
    let clearance = |advance| {
        let (x, z, yaw) = pose(advance);
        let dx = x - point[0];
        let dz = z - point[1];
        if dx * dx + dz * dz > limit * limit {
            return f64::INFINITY;
        }
        geom::obb_signed_clearance(point[0], point[1], (x, z, yaw, car.len, car.wid))
    };
    let start = clearance(0.0);
    if start <= radius {
        // A pedestrian can reach the chassis from the side after sensing.
        // Let the car take one step away if the sampled clearance increases.
        let escape = reach.min((car.speed + ACCEL * FIXED_STEP_S) * FIXED_STEP_S);
        let middle = clearance(escape / 2.0);
        if middle > start && clearance(escape) >= middle {
            return escape;
        }
        return 0.0;
    }
    for i in 1..=count {
        let (mut clear, mut occupied) = ((i - 1) as f64 * step, i as f64 * step);
        if clearance(occupied) <= radius {
            // Keep the car on the clear side. Refine to let it advance up to
            // the actual clearance instead of stopping a full sample early.
            for _ in 0..6 {
                let middle = clear.midpoint(occupied);
                if clearance(middle) <= radius { occupied = middle; } else { clear = middle; }
            }
            return clear;
        }
    }
    f64::INFINITY
}

/// `crossCorridorGap(car, other, look)`: how far car A can drive straight on before touching B.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cross_corridor_gap(ax: f64, az: f64, ayaw: f64, alen: f64, awid: f64, bx: f64, bz: f64, byaw: f64, blen: f64, bwid: f64, look: f64) -> Option<f64> {
    let (asin, acos) = ayaw.sin_cos();
    let (bsin, bcos) = byaw.sin_cos();
    let (afx, afz, alx, alz) = (asin, acos, acos, -asin);
    let (bfx, bfz, blx, blz) = (bsin, bcos, bcos, -bsin);
    let dx = bx - ax;
    let dz = bz - az;
    let axes = [(afx, afz), (alx, alz), (bfx, bfz), (blx, blz)];
    let mut enter = 0.0f64;
    let mut exit = look;
    for (nx, nz) in axes {
        let d = dx * nx + dz * nz;
        let ea = ((afx * nx + afz * nz).abs() * alen + (alx * nx + alz * nz).abs() * awid) / 2.0;
        let eb = ((bfx * nx + bfz * nz).abs() * blen + (blx * nx + blz * nz).abs() * bwid) / 2.0;
        let reach = ea + eb;
        let rate = afx * nx + afz * nz;
        if rate.abs() < 1e-9 {
            if d.abs() > reach {
                return None;
            }
            continue;
        }
        let t0 = (d - reach) / rate;
        let t1 = (d + reach) / rate;
        enter = enter.max(t0.min(t1));
        exit = exit.min(t0.max(t1));
        if enter > exit {
            return None;
        }
    }
    if enter > look { None } else { Some(enter.max(0.0)) }
}

/// Seamless mid-block straight continuation across an uncontrolled polyline split
/// (`ControlKind::None`, straight `Through` `PlanKind::Line` seam on the same level).
fn seamless_through_next<'a>(net: &'a Network, lane: &'a Lane, car: &Car) -> Option<(&'a Lane, f64, f64)> {
    if car.cornering() || lane.control != ControlKind::None {
        return None;
    }
    let link = if car.next != NO_LINK {
        lane.links.get(car.next as usize)
    } else if lane.links.len() == 1 {
        lane.links.first()
    } else {
        None
    }?;
    if !link.drivable || link.movement != Movement::Through {
        return None;
    }
    let plan = link.plan.as_ref()?;
    if plan.kind != PlanKind::Line || plan.arc_len > 1.5 {
        return None;
    }
    let to = net.lanes.get(link.to as usize)?;
    if !to.alive || to.level != lane.level {
        return None;
    }
    let seam = (lane.length - plan.entry_setback).max(0.0);
    Some((to, seam, plan.exit_arc))
}

fn ahead_limit(net: &Network, lane: &Lane, car: &Car, look: f64) -> f64 {
    let rem = (lane.length - car.arc).max(0.0);
    if let Some((to, seam, exit_arc)) = seamless_through_next(net, lane, car) {
        let first = (seam - car.arc).max(0.0);
        let second = (to.length - exit_arc).max(0.0);
        look.min(first + second)
    } else {
        look.min(rem)
    }
}

fn ahead_pose(net: &Network, lane: &Lane, car: &Car, advance: f64) -> (f64, f64, f64) {
    if let Some((to, seam, exit_arc)) = seamless_through_next(net, lane, car) {
        let first = (seam - car.arc).max(0.0);
        if advance > first {
            let onto = (exit_arc + (advance - first)).clamp(0.0, to.length);
            return to.vehicle_pose(onto, car.len);
        }
    }
    lane.vehicle_pose((car.arc + advance).clamp(0.0, lane.length), car.len)
}

fn car_pose_ahead(net: &Network, car: &Car, cur: (f64, f64, f64), advance: f64) -> (f64, f64, f64) {
    if car.cornering() {
        if let Some(plan) = car.corner_plan(net) {
            let from = &net.lanes[car.corner_from as usize];
            let to = &net.lanes[car.lane as usize];
            return MovementPose::new(from, to, plan, car.len).at(car.corner_s + advance);
        }
        let (s, c) = cur.2.sin_cos();
        return (cur.0 + s * advance, cur.1 + c * advance, cur.2);
    }
    let lane = &net.lanes[car.lane as usize];
    let (mut px, mut pz, yaw) = ahead_pose(net, lane, car, advance);
    if car.lateral_offset.abs() > 1e-6 {
        let (s, c) = yaw.sin_cos();
        px += c * car.lateral_offset;
        pz -= s * car.lateral_offset;
    }
    (px, pz, yaw)
}

fn overlap_escape_avail(net: &Network, car: &Car, leader_gap: f64, leader_len: f64) -> f64 {
    let mut avail = if car.cornering() {
        car.corner_plan(net).map_or(0.0, |plan| {
            let to = &net.lanes[car.lane as usize];
            (plan.arc_len - car.corner_s).max(0.0) + (to.length - plan.exit_arc).max(0.0)
        })
    } else {
        let lane = &net.lanes[car.lane as usize];
        let mut a = ahead_limit(net, lane, car, car.len + 10.0);
        if car.next != NO_LINK && car.claim_node != lane.end_node {
            let rem = (lane.length - car.arc).max(0.0);
            let geometric_hold = lane.hold_for(car.kind);
            let bar_hold = match lane.control {
                ControlKind::Signal { stop_offset_m, bar_depth_m, .. }
                | ControlKind::MappedStop { stop_offset_m, bar_depth_m, .. } => {
                    Some(stop_offset_m + bar_depth_m * 0.5 + car.len * 0.5)
                }
                ControlKind::RailGate { stop_offset_m, .. } => {
                    Some(stop_offset_m + car.len * 0.5)
                }
                _ => None,
            };
            let hold = bar_hold.map_or(geometric_hold, |bar| geometric_hold.max(bar)).min(lane.length);
            a = a.min((rem - hold).max(0.0));
        }
        a
    };
    if leader_gap.is_finite() {
        let room = (leader_gap - (car.len + leader_len) * 0.5 - MIN_BUMPER_GAP).max(0.0);
        avail = avail.min(room);
    }
    avail
}

#[allow(clippy::too_many_arguments)]
fn overlap_escape_rank(
    net: &Network,
    grid: &Grid,
    cars: &[Car],
    xs: &[f64],
    zs: &[f64],
    yaws: &[f64],
    levels: &[i8],
    surface_ys: &[f64],
    leader_gaps: &[f64],
    leader_lens: &[f64],
    k: usize,
    other_idx: usize,
    cur_pen: f64,
) -> u8 {
    let c = &cars[k];
    let o = &cars[other_idx];
    let avail = overlap_escape_avail(net, c, leader_gaps[k], leader_lens[k]);
    if avail < 0.05 {
        return 0;
    }
    let cur_pose = (xs[k], zs[k], yaws[k]);
    let other_body = (xs[other_idx], zs[other_idx], yaws[other_idx], o.len, o.wid);
    let step_small = 0.15_f64.min(avail);
    let step_probe = 0.4_f64.min(avail);
    let (sx, sz, syaw) = car_pose_ahead(net, c, cur_pose, step_small);
    if geom::obb_penetration((sx, sz, syaw, c.len, c.wid), other_body) > cur_pen + 1e-6 {
        return 0;
    }
    let (nx, nz, nyaw) = car_pose_ahead(net, c, cur_pose, step_probe);
    let pen_probe = geom::obb_penetration((nx, nz, nyaw, c.len, c.wid), other_body);
    if pen_probe > cur_pen + 1e-6 {
        return 0;
    }
    let self_surface = (levels[k], surface_ys[k]);
    let reach = (c.len.hypot(c.wid)
        + f64::from(PRESENTED_LENGTH[3]).hypot(f64::from(PRESENTED_WIDTH[3]))) * 0.5;
    let mut hits_third = false;
    grid.query(nx - reach, nz - reach, nx + reach, nz + reach, |m| {
        if hits_third {
            return;
        }
        let m = m as usize;
        if m == k || m == other_idx || !net.shares_surface(self_surface, (levels[m], surface_ys[m])) {
            return;
        }
        let om = &cars[m];
        let body_m = (xs[m], zs[m], yaws[m], om.len, om.wid);
        let before = geom::obb_penetration((cur_pose.0, cur_pose.1, cur_pose.2, c.len, c.wid), body_m);
        let after = geom::obb_penetration((nx, nz, nyaw, c.len, c.wid), body_m);
        if after > before + 1e-6 {
            hits_third = true;
        }
    });
    if hits_third {
        return 0;
    }
    if pen_probe < cur_pen - 1e-6 {
        return 2;
    }
    for probe in [1.0_f64, 2.0, 4.0, (c.len + o.len).min(avail)] {
        if probe > avail + 1e-6 {
            continue;
        }
        let (px, pz, pyaw) = car_pose_ahead(net, c, cur_pose, probe.min(avail));
        if geom::obb_penetration((px, pz, pyaw, c.len, c.wid), other_body) < cur_pen - 1e-6 {
            return 1;
        }
    }
    0
}

/// The gap to a body near a bend. Use the same vehicle
/// pose as movement, since the ray along the current heading can point into
/// the other lane even when the driving path curves away from it.
fn bend_gap(lane: &Lane, car: &Car, other_size: [f64; 2], other_poses: &[(f64, f64, f64)], look: f64) -> Option<f64> {
    let look = look.min(lane.length - car.arc).max(0.0);
    let [length, width] = other_size;
    let reach = (car.len.hypot(car.wid) + length.hypot(width)) / 2.0;
    let reach_squared = reach * reach;
    let count = ((look / JUNCTION_SWEEP_STEP_M).ceil() as usize).max(1);
    for step in 0..=count {
        let advance = look * step as f64 / count as f64;
        let (x, z, yaw) = lane.vehicle_pose(car.arc + advance, car.len);
        if other_poses.iter().any(|&(ox, oz, heading)| {
            let (dx, dz) = (x - ox, z - oz);
            dx * dx + dz * dz <= reach_squared && geom::obb_penetration(
                (x, z, yaw, car.len, car.wid), (ox, oz, heading, length, width),
            ) > 0.0
        }) {
            return Some(look * step.saturating_sub(1) as f64 / count as f64);
        }
    }
    None
}

fn bend_gap_ahead(
    net: &Network, lane: &Lane, car: &Car, other_size: [f64; 2], other_poses: &[(f64, f64, f64)], look: f64,
) -> Option<f64> {
    let look = ahead_limit(net, lane, car, look).max(0.0);
    let [length, width] = other_size;
    let reach = (car.len.hypot(car.wid) + length.hypot(width)) / 2.0;
    let reach_squared = reach * reach;
    let count = ((look / JUNCTION_SWEEP_STEP_M).ceil() as usize).max(1);
    for step in 0..=count {
        let advance = look * step as f64 / count as f64;
        let (x, z, yaw) = ahead_pose(net, lane, car, advance);
        if other_poses.iter().any(|&(ox, oz, heading)| {
            let (dx, dz) = (x - ox, z - oz);
            dx * dx + dz * dz <= reach_squared && geom::obb_penetration(
                (x, z, yaw, car.len, car.wid), (ox, oz, heading, length, width),
            ) > 0.0
        }) {
            return Some(look * step.saturating_sub(1) as f64 / count as f64);
        }
    }
    None
}

/// Keep behind the portion of an adjacent vehicle's path it can occupy
/// while its body swings through the bend.
fn adjacent_bend_gap(
    lane: &Lane, car: &Car, other_lane: &Lane, other: &Car, body: (f64, f64, f64), look: f64, other_look: f64,
) -> Option<f64> {
    const MAX_SAMPLES: usize = (CROSS_LOOK_MAX / JUNCTION_SWEEP_STEP_M) as usize + 2;
    let travel = other_look.min(other_lane.length - other.arc).max(0.0);
    let count = (travel / JUNCTION_SWEEP_STEP_M).ceil() as usize;
    let mut poses = [(0.0, 0.0, 0.0); MAX_SAMPLES];
    let poses = &mut poses[..=count];
    poses[0] = body;
    for (step, pose) in poses.iter_mut().enumerate().skip(1) {
        let arc = other.arc + travel * step as f64 / count as f64;
        *pose = other_lane.vehicle_pose(arc, other.len);
    }
    bend_gap(lane, car, [other.len, other.wid], poses, look)
}

fn adjacent_bend_gap_ahead(
    net: &Network, lane: &Lane, car: &Car, other_lane: &Lane, other: &Car, body: (f64, f64, f64), look: f64, other_look: f64,
) -> Option<f64> {
    const MAX_SAMPLES: usize = (CROSS_LOOK_MAX / JUNCTION_SWEEP_STEP_M) as usize + 2;
    let travel = ahead_limit(net, other_lane, other, other_look).min(CROSS_LOOK_MAX).max(0.0);
    let count = (travel / JUNCTION_SWEEP_STEP_M).ceil() as usize;
    let mut poses = [(0.0, 0.0, 0.0); MAX_SAMPLES];
    let poses = &mut poses[..=count];
    poses[0] = body;
    for (step, pose) in poses.iter_mut().enumerate().skip(1) {
        let advance = travel * step as f64 / count as f64;
        *pose = ahead_pose(net, other_lane, other, advance);
    }
    bend_gap_ahead(net, lane, car, [other.len, other.wid], poses, look)
}

/// Swept-body clearance along a cornering vehicle's curved path (and onto its
/// receiving lane up to `look`). Used so turning cars sense nearby crossing or
/// adjacent bodies along their actual arc instead of only along a straight ray.
fn corner_sweep_gap(
    net: &Network,
    car: &Car,
    other_size: [f64; 2],
    other_poses: &[(f64, f64, f64)],
    look: f64,
) -> Option<f64> {
    let plan = car.corner_plan(net)?;
    let from = &net.lanes[car.corner_from as usize];
    let to = &net.lanes[car.lane as usize];
    let max_rem = (plan.arc_len - car.corner_s).max(0.0) + (to.length - plan.exit_arc).max(0.0);
    let look = look.min(max_rem).max(0.0);
    if look <= 0.0 {
        return None;
    }
    let motion = MovementPose::new(from, to, plan, car.len);
    let [length, width] = other_size;
    let reach = (car.len.hypot(car.wid) + length.hypot(width)) / 2.0;
    let reach_sq = reach * reach;
    let count = ((look / JUNCTION_SWEEP_STEP_M).ceil() as usize).max(1);
    for step in 0..=count {
        let advance = look * step as f64 / count as f64;
        let (x, z, yaw) = motion.at(car.corner_s + advance);
        if other_poses.iter().any(|&(ox, oz, heading)| {
            let (dx, dz) = (x - ox, z - oz);
            dx * dx + dz * dz <= reach_sq
                && geom::obb_penetration(
                    (x, z, yaw, car.len, car.wid),
                    (ox, oz, heading, length, width),
                ) > 0.0
        }) {
            return Some(look * step.saturating_sub(1) as f64 / count as f64);
        }
    }
    None
}

struct CornerSurface<'a> {
    lanes: [&'a Lane; 2],
    through_exit: bool,
    plan: &'a Plan,
    ends: [Option<f64>; 2],
    pad: Option<&'a crate::network::JunctionSurface>,
    same_level: bool,
}

impl<'a> CornerSurface<'a> {
    fn new(from: &'a Lane, to: &'a Lane, plan: &'a Plan) -> Self {
        let pad = from.junction_to(to);
        Self {
            lanes: [from, to],
            through_exit: pad.is_some() && geom::classify_movement(&from.pts, &to.pts) == Movement::Through,
            plan,
            ends: [from.surface_at(from.length - plan.entry_setback), to.surface_at(plan.exit_arc)],
            pad,
            same_level: from.level == to.level,
        }
    }

    fn fallback(&self, fraction: f64) -> Option<f64> {
        match self.ends {
            [Some(a), Some(b)] => Some(a + (b - a) * fraction),
            [a, b] if self.same_level => a.or(b),
            _ => None,
        }
    }

    fn at(&self, position: P2, fraction: f64) -> Option<f64> {
        if self.same_level && let Some(y) = self.lanes.iter().find_map(|lane| lane.pavement_height_at(position)) {
            return Some(y);
        }
        let fallback = self.fallback(fraction);
        let Some(pad) = self.pad else { return fallback };
        if let Some(y) = pad.height_near(position, fallback.unwrap_or_default()) {
            return Some(y);
        }
        let length = self.plan.arc_len;
        let station = fraction * length;
        let seams = self.plan.junction_grade_seams.get_or_init(|| {
            pad.movement_seams(self.plan, |arc| self.fallback(arc / length).unwrap_or_default())
        });
        let next = seams.partition_point(|knot| knot[0] <= station);
        if next > 0 && next == seams.len() && self.through_exit {
            // Follow the receiving grade once the path has left the pad.
            // Before reaching it, an offset approach can project to a
            // positive receiving arc while still on the approach pavement.
            let arc = self.plan.exit_arc - (length - station);
            if arc >= 0.0 {
                return self.lanes[1].surface_at(arc).or(fallback);
            }
        }
        let start = next.checked_sub(1).map(|i| seams[i])
            .or_else(|| self.fallback(0.0).map(|y| [0.0, y]));
        let end = seams.get(next).copied()
            .or_else(|| self.fallback(1.0).map(|y| [length, y]));
        match (start, end) {
            (Some([a, ya]), Some([b, yb])) if a < b => Some(ya + (yb - ya) * ((station - a) / (b - a)).clamp(0.0, 1.0)),
            _ => fallback,
        }
    }

    fn along(&self, from: &Lane, exit: &Lane, plan: &Plan, position: P2, distance: f64) -> (i8, f64) {
        let (level, height) = if distance <= plan.arc_len {
            let fraction = distance / plan.arc_len.max(f64::EPSILON);
            (from.level, self.at(position, fraction))
        } else {
            (exit.level, exit.surface_at(plan.exit_arc + distance - plan.arc_len))
        };
        (level, height.unwrap_or(f64::NAN))
    }
}

/// Last overlapping station on the held path, including the receiving lane.
/// Both movements are compared at their own road heights.
fn movement_conflict_end<'a>(net: &'a Network, bodies: [MovementFootprint; 2], replans: [Option<&'a Plan>; 2]) -> Option<f64> {
    let movement = |body: MovementFootprint, replan: Option<&'a Plan>| {
        let (lane, link) = net.nodes[body.node as usize].movements[body.movement];
        let from = &net.lanes[lane as usize];
        let link = &from.links[link as usize];
        let plan = replan.or(link.plan.as_ref())?;
        Some((from, link.to, plan))
    };
    let (from_a, to_a, plan_a) = movement(bodies[0], replans[0])?;
    let (from_b, to_b, plan_b) = movement(bodies[1], replans[1])?;
    let exit_a = &net.lanes[to_a as usize];
    let exit_b = &net.lanes[to_b as usize];
    let same_node = bodies[0].node == bodies[1].node;
    if !same_node {
        // A chord between entries bounds the space both sweeps can reach.
        let (x, z, _) = plan_a.pose_at(0.0);
        let (u, v, _) = plan_b.pose_at(0.0);
        let reach = |plan: &Plan, body: MovementFootprint| {
            let (len, wid) = body.dimensions();
            plan.arc_len + len / 2.0 + CLAIM_RELEASE_MARGIN_M + JUNCTION_SWEEP_STEP_M + len.hypot(wid) / 2.0
        };
        if (x - u).hypot(z - v) > reach(plan_a, bodies[0]) + reach(plan_b, bodies[1]) {
            return None;
        }
    }
    let (samples_a, bounds_a) = net.junction_samples(from_a, to_a, plan_a, bodies[0].dimensions(), 0.0, false);
    let (samples_b, bounds_b) = net.junction_samples(from_b, to_b, plan_b, bodies[1].dimensions(), 0.0, same_node);
    if bounds_a[0] > bounds_b[2] || bounds_b[0] > bounds_a[2] || bounds_a[1] > bounds_b[3] || bounds_b[1] > bounds_a[3] {
        return None;
    }
    let surface_a = CornerSurface::new(from_a, exit_a, plan_a);
    let surface_b = CornerSurface::new(from_b, exit_b, plan_b);
    let swept_a: Vec<_> = samples_a.iter().map(|a| {
        let y = surface_a.along(from_a, exit_a, plan_a, [a.body.0, a.body.1], a.distance);
        (a.body, y, a.body.3.hypot(a.body.4) / 2.0)
    }).collect();
    samples_b.iter().rev().find(|b| {
        let yb = surface_b.along(from_b, exit_b, plan_b, [b.body.0, b.body.1], b.distance);
        let radius = b.body.3.hypot(b.body.4) / 2.0;
        swept_a.iter().any(|&(a, ya, r)| {
            let (dx, dz) = (a.0 - b.body.0, a.1 - b.body.1);
            dx * dx + dz * dz < (radius + r).powi(2)
                && net.shares_surface(ya, yb) && geom::obb_penetration(a, b.body) > 0.0
        })
    }).map(|sample| sample.distance + JUNCTION_SWEEP_STEP_M)
}

impl Fleet {
    pub(crate) fn surface(&self, i: usize) -> (i8, f64) {
        (self.level[i], self.surface_y[i])
    }

    /// Diagnostic flags from the most recent sensing pass, before cars and
    /// walkers moved. This is an observation, not a braking-reason decision.
    pub fn pedestrian_observation(&self, i: usize) -> (bool, bool) {
        (self.person_gap[i].is_finite(), self.crossing_hold[i].is_finite())
    }

    pub fn horn_active(&self, i: usize, time: f64) -> bool {
        time < self.cars[i].horn_until
    }

    pub fn len(&self) -> usize {
        self.cars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cars.is_empty()
    }

    fn push_pose_slots(&mut self) {
        self.x.push(0.0);
        self.z.push(0.0);
        self.yaw.push(0.0);
        self.spd.push(0.0);
        self.level.push(0);
        self.surface_y.push(f64::NAN);
        self.leader_gap.push(f64::INFINITY);
        self.leader_len.push(4.0);
        self.leader_speed.push(0.0);
        self.leader_car.push(NONE);
        self.cross_gap.push(f64::INFINITY);
        self.overlap_escape.push(false);
        self.external_gap.push(f64::INFINITY);
        self.external_blocker.push(None);
        self.person_gap.push(f64::INFINITY);
        self.crossing_hold.push(f64::INFINITY);
        self.pass_clear.push(false);
        self.pass_clear_right.push(false);
        self.shift_clear.push(true);
    }

    /// `spawnCar(edge, color, random, entityId)`: the JS draw sequence, so a
    /// fleet spawned on the JS lane order from the JS seed picks the JS kinds and lanes.
    pub fn spawn(&mut self, net: &Network, lanes: &[LaneId], rng: &mut Mulberry32, seed_int: u32) -> bool {
        self.spawn_near(net, lanes, rng, seed_int, None)
    }

    pub(crate) fn spawn_near(&mut self, net: &Network, lanes: &[LaneId], rng: &mut Mulberry32, seed_int: u32, near: Option<([f64; 2], f64)>) -> bool {
        self.spawn_as(None, net, lanes, rng, seed_int, near)
    }

    /// `spawn_near` with the kind given (None: the lane's own mix).
    pub(crate) fn spawn_as(&mut self, forced: Option<u8>, net: &Network, lanes: &[LaneId], rng: &mut Mulberry32, seed_int: u32, near: Option<([f64; 2], f64)>) -> bool {
        if lanes.is_empty() {
            return false;
        }
        let id = self.next_id; // was `self.cars.len()`, the same number while no car is handed off
        let first = lanes[(rng.next_f64() * lanes.len() as f64) as usize];
        let _paint = rng.next_f64();
        let mixed = pick_kind_for_lane(&net.lanes[first as usize], rng.next_f64());
        let kind = forced.unwrap_or(mixed);
        let (len, wid) = model_dimensions(net, seed_int, id, kind);
        let any_non_terminus = lanes.iter().any(|&l| !net.lanes[l as usize].terminus);
        let any_non_twltl = lanes.iter().any(|&l| net.lanes[l as usize].role != geom::LaneRole::TwoWayLeftTurn);
        let mut placement = None;
        for attempt in 0..10 {
            let cand = if attempt == 0 { first } else { lanes[(rng.next_f64() * lanes.len() as f64) as usize] };
            let lane = &net.lanes[cand as usize];
            if (any_non_terminus && lane.terminus)
                || (any_non_twltl && lane.role == geom::LaneRole::TwoWayLeftTurn)
                || !lane.allows_vehicle(u16::from(kind), len, wid)
            {
                continue;
            }
            let segs = (lane.pts.len().saturating_sub(1)).max(1);
            let path_index = (rng.next_f64() * segs as f64) as usize;
            let seg_len = {
                let l = lane.cum.get(path_index + 1).copied().unwrap_or(lane.length) - lane.cum[path_index];
                if l == 0.0 { 1.0 } else { l }
            };
            let arc = lane.cum[path_index] + rng.next_f64() * seg_len;
            if let Some(([x, z], radius)) = near.filter(|(_, r)| lane.length > *r) {
                let (px, pz, _, _, _) = geom::at_arc(&lane.pts, &lane.cum, arc);
                if (px - x).hypot(pz - z) > radius {
                    continue;
                }
            }
            let bar_edge = match lane.control {
                ControlKind::Signal { stop_offset_m, bar_depth_m, .. }
                | ControlKind::MappedStop { stop_offset_m, bar_depth_m, .. } => Some(stop_offset_m + bar_depth_m * 0.5),
                ControlKind::Stop { enforced: true, .. } => Some(net.stop_offset(cand)),
                ControlKind::RailGate { stop_offset_m, .. } => Some(stop_offset_m),
                _ => None,
            };
            if let Some(edge) = bar_edge {
                let min_from_end = edge + len / 2.0;
                let hold = min_from_end.max(lane.hold_for(kind));
                let limit = if lane.length > hold + 0.5 { hold } else { min_from_end };
                if arc > (lane.length - limit).max(0.0) - 0.25 {
                    continue;
                }
            }
            let clear = if near.is_some() {
                // Start a live car wholly on the lane, behind the junction
                // hold, with a reachable exit and body clearance.
                arc >= len / 2.0
                    && lane.length - arc >= lane.hold_for(kind).max(len / 2.0)
                    && net.any_reachable_for(cand, arc, len, wid)
                    && !self.slot_occupied(net, cand, arc, (len, wid), None)
            } else {
                !self.cars.iter().any(|o| o.lane == cand && (o.arc - arc).abs() < 7.0)
            };
            if clear {
                placement = Some((cand, arc));
                break;
            }
        }
        let Some((lane, arc)) = placement else { return false };
        let speed = 1.5 + rng.next_f64() * 2.5;
        let pace = driver_pace(id, seed_int, DRIVER_PACE_MIN, DRIVER_PACE_SPAN);
        self.cars.push(Car {
            id,
            kind,
            len,
            wid,
            pace,
            lane,
            arc,
            speed,
            max_speed: net.lanes[lane as usize].max_speed * pace,
            next: NO_LINK,
            corner_from: NONE,
            corner_link: NO_LINK,
            corner_s: 0.0,
            corner_replan: None,
            claim_node: NONE,
            claim_move: 0,
            claim_exit: 0.0,
            claim_stall: 0.0,
            claim_yield: 0.0,
            junction_wait: 0.0,
            stop_released: false,
            stop_hold: 0.0,
            stop_arrival: None,
            terminal_timer: 0.0,
            gridlock_stall: 0.0,
            cross_wait: 0.0,
            person_hold: 0.0,
            travelled: 0.0,
            braking: false,
            turn_side: 0,
            hazards: false,
            reversing: false,
            parked: false,
            emergency_strobe: false,
            lateral_offset: 0.0,
            yielding_to_siren: false,
            emergency_red_override: false,
            horn_until: 0.0,
            horn_ready_at: 0.0,
            horn_count: 0,
            impatience_timer: 0.0,
            blocked_timer: 0.0,
            pass_signal_at: None,
            bypass_signal_at: None,
            bypass_target: None,
            bypass_lat_target: 0.0,
            bypass_end_arc: 0.0,
            bypass_lane: NONE,
            bypass_stall_timer: 0.0,
            bypass_aborting: false,
            intended_movement: None,
            far: false,
            lod_debt: 0.0,
        });
        self.next_id += 1; // net
        self.push_pose_slots();
        let i = self.cars.len() - 1;
        self.write_pose(net, i);
        true
    }

    /// Spawn a specific vehicle kind (`0..=8`: sedan..bus, bicycle, motorcycle, police,
    /// ambulance, tow truck) onto `lane` at `arc`, respecting lane modal role & envelope.
    pub fn spawn_kind(
        &mut self,
        net: &Network,
        lane: LaneId,
        arc: f64,
        speed: f64,
        kind: u16,
        seed_int: u32,
    ) -> Option<usize> {
        let l = net.lanes.get(lane as usize)?;
        if !l.alive {
            return None;
        }
        let kind_u8 = kind as u8;
        let id = self.next_id;
        let (len, wid) = model_dimensions(net, seed_int, id, kind_u8);
        if !l.allows_vehicle(kind, len, wid) {
            return None;
        }
        let pace = driver_pace(id, seed_int, DRIVER_PACE_MIN, DRIVER_PACE_SPAN);
        let base_max = match kind {
            crate::output::KIND_BICYCLE => l.max_speed.min(crate::bikes::BICYCLE_PROFILE.cruise_mps),
            crate::output::KIND_MOTORCYCLE => l.max_speed.min(crate::bikes::MOTORCYCLE_PROFILE.cruise_mps),
            _ => l.max_speed,
        };
        let emergency_strobe = matches!(
            kind,
            crate::output::KIND_POLICE | crate::output::KIND_AMBULANCE | crate::output::KIND_TOW_TRUCK
        );
        self.cars.push(Car {
            id,
            kind: kind_u8,
            len,
            wid,
            pace,
            lane,
            arc: arc.clamp(0.0, l.length),
            speed,
            max_speed: base_max * pace,
            next: NO_LINK,
            corner_from: NONE,
            corner_link: NO_LINK,
            corner_s: 0.0,
            corner_replan: None,
            claim_node: NONE,
            claim_move: 0,
            claim_exit: 0.0,
            claim_stall: 0.0,
            claim_yield: 0.0,
            junction_wait: 0.0,
            stop_released: false,
            stop_hold: 0.0,
            stop_arrival: None,
            terminal_timer: 0.0,
            gridlock_stall: 0.0,
            cross_wait: 0.0,
            person_hold: 0.0,
            travelled: 0.0,
            braking: false,
            turn_side: 0,
            hazards: false,
            reversing: false,
            parked: false,
            emergency_strobe,
            lateral_offset: 0.0,
            yielding_to_siren: false,
            emergency_red_override: emergency_strobe,
            horn_until: 0.0,
            horn_ready_at: 0.0,
            horn_count: 0,
            impatience_timer: 0.0,
            blocked_timer: 0.0,
            pass_signal_at: None,
            bypass_signal_at: None,
            bypass_target: None,
            bypass_lat_target: 0.0,
            bypass_end_arc: 0.0,
            bypass_lane: NONE,
            bypass_stall_timer: 0.0,
            bypass_aborting: false,
            intended_movement: None,
            far: false,
            lod_debt: 0.0,
        });
        self.next_id += 1;
        self.push_pose_slots();
        let i = self.cars.len() - 1;
        self.write_pose(net, i);
        Some(i)
    }

    /// (`--npc-interact`) Remove a car by its simulation `id` (a player took it),
    /// releasing its junction claims as a hand-off does. None when no car has the id.
    pub fn remove_by_id(&mut self, id: u32) -> Option<CarHandoff> {
        let i = self.cars.iter().position(|c| c.id == id)?;
        Some(self.take(i))
    }

    /// hand car `i` off (to another region): it leaves this fleet with its
    /// state and pose; its junction claim is released, and the last car takes
    /// its index (claims renumbered). Draws no random numbers.
    pub fn take(&mut self, i: usize) -> CarHandoff {
        self.release_claim(i);
        let last = self.cars.len() - 1;
        if i != last {
            for s in &mut self.claims {
                for k in 0..s.n as usize {
                    if s.car[k] == last as u32 {
                        s.car[k] = i as u32;
                    }
                }
            }
        }
        let car = self.cars.swap_remove(i);
        let pose = [self.x.swap_remove(i), self.z.swap_remove(i), self.yaw.swap_remove(i), self.spd.swap_remove(i)];
        self.level.swap_remove(i);
        self.surface_y.swap_remove(i);
        self.leader_gap.swap_remove(i);
        self.leader_len.swap_remove(i);
        self.leader_speed.swap_remove(i);
        self.leader_car.swap_remove(i);
        self.cross_gap.swap_remove(i);
        self.overlap_escape.swap_remove(i);
        self.external_gap.swap_remove(i);
        self.external_blocker.swap_remove(i);
        self.person_gap.swap_remove(i);
        self.crossing_hold.swap_remove(i);
        self.pass_clear.swap_remove(i);
        self.pass_clear_right.swap_remove(i);
        self.shift_clear.swap_remove(i);
        CarHandoff { car, pose }
    }

    /// take in a car handed off by another region on the same network,
    /// keeping its id, kind, pace, lane, arc, speed and corner. It holds no
    /// junction claim here (it re-claims on its next decision). Returns its
    /// index. Ids stay unique only if the regions number from disjoint bases
    /// (`Region::with_id_base`).
    pub fn adopt(&mut self, net: &Network, h: CarHandoff) -> usize {
        let mut car = h.car;
        car.claim_node = NONE;
        car.claim_stall = 0.0;
        self.cars.push(car);
        self.push_pose_slots();
        let i = self.cars.len() - 1;
        self.write_pose(net, i);
        i
    }

    /// `queueInsertBlocked(edge, arc, kind, dims, ignore)`: may car `me` be set
    /// down at `arc` on `lane`? Not past every reachable exit, not inside the
    /// junction hold, not inside a queue headway on the lane, and its presented
    /// body (plus the insert margin) clear of every nearby body on any lane.
    pub fn insert_blocked(&self, net: &Network, lane: LaneId, arc: f64, me: usize) -> bool {
        self.landing_blocked(net, lane, arc, self.current_landing(me))
    }

    pub(crate) fn landing_blocked(&self, net: &Network, lane: LaneId, arc: f64, landing: Landing) -> bool {
        let l = &net.lanes[lane as usize];
        if !l.allows_vehicle(u16::from(landing.kind), landing.len, landing.wid) {
            return true;
        }
        let has_exits = l.links.iter().any(|k| k.drivable);
        if has_exits && !net.any_reachable_for_kind(lane, arc, u16::from(landing.kind), landing.len, landing.wid) {
            return true;
        }
        if has_exits && arc > l.length - landing.hold(l) {
            return true;
        }
        self.slot_occupied(net, lane, arc, (landing.len, landing.wid), Some(landing.car))
    }

    fn slot_occupied(&self, net: &Network, lane_id: LaneId, arc: f64, (len, wid): (f64, f64), ignore: Option<usize>) -> bool {
        let lane = &net.lanes[lane_id as usize];
        let (x, z, yaw) = lane.vehicle_pose(arc, len);
        let surface = (lane.level, lane.surface_at(arc).unwrap_or(f64::NAN));
        const INSERT_MARGIN: f64 = 0.30; // QUEUE_SEPARATION.insertMargin
        for (j, o) in self.cars.iter().enumerate() {
            if ignore == Some(j) {
                continue;
            }
            let shares_surface = net.shares_surface(surface, self.surface(j));
            if o.lane == lane_id {
                let headway = (len + o.len) / 2.0 + MIN_BUMPER_GAP + FOLLOW_SETTLE_MARGIN;
                let blocks_slot = if !o.cornering() {
                    shares_surface && (o.arc - arc).abs() < headway.max(7.0)
                } else if !o.passing() {
                    // An incoming turn still owns space on the receiving lane.
                    // Checking its present box alone can insert a new car in its sweep.
                    arc < o.corner_plan(net).map_or(0.0, |plan| plan.exit_arc) + headway
                } else {
                    false
                };
                if blocks_slot {
                    return true;
                }
            }
            if !shares_surface {
                continue;
            }
            // Reject slots intersecting an active cornering vehicle's remaining
            // sweep or a vehicle's claimed upcoming junction turn sweep.
            let check_sweep = |from: &Lane, to: &Lane, plan: &Plan, start_s: f64, olen: f64, owid: f64| -> bool {
                let rem = (plan.arc_len - start_s).max(0.0);
                let bound = rem + (geom::hypot(len, wid) + geom::hypot(olen, owid)) * 0.5 + INSERT_MARGIN;
                if geom::hypot(self.x[j] - x, self.z[j] - z) > bound + (from.length - o.arc).max(0.0) {
                    return false;
                }
                let motion = MovementPose::new(from, to, plan, olen);
                let count = ((rem / JUNCTION_SWEEP_STEP_M).ceil() as usize).clamp(1, 32);
                for step in 0..=count {
                    let s = start_s + rem * step as f64 / count as f64;
                    let (sx, sz, syaw) = motion.at(s);
                    if geom::obb_penetration(
                        (x, z, yaw, len + INSERT_MARGIN, wid + INSERT_MARGIN),
                        (sx, sz, syaw, olen, owid),
                    ) > 0.0 {
                        return true;
                    }
                }
                false
            };
            if o.cornering() && !o.passing() {
                if let Some(plan) = o.corner_plan(net) {
                    let from = &net.lanes[o.corner_from as usize];
                    let to = &net.lanes[o.lane as usize];
                    if check_sweep(from, to, plan, o.corner_s, o.len, o.wid) {
                        return true;
                    }
                }
            } else if !o.cornering() && o.claim_node != NONE && o.next != NO_LINK {
                let from = &net.lanes[o.lane as usize];
                if let Some(link) = from.links.get(o.next as usize)
                    && let Some(plan) = link.plan.as_ref()
                {
                    let to = &net.lanes[link.to as usize];
                    if check_sweep(from, to, plan, 0.0, o.len, o.wid) {
                        return true;
                    }
                }
            }
            if o.lane != lane_id {
                let spawn_stop = 4.5 * 4.5 / (2.0 * DECEL) + MIN_BUMPER_GAP;
                if cross_corridor_gap(x, z, yaw, len, wid, self.x[j], self.z[j], self.yaw[j], o.len, o.wid, spawn_stop).is_some() {
                    return true;
                }
            }
            let reach = (geom::hypot(len, wid) + geom::hypot(o.len, o.wid)) / 2.0 + INSERT_MARGIN;
            if geom::hypot(self.x[j] - x, self.z[j] - z) > reach {
                continue;
            }
            if geom::obb_penetration((x, z, yaw, len + INSERT_MARGIN, wid + INSERT_MARGIN), (self.x[j], self.z[j], self.yaw[j], o.len, o.wid)) > 0.0 {
                return true;
            }
        }
        false
    }

    fn current_landing(&self, car: usize) -> Landing {
        let c = &self.cars[car];
        Landing { car, kind: c.kind, len: c.len, wid: c.wid }
    }

    /// The body of the incoming model must fit before the old ID is retired.
    pub(crate) fn prepare_landing(&self, net: &Network, car: usize, replacement_seed: Option<u32>) -> Landing {
        let mut landing = self.current_landing(car);
        if let Some(seed) = replacement_seed.filter(|_| net.model_footprints.is_some()) {
            (landing.len, landing.wid) = model_dimensions(net, seed, self.next_id, landing.kind);
        }
        landing
    }

    #[cfg(test)]
    pub(crate) fn landing_arc(&self, lane: &Lane, preferred: f64, car: usize) -> Option<f64> {
        self.current_landing(car).arc(lane, preferred)
    }

    #[cfg(test)]
    pub(crate) fn landing_body(&self, lane: &Lane, arc: f64, car: usize) -> TrafficObstacle {
        self.current_landing(car).body(lane, arc)
    }

    /// `landingUnfit(car, edge, arc, speed)`: fit behind the junction hold with
    /// braking room and leave the whole body on a lane with a reachable exit.
    pub fn landing_unfit(&self, net: &Network, lane: LaneId, arc: f64, me: usize, speed: f64) -> bool {
        self.current_landing(me).unfit(net, lane, arc, speed)
    }

    /// `repairQueueInsert`: the nearest clear arc in 2.75 m strides, ahead first.
    pub fn repair_insert(&self, net: &Network, lane: LaneId, arc: f64, me: usize) -> Option<f64> {
        self.repair_landing(net, lane, arc, self.current_landing(me))
    }

    fn repair_landing(&self, net: &Network, lane: LaneId, arc: f64, landing: Landing) -> Option<f64> {
        let l = &net.lanes[lane as usize];
        if !l.allows_vehicle(u16::from(landing.kind), landing.len, landing.wid) {
            return None;
        }
        if !self.landing_blocked(net, lane, arc, landing) {
            return Some(arc);
        }
        let max_arc = l.length - 2.0;
        if !(max_arc > 2.0) {
            return None;
        }
        const REPAIR_STEP: f64 = 2.75; // QUEUE_SEPARATION.repairStep
        let strides = (l.length / REPAIR_STEP).ceil() as i32;
        for k in 1..=strides {
            for dir in [1.0, -1.0] {
                let c = arc + dir * k as f64 * REPAIR_STEP;
                if c < 2.0 || c > max_arc {
                    continue;
                }
                if !self.landing_blocked(net, lane, c, landing) {
                    return Some(c);
                }
            }
        }
        None
    }

    /// `separateQueuedCars`: after the seeded spawn, move every car that breaks
    /// the insert constraint to the nearest clear arc on its lane, else onto the
    /// next lane (in network order) with room. Draws no random numbers.
    pub fn separate(&mut self, net: &Network) {
        let lanes = net.lanes.len();
        for i in 0..self.cars.len() {
            let (lane, arc) = (self.cars[i].lane, self.cars[i].arc);
            if !self.insert_blocked(net, lane, arc, i) {
                continue;
            }
            if let Some(a) = self.repair_insert(net, lane, arc, i) {
                self.cars[i].arc = a;
                self.write_pose(net, i);
                continue;
            }
            for e in 1..=lanes {
                let cand = ((lane as usize + e) % lanes) as LaneId;
                let l = &net.lanes[cand as usize];
                if !l.alive || !(l.length > 8.0) {
                    continue;
                }
                let middle = js_clamp(l.length / 2.0, 2.0, (l.length - 2.0).max(2.0));
                if let Some(a) = self.repair_insert(net, cand, middle, i) {
                    let speed = self.cars[i].speed;
                    self.place(net, i, cand, a, speed);
                    break;
                }
            }
        }
    }

    /// Pose from the route cursor (lane arc, or the plan while cornering).
    pub fn write_pose(&mut self, net: &Network, i: usize) {
        let car = &self.cars[i];
        let lane = &net.lanes[car.lane as usize];
        let (x, z, yaw) = if car.cornering() {
            match car.corner_plan(net) {
                Some(p) => MovementPose::new(&net.lanes[car.corner_from as usize], lane, p, car.len).at(car.corner_s),
                None => {
                    let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, 0.0);
                    (x, z, dx.atan2(dz))
                }
            }
        } else {
            lane.vehicle_pose(car.arc.clamp(0.0, lane.length), car.len)
        };
        let (x, z) = if car.lateral_offset.abs() > 1e-6 && !car.cornering() {
            let (s, c) = yaw.sin_cos();
            (x + c * car.lateral_offset, z - s * car.lateral_offset)
        } else {
            (x, z)
        };
        self.x[i] = x;
        self.z[i] = z;
        self.yaw[i] = yaw;
        self.spd[i] = car.speed;
        self.level[i] = lane.level;
        let surface = if car.cornering() {
            car.corner_plan(net).and_then(|plan| {
                let surface = CornerSurface::new(&net.lanes[car.corner_from as usize], lane, plan);
                let fraction = (car.corner_s / plan.arc_len.max(f64::EPSILON)).clamp(0.0, 1.0);
                surface.at([x, z], fraction)
            })
        } else {
            lane.surface_at_position(car.arc, [x, z])
        };
        self.surface_y[i] = surface.unwrap_or(f64::NAN);
    }

    fn sort_key(lane: LaneId, arc: f64) -> u64 {
        ((lane as u64) << 32) | (((arc + 2000.0) * 256.0).clamp(0.0, u32::MAX as f64) as u64)
    }

    /// The first (lowest-arc) car on a lane, from the sorted order.
    fn first_on_lane(&self, lane: LaneId, skip: usize) -> Option<usize> {
        let lo = self.order.partition_point(|e| (e.0 >> 32) < lane as u64);
        let mut k = lo;
        while k < self.order.len() && (self.order[k].0 >> 32) == lane as u64 {
            let i = self.order[k].1 as usize;
            if i != skip {
                return Some(i);
            }
            k += 1;
        }
        None
    }

    fn last_on_lane(&self, lane: LaneId) -> Option<usize> {
        let end = self.order.partition_point(|e| (e.0 >> 32) <= lane as u64);
        let &(key, i) = self.order.get(end.checked_sub(1)?)?;
        (key >> 32 == lane as u64).then_some(i as usize)
    }

    fn note_leader(&mut self, follower: usize, leader: usize, gap: f64) {
        if gap < self.leader_gap[follower] {
            self.leader_gap[follower] = gap;
            self.leader_len[follower] = self.cars[leader].len;
            self.leader_speed[follower] = self.cars[leader].speed;
            self.leader_car[follower] = leader as u32;
        }
    }

    /// Both lanes remain occupied until the body has moved clear of its source lane.
    fn sense_passing_bodies(&mut self, net: &Network) {
        for i in 0..self.cars.len() {
            let c = &self.cars[i];
            if !c.passing() {
                continue;
            }
            let source = c.corner_from;
            let lane = &net.lanes[source as usize];
            let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, 0.0);
            let rx = self.x[i] - x;
            let rz = self.z[i] - z;
            let arc = rx * dx + rz * dz;
            let lateral = (rx * dz - rz * dx).abs();
            let wid = c.wid;
            let mut k = self.order.partition_point(|e| (e.0 >> 32) < source as u64);
            while let Some(&(_, j)) = self.order.get(k).filter(|e| (e.0 >> 32) == source as u64) {
                let j = j as usize;
                let other = &self.cars[j];
                if lateral < (wid + other.wid) / 2.0 + PERSON_SIDE_MARGIN_M {
                    let lead = other.arc - arc;
                    if lead >= 0.0 {
                        self.note_leader(i, j, lead);
                    } else {
                        self.note_leader(j, i, -lead);
                    }
                }
                k += 1;
            }
        }
    }

    // ------------------------------------------------------------ sense

    /// Every gap a car's speed law reads, from the fleet as the last step left it.
    pub fn sense(&mut self, net: &Network, walkers_x: &[f64], walkers_z: &[f64], walker_grid: &Grid, bands: &[Band]) {
        let n = self.cars.len();
        self.physical_advance.clear();
        self.external_obstacles.clear();
        for i in 0..n {
            self.overlap_escape[i] = false;
            self.external_gap[i] = f64::INFINITY;
            self.external_blocker[i] = None;
            self.leader_car[i] = NONE;
        }
        // Lane order (`updateCarSpacing`'s byEdge buckets, sorted by arc).
        self.order.clear();
        for (i, c) in self.cars.iter().enumerate() {
            self.order.push((Self::sort_key(c.lane, c.arc), i as u32));
        }
        self.order.sort_unstable();
        for k in 0..n {
            let i = self.order[k].1 as usize;
            let lane = self.order[k].0 >> 32;
            let mut next_k = k + 1;
            let mut found = None;
            while let Some(&(key, j)) = self.order.get(next_k) {
                if key >> 32 != lane {
                    break;
                }
                let j = j as usize;
                let lat_sep = (self.cars[j].lateral_offset - self.cars[i].lateral_offset).abs();
                let need_sep = (self.cars[i].wid + self.cars[j].wid) * 0.5 + 0.25;
                if lat_sep < need_sep {
                    found = Some(j);
                    break;
                }
                next_k += 1;
            }
            match found {
                Some(j) => {
                    self.leader_gap[i] = self.cars[j].arc - self.cars[i].arc;
                    self.leader_len[i] = self.cars[j].len;
                    self.leader_speed[i] = self.cars[j].speed;
                    self.leader_car[i] = j as u32;
                }
                None => {
                    self.leader_gap[i] = f64::INFINITY;
                    self.leader_len[i] = 4.0;
                    self.leader_car[i] = NONE;
                }
            }
        }
        // Across the junction: the car the leader term will meet on the chosen next lane.
        for i in 0..n {
            if self.leader_gap[i].is_finite() || self.cars[i].cornering() || self.cars[i].next == NO_LINK {
                continue;
            }
            let c = &self.cars[i];
            let lane = &net.lanes[c.lane as usize];
            let Some(link) = lane.links.get(c.next as usize) else { continue };
            let remaining = lane.length - c.arc;
            let follow_look = net.following_time_gap_s.filter(|_| geom::freeway(&lane.highway))
                .map_or(40.0, |gap| (c.speed * gap).max(40.0));
            if remaining > follow_look {
                continue;
            }
            if let Some(j) = self.first_on_lane(link.to, i) {
                let (setback, arc_len, exit) =
                    link.plan.as_ref().map_or((0.0, 0.0, 0.0), |p| (p.entry_setback.clamp(0.0, remaining), p.arc_len, p.exit_arc));
                self.leader_gap[i] = remaining - setback + arc_len + (self.cars[j].arc - exit);
                self.leader_len[i] = self.cars[j].len;
                self.leader_speed[i] = self.cars[j].speed;
                self.leader_car[i] = j as u32;
            }
        }
        self.sense_passing_bodies(net);
        // Cross corridor (`updateCrossConflictGaps`).
        let grid = self.grid.get_or_insert_with(|| Grid::new(CROSS_CELL_M));
        grid.build(&self.x, &self.z, CROSS_CELL_M, |_| true);
        let grid = self.grid.as_ref().unwrap();
        for i in 0..n {
            let c = &self.cars[i];
            let full_look = cross_lookahead(c.speed.max(0.0));
            let mut look = full_look;
            if c.cornering() {
                let arc_len = c.corner_plan(net).map_or(0.5, |p| p.arc_len);
                look = look.min((arc_len - c.corner_s).max(1.0));
            } else {
                let lane = &net.lanes[c.lane as usize];
                let remaining = lane.length - c.arc;
                let setback = if c.next != NO_LINK {
                    lane.links.get(c.next as usize).and_then(|l| l.plan.as_ref()).map_or(0.0, |p| p.entry_setback)
                } else {
                    0.0
                };
                look = look.min((remaining - setback).max(1.0));
            }
            let (x, z, yaw) = (self.x[i], self.z[i], self.yaw[i]);
            let (fx, fz) = (yaw.sin(), yaw.cos());
            let lane = &net.lanes[c.lane as usize];
            let on_bend = !c.cornering() && lane.bend_within(c.arc, look, c.len);
            let query_look = if !c.cornering() && seamless_through_next(net, lane, c).is_some() { full_look } else { look };
            let (x0, z0, x1, z1) = if on_bend || c.cornering() {
                let radius = query_look + (c.len.hypot(c.wid)
                    + f64::from(PRESENTED_LENGTH[3]).hypot(f64::from(PRESENTED_WIDTH[3]))) / 2.0;
                (x - radius, z - radius, x + radius, z + radius)
            } else {
                // Pad wide enough to see fast perpendicular cross-traffic before
                // an un-noded crossing enters braking distance.
                let pad = 18.0_f64;
                (x.min(x + fx * query_look) - pad, z.min(z + fz * query_look) - pad,
                    x.max(x + fx * query_look) + pad, z.max(z + fz * query_look) + pad)
            };
            let mut best = f64::INFINITY;
            let mut escaping_overlap = false;
            let cars = &self.cars;
            let (xs, zs, yaws) = (&self.x, &self.z, &self.yaw);
            let (levels, surface_ys) = (&self.level, &self.surface_y);
            let (leader_gaps, leader_lens) = (&self.leader_gap, &self.leader_len);
            grid.query(x0, z0, x1, z1, |j| {
                let j = j as usize;
                if j == i || !net.shares_surface((levels[i], surface_ys[i]), (levels[j], surface_ys[j])) {
                    return;
                }
                let o = &cars[j];
                let body = (xs[j], zs[j], yaws[j]);
                if o.lane == c.lane {
                    // A loop can bring a car back toward another that is
                    // well behind it along the lane. Ordinary close followers
                    // still yield to their leader.
                    let separation = o.arc - c.arc;
                    let follower_gap = (c.len + o.len) / 2.0 + MIN_BUMPER_GAP;
                    if !c.cornering() && !o.cornering()
                        && (separation > 0.0 || separation < -follower_gap)
                        && lane.bend_within(c.arc.min(o.arc), separation.abs(), c.len.max(o.len))
                        && let Some(gap) = bend_gap(lane, c, [o.len, o.wid], &[body], look)
                    {
                        best = best.min(gap);
                    }
                    return;
                }
                // Deterministic overlap-escape: if two vehicles on different lanes
                // already overlap, only permit forward creep when advancing strictly
                // reduces penetration (or separates without deepening overlap or
                // hitting a third car), rather than driving deeper into `o`.
                let pair_reach = (c.len.hypot(c.wid) + o.len.hypot(o.wid)) * 0.5;
                let dist_sq = (x - xs[j]).powi(2) + (z - zs[j]).powi(2);
                if dist_sq <= pair_reach * pair_reach {
                    let cur_pen = geom::obb_penetration(
                        (x, z, yaw, c.len, c.wid),
                        (xs[j], zs[j], yaws[j], o.len, o.wid),
                    );
                    if cur_pen > 0.0 {
                        let rank_c = overlap_escape_rank(
                            net, grid, cars, xs, zs, yaws, levels, surface_ys,
                            leader_gaps, leader_lens, i, j, cur_pen,
                        );
                        let rank_o = overlap_escape_rank(
                            net, grid, cars, xs, zs, yaws, levels, surface_ys,
                            leader_gaps, leader_lens, j, i, cur_pen,
                        );
                        let may_escape = rank_c > 0
                            && (rank_c > rank_o || (rank_c == rank_o && !priority_yields(c, o)));
                        if may_escape {
                            escaping_overlap = true;
                        } else {
                            best = 0.0;
                        }
                        return;
                    }
                }
                let other_look = cross_lookahead(o.speed.max(0.0));
                if c.cornering() && c.corner_plan(net).is_some() {
                    // Mid-block lane-change passing already tracks moving same-direction
                    // source-lane bodies via `sense_passing_bodies`.
                    if c.passing() && o.lane == c.corner_from && o.speed > STALL_SPEED_MS {
                        return;
                    }
                    let sweep_bound = look + pair_reach;
                    if dist_sq <= sweep_bound * sweep_bound
                        && let Some(gap) = corner_sweep_gap(net, c, [o.len, o.wid], &[body], look)
                    {
                        let mutual_gap = if o.cornering() && o.corner_plan(net).is_some() {
                            corner_sweep_gap(net, o, [c.len, c.wid], &[(x, z, yaw)], other_look)
                        } else {
                            cross_corridor_gap(xs[j], zs[j], yaws[j], o.len, o.wid, x, z, yaw, c.len, c.wid, other_look)
                        };
                        let mutual = mutual_gap.is_some();
                        let brake_dist = c.speed * c.speed / (2.0 * FOLLOW_DECEL) + MIN_BUMPER_GAP;
                        let step_blocked = gap < MIN_BUMPER_GAP || {
                            let (nx, nz, nyaw) = car_pose_ahead(net, c, (x, z, yaw), 0.5);
                            geom::obb_penetration(
                                (nx, nz, nyaw, c.len, c.wid),
                                (xs[j], zs[j], yaws[j], o.len, o.wid),
                            ) > 0.0
                        };
                        let urgent = (gap < brake_dist && (c.speed > 0.5 || o.speed > 0.5)) || step_blocked;
                        if !mutual || yields_to(c, o) || urgent {
                            best = best.min(gap);
                        }
                    }
                    return;
                }
                let other_lane = &net.lanes[o.lane as usize];
                // Nearby vehicles on either side can sweep across the
                // divider as their chassis turn through the same bend.
                if !c.cornering() && !o.cornering() && lane.segment == other_lane.segment
                    && (on_bend || other_lane.bend_within(o.arc, other_look, o.len))
                {
                    // Give the front vehicle room to clear the bend. A
                    // vehicle in the next lane can close on its rear corner
                    // even though the current footprints are still clear.
                    let gap = if lane.end_node == other_lane.end_node
                        && (other_lane.length - o.arc, o.id) < (lane.length - c.arc, c.id)
                    {
                        adjacent_bend_gap(lane, c, other_lane, o, body, look, other_look)
                    } else {
                        bend_gap(lane, c, [o.len, o.wid], &[body], look)
                    };
                    if let Some(gap) = gap {
                        best = best.min(gap);
                    }
                    return;
                }
                // Some paved lane paths cross or graze around sharp bends between
                // routing nodes (including immediately past an uncontrolled straight
                // polyline split). Look ahead seamlessly on both paths so the yielding
                // driver brakes before the conflict while the other body approaches.
                if !c.cornering() && !o.cornering() && o.speed > STALL_SPEED_MS
                    && lane.end_node != other_lane.end_node && lane.start_node != other_lane.end_node
                    && lane.end_node != other_lane.start_node && lane.start_node != other_lane.start_node
                    && priority_yields(c, o)
                {
                    let my_reach = ahead_limit(net, lane, c, query_look);
                    let other_reach = ahead_limit(net, other_lane, o, other_look);
                    let (a, b, ay) = ahead_pose(net, lane, c, my_reach);
                    let (u, v, oy) = ahead_pose(net, other_lane, o, other_reach);
                    let a_nose = [a + ay.sin() * c.len * 0.5, b + ay.cos() * c.len * 0.5];
                    let u_nose = [u + oy.sin() * o.len * 0.5, v + oy.cos() * o.len * 0.5];
                    let paths_cross = geom::segments_cross([x, z], a_nose, [xs[j], zs[j]], u_nose);
                    let other_on_bend = other_lane.bend_within(o.arc, other_look, o.len);
                    let pad = (c.len.hypot(c.wid) + o.len.hypot(o.wid)) * 0.5;
                    let bboxes_near = (on_bend || other_on_bend)
                        && x.min(a_nose[0]) - pad <= xs[j].max(u_nose[0])
                        && x.max(a_nose[0]) + pad >= xs[j].min(u_nose[0])
                        && z.min(a_nose[1]) - pad <= zs[j].max(u_nose[1])
                        && z.max(a_nose[1]) + pad >= zs[j].min(u_nose[1]);
                    if (paths_cross || bboxes_near)
                        && let Some(gap) = adjacent_bend_gap_ahead(net, lane, c, other_lane, o, body, query_look, other_look)
                    {
                        best = best.min(gap);
                    }
                }
                let Some(gap) = cross_corridor_gap(x, z, yaw, c.len, c.wid, xs[j], zs[j], yaws[j], o.len, o.wid, look) else {
                    return;
                };
                let mutual_gap = if o.cornering() && o.corner_plan(net).is_some() {
                    corner_sweep_gap(net, o, [c.len, c.wid], &[(x, z, yaw)], other_look)
                } else {
                    cross_corridor_gap(xs[j], zs[j], yaws[j], o.len, o.wid, x, z, yaw, c.len, c.wid, other_look)
                };
                let mutual = mutual_gap.is_some();
                let brake_dist = c.speed * c.speed / (2.0 * FOLLOW_DECEL) + MIN_BUMPER_GAP;
                let o_obstructing_box = o.cornering() && !c.cornering();
                let step_blocked = gap < MIN_BUMPER_GAP || {
                    let (nx, nz, nyaw) = car_pose_ahead(net, c, (x, z, yaw), 0.5);
                    geom::obb_penetration(
                        (nx, nz, nyaw, c.len, c.wid),
                        (xs[j], zs[j], yaws[j], o.len, o.wid),
                    ) > 0.0
                };
                let urgent = (gap < brake_dist && (c.speed > 0.5 || o.speed > 0.5))
                    || o_obstructing_box
                    || step_blocked;
                if mutual && !urgent {
                    let yields = if c.speed <= 0.5 && o.speed <= 0.5 {
                        if gap < MIN_BUMPER_GAP && mutual_gap.is_some_and(|og| og >= MIN_BUMPER_GAP) {
                            true
                        } else if mutual_gap.is_some_and(|og| og < MIN_BUMPER_GAP) && gap >= MIN_BUMPER_GAP {
                            false
                        } else {
                            yields_to(c, o)
                        }
                    } else {
                        yields_to(c, o)
                    };
                    if !yields {
                        return;
                    }
                }
                if gap < best {
                    best = gap;
                }
            });
            self.cross_gap[i] = best;
            self.overlap_escape[i] = escaping_overlap && best > 0.0;
        }
        // People in the forward corridor (`personConflictGap`), and occupied crossings ahead.
        for i in 0..n {
            let c = &self.cars[i];
            let (x, z, yaw) = (self.x[i], self.z[i], self.yaw[i]);
            let (fx, fz) = (yaw.sin(), yaw.cos());
            let stopping = c.speed * c.speed / (2.0 * PERSON_DECEL) + c.speed * 0.35 + c.len / 2.0 + PERSON_STOP_MARGIN_M;
            let reach = stopping.clamp(PERSON_SCAN_MIN_M, PERSON_SCAN_MAX_M);
            let half = c.wid / 2.0 + PERSON_SIDE_MARGIN_M + PERSON_CAPSULE_R_M;
            let mut best = f64::INFINITY;
            // (people walk at grade: a car on a deck or in a tunnel meets none,
            // except when descending a ramp directly onto an at-grade street within reach.)
            let lane = &net.lanes[c.lane as usize];
            let entering_grade = !c.cornering()
                && c.next != NO_LINK
                && lane.length - c.arc <= reach
                && lane.links.get(c.next as usize).is_some_and(|l| net.lanes[l.to as usize].level == 0);
            let at_grade = self.level[i] == 0 || entering_grade;
            if at_grade && !walkers_x.is_empty() {
                let (x0, x1) = (x.min(x + fx * reach) - half, x.max(x + fx * reach) + half);
                let (z0, z1) = (z.min(z + fz * reach) - half, z.max(z + fz * reach) + half);
                walker_grid.query(x0, z0, x1, z1, |w| {
                    let w = w as usize;
                    let dx = walkers_x[w] - x;
                    let dz = walkers_z[w] - z;
                    let fwd = dx * fx + dz * fz;
                    let lat = (dx * fz - dz * fx).abs();
                    if fwd > 0.0 && fwd < reach && lat < half {
                        best = best.min(fwd - c.len / 2.0 - PERSON_CAPSULE_R_M);
                    }
                });
                // The pose check already covers the front and rear of the
                // body. Scan the stopping distance and room for one sample.
                let sweep = (c.speed * c.speed / (2.0 * PERSON_DECEL)
                    + PERSON_STOP_MARGIN_M + JUNCTION_SWEEP_STEP_M).min(reach);
                if let Some(pose) = curved_person_motion(net, c, sweep) {
                    let radius = sweep + c.len.hypot(c.wid) / 2.0 + PERSON_CAPSULE_R_M;
                    let mut gap = f64::INFINITY;
                    walker_grid.query(x - radius, z - radius, x + radius, z + radius, |w| {
                        let w = w as usize;
                        let point = [walkers_x[w], walkers_z[w]];
                        if (point[0] - x).powi(2) + (point[1] - z).powi(2) <= radius * radius {
                            gap = gap.min(person_sweep_gap(point, PERSON_CAPSULE_R_M, c, sweep.min(gap), &pose));
                        }
                    });
                    if gap.is_finite() {
                        // Physical braking distance brings the chassis to rest strictly
                        // before contact without instantaneous displacement clamping.
                        best = best.min(gap + PERSON_STOP_MARGIN_M);
                    }
                }
            }
            self.person_gap[i] = if best.is_finite() { best.max(0.0) } else { f64::INFINITY };
            // Occupied crosswalks the car's path crosses within the yield lookahead
            // (`occupiedCrossingHold`): covers straight approaches AND permissive turns
            // (both approaching and while sweeping toward an occupied exit crosswalk).
            let mut hold = f64::INFINITY;
            if !bands.is_empty() && at_grade {
                let check_seg = |a: P2, b: P2, travelled: f64, hold: &mut f64| -> f64 {
                    let seg_len = geom::hypot(b[0] - a[0], b[1] - a[1]);
                    if seg_len <= 1e-9 {
                        return 0.0;
                    }
                    for band in bands {
                        if geom::segments_cross(a, b, band.a, band.b) {
                            let (ax, az) = (band.b[0] - band.a[0], band.b[1] - band.a[1]);
                            let den = (b[0] - a[0]) * az - (b[1] - a[1]) * ax;
                            let t = if den.abs() > 1e-9 {
                                ((band.a[0] - a[0]) * az - (band.a[1] - a[1]) * ax) / den
                            } else {
                                0.0
                            };
                            let d = travelled + t.clamp(0.0, 1.0) * seg_len;
                            *hold = hold.min(d - 1.8 - c.len / 2.0);
                        }
                    }
                    seg_len
                };
                if c.cornering() {
                    if let Some(plan) = c.corner_plan(net) {
                        let mut prev = [x, z];
                        let mut travelled = 0.0;
                        let rem_arc = (plan.arc_len - c.corner_s).max(0.0);
                        let steps = ((rem_arc / 2.5).ceil() as usize).clamp(1, 8);
                        for s in 1..=steps {
                            let d = c.corner_s + rem_arc * (s as f64) / (steps as f64);
                            let (px, pz, _) = plan.pose_at(d);
                            travelled += check_seg(prev, [px, pz], travelled, &mut hold);
                            prev = [px, pz];
                        }
                        let exit_lane = &net.lanes[c.lane as usize];
                        let exit_end = (plan.exit_arc + 10.0).min(exit_lane.length);
                        if exit_end > plan.exit_arc + 0.1 {
                            let (ex, ez, ..) = geom::at_arc(&exit_lane.pts, &exit_lane.cum, exit_end);
                            check_seg(prev, [ex, ez], travelled, &mut hold);
                        }
                    }
                } else {
                    let lane = &net.lanes[c.lane as usize];
                    let look = 22.0 + c.len / 2.0;
                    let mut travelled = 0.0;
                    let (sx, sz, _, _, seg) = geom::at_arc(&lane.pts, &lane.cum, c.arc.clamp(0.0, lane.length));
                    let mut prev = [sx, sz];
                    for &p in lane.pts.iter().skip(seg + 1) {
                        travelled += check_seg(prev, p, travelled, &mut hold);
                        prev = p;
                        if travelled > look {
                            break;
                        }
                    }
                    if travelled <= look && c.next != NO_LINK {
                        if let Some(l) = lane.links.get(c.next as usize) {
                            if let Some(plan) = &l.plan {
                                let steps = ((plan.arc_len / 3.0).ceil() as usize).clamp(1, 6);
                                for s in 1..=steps {
                                    let (px, pz, _) = plan.pose_at(plan.arc_len * (s as f64) / (steps as f64));
                                    travelled += check_seg(prev, [px, pz], travelled, &mut hold);
                                    prev = [px, pz];
                                    if travelled > look {
                                        break;
                                    }
                                }
                            }
                            if travelled <= look {
                                let o = &net.lanes[l.to as usize];
                                let exit_start = l.plan.as_ref().map_or(0.0, |p| p.exit_arc);
                                let exit_end = (exit_start + 12.0).min(o.length);
                                let (ex, ez, ..) = geom::at_arc(&o.pts, &o.cum, exit_end);
                                check_seg(prev, [ex, ez], travelled, &mut hold);
                            }
                        }
                    }
                }
            }
            // Explicit `StreetContract` crosswalk yielding (`TurnArc::yields_to_crosswalks` /
            // `Lane::yields_to_crosswalks`): yield to any pedestrian occupying a referenced
            // `PedCrosswalkBand` even when no `Crowd` crossing `Band` was synthesized.
            if at_grade && !net.contract_crosswalks.is_empty() && !walkers_x.is_empty() {
                let cw_ids = self.active_yield_crosswalks(net, c);
                for &cw_id in cw_ids {
                    let Some(cw) = net.contract_crosswalk(cw_id) else { continue };
                    if cw.level_id != self.level[i] {
                        continue;
                    }
                    let [ca, cb] = cw.center_line;
                    let pad = cw.width_m * 0.5 + PERSON_CAPSULE_R_M + 0.8;
                    let mut x0 = ca[0].min(cb[0]) - pad;
                    let mut x1 = ca[0].max(cb[0]) + pad;
                    let mut z0 = ca[1].min(cb[1]) - pad;
                    let mut z1 = ca[1].max(cb[1]) + pad;
                    for &p in &cw.polygon_2d {
                        x0 = x0.min(p[0] - PERSON_CAPSULE_R_M);
                        x1 = x1.max(p[0] + PERSON_CAPSULE_R_M);
                        z0 = z0.min(p[1] - PERSON_CAPSULE_R_M);
                        z1 = z1.max(p[1] + PERSON_CAPSULE_R_M);
                    }
                    let mut occupied = false;
                    walker_grid.query(x0, z0, x1, z1, |w| {
                        if occupied {
                            return;
                        }
                        let pt = [walkers_x[w as usize], walkers_z[w as usize]];
                        let in_poly = cw.polygon_2d.len() >= 3 && point_in_polygon(pt, &cw.polygon_2d);
                        let near_line = dist_to_segment(pt, ca, cb) <= cw.width_m * 0.5 + PERSON_CAPSULE_R_M + 0.6;
                        if in_poly || near_line {
                            occupied = true;
                        }
                    });
                    if occupied {
                        let mid = [(ca[0] + cb[0]) * 0.5, (ca[1] + cb[1]) * 0.5];
                        let dist_mid = (geom::hypot(mid[0] - x, mid[1] - z) - cw.width_m * 0.5 - c.len * 0.5 - 1.2).max(0.0);
                        let d_hold = if !c.cornering() {
                            let lane = &net.lanes[c.lane as usize];
                            let pre_junc = (lane.length - c.arc - lane.hold_for(c.kind).max(1.5) - c.len * 0.5).max(0.0);
                            pre_junc.min(dist_mid)
                        } else {
                            dist_mid
                        };
                        hold = hold.min(d_hold);
                    }
                }
            }
            self.crossing_hold[i] = hold;
            self.pass_clear[i] = false;
            self.pass_clear_right[i] = false;
            self.shift_clear[i] = true;
            let cur_lane = &net.lanes[c.lane as usize];
            if !c.cornering() && (!cur_lane.split_pockets.is_empty() || cur_lane.zipper_merge.is_some()) {
                let target_lane = cur_lane
                    .zipper_merge
                    .map(|zm| zm.continuing_lane)
                    .or_else(|| cur_lane.split_pockets.first().map(|p| p.to_lane));
                if let Some(tl) = target_lane {
                    let b = &net.lanes[tl as usize];
                    let (_, lat) = geom::project_arc(&b.pts, &b.cum, [x, z]);
                    let lateral = lat.abs().max(cur_lane.width);
                    let (bx0, bz0, ..) = geom::at_arc(&b.pts, &b.cum, geom::project_arc(&b.pts, &b.cum, [x, z]).0);
                    let signed = (bx0 - x) * fz - (bz0 - z) * fx;
                    let side_sign = if signed >= 0.0 { 1.0 } else { -1.0 };
                    let (px, pz) = (fz * side_sign, -fx * side_sign);
                    let forward = geom::passing_distance(lateral).max(c.speed * 2.0) + c.len;
                    let rear = c.len;
                    let half = c.wid / 2.0 + PERSON_SIDE_MARGIN_M + PERSON_CAPSULE_R_M;
                    let corners = [
                        [x - fx * rear - px * half, z - fz * rear - pz * half],
                        [x - fx * rear + px * (lateral + half), z - fz * rear + pz * (lateral + half)],
                        [x + fx * forward - px * half, z + fz * forward - pz * half],
                        [x + fx * forward + px * (lateral + half), z + fz * forward + pz * (lateral + half)],
                    ];
                    let lo = [corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min), corners.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)];
                    let hi = [corners.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max), corners.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max)];
                    let mut safe = true;
                    walker_grid.query(lo[0], lo[1], hi[0], hi[1], |w| {
                        let rx = walkers_x[w as usize] - x;
                        let rz = walkers_z[w as usize] - z;
                        let fwd = rx * fx + rz * fz;
                        let toward = rx * px + rz * pz;
                        if (-rear..=forward).contains(&fwd) && (-half..=lateral + half).contains(&toward) {
                            safe = false;
                        }
                    });
                    self.shift_clear[i] = safe;
                }
            }
            let lane = &net.lanes[c.lane as usize];
            if (lane.passing.is_none() && lane.passing_right.is_none())
                || c.cornering() || c.speed <= STALL_SPEED_MS || !self.leader_gap[i].is_finite() || hold.is_finite()
            {
                continue;
            }
            let Some(gap) = net.following_time_gap_s else { continue };
            let p = Params::with_time_gap(gap);
            let forward = c.max_speed * (p.change_s + p.time_gap_s) + c.len;
            let rear = c.max_speed * p.time_gap_s + c.len;
            let half = c.wid / 2.0 + PERSON_SIDE_MARGIN_M + PERSON_CAPSULE_R_M;
            for (cand, is_right) in [(lane.passing, false), (lane.passing_right, true)] {
                let Some(pass) = cand else { continue };
                let b = &net.lanes[pass.to as usize];
                let lateral = (lane.pts[0][0] - b.pts[0][0]).hypot(lane.pts[0][1] - b.pts[0][1]);
                // Passing-side unit normal derived geometrically from the candidate target lane.
                let signed_lat = (b.pts[0][0] - lane.pts[0][0]) * fz - (b.pts[0][1] - lane.pts[0][1]) * fx;
                let side_sign = if signed_lat.abs() > 1e-6 {
                    signed_lat.signum()
                } else if is_right {
                    -net.driving_side.passing_side_sign()
                } else {
                    net.driving_side.passing_side_sign()
                };
                let (px, pz) = (fz * side_sign, -fx * side_sign);
                let corners = [
                    [x - fx * rear - px * half, z - fz * rear - pz * half],
                    [x - fx * rear + px * (lateral + half), z - fz * rear + pz * (lateral + half)],
                    [x + fx * forward - px * half, z + fz * forward - pz * half],
                    [x + fx * forward + px * (lateral + half), z + fz * forward + pz * (lateral + half)],
                ];
                let lo = [corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min), corners.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)];
                let hi = [corners.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max), corners.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max)];
                if self.pass_bounds.is_some_and(|[a, b]| lo[0] < a[0] || lo[1] < a[1] || hi[0] >= b[0] || hi[1] >= b[1]) {
                    continue;
                }
                let mut safe = true;
                walker_grid.query(lo[0], lo[1], hi[0], hi[1], |w| {
                    let rx = walkers_x[w as usize] - x;
                    let rz = walkers_z[w as usize] - z;
                    let fwd = rx * fx + rz * fz;
                    let toward_pass = rx * px + rz * pz;
                    if (-rear..=forward).contains(&fwd) && (-half..=lateral + half).contains(&toward_pass) {
                        safe = false;
                    }
                });
                if is_right {
                    self.pass_clear_right[i] = safe;
                } else {
                    self.pass_clear[i] = safe;
                }
            }
        }
    }

    pub(crate) fn set_pass_bounds(&mut self, bounds: Option<[[f64; 2]; 2]>) {
        self.pass_bounds = bounds;
    }

    pub fn sense_obstacle(&mut self, net: &Network, obstacle: TrafficObstacle) {
        self.sense_external(net, obstacle, false, None);
    }

    pub fn sense_person(&mut self, net: &Network, obstacle: TrafficObstacle) {
        self.sense_external(net, obstacle, true, None);
    }

    pub(crate) fn sense_traffic_observation(&mut self, net: &Network, observed: TrafficObservation) {
        if let Some(id) = observed.fleet_id && let Some(i) = self.cars.iter().position(|car| car.id == id) {
            let (sin, cos) = self.yaw[i].sin_cos();
            let [x, z] = observed.obstacle.pos;
            let ahead = (x - self.x[i]) * sin + (z - self.z[i]) * cos;
            // Keep the route target within half a body length in front of
            // the chassis, where the driver can steer back toward the lane.
            self.physical_advance.resize(self.cars.len(), f64::INFINITY);
            self.physical_advance[i] = self.physical_advance[i].min((ahead + self.cars[i].len / 2.0).max(0.0));
            self.pass_clear[i] = false;
            self.pass_clear_right[i] = false;
        }
        self.sense_external(net, observed.obstacle, false, Some(observed));
    }

    fn sense_external(&mut self, net: &Network, obstacle: TrafficObstacle, person: bool, observed: Option<TrafficObservation>) {
        self.external_obstacles.push(ExternalBody {
            obstacle,
            person,
            fleet_id: observed.and_then(|o| o.fleet_id),
            surface_y: observed.map_or(f64::NAN, |o| o.surface_y),
        });
        let [x, z] = obstacle.pos;
        for (i, c) in self.cars.iter().enumerate() {
            let same_surface = observed.map_or(self.level[i] == obstacle.level, |observation| {
                observation.fleet_id != Some(c.id) && net.shares_surface(self.surface(i), (obstacle.level, observation.surface_y))
            });
            if !same_surface {
                continue;
            }
            let distance = (self.x[i] - x).hypot(self.z[i] - z);
            let look = c.speed * c.speed / (2.0 * FOLLOW_DECEL) + cross_lookahead(c.speed);
            let reach = look + (c.len.hypot(c.wid) + obstacle.length.hypot(obstacle.width)) / 2.0;
            if distance > reach {
                continue;
            }
            if person && let Some(pose) = curved_person_motion(net, c, look) {
                let swept = person_sweep_gap([x, z], obstacle.length.max(obstacle.width) / 2.0, c, look, &pose);
                if swept.is_finite() {
                    self.person_gap[i] = self.person_gap[i].min(swept + PERSON_STOP_MARGIN_M);
                }
            }
            let mut gap = if !person && c.cornering() && c.corner_plan(net).is_some() {
                corner_sweep_gap(net, c, [obstacle.length, obstacle.width], &[(x, z, obstacle.yaw)], look)
            } else {
                cross_corridor_gap(self.x[i], self.z[i], self.yaw[i], c.len, c.wid, x, z, obstacle.yaw, obstacle.length, obstacle.width, look)
            };
            let lane = &net.lanes[c.lane as usize];
            // The rear quarter can swing into a chassis beside the tangent.
            // Test the same footprint poses the car will drive.
            let sweep = gap.unwrap_or(look);
            if !person && sweep > 0.0 && !c.cornering()
                && lane.bend_within(c.arc, sweep, c.len)
                && let Some(swept) = bend_gap(lane, c, [obstacle.length, obstacle.width], &[(x, z, obstacle.yaw)], sweep)
            {
                gap = Some(swept);
            }
            if let Some(gap) = gap {
                if person {
                    self.person_gap[i] = self.person_gap[i].min(gap);
                } else {
                    self.cross_gap[i] = self.cross_gap[i].min(gap);
                    if gap < self.external_gap[i] {
                        self.external_gap[i] = gap;
                        self.external_blocker[i] = Some(obstacle);
                    }
                }
            }
        }
    }

    /// True when no sensed external vehicle or person obstacle occupies candidate `target`
    /// lane within longitudinal station range `[s_start, s_end]` (plus safety clearances).
    fn target_lane_external_clear(
        &self,
        net: &Network,
        i: usize,
        target: LaneId,
        s_start: f64,
        s_end: f64,
    ) -> bool {
        if self.external_obstacles.is_empty() {
            return true;
        }
        let c = &self.cars[i];
        let to = &net.lanes[target as usize];
        for ext in &self.external_obstacles {
            if ext.fleet_id == Some(c.id) {
                continue;
            }
            let same_surface = if ext.surface_y.is_finite() {
                net.shares_surface(self.surface(i), (ext.obstacle.level, ext.surface_y))
            } else {
                self.level[i] == ext.obstacle.level
            };
            if !same_surface {
                continue;
            }
            let (obs_s, obs_lat) = geom::project_arc(&to.pts, &to.cum, ext.obstacle.pos);
            let (_, _, fx, fz, _) = geom::at_arc(&to.pts, &to.cum, obs_s.clamp(0.0, to.length));
            let (odx, odz) = ext.obstacle.yaw.sin_cos();
            let dot_f = (odx * fx + odz * fz).abs();
            let dot_l = (odx * fz - odz * fx).abs();
            let obs_half_long = 0.5 * (ext.obstacle.length * dot_f + ext.obstacle.width * dot_l);
            let obs_half_lat = 0.5 * (ext.obstacle.length * dot_l + ext.obstacle.width * dot_f);
            let lat_margin = if ext.person { PERSON_SIDE_MARGIN_M + PERSON_CAPSULE_R_M } else { 0.45 };
            if obs_lat.abs() < c.wid * 0.5 + obs_half_lat + lat_margin {
                let long_pad = c.len * 0.5 + obs_half_long + MIN_BUMPER_GAP;
                if obs_s + long_pad >= s_start && obs_s - long_pad <= s_end {
                    return false;
                }
            }
        }
        true
    }

    // ------------------------------------------------------------ claims

    fn slot(&self, node: NodeId) -> Option<usize> {
        self.claims.iter().position(|s| s.node == node && s.n > 0)
    }

    fn holds(&self, i: usize, node: NodeId) -> bool {
        self.cars[i].claim_node == node
    }

    fn release_claim(&mut self, i: usize) {
        let node = self.cars[i].claim_node;
        if node == NONE {
            return;
        }
        if let Some(s) = self.slot(node) {
            let slot = &mut self.claims[s];
            let mut k = 0;
            while k < slot.n as usize {
                if slot.car[k] == i as u32 {
                    slot.n -= 1;
                    slot.car[k] = slot.car[slot.n as usize];
                    slot.movement[k] = slot.movement[slot.n as usize];
                } else {
                    k += 1;
                }
            }
        }
        self.cars[i].claim_node = NONE;
    }

    /// May car `i` enter `node` on movement `m` now? Every holder's movement must be disjoint.
    fn box_compatible(&self, net: &Network, node: NodeId, m: usize, i: usize) -> bool {
        let Some(s) = self.slot(node) else { return true };
        let slot = &self.claims[s];
        if slot.n as usize >= slot.car.len() {
            return false;
        }
        (0..slot.n as usize).all(|k| slot.car[k] as usize == i || !net.movements_conflict(node, m, slot.movement[k] as usize))
    }

    fn swept_claims_clear(&mut self, net: &Network, node: NodeId, m: usize, i: usize) -> bool {
        let c = &self.cars[i];
        let proposed = MovementFootprint::new(node, m, c);
        let (_, link) = net.nodes[node as usize].movements[m];
        let approach = &net.lanes[c.lane as usize];
        let proposal = &approach.links[link as usize];
        let exit = &net.lanes[proposal.to as usize];
        let node_pos = net.nodes[node as usize].pos;
        let mut late = None;
        for slot in &self.claims {
            for k in 0..slot.n as usize {
                let j = slot.car[k] as usize;
                if i == j { continue; }
                let other = &self.cars[j];
                let holder = MovementFootprint::new(slot.node, slot.movement[k] as usize, other);
                let (from, ix) = net.nodes[slot.node as usize].movements[holder.movement];
                let holder_lane = &net.lanes[from as usize];
                let link = &holder_lane.links[ix as usize];
                // Check both topologically adjacent nodes and spatially nearby
                // split-junction nodes within `NEARBY_CLAIM_NODE_M`.
                let adjacent = node == slot.node
                    || approach.start_node == slot.node
                    || exit.end_node == slot.node
                    || holder_lane.start_node == node
                    || net.lanes[link.to as usize].end_node == node
                    || (approach.contract_junction_id.is_some()
                        && approach.contract_junction_id == holder_lane.contract_junction_id);
                if !adjacent {
                    let slot_pos = net.nodes[slot.node as usize].pos;
                    let dx = node_pos[0] - slot_pos[0];
                    let dz = node_pos[1] - slot_pos[1];
                    if dx * dx + dz * dz > NEARBY_CLAIM_NODE_M * NEARBY_CLAIM_NODE_M {
                        continue;
                    }
                }
                let proposed_late = late.get_or_insert_with(|| proposal.plan.as_ref()
                    .filter(|p| approach.length - c.arc < p.entry_setback - 1e-6)
                    .and_then(|_| net.plan_from_arc(c.lane, c.next as usize, c.arc)));
                let bodies = [proposed, holder];
                let replans = [proposed_late.as_ref(), other.corner_replan.as_deref()];
                let end = if replans.iter().any(Option::is_some) {
                    movement_conflict_end(net, bodies, replans)
                } else {
                    *self.sweep_conflicts.entry(bodies).or_insert_with(|| movement_conflict_end(net, bodies, [None, None]))
                };
                let Some(end) = end else { continue };
                let progress = if other.cornering() && other.corner_from == from {
                    other.corner_s
                } else if other.lane == link.to {
                    link.plan.as_ref().map_or(0.0, |p| p.arc_len + other.arc - p.exit_arc)
                } else {
                    0.0
                };
                if progress <= end { return false; }
            }
        }
        true
    }

    fn take_claim(&mut self, i: usize, node: NodeId, m: usize) {
        self.release_claim(i);
        let s = match self.slot(node) {
            Some(s) => s,
            None => match self.claims.iter().position(|s| s.n == 0) {
                Some(s) => {
                    self.claims[s].node = node;
                    s
                }
                None => {
                    self.claims.push(ClaimSlot { node, ..Default::default() });
                    self.claims.len() - 1
                }
            },
        };
        let slot = &mut self.claims[s];
        slot.car[slot.n as usize] = i as u32;
        slot.movement[slot.n as usize] = m as u32;
        slot.n += 1;
        self.cars[i].claim_node = node;
        self.cars[i].claim_move = m as u32;
        self.stats.claims_granted += 1;
    }

    /// Is a conflicting car holding the box this car is heading for? (`junctionAvailable` negated)
    fn box_busy(&self, net: &Network, node: NodeId, i: usize, m: Option<usize>) -> bool {
        let Some(s) = self.slot(node) else { return false };
        let slot = &self.claims[s];
        (0..slot.n as usize).any(|k| {
            slot.car[k] as usize != i && m.is_none_or(|m| net.movements_conflict(node, m, slot.movement[k] as usize))
        })
    }

    // ------------------------------------------------------------ act

    /// One fixed step of every car, in id order.
    pub fn act(&mut self, ctx: &StepCtx, dt: f64, rng: &mut Mulberry32, parity: u64) {
        self.record_stops(ctx.net, ctx.time);
        let n = self.cars.len();
        for i in 0..n {
            let mut step_dt = dt;
            if self.cars[i].far {
                // LOD: a far car is advanced on alternate steps with the time it skipped.
                self.cars[i].lod_debt += dt;
                if (i as u64 + parity) % SIM_TIER_FAR_EVERY as u64 != 0 {
                    continue;
                }
                step_dt = self.cars[i].lod_debt;
                self.cars[i].lod_debt = 0.0;
            } else {
                step_dt += self.cars[i].lod_debt;
                self.cars[i].lod_debt = 0.0;
            }
            if !ctx.net.lanes[self.cars[i].lane as usize].alive
                || (self.cars[i].cornering() && !ctx.net.lanes[self.cars[i].corner_from as usize].alive)
            {
                self.cars[i].corner_from = NONE;
                self.cars[i].corner_replan = None;
                self.respawn(ctx, i, rng);
                continue;
            }
            let prev_speed = self.cars[i].speed;
            self.warn_of_hazard(i, ctx.time);
            self.step_car(ctx, i, step_dt, rng);
            self.update_impatience_and_honk(ctx, i, prev_speed, step_dt);
            let c = &mut self.cars[i];
            c.gridlock_stall = if c.speed <= STALL_SPEED_MS { c.gridlock_stall + step_dt } else { 0.0 };
            c.cross_wait = if self.cross_gap[i].is_finite() && c.speed <= 0.5 { c.cross_wait + step_dt } else { 0.0 };
            self.write_pose(ctx.net, i);
        }
        self.relieve_gridlock(ctx, dt, rng);
    }

    /// The horn accompanies braking for an immediate collision hazard.
    /// A stopped queue and a person with ample yielding distance stay quiet.
    fn warn_of_hazard(&mut self, i: usize, time: f64) {
        let c = &mut self.cars[i];
        if c.speed <= STALL_SPEED_MS || time < c.horn_ready_at {
            return;
        }
        let closing = c.speed - self.leader_speed[i];
        let leader_clearance = self.leader_gap[i] - (c.len + self.leader_len[i]) / 2.0 - MIN_BUMPER_GAP;
        let car_hazard = (closing > STALL_SPEED_MS && leader_clearance <= closing * closing / (2.0 * FOLLOW_DECEL))
            || self.cross_gap[i] <= c.speed * c.speed / (2.0 * FOLLOW_DECEL);
        let person_hazard = self.person_gap[i] - PERSON_STOP_MARGIN_M <= c.speed * c.speed / (2.0 * DECEL);
        if car_hazard || person_hazard {
            // Hold the sound trigger across the render and snapshot cadences.
            c.horn_until = time + 0.25;
            c.horn_ready_at = time + 10.0;
            self.stats.hazard_horns += 1;
        }
    }

    /// Realistic driver honking:
    /// 1) Brief warning honk on sudden hard braking (`decel > 3.5 m/s^2`) for vehicle/obstacle cut-offs.
    /// 2) Blocked-impatience honk after `2.5-4.5 s` (varied deterministically by `car.id`) when
    ///    stopped/crawling behind an external obstacle (player/crashed car) or a stalled leader on an
    ///    open lane or green light — staying quiet at red lights, stop signs, normal moving queues,
    ///    and legal crosswalk pedestrians.
    fn update_impatience_and_honk(&mut self, ctx: &StepCtx, i: usize, prev_speed: f64, dt: f64) {
        if !(dt > 0.0) {
            return;
        }
        let net = ctx.net;
        let c = &self.cars[i];
        let lane = &net.lanes[c.lane as usize];
        let sig_red_or_yellow = matches!(
            lane.control,
            ControlKind::Signal { junction, axis, .. }
                if net.junctions[junction as usize].aspect_at(axis as usize, ctx.time) != GREEN
        );
        let stop_control = matches!(
            lane.control,
            ControlKind::Stop { enforced: true, .. }
                | ControlKind::MappedStop { .. }
                | ControlKind::Yield { .. }
        ) || matches!(
            lane.control,
            ControlKind::RailGate { crossing_id, .. } if net.rail_gate_closed(crossing_id, ctx.time)
        ) || matches!(
            lane.control,
            ControlKind::RampMeter { meter_id, .. }
                if net.ramp_meter_cycle(meter_id, ctx.time).is_some_and(|(_, g, _)| !g)
        );
        let ped_hold = self.person_gap[i].is_finite()
            || self.crossing_hold[i].is_finite()
            || self.crossbike_turn_conflict(net, i)
            || self.keep_clear_box_hold_arc(net, i).is_some();
        let legit_hold = sig_red_or_yellow || stop_control || ped_hold || c.yielding_to_siren || c.parked || lane.terminus;

        // 1. Cut-off sudden hard-braking warning horn (external vehicle/player or crossing/merging cut-in).
        let decel = (prev_speed - c.speed) / dt;
        let braking_dist = prev_speed * prev_speed / (2.0 * FOLLOW_DECEL);
        let cutoff_obstacle = self.external_gap[i] <= braking_dist + MIN_BUMPER_GAP
            || self.cross_gap[i] <= braking_dist + MIN_BUMPER_GAP;
        if prev_speed > 4.0
            && decel > CUTOFF_HARD_BRAKE_DECEL
            && cutoff_obstacle
            && !legit_hold
            && ctx.time >= c.horn_ready_at
        {
            let c = &mut self.cars[i];
            let dur = 0.35 + 0.20 * det_unit(c.id, c.horn_count.wrapping_add(11));
            let cd = 8.0 + 7.0 * det_unit(c.id, c.horn_count.wrapping_add(17));
            c.horn_until = ctx.time + dur;
            c.horn_ready_at = ctx.time + cd;
            c.horn_count = c.horn_count.wrapping_add(1);
            c.impatience_timer = 0.0;
            self.stats.hazard_horns += 1;
            return;
        }

        // 2. Blocked-impatience horn behind external obstacles or stalled open-lane leaders.
        // Allow crawling/creeping (`<= 1.5 m/s`, above `CROSS_CREEP_SPEED`) so a blocked car
        // creeping up behind an obstacle does not reset its impatience timer.
        if legit_hold || c.cornering() || c.speed > 1.5 {
            self.cars[i].impatience_timer = 0.0;
            return;
        }
        let remaining = lane.length - c.arc;
        let blocked_by_external = self.external_gap[i] <= FOLLOW_SETTLE_GAP + 6.0;
        let blocked_by_stalled_leader = if self.leader_gap[i].is_finite()
            && self.leader_gap[i] < remaining
            && self.leader_speed[i] <= STALL_SPEED_MS
            && self.leader_gap[i] - (c.len + self.leader_len[i]) * 0.5 <= FOLLOW_SETTLE_GAP + 2.5
        {
            let lj = self.leader_car[i] as usize;
            if lj < self.cars.len() && lj != i {
                let leader = &self.cars[lj];
                let leader_rem = lane.length - leader.arc;
                let leader_frontmost = !self.leader_gap[lj].is_finite() || self.leader_gap[lj] >= leader_rem;
                let leader_ped = self.person_gap[lj].is_finite() || self.crossing_hold[lj].is_finite();
                let leader_contacted = self.physical_advance.get(lj).is_some_and(|v| v.is_finite());
                !leader_ped
                    && (leader.parked
                        || leader.hazards
                        || self.external_gap[lj].is_finite()
                        || leader_contacted
                        || (leader_frontmost
                            && leader.gridlock_stall >= 4.0
                            && leader_rem > lane.hold_for(leader.kind) + 10.0))
            } else {
                false
            }
        } else {
            false
        };

        if blocked_by_external || blocked_by_stalled_leader {
            let c = &mut self.cars[i];
            c.impatience_timer += dt;
            let threshold = 2.5 + 2.0 * det_unit(c.id, 1);
            if c.impatience_timer >= threshold && ctx.time >= c.horn_ready_at {
                let dur = 0.35 + 0.25 * det_unit(c.id, c.horn_count.wrapping_add(2));
                let cd = 8.0 + 7.0 * det_unit(c.id, c.horn_count.wrapping_add(3));
                c.horn_until = ctx.time + dur;
                c.horn_ready_at = ctx.time + cd;
                c.horn_count = c.horn_count.wrapping_add(1);
                c.impatience_timer = 0.0;
                self.stats.hazard_horns += 1;
            }
        } else {
            self.cars[i].impatience_timer = 0.0;
        }
    }

    /// `relieveGridlock`: respawn the longest-stalled car the camera cannot see.
    fn relieve_gridlock(&mut self, ctx: &StepCtx, dt: f64, rng: &mut Mulberry32) {
        self.gridlock_cooldown = (self.gridlock_cooldown - dt).max(0.0);
        if self.gridlock_cooldown > 0.0 {
            return;
        }
        let mut stalled: Option<usize> = None;
        for i in 0..self.cars.len() {
            let c = &self.cars[i];
            if c.gridlock_stall < GRIDLOCK_RELIEF_S || (ctx.visible)(self.x[i], self.z[i]) {
                continue;
            }
            if stalled.is_none_or(|s| c.gridlock_stall > self.cars[s].gridlock_stall) {
                stalled = Some(i);
            }
        }
        if let Some(i) = stalled {
            self.gridlock_cooldown = GRIDLOCK_RELIEF_GAP_S;
            if self.respawn(ctx, i, rng) {
                self.cars[i].gridlock_stall = 0.0;
                self.stats.gridlock_respawns += 1;
            }
        }
    }

    /// `respawnCar`: a clear, fit slot on a random lane.
    pub fn respawn(&mut self, ctx: &StepCtx, i: usize, rng: &mut Mulberry32) -> bool {
        let live = ctx.homing_focus.is_some();
        if live && (ctx.visible)(self.x[i], self.z[i]) {
            return false;
        }
        let net = ctx.net;
        let landing = self.prepare_landing(net, i, live.then_some(ctx.seed_int));
        let mut scratch = std::mem::take(&mut self.respawn_scratch);
        scratch.clear();
        if let Some(f) = ctx.homing_focus {
            for t in net.tiles_near(f[0], f[1], LOCAL_RECYCLE_RADIUS) {
                scratch.extend_from_slice(&t.lanes);
            }
            scratch.sort_unstable();
            scratch.dedup();
        }
        let pool = scratch.len();
        let alive = if pool > 0 { pool } else { net.lanes.len() };
        // `respawnCar`'s draw pattern: up to 12 slots; the first one clear of a
        // 7 m same-lane gap decides (repaired RNG-free, refused if unfit).
        let mut placed = false;
        for _ in 0..12 {
            if alive == 0 {
                break;
            }
            let k = (rng.next_f64() * alive as f64) as usize;
            let cand = (if pool > 0 { scratch[k] as usize } else { k }) as LaneId;
            let lane = &net.lanes[cand as usize];
            if !lane.alive
                || lane.terminus
                || lane.role == geom::LaneRole::TwoWayLeftTurn
                || !lane.allows_vehicle(u16::from(landing.kind), landing.len, landing.wid)
                || (alive > 12 && is_dead_end_lane(net, cand, u16::from(landing.kind), landing.len, landing.wid))
            {
                continue;
            }
            let segs = lane.pts.len().saturating_sub(1).max(1);
            let path_index = (rng.next_f64() * segs as f64) as usize;
            let seg_len = {
                let l = lane.cum.get(path_index + 1).copied().unwrap_or(lane.length) - lane.cum[path_index];
                if l == 0.0 { 1.0 } else { l }
            };
            let arc = lane.cum[path_index] + rng.next_f64() * seg_len;
            let Some(arc) = (if live { landing.arc(lane, arc) } else { Some(arc) }) else { continue };
            let clear = !self.cars.iter().enumerate().any(|(j, o)| j != i && o.lane == cand && (o.arc - arc).abs() < 7.0);
            if !clear {
                continue;
            }
            let repaired = self.repair_landing(net, cand, arc, landing);
            let speed = 1.0 + rng.next_f64() * 2.0;
            if let Some(a) = repaired {
                if !landing.unfit(net, cand, a, speed) {
                    if !(ctx.landing_clear)(landing.body(lane, a)) {
                        continue;
                    }
                    if live {
                        let (x, z, _, _, _) = geom::at_arc(&lane.pts, &lane.cum, a);
                        if (ctx.visible)(x, z) {
                            continue;
                        }
                        self.replace(net, i, cand, a, speed, ctx.seed_int);
                    } else {
                        self.place(net, i, cand, a, speed);
                    }
                    self.stats.respawns += 1;
                    placed = true;
                    break;
                }
            }
        }
        self.respawn_scratch = scratch;
        placed
    }

    /// End one trip and start a different vehicle in a checked off-camera slot.
    pub fn replace(&mut self, net: &Network, i: usize, lane: LaneId, arc: f64, speed: f64, seed: u32) {
        let landing = self.prepare_landing(net, i, Some(seed));
        let c = &mut self.cars[i];
        c.id = self.next_id;
        (c.len, c.wid) = (landing.len, landing.wid);
        self.next_id += 1;
        c.pace = driver_pace(c.id, seed, DRIVER_PACE_MIN, DRIVER_PACE_SPAN);
        c.travelled = 0.0;
        c.cross_wait = 0.0;
        c.person_hold = 0.0;
        c.claim_yield = 0.0;
        c.braking = false;
        c.lod_debt = 0.0;
        self.place(net, i, lane, arc, speed);
    }

    /// Put car `i` on `lane` at `arc` (respawn / recycle): an atomic relocation.
    pub fn place(&mut self, net: &Network, i: usize, lane: LaneId, arc: f64, speed: f64) {
        self.release_claim(i);
        let c = &mut self.cars[i];
        c.lane = lane;
        c.arc = arc;
        c.speed = speed;
        c.max_speed = net.lanes[lane as usize].max_speed * c.pace;
        c.next = NO_LINK;
        c.corner_from = NONE;
        c.corner_link = NO_LINK;
        c.corner_s = 0.0;
        c.corner_replan = None;
        c.stop_released = false;
        c.stop_hold = 0.0;
        c.stop_arrival = None;
        c.terminal_timer = 0.0;
        c.gridlock_stall = 0.0;
        c.junction_wait = 0.0;
        c.claim_stall = 0.0;
        c.turn_side = 0;
        c.lateral_offset = 0.0;
        c.horn_until = 0.0;
        c.horn_ready_at = 0.0;
        c.horn_count = 0;
        c.impatience_timer = 0.0;
        c.blocked_timer = 0.0;
        c.pass_signal_at = None;
        c.bypass_signal_at = None;
        c.bypass_target = None;
        c.bypass_lat_target = 0.0;
        c.bypass_end_arc = 0.0;
        c.bypass_lane = NONE;
        c.bypass_stall_timer = 0.0;
        c.bypass_aborting = false;
        self.write_pose(net, i);
    }

    /// `chooseNextEdge`: a weighted legal, drivable, reachable exit.
    fn choose_next(&mut self, ctx: &StepCtx, i: usize, rng: &mut Mulberry32) -> u16 {
        let net = ctx.net;
        let c = &self.cars[i];
        let lane = &net.lanes[c.lane as usize];
        self.weights.clear();
        let mut any_legal = false;
        for (k, link) in lane.links.iter().enumerate() {
            if !net.lanes[link.to as usize].allows_vehicle(u16::from(c.kind), c.len, c.wid) || !net.link_reachable(c.lane, k, c.arc) {
                continue;
            }
            if link.legal {
                any_legal = true;
            }
            self.weights.push((k as u16, 0.0));
        }
        if self.weights.is_empty() {
            return NO_LINK;
        }
        // A strict arrow with no legal exit holds at the line.
        if !any_legal && lane.role != geom::LaneRole::Through {
            return NO_LINK;
        }
        let a = lane.pts[lane.pts.len().saturating_sub(2)];
        let end = lane.pts[lane.pts.len() - 1];
        let homing = ctx.homing_focus.and_then(|f| {
            let d = geom::hypot(end[0] - f[0], end[1] - f[1]);
            (d > LOCAL_LIFE_RADIUS).then(|| {
                let ramp = js_clamp((d - LOCAL_LIFE_RADIUS) / (LOCAL_RECYCLE_RADIUS - LOCAL_LIFE_RADIUS).max(1.0), 0.0, 1.0);
                (ramp * HOMING_MAX_GAIN, (f[0] - end[0]) / d, (f[1] - end[1]) / d)
            })
        });
        let any_open = self.weights.iter().any(|&(k, _)| {
            let link = &lane.links[k as usize];
            (!any_legal || link.legal) && !net.lanes[link.to as usize].terminus
        });
        let any_continuing = self.weights.iter().any(|&(k, _)| {
            let link = &lane.links[k as usize];
            (!any_legal || link.legal) && !is_dead_end_lane(net, link.to, u16::from(c.kind), c.len, c.wid)
        });
        let match_intent = c.intended_movement.filter(|&want| {
            self.weights.iter().any(|&(k, _)| {
                let link = &lane.links[k as usize];
                let to = &net.lanes[link.to as usize];
                link.movement == want && (!any_legal || link.legal) && (!any_open || !to.terminus)
            })
        });
        let mut total = 0.0;
        for w in self.weights.iter_mut() {
            let link = &lane.links[w.0 as usize];
            let to = &net.lanes[link.to as usize];
            let mut weight = if any_legal {
                if link.legal { lane.role.route_weight(link.movement) } else { 0.0 }
            } else {
                lane.role.route_weight(link.movement)
            };
            if let Some(want) = match_intent {
                if link.movement != want {
                    weight = 0.0;
                }
            }
            let ns = to.pts[0];
            if geom::hypot(ns[0] - a[0], ns[1] - a[1]) < 0.5 {
                weight *= 0.15;
            }
            if let Some((gain, fx, fz)) = homing {
                let o = to.pts[0];
                let p = to.pts[1.min(to.pts.len() - 1)];
                let (dx, dz) = (p[0] - o[0], p[1] - o[1]);
                let len = geom::hypot(dx, dz);
                let len = if len == 0.0 { 1.0 } else { len };
                let toward = (dx * fx + dz * fz) / len;
                if toward > 0.0 {
                    weight *= 1.0 + gain * toward;
                }
            }
            if any_open && to.terminus {
                weight = 0.0;
            }
            if match_intent.is_none() && any_continuing && is_dead_end_lane(net, link.to, u16::from(c.kind), c.len, c.wid) {
                weight = 0.0;
            }
            w.1 = weight;
            total += weight;
        }
        let mut pick = rng.next_f64() * total;
        for &(k, w) in &self.weights {
            pick -= w;
            if w > 0.0 && pick <= 0.0 {
                return k;
            }
        }
        self.weights.iter().rev().find(|w| w.1 > 0.0).map(|w| w.0).unwrap_or(self.weights[self.weights.len() - 1].0)
    }

    fn pass_window(&self, net: &Network, i: usize) -> Option<(LaneId, f64, Params)> {
        let c = &self.cars[i];
        if (!self.pass_clear[i] && !self.pass_clear_right[i]) || c.next != NO_LINK || c.claim_node != NONE
            || self.cross_gap[i].is_finite() || self.person_gap[i].is_finite()
        {
            return None;
        }
        let lane = &net.lanes[c.lane as usize];
        if lane.in_no_lane_change_zone(c.arc) {
            return None;
        }
        let p = Params::with_time_gap(net.following_time_gap_s?);
        let lead_speed = self.leader_speed[i];
        let gap = self.leader_gap[i] - (c.len + self.leader_len[i]) / 2.0;
        if lead_speed <= STALL_SPEED_MS || lead_speed >= c.max_speed || c.speed <= STALL_SPEED_MS {
            return None;
        }
        let current = idm_accel(&p, c.speed, c.max_speed, Some((gap, c.speed - lead_speed)));
        let (x, z, ..) = geom::at_arc(&lane.pts, &lane.cum, c.arc);
        let buffer = c.len / 2.0 + MIN_BUMPER_GAP;
        let braking = c.speed * c.speed / (2.0 * APPROACH_COMFORT_DECEL);
        let mut best: Option<(f64, LaneId, f64)> = None;
        for (cand, clear) in [
            (lane.passing, self.pass_clear[i]),
            (lane.passing_right, self.pass_clear_right[i]),
        ] {
            if !clear {
                continue;
            }
            let Some(pass) = cand else { continue };
            let to = &net.lanes[pass.to as usize];
            if !to.alive
                || to.role == geom::LaneRole::TwoWayLeftTurn
                || !to.allows_vehicle(u16::from(c.kind), c.len, c.wid)
                || to.width < c.wid
                || lane.width < c.wid
                || !to.links.iter().any(|l| l.legal && l.drivable && l.movement == Movement::Through)
            {
                continue;
            }
            let lateral = (lane.pts[0][0] - to.pts[0][0]).hypot(lane.pts[0][1] - to.pts[0][1]);
            let distance = (c.speed * p.change_s).max(geom::passing_distance(lateral));
            let duration = distance / c.speed;
            let end = c.arc + distance;
            let junction = to.hold_for(c.kind).max(TURN_SIGNAL_DIST);
            if c.arc - buffer < pass.span[0] || end + buffer > pass.span[1]
                || lane.overlaps_no_lane_change_zone(c.arc, end)
                || to.length - end < junction + braking + buffer
            {
                continue;
            }
            let closure = (c.speed - lead_speed).max(0.0) * duration;
            if gap < MIN_BUMPER_GAP + closure
                || gap > FOLLOW_SETTLE_GAP + c.speed * p.time_gap_s + closure
            {
                continue;
            }
            let to_s = geom::project_arc(&to.pts, &to.cum, [x, z]).0;
            if !self.target_lane_external_clear(net, i, pass.to, to_s - c.speed * p.time_gap_s, end + c.len) {
                continue;
            }
            let desired = c.max_speed.min(to.max_speed * c.pace);
            let mut ahead = None;
            let mut blocked = false;
            for (j, other) in self.cars.iter().enumerate() {
                if j == i || other.lane != pass.to && !(other.passing() && other.corner_from == pass.to) {
                    continue;
                }
                let delta = other.arc - c.arc;
                let half = (c.len + other.len) / 2.0;
                if delta >= 0.0 {
                    let gap = delta - half;
                    if gap < p.min_gap_m + c.speed * p.time_gap_s + (desired - other.speed).max(0.0) * duration {
                        blocked = true;
                        break;
                    }
                    if ahead.is_none_or(|(g, _)| gap < g) {
                        ahead = Some((gap, c.speed - other.speed));
                    }
                } else {
                    let gap = -delta - half;
                    let closing = other.speed - c.speed;
                    if gap < p.min_gap_m + other.speed * p.time_gap_s + closing.max(0.0) * duration
                        || idm_accel(&p, other.speed, other.max_speed, Some((gap, closing))) < -p.safe_decel
                    {
                        blocked = true;
                        break;
                    }
                }
            }
            if blocked {
                continue;
            }
            let gain = idm_accel(&p, c.speed, desired, ahead) - current;
            if gain > p.change_threshold && best.is_none_or(|(g, _, _)| gain > g) {
                best = Some((gain, pass.to, end));
            }
        }
        best.map(|(_, target, end)| (target, end, p))
    }

    fn try_pass(&mut self, ctx: &StepCtx, i: usize) -> bool {
        let Some((target, end, p)) = self.pass_window(ctx.net, i) else {
            if self.cars[i].pass_signal_at.take().is_some() {
                self.cars[i].turn_side = 0;
            }
            return false;
        };
        let source = &ctx.net.lanes[self.cars[i].lane as usize];
        let dest = &ctx.net.lanes[target as usize];
        let (x, z, dx, dz, _) = geom::at_arc(&source.pts, &source.cum, self.cars[i].arc);
        let (tx, tz, _, _, _) = geom::at_arc(&dest.pts, &dest.cum, end);
        let lateral_step = (tx - x) * dz - (tz - z) * dx;
        let pass_turn_side = if lateral_step.abs() > 1e-6 {
            if lateral_step > 0.0 { 1 } else { -1 }
        } else if ctx.net.driving_side.passing_side_sign() > 0.0 {
            1
        } else {
            -1
        };
        let c = &mut self.cars[i];
        let since = *c.pass_signal_at.get_or_insert(ctx.time);
        c.turn_side = pass_turn_side;
        if ctx.time - since < p.change_s / 3.0 {
            return false;
        }
        let Some(plan) = geom::passing_plan([x, z], [tx, tz], [dx, dz], source.length - c.arc, end) else {
            c.pass_signal_at = None;
            c.turn_side = 0;
            return false;
        };
        c.corner_from = c.lane;
        c.corner_link = NO_LINK;
        c.corner_s = 0.0;
        c.arc = end - plan.arc_len;
        c.lane = target;
        c.corner_replan = Some(Box::new(plan));
        c.max_speed = c.max_speed.min(dest.max_speed * c.pace);
        c.pass_signal_at = None;
        self.stats.passes_started += 1;
        true
    }

    /// Check whether a lane-change target lane `target` has a safe longitudinal gap around
    /// projected station `to_s` for car `i` shifting with speed `c.speed` over `duration`.
    fn target_lane_gap_clear(
        &self,
        net: &Network,
        i: usize,
        target: LaneId,
        to_s: f64,
        duration: f64,
        rear_scale: f64,
    ) -> bool {
        let c = &self.cars[i];
        let p = Params::with_time_gap(net.following_time_gap_s.unwrap_or(2.0));
        for (j, other) in self.cars.iter().enumerate() {
            if j == i {
                continue;
            }
            let on_target = other.lane == target || (other.passing() && other.corner_from == target);
            if !on_target {
                continue;
            }
            let other_s = if other.lane == target {
                other.arc
            } else {
                let tl = &net.lanes[target as usize];
                geom::project_arc(&tl.pts, &tl.cum, [self.x[j], self.z[j]]).0
            };
            let delta = other_s - to_s;
            let half = (c.len + other.len) * 0.5;
            if delta >= 0.0 {
                let gap = delta - half;
                let need = MIN_BUMPER_GAP + c.speed * (p.time_gap_s * 0.4) + (c.speed - other.speed).max(0.0) * duration;
                if gap < need {
                    return false;
                }
            } else {
                let gap = -delta - half;
                let closing = other.speed - c.speed;
                let need = (MIN_BUMPER_GAP + other.speed * (p.time_gap_s * 0.35) + closing.max(0.0) * duration) * rear_scale;
                if gap < need || idm_accel(&p, other.speed, other.max_speed, Some((gap, closing))) < -DECEL * 0.9 {
                    return false;
                }
            }
        }
        true
    }

    /// 1->2 lane split / turn-only pocket pre-selection upstream of the solid channelizing line.
    /// Returns `(shifted_now, optional_mandatory_hold_arc)`.
    fn try_split_pocket(&mut self, ctx: &StepCtx, i: usize) -> (bool, Option<f64>) {
        let net = ctx.net;
        let lane_id = self.cars[i].lane;
        let lane = &net.lanes[lane_id as usize];
        if lane.split_pockets.is_empty()
            || self.cars[i].claim_node != NONE
            || lane.in_no_lane_change_zone(self.cars[i].arc)
        {
            return (false, None);
        }
        let c = &self.cars[i];
        let mut chosen = None;
        for &pocket in &lane.split_pockets {
            if c.arc < pocket.preselect_start_s - TURN_SIGNAL_DIST || c.arc >= pocket.solid_line_s {
                continue;
            }
            let to = &net.lanes[pocket.to_lane as usize];
            if !to.alive || !to.allows_vehicle(u16::from(c.kind), c.len, c.wid) {
                continue;
            }
            let (wants, mandatory) = match c.intended_movement {
                Some(want) => {
                    let ok = pocket.target_role.allows(want)
                        && (pocket.target_role.is_turn_only()
                            || !lane.role.allows(want)
                            || (pocket.target_role == geom::LaneRole::ThroughOnly && want == Movement::Through));
                    (ok, true)
                }
                None => {
                    if pocket.target_role == geom::LaneRole::BusOnly && u16::from(c.kind) == crate::output::KIND_BUS {
                        (true, false)
                    } else if pocket.target_role.is_turn_only()
                        && to.links.iter().any(|l| l.legal && l.drivable)
                    {
                        let h = c.id.wrapping_mul(2_654_435_761) ^ ctx.seed_int ^ pocket.to_lane;
                        ((h % 100) < 28, false)
                    } else {
                        (false, false)
                    }
                }
            };
            if wants {
                chosen = Some((pocket, mandatory));
                break;
            }
        }
        let Some((pocket, mandatory)) = chosen else {
            return (false, None);
        };
        let to = &net.lanes[pocket.to_lane as usize];
        let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, c.arc);
        let (to_s, to_lat) = geom::project_arc(&to.pts, &to.cum, [x, z]);
        let (tx0, tz0, ..) = geom::at_arc(&to.pts, &to.cum, to_s);
        let lat_step = (tx0 - x) * dz - (tz0 - z) * dx;
        let turn_side: i8 = if lat_step >= 0.0 { 1 } else { -1 };
        self.cars[i].turn_side = turn_side;
        if self.cars[i].arc < pocket.preselect_start_s {
            return (false, None);
        }
        let lateral = to_lat.abs().max(0.5);
        let min_dist = geom::passing_distance(lateral);
        let avail = (pocket.solid_line_s - self.cars[i].arc).max(0.0);
        let hold_arc = (pocket.solid_line_s - min_dist - 0.5).max(pocket.preselect_start_s);
        if !self.shift_clear[i] {
            return (false, mandatory.then_some(hold_arc));
        }
        let shift_dist = (self.cars[i].speed * 1.5).max(min_dist).min(avail.max(min_dist));
        if lane.overlaps_no_lane_change_zone(self.cars[i].arc, self.cars[i].arc + shift_dist) {
            return (false, mandatory.then_some(hold_arc));
        }
        let to_end = to_s + shift_dist;
        let min_clear_end = to.hold_for(self.cars[i].kind).min(to.length * 0.35);
        if to_end > to.length - min_clear_end - 0.5 {
            return (false, mandatory.then_some(hold_arc));
        }
        let duration = shift_dist / self.cars[i].speed.max(2.0);
        if !self.target_lane_gap_clear(net, i, pocket.to_lane, to_s, duration, 1.0)
            || !self.target_lane_external_clear(net, i, pocket.to_lane, to_s - self.cars[i].len, to_end + self.cars[i].len)
        {
            return (false, mandatory.then_some(hold_arc));
        }
        let (tx, tz, ..) = geom::at_arc(&to.pts, &to.cum, to_end);
        let Some(plan) = geom::passing_plan([x, z], [tx, tz], [dx, dz], lane.length - self.cars[i].arc, to_end) else {
            return (false, mandatory.then_some(hold_arc));
        };
        let c = &mut self.cars[i];
        c.corner_from = c.lane;
        c.corner_link = NO_LINK;
        c.corner_s = 0.0;
        c.arc = to_end - plan.arc_len;
        c.lane = pocket.to_lane;
        c.next = NO_LINK;
        c.corner_replan = Some(Box::new(plan));
        c.max_speed = c.max_speed.min(to.max_speed * c.pace);
        c.pass_signal_at = None;
        self.stats.pocket_entries += 1;
        (true, None)
    }

    /// 2->1 lane-drop zipper merge with gap acceptance and hard taper-end hold.
    /// Returns `(merged_now, optional_taper_end_hold_arc)`.
    fn try_zipper_merge(&mut self, ctx: &StepCtx, i: usize) -> (bool, Option<f64>) {
        let net = ctx.net;
        let lane_id = self.cars[i].lane;
        let lane = &net.lanes[lane_id as usize];
        let Some(zm) = lane.zipper_merge else { return (false, None) };
        let c = &self.cars[i];
        let base_hold = (zm.merge_end_s - c.len * 0.5 - MIN_BUMPER_GAP).max(zm.merge_start_s);
        let cont = &net.lanes[zm.continuing_lane as usize];
        if !cont.alive || !cont.allows_vehicle(u16::from(c.kind), c.len, c.wid) {
            return (false, Some(base_hold));
        }
        let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, c.arc);
        let (cont_s, cont_lat) = geom::project_arc(&cont.pts, &cont.cum, [x, z]);
        let lateral = cont_lat.abs().max(0.5);
        let min_dist = geom::passing_distance(lateral);
        let taper_hold = base_hold
            .min(cont.length - min_dist - 1.5)
            .max(zm.merge_start_s);
        let (cx0, cz0, ..) = geom::at_arc(&cont.pts, &cont.cum, cont_s);
        let lat_step = (cx0 - x) * dz - (cz0 - z) * dx;
        let merge_side: i8 = if lat_step >= 0.0 { 1 } else { -1 };
        if c.arc >= zm.merge_start_s - TURN_SIGNAL_DIST {
            self.cars[i].turn_side = merge_side;
        }
        if self.cars[i].arc < zm.merge_start_s
            || !self.shift_clear[i]
            || self.cars[i].claim_node != NONE
            || lane.in_no_lane_change_zone(self.cars[i].arc)
        {
            return (false, Some(taper_hold));
        }
        let remaining_taper = (zm.merge_end_s - self.cars[i].arc).max(0.0);
        let shift_dist = (self.cars[i].speed * 1.4).max(min_dist).min(remaining_taper.max(min_dist));
        let cont_end = (cont_s + shift_dist).min(cont.length - 1.0);
        if cont_end <= cont_s + 1.0 {
            return (false, Some(taper_hold));
        }
        // Keep dropping-lane leaders ahead clear of the lateral swing.
        let lead_clear = !self.leader_gap[i].is_finite()
            || self.leader_gap[i] >= (self.cars[i].len + self.leader_len[i]) * 0.5 + MIN_BUMPER_GAP + 1.5;
        if !lead_clear {
            return (false, Some(taper_hold));
        }
        let rear_scale = match zm.priority {
            crate::contract::MergePriority::ZipperAlternate => 0.85,
            crate::contract::MergePriority::LeftYields => if merge_side < 0 { 1.35 } else { 0.85 },
            crate::contract::MergePriority::RightYields => if merge_side > 0 { 1.35 } else { 0.85 },
        };
        let duration = shift_dist / self.cars[i].speed.max(2.0);
        if !self.target_lane_gap_clear(net, i, zm.continuing_lane, cont_s, duration, rear_scale)
            || !self.target_lane_external_clear(net, i, zm.continuing_lane, cont_s - self.cars[i].len, cont_end + self.cars[i].len)
        {
            return (false, Some(taper_hold));
        }
        let (tx, tz, ..) = geom::at_arc(&cont.pts, &cont.cum, cont_end);
        let Some(plan) = geom::passing_plan([x, z], [tx, tz], [dx, dz], lane.length - self.cars[i].arc, cont_end) else {
            return (false, Some(taper_hold));
        };
        let c = &mut self.cars[i];
        c.corner_from = c.lane;
        c.corner_link = NO_LINK;
        c.corner_s = 0.0;
        c.arc = cont_end - plan.arc_len;
        c.lane = zm.continuing_lane;
        c.next = NO_LINK;
        c.corner_replan = Some(Box::new(plan));
        c.max_speed = c.max_speed.min(cont.max_speed * c.pace);
        c.pass_signal_at = None;
        self.stats.merges_completed += 1;
        (true, None)
    }

    /// Zipper-alternation courtesy gap on a continuing lane for a single merging vehicle
    /// directly ahead in an incoming 2->1 lane drop.
    fn zipper_yield_gap(&self, net: &Network, i: usize) -> f64 {
        let c = &self.cars[i];
        let lane = &net.lanes[c.lane as usize];
        if lane.incoming_merges.is_empty() {
            return f64::INFINITY;
        }
        let look = cross_lookahead(c.speed).max(26.0) + c.len;
        let mut best_gap = f64::INFINITY;
        for &drop_id in &lane.incoming_merges {
            let drop_lane = &net.lanes[drop_id as usize];
            let Some(zm) = drop_lane.zipper_merge else { continue };
            let should_yield = match zm.priority {
                crate::contract::MergePriority::ZipperAlternate => true,
                crate::contract::MergePriority::LeftYields => {
                    // Yield only if continuing lane is on the left (dropping lane on the right, lat < 0).
                    let (_, lat) = geom::project_arc(&lane.pts, &lane.cum, drop_lane.pts[0]);
                    lat < 0.0
                }
                crate::contract::MergePriority::RightYields => {
                    // Yield only if continuing lane is on the right (dropping lane on the left, lat > 0).
                    let (_, lat) = geom::project_arc(&lane.pts, &lane.cum, drop_lane.pts[0]);
                    lat > 0.0
                }
            };
            if !should_yield {
                continue;
            }
            for (j, other) in self.cars.iter().enumerate() {
                if j == i || other.lane != drop_id || other.cornering() {
                    continue;
                }
                if other.arc < zm.merge_start_s - 2.0 || other.arc > zm.merge_end_s + 1.0 {
                    continue;
                }
                let (other_s, _) = geom::project_arc(&lane.pts, &lane.cum, [self.x[j], self.z[j]]);
                let ahead = other_s - c.arc;
                if ahead <= 0.0 || ahead > look {
                    continue;
                }
                // True 1-for-1 alternation: yield only if no continuing car is already between us and the merger.
                let another_cont_ahead = self.cars.iter().enumerate().any(|(k, cont_car)| {
                    k != i && cont_car.lane == c.lane && !cont_car.cornering()
                        && cont_car.arc > c.arc && cont_car.arc < other_s
                });
                if !another_cont_ahead {
                    let gap = ahead - (c.len + other.len) * 0.5;
                    best_gap = best_gap.min(gap);
                }
            }
        }
        best_gap
    }

    /// Tick the claim-expiry timer whenever a car holding a junction claim is
    /// stalled (called on both lane approaches and mid-corner so a car stopped
    /// mid-turn cannot freeze an intersection indefinitely).
    fn tick_claim_stall(&mut self, i: usize, dt: f64) {
        self.cars[i].claim_yield = (self.cars[i].claim_yield - dt).max(0.0);
        if self.cars[i].speed <= STALL_SPEED_MS && self.cars[i].claim_node != NONE {
            self.cars[i].claim_stall += dt;
            if self.cars[i].claim_stall >= CLAIM_STALL_S {
                self.release_claim(i);
                self.cars[i].claim_yield = CLAIM_YIELD_S;
                self.cars[i].claim_stall = 0.0;
                self.stats.claims_expired += 1;
            }
        } else {
            self.cars[i].claim_stall = 0.0;
        }
    }

    /// Signed carriageway lateral bounds `(max_left, max_right)` available for
    /// car `i`'s center on `lane` at `c.arc` while keeping the entire body inside
    /// contiguous paved carriageway asphalt (same-segment lanes and verified paved
    /// shoulder connected to `lane` within 0.25 m — never bridging raised medians).
    fn carriageway_lateral_bounds(&self, net: &Network, i: usize) -> (f64, f64) {
        const CONTIGUOUS_GAP_M: f64 = 0.25;
        let c = &self.cars[i];
        let lane = &net.lanes[c.lane as usize];
        let (px, pz, fx, fz, _) = geom::at_arc(&lane.pts, &lane.cum, c.arc.clamp(0.0, lane.length));
        let mut intervals: Vec<(f64, f64)> = Vec::with_capacity(8);
        intervals.push((-lane.width * 0.5, lane.width * 0.5));
        if let Some(sh) = lane.shoulder {
            if sh.curb_side < 0 {
                intervals.push((sh.offset_m - sh.width_m * 0.5, sh.offset_m + sh.width_m * 0.5));
            } else if sh.curb_side > 0 {
                intervals.push((-(sh.offset_m + sh.width_m * 0.5), -(sh.offset_m - sh.width_m * 0.5)));
            }
        }
        let mut check_lane = |other_id: LaneId| {
            if other_id == c.lane {
                return;
            }
            let other = &net.lanes[other_id as usize];
            if !other.alive || other.segment != lane.segment || other.level != lane.level {
                return;
            }
            let (os, _) = geom::project_arc(&other.pts, &other.cum, [px, pz]);
            let (ox, oz, ..) = geom::at_arc(&other.pts, &other.cum, os);
            let along = ((ox - px) * fx + (oz - pz) * fz).abs();
            if along > other.width + 2.0 {
                return;
            }
            let lat = (ox - px) * fz - (oz - pz) * fx;
            if lat.abs() <= 14.0 {
                intervals.push((lat - other.width * 0.5, lat + other.width * 0.5));
            }
        };
        for &node_id in &[lane.start_node, lane.end_node] {
            if let Some(node) = net.nodes.get(node_id as usize) {
                for &id in &node.incoming {
                    check_lane(id);
                }
                for &id in &node.outgoing {
                    check_lane(id);
                }
            }
        }
        let scan_radius = (lane.length + 40.0).min(360.0);
        if !net.tiles.is_empty() {
            for tile in net.tiles_near(px, pz, scan_radius) {
                for &id in &tile.lanes {
                    check_lane(id);
                }
            }
        } else if net.lanes.len() <= 64 {
            for id in 0..net.lanes.len() as LaneId {
                check_lane(id);
            }
        }
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(intervals.len());
        for (lo, hi) in intervals {
            if let Some(last) = merged.last_mut() && lo <= last.1 + CONTIGUOUS_GAP_M {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        let (comp_lo, comp_hi) = merged
            .into_iter()
            .find(|&(lo, hi)| lo <= 0.0 && hi >= 0.0)
            .unwrap_or((-lane.width * 0.5, lane.width * 0.5));
        let max_left = comp_hi.max(lane.width * 0.5);
        let max_right = (-comp_lo).max(lane.width * 0.5);
        let margin = c.wid * 0.5 + 0.15;
        ((max_left - margin).max(0.0), (max_right - margin).max(0.0))
    }

    /// True when the single-lane lateral bypass corridor at signed offset `target_lat`
    /// is clear of oncoming/adjacent fleet cars and other external obstacles.
    fn lateral_bypass_corridor_clear(
        &self,
        net: &Network,
        i: usize,
        target_lat: f64,
        obs_s: f64,
        obs_half_long: f64,
        blocker_pos: Option<[f64; 2]>,
    ) -> bool {
        let c = &self.cars[i];
        let lane = &net.lanes[c.lane as usize];
        let (px, pz, fx, fz, _) = geom::at_arc(&lane.pts, &lane.cum, c.arc.clamp(0.0, lane.length));
        let (lx, lz) = (fz, -fx);
        for (j, o) in self.cars.iter().enumerate() {
            if j == i || !net.shares_surface(self.surface(i), self.surface(j)) {
                continue;
            }
            let ol = &net.lanes[o.lane as usize];
            if o.lane == c.lane {
                // Skip cars behind us or the stationary blocker we are passing around laterally.
                if o.arc <= c.arc {
                    continue;
                }
                let lat_diff = (o.lateral_offset - target_lat).abs();
                if lat_diff < (c.wid + o.wid) * 0.5 + 0.35
                    && o.arc - o.len * 0.5 <= obs_s + obs_half_long + c.len + 4.0
                {
                    return false;
                }
                continue;
            }
            if ol.segment != lane.segment {
                continue;
            }
            let dx = self.x[j] - px;
            let dz = self.z[j] - pz;
            let fwd = dx * fx + dz * fz;
            let lat = dx * lx + dz * lz;
            let sight = (o.speed * 4.0).max(BYPASS_ONCOMING_CLEAR_M);
            if fwd >= -(c.len + o.len) && fwd <= sight
                && (lat - target_lat).abs() < (c.wid + o.wid) * 0.5 + 0.55
            {
                return false;
            }
        }
        let pass_end = obs_s + obs_half_long + c.len + 4.0;
        for ext in &self.external_obstacles {
            if ext.fleet_id == Some(c.id) {
                continue;
            }
            if let Some(bp) = blocker_pos
                && (ext.obstacle.pos[0] - bp[0]).hypot(ext.obstacle.pos[1] - bp[1]) < 0.25
            {
                continue;
            }
            let same_surface = if ext.surface_y.is_finite() {
                net.shares_surface(self.surface(i), (ext.obstacle.level, ext.surface_y))
            } else {
                self.level[i] == ext.obstacle.level
            };
            if !same_surface {
                continue;
            }
            let dx = ext.obstacle.pos[0] - px;
            let dz = ext.obstacle.pos[1] - pz;
            let fwd = dx * fx + dz * fz;
            let lat = dx * lx + dz * lz;
            let (odx, odz) = ext.obstacle.yaw.sin_cos();
            let dot_f = (odx * fx + odz * fz).abs();
            let dot_l = (odx * fz - odz * fx).abs();
            let half_long = 0.5 * (ext.obstacle.length * dot_f + ext.obstacle.width * dot_l);
            let half_lat = 0.5 * (ext.obstacle.length * dot_l + ext.obstacle.width * dot_f);
            let lat_margin = if ext.person { PERSON_SIDE_MARGIN_M + PERSON_CAPSULE_R_M } else { 0.40 };
            if fwd + half_long >= -c.len && c.arc + fwd - half_long <= pass_end
                && (lat - target_lat).abs() < c.wid * 0.5 + half_lat + lat_margin
            {
                return false;
            }
        }
        true
    }

    /// Drive around a stopped player vehicle, crashed/displaced physical chassis,
    /// or stalled same-lane vehicle (`speed <= STALL_SPEED_MS`) after `BYPASS_WAIT_S`:
    /// - Mode 1: switch into an adjacent same-direction lane (left OR right) on the
    ///   same segment, signaling first and checking both fleet and external clearance.
    /// - Mode 2: fallback on single-lane roads by easing laterally within paved
    ///   carriageway bounds when oncoming sightline is clear, then smoothly recentering.
    /// Returns `true` if a curved `passing_plan` corner was initiated this tick.
    fn try_bypass_obstacle(&mut self, ctx: &StepCtx, i: usize, dt: f64, legit_hold: bool) -> bool {
        let net = ctx.net;
        let lane_id = self.cars[i].lane;
        let lane = &net.lanes[lane_id as usize];

        // 1. Continue or complete an active lateral bypass or lateral lane transfer.
        if self.cars[i].bypass_lat_target.abs() > 1e-6 || self.cars[i].bypass_lane != NONE {
            if self.cars[i].bypass_lane != lane_id || self.cars[i].yielding_to_siren {
                let c = &mut self.cars[i];
                c.bypass_lat_target = 0.0;
                c.bypass_target = None;
                c.bypass_lane = NONE;
                c.bypass_stall_timer = 0.0;
                c.bypass_aborting = false;
                return false;
            }
            let step_lat = BYPASS_LAT_RATE_MPS * dt;
            let lateral_pose_clear = |this: &Self, next_lat: f64| -> bool {
                let c = &this.cars[i];
                let (bx, bz, yaw) = lane.vehicle_pose(c.arc.clamp(0.0, lane.length), c.len);
                let (s, cs) = yaw.sin_cos();
                let (nx, nz) = (bx + cs * next_lat, bz - s * next_lat);
                let pad_l = c.len + 0.30;
                let pad_w = c.wid + 0.30;
                let reach_self = pad_l.hypot(pad_w) * 0.5;
                for (j, o) in this.cars.iter().enumerate() {
                    if j == i || !net.shares_surface(this.surface(i), this.surface(j)) {
                        continue;
                    }
                    let r = reach_self + o.len.hypot(o.wid) * 0.5;
                    if (nx - this.x[j]).powi(2) + (nz - this.z[j]).powi(2) <= r * r
                        && geom::obb_penetration(
                            (nx, nz, yaw, pad_l, pad_w),
                            (this.x[j], this.z[j], this.yaw[j], o.len, o.wid),
                        ) > 0.0
                    {
                        return false;
                    }
                }
                for ext in &this.external_obstacles {
                    if ext.fleet_id == Some(c.id) {
                        continue;
                    }
                    let same_surface = if ext.surface_y.is_finite() {
                        net.shares_surface(this.surface(i), (ext.obstacle.level, ext.surface_y))
                    } else {
                        this.level[i] == ext.obstacle.level
                    };
                    if !same_surface {
                        continue;
                    }
                    let r = reach_self + ext.obstacle.length.hypot(ext.obstacle.width) * 0.5;
                    let [ox, oz] = ext.obstacle.pos;
                    if (nx - ox).powi(2) + (nz - oz).powi(2) <= r * r
                        && geom::obb_penetration(
                            (nx, nz, yaw, pad_l, pad_w),
                            (ox, oz, ext.obstacle.yaw, ext.obstacle.length, ext.obstacle.width),
                        ) > 0.0
                    {
                        return false;
                    }
                }
                true
            };
            if let Some(target_lane_id) = self.cars[i].bypass_target {
                let target_lat = self.cars[i].bypass_lat_target;
                let cur_lat = self.cars[i].lateral_offset;
                let to = &net.lanes[target_lane_id as usize];
                let (x, z, ..) = geom::at_arc(&lane.pts, &lane.cum, self.cars[i].arc.clamp(0.0, lane.length));
                let (to_s, _) = geom::project_arc(&to.pts, &to.cum, [x, z]);
                // If still mostly inside our own lane and target lane became busy, pause or abort.
                if cur_lat.abs() < 0.45
                    && (!to.alive
                        || !self.target_lane_gap_clear(net, i, target_lane_id, to_s, 2.0, 1.0)
                        || !self.target_lane_external_clear(net, i, target_lane_id, to_s - self.cars[i].len, to_s + self.cars[i].len + 6.0))
                {
                    let delta = (-cur_lat).clamp(-step_lat, step_lat);
                    if lateral_pose_clear(self, cur_lat + delta) {
                        let c = &mut self.cars[i];
                        c.lateral_offset += delta;
                        if c.lateral_offset.abs() <= 0.05 {
                            c.lateral_offset = 0.0;
                            c.bypass_target = None;
                            c.bypass_lat_target = 0.0;
                            c.bypass_lane = NONE;
                            c.bypass_stall_timer = 0.0;
                            c.bypass_aborting = false;
                            c.turn_side = 0;
                        }
                    }
                    return false;
                }
                let delta = (target_lat - cur_lat).clamp(-step_lat, step_lat);
                if !lateral_pose_clear(self, cur_lat + delta) {
                    self.cars[i].bypass_stall_timer += dt;
                    if self.cars[i].bypass_stall_timer >= BYPASS_STALL_ABORT_S {
                        let c = &mut self.cars[i];
                        c.bypass_target = None;
                        c.bypass_lat_target = 0.0;
                        c.bypass_aborting = true;
                        c.bypass_stall_timer = 0.0;
                    }
                    return false;
                }
                self.cars[i].bypass_stall_timer = 0.0;
                self.cars[i].lateral_offset += delta;
                self.cars[i].turn_side = if target_lat >= 0.0 { 1 } else { -1 };
                if (self.cars[i].lateral_offset - target_lat).abs() <= 0.12 {
                    // Seamless handoff onto the adjacent lane at the exact world position.
                    self.write_pose(net, i);
                    let (new_s, _) = geom::project_arc(&to.pts, &to.cum, [self.x[i], self.z[i]]);
                    let c = &mut self.cars[i];
                    c.lane = target_lane_id;
                    c.arc = new_s.clamp(0.0, to.length);
                    c.lateral_offset = 0.0;
                    c.next = NO_LINK;
                    c.max_speed = c.max_speed.min(to.max_speed * c.pace);
                    c.bypass_target = None;
                    c.bypass_lat_target = 0.0;
                    c.bypass_lane = NONE;
                    c.bypass_signal_at = None;
                    c.blocked_timer = 0.0;
                    c.bypass_stall_timer = 0.0;
                    c.bypass_aborting = false;
                    c.turn_side = 0;
                    self.stats.passes_started += 1;
                }
                return false;
            }
            // Mode 2: single-lane lateral bypass — hold offset past `bypass_end_arc`, then recenter.
            // If stalled off-lane before clearing the obstacle, abort after `BYPASS_STALL_ABORT_S`
            // and smoothly recenter to `lateral_offset = 0.0`.
            let past_obstacle = self.cars[i].arc > self.cars[i].bypass_end_arc;
            if !past_obstacle && !self.cars[i].bypass_aborting {
                let target_lat = self.cars[i].bypass_lat_target;
                let cur_lat = self.cars[i].lateral_offset;
                let delta = (target_lat - cur_lat).clamp(-step_lat, step_lat);
                let mut made_lat_progress = false;
                if delta.abs() > 1e-6 && lateral_pose_clear(self, cur_lat + delta) {
                    let c = &mut self.cars[i];
                    c.lateral_offset += delta;
                    c.turn_side = if target_lat >= 0.0 { 1 } else { -1 };
                    made_lat_progress = delta.abs() > 1e-4;
                }
                if !made_lat_progress
                    && self.cars[i].speed <= STALL_SPEED_MS
                    && self.cars[i].lateral_offset.abs() > 0.05
                {
                    self.cars[i].bypass_stall_timer += dt;
                    if self.cars[i].bypass_stall_timer >= BYPASS_STALL_ABORT_S {
                        let c = &mut self.cars[i];
                        c.bypass_aborting = true;
                        c.bypass_lat_target = 0.0;
                        c.bypass_stall_timer = 0.0;
                    }
                } else if self.cars[i].speed > STALL_SPEED_MS || made_lat_progress {
                    self.cars[i].bypass_stall_timer = 0.0;
                }
            } else {
                let cur_lat = self.cars[i].lateral_offset;
                let delta = (-cur_lat).clamp(-step_lat, step_lat);
                if lateral_pose_clear(self, cur_lat + delta) {
                    let c = &mut self.cars[i];
                    c.lateral_offset += delta;
                    if c.lateral_offset.abs() <= 0.05 {
                        c.lateral_offset = 0.0;
                        c.bypass_lat_target = 0.0;
                        c.bypass_lane = NONE;
                        c.bypass_signal_at = None;
                        c.blocked_timer = 0.0;
                        c.bypass_stall_timer = 0.0;
                        c.bypass_aborting = false;
                        c.turn_side = 0;
                    } else {
                        c.turn_side = if cur_lat > 0.0 { -1 } else { 1 };
                    }
                }
            }
            return false;
        }

        // 2. Detect whether car `i` is blocked behind a bypassable stopped obstacle.
        let c = &self.cars[i];
        if legit_hold || c.claim_node != NONE || c.speed > 0.5 || lane.in_no_lane_change_zone(c.arc) {
            let c = &mut self.cars[i];
            if legit_hold || c.speed > 1.5 {
                c.blocked_timer = 0.0;
                if c.bypass_signal_at.take().is_some() {
                    c.turn_side = 0;
                }
                c.bypass_target = None;
            }
            return false;
        }

        let remaining = lane.length - c.arc;
        let (px, pz, fx, fz, _) = geom::at_arc(&lane.pts, &lane.cum, c.arc.clamp(0.0, lane.length));
        let (lx, lz) = (fz, -fx);

        // Identify the stopped blocker directly ahead (external vehicle OR genuinely obstructed same-lane fleet car).
        let blocker: Option<(f64, f64, f64, f64, Option<[f64; 2]>, Option<TrafficObstacle>)> =
            if self.external_gap[i] <= FOLLOW_SETTLE_GAP + 6.0
                && let Some(obs) = self.external_blocker[i]
            {
                let (obs_s, _) = geom::project_arc(&lane.pts, &lane.cum, obs.pos);
                let (opx, opz, ofx, ofz, _) = geom::at_arc(&lane.pts, &lane.cum, obs_s.clamp(0.0, lane.length));
                let obs_lat = (obs.pos[0] - opx) * ofz - (obs.pos[1] - opz) * ofx;
                let (odx, odz) = obs.yaw.sin_cos();
                let dot_f = (odx * ofx + odz * ofz).abs();
                let dot_l = (odx * ofz - odz * ofx).abs();
                let obs_half_long = 0.5 * (obs.length * dot_f + obs.width * dot_l);
                let obs_half_lat = 0.5 * (obs.length * dot_l + obs.width * dot_f);
                Some((obs_s, obs_lat, obs_half_long, obs_half_lat, Some(obs.pos), Some(obs)))
            } else if self.leader_gap[i].is_finite()
                && self.leader_gap[i] < remaining
                && self.leader_speed[i] <= STALL_SPEED_MS
                && self.leader_gap[i] - (c.len + self.leader_len[i]) * 0.5 <= FOLLOW_SETTLE_GAP + 2.5
            {
                let lj = self.leader_car[i] as usize;
                if lj < self.cars.len() && lj != i {
                    let leader = &self.cars[lj];
                    let leader_ped = self.person_gap[lj].is_finite() || self.crossing_hold[lj].is_finite();
                    let leader_contacted = self.physical_advance.get(lj).is_some_and(|v| v.is_finite());
                    let genuine_obstruction = !leader_ped
                        && (leader.parked
                            || leader.hazards
                            || self.external_gap[lj].is_finite()
                            || leader_contacted);
                    if genuine_obstruction {
                        let obs = TrafficObstacle {
                            pos: [self.x[lj], self.z[lj]],
                            yaw: self.yaw[lj],
                            length: leader.len,
                            width: leader.wid,
                            level: self.level[lj],
                        };
                        Some((leader.arc, leader.lateral_offset, leader.len * 0.5, leader.wid * 0.5, Some(obs.pos), Some(obs)))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

        let Some((obs_s, obs_lat, obs_half_long, obs_half_lat, blocker_pos, blocker_obs)) = blocker else {
            let c = &mut self.cars[i];
            c.blocked_timer = 0.0;
            if c.bypass_signal_at.take().is_some() {
                c.turn_side = 0;
            }
            c.bypass_target = None;
            return false;
        };

        self.cars[i].blocked_timer += dt;
        if self.cars[i].blocked_timer < BYPASS_WAIT_S {
            return false;
        }

        // 3. Mode 1: Check adjacent same-direction lanes on the same segment (BOTH left and right).
        let pass_sign = net.driving_side.passing_side_sign();
        let mut adj_candidates: Vec<(f64, LaneId, f64, f64)> = Vec::new();
        for &other_id in &net.nodes[lane.end_node as usize].incoming {
            if other_id == lane_id {
                continue;
            }
            let other = &net.lanes[other_id as usize];
            if !other.alive
                || other.segment != lane.segment
                || other.end_node != lane.end_node
                || other.level != lane.level
                || other.role == geom::LaneRole::TwoWayLeftTurn
                || !other.allows_vehicle(u16::from(self.cars[i].kind), self.cars[i].len, self.cars[i].wid)
            {
                continue;
            }
            let (to_s, _) = geom::project_arc(&other.pts, &other.cum, [px, pz]);
            let (ox, oz, odx, odz, _) = geom::at_arc(&other.pts, &other.cum, to_s);
            if odx * fx + odz * fz < 0.7 {
                continue;
            }
            let signed_lat = (ox - px) * lx + (oz - pz) * lz;
            let abs_lat = signed_lat.abs();
            let max_adj = lane.width.max(other.width) * 1.65;
            if abs_lat < lane.width * 0.45 || abs_lat > max_adj {
                continue;
            }
            // Prefer the standard passing side first, then the opposite side.
            let pref = if signed_lat * pass_sign > 0.0 { 0.0 } else { 1.0 };
            adj_candidates.push((pref * 100.0 + abs_lat, other_id, to_s, signed_lat));
        }
        adj_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        let c_len = self.cars[i].len;
        let c_wid = self.cars[i].wid;
        let c_kind = self.cars[i].kind;
        let c_arc = self.cars[i].arc;
        let bypass_speed = self.cars[i].speed.max(BYPASS_SPEED_MPS);
        for &(_, other_id, to_s, signed_lat) in &adj_candidates {
            let other = &net.lanes[other_id as usize];
            let lateral = signed_lat.abs().max(lane.width * 0.8);
            let min_dist = geom::passing_distance(lateral);
            let shift_dist = (bypass_speed * 2.5).max(min_dist);
            let to_end = to_s + shift_dist;
            let min_clear_end = other.hold_for(c_kind).min(other.length * 0.35);
            let can_plan_curve = to_end <= other.length - min_clear_end - 0.5 && to_end > to_s + 1.0;
            let check_end = if can_plan_curve { to_end } else { (to_s + c_len + 6.0).min(other.length) };
            let duration = (check_end - to_s).max(6.0) / bypass_speed;
            if to_s >= other.length - min_clear_end - c_len * 0.5 {
                continue;
            }
            if !self.target_lane_gap_clear(net, i, other_id, to_s, duration, 1.0)
                || !self.target_lane_external_clear(net, i, other_id, to_s - c_len, check_end + c_len)
            {
                continue;
            }
            // Signal first before steering into the adjacent lane.
            let turn_side: i8 = if signed_lat >= 0.0 { 1 } else { -1 };
            let since = *self.cars[i].bypass_signal_at.get_or_insert(ctx.time);
            self.cars[i].turn_side = turn_side;
            if ctx.time - since < BYPASS_SIGNAL_S {
                return false;
            }
            // Use a smooth tangent `passing_plan` when the curved trajectory stays
            // completely clear of the stopped blocker; otherwise pull out laterally
            // at low speed and hand off seamlessly onto `other_id`.
            if can_plan_curve {
                let (tx, tz, ..) = geom::at_arc(&other.pts, &other.cum, to_end);
                if let Some(plan) = geom::passing_plan([px, pz], [tx, tz], [fx, fz], lane.length - c_arc, to_end) {
                    let curve_clear = blocker_obs.is_none_or(|obs| {
                        let motion = MovementPose::new(lane, other, &plan, c_len);
                        let steps = ((plan.arc_len / JUNCTION_SWEEP_STEP_M).ceil() as usize).max(1);
                        (0..=steps).all(|s| {
                            let (mx, mz, myaw) = motion.at(plan.arc_len * s as f64 / steps as f64);
                            geom::obb_penetration(
                                (mx, mz, myaw, c_len, c_wid),
                                (obs.pos[0], obs.pos[1], obs.yaw, obs.length, obs.width),
                            ) == 0.0
                        })
                    });
                    if curve_clear {
                        let c = &mut self.cars[i];
                        c.corner_from = c.lane;
                        c.corner_link = NO_LINK;
                        c.corner_s = 0.0;
                        c.arc = to_end - plan.arc_len;
                        c.lane = other_id;
                        c.next = NO_LINK;
                        c.corner_replan = Some(Box::new(plan));
                        c.max_speed = c.max_speed.min(other.max_speed * c.pace);
                        c.speed = c.speed.max(0.5);
                        c.pass_signal_at = None;
                        c.bypass_signal_at = None;
                        c.bypass_target = None;
                        c.blocked_timer = 0.0;
                        self.stats.passes_started += 1;
                        return true;
                    }
                }
            }
            // Close-quarters pull-out from rest into the adjacent same-direction lane.
            let c = &mut self.cars[i];
            c.bypass_target = Some(other_id);
            c.bypass_lat_target = signed_lat;
            c.bypass_lane = lane_id;
            c.bypass_signal_at = None;
            c.bypass_stall_timer = 0.0;
            c.bypass_aborting = false;
            return false;
        }

        // 4. Mode 2: Single-lane road fallback — ease laterally within paved
        // carriageway bounds when oncoming sightline is clear.
        let end_arc = obs_s + obs_half_long + c_len * 0.5 + 2.5;
        if end_arc >= lane.length - lane.hold_for(c_kind).min(lane.length * 0.25) {
            return false;
        }
        let (bound_left, bound_right) = self.carriageway_lateral_bounds(net, i);
        let clear_lat = obs_half_lat + c_wid * 0.5 + 0.45;
        let sides = if pass_sign > 0.0 { [1.0, -1.0] } else { [-1.0, 1.0] };
        for dir in sides {
            let need_lat = if dir > 0.0 {
                (obs_lat + clear_lat).max(clear_lat)
            } else {
                (obs_lat - clear_lat).min(-clear_lat)
            };
            let fits = if dir > 0.0 {
                need_lat <= bound_left
            } else {
                -need_lat <= bound_right
            };
            if !fits {
                continue;
            }
            if !self.lateral_bypass_corridor_clear(net, i, need_lat, obs_s, obs_half_long, blocker_pos) {
                continue;
            }
            let turn_side: i8 = if need_lat >= 0.0 { 1 } else { -1 };
            let since = *self.cars[i].bypass_signal_at.get_or_insert(ctx.time);
            self.cars[i].turn_side = turn_side;
            if ctx.time - since < BYPASS_SIGNAL_S {
                return false;
            }
            let c = &mut self.cars[i];
            c.bypass_target = None;
            c.bypass_lat_target = need_lat;
            c.bypass_end_arc = end_arc;
            c.bypass_lane = lane_id;
            c.bypass_signal_at = None;
            c.bypass_stall_timer = 0.0;
            c.bypass_aborting = false;
            return false;
        }

        if self.cars[i].bypass_signal_at.take().is_some() {
            self.cars[i].turn_side = 0;
        }
        false
    }

    /// Bounded local deadlock-breaker for a frontmost car stalled at a junction on an
    /// open/green approach: if another legal, drivable, non-terminus exit is clear
    /// (exit lane open, box compatible, swept claims & turn path clear), switch to it.
    fn try_alternate_junction_exit(&mut self, ctx: &StepCtx, i: usize, mapped: bool) -> bool {
        let net = ctx.net;
        let c = &self.cars[i];
        if c.intended_movement.is_some() || c.claim_node != NONE {
            return false;
        }
        let lane_id = c.lane;
        let lane = &net.lanes[lane_id as usize];
        let end_node = lane.end_node;
        let current = c.next as usize;
        let kind = u16::from(c.kind);
        let (len, wid, speed, arc) = (c.len, c.wid, c.speed, c.arc);
        let cur_is_term = lane.links.get(current).is_some_and(|l| net.lanes[l.to as usize].terminus);
        for (ix, link) in lane.links.iter().enumerate() {
            if ix == current || !link.legal || !link.drivable {
                continue;
            }
            let to = &net.lanes[link.to as usize];
            if !to.alive || (!cur_is_term && to.terminus) || !to.allows_vehicle(kind, len, wid)
                || !net.link_reachable(lane_id, ix, arc)
            {
                continue;
            }
            let exit_clear = match self.first_on_lane(link.to, i) {
                None => true,
                Some(j) => {
                    let exit = link.plan.as_ref().map_or(0.0, |p| p.exit_arc);
                    let need = exit + len / 2.0 + self.cars[j].len / 2.0 + MIN_BUMPER_GAP + speed * speed / (2.0 * FOLLOW_DECEL);
                    self.cars[j].arc >= need || self.cars[j].arc >= to.length - 0.5
                }
            };
            if !exit_clear {
                continue;
            }
            let Some(m) = net.movement_index(end_node, lane_id, ix as u16) else { continue };
            if !self.box_compatible(net, end_node, m, i) {
                continue;
            }
            let opp_ok = if mapped {
                self.mapped_stop_clear(ctx, i, m)
            } else {
                link.movement != net.driving_side.median_turn() || !self.opposing_traffic(ctx, i, m)
            };
            if !opp_ok {
                continue;
            }
            if !self.turn_path_clear(net, i, ix) || !self.swept_claims_clear(net, end_node, m, i) {
                continue;
            }
            self.cars[i].next = ix as u16;
            self.cars[i].turn_side = link.plan.as_ref().map_or(0, |p| p.turn_side);
            return true;
        }
        false
    }

    fn step_car(&mut self, ctx: &StepCtx, i: usize, dt: f64, rng: &mut Mulberry32) {
        let net = ctx.net;
        if self.cars[i].cornering() {
            self.step_corner(ctx, i, dt);
            return;
        }
        let (shifted_pocket, pocket_hold_arc) = self.try_split_pocket(ctx, i);
        if shifted_pocket {
            self.step_corner(ctx, i, dt);
            return;
        }
        let (merged_zipper, zipper_hold_arc) = self.try_zipper_merge(ctx, i);
        if merged_zipper {
            self.step_corner(ctx, i, dt);
            return;
        }
        if pocket_hold_arc.is_none() && zipper_hold_arc.is_none() && self.try_pass(ctx, i) {
            self.step_corner(ctx, i, dt);
            return;
        }
        let shift_hold_arc = match (pocket_hold_arc, zipper_hold_arc) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        {
            let cur = &self.cars[i];
            let cur_lane = &net.lanes[cur.lane as usize];
            let sig_red_or_yellow = matches!(
                cur_lane.control,
                ControlKind::Signal { junction, axis, .. }
                    if net.junctions[junction as usize].aspect_at(axis as usize, ctx.time) != GREEN
            );
            let stop_hold = matches!(cur_lane.control, ControlKind::MappedStop { .. }) && cur.stop_arrival.is_none()
                || matches!(cur_lane.control, ControlKind::Stop { enforced: true, .. }) && !cur.stop_released
                || matches!(cur_lane.control, ControlKind::Yield { .. })
                || matches!(
                    cur_lane.control,
                    ControlKind::RailGate { crossing_id, .. } if net.rail_gate_closed(crossing_id, ctx.time)
                )
                || matches!(
                    cur_lane.control,
                    ControlKind::RampMeter { meter_id, .. }
                        if net.ramp_meter_cycle(meter_id, ctx.time).is_some_and(|(_, g, _)| !g)
                );
            let ped_hold = self.person_gap[i].is_finite()
                || self.crossing_hold[i].is_finite()
                || self.crossbike_turn_conflict(net, i)
                || self.keep_clear_box_hold_arc(net, i).is_some();
            let legit_hold = sig_red_or_yellow
                || stop_hold
                || ped_hold
                || cur.yielding_to_siren
                || cur.parked
                || cur.emergency_strobe
                || cur_lane.terminus
                || shift_hold_arc.is_some();
            if self.try_bypass_obstacle(ctx, i, dt, legit_hold) {
                self.step_corner(ctx, i, dt);
                return;
            }
        }
        let lane_id = self.cars[i].lane;
        let lane = &net.lanes[lane_id as usize];
        let remaining0 = lane.length - self.cars[i].arc;
        let kind = self.cars[i].kind;
        let freeway = geom::freeway(&lane.highway);

        // Choose the onward lane early so braking and the turn cap know the manoeuvre.
        let mut choice_distance = (TURN_SIGNAL_DIST + 2.0).max(lane.hold_for(kind) + TURN_APPROACH_M);
        if freeway {
            let speed = self.cars[i].speed;
            choice_distance += speed * speed / (2.0 * APPROACH_COMFORT_DECEL);
        }
        if !lane.terminus && self.cars[i].next == NO_LINK && remaining0 < choice_distance {
            let k = self.choose_next(ctx, i, rng);
            self.cars[i].next = k;
            self.cars[i].turn_side =
                if k != NO_LINK { lane.links[k as usize].plan.as_ref().map_or(0, |p| p.turn_side) } else { 0 };
        }
        let turn_blocked = self.check_curb_turn_approach(net, i, dt);
        let mut next = self.cars[i].next;
        let mut link = if next != NO_LINK { lane.links.get(next as usize) } else { None };
        let mut plan = link.and_then(|l| l.plan.as_ref());
        // A corner reached late re-plans from where the car stands, so its entry is here.
        let mut entry_setback = plan.map_or(0.0, |p| if remaining0 < p.entry_setback - 1e-6 { remaining0 } else { p.entry_setback });
        let terminus = lane.zipper_merge.is_none() && (lane.terminus || (next == NO_LINK && remaining0 < 2.0 + self.cars[i].len));

        let c = &self.cars[i];
        let (len, speed) = (c.len, c.speed);
        let remaining = remaining0;
        let mut target = c.max_speed;
        if self.overlap_escape[i] {
            target = target.min(CROSS_CREEP_SPEED);
        }
        if c.bypass_lat_target.abs() > 1e-6 || c.bypass_lane != NONE {
            target = target.min(4.5);
        }

        if net.bend_braking {
            target = lane.bend_speed_target(c.arc, len, target);
            if let Some(link) = link {
                let exit = &net.lanes[link.to as usize];
                let exit_cruise = exit.max_speed * c.pace;
                let exit_arc = plan.map_or(0.0, |p| p.exit_arc);
                let exit_target = exit.bend_speed_target(exit_arc, len, exit_cruise);
                if exit_target < exit_cruise {
                    let approach = (remaining - entry_setback).max(0.0) + plan.map_or(0.0, |p| p.arc_len);
                    target = target.min((exit_target * exit_target + 2.0 * APPROACH_COMFORT_DECEL * approach).sqrt());
                }
            }
        }

        // Slow to the receiving freeway lane or curve before entering it.
        // Read the same cap as the corner step, with a stopping-distance envelope.
        if let Some(link) = link.filter(|l| freeway && geom::freeway(&net.lanes[l.to as usize].highway)) {
            let exit_speed = net.lanes[link.to as usize].max_speed * c.pace;
            let entry_speed = plan.map_or(exit_speed, |p| exit_speed.min(p.speed_cap.max(1.2)));
            let approach = (remaining - entry_setback).max(0.0);
            target = target.min((entry_speed * entry_speed + 2.0 * APPROACH_COMFORT_DECEL * approach).sqrt());
        } else if link.is_some() && remaining < TURN_APPROACH_M + entry_setback + speed * speed / (2.0 * DECEL) {
            if let Some(p) = plan {
                if p.speed_cap.is_finite() {
                    target = target.min(p.speed_cap.max(2.2));
                }
            }
        }

        // Signal / stop / yield / rail-gate / ramp-meter / keep-clear-box control.
        // `stop_offset_m` marks the stop bar centre, so adding `bar_depth_m * 0.5`
        // holds the front bumper behind the painted upstream edge.
        let nose = len / 2.0;
        let (sig, bar_hold, bar_depth, drawn, turn_on_red) = match lane.control {
            ControlKind::Signal { junction, axis, stop_offset_m, bar_depth_m, drawn, turn_on_red } => {
                let a = net.junctions[junction as usize].aspect_at(axis as usize, ctx.time);
                (Some(a), Some(stop_offset_m + bar_depth_m * 0.5 + nose), bar_depth_m, drawn, turn_on_red)
            }
            ControlKind::MappedStop { stop_offset_m, bar_depth_m, .. } => {
                (None, Some(stop_offset_m + bar_depth_m * 0.5 + nose), bar_depth_m, false, false)
            }
            ControlKind::Yield { stop_offset_m, .. } => {
                (None, Some(stop_offset_m + nose), 0.0, false, false)
            }
            ControlKind::RailGate { stop_offset_m, .. } => {
                (None, Some(stop_offset_m + nose), 0.0, true, false)
            }
            _ => (None, None, 0.5, false, false),
        };
        let stop_at = bar_hold.unwrap_or(LEGACY_STOP_LINE + nose);
        let mapped = stops::stop_station(net, c);
        let mapped_hold = mapped.is_some() && c.stop_arrival.is_none();
        let stop_lookahead = stop_at + speed * speed / (2.0 * DECEL) + 2.0;
        let stop_armed = matches!(lane.control, ControlKind::Stop { enforced: true, .. })
            && !self.cars[i].stop_released
            && remaining <= stop_lookahead;
        if stop_armed && remaining <= stop_at + 0.6 && speed <= STALL_SPEED_MS {
            let hold_s = match lane.control {
                ControlKind::Stop { hold_s, .. } => hold_s,
                _ => 1.0,
            };
            self.cars[i].stop_hold += dt;
            if self.cars[i].stop_hold >= hold_s {
                self.cars[i].stop_released = true;
                self.stats.stop_sign_stops += 1;
            }
        }
        let node_hold = len / 2.0 + 1.8;
        // `junctionHoldFor(edge, car)`: clear of every movement's swept path through the node.
        // Hold behind whichever of the geometric conflict envelope or painted stop bar is
        // further upstream so waiting cars neither creep onto a painted crosswalk nor poke
        // into an intersecting approach's swept path.
        let geometric_hold = if link.is_some() { lane.hold_for(kind) } else { 0.0 };
        let approach_hold = if link.is_some() {
            mapped.map_or_else(
                || bar_hold.map_or(geometric_hold, |bar| geometric_hold.max(bar)).min(lane.length),
                |station| lane.length - station,
            )
        } else {
            0.0
        };
        let bar_settle_margin = if bar_hold.is_some() { 0.10 } else { 0.35 };
        // Effective stop line for red/yellow/stop-sign/yield/rail-gate holds: never downstream
        // of the junction conflict hold so waiting vehicles stay clear of cross traffic, while
        // a vehicle that already passed this line on green/yellow is treated as committed.
        let line_stop_at = stop_at.max(entry_setback).max(approach_hold);
        // The stop line can sit well upstream of the junction on a skewed or wide
        // approach. Include the braking distance to `line_stop_at` in the horizon.
        let signal_lookahead = if drawn || line_stop_at > LEGACY_STOP_LINE + nose {
            (line_stop_at + speed * speed / (2.0 * APPROACH_COMFORT_DECEL) + 2.0).max(SIGNAL_LOOKAHEAD)
        } else {
            SIGNAL_LOOKAHEAD
        };
        let rail_closed = matches!(
            lane.control,
            ControlKind::RailGate { crossing_id, .. } if net.rail_gate_closed(crossing_id, ctx.time)
        );
        let meter_hold_arc = self.ramp_meter_hold_arc(net, i, ctx.time);
        let kcb_hold_arc = self.keep_clear_box_hold_arc(net, i);
        let end_node = lane.end_node;
        let prelim_movement = link.and_then(|_| net.movement_index(end_node, lane_id, next));
        let (yield_active, yield_blocked) = match lane.control {
            ControlKind::Yield { to_ring, roundabout_id, .. } => {
                let blocked = prelim_movement
                    .is_some_and(|m| !self.yield_clear(ctx, i, m, to_ring, roundabout_id));
                (true, blocked)
            }
            _ => (false, false),
        };
        let cautious_emergency_pass = self.cars[i].emergency_red_override
            && self.cars[i].emergency_strobe
            && !self.cross_gap[i].is_finite()
            && !self.person_gap[i].is_finite()
            && !self.crossing_hold[i].is_finite();
        let legal_turn_on_red = sig == Some(RED)
            && turn_on_red
            && !cautious_emergency_pass
            && self.cars[i].stop_arrival.is_some()
            && prelim_movement.is_some_and(|m| self.turn_on_red_clear(ctx, i, m));
        let hold_at_line = mapped_hold
            || ((rail_closed
                || yield_blocked
                || (matches!(sig, Some(RED | YELLOW)) && !cautious_emergency_pass && !legal_turn_on_red)
                || stop_armed)
                && remaining <= signal_lookahead);
        if yield_active && !yield_blocked && remaining <= line_stop_at + 22.0 {
            // Smooth YIELD / roundabout approach speed moderation (NO mandatory dead stop when clear).
            let yield_obs_mps = 6.5_f64;
            let dist_to_yield = (remaining - line_stop_at).max(0.0);
            target = target.min((yield_obs_mps * yield_obs_mps + 2.0 * APPROACH_COMFORT_DECEL * dist_to_yield).sqrt());
        }
        if cautious_emergency_pass && matches!(sig, Some(RED | YELLOW)) && remaining <= signal_lookahead {
            target = target.min(5.0);
        }
        if self.cars[i].yielding_to_siren {
            target = 0.0;
        }
        // Junction claims: a stalled holder lets go (`CLAIM_STALL_S`).
        self.tick_claim_stall(i, dt);
        let mut owned = self.holds(i, end_node);
        // The frontmost car on a lane goes first.
        if owned && self.leader_gap[i].is_finite() && self.leader_gap[i] < remaining {
            self.release_claim(i);
            owned = false;
        }
        let mut committed = false;
        if !mapped_hold && hold_at_line {
            let dist = remaining - line_stop_at;
            let bar_dist = remaining - stop_at;
            let braking = speed * speed / (2.0 * DECEL);
            if rail_closed {
                // Never trap a car on the railroad tracks if it already crossed `stop_at`.
                if bar_dist < -0.25 {
                    committed = true;
                }
            } else if yield_blocked {
                if owned {
                    committed = true;
                }
            } else if dist >= 0.0 {
                if sig == Some(YELLOW) && speed > 1.0 && dist + bar_depth < braking {
                    committed = true;
                }
            } else if owned {
                // Already claimed the junction and crossed `line_stop_at` on green/yellow:
                // finish clearing the box instead of stopping in cross traffic.
                committed = true;
            } else if bar_dist < 0.0 && -bar_dist + braking > bar_depth && (speed > 1.0 || -bar_dist > bar_depth) {
                // Physically past the actual stop bar (`stop_at`) — never mark a stationary
                // unclaiming vehicle behind `stop_at` (e.g. between `stop_at` and a larger
                // `geometric_hold`/`entry_setback`) as committed on RED.
                committed = true;
            }
        }
        // Local junction deadlock-breaker: if stalled at a clear/green junction for
        // `DEADLOCK_BREAK_S`, switch to an unblocked legal non-terminus exit if one exists.
        if !owned
            && (!hold_at_line || committed)
            && !mapped_hold
            && self.cars[i].junction_wait >= DEADLOCK_BREAK_S
            && self.try_alternate_junction_exit(ctx, i, mapped.is_some())
        {
            next = self.cars[i].next;
            link = if next != NO_LINK { lane.links.get(next as usize) } else { None };
            plan = link.and_then(|l| l.plan.as_ref());
            entry_setback = plan.map_or(0.0, |p| if remaining0 < p.entry_setback - 1e-6 { remaining0 } else { p.entry_setback });
        }
        let movement = link.and_then(|_| net.movement_index(end_node, lane_id, next));
        let kcb_blocks_junction = kcb_hold_arc.is_some_and(|ha| lane.length - ha <= approach_hold + 2.5);
        let meter_blocks_junction = meter_hold_arc.is_some_and(|ha| lane.length - ha <= approach_hold + 2.5);
        let crossbike_blocked = self.crossbike_turn_conflict(net, i);
        if let (Some(link), Some(m)) = (link, movement) && !mapped_hold {
            if remaining < approach_hold + TURN_APPROACH_M && !owned {
                let frontmost = !(self.leader_gap[i].is_finite() && self.leader_gap[i] < remaining);
                let exit_clear = match self.first_on_lane(link.to, i) {
                    None => true,
                    Some(j) => {
                        let exit = plan.map_or(0.0, |p| p.exit_arc);
                        let need = exit + len / 2.0 + self.cars[j].len / 2.0 + MIN_BUMPER_GAP + speed * speed / (2.0 * FOLLOW_DECEL);
                        self.cars[j].arc >= need || self.cars[j].arc >= net.lanes[link.to as usize].length - 0.5
                    }
                };
                let ready = (!hold_at_line || committed)
                    && self.cars[i].claim_yield <= 0.0
                    && frontmost
                    && exit_clear
                    && !turn_blocked
                    && !kcb_blocks_junction
                    && !meter_blocks_junction
                    && !self.cyclist_curb_turn_conflict(net, i)
                    && !crossbike_blocked
                    && (if mapped.is_some() {
                        self.mapped_stop_clear(ctx, i, m)
                    } else if let ControlKind::Yield { to_ring, roundabout_id, .. } = lane.control {
                        self.yield_clear(ctx, i, m, to_ring, roundabout_id)
                    } else {
                        link.movement != net.driving_side.median_turn() || !self.opposing_traffic(ctx, i, m)
                    })
                    && self.box_compatible(net, end_node, m, i);
                let unowned_stop = approach_hold.max(entry_setback);
                if ready
                    && remaining
                        <= unowned_stop + (speed * speed / (2.0 * APPROACH_COMFORT_DECEL)).max(2.0) + speed * dt + 0.1
                    && (link.movement == net.driving_side.curb_turn() || self.turn_path_clear(net, i, next as usize))
                    && self.swept_claims_clear(net, end_node, m, i)
                {
                    self.take_claim(i, end_node, m);
                    owned = true;
                }
                if !owned {
                    target = target.min((2.0 * APPROACH_COMFORT_DECEL * (remaining - unowned_stop - 0.05).max(0.0)).sqrt());
                }
                if !ready {
                    let clear = (remaining - unowned_stop).max(0.0);
                    target = target.min(if clear <= bar_settle_margin { 0.0 } else { (2.0 * DECEL * clear).sqrt() });
                }
                self.cars[i].junction_wait =
                    if !owned && (!hold_at_line || committed) && speed <= STALL_SPEED_MS && remaining < unowned_stop + 3.0 {
                        self.cars[i].junction_wait + dt
                    } else {
                        0.0
                    };
            } else {
                self.cars[i].junction_wait = 0.0;
            }
        }

        // Signal hold at the painted bar.
        if let Some(station) = mapped.filter(|_| mapped_hold) {
            target = target.min((2.0 * DECEL * (station - self.cars[i].arc).max(0.0)).sqrt());
        } else if hold_at_line {
            let dist = remaining - line_stop_at;
            if committed {
                target = target.min(speed.max(LOCAL_CORNER_SPEED_MPS));
            } else if dist >= 0.0 {
                let stop_speed = if drawn {
                    (2.0 * APPROACH_COMFORT_DECEL * (dist - bar_settle_margin).max(0.0)).sqrt()
                } else {
                    (2.0 * DECEL * dist).sqrt()
                };
                target = target.min(if dist < 1.4 { stop_speed.min(0.9) } else { stop_speed });
                if dist <= bar_settle_margin {
                    target = 0.0;
                }
            } else {
                target = 0.0;
            }
        }
        // Dead end.
        if terminus && remaining < (9.0f64).max(node_hold + 5.0) + speed * speed / (2.0 * DECEL) {
            target = target.min((2.0 * DECEL * (remaining - node_hold).max(0.0)).sqrt());
            if remaining <= node_hold + 0.3 {
                target = 0.0;
            }
        }
        // Mandatory pocket pre-selection or 2->1 zipper-merge taper-end safety hold.
        if let Some(hold_arc) = shift_hold_arc {
            let dist = (hold_arc - self.cars[i].arc).max(0.0);
            if dist <= 0.35 {
                target = 0.0;
            } else {
                target = target.min((2.0 * APPROACH_COMFORT_DECEL * dist).sqrt());
            }
        }
        // Ramp meter hold behind `stop_s` when red or `cars_per_green` quota is exhausted.
        if let Some(hold_arc) = meter_hold_arc {
            let dist = (hold_arc - self.cars[i].arc).max(0.0);
            if dist <= 0.15 {
                target = 0.0;
            } else {
                target = target.min((2.0 * DECEL * dist).sqrt());
            }
        }
        // Keep-clear yellow box hold when downstream exit lane lacks `exit_clearance_m` space.
        if let Some(hold_arc) = kcb_hold_arc {
            let dist = (hold_arc - self.cars[i].arc).max(0.0);
            if dist <= 0.25 {
                target = 0.0;
            } else {
                target = target.min((2.0 * DECEL * dist).sqrt());
            }
        }
        // Zipper-merge 1-for-1 courtesy gap on continuing lanes.
        let zipper_gap = self.zipper_yield_gap(net, i);
        if zipper_gap.is_finite() {
            if zipper_gap <= FOLLOW_SETTLE_GAP {
                target = 0.0;
            } else {
                let room = zipper_gap - FOLLOW_SETTLE_GAP;
                target = target.min((2.0 * FOLLOW_DECEL * room).sqrt());
            }
        }
        // Leader, at the settle gap.
        let leader_gap = self.leader_gap[i];
        if leader_gap.is_finite() {
            let clearance = leader_gap - (len + self.leader_len[i]) / 2.0;
            if clearance <= FOLLOW_SETTLE_GAP {
                target = 0.0;
            } else {
                let room = clearance - FOLLOW_SETTLE_GAP;
                let creep = FOLLOW_CREEP_MPS.min(room / dt.max(1.0 / 120.0));
                target = target.min((2.0 * FOLLOW_DECEL * room).sqrt() + creep);
                if let Some(gap) = net.following_time_gap_s.filter(|_| freeway) {
                    target = target.min(room / gap);
                }
            }
        }
        // Cross corridor.
        let cross_gap = self.cross_gap[i].min(self.reserved_turn_gap(net, i));
        let creeping = self.cars[i].cross_wait >= CROSS_STALL_S;
        let cross_floor = if creeping { CROSS_CREEP_GAP } else { MIN_BUMPER_GAP };
        if cross_gap.is_finite() {
            if cross_gap <= cross_floor {
                target = 0.0;
            } else {
                target = target.min((2.0 * FOLLOW_DECEL * (cross_gap - cross_floor)).sqrt());
            }
            if creeping {
                target = target.min(CROSS_CREEP_SPEED);
            }
        }
        // Do not block the box: wait at the paint / conflict hold while it is busy.
        if let (Some(bar), Some(_)) = (bar_hold, link) {
            let box_hold = bar.max(approach_hold);
            let busy = !owned && self.box_busy(net, end_node, i, movement);
            if remaining < box_hold + BOX_CLEAR_LOOKAHEAD_M && (busy || cross_gap.is_finite()) {
                let d = remaining - box_hold;
                let s = (2.0 * DECEL * d.max(0.0)).sqrt();
                target = target.min(if d < 1.4 { s.min(0.9) } else { s });
                if d <= bar_settle_margin {
                    target = 0.0;
                }
            }
        }
        // People: physical braking-distance perception + safe hold (never creeps on timeout).
        let person_gap = self.person_gap[i];
        if person_gap.is_finite() {
            let clear = person_gap - PERSON_STOP_MARGIN_M;
            let pt = if clear <= 0.0 { 0.0 } else { (2.0 * PERSON_DECEL * clear).sqrt() };
            target = target.min(pt);
            self.cars[i].person_hold = if speed <= 0.05 { self.cars[i].person_hold + dt } else { 0.0 };
        } else {
            self.cars[i].person_hold = 0.0;
        }
        let crossing_hold = self.crossing_hold[i];
        if crossing_hold.is_finite() && crossing_hold < 22.0 {
            target = target.min(if crossing_hold <= 0.3 { 0.0 } else { (2.0 * PERSON_DECEL * crossing_hold).sqrt() });
        }

        // Rate limiter: bounded strictly by physical braking/acceleration (no teleport stops).
        // Engage dry-asphalt ABS ONLY when a sudden pedestrian intrusion lies strictly inside
        // normal service braking distance `v^2 / (2 * base_decel)`.
        let c = &mut self.cars[i];
        let base_decel = kind_decel(c.kind);
        let abs_needed = c.speed > 0.2
            && person_gap.is_finite()
            && (person_gap - PERSON_STOP_MARGIN_M).max(0.0) < c.speed * c.speed / (2.0 * base_decel);
        let decel_limit = if abs_needed { ABS_EMERGENCY_DECEL.max(base_decel) } else { base_decel };
        let rate = if target < c.speed { decel_limit } else { kind_accel(c.kind) };
        c.speed += js_clamp(target - c.speed, -rate * dt, rate * dt);
        if target <= 0.02 && c.speed < 0.045 {
            c.speed = 0.0;
        }
        c.braking = c.speed < speed || target <= 0.02;

        if terminus && c.speed == 0.0 {
            c.terminal_timer += dt;
            if c.terminal_timer > TERMINUS_RESPAWN_S {
                c.terminal_timer = 0.0;
                if self.respawn(ctx, i, rng) {
                    self.stats.terminus_respawns += 1;
                    return;
                }
            }
        } else {
            c.terminal_timer = 0.0;
        }

        let c = &mut self.cars[i];
        let mut advance = (c.speed * dt).min(self.physical_advance.get(i).copied().unwrap_or(f64::INFINITY));
        if let Some(hold_arc) = shift_hold_arc {
            let max_adv = (hold_arc - c.arc).max(0.0);
            if advance > max_adv {
                advance = max_adv;
                c.speed = c.speed.min(if dt > 0.0 { advance / dt } else { 0.0 });
                c.braking = true;
            }
        }
        if let Some(hold_arc) = meter_hold_arc {
            let max_adv = (hold_arc - c.arc).max(0.0);
            if advance >= max_adv {
                advance = max_adv;
                c.speed = if advance <= 1e-6 { 0.0 } else { c.speed.min(if dt > 0.0 { advance / dt } else { 0.0 }) };
                c.braking = true;
            }
        }
        if let Some(hold_arc) = kcb_hold_arc {
            let max_adv = (hold_arc - c.arc).max(0.0);
            if advance >= max_adv {
                advance = max_adv;
                c.speed = if advance <= 1e-6 { 0.0 } else { c.speed.min(if dt > 0.0 { advance / dt } else { 0.0 }) };
                c.braking = true;
            }
        }
        if let Some(station) = mapped.filter(|_| mapped_hold) {
            let remaining_to_stop = (station - c.arc).max(0.0);
            if advance >= remaining_to_stop {
                advance = remaining_to_stop;
                c.speed = 0.0;
                c.braking = true;
            }
        } else if hold_at_line && !committed {
            // Hard clamp before the stop bar so stopping vehicles never overshoot red bars.
            let stop_limit = if remaining >= line_stop_at {
                remaining - line_stop_at
            } else if remaining >= stop_at {
                0.0
            } else {
                (remaining - (stop_at - bar_depth)).max(0.0)
            };
            if advance >= stop_limit {
                advance = stop_limit;
                c.speed = c.speed.min(if dt > 0.0 { advance / dt } else { 0.0 });
                if advance <= 1e-6 {
                    c.speed = 0.0;
                }
                c.braking = true;
            }
        }
        if link.is_some() && !owned && remaining - advance < approach_hold {
            let to_hold = (remaining - approach_hold).max(0.0);
            advance = advance.min(to_hold);
            c.speed = c.speed.min(if dt > 0.0 { advance / dt } else { 0.0 });
        }
        if cross_gap.is_finite() {
            let max_adv = (cross_gap - cross_floor).max(0.0);
            if advance > max_adv {
                advance = max_adv;
                c.speed = if dt > 0.0 { advance / dt } else { 0.0 };
                c.braking = true;
            }
        }
        if leader_gap.is_finite() {
            let max_adv = (leader_gap - (len + self.leader_len[i]) / 2.0 - MIN_BUMPER_GAP).max(0.0);
            if advance > max_adv {
                advance = max_adv;
                c.speed = c.speed.min(if dt > 0.0 { advance / dt } else { 0.0 });
            }
        }
        // Begin the corner where the fillet is tangent to this lane.
        if let Some(link) = link {
            if remaining - advance <= entry_setback {
                if (!hold_at_line || committed) && owned && !kcb_blocks_junction && !meter_blocks_junction {
                    let to_entry = (remaining - entry_setback).max(0.0);
                    if !self.cyclist_curb_turn_conflict(net, i)
                        && !crossbike_blocked
                        && self.turn_path_clear(net, i, next as usize)
                        && self.begin_corner(net, i, link.to, to_entry, advance, dt)
                    {
                        if sig == Some(RED) {
                            if committed {
                                self.stats.committed_on_red += 1;
                            } else if legal_turn_on_red {
                                self.stats.turn_on_red_entries += 1;
                            } else {
                                self.stats.red_entries += 1;
                            }
                        }
                        return;
                    }
                }
                let c = &mut self.cars[i];
                advance = advance.min((remaining - entry_setback).max(0.0));
                c.speed = c.speed.min(if dt > 0.0 { advance / dt } else { 0.0 });
                c.braking = true;
            }
        }
        let c = &mut self.cars[i];
        c.arc += advance;
        c.travelled += advance;
        if c.arc >= lane.length {
            c.arc = lane.length;
            c.speed = c.speed.min(0.4);
        }
    }

    /// Active `yields_to_crosswalks` IDs for `car`'s current or upcoming movement.
    fn active_yield_crosswalks<'a>(&self, net: &'a Network, car: &Car) -> &'a [u64] {
        if car.cornering() && !car.passing() {
            let from = &net.lanes[car.corner_from as usize];
            if let Some(link) = from.links.get(car.corner_link as usize) {
                if !link.yields_to_crosswalks.is_empty() {
                    return &link.yields_to_crosswalks;
                }
                if link.movement != Movement::Through {
                    return &from.yields_to_crosswalks;
                }
            }
            return &[];
        }
        let lane = &net.lanes[car.lane as usize];
        if let Some(link) = lane.links.get(car.next as usize) {
            if !link.yields_to_crosswalks.is_empty() {
                return &link.yields_to_crosswalks;
            }
            if link.movement != Movement::Through {
                return &lane.yields_to_crosswalks;
            }
            return &[];
        }
        if lane.role.is_turn_only() {
            &lane.yields_to_crosswalks
        } else {
            &[]
        }
    }

    /// Active `yields_to_crossbikes` IDs for `car`'s current or upcoming movement.
    fn active_yield_crossbikes<'a>(&self, net: &'a Network, car: &Car) -> &'a [u64] {
        if car.cornering() && !car.passing() {
            let from = &net.lanes[car.corner_from as usize];
            if let Some(link) = from.links.get(car.corner_link as usize) {
                if !link.yields_to_crossbikes.is_empty() {
                    return &link.yields_to_crossbikes;
                }
                if link.movement != Movement::Through {
                    return &from.yields_to_crossbikes;
                }
            }
            return &[];
        }
        let lane = &net.lanes[car.lane as usize];
        if let Some(link) = lane.links.get(car.next as usize) {
            if !link.yields_to_crossbikes.is_empty() {
                return &link.yields_to_crossbikes;
            }
            if link.movement != Movement::Through {
                return &lane.yields_to_crossbikes;
            }
            return &[];
        }
        if lane.role.is_turn_only() {
            &lane.yields_to_crossbikes
        } else {
            &[]
        }
    }

    /// Protected-intersection crossbike yielding (`TurnArc::yields_to_crossbikes`):
    /// returns `true` when any cyclist is inside or approaching a `CrossbikeBand`
    /// that car `i`'s turning movement must yield to.
    pub(super) fn crossbike_turn_conflict(&self, net: &Network, i: usize) -> bool {
        if net.contract_crossbikes.is_empty() {
            return false;
        }
        let c = &self.cars[i];
        if crate::bikes::is_bicycle(c.kind) {
            return false;
        }
        let cb_ids = self.active_yield_crossbikes(net, c);
        if cb_ids.is_empty() {
            return false;
        }
        for &cb_id in cb_ids {
            let Some(cb) = net.contract_crossbike(cb_id) else { continue };
            let [ca, cb_end] = cb.center_line;
            let mid = [(ca[0] + cb_end[0]) * 0.5, (ca[1] + cb_end[1]) * 0.5];
            for (j, other) in self.cars.iter().enumerate() {
                if j == i || !crate::bikes::is_bicycle(other.kind) || self.level[j] != cb.level_id {
                    continue;
                }
                let pt = [self.x[j], self.z[j]];
                let in_poly = cb.polygon_2d.len() >= 3 && point_in_polygon(pt, &cb.polygon_2d);
                let d_seg = dist_to_segment(pt, ca, cb_end);
                if in_poly || d_seg <= cb.width_m * 0.5 + other.len * 0.5 + 0.8 {
                    return true;
                }
                let reach = (other.speed.max(3.5) * 3.5).max(14.0);
                if d_seg <= reach {
                    let (ofx, ofz) = self.yaw[j].sin_cos();
                    let ray_end = [pt[0] + ofx * reach, pt[1] + ofz * reach];
                    let crosses = geom::segments_cross(pt, ray_end, ca, cb_end);
                    let to_mid_d = geom::hypot(mid[0] - pt[0], mid[1] - pt[1]).max(1e-6);
                    let heading_toward =
                        ((mid[0] - pt[0]) * ofx + (mid[1] - pt[1]) * ofz) / to_mid_d > 0.35;
                    if crosses || heading_toward {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Ramp-meter enforcement: releases up to `cars_per_green` vehicles per green cycle
    /// on metered lane `(meter_id, lane_id)` and returns `Some(hold_arc)` for the next
    /// vehicle behind `stop_s` until a green slot opens.
    fn ramp_meter_hold_arc(&mut self, net: &Network, i: usize, time: f64) -> Option<f64> {
        let c = &self.cars[i];
        let lane_id = c.lane;
        let lane = &net.lanes[lane_id as usize];
        let ControlKind::RampMeter { meter_id, stop_offset_m } = lane.control else {
            return None;
        };
        let (cycle_idx, is_green, cars_per_green) = net.ramp_meter_cycle(meter_id, time)?;
        let stop_s = net
            .ramp_meter(meter_id)
            .filter(|m| m.stop_s > 0.0 && m.stop_s <= lane.length)
            .map_or_else(|| (lane.length - stop_offset_m).clamp(0.0, lane.length), |m| m.stop_s);
        let hold_arc = (stop_s - c.len * 0.5).max(0.0);
        // Vehicle already past the ramp meter bar proceeds onto the freeway.
        if c.arc > hold_arc + 0.35 {
            return None;
        }
        let car_id = c.id;
        let car_arc = c.arc;
        let car_speed = c.speed;

        // First check if this car was already released in the current cycle.
        {
            let entry = self
                .meter_releases
                .entry((meter_id, lane_id))
                .or_insert_with(|| (cycle_idx, 0, Vec::new()));
            if entry.0 != cycle_idx {
                entry.0 = cycle_idx;
                entry.1 = 0;
                entry.2.clear();
            }
            if entry.2.contains(&car_id) {
                return None;
            }
            if !is_green || entry.1 >= u32::from(cars_per_green) {
                return Some(hold_arc);
            }
        }
        // Only grant a green release slot when this vehicle is in the front release zone
        // and no earlier unreleased vehicle stands between it and `hold_arc`.
        let release_window = (car_speed * 1.5).max(12.0);
        if hold_arc - car_arc > release_window {
            return Some(hold_arc);
        }
        let released_ids = &self.meter_releases[&(meter_id, lane_id)].2;
        let blocked_by_ahead = self.cars.iter().enumerate().any(|(j, other)| {
            j != i
                && other.lane == lane_id
                && !other.cornering()
                && other.arc > car_arc
                && other.arc <= hold_arc + 0.35
                && !released_ids.contains(&other.id)
        });
        if blocked_by_ahead {
            return Some(hold_arc);
        }
        let entry = self.meter_releases.get_mut(&(meter_id, lane_id)).unwrap();
        entry.1 += 1;
        entry.2.push(car_id);
        None
    }

    /// Don't-block-the-box (`KeepClearBox`) enforcement: returns `Some(hold_arc)` before
    /// entering the box polygon whenever the downstream exit lacks `exit_clearance_m` space.
    fn keep_clear_box_hold_arc(&self, net: &Network, i: usize) -> Option<f64> {
        if net.keep_clear_boxes.is_empty() {
            return None;
        }
        let c = &self.cars[i];
        let lane_id = c.lane;
        let lane = &net.lanes[lane_id as usize];
        let nose = c.len * 0.5;
        let mut best_hold: Option<f64> = None;

        for kcb in &net.keep_clear_boxes {
            if kcb.level_id != lane.level || kcb.polygon_2d.len() < 3 {
                continue;
            }
            let applies = lane.contract_id.is_some_and(|cid| kcb.lane_ids.contains(&cid))
                || (kcb.junction_id.is_some() && kcb.junction_id == lane.contract_junction_id);
            if !applies {
                continue;
            }
            // Never trap a vehicle that has already entered the box polygon.
            if point_in_polygon([self.x[i], self.z[i]], &kcb.polygon_2d) {
                continue;
            }
            let need = kcb.exit_clearance_m.max(c.len + MIN_BUMPER_GAP);
            let chosen_link = lane
                .links
                .get(c.next as usize)
                .filter(|l| l.drivable && l.legal)
                .or_else(|| lane.links.iter().find(|l| l.drivable && l.legal));

            let downstream_exit_space = |exit_lane_id: LaneId| -> f64 {
                let exit_lane = &net.lanes[exit_lane_id as usize];
                let box_exit_s = polyline_polygon_span(&exit_lane.pts, &exit_lane.cum, &kcb.polygon_2d)
                    .map_or(0.0, |(_, b)| b);
                let mut space = f64::INFINITY;
                for (j, other) in self.cars.iter().enumerate() {
                    if j == i || !net.shares_surface(self.surface(i), self.surface(j)) {
                        continue;
                    }
                    if other.lane == exit_lane_id {
                        let rear = other.arc - other.len * 0.5;
                        space = space.min(rear - box_exit_s);
                    }
                }
                for ext in &self.external_obstacles {
                    if ext.fleet_id == Some(c.id) || ext.obstacle.level != exit_lane.level {
                        continue;
                    }
                    let (obs_s, obs_lat) = geom::project_arc(&exit_lane.pts, &exit_lane.cum, ext.obstacle.pos);
                    if obs_lat.abs() <= (exit_lane.width + ext.obstacle.width) * 0.5 + 0.4 {
                        space = space.min(obs_s - ext.obstacle.length * 0.5 - box_exit_s);
                    }
                }
                space
            };

            if let Some((enter_s, leave_s)) = polyline_polygon_span(&lane.pts, &lane.cum, &kcb.polygon_2d) {
                if c.arc + nose > enter_s + 0.25 {
                    continue;
                }
                let mut space = f64::INFINITY;
                for (j, other) in self.cars.iter().enumerate() {
                    if j == i || other.lane != lane_id || other.cornering() {
                        continue;
                    }
                    if other.arc > enter_s {
                        space = space.min((other.arc - other.len * 0.5) - leave_s);
                    }
                }
                for ext in &self.external_obstacles {
                    if ext.fleet_id == Some(c.id) || ext.obstacle.level != lane.level {
                        continue;
                    }
                    let (obs_s, obs_lat) = geom::project_arc(&lane.pts, &lane.cum, ext.obstacle.pos);
                    if obs_s > enter_s && obs_lat.abs() <= (lane.width + ext.obstacle.width) * 0.5 + 0.4 {
                        space = space.min(obs_s - ext.obstacle.length * 0.5 - leave_s);
                    }
                }
                if lane.length - leave_s < need
                    && let Some(link) = chosen_link
                {
                    let exit_avail = (lane.length - leave_s).max(0.0) + downstream_exit_space(link.to);
                    space = space.min(exit_avail);
                }
                if space < need {
                    let hold = (enter_s - nose - 0.35).max(0.0);
                    best_hold = Some(best_hold.map_or(hold, |h| h.min(hold)));
                }
            } else if let Some(link) = chosen_link {
                // Trimmed-mouth junction keep-clear box sitting immediately beyond `lane.end_node`.
                let space = downstream_exit_space(link.to);
                if space < need {
                    let hold = (lane.length - nose - 0.35).max(0.0);
                    best_hold = Some(best_hold.map_or(hold, |h| h.min(hold)));
                }
            }
        }
        best_hold
    }

    /// Curb-side turn cyclist yielding (CVC §21717 / worldwide equivalent):
    /// a motor vehicle making a curb-side turn (Right in RHT, Left in LHT) yields to
    /// approaching or crossing cyclists on adjacent `BikeOnly` lanes (including two-way
    /// Class IV contraflow cyclists) until the cyclist clears the turn path.
    fn cyclist_curb_turn_conflict(&self, net: &Network, i: usize) -> bool {
        let c = &self.cars[i];
        if crate::bikes::is_bicycle(c.kind) || c.next == NO_LINK {
            return false;
        }
        let lane = &net.lanes[c.lane as usize];
        let Some(link) = lane.links.get(c.next as usize) else { return false };
        if link.movement != net.driving_side.curb_turn() {
            return false;
        }
        let remaining = lane.length - c.arc;
        let car_clear_time = remaining / c.speed.max(2.0) + 3.0;
        let end_pos = *lane.pts.last().unwrap_or(&net.nodes[lane.end_node as usize].pos);
        let lane_dir = {
            let n = lane.pts.len();
            let (dx, dz) = (lane.pts[n - 1][0] - lane.pts[n - 2][0], lane.pts[n - 1][1] - lane.pts[n - 2][1]);
            let l = dx.hypot(dz).max(1e-6);
            [dx / l, dz / l]
        };
        for (j, other) in self.cars.iter().enumerate() {
            if j == i || !crate::bikes::is_bicycle(other.kind) {
                continue;
            }
            let bike_lane = &net.lanes[other.lane as usize];
            if bike_lane.level != lane.level {
                continue;
            }
            if other.cornering() {
                let from_lane = &net.lanes[other.corner_from as usize];
                let d_box = geom::hypot(self.x[j] - end_pos[0], self.z[j] - end_pos[1]);
                if from_lane.end_node == lane.end_node
                    || from_lane.segment == lane.segment
                    || d_box <= lane.width + bike_lane.width + 10.0
                {
                    return true;
                }
                continue;
            }
            if bike_lane.role != geom::LaneRole::BikeOnly {
                continue;
            }
            let bike_end = *bike_lane.pts.last().unwrap_or(&net.nodes[bike_lane.end_node as usize].pos);
            let bike_dir = {
                let n = bike_lane.pts.len();
                let (dx, dz) = (bike_lane.pts[n - 1][0] - bike_lane.pts[n - 2][0], bike_lane.pts[n - 1][1] - bike_lane.pts[n - 2][1]);
                let l = dx.hypot(dz).max(1e-6);
                [dx / l, dz / l]
            };
            let aligned = lane_dir[0] * bike_dir[0] + lane_dir[1] * bike_dir[1];
            let end_near = geom::hypot(bike_end[0] - end_pos[0], bike_end[1] - end_pos[1])
                <= lane.width + bike_lane.width + 6.0;
            // Same approach (with-flow, matching node OR offset same-corridor/segment bikeway).
            let with_flow = aligned > 0.5
                && (bike_lane.end_node == lane.end_node || bike_lane.segment == lane.segment || end_near);
            // Contraflow two-way bikeway approaching the same intersection.
            let contraflow = aligned < -0.5
                && (bike_lane.segment == lane.segment || bike_lane.start_node == lane.end_node || end_near);
            if with_flow {
                let bike_rem = (bike_lane.length - other.arc).max(0.0);
                let conflict_reach = (other.speed.max(3.5) * car_clear_time).max(16.0);
                if bike_rem <= conflict_reach {
                    return true;
                }
            } else if contraflow {
                let d_node = geom::hypot(self.x[j] - end_pos[0], self.z[j] - end_pos[1]);
                if d_node <= 16.0 {
                    return true;
                }
            }
        }
        false
    }

    /// Check the approaching driver's curb-side turn (Right in RHT, Left in LHT)
    /// before claiming space. If the original turn is blocked, try a wider outer
    /// exit lane on the same receiving segment. Returns true when the driver must wait.
    fn check_curb_turn_approach(&mut self, net: &Network, i: usize, dt: f64) -> bool {
        let c = &self.cars[i];
        let current = c.next as usize;
        let lane = &net.lanes[c.lane as usize];
        let curb_turn = net.driving_side.curb_turn();
        let Some(link) = lane.links.get(current).filter(|l| l.movement == curb_turn) else { return false };
        let Some(plan) = &link.plan else { return false };
        let remaining = lane.length - c.arc;
        let hold = match lane.control {
            ControlKind::Signal { stop_offset_m, bar_depth_m, .. } => {
                let bar = stop_offset_m + bar_depth_m * 0.5 + c.len / 2.0;
                lane.hold_for(c.kind).max(bar).min(lane.length)
            }
            _ => lane.hold_for(c.kind),
        };
        let claim_range = hold.max(plan.entry_setback) + (c.speed * c.speed / (2.0 * APPROACH_COMFORT_DECEL)).max(2.0) + c.speed * dt + 0.1;
        if c.claim_node == lane.end_node || remaining > claim_range
            || self.leader_gap[i] < remaining || self.turn_path_clear(net, i, current)
        {
            return false;
        }
        let target = &net.lanes[link.to as usize];
        let [x0, z0] = target.pts[0];
        let [x1, z1] = target.pts[1];
        let side_sign = net.driving_side.sign();
        // Positive toward the wider/outer side of a curb-side turn (+left in RHT, +right in LHT).
        let outward = |to: LaneId| {
            let [x, z] = net.lanes[to as usize].pts[0];
            ((x - x0) * (z1 - z0) - (z - z0) * (x1 - x0)) * side_sign
        };
        let alternative = lane.links.iter().enumerate().filter(|(_, other)| {
            let out = &net.lanes[other.to as usize];
            other.movement == link.movement && out.segment == target.segment
                && out.allows_vehicle(u16::from(c.kind), c.len, c.wid) && outward(other.to) > 0.0
        }).max_by(|(_, a), (_, b)| outward(a.to).total_cmp(&outward(b.to)));
        if let Some((index, other)) = alternative {
            if link.legal && other.legal && other.drivable
                && (target.terminus || !net.lanes[other.to as usize].terminus)
                && self.first_on_lane(other.to, i).is_none()
                && net.movement_index(lane.end_node, c.lane, index as u16)
                    .is_some_and(|m| self.box_compatible(net, lane.end_node, m, i))
                && self.turn_path_clear(net, i, index)
            {
                self.cars[i].next = index as u16;
                return false;
            }
        }
        true
    }

    /// Test the planned sweep against nearby bodies, including how far a
    /// moving body may travel under service braking during a new reservation.
    fn turn_path_clear(&self, net: &Network, i: usize, ix: usize) -> bool {
        let c = &self.cars[i];
        let lane = &net.lanes[c.lane as usize];
        let Some(p) = lane.links[ix].plan.as_ref() else { return true };
        let remaining = lane.length - c.arc;
        let late;
        let plan = if remaining < p.entry_setback - 1e-6 {
            late = net.plan_from_arc(c.lane, ix, c.arc);
            let Some(plan) = &late else { return false };
            plan
        } else {
            p
        };
        let Some(grid) = &self.grid else { return true };
        let exit = &net.lanes[lane.links[ix].to as usize];
        let surface = CornerSurface::new(lane, exit, plan);
        let (len, wid) = (c.len, c.wid);
        let motion = MovementPose::new(lane, exit, plan, len);
        let (x0, z0, _) = motion.at(0.0);
        let release = (exit.length - plan.exit_arc).clamp(0.0, len / 2.0 + CLAIM_RELEASE_MARGIN_M);
        let total = plan.arc_len + release;
        let query_radius = total + len * 0.5 + f64::from(PRESENTED_LENGTH[3]) + CROSS_LOOK_MIN;
        // A corner of the body moves farther than its centre on a turn.
        // Use the outer corner's radius to set the sampling density for
        // the tail swing, especially on long vehicles.
        let steps_per_metre = if plan.kind == PlanKind::Arc {
            (1.0 + len.hypot(wid) / (2.0 * plan.radius)) / JUNCTION_SWEEP_STEP_M
        } else {
            1.0 / JUNCTION_SWEEP_STEP_M
        };
        let count = ((total * steps_per_metre).ceil() as usize).max(1);
        let mut clear = true;
        grid.query(x0 - query_radius, z0 - query_radius, x0 + query_radius, z0 + query_radius, |j| {
            let j = j as usize;
            if !clear || j == i || self.cars[j].lane == c.lane
                || (!self.surface_y[j].is_finite() && self.level[j] != lane.level && self.level[j] != exit.level)
            {
                return;
            }
            let o = &self.cars[j];
            let (ol, ow) = (o.len, o.wid);
            let (ox, oz, oy) = (self.x[j], self.z[j], self.yaw[j]);
            let braking = o.speed * o.speed / (2.0 * APPROACH_COMFORT_DECEL);
            let radius = len.hypot(wid) * 0.5 + ol.hypot(ow) * 0.5 + braking;
            if geom::hypot(ox - x0, oz - z0) > radius + total {
                return;
            }
            for s in 0..=count {
                let d = total * s as f64 / count as f64;
                let (x, z, yaw) = motion.at(d);
                if net.shares_surface(surface.along(lane, exit, plan, [x, z], d), self.surface(j))
                    && geom::hypot(x - ox, z - oz) <= radius
                    && cross_corridor_gap(ox, oz, oy, ol, ow, x, z, yaw, len, wid, braking).is_some()
                {
                    clear = false;
                    return;
                }
            }
        });
        clear
    }

    /// Limit an approach to the start of a nearby vehicle's reserved sweep.
    /// As the holder advances, the space behind its tail becomes available again.
    fn reserved_turn_gap(&self, net: &Network, i: usize) -> f64 {
        let c = &self.cars[i];
        let lane = &net.lanes[c.lane as usize];
        let remaining = lane.length - c.arc;
        let look = cross_lookahead(c.speed).min(remaining);
        let approach_reach = lane.hold_for(c.kind) + look;
        let Some(s) = self.slot(lane.end_node) else { return f64::INFINITY };
        let slot = &self.claims[s];
        let node = &net.nodes[lane.end_node as usize];
        let mut gap = f64::INFINITY;
        for k in 0..slot.n as usize {
            let j = slot.car[k] as usize;
            if j == i {
                continue;
            }
            let o = &self.cars[j];
            if geom::obb_penetration(
                (self.x[i], self.z[i], self.yaw[i], c.len, c.wid),
                (self.x[j], self.z[j], self.yaw[j], o.len, o.wid),
            ) > 0.0 && self.overlap_escape[i]
            {
                continue;
            }
            let (from, ix) = node.movements[slot.movement[k] as usize];
            let approach = &net.lanes[from as usize];
            let link = &approach.links[ix as usize];
            if from == c.lane || link.movement != net.driving_side.curb_turn() || (!o.cornering() && o.lane != from) {
                continue;
            }
            let exit = &net.lanes[link.to as usize];
            let alongside = lane.level == approach.level && lane.segment == approach.segment && remaining <= approach_reach;
            // A long body turning into its receiving road can sweep over
            // that road's opposing approach, even with a distinct lane.
            let opposite_exit = lane.level == exit.level && lane.segment == exit.segment;
            if !alongside && !opposite_exit {
                continue;
            }
            let progress = if o.cornering() { o.corner_s } else { 0.0 };
            let plan = if o.cornering() { o.corner_plan(net) } else { link.plan.as_ref() };
            let Some(plan) = plan else { continue };
            let (len, wid) = (o.len, o.wid);
            if !alongside && remaining > approach_reach + plan.exit_arc + len / 2.0 {
                continue;
            }
            let motion = MovementPose::new(approach, exit, plan, len);
            let tail = plan.arc_len - progress;
            let n = ((tail / JUNCTION_SWEEP_STEP_M).ceil() as usize).max(1);
            for j in 0..=n {
                let (x, z, yaw) = motion.at(progress + tail * j as f64 / n as f64);
                if let Some(hit) = cross_corridor_gap(
                    self.x[i], self.z[i], self.yaw[i], c.len, c.wid, x, z, yaw, len, wid, look,
                ) {
                    gap = gap.min(hit);
                }
            }
        }
        gap
    }

    /// Opposing traffic close enough to conflict gets the approach before a
    /// permissive left turn. Cars held at red and cars behind a leader wait.
    fn opposing_traffic(&self, ctx: &StepCtx, i: usize, movement: usize) -> bool {
        let net = ctx.net;
        let lane = &net.lanes[self.cars[i].lane as usize];
        let ends = |lane: &crate::network::Lane| {
            let [a, b] = [lane.pts[lane.pts.len() - 2], lane.pts[lane.pts.len() - 1]];
            [b[0] - a[0], b[1] - a[1]]
        };
        let [dx, dz] = ends(lane);
        net.nodes[lane.end_node as usize].incoming.iter().any(|&other| {
            if other == self.cars[i].lane {
                return false;
            }
            let approach = &net.lanes[other as usize];
            let [ox, oz] = ends(approach);
            if approach.level != lane.level || dx * ox + dz * oz >= -0.5 * geom::hypot(dx, dz) * geom::hypot(ox, oz) {
                return false;
            }
            if let ControlKind::Signal { junction, axis, .. } = approach.control {
                if net.junctions[junction as usize].aspect_at(axis as usize, ctx.time) != GREEN {
                    return false;
                }
            }
            if let ControlKind::RailGate { crossing_id, .. } = approach.control
                && net.rail_gate_closed(crossing_id, ctx.time)
            {
                return false;
            }
            if let ControlKind::RampMeter { meter_id, .. } = approach.control
                && net.ramp_meter_cycle(meter_id, ctx.time).is_some_and(|(_, g, _)| !g)
            {
                return false;
            }
            let Some(j) = self.last_on_lane(other) else { return false };
            let c = &self.cars[j];
            if c.lane != other || c.cornering()
                || (c.speed <= STALL_SPEED_MS && c.gridlock_stall >= CROSS_STALL_S)
                || (matches!(approach.control, ControlKind::Stop { enforced: true, .. } | ControlKind::MappedStop { .. }) && !c.stop_released)
            {
                return false;
            }
            let distance = approach.length - c.arc;
            if distance > approach.hold_for(c.kind) + TURN_APPROACH_M + c.speed * c.speed / (2.0 * APPROACH_COMFORT_DECEL) {
                return false;
            }
            let curb_turn = net.driving_side.curb_turn();
            approach.links.iter().enumerate().any(|(k, l)| {
                (c.next == NO_LINK || c.next as usize == k)
                    && l.legal && l.drivable && (l.movement == Movement::Through || l.movement == curb_turn)
                    && net.movement_index(lane.end_node, other, k as u16)
                        .is_some_and(|m| net.movements_conflict(lane.end_node, movement, m))
            })
        })
    }

    /// Bound movement along a straight join and its receiving lane. The next
    /// junction's controls and reservation are evaluated on the lane step.
    fn straight_advance(&self, net: &Network, i: usize, to: LaneId, exit: f64, arc: f64, mut advance: f64) -> f64 {
        let c = &self.cars[i];
        let lane = &net.lanes[to as usize];
        if arc + advance > exit {
            let nose = c.len / 2.0;
            let control_hold = match lane.control {
                ControlKind::Signal { stop_offset_m, bar_depth_m, .. }
                | ControlKind::MappedStop { stop_offset_m, bar_depth_m, .. } => {
                    stop_offset_m + bar_depth_m * 0.5 + nose
                }
                ControlKind::Stop { enforced: true, .. } => {
                    net.stop_offset(to) + nose
                }
                ControlKind::RailGate { stop_offset_m, .. } => {
                    stop_offset_m + nose
                }
                _ => 0.0,
            };
            let hold = if lane.terminus { nose + 1.8 } else { lane.hold_for(c.kind) };
            let setback = lane.links.iter().filter(|link| link.drivable).filter_map(|link| link.plan.as_ref())
                .fold(hold.max(control_hold), |setback, plan| setback.max(plan.entry_setback));
            let limit = (lane.length - setback).clamp(exit, lane.length);
            advance = advance.min((limit - arc).max(0.0));
        }
        let start = self.order.partition_point(|e| (e.0 >> 32) < to as u64);
        for &(key, j) in &self.order[start..] {
            if key >> 32 != to as u64 {
                break;
            }
            let other = &self.cars[j as usize];
            if j as usize != i && other.lane == to && other.arc >= arc {
                let room = other.arc - arc - (c.len + other.len) / 2.0 - MIN_BUMPER_GAP;
                advance = advance.min(room.max(0.0));
            }
        }
        advance
    }

    /// `beginCorner`: commit to the movement. A corner reached past its
    /// memoised entry is re-planned from where the car stands
    /// (`cornerFilletAt`); one that cannot be re-planned is refused.
    fn begin_corner(&mut self, net: &Network, i: usize, to: LaneId, to_entry: f64, advance: f64, dt: f64) -> bool {
        let c = &self.cars[i];
        if !net.lanes[to as usize].allows_vehicle(u16::from(c.kind), c.len, c.wid) {
            return false;
        }
        let from = c.lane;
        let link_index = c.next;
        let lane = &net.lanes[from as usize];
        let memo = lane.links[link_index as usize].plan.as_ref();
        let remaining = lane.length - c.arc;
        let replan = match memo {
            Some(p) if remaining < p.entry_setback - 1e-6 => match net.plan_from_arc(from, link_index as usize, c.arc) {
                Some(r) => Some(Box::new(r)),
                None => return false,
            },
            _ => None,
        };
        if replan.is_some() {
            self.stats.late_corners += 1;
        }
        let plan = replan.as_deref().or(memo);
        let (arc_len, exit, kind) = plan.map_or((0.5, 0.0, PlanKind::Line), |p| (p.arc_len, p.exit_arc, p.kind));
        let measured = plan.is_some_and(Plan::is_measured_short_line);
        let lead = (advance - to_entry).max(0.0);
        let progress = if measured {
            self.straight_advance(net, i, to, exit, exit - arc_len, lead)
        } else if arc_len == 0.0 {
            lead
        } else {
            lead.min(arc_len)
        };
        let c = &mut self.cars[i];
        c.corner_replan = replan;
        c.claim_exit = exit;
        c.corner_from = from;
        c.corner_link = link_index;
        c.corner_s = progress;
        c.lane = to;
        c.arc = exit - (arc_len - c.corner_s);
        c.next = NO_LINK;
        c.max_speed = net.lanes[to as usize].max_speed * c.pace;
        c.stop_released = false;
        c.stop_hold = 0.0;
        c.stop_arrival = None;
        if measured {
            let moved = to_entry + progress;
            c.travelled += moved;
            if progress < lead {
                c.speed = c.speed.min(moved / dt);
                c.braking = true;
            }
        } else {
            c.travelled += lead;
        }
        if kind == PlanKind::Line && arc_len <= progress {
            self.finish_corner(net, i);
        }
        true
    }

    fn finish_corner(&mut self, net: &Network, i: usize) {
        let c = &self.cars[i];
        let was_passing = c.passing();
        let (arc_len, exit) = c.corner_plan(net).map_or((0.5, 0.0), |p| (p.arc_len, p.exit_arc));
        let c = &mut self.cars[i];
        c.arc = (exit + (c.corner_s - arc_len).max(0.0)).min(net.lanes[c.lane as usize].length);
        c.corner_from = NONE;
        c.corner_link = NO_LINK;
        c.corner_s = 0.0;
        c.corner_replan = None;
        c.turn_side = 0;
        if !was_passing {
            c.intended_movement = None;
        }
    }

    fn step_corner(&mut self, ctx: &StepCtx, i: usize, dt: f64) {
        self.tick_claim_stall(i, dt);
        let c = &self.cars[i];
        let net = ctx.net;
        let freeway = geom::freeway(&net.lanes[c.corner_from as usize].highway)
            && geom::freeway(&net.lanes[c.lane as usize].highway);
        let passing = c.passing();
        let mut ceiling = if freeway || passing { c.max_speed } else { LOCAL_CORNER_SPEED_MPS };
        if self.overlap_escape[i] {
            ceiling = ceiling.min(CROSS_CREEP_SPEED);
        }
        if let Some(gap) = net.following_time_gap_s.filter(|_| freeway) {
            let clearance = self.leader_gap[i] - (c.len + self.leader_len[i]) / 2.0;
            ceiling = ceiling.min((clearance - FOLLOW_SETTLE_GAP).max(0.0) / gap);
        }
        let (arc_len, mut cap, exit) = c.corner_plan(net).map_or((0.5, ceiling, 0.0), |p| {
            (p.arc_len, ceiling.min(p.speed_cap.max(1.2)), p.exit_arc)
        });
        if net.bend_braking {
            let exit_target = net.lanes[c.lane as usize].bend_speed_target(exit, c.len, cap);
            if exit_target < cap {
                let approach = (arc_len - c.corner_s).max(0.0);
                cap = cap.min((exit_target * exit_target + 2.0 * APPROACH_COMFORT_DECEL * approach).sqrt());
            }
        }
        let mut speed = c.speed;
        if speed < cap {
            speed = cap.min(speed + ACCEL * dt);
        } else if speed > cap {
            speed = cap.max(speed - DECEL * dt);
        }
        // A car on the arc brakes only to avoid contact (`CROSS_CREEP_GAP`).
        let cg = self.cross_gap[i];
        if cg.is_finite() {
            let safe = (cg - CROSS_CREEP_GAP).max(0.0);
            let s = (2.0 * FOLLOW_DECEL * safe).sqrt();
            if s < speed {
                speed = s.max(speed - DECEL * dt);
            }
            if safe <= 0.0 || speed * dt > safe {
                speed = 0.0;
            }
        }
        // Following through the arc.
        let lg = self.leader_gap[i];
        if lg.is_finite() {
            let room = lg - (c.len + self.leader_len[i]) / 2.0 - MIN_BUMPER_GAP;
            let s = (2.0 * FOLLOW_DECEL * room.max(0.0)).sqrt();
            if s < speed {
                speed = s.max(speed - DECEL * dt);
            }
            if room <= 0.0 {
                speed = 0.0;
            }
        }
        let pg = self.person_gap[i];
        let base_decel = kind_decel(c.kind);
        if pg.is_finite() {
            let clear = (pg - PERSON_STOP_MARGIN_M).max(0.0);
            let t = if clear <= 0.05 { 0.0 } else { (2.0 * PERSON_DECEL * clear).sqrt() };
            let decel = if speed > 0.2 && clear < speed * speed / (2.0 * base_decel) {
                ABS_EMERGENCY_DECEL.max(base_decel)
            } else {
                base_decel
            };
            if t < speed {
                speed = t.max(speed - decel * dt);
            }
            if t <= 0.02 && speed < 0.06 {
                speed = 0.0;
            }
        }
        // Permissive-turn exit crosswalk & crossbike yielding during a corner sweep.
        let ch = self.crossing_hold[i];
        if !passing && ch.is_finite() && ch < 20.0 {
            let t = if ch <= 0.3 { 0.0 } else { (2.0 * PERSON_DECEL * ch).sqrt() };
            if t < speed {
                speed = t.max(speed - base_decel * dt);
            }
            if t <= 0.02 && speed < 0.06 {
                speed = 0.0;
            }
        }
        if !passing && self.crossbike_turn_conflict(net, i) {
            speed = (speed - base_decel * dt).max(0.0);
        }
        let mut advance = (speed * dt).min(self.physical_advance.get(i).copied().unwrap_or(f64::INFINITY));
        if passing {
            advance = advance.min((lg - (c.len + self.leader_len[i]) / 2.0 - MIN_BUMPER_GAP).max(0.0));
        }
        if c.corner_plan(net).is_some_and(Plan::is_measured_short_line) {
            let room = (lg - (c.len + self.leader_len[i]) / 2.0 - MIN_BUMPER_GAP).max(0.0);
            let clear = self.straight_advance(net, i, c.lane, exit, c.arc, advance.min(room));
            if clear < advance {
                advance = clear;
                speed = speed.min(advance / dt);
            }
        }
        let c = &mut self.cars[i];
        c.braking = speed < 0.05 || speed < c.speed;
        c.speed = speed;
        c.corner_s += advance;
        c.travelled += advance;
        c.arc = exit - (arc_len - c.corner_s);
        if c.corner_s >= arc_len - 1e-9 {
            self.finish_corner(net, i);
        }
    }

    /// After every car has moved: a claim is held until the car has carried its
    /// whole presented body clear of the movement's exit.
    pub fn settle_claims(&mut self, net: &Network) {
        for i in 0..self.cars.len() {
            let c = &self.cars[i];
            if c.claim_node == NONE || c.cornering() {
                continue;
            }
            if c.claim_node != net.lanes[c.lane as usize].end_node && c.arc - c.len / 2.0 > c.claim_exit + CLAIM_RELEASE_MARGIN_M {
                self.release_claim(i);
            }
        }
    }

    /// The walking step uses the positions after vehicles move or respawn.
    /// Reuse the conflict grid now that vehicle sensing is done for this step.
    pub(crate) fn index_walker_obstacles(&mut self) -> f64 {
        let grid = self.grid.get_or_insert_with(|| Grid::new(CROSS_CELL_M));
        grid.build(&self.x, &self.z, CROSS_CELL_M, |i| self.level[i] == 0);
        self.cars.iter().zip(&self.level).filter(|(_, level)| **level == 0)
            .map(|(car, _)| car.len.hypot(car.wid) / 2.0)
            .fold(0.0, f64::max)
    }

    pub(crate) fn walker_obstacle_grid(&self) -> Option<&Grid> {
        self.grid.as_ref()
    }

    /// The resident network changed (tiles streamed in or out): node movement
    /// tables and link indices were rebuilt, so every claim and every chosen
    /// exit is dropped and re-decided; a car mid-corner keeps its movement if
    /// the link still exists and is set down on its exit lane if not.
    pub fn network_changed(&mut self, net: &Network) {
        self.claims.clear();
        self.sweep_conflicts.clear();
        self.meter_releases.clear();
        for i in 0..self.cars.len() {
            let c = &mut self.cars[i];
            c.claim_node = NONE;
            c.next = NO_LINK;
            if c.cornering() {
                let from = &net.lanes[c.corner_from as usize];
                if c.passing() && from.alive && net.lanes[c.lane as usize].alive {
                    self.write_pose(net, i);
                    continue;
                }
                match from.links.iter().position(|l| l.to == c.lane) {
                    Some(k) if from.alive && net.lanes[c.lane as usize].alive => c.corner_link = k as u16,
                    _ => {
                        c.corner_from = NONE;
                        c.corner_link = NO_LINK;
                        c.corner_replan = None;
                        c.arc = c.arc.max(0.0);
                    }
                }
            }
            self.write_pose(net, i);
        }
    }

    pub fn aspect_name(a: u8) -> &'static str {
        match a {
            RED => "red",
            YELLOW => "yellow",
            GREEN => "green",
            _ => "?",
        }
    }
}

/// `crossConflictYieldsTo(car, other)`.
fn yields_to(c: &Car, o: &Car) -> bool {
    if c.speed <= 0.5 && o.speed <= 0.5 {
        return priority_yields(c, o);
    }
    if o.speed <= 0.5 {
        return true;
    }
    if c.speed <= 0.5 && o.speed > 0.5 {
        return false;
    }
    priority_yields(c, o)
}

fn priority_yields(c: &Car, o: &Car) -> bool {
    if c.cornering() != o.cornering() {
        // A vehicle already mid-corner inside the junction box clears first so
        // non-cornering approaches yielding via `o_obstructing_box` never enter
        // an asymmetric mutual deadlock with a cornering vehicle.
        return o.cornering();
    }
    let mine = (c.claim_node != NONE) as i32;
    let theirs = (o.claim_node != NONE) as i32;
    if mine != theirs {
        return theirs > mine;
    }
    o.id < c.id
}

#[cfg(test)]
mod behavior_tests;

#[cfg(test)]
mod right_turn_tests {
    use super::*;

    #[test]
    fn adjacent_buses_clear_folsom_at_fourth() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let source = crate::native::load(&paths).unwrap();
        let [x, z] = eo_data::groundscale::plan([1539.0, -366.0]);
        let tiles = source.resident_tiles(x, z, 600.0);
        let mut net = Network::new(source.timing.clone());
        net.add(source.build(&tiles));
        let through = net.lane_by_key("n419633751:0-forward-1").unwrap();
        let turning = net.lane_by_key("n419633751:0-forward-2").unwrap();
        let original = net.lane_by_key("n397145255:0-forward-4").unwrap();
        let curb = net.lane_by_key("n397145255:0-forward-1").unwrap();
        let straight = net.lane_by_key("n255168047:0-forward-1").unwrap();

        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(78);
        let grid = Grid::new(PERSON_CELL_M);
        // Both buses start at their recorded positions, with the through bus
        // stopped and the turning bus moving toward the original tangent.
        for (i, (id, lane, exit, arc, speed)) in [
            (54, through, straight, 51.37119448527577, 0.0),
            (72, turning, original, 58.26730223179189, 4.098780306383839),
        ].into_iter().enumerate() {
            // the arcs were recorded on the 1.25 ground plan; a lane's length follows the plan
            let arc = arc * eo_data::groundscale::scale() / 1.25;
            assert!(fleet.spawn(&net, &[lane], &mut rng, 1));
            let c = &mut fleet.cars[i];
            c.id = id;
            c.kind = 3;
            (c.len, c.wid) = presented(c.kind);
            c.pace = driver_pace(id, 1, DRIVER_PACE_MIN, DRIVER_PACE_SPAN);
            fleet.place(&net, i, lane, arc, speed);
            fleet.cars[i].next = net.lanes[lane as usize].links.iter().position(|link| link.to == exit).unwrap() as u16;
        }

        let mut completed = [false; 2];
        for step in 0..3600 {
            let ctx = StepCtx {
                net: &net,
                time: 80.2 + step as f64 * FIXED_STEP_S,
                seed_int: 1,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet.sense(&net, &[], &[], &grid, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
            assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "bus overlap at {:.2} s", ctx.time);
            for (i, exit) in [straight, curb].into_iter().enumerate() {
                completed[i] |= fleet.cars[i].lane == exit && !fleet.cars[i].cornering();
            }
            if completed == [true; 2] {
                break;
            }
        }
        assert_eq!(completed, [true; 2], "the through bus and right-turning bus must both clear the junction");
        assert_eq!(fleet.stats.red_entries, 0);
    }
}

#[cfg(test)]
mod freeway_tests {
    use super::*;
    use crate::geom::LaneRole;
    use crate::network::{LaneBuild, NetworkBuild};
    use crate::standards::{SignalTiming, Standards};

    fn speed_zone_network() -> Network {
        let standards = Standards::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
        let lane = |key: &str, highway: &str, start: f64, end: f64, posted: &str| LaneBuild {
            key: key.into(),
            segment: key.into(),
            street: key.into(),
            highway: highway.into(),
            role: LaneRole::Through,
            painted_through_mapped: false,
            width: 3.6,
            points: vec![[start, 0.0], [end, 0.0]],
            start_node: [start, 0.0],
            end_node: [end, 0.0],
            max_speed: geom::autonomous_speed(highway, posted, None, ""),
            control: ControlKind::None,
            outgoing: None,
            legal: None,
            tile: None,
            level: 0,
        };
        net.add(NetworkBuild {
            lanes: vec![
                lane("main", "motorway", -240.0, 0.0, "45 mph"),
                lane("exit", "motorway_link", 0.0, 240.0, "35 mph"),
            ],
            following_time_gap_s: Some(standards.metric("following-time-gap").unwrap()),
            ..Default::default()
        });
        net
    }

    #[test]
    fn car_brakes_before_a_bend_without_a_lane_transition() {
        let standards = Standards::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
        let cruise = geom::autonomous_speed("service", "15 mph", None, "");
        let bend = 40.0;
        net.add(NetworkBuild {
            lanes: vec![LaneBuild {
                key: "bent-service-road".into(), segment: "service-road".into(), street: "service-road".into(),
                highway: "service".into(), role: LaneRole::Through, painted_through_mapped: false,
                width: 3.8, points: vec![[0.0, 0.0], [0.0, bend], [100.0, bend]],
                start_node: [0.0, 0.0], end_node: [100.0, bend], max_speed: cruise,
                control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
            }],
            continuous_lane_heading: true,
            bend_braking: true,
            ..Default::default()
        });
        let lane = net.lane_by_key("bent-service-road").unwrap();
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(7);
        assert!(fleet.spawn(&net, &[lane], &mut rng, 7));
        fleet.place(&net, 0, lane, 25.0, cruise);
        fleet.cars[0].max_speed = cruise;
        let half = fleet.cars[0].len / 2.0;
        let grid = Grid::new(PERSON_CELL_M);
        let mut braked_before_body_reached_bend = false;
        let mut crossed_apex = false;
        for step in 0..480 {
            let ctx = StepCtx {
                net: &net, time: step as f64 * FIXED_STEP_S, seed_int: 7, homing_focus: None,
                visible: &|_, _| true, landing_clear: &|_| true,
            };
            fleet.sense(&net, &[], &[], &grid, &[]);
            let previous_speed = fleet.cars[0].speed;
            let previous_arc = fleet.cars[0].arc;
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            let car = &fleet.cars[0];
            assert_eq!(car.lane, lane);
            assert!((previous_speed - car.speed) <= DECEL * FIXED_STEP_S + 1e-6);
            braked_before_body_reached_bend |= car.arc + half < bend && car.braking;
            if previous_arc < bend && car.arc >= bend {
                crossed_apex = true;
                // The step read the radius at its previous position, before
                // moving across the apex.
                let offset = previous_arc - bend;
                let radius = (half + offset * offset / half).max(TURN_RADIUS_MIN);
                let expected = (TURN_LATERAL_ACCEL * radius).sqrt();
                assert!((car.speed - expected).abs() < 1e-6, "{} m/s at the bend", car.speed);
            }
        }
        assert!(braked_before_body_reached_bend && crossed_apex);
        assert!(fleet.cars[0].arc > bend + half && (fleet.cars[0].speed - cruise).abs() < 1e-6);
    }

    #[test]
    fn freeway_transition_brakes_for_the_receiving_lane() {
        let net = speed_zone_network();
        let main = net.lane_by_key("main").unwrap();
        let exit = net.lane_by_key("exit").unwrap();
        assert_eq!(net.lanes[main as usize].max_speed, 45.0 * METRES_PER_SECOND_PER_MPH);
        assert_eq!(net.lanes[exit as usize].max_speed, 35.0 * METRES_PER_SECOND_PER_MPH);
        assert_eq!(geom::autonomous_speed("primary", "35 mph", None, ""), AUTONOMOUS_TRAFFIC_CEILING_MPS);
        assert_eq!(geom::autonomous_speed("motorway", "", None, ""), AUTONOMOUS_TRAFFIC_CEILING_MPS);

        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(7);
        assert!(fleet.spawn(&net, &[main], &mut rng, 7));
        let main_speed = net.lanes[main as usize].max_speed * fleet.cars[0].pace;
        let exit_speed = net.lanes[exit as usize].max_speed * fleet.cars[0].pace;
        fleet.place(&net, 0, main, 130.0, main_speed);
        let grid = Grid::new(PERSON_CELL_M);
        let mut slowed_before_entry = false;
        for step in 0..480 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 7,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet.sense(&net, &[], &[], &grid, &[]);
            let previous = fleet.cars[0].speed;
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            let car = &fleet.cars[0];
            assert!(previous - car.speed <= DECEL * FIXED_STEP_S + 1e-6);
            slowed_before_entry |= car.lane == main && car.speed < main_speed - 0.5;
            assert!(car.lane != exit || (car.speed - exit_speed).abs() <= 0.1);
        }
        assert!(slowed_before_entry);
        assert_eq!(fleet.cars[0].lane, exit);
    }

    #[test]
    fn freeway_follower_brakes_for_the_sourced_time_gap() {
        let net = speed_zone_network();
        let lane = net.lane_by_key("main").unwrap();
        let gap = net.following_time_gap_s.unwrap();
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(7);
        assert!(fleet.spawn(&net, &[lane], &mut rng, 7));
        fleet.place(&net, 0, lane, 85.0, 14.0);
        fleet.cars[0].max_speed = 14.0;
        assert!(fleet.spawn(&net, &[lane], &mut rng, 7));
        fleet.place(&net, 1, lane, 55.0, 14.0);
        let grid = Grid::new(PERSON_CELL_M);
        for step in 0..240 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 7,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet.sense(&net, &[], &[], &grid, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            assert!(fleet.cars.iter().all(|c| c.lane == lane && !c.cornering()));
        }
        let (leader, follower) = (&fleet.cars[0], &fleet.cars[1]);
        let clearance = leader.arc - follower.arc - (leader.len + follower.len) / 2.0;
        assert!(follower.speed < leader.speed);
        assert!(clearance >= follower.speed * gap, "{clearance:.1} m at {:.1} m/s", follower.speed);
    }
}

#[cfg(test)]
mod level_tests {
    //! Two lanes crossing at one point (x = 0, z = 0) with no node between
    //! them, as a deck crosses a street: on different structure levels the
    //! cars on them never block or see each other; on one level they do.

    use super::*;
    use crate::geom::{LaneRole, P2};
    use crate::network::{LaneBuild, NetworkBuild, TileKey};
    use crate::standards::{SignalTiming, Standards};

    fn crossing_at(upper: i8, heights: Option<[f64; 2]>) -> Network {
        let standards = Standards::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
        let lane = |key: &str, pts: Vec<P2>, level: i8| LaneBuild {
            key: key.into(),
            segment: key.into(),
            street: key.into(),
            highway: "primary".into(),
            role: LaneRole::Through,
            painted_through_mapped: false,
            width: 3.5,
            start_node: pts[0],
            end_node: *pts.last().unwrap(),
            points: pts,
            max_speed: 13.0,
            control: ControlKind::None,
            outgoing: None,
            legal: None,
            tile: Some(TileKey { x: 0, z: 0 }),
            level,
        };
        net.add(NetworkBuild {
            tiles: vec![TileKey { x: 0, z: 0 }],
            lanes: vec![lane("street", vec![[-200.0, 0.0], [200.0, 0.0]], 0), lane("deck", vec![[0.0, -200.0], [0.0, 200.0]], upper)],
            lane_surfaces: heights.map_or_else(Vec::new, |[low, high]| {
                vec![(0, vec![[0.0, low], [400.0, low]]), (1, vec![[0.0, high], [400.0, high]])]
            }),
            surface_clearance_m: Some(standards.metric("structure-vertical-clearance-local").unwrap()),
            ..Default::default()
        });
        net
    }

    fn crossing(upper: i8) -> Network {
        crossing_at(upper, None)
    }

    /// A car on the street 6 m short of the crossing at 10 m/s, one on the
    /// deck standing at it: each one's cross-corridor gap, after a sense.
    fn gaps(net: &Network) -> (Fleet, [f64; 2]) {
        let (street, deck) = (net.lane_by_key("street").unwrap(), net.lane_by_key("deck").unwrap());
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(7);
        assert!(fleet.spawn(net, &[street], &mut rng, 7) && fleet.spawn(net, &[deck], &mut rng, 7));
        fleet.place(net, 0, street, 194.0, 10.0);
        fleet.place(net, 1, deck, 200.0, 0.0);
        let grid = crate::grid::Grid::new(PERSON_CELL_M);
        fleet.sense(net, &[], &[], &grid, &[]);
        let g = [fleet.cross_gap[0], fleet.cross_gap[1]];
        (fleet, g)
    }

    #[test]
    fn crossing_surfaces_at_different_heights_can_share_a_level_label() {
        let net = crossing_at(0, Some([11.4, 19.0]));
        let (fleet, gap) = gaps(&net);
        assert_eq!(fleet.level, vec![0, 0]);
        assert_eq!(fleet.surface_y, vec![11.4, 19.0]);
        assert!(gap.iter().all(|g| g.is_infinite()), "{gap:?}");
        assert!(!fleet.insert_blocked(&net, 0, 200.0, 0));

        let net = crossing_at(1, Some([11.4, 11.45]));
        let (fleet, gap) = gaps(&net);
        assert!(gap.iter().any(|g| g.is_finite()), "{gap:?}");
        assert!(fleet.insert_blocked(&net, 0, 200.0, 0));
    }

    #[test]
    fn cars_on_two_levels_never_block_or_see_each_other() {
        // one level: the street car sees the deck car in its corridor, and
        // may not be set down where it stands.
        let flat = crossing(0);
        let (fleet, g) = gaps(&flat);
        assert_eq!(fleet.level, vec![0, 0]);
        assert!(g[0].is_finite() || g[1].is_finite(), "{g:?}");
        let street = flat.lane_by_key("street").unwrap();
        assert!(fleet.insert_blocked(&flat, street, 200.0, 0));
        // two levels: neither sees the other, and the street car may stand under the deck car.
        let two = crossing(1);
        let (fleet, g) = gaps(&two);
        assert_eq!(fleet.level, vec![0, 1]);
        assert!(g[0].is_infinite() && g[1].is_infinite(), "{g:?}");
        let street = two.lane_by_key("street").unwrap();
        assert!(!fleet.insert_blocked(&two, street, 200.0, 0));
        // the instance flags carry the level; nothing else changes with it.
        assert_eq!(crate::output::level_of_flags(crate::output::level_flags(fleet.level[1])), 1);
        // a deck car meets no walker on the street under it.
        let mut fleet = fleet;
        let mut grid = crate::grid::Grid::new(PERSON_CELL_M);
        let (wx, wz) = (vec![0.0, 6.0], vec![-1.0, 0.0]);
        grid.build(&wx, &wz, PERSON_CELL_M, |_| true);
        let deck = two.lane_by_key("deck").unwrap();
        fleet.place(&two, 1, deck, 194.0, 10.0);
        fleet.sense(&two, &wx, &wz, &grid, &[]);
        assert!(fleet.person_gap[1].is_infinite(), "deck car's person gap {}", fleet.person_gap[1]);
        assert!(fleet.person_gap[0].is_finite(), "street car's person gap {}", fleet.person_gap[0]);
    }

    #[test]
    fn traffic_stops_for_the_player_vehicle_on_its_own_level() {
        let net = crossing(1);
        let (mut fleet, _) = gaps(&net);
        fleet.take(1);
        let street = fleet.cars[0].lane;
        fleet.place(&net, 0, street, 170.0, 10.0);
        let mut rng = Mulberry32::new(7);
        let grid = Grid::new(PERSON_CELL_M);
        let ctx = StepCtx { net: &net, time: 0.0, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        let mut obstacle = TrafficObstacle { pos: [0.0, 0.0], yaw: 0.0, length: 5.0, width: 2.0, level: 1 };
        fleet.sense_obstacle(&net, obstacle);
        assert!(fleet.cross_gap[0].is_infinite());
        obstacle.level = 0;
        for step in 0..300 {
            fleet.sense(&net, &[], &[], &grid, &[]);
            fleet.sense_obstacle(&net, obstacle);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        }
        assert!(fleet.x[0] > -15.0 && fleet.x[0] + fleet.cars[0].len / 2.0 < -obstacle.width / 2.0);
        assert!(fleet.spd[0] <= STALL_SPEED_MS);
        for step in 300..480 {
            fleet.sense(&net, &[], &[], &grid, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        }
        assert!(fleet.x[0] > 0.0, "car should proceed after the obstruction clears");
    }

    #[test]
    fn traffic_brakes_for_a_chassis_around_a_lane_bend() {
        let mut net = Network::new(crossing(0).timing);
        let mut points: Vec<_> = (0..=20).map(|i| {
            let angle = f64::from(i) / 20.0 * std::f64::consts::FRAC_PI_2;
            [7.5 * (1.0 - angle.cos()), 7.5 * angle.sin()]
        }).collect();
        points.push([30.0, 7.5]);
        let tile = TileKey { x: 0, z: 0 };
        net.add(NetworkBuild {
            tiles: vec![tile],
            continuous_lane_heading: true,
            lanes: vec![LaneBuild {
                key: "bend".into(),
                segment: "bend".into(),
                street: "bend".into(),
                highway: "residential".into(),
                role: LaneRole::Through,
                painted_through_mapped: false,
                width: 3.5,
                start_node: points[0],
                end_node: *points.last().unwrap(),
                points,
                max_speed: 8.0,
                control: ControlKind::None,
                outgoing: None,
                legal: None,
                tile: Some(tile),
                level: 0,
            }],
            ..Default::default()
        });
        let lane = net.lane_by_key("bend").unwrap();
        let van = TrafficObstacle {
            pos: [7.5, 7.5],
            yaw: std::f64::consts::FRAC_PI_2,
            length: 5.54,
            width: 2.55,
            level: 0,
        };
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(1);
        assert!(fleet.spawn(&net, &[lane], &mut rng, 7));
        fleet.place(&net, 0, lane, 0.5, 6.0);
        let car = &fleet.cars[0];
        assert!(cross_corridor_gap(
            fleet.x[0], fleet.z[0], fleet.yaw[0], car.len, car.wid,
            van.pos[0], van.pos[1], van.yaw, van.length, van.width, 20.0,
        ).is_none(), "the van starts outside the straight sensing corridor");
        let grid = Grid::new(PERSON_CELL_M);
        let ctx = StepCtx {
            net: &net,
            time: 0.0,
            seed_int: 7,
            homing_focus: None,
            visible: &|_, _| true,
            landing_clear: &|_| true,
        };
        let mut saw_around_bend = false;
        for step in 0..480 {
            fleet.sense(&net, &[], &[], &grid, &[]);
            if step < 300 {
                fleet.sense_obstacle(&net, van);
                let car = &fleet.cars[0];
                saw_around_bend |= fleet.cross_gap[0].is_finite() && cross_corridor_gap(
                    fleet.x[0], fleet.z[0], fleet.yaw[0], car.len, car.wid,
                    van.pos[0], van.pos[1], van.yaw, van.length, van.width, 20.0,
                ).is_none();
            }
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            if step < 300 {
                let car = &fleet.cars[0];
                assert_eq!(geom::obb_penetration(
                    (fleet.x[0], fleet.z[0], fleet.yaw[0], car.len, car.wid),
                    (van.pos[0], van.pos[1], van.yaw, van.length, van.width),
                ), 0.0, "body overlap on step {step}");
            }
        }
        assert!(saw_around_bend, "sense the van before it enters the straight corridor");
        assert!(fleet.x[0] > van.pos[0], "car proceeds after the bend clears");
    }

    #[test]
    fn a_displaced_chassis_limits_its_route_progress_without_blocking_itself() {
        let net = crossing(1);
        let (mut fleet, _) = gaps(&net);
        fleet.take(1);
        let street = fleet.cars[0].lane;
        let start = 170.0;
        fleet.place(&net, 0, street, start, 10.0);
        let c = &fleet.cars[0];
        let mut observed = TrafficObservation {
            fleet_id: Some(c.id), surface_y: 0.0,
            obstacle: TrafficObstacle {
                pos: [fleet.x[0] - c.len, fleet.z[0]], yaw: fleet.yaw[0], length: c.len, width: c.wid, level: 0,
            },
        };
        let grid = Grid::new(PERSON_CELL_M);
        let mut rng = Mulberry32::new(7);
        let ctx = StepCtx { net: &net, time: 0.0, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.sense_traffic_observation(&net, observed);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, 1);
        assert_eq!(fleet.cars[0].arc, start);
        assert!(fleet.spd[0] > 9.0, "the physical driver keeps a speed target to recover");

        observed.obstacle.pos = [fleet.x[0], fleet.z[0]];
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.sense_traffic_observation(&net, observed);
        assert!(fleet.cross_gap[0].is_infinite());
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, 2);
        assert!(fleet.cars[0].arc > start);
    }
}

#[cfg(test)]
mod transit_corridor_tests {
    use super::*;
    use crate::network::{LaneBuild, NetworkBuild};
    use crate::standards::{SignalTiming, Standards};

    fn make_lane(key: &str, highway: &str, role: geom::LaneRole, raw_pts: [[f64; 2]; 2], level: i8) -> Network {
        let pts: Vec<P2> = raw_pts.into_iter().map(eo_data::groundscale::plan).collect();
        let standards = Standards::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
        net.add(NetworkBuild {
            lanes: vec![LaneBuild {
                key: key.into(),
                segment: key.into(),
                street: key.into(),
                highway: highway.into(),
                role,
                painted_through_mapped: false,
                width: 3.4,
                start_node: pts[0],
                end_node: pts[1],
                points: pts,
                max_speed: 13.4,
                control: ControlKind::None,
                outgoing: None,
                legal: None,
                tile: None,
                level,
            }],
            ..Default::default()
        });
        net
    }

    #[test]
    fn geary_and_fillmore_lanes_boost_muni_bus_share_deterministically() {
        let fillmore_bridge = make_lane(
            "n254466689:0-forward-1",
            "tertiary",
            geom::LaneRole::Through,
            [[-1188.4, -687.5], [-1193.7, -721.3]],
            1,
        );
        let geary_eb = make_lane(
            "n398846303:0-forward-1",
            "primary",
            geom::LaneRole::Through,
            [[-1202.8, -695.4], [-1177.4, -699.4]],
            0,
        );
        let geary_wb_frontage = make_lane(
            "n254466692:0-forward-1",
            "tertiary",
            geom::LaneRole::Through,
            [[-1193.7, -721.3], [-1338.6, -697.9]],
            0,
        );

        for (label, net, expected_buses) in [
            ("fillmore_bridge", &fillmore_bridge, 100usize),
            ("geary_wb_frontage", &geary_wb_frontage, 100usize),
        ] {
            let lane = &net.lanes[0];
            assert!(is_muni_transit_corridor_lane(lane), "{label} must qualify as Muni transit corridor");
            let mut buses = 0usize;
            let samples = 1000usize;
            for k in 0..samples {
                let roll = (k as f64 + 0.5) / samples as f64;
                if u16::from(pick_kind_for_lane(lane, roll)) == crate::output::KIND_BUS {
                    buses += 1;
                }
            }
            assert_eq!(
                buses, expected_buses,
                "{label}: expected {expected_buses}/1000 Muni bus share, got {buses}"
            );
        }
        // Depressed Geary expressway (`primary`) keeps the standard 2% bus share (38/38R serves the surface frontages).
        assert!(!is_muni_transit_corridor_lane(&geary_eb.lanes[0]));

        // Dedicated BusOnly lanes (e.g. North Geary Rapid terracotta-red 38/38R bus lane & Fillmore Bridge
        // outer Muni 22 boarding lanes) always spawn KIND_BUS deterministically.
        let geary_red_bus_lane = make_lane(
            "n84733312:0-forward-bus",
            "tertiary",
            geom::LaneRole::BusOnly,
            [[-1048.0, -743.0], [-1193.7, -721.3]],
            0,
        );
        let fillmore_outer_bus_lane = make_lane(
            "n254466689:0-forward-bus",
            "tertiary",
            geom::LaneRole::BusOnly,
            [[-1182.0, -688.5], [-1187.3, -722.3]],
            1,
        );
        for (label, net) in [
            ("geary_red_bus_lane", &geary_red_bus_lane),
            ("fillmore_outer_bus_lane", &fillmore_outer_bus_lane),
        ] {
            let lane = &net.lanes[0];
            for k in 0..20 {
                let roll = (k as f64 + 0.5) / 20.0;
                assert_eq!(
                    u16::from(pick_kind_for_lane(lane, roll)),
                    crate::output::KIND_BUS,
                    "{label}: BusOnly lane must spawn KIND_BUS"
                );
            }
        }

        // NE & NW Geary North-curb red `38/38R` transit-only lanes (`lx ∈ [-136, +135], lz ∈ [-20.5, -17.0]`)
        // strictly reject private cars/taxis/vans/trucks and admit/spawn ONLY `KIND_BUS`, even if
        // constructed as `Through` by upstream OSM road ingest.
        let world_fg = |lx: f64, lz: f64| -> [f64; 2] {
            const S_END: [f64; 2] = [-1188.4, -687.5];
            const N_END: [f64; 2] = [-1193.7, -721.3];
            let ox = 0.5 * (S_END[0] + N_END[0]);
            let oz = 0.5 * (S_END[1] + N_END[1]);
            let sx = S_END[0] - N_END[0];
            let sz = S_END[1] - N_END[1];
            let span = sx.hypot(sz);
            let (vx, vz) = (sx / span, sz / span);
            let (ux, uz) = (vz, -vx);
            eo_data::groundscale::plan([ox + ux * lx + vx * lz, oz + uz * lx + vz * lz])
        };
        let ne_red_bus = make_lane(
            "n84733312:0-forward-curb",
            "tertiary",
            geom::LaneRole::Through,
            [world_fg(130.0, -18.7), world_fg(18.0, -18.7)],
            0,
        );
        let nw_red_bus = make_lane(
            "n254466692:0-forward-curb",
            "tertiary",
            geom::LaneRole::Through,
            [world_fg(-18.0, -18.6), world_fg(-130.0, -18.3)],
            0,
        );
        let ne_mixed_south = make_lane(
            "n84733312:0-forward-inner",
            "tertiary",
            geom::LaneRole::Through,
            [world_fg(130.0, -15.6), world_fg(18.0, -15.6)],
            0,
        );
        for (label, net) in [("ne_red_bus", &ne_red_bus), ("nw_red_bus", &nw_red_bus)] {
            let lane = &net.lanes[0];
            assert_eq!(lane.role, geom::LaneRole::BusOnly, "{label} must promote to BusOnly");
            assert!(lane.allows_vehicle(crate::output::KIND_BUS, 11.5, 2.55), "{label} must allow KIND_BUS");
            for private_kind in [
                crate::output::KIND_SEDAN,
                crate::output::KIND_TAXI,
                crate::output::KIND_TRUCK,
                crate::output::KIND_MOTORCYCLE,
            ] {
                assert!(
                    !lane.allows_vehicle(private_kind, 4.6, 1.9),
                    "{label} must exclude private/non-bus vehicle kind {private_kind}"
                );
            }
            for k in 0..20 {
                let roll = (k as f64 + 0.5) / 20.0;
                assert_eq!(
                    u16::from(pick_kind_for_lane(lane, roll)),
                    crate::output::KIND_BUS,
                    "{label}: North Geary red bus lane must spawn strictly KIND_BUS"
                );
            }
        }
        assert!(
            ne_mixed_south.lanes[0].allows_vehicle(crate::output::KIND_SEDAN, 4.6, 1.9),
            "adjacent southern mixed WB frontage lane (lz=-15.6) must still allow private cars"
        );
    }

    #[test]
    fn non_transit_streets_bike_lanes_and_cross_streets_keep_exact_default_mix() {
        let soma_street = make_lane(
            "soma",
            "primary",
            geom::LaneRole::Through,
            [[1500.0, -366.0], [1580.0, -366.0]],
            0,
        );
        let origin_test = make_lane(
            "origin",
            "primary",
            geom::LaneRole::Through,
            [[0.0, 0.0], [100.0, 0.0]],
            0,
        );
        let geary_bike_lane = make_lane(
            "geary_bike",
            "primary",
            geom::LaneRole::BikeOnly,
            [[-1202.8, -695.4], [-1177.4, -699.4]],
            0,
        );
        // Perpendicular street crossing Geary away from Fillmore (e.g., Steiner St).
        let steiner_cross = make_lane(
            "steiner",
            "tertiary",
            geom::LaneRole::Through,
            [[-1325.0, -760.0], [-1315.0, -640.0]],
            0,
        );

        for (label, net) in [
            ("soma", &soma_street),
            ("origin", &origin_test),
            ("geary_bike", &geary_bike_lane),
            ("steiner_cross", &steiner_cross),
        ] {
            let lane = &net.lanes[0];
            assert!(!is_muni_transit_corridor_lane(lane), "{label} must not get Muni bus boost");
            for k in 0..100 {
                let roll = (k as f64 + 0.5) / 100.0;
                assert_eq!(
                    pick_kind_for_lane(lane, roll),
                    pick_kind(roll),
                    "{label}: roll={roll} must match exact default pick_kind"
                );
            }
        }
    }
}
