//! The street network the simulation drives and walks on, keyed by tile.
//!
//! WHAT IS IN IT. Directed lanes (one per moving lane, right-hand traffic,
//! offset through the node as `junctionLanePoints` draws them), the links
//! between them with each link's movement class, legality, route weight and
//! turning plan; per lane the junction hold (`junctionHoldFor`); the signal
//! junctions; footway paths with their street nodes, kerb trims, crossing
//! stations and far kerb; and the street carriageways (for the
//! on-carriageway measure).
//!
//! TILES, NOT A CITY. Nothing here is sized to a city. Content arrives as
//! `NetworkBuild`s - one or more 256 m tiles at a time, from the JS window
//! oracle (`import_js.rs`) or built natively from the extract
//! (`native.rs`) - and leaves a tile at a time (`remove_tile`). Lanes,
//! nodes, footways, footway nodes and junctions live in slabs with free
//! lists, so a long-running world that streams the whole Earth past its
//! players holds only what is resident. Links are resolved on node identity
//! the way `traffic-graph-store.js` resolves them (successors re-derived for
//! every lane ending at a touched node, sorted by id so arrival order never
//! changes a route), and a removed lane is tombstoned (`alive == false`) so
//! an agent riding it is respawned by its region before the slot is reused.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use eo_data::sim_source::TrafficTurn;

use crate::consts::{APPROACH_COMFORT_DECEL, TURN_LATERAL_ACCEL, TURN_RADIUS_MIN};
use crate::contract::{
    ApproachControl, ContractLaneRole, CrossbikeBand, DrivingSide, DrivingSideExt,
    EmergencyCorridorRule, IntersectionSignalPlan, KeepClearBox, MergePriority, ParkingMap,
    PedCrosswalkBand, QueueLoopSpec, RailCrossingControl, RampMeterSpec, StreetContract,
    TaperKind,
};
use crate::geom::{self, LaneRole, Movement, P2, Plan, SiblingExit};
use crate::signals::{JunctionInput, SignalJunction};
use crate::standards::{SignalTiming, StreetDims};

mod surface;
mod through_bend;
pub use surface::{JunctionSurface, PavementPatch};
pub(crate) use surface::{join_ribbon_profile, merge_intervals, sample_ribbon};
use surface::LaneJunction;

/// Tile edge, metres. Matches the renderer's 256 m terrain/road tiles.
pub const TILE_M: f64 = 256.0;
/// How far sideways, in `merge_max_lateral_m` (one lane change), a lane may
/// open beside a through lane and still be entered from it (`open_added_lanes`):
/// a lane and a quarter, so a neighbouring lane wider than the standard one
/// still counts and a lane two over does not.
pub const OPENING_LATERAL_SLACK: f64 = 1.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    pub x: i32,
    pub z: i32,
}

impl TileKey {
    pub fn of(x: f64, z: f64) -> Self {
        TileKey { x: (x / TILE_M).floor() as i32, z: (z / TILE_M).floor() as i32 }
    }
    pub fn origin(self) -> P2 {
        [self.x as f64 * TILE_M, self.z as f64 * TILE_M]
    }
}

pub type LaneId = u32;
pub type FootwayId = u32;
pub type NodeId = u32;
pub type JunctionId = u32;
pub const NONE: u32 = u32::MAX;

/// Quantised node identity (0.25 m lattice, the JS connection tolerance).
pub type NodeKey = (i64, i64);
pub const NODE_TOLERANCE_M: f64 = 0.25;

pub fn node_key(p: P2) -> NodeKey {
    ((p[0] / NODE_TOLERANCE_M).floor() as i64, (p[1] / NODE_TOLERANCE_M).floor() as i64)
}

fn source_way(key: &str) -> Option<&str> {
    key.strip_prefix('n')?.split_once(':').map(|(way, _)| way)
}

/// Deterministic operating phase of a highway-rail / light-rail level crossing gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailGatePhase {
    Clear,
    Warning,
    Active,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ControlKind {
    None,
    Stop { enforced: bool, all_way: bool, hold_s: f64 },
    MappedStop { id: u64, all_way: bool, stop_offset_m: f64, bar_depth_m: f64 },
    Signal {
        junction: JunctionId,
        axis: u8,
        stop_offset_m: f64,
        bar_depth_m: f64,
        drawn: bool,
        turn_on_red: bool,
    },
    Yield { stop_offset_m: f64, to_ring: bool, roundabout_id: u64 },
    RampMeter { meter_id: u64, stop_offset_m: f64 },
    RailGate { crossing_id: u64, stop_offset_m: f64 },
}

// ---------------------------------------------------------------- build input

#[derive(Clone, Debug)]
pub struct LaneBuild {
    pub key: String,
    pub segment: String,
    pub street: String,
    pub highway: String,
    pub role: LaneRole,
    pub painted_through_mapped: bool,
    pub width: f64,
    /// Driven polyline (offset through the node).
    pub points: Vec<P2>,
    /// Topology: the centreline node this lane leaves and the one it reaches.
    pub start_node: P2,
    pub end_node: P2,
    pub max_speed: f64,
    pub control: ControlKind,
    /// Explicit successors (indices into this build's lanes); `None` resolves by node.
    pub outgoing: Option<Vec<u32>>,
    /// Explicit movement legality per explicit successor (from the JS contract).
    pub legal: Option<Vec<bool>>,
    /// The tile that delivered this lane (None: the tile of its midpoint).
    pub tile: Option<TileKey>,
    /// Structure level of the lane: 0 at grade, 1 the first level above,
    /// negative in a tunnel (`NativeSource::with_levels`). Carried to
    /// `Lane::level`: bodies on different levels never block or see each
    /// other (`Fleet::sense`, `insert_blocked`, the walkers' traffic gap).
    pub level: i8,
}

#[derive(Clone, Debug)]
pub struct FootEndBuild {
    pub kerb_trim: f64,
    pub crossing_arc: f64,
    /// (`--crowd`, `NativeSource::with_crossings`) no crosswalk is mapped at
    /// this end's crossing band: the street is crossed here only on a signal.
    /// False (crossed as the JS crosses) unless the crosswalks are known.
    pub no_crossing: bool,
    /// (`--people-crosswalks`, `NativeSource::with_zebras`) the band is the
    /// drawn zebra's, and `no_crossing` (no zebra drawn across this end)
    /// holds at a signal too. False as before.
    pub zebra_only: bool,
}

#[derive(Clone, Debug)]
pub struct FootwayBuild {
    pub points: Vec<P2>,
    pub highway: String,
    pub segment: String,
    pub road_side: i8,
    /// Street node each end hangs off (key text as the JS contract writes it).
    pub node_keys: Option<[String; 2]>,
    pub normal: P2,
    /// Far kerb at each end (index into this build's footways).
    pub cross_index: [Option<u32>; 2],
    /// Start station on the original sidewalk, for a clipped fragment.
    pub original_arc_start: Option<f64>,
    pub ends: [FootEndBuild; 2],
    /// The tile that delivered this footway (None: the tile of its midpoint).
    pub tile: Option<TileKey>,
}

#[derive(Clone, Debug)]
pub struct FootNodeBuild {
    pub key: String,
    pub pos: P2,
    /// Index into this build's signal junctions.
    pub signal: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct SegmentBuild {
    pub half: f64,
    pub points: Vec<P2>,
    /// Structure level of the carriageway (`LaneBuild::level`): 0 at grade.
    pub level: i8,
}

/// A broken white divider between adjacent through lanes, clear of junctions.
#[derive(Clone, Copy, Debug)]
pub struct LanePass {
    pub to: LaneId,
    pub span: [f64; 2],
}

/// Verified paved shoulder / pull-over clearance attached to a lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeShoulder {
    /// `+1` right of travel, `-1` left of travel.
    pub curb_side: i8,
    /// Distance from lane center to shoulder center (m, positive toward curb).
    pub offset_m: f64,
    /// Usable paved shoulder width (m).
    pub width_m: f64,
    pub level: i8,
}

/// Runtime 1->2 split or turn-only pocket attached to an upstream lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitPocket {
    pub from_lane: LaneId,
    pub to_lane: LaneId,
    pub target_role: LaneRole,
    /// Arc on `from_lane` where pre-selection and dashed entry begin.
    pub preselect_start_s: f64,
    /// Arc on `from_lane` where solid channelizing line begins (no crossing past this).
    pub solid_line_s: f64,
}

/// Runtime 2->1 lane-drop zipper merge zone bound to a dropping lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZipperMerge {
    pub dropping_lane: LaneId,
    pub continuing_lane: LaneId,
    pub merge_start_s: f64,
    pub merge_end_s: f64,
    pub priority: MergePriority,
}

/// Maximum length and width of a centred chassis whose swept envelope fits a lane.
#[derive(Clone, Copy, Debug)]
pub struct VehicleEnvelope {
    length: f64,
    width: f64,
}

impl VehicleEnvelope {
    pub fn new(length: f64, width: f64) -> Option<Self> {
        (length.is_finite() && length > 0.0 && width.is_finite() && width > 0.0)
            .then_some(Self { length, width })
    }
}

/// Per-lane contract metadata transferred from `StreetContract::traffic_graph` into `Lane`.
#[derive(Clone, Debug, Default)]
pub struct LaneContractMeta {
    pub contract_id: u64,
    pub contract_junction_id: Option<u64>,
    pub in_roundabout: bool,
    pub roundabout_id: Option<u64>,
    pub no_lane_change_zones: Vec<[f64; 2]>,
    pub yields_to_crosswalks: Vec<u64>,
    pub yields_to_crossbikes: Vec<u64>,
}

/// Per-arc contract metadata preserved across relinks and cross-tile stitching.
#[derive(Clone, Debug)]
struct ContractArcMeta {
    legal: bool,
    yields_to_crosswalks: Vec<u64>,
    yields_to_crossbikes: Vec<u64>,
    protected_arrow_only: bool,
}

/// One delivery of network content: the lanes, footways, junctions and carriageways of some tiles.
#[derive(Clone, Debug, Default)]
pub struct NetworkBuild {
    pub tiles: Vec<TileKey>,
    pub lanes: Vec<LaneBuild>,
    /// Source lane index and its passing-side (left in RHT) lane index within this delivery.
    pub passing: Vec<(LaneId, LanePass)>,
    /// Source lane index and its curb-side (right in RHT) lane-change index within this delivery.
    pub passing_right: Vec<(LaneId, LanePass)>,
    /// Measured envelopes for lanes with a verified chassis restriction, indexed in this delivery.
    pub vehicle_envelopes: Vec<(LaneId, VehicleEnvelope)>,
    pub footways: Vec<FootwayBuild>,
    pub foot_nodes: Vec<FootNodeBuild>,
    pub junctions: Vec<JunctionInput>,
    pub segments: Vec<SegmentBuild>,
    /// Widest sideways step a through lane's one continuation may take as a merge
    /// (`THROUGH_MERGE_MAX_LATERAL_M` = caMetric('travel-lane-clearance-at-bulbout-auto-sf')).
    pub merge_max_lateral_m: f64,
    /// Freeway following guidance from the native street standards.
    pub following_time_gap_s: Option<f64>,
    /// Native lane bodies turn progressively through internal polyline vertices.
    pub continuous_lane_heading: bool,
    /// Preview geometry-based braking in native lane bends.
    pub bend_braking: bool,
    /// A lane that opens beside a through lane at a node is entered from it
    /// (`Network::open_added_lanes`; eo-app `--no-traffic-lane-openings`).
    /// False (the default, every raw fixture): no lane is opened, as before.
    pub open_lanes: bool,
    /// The paved preview keeps corner continuations on their own corner.
    pub contain_walk_corners: bool,
    /// Lane index and its drawn carriageway heights [arc, y].
    pub lane_surfaces: Vec<(LaneId, Vec<[f64; 2]>)>,
    /// Lane intervals with asphalt from the road's own strip, even across a pad.
    pub lane_carriageway_spans: Vec<(LaneId, Vec<[f64; 2]>)>,
    /// Drawn junction surfaces attached to the start and end of a delivered lane.
    pub lane_junctions: Vec<(LaneId, [Option<Arc<JunctionSurface>>; 2])>,
    /// Replacement pavement for a lane's source way, indexed in this delivery.
    pub lane_pavement_patches: Vec<(LaneId, Vec<Arc<PavementPatch>>)>,
    /// Same-way lane ordinals at the mouths of fitted through bends.
    pub lane_through_bends: Vec<(LaneId, [Option<std::num::NonZeroU32>; 2])>,
    pub surface_clearance_m: Option<f64>,
    /// What fronts each of `footways` (`--crowd`; `NativeSource::with_frontage`):
    /// empty (every footway's activity zero, the network as before) without a survey.
    pub footway_activity: Vec<crate::consts::FootActivity>,
    /// Regional driving side for this delivery (None preserves the network's current side).
    pub driving_side: Option<DrivingSide>,
    /// Regional emergency-corridor yielding rule (None preserves the network's current rule).
    pub emergency_rule: Option<EmergencyCorridorRule>,
    /// Outer-lane hint on unpainted 2+ lane approaches (`-1` median-most, `+1` curb-most).
    pub lane_outer_side: Vec<(LaneId, i8)>,
    /// 1->2 splits and turn-only pockets (indices within this delivery).
    pub split_pockets: Vec<SplitPocket>,
    /// 2->1 lane-drop zipper merges (indices within this delivery).
    pub zipper_merges: Vec<ZipperMerge>,
    /// Verified paved emergency shoulders attached to lanes in this delivery.
    pub emergency_shoulders: Vec<(LaneId, RuntimeShoulder)>,
    /// 2D building wall segments `[a, b]` for off-sight spawn occlusion checks (`--npc-life`).
    pub occluders: Vec<[P2; 2]>,
    /// Optional per-lane `StreetContract` traffic-law metadata (roundabout, solid zones, yielding).
    pub lane_contract_meta: Vec<(LaneId, LaneContractMeta)>,
}

// ---------------------------------------------------------------- runtime

#[derive(Clone, Debug)]
pub struct Link {
    pub to: LaneId,
    pub movement: Movement,
    pub legal: bool,
    pub weight: f64,
    pub drivable: bool,
    pub plan: Option<Plan>,
    /// The way into a lane that opens beside this lane's through
    /// continuation (`Network::open_added_lanes`); replanned as one.
    pub opening: bool,
    /// Crosswalk IDs from `TurnArc::yields_to_crosswalks` that this movement yields to.
    pub yields_to_crosswalks: Vec<u64>,
    /// Protected-intersection crossbike IDs from `TurnArc::yields_to_crossbikes` that this movement yields to.
    pub yields_to_crossbikes: Vec<u64>,
    /// True when `TurnArc::protected_arrow_only` prohibits permissive / turn-on-red entry.
    pub protected_arrow_only: bool,
}

#[derive(Clone, Debug)]
pub struct Lane {
    pub alive: bool,
    pub key: String,
    pub tile: TileKey,
    pub segment: u32,
    pub street: u32,
    pub highway: String,
    pub priority: i32,
    pub role: LaneRole,
    pub painted_through_mapped: bool,
    pub width: f64,
    pub pts: Vec<P2>,
    pub cum: Vec<f64>,
    pub length: f64,
    pub start_node: NodeId,
    pub end_node: NodeId,
    pub max_speed: f64,
    pub control: ControlKind,
    pub links: Vec<Link>,
    /// Explicit successor keys from the source contract (kept so a relink honours them).
    explicit: Option<Vec<(String, Option<bool>)>>,
    /// No drivable successor: a dead end.
    pub terminus: bool,
    /// `junctionHoldFor(edge, car)` per presented kind (sedan, taxi, truck, bus):
    /// how far back from the lane's end a body must stand to stay clear of
    /// every movement's swept path through the node.
    pub hold: [f64; 4],
    pub passing: Option<LanePass>,
    /// Adjacent curb-side (right in RHT) broken-white-divider lane change, if any.
    pub passing_right: Option<LanePass>,
    /// Structure level (`LaneBuild::level`): 0 at grade.
    pub level: i8,
    continuous_heading: bool,
    vehicle_envelope: Option<VehicleEnvelope>,
    bends: Vec<LaneBend>,
    surface: Vec<[f64; 2]>,
    carriageway_spans: Box<[[f64; 2]]>,
    junction_pads: [Option<LaneJunction>; 2],
    pavement_patches: Box<[Arc<PavementPatch>]>,
    through_bends: [Option<std::num::NonZeroU32>; 2],
    /// `-1` median-most lane on unpainted 2+ lane approach, `+1` curb-most, `0` otherwise.
    pub outer_lane_side: i8,
    /// Verified paved shoulder for emergency pull-over (None when bounded by kerb/barrier).
    pub shoulder: Option<RuntimeShoulder>,
    /// Downstream 1->2 split / turn-only pockets reachable from this lane.
    pub split_pockets: Vec<SplitPocket>,
    /// Active 2->1 zipper merge if this lane drops into a continuing lane.
    pub zipper_merge: Option<ZipperMerge>,
    /// Dropping lanes whose 2->1 zipper merge feeds into this continuing lane.
    pub incoming_merges: Vec<LaneId>,
    /// Original `StreetContract` `DrivableLane::id`, when created via `Network::add_contract`.
    pub contract_id: Option<u64>,
    /// Shared `StreetContract` junction ID (for trimmed-mouth sibling approach resolution).
    pub contract_junction_id: Option<u64>,
    /// True when this lane is a circulating lane inside a roundabout ring.
    pub in_roundabout: bool,
    /// Roundabout ID matching `ApproachControl::YieldToRing::roundabout_id`.
    pub roundabout_id: Option<u64>,
    /// Longitudinal `[s_lo, s_hi]` intervals where lane changes are prohibited (Turbo curbs / solid gores).
    pub no_lane_change_zones: Vec<[f64; 2]>,
    /// Crosswalk IDs this lane's legal turning movements yield to.
    pub yields_to_crosswalks: Vec<u64>,
    /// Protected-intersection crossbike IDs this lane's legal turning movements yield to.
    pub yields_to_crossbikes: Vec<u64>,
}

#[derive(Clone, Debug)]
struct LaneBend {
    arc: f64,
    tan_half_turn: f64,
}

impl Lane {
    pub fn fits_vehicle(&self, length: f64, width: f64) -> bool {
        self.vehicle_envelope
            .is_none_or(|envelope| length <= envelope.length && width <= envelope.width)
    }

    /// True when both the lane's modal role (`BusOnly`, `BikeOnly`, etc.) and its
    /// physical `VehicleEnvelope` admit a vehicle of `(kind, length, width)`.
    #[inline]
    pub fn allows_vehicle(&self, kind: u16, length: f64, width: f64) -> bool {
        if crate::stalls::is_fillmore_geary_north_red_bus_lane(&self.pts)
            && kind != crate::output::KIND_BUS
        {
            return false;
        }
        // no truck, bus or long vehicle on a crooked block, as signed on
        // Lombard Street's (checked for long bodies only: it walks the way).
        if length > crate::region::CROOKED_MAX_VEHICLE_M && crate::region::is_crooked(&self.highway, &self.pts) {
            return false;
        }
        self.role.allows_vehicle_kind(kind) && self.fits_vehicle(length, width)
    }

    /// True when station `arc` lies inside any solid-line / spiral-curb `no_lane_change_zones` interval.
    #[inline]
    pub fn in_no_lane_change_zone(&self, arc: f64) -> bool {
        self.no_lane_change_zones.iter().any(|&[lo, hi]| arc >= lo && arc <= hi)
    }

    /// True when longitudinal interval `[s0, s1]` overlaps any `no_lane_change_zones` interval.
    #[inline]
    pub fn overlaps_no_lane_change_zone(&self, s0: f64, s1: f64) -> bool {
        let (a, b) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
        self.no_lane_change_zones.iter().any(|&[lo, hi]| a <= hi && b >= lo)
    }

    /// Junction setback hold for any vehicle kind (`0..=8`, safe across two-wheelers & emergency units).
    #[inline]
    pub fn hold_for(&self, kind: u8) -> f64 {
        let slot = match u16::from(kind) {
            crate::output::KIND_TAXI => 1,
            crate::output::KIND_TRUCK | crate::output::KIND_AMBULANCE | crate::output::KIND_TOW_TRUCK => 2,
            crate::output::KIND_BUS => 3,
            _ => 0,
        };
        self.hold[slot]
    }

    pub fn surface_at(&self, arc: f64) -> Option<f64> {
        if !self.pavement_patches.is_empty() {
            let (x, z, ..) = geom::at_arc(&self.pts, &self.cum, arc.clamp(0.0, self.length));
            return self.surface_at_position(arc, [x, z]);
        }
        self.original_surface_at(arc)
    }

    pub(crate) fn pavement_height_at(&self, at: P2) -> Option<f64> {
        self.pavement_patches.iter().find_map(|patch| patch.height_at(at))
    }

    pub(crate) fn surface_at_position(&self, arc: f64, at: P2) -> Option<f64> {
        self.pavement_height_at(at).or_else(|| self.original_surface_at(arc))
    }

    fn original_surface_at(&self, arc: f64) -> Option<f64> {
        let fallback = self.road_surface_at(arc);
        let arc = arc.clamp(0.0, self.length);
        if self.on_carriageway(arc) {
            return fallback;
        }
        if !self.junction_pads.iter().flatten().any(|pad| pad.contains(arc)) {
            return fallback;
        }
        let (x, z, ..) = geom::at_arc(&self.pts, &self.cum, arc);
        self.junction_height(arc, [x, z], fallback.unwrap_or_default()).or(fallback)
    }

    fn junction_height(&self, arc: f64, position: P2, reference: f64) -> Option<f64> {
        // On either side of a drawn ribbon the adjoining junction supplies
        // its own approach. A large pad at the far end can reach this same
        // position on a short lane, at a different height.
        let own = match (self.carriageway_spans.first(), self.carriageway_spans.last()) {
            (Some(first), _) if arc < first[0] => self.junction_pads[0].as_ref(),
            (_, Some(last)) if arc > last[1] => self.junction_pads[1].as_ref(),
            _ => None,
        };
        if let Some(y) = own.filter(|pad| pad.contains(arc)).and_then(|pad| pad.pad.height_near(position, reference)) {
            return Some(y);
        }
        self.junction_pads.iter().flatten().filter(|pad| pad.contains(arc))
            .filter_map(|pad| pad.pad.height_near(position, reference))
            .min_by(|a, b| (a - reference).abs().total_cmp(&(b - reference).abs()))
    }

    pub(crate) fn junction_to(&self, exit: &Self) -> Option<&JunctionSurface> {
        let a = &self.junction_pads[1].as_ref()?.pad;
        let b = &exit.junction_pads[0].as_ref()?.pad;
        Arc::ptr_eq(a, b).then_some(a.as_ref())
    }

    fn through_bend_to(&self, exit: &Self) -> Option<&JunctionSurface> {
        if self.through_bends[1].is_some_and(|ordinal| exit.through_bends[0] == Some(ordinal)) {
            self.junction_to(exit)
        } else {
            None
        }
    }

    fn on_carriageway(&self, arc: f64) -> bool {
        self.carriageway_spans.iter().any(|&[lo, hi]| (lo..=hi).contains(&arc))
    }

    fn drawn_grade_reaches(&self, end: f64) -> bool {
        self.carriageway_spans.iter().any(|&[lo, hi]| {
            (lo - NODE_TOLERANCE_M..=hi + NODE_TOLERANCE_M).contains(&end)
        }) || (self.level == 0 && self.junction_pads.iter().flatten().any(|pad| pad.contains(end)))
    }

    fn stitch_junction_grades(&mut self) {
        if self.surface.is_empty() {
            return;
        }
        // Approach profiles extend past their trimmed mouths. Replace the
        // projected samples inside the pad and meet its actual edge height.
        let mut seams = Vec::new();
        for junction in self.junction_pads.iter().flatten() {
            for &arc in junction.intervals.iter().flatten() {
                if self.on_carriageway(arc) { continue; }
                let (x, z, ..) = geom::at_arc(&self.pts, &self.cum, arc);
                let reference = self.road_surface_at(arc).unwrap_or_default();
                if let Some(y) = self.junction_height(arc, [x, z], reference) {
                    seams.push([arc, y]);
                }
            }
        }
        if seams.is_empty() {
            return;
        }
        let carriageway = &self.carriageway_spans;
        self.surface.retain(|sample| {
            carriageway.iter().any(|&[lo, hi]| (lo..=hi).contains(&sample[0]))
                || !self.junction_pads.iter().flatten().any(|pad| pad.contains(sample[0]))
        });
        self.surface.extend(seams);
        self.surface.sort_by(|a, b| a[0].total_cmp(&b[0]));
        self.surface.dedup_by(|a, b| a[0] == b[0]);
    }

    fn road_surface_at(&self, arc: f64) -> Option<f64> {
        surface::profile_height(&self.surface, arc)
    }

    pub(crate) fn bend_within(&self, arc: f64, look: f64, length: f64) -> bool {
        let start = self.bends.partition_point(|bend| bend.arc < arc - length / 2.0);
        self.bends.get(start).is_some_and(|bend| bend.arc <= arc + look + length / 2.0)
    }

    /// Speed envelope for bends on the lane itself. Start braking before the
    /// body enters the same heading blend used to present it and test clearance.
    pub(crate) fn bend_speed_target(&self, arc: f64, length: f64, cruise: f64) -> f64 {
        if self.bends.is_empty() {
            return cruise;
        }
        let half = length / 2.0;
        let cruise_sq = cruise * cruise;
        let min_bend_speed_sq = TURN_LATERAL_ACCEL * TURN_RADIUS_MIN;
        let brake = 2.0 * APPROACH_COMFORT_DECEL;
        let end = arc + half + cruise_sq / brake;
        let start = self.bends.partition_point(|bend| bend.arc < arc - half);
        let mut target_sq = cruise_sq;
        for bend in self.bends[start..].iter().take_while(|bend| bend.arc <= end) {
            let span = half.min(bend.arc).min(self.length - bend.arc);
            // The footprint chord gives an effective radius that grows away
            // from the vertex. A polyline vertex lacks a surveyed curve
            // radius, so keep the turn model's nominal minimum at the apex.
            let radius = (span / bend.tan_half_turn).max(f64::EPSILON);
            let offset = arc - bend.arc;
            let floor_offset = ((TURN_RADIUS_MIN - radius).max(0.0) * radius).sqrt();
            let braking_offset = APPROACH_COMFORT_DECEL * radius / TURN_LATERAL_ACCEL;
            let sample = offset.max(-floor_offset.max(braking_offset).min(half));
            let local_radius = radius + sample * sample / radius;
            let limit_sq = (TURN_LATERAL_ACCEL * local_radius).max(min_bend_speed_sq);
            target_sq = target_sq.min(limit_sq + brake * (sample - offset));
        }
        if target_sq < cruise_sq { target_sq.sqrt() } else { cruise }
    }

    /// Keep the centre on the lane and orient the body along its footprint.
    /// The span tapers to the lane tangent at junction joins.
    pub(crate) fn vehicle_pose(&self, arc: f64, length: f64) -> (f64, f64, f64) {
        let (x, z, dx, dz, piece) = geom::at_arc(&self.pts, &self.cum, arc);
        let span = (length / 2.0).min(arc).min(self.length - arc);
        if span > 0.0
            && (arc - span < self.cum[piece] || arc + span > self.cum[piece + 1])
            && self.bend_within(arc, 0.0, length)
        {
            let (ax, az, ..) = geom::at_arc(&self.pts, &self.cum, arc - span);
            let (bx, bz, ..) = geom::at_arc(&self.pts, &self.cum, arc + span);
            if ax != bx || az != bz {
                return (x, z, (bx - ax).atan2(bz - az));
            }
        }
        (x, z, dx.atan2(dz))
    }
}

/// Continuous body pose through a link and onto its receiving lane.
pub(crate) struct MovementPose<'a> {
    exit: &'a Lane,
    plan: &'a Plan,
    length: f64,
    blend: f64,
    heading_delta: [f64; 2],
}

pub(crate) struct JunctionSample {
    pub(crate) body: (f64, f64, f64, f64, f64),
    pub(crate) distance: f64,
}

impl<'a> MovementPose<'a> {
    pub(crate) fn new(from: &Lane, exit: &'a Lane, plan: &'a Plan, length: f64) -> Self {
        let entry_arc = (from.length - plan.entry_setback).clamp(0.0, from.length);
        let exit_arc = plan.exit_arc.clamp(0.0, exit.length);
        let entry_delta = geom::wrap_pi(from.vehicle_pose(entry_arc, length).2 - plan.pose_at(0.0).2);
        let exit_delta = geom::wrap_pi(exit.vehicle_pose(exit_arc, length).2 - plan.pose_at(plan.arc_len).2);
        Self { exit, plan, length, blend: length.min(plan.arc_len) / 2.0, heading_delta: [entry_delta, exit_delta] }
    }

    pub(crate) fn at(&self, progress: f64) -> (f64, f64, f64) {
        if progress > self.plan.arc_len {
            let arc = self.plan.exit_arc + progress - self.plan.arc_len;
            return self.exit.vehicle_pose(arc.clamp(0.0, self.exit.length), self.length);
        }
        let (x, z, yaw) = self.plan.pose_at(progress);
        if self.blend <= f64::EPSILON {
            return (x, z, yaw);
        }
        // The path tangent and the chassis heading diverge when a bend is
        // already within half a body length of the link seam.
        let weight = |distance: f64| {
            let t = (1.0 - distance / self.blend).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let heading = yaw + self.heading_delta[0] * weight(progress)
            + self.heading_delta[1] * weight(self.plan.arc_len - progress);
        (x, z, heading)
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub key: NodeKey,
    pub pos: P2,
    pub incoming: Vec<LaneId>,
    pub outgoing: Vec<LaneId>,
    /// Every link through this node as (from lane, link index), for the box mutex.
    pub movements: Vec<(LaneId, u16)>,
    /// Conflict matrix over `movements`, one bitset row per movement.
    pub conflicts: Vec<u64>,
    pub words: usize,
}

#[derive(Clone, Debug)]
pub struct FootEnd {
    pub node: u32,
    pub kerb_trim: f64,
    pub crossing_arc: f64,
    /// `FootEndBuild::no_crossing`.
    pub no_crossing: bool,
    /// `FootEndBuild::zebra_only`.
    pub zebra_only: bool,
}

#[derive(Clone, Debug)]
pub struct Footway {
    pub visits: Box<[crate::navigation::Visit]>,
    pub alive: bool,
    pub tile: TileKey,
    pub pts: Vec<P2>,
    pub cum: Vec<f64>,
    pub length: f64,
    pub weight: f64,
    pub segment: u32,
    pub road_side: i8,
    pub normal: P2,
    pub cross: [FootwayId; 2],
    pub original_arc_start: Option<f64>,
    pub ends: [FootEnd; 2],
    pub routable: bool,
    /// What fronts it (`--crowd`; zero without a frontage survey).
    pub activity: crate::consts::FootActivity,
}

#[derive(Clone, Debug)]
pub struct FootNode {
    pub key: String,
    pub pos: P2,
    pub ends: Vec<(FootwayId, u8)>,
    pub signal: JunctionId,
}

#[derive(Clone, Debug, Default)]
pub struct TileContent {
    pub lanes: Vec<LaneId>,
    pub footways: Vec<FootwayId>,
    /// Street carriageways (centreline + half-width) centred in this tile.
    pub segments: Vec<SegmentBuild>,
    pub junctions: Vec<JunctionId>,
    /// 2D building wall segments `[a, b]` overlapping this tile for spawn line-of-sight checks.
    pub occluders: Vec<[P2; 2]>,
}

pub struct Network {
    pub walk_map: Option<Arc<crate::navigation::WalkMap>>,
    pub timing: SignalTiming,
    turn_restrictions: Arc<[TrafficTurn]>,
    pub lanes: Vec<Lane>,
    free_lanes: Vec<LaneId>,
    lane_by_key: HashMap<String, LaneId>,
    pub nodes: Vec<Node>,
    free_nodes: Vec<NodeId>,
    node_by_key: HashMap<NodeKey, NodeId>,
    pub footways: Vec<Footway>,
    free_footways: Vec<FootwayId>,
    pub foot_nodes: Vec<FootNode>,
    free_foot_nodes: Vec<u32>,
    foot_node_by_key: HashMap<String, u32>,
    pub junctions: Vec<SignalJunction>,
    free_junctions: Vec<JunctionId>,
    interned: HashMap<String, u32>,
    pub tiles: HashMap<TileKey, TileContent>,
    pub merge_max_lateral_m: f64,
    pub following_time_gap_s: Option<f64>,
    pub(crate) bend_braking: bool,
    /// (`NetworkBuild::open_lanes`) enter the lanes that open beside a through lane.
    pub(crate) open_lanes: bool,
    pub(crate) contain_walk_corners: bool,
    pub surface_clearance_m: Option<f64>,
    pub(crate) model_footprints: Option<(Arc<crate::vehicle_catalogue::ScaleReport>, Option<u32>)>,
    /// The longest signal cycle resident: a walker waits at least one whole cycle (`kerbWaitMaxS`).
    pub kerb_wait_max_s: f64,
    /// Driving side (Right or Left) governing lane offsets, turns, passing, stop bars & parking.
    pub driving_side: DrivingSide,
    /// Emergency-vehicle pull-over rulebook (curb pull-over vs center Rettungsgasse).
    pub emergency_rule: EmergencyCorridorRule,
    /// Creator-bound parking bays and explicit non-parkable polygon masks.
    pub parking_map: ParkingMap,
    /// Synchronized vehicle + pedestrian intersection signal plans from `StreetContract`.
    pub contract_signal_plans: Vec<IntersectionSignalPlan>,
    /// Crosswalk bands from `StreetContract` (exact lengths for FDW & permissive yielding).
    pub contract_crosswalks: Vec<PedCrosswalkBand>,
    /// Protected-intersection crossbike bands from `StreetContract`.
    pub contract_crossbikes: Vec<CrossbikeBand>,
    /// Highway-rail / light-rail level crossing controls from `StreetContract`.
    pub rail_crossings: Vec<RailCrossingControl>,
    /// Don't-block-the-box / yellow box keep-clear zones from `StreetContract`.
    pub keep_clear_boxes: Vec<KeepClearBox>,
    /// Freeway entrance ramp meter controls from `StreetContract`.
    pub ramp_meters: Vec<RampMeterSpec>,
    /// Drive-through / garage queue circulation loops from `StreetContract`.
    pub queue_loops: Vec<QueueLoopSpec>,
    /// O(1) lookup indices for contract crosswalks and crossbikes by ID.
    contract_crosswalk_idx: HashMap<u64, usize>,
    contract_crossbike_idx: HashMap<u64, usize>,
    /// Sibling approach lanes grouped by `StreetContract` `junction_id`.
    contract_junction_approaches: HashMap<u64, Vec<LaneId>>,
    /// Per-arc contract metadata keyed by `(from_cid, to_cid)`.
    contract_arc_meta: HashMap<(u64, u64), ContractArcMeta>,
    /// Conflicting directed contract `(from_cid, to_cid)` pairs from `TurnConflict`.
    contract_turn_conflicts: HashSet<((u64, u64), (u64, u64))>,
    /// Mapping from `StreetContract` `u64` lane IDs to runtime `LaneId`s.
    contract_lanes: HashMap<u64, LaneId>,
    /// Directed `(from_cid, to_cid)` contract turn arcs stored so cross-tile arcs wire up
    /// automatically as neighboring 256 m tiles arrive.
    pending_contract_arcs: Vec<(u64, u64)>,
}

impl Network {
    /// Are the two occupants close enough in height to share road space?
    /// An older lane build without surveyed heights still uses its levels.
    pub fn shares_surface(&self, (a_level, a_y): (i8, f64), (b_level, b_y): (i8, f64)) -> bool {
        match self.surface_clearance_m {
            Some(clearance) if a_y.is_finite() && b_y.is_finite() => (a_y - b_y).abs() < clearance,
            _ => a_level == b_level,
        }
    }

    pub fn new(timing: SignalTiming) -> Self {
        Network {
            walk_map: None,
            timing,
            turn_restrictions: Arc::from([]),
            lanes: vec![],
            free_lanes: vec![],
            lane_by_key: HashMap::new(),
            nodes: vec![],
            free_nodes: vec![],
            node_by_key: HashMap::new(),
            footways: vec![],
            free_footways: vec![],
            foot_nodes: vec![],
            free_foot_nodes: vec![],
            foot_node_by_key: HashMap::new(),
            junctions: vec![],
            free_junctions: vec![],
            interned: HashMap::new(),
            tiles: HashMap::new(),
            merge_max_lateral_m: 0.0,
            following_time_gap_s: None,
            bend_braking: false,
            open_lanes: false,
            contain_walk_corners: false,
            surface_clearance_m: None,
            model_footprints: None,
            kerb_wait_max_s: crate::consts::KERB_WAIT_MAX_S,
            driving_side: DrivingSide::Right,
            emergency_rule: EmergencyCorridorRule::CurbPullOver,
            parking_map: ParkingMap::default(),
            contract_signal_plans: Vec::new(),
            contract_crosswalks: Vec::new(),
            contract_crossbikes: Vec::new(),
            rail_crossings: Vec::new(),
            keep_clear_boxes: Vec::new(),
            ramp_meters: Vec::new(),
            queue_loops: Vec::new(),
            contract_crosswalk_idx: HashMap::new(),
            contract_crossbike_idx: HashMap::new(),
            contract_junction_approaches: HashMap::new(),
            contract_arc_meta: HashMap::new(),
            contract_turn_conflicts: HashSet::new(),
            contract_lanes: HashMap::new(),
            pending_contract_arcs: Vec::new(),
        }
    }

    pub fn contract_crosswalk(&self, id: u64) -> Option<&PedCrosswalkBand> {
        self.contract_crosswalk_idx
            .get(&id)
            .and_then(|&idx| self.contract_crosswalks.get(idx))
    }

    pub fn contract_crossbike(&self, id: u64) -> Option<&CrossbikeBand> {
        self.contract_crossbike_idx
            .get(&id)
            .and_then(|&idx| self.contract_crossbikes.get(idx))
    }

    pub fn rail_crossing(&self, crossing_id: u64) -> Option<&RailCrossingControl> {
        self.rail_crossings.iter().find(|rc| rc.id == crossing_id)
    }

    /// Deterministic operating phase of rail level crossing `crossing_id` at simulation `time`.
    /// `[0, warning_s)` = `Warning`, `[warning_s, warning_s + active_s)` = `Active`, remainder = `Clear`.
    pub fn rail_gate_phase(&self, crossing_id: u64, time: f64) -> RailGatePhase {
        let Some(rc) = self.rail_crossing(crossing_id) else {
            return RailGatePhase::Clear;
        };
        if !(rc.cycle_s > 0.0 && rc.cycle_s.is_finite()) {
            return RailGatePhase::Clear;
        }
        let phase = time.rem_euclid(rc.cycle_s);
        let warn = rc.warning_s.max(0.0);
        let active = rc.active_s.max(0.0);
        if phase < warn {
            RailGatePhase::Warning
        } else if phase < warn + active {
            RailGatePhase::Active
        } else {
            RailGatePhase::Clear
        }
    }

    /// True while rail crossing `crossing_id` is in its `Warning` or `Active` gate-down window.
    #[inline]
    pub fn rail_gate_closed(&self, crossing_id: u64, time: f64) -> bool {
        self.rail_gate_phase(crossing_id, time) != RailGatePhase::Clear
    }

    pub fn ramp_meter(&self, meter_id: u64) -> Option<&RampMeterSpec> {
        self.ramp_meters.iter().find(|m| m.id == meter_id)
    }

    /// Deterministic ramp-meter cycle state: `(cycle_index, is_green, cars_per_green)`.
    pub fn ramp_meter_cycle(&self, meter_id: u64, time: f64) -> Option<(u64, bool, u8)> {
        let meter = self.ramp_meter(meter_id)?;
        let green_s = meter.green_s.max(0.1);
        let red_s = meter.red_s.max(0.1);
        let cycle_s = green_s + red_s;
        let t = time.max(0.0);
        let cycle_idx = (t / cycle_s).floor() as u64;
        let phase = t - cycle_idx as f64 * cycle_s;
        Some((cycle_idx, phase < green_s, meter.cars_per_green.max(1)))
    }

    /// Sibling contract approach lanes sharing `junction_id` (may have distinct trimmed-mouth nodes).
    pub fn junction_approaches(&self, junction_id: u64) -> &[LaneId] {
        self.contract_junction_approaches
            .get(&junction_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// True when `StreetContract::traffic_graph.conflicts` recorded a direct conflict between
    /// directed contract lane transitions `(from_a -> to_a)` and `(from_b -> to_b)`.
    pub fn contract_arcs_conflict(&self, from_a: u64, to_a: u64, from_b: u64, to_b: u64) -> bool {
        self.contract_turn_conflicts.contains(&((from_a, to_a), (from_b, to_b)))
            || self.contract_turn_conflicts.contains(&((from_b, to_b), (from_a, to_a)))
    }

    pub fn with_driving_side(mut self, side: DrivingSide) -> Self {
        self.driving_side = side;
        self
    }

    pub fn with_emergency_rule(mut self, rule: EmergencyCorridorRule) -> Self {
        self.emergency_rule = rule;
        self
    }

    pub fn has_contract(&self) -> bool {
        !self.contract_lanes.is_empty()
    }

    /// Whether any resident tile carries 2D building-wall occluders.
    pub fn has_occluders(&self) -> bool {
        self.tiles.values().any(|t| !t.occluders.is_empty())
    }

    /// True if any building wall segment lies strictly between `from` and `to` in 2D plan space.
    /// Interior parameter bounds `(0.02, 0.98)` avoid false occlusion from a wall immediately behind
    /// the camera or immediately behind a sidewalk spawn point.
    pub fn occluded_2d(&self, from: P2, to: P2) -> bool {
        let dx = to[0] - from[0];
        let dz = to[1] - from[1];
        if dx * dx + dz * dz < 1.0 {
            return false;
        }
        let min_x = from[0].min(to[0]);
        let max_x = from[0].max(to[0]);
        let min_z = from[1].min(to[1]);
        let max_z = from[1].max(to[1]);
        let t0 = TileKey::of(min_x, min_z);
        let t1 = TileKey::of(max_x, max_z);
        for tx in t0.x..=t1.x {
            for tz in t0.z..=t1.z {
                let Some(tile) = self.tiles.get(&TileKey { x: tx, z: tz }) else { continue };
                for &[a, b] in &tile.occluders {
                    if a[0].max(b[0]) < min_x
                        || a[0].min(b[0]) > max_x
                        || a[1].max(b[1]) < min_z
                        || a[1].min(b[1]) > max_z
                    {
                        continue;
                    }
                    let ex = b[0] - a[0];
                    let ez = b[1] - a[1];
                    let denom = dx * ez - dz * ex;
                    if denom.abs() < 1e-9 {
                        continue;
                    }
                    let qx = a[0] - from[0];
                    let qz = a[1] - from[1];
                    let t = (qx * ez - qz * ex) / denom;
                    if t <= 0.02 || t >= 0.98 {
                        continue;
                    }
                    let u = (qx * dz - qz * dx) / denom;
                    if (0.0..=1.0).contains(&u) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn contract_lane(&self, contract_id: u64) -> Option<LaneId> {
        self.contract_lanes.get(&contract_id).copied()
    }

    pub(crate) fn with_turn_restrictions(mut self, turns: Arc<[TrafficTurn]>) -> Self {
        self.turn_restrictions = turns;
        self
    }

    /// Use cooked model dimensions for the traffic this network admits.
    /// Install before creating its fleet.
    pub fn with_model_footprints(mut self, report: Arc<crate::vehicle_catalogue::ScaleReport>, selection_seed: Option<u32>) -> Self {
        self.model_footprints = Some((report, selection_seed));
        self
    }

    /// Model selected for this ID by the configured fleet asset report.
    pub fn driving_model(&self, seed: u32, id: u32, kind: u8) -> Option<&crate::vehicle_catalogue::Vehicle> {
        let (report, selection_seed) = self.model_footprints.as_ref()?;
        report.vehicle(selection_seed.unwrap_or(seed), id, kind)
    }

    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.interned.get(s) {
            return i;
        }
        let i = self.interned.len() as u32;
        self.interned.insert(s.to_string(), i);
        i
    }

    fn node_for(&mut self, p: P2) -> NodeId {
        let k = node_key(p);
        for dx in -1..=1 {
            for dz in -1..=1 {
                if let Some(&id) = self.node_by_key.get(&(k.0 + dx, k.1 + dz)) {
                    let n = &self.nodes[id as usize];
                    if geom::hypot(n.pos[0] - p[0], n.pos[1] - p[1]) <= NODE_TOLERANCE_M {
                        return id;
                    }
                }
            }
        }
        let node = Node { key: k, pos: p, incoming: vec![], outgoing: vec![], movements: vec![], conflicts: vec![], words: 0 };
        let id = if let Some(free) = self.free_nodes.pop() {
            self.nodes[free as usize] = node;
            free
        } else {
            self.nodes.push(node);
            (self.nodes.len() - 1) as NodeId
        };
        self.node_by_key.insert(k, id);
        id
    }

    fn foot_node_for(&mut self, key: &str, pos: P2) -> u32 {
        if let Some(&id) = self.foot_node_by_key.get(key) {
            return id;
        }
        let node = FootNode { key: key.to_string(), pos, ends: vec![], signal: NONE };
        let id = if let Some(free) = self.free_foot_nodes.pop() {
            self.foot_nodes[free as usize] = node;
            free
        } else {
            self.foot_nodes.push(node);
            (self.foot_nodes.len() - 1) as u32
        };
        self.foot_node_by_key.insert(key.to_string(), id);
        id
    }

    /// Resident counts: (lanes, footways, nodes, foot nodes, junctions, tiles).
    pub fn resident(&self) -> (usize, usize, usize, usize, usize, usize) {
        (
            self.lanes.iter().filter(|l| l.alive).count(),
            self.footways.iter().filter(|f| f.alive).count(),
            self.nodes.len() - self.free_nodes.len(),
            self.foot_nodes.len() - self.free_foot_nodes.len(),
            self.junctions.len() - self.free_junctions.len(),
            self.tiles.len(),
        )
    }

    /// Admit one delivery of tiles.
    pub fn add(&mut self, build: NetworkBuild) {
        if let Some(side) = build.driving_side {
            self.driving_side = side;
        }
        if let Some(rule) = build.emergency_rule {
            self.emergency_rule = rule;
        }
        self.contain_walk_corners |= build.contain_walk_corners;
        self.bend_braking |= build.bend_braking;
        self.open_lanes |= build.open_lanes;
        self.surface_clearance_m = build.surface_clearance_m.or(self.surface_clearance_m);
        if build.merge_max_lateral_m > 0.0 {
            self.merge_max_lateral_m = build.merge_max_lateral_m;
        }
        if let Some(gap) = build.following_time_gap_s {
            self.following_time_gap_s = Some(gap);
        }
        for t in &build.tiles {
            self.tiles.entry(*t).or_default();
        }
        // Junctions first: lanes and footways refer to them.
        let mut junction_ids: Vec<JunctionId> = Vec::with_capacity(build.junctions.len());
        for input in build.junctions.iter() {
            let j = SignalJunction::build(input, &self.timing);
            if j.cycle_s > self.kerb_wait_max_s {
                self.kerb_wait_max_s = j.cycle_s;
            }
            let tile = input.tile.map_or_else(|| TileKey::of(j.centre[0], j.centre[1]), |(x, z)| TileKey { x, z });
            let id = if let Some(free) = self.free_junctions.pop() {
                self.junctions[free as usize] = j;
                free
            } else {
                self.junctions.push(j);
                (self.junctions.len() - 1) as JunctionId
            };
            self.tiles.entry(tile).or_default().junctions.push(id);
            junction_ids.push(id);
        }
        // Lanes.
        let mut ids: Vec<LaneId> = Vec::with_capacity(build.lanes.len());
        for lb in &build.lanes {
            let start = self.node_for(lb.start_node);
            let end = self.node_for(lb.end_node);
            let segment = self.intern(&lb.segment);
            let street = self.intern(&lb.street);
            let cum = geom::cumulative(&lb.points);
            let length = *cum.last().unwrap_or(&0.0);
            let bends = if build.continuous_lane_heading {
                lb.points.windows(3).zip(cum.iter().skip(1)).filter_map(|(p, &arc)| {
                    let (ax, az) = (p[1][0] - p[0][0], p[1][1] - p[0][1]);
                    let (bx, bz) = (p[2][0] - p[1][0], p[2][1] - p[1][1]);
                    let scale = ax.hypot(az) * bx.hypot(bz);
                    let cross = (ax * bz - az * bx).abs();
                    let dot = ax * bx + az * bz;
                    if scale == 0.0 || (cross <= 1e-6 * scale && dot >= 0.0) {
                        return None;
                    }
                    let tan_half_turn = if dot >= 0.0 {
                        cross / (scale + dot)
                    } else {
                        (scale - dot) / cross
                    };
                    Some(LaneBend { arc, tan_half_turn })
                }).collect()
            } else {
                Vec::new()
            };
            let mid = lb.points[lb.points.len() / 2];
            let tile = lb.tile.unwrap_or_else(|| TileKey::of(mid[0], mid[1]));
            let control = match lb.control {
                ControlKind::Signal { junction, axis, stop_offset_m, bar_depth_m, drawn, turn_on_red } => {
                    ControlKind::Signal {
                        junction: junction_ids[junction as usize],
                        axis,
                        stop_offset_m,
                        bar_depth_m,
                        drawn,
                        turn_on_red,
                    }
                }
                other => other,
            };
            let role = if !matches!(lb.role, LaneRole::BikeOnly | LaneRole::TramOnly)
                && crate::stalls::is_fillmore_geary_north_red_bus_lane(&lb.points)
            {
                LaneRole::BusOnly
            } else {
                lb.role
            };
            let lane = Lane {
                alive: true,
                key: lb.key.clone(),
                tile,
                segment,
                street,
                highway: lb.highway.clone(),
                priority: geom::highway_priority(&lb.highway),
                role,
                painted_through_mapped: lb.painted_through_mapped,
                width: lb.width,
                pts: lb.points.clone(),
                cum,
                length,
                start_node: start,
                end_node: end,
                max_speed: lb.max_speed,
                control,
                links: vec![],
                explicit: None,
                terminus: true,
                hold: [0.0; 4],
                passing: None,
                passing_right: None,
                level: lb.level,
                continuous_heading: build.continuous_lane_heading,
                vehicle_envelope: None,
                bends,
                surface: Vec::new(),
                carriageway_spans: Box::default(),
                junction_pads: [None, None],
                pavement_patches: Box::default(),
                through_bends: [None, None],
                outer_lane_side: 0,
                shoulder: None,
                split_pockets: Vec::new(),
                zipper_merge: None,
                incoming_merges: Vec::new(),
                contract_id: None,
                contract_junction_id: None,
                in_roundabout: false,
                roundabout_id: None,
                no_lane_change_zones: Vec::new(),
                yields_to_crosswalks: Vec::new(),
                yields_to_crossbikes: Vec::new(),
            };
            let id = if let Some(free) = self.free_lanes.pop() {
                self.lanes[free as usize] = lane;
                free
            } else {
                self.lanes.push(lane);
                (self.lanes.len() - 1) as LaneId
            };
            self.lane_by_key.insert(lb.key.clone(), id);
            self.tiles.entry(tile).or_default().lanes.push(id);
            ids.push(id);
        }
        for (k, lb) in build.lanes.iter().enumerate() {
            if let Some(out) = &lb.outgoing {
                let explicit = out
                    .iter()
                    .enumerate()
                    .map(|(i, &o)| (build.lanes[o as usize].key.clone(), lb.legal.as_ref().map(|l| l[i])))
                    .collect();
                self.lanes[ids[k] as usize].explicit = Some(explicit);
            }
        }
        for (from, pass) in &build.passing {
            self.lanes[ids[*from as usize] as usize].passing = Some(LanePass { to: ids[pass.to as usize], span: pass.span });
        }
        for (from, pass) in &build.passing_right {
            self.lanes[ids[*from as usize] as usize].passing_right = Some(LanePass { to: ids[pass.to as usize], span: pass.span });
        }
        for (source, envelope) in build.vehicle_envelopes {
            self.lanes[ids[source as usize] as usize].vehicle_envelope = Some(envelope);
        }
        for (source, surface) in build.lane_surfaces {
            self.lanes[ids[source as usize] as usize].surface = surface;
        }
        for (source, spans) in build.lane_carriageway_spans {
            self.lanes[ids[source as usize] as usize].carriageway_spans = surface::merge_intervals(spans).into_boxed_slice();
        }
        for (source, pads) in build.lane_junctions {
            let lane = &mut self.lanes[ids[source as usize] as usize];
            lane.junction_pads = pads.map(|pad| pad.and_then(|p| LaneJunction::new(p, &lane.pts, &lane.cum, &lane.carriageway_spans)));
            lane.stitch_junction_grades();
        }
        for (source, patches) in build.lane_pavement_patches {
            self.lanes[ids[source as usize] as usize].pavement_patches = patches.into_boxed_slice();
        }
        for (source, bends) in build.lane_through_bends {
            self.lanes[ids[source as usize] as usize].through_bends = bends;
        }
        for (source, side) in build.lane_outer_side {
            self.lanes[ids[source as usize] as usize].outer_lane_side = side;
        }
        for (source, shoulder) in build.emergency_shoulders {
            self.lanes[ids[source as usize] as usize].shoulder = Some(shoulder);
        }
        for pocket in build.split_pockets {
            let from_lane = ids[pocket.from_lane as usize];
            let to_lane = ids[pocket.to_lane as usize];
            self.lanes[from_lane as usize].split_pockets.push(SplitPocket {
                from_lane,
                to_lane,
                target_role: pocket.target_role,
                preselect_start_s: pocket.preselect_start_s,
                solid_line_s: pocket.solid_line_s,
            });
        }
        for merge in build.zipper_merges {
            let dropping_lane = ids[merge.dropping_lane as usize];
            let continuing_lane = ids[merge.continuing_lane as usize];
            self.lanes[dropping_lane as usize].zipper_merge = Some(ZipperMerge {
                dropping_lane,
                continuing_lane,
                merge_start_s: merge.merge_start_s,
                merge_end_s: merge.merge_end_s,
                priority: merge.priority,
            });
            let inc = &mut self.lanes[continuing_lane as usize].incoming_merges;
            if !inc.contains(&dropping_lane) {
                inc.push(dropping_lane);
            }
        }
        for (source, meta) in build.lane_contract_meta {
            let id = ids[source as usize];
            let lane = &mut self.lanes[id as usize];
            lane.contract_id = Some(meta.contract_id);
            lane.contract_junction_id = meta.contract_junction_id;
            lane.in_roundabout = meta.in_roundabout;
            lane.roundabout_id = meta.roundabout_id;
            lane.no_lane_change_zones = meta.no_lane_change_zones;
            lane.yields_to_crosswalks = meta.yields_to_crosswalks;
            lane.yields_to_crossbikes = meta.yields_to_crossbikes;
            if let Some(jid) = meta.contract_junction_id {
                let list = self.contract_junction_approaches.entry(jid).or_default();
                if !list.contains(&id) {
                    list.push(id);
                }
            }
        }
        // Node in/out lists for the new lanes, then relink everything touching them.
        let mut touched: Vec<NodeId> = vec![];
        for &id in &ids {
            let (s, e) = (self.lanes[id as usize].start_node, self.lanes[id as usize].end_node);
            self.nodes[s as usize].outgoing.push(id);
            self.nodes[e as usize].incoming.push(id);
            touched.push(s);
            touched.push(e);
        }
        // Footways.
        for fnb in &build.foot_nodes {
            let id = self.foot_node_for(&fnb.key, fnb.pos);
            if let Some(sig) = fnb.signal {
                self.foot_nodes[id as usize].signal = junction_ids[sig as usize];
            }
        }
        let mut foot_ids: Vec<FootwayId> = Vec::with_capacity(build.footways.len());
        for (k, fb) in build.footways.iter().enumerate() {
            let activity = build.footway_activity.get(k).copied().unwrap_or_default();
            let map = self.walk_map.as_ref().filter(|_| activity.deck_height_m <= 0.05);
            let path = map.map(|m| m.route(&fb.points));
            let passable = !matches!(path, Some(None));
            let pts = path.flatten().unwrap_or_else(|| fb.points.clone());
            let cum = geom::cumulative(&pts);
            let visits = map.filter(|_| passable).map_or_else(Vec::new, |m| m.visits(&pts, &cum)).into_boxed_slice();
            let length = *cum.last().unwrap_or(&0.0);
            let mid = fb.points[fb.points.len() / 2];
            let tile = fb.tile.unwrap_or_else(|| TileKey::of(mid[0], mid[1]));
            let segment = self.intern(&fb.segment);
            let mut ends = [
                FootEnd { node: NONE, kerb_trim: fb.ends[0].kerb_trim, crossing_arc: fb.ends[0].crossing_arc, no_crossing: fb.ends[0].no_crossing, zebra_only: fb.ends[0].zebra_only },
                FootEnd { node: NONE, kerb_trim: fb.ends[1].kerb_trim, crossing_arc: fb.ends[1].crossing_arc, no_crossing: fb.ends[1].no_crossing, zebra_only: fb.ends[1].zebra_only },
            ];
            if let Some(keys) = &fb.node_keys {
                for (e, end) in ends.iter_mut().enumerate() {
                    // A footway whose node the build did not list: the node sits at its end.
                    let pos = fb.points[if e == 0 { 0 } else { fb.points.len() - 1 }];
                    end.node = self.foot_node_for(&keys[e], pos);
                }
            }
            let fw = Footway {
                visits,
                alive: passable,
                tile,
                pts,
                cum,
                length,
                weight: crate::consts::sidewalk_class_weight(&fb.highway).max(0.01),
                segment,
                road_side: fb.road_side,
                normal: fb.normal,
                cross: [NONE; 2],
                original_arc_start: fb.original_arc_start,
                ends,
                routable: fb.node_keys.is_some(),
                activity,
            };
            let id = if let Some(free) = self.free_footways.pop() {
                self.footways[free as usize] = fw;
                free
            } else {
                self.footways.push(fw);
                (self.footways.len() - 1) as FootwayId
            };
            foot_ids.push(id);
            self.tiles.entry(tile).or_default().footways.push(id);
        }
        for (k, fb) in build.footways.iter().enumerate() {
            let id = foot_ids[k];
            self.footways[id as usize].cross = fb.cross_index.map(|ci| {
                ci.map_or(NONE, |ci| foot_ids[ci as usize])
            });
            for e in 0..2u8 {
                let node = self.footways[id as usize].ends[e as usize].node;
                if node != NONE {
                    self.foot_nodes[node as usize].ends.push((id, e));
                }
            }
        }
        for seg in build.segments {
            let mid = seg.points[seg.points.len() / 2];
            self.tiles.entry(TileKey::of(mid[0], mid[1])).or_default().segments.push(seg);
        }
        for edge in build.occluders {
            let ta = TileKey::of(edge[0][0], edge[0][1]);
            let tb = TileKey::of(edge[1][0], edge[1][1]);
            let tm = TileKey::of(0.5 * (edge[0][0] + edge[1][0]), 0.5 * (edge[0][1] + edge[1][1]));
            self.tiles.entry(tm).or_default().occluders.push(edge);
            if ta != tm {
                self.tiles.entry(ta).or_default().occluders.push(edge);
            }
            if tb != tm && tb != ta {
                self.tiles.entry(tb).or_default().occluders.push(edge);
            }
        }
        touched.sort_unstable();
        touched.dedup();
        self.relink_nodes(&touched);
    }

    /// Ingest a worldwide creator-bound [`StreetContract`] (RHT or LHT) emitted by
    /// `eo-streetscape`, translating contract lane/arc/taper/merge/shoulder/parking/signal
    /// records into runtime network slots without any region-specific branches.
    pub fn add_contract(&mut self, contract: &StreetContract, dims: &StreetDims) -> HashMap<u64, LaneId> {
        let mut build = NetworkBuild {
            driving_side: Some(contract.driving_side),
            emergency_rule: Some(contract.traffic_graph.emergency_corridor),
            merge_max_lateral_m: dims.city_lane_m,
            following_time_gap_s: Some(dims.following_time_gap_s),
            continuous_lane_heading: true,
            ..Default::default()
        };
        let mut local_idx: HashMap<u64, LaneId> = HashMap::new();
        let mut contract_keys: Vec<(u64, String)> = Vec::new();
        let mut lane_meta: Vec<(u64, u64, i8, i8, bool, bool, f64, f64)> = Vec::new();
        let mut approach_controls: Vec<ApproachControl> = Vec::new();
        let mut lane_cids: Vec<u64> = Vec::new();

        // Pre-index TurnArc metadata (junction_id, yields_to_crosswalks, yields_to_crossbikes,
        // legal, protected_arrow_only) and TurnConflict pairs before building lanes so `relink_nodes`
        // immediately sees every law.
        let mut arc_junction_by_from: HashMap<u64, u64> = HashMap::new();
        let mut lane_cw_yields: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut lane_cb_yields: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut arc_endpoints_by_id: HashMap<u64, (u64, u64)> = HashMap::new();
        for arc in &contract.traffic_graph.turn_arcs {
            if arc.id != 0 {
                arc_endpoints_by_id.insert(arc.id, (arc.from_lane_id, arc.to_lane_id));
            }
            if arc.junction_id != 0 {
                arc_junction_by_from.entry(arc.from_lane_id).or_insert(arc.junction_id);
            }
            if arc.legal {
                let cws = lane_cw_yields.entry(arc.from_lane_id).or_default();
                for &cw in &arc.yields_to_crosswalks {
                    if !cws.contains(&cw) {
                        cws.push(cw);
                    }
                }
                let cbs = lane_cb_yields.entry(arc.from_lane_id).or_default();
                for &cb in &arc.yields_to_crossbikes {
                    if !cbs.contains(&cb) {
                        cbs.push(cb);
                    }
                }
            }
            self.contract_arc_meta.insert(
                (arc.from_lane_id, arc.to_lane_id),
                ContractArcMeta {
                    legal: arc.legal,
                    yields_to_crosswalks: arc.yields_to_crosswalks.clone(),
                    yields_to_crossbikes: arc.yields_to_crossbikes.clone(),
                    protected_arrow_only: arc.protected_arrow_only,
                },
            );
        }
        for c in &contract.traffic_graph.conflicts {
            if let (Some(&pair_a), Some(&pair_b)) = (
                arc_endpoints_by_id.get(&c.arc_a),
                arc_endpoints_by_id.get(&c.arc_b),
            ) {
                self.contract_turn_conflicts.insert((pair_a, pair_b));
            }
        }

        for dl in &contract.traffic_graph.lanes {
            if dl.centerline_3d.len() < 2 || dl.role == ContractLaneRole::EmergencyShoulder {
                continue;
            }
            let points: Vec<P2> = dl.centerline_3d.iter().map(|&[x, _, z]| [x, z]).collect();
            let cum = geom::cumulative(&points);
            let length = *cum.last().unwrap_or(&0.0);
            if length <= 1e-3 {
                continue;
            }
            let idx = build.lanes.len() as LaneId;
            let key = format!("contract:{}", dl.id);
            let street = if dl.way_id.is_empty() {
                format!("corridor:{}", dl.corridor_id)
            } else {
                dl.way_id.clone()
            };
            let surface: Vec<[f64; 2]> = cum
                .iter()
                .zip(dl.centerline_3d.iter())
                .map(|(&s, p)| [s, p[1]])
                .collect();
            build.lane_surfaces.push((idx, surface));
            if let Some(env) = VehicleEnvelope::new(dl.envelope.max_length_m, dl.envelope.max_width_m) {
                build.vehicle_envelopes.push((idx, env));
            }
            let mid = points[points.len() / 2];
            let tile = TileKey::of(mid[0], mid[1]);
            if !build.tiles.contains(&tile) {
                build.tiles.push(tile);
            }
            let initial_control = match dl.approach_control {
                ApproachControl::Stop { all_way, stop_offset_m } => ControlKind::MappedStop {
                    id: dl.id,
                    all_way,
                    stop_offset_m: stop_offset_m.max(0.0),
                    bar_depth_m: dims.limit_line_width_m,
                },
                ApproachControl::Yield { stop_offset_m } => ControlKind::Yield {
                    stop_offset_m: stop_offset_m.max(0.0),
                    to_ring: false,
                    roundabout_id: 0,
                },
                ApproachControl::YieldToRing { roundabout_id, stop_offset_m } => ControlKind::Yield {
                    stop_offset_m: stop_offset_m.max(0.0),
                    to_ring: true,
                    roundabout_id,
                },
                ApproachControl::RampMeter { meter_id, stop_offset_m } => ControlKind::RampMeter {
                    meter_id,
                    stop_offset_m: stop_offset_m.max(0.0),
                },
                ApproachControl::RailGate { crossing_id, stop_offset_m } => ControlKind::RailGate {
                    crossing_id,
                    stop_offset_m: stop_offset_m.max(0.0),
                },
                ApproachControl::Uncontrolled | ApproachControl::Signal { .. } => ControlKind::None,
            };
            let contract_junction_id = match dl.approach_control {
                ApproachControl::Signal { junction_id, .. } if junction_id != 0 => Some(junction_id),
                _ => arc_junction_by_from.get(&dl.id).copied(),
            };
            build.lane_contract_meta.push((
                idx,
                LaneContractMeta {
                    contract_id: dl.id,
                    contract_junction_id,
                    in_roundabout: dl.in_roundabout,
                    roundabout_id: dl.roundabout_id,
                    no_lane_change_zones: dl.no_lane_change_zones.clone(),
                    yields_to_crosswalks: lane_cw_yields.remove(&dl.id).unwrap_or_default(),
                    yields_to_crossbikes: lane_cb_yields.remove(&dl.id).unwrap_or_default(),
                },
            ));
            build.lanes.push(LaneBuild {
                key: key.clone(),
                segment: format!("corridor:{}", dl.corridor_id),
                street,
                highway: match dl.kind {
                    crate::contract::StripKind::Ramp
                    | crate::contract::StripKind::AccelerationLane => "motorway_link",
                    crate::contract::StripKind::SharedStreet
                    | crate::contract::StripKind::SharedYield
                    | crate::contract::StripKind::Alley => "living_street",
                    _ => "secondary",
                }
                .to_string(),
                role: dl.role.to_geom_role(),
                painted_through_mapped: !matches!(dl.role, ContractLaneRole::AllMovements),
                width: dl.width_m.max(dims.bike_lane_min_m),
                start_node: points[0],
                end_node: *points.last().unwrap(),
                points,
                max_speed: dl.speed_limit_mps.max(1.0),
                control: initial_control,
                outgoing: None,
                legal: None,
                tile: Some(tile),
                level: dl.level_id,
            });
            local_idx.insert(dl.id, idx);
            contract_keys.push((dl.id, key));
            approach_controls.push(dl.approach_control);
            lane_cids.push(dl.id);
            lane_meta.push((
                dl.id,
                dl.corridor_id,
                dl.direction,
                dl.level_id,
                dl.left_change_legal,
                dl.right_change_legal,
                length,
                dl.speed_limit_mps,
            ));
        }

        // Wire explicit turn arcs from the contract graph (honoring `TurnArc::legal`).
        let mut arcs_by_from: HashMap<LaneId, Vec<(LaneId, bool)>> = HashMap::new();
        for arc in &contract.traffic_graph.turn_arcs {
            if let (Some(&from), Some(&to)) = (local_idx.get(&arc.from_lane_id), local_idx.get(&arc.to_lane_id)) {
                arcs_by_from.entry(from).or_default().push((to, arc.legal));
            }
        }
        for (from, list) in arcs_by_from {
            let (out, leg): (Vec<u32>, Vec<bool>) = list.into_iter().unzip();
            build.lanes[from as usize].outgoing = Some(out);
            build.lanes[from as usize].legal = Some(leg);
        }

        // Wire `RailCrossingControl::controlled_lane_ids` and `RampMeterSpec::lane_ids` for lanes
        // that did not redundantly populate `ApproachControl` (never overriding HOV bypass lanes).
        for rc in &contract.traffic_graph.rail_crossings {
            for &cid in &rc.controlled_lane_ids {
                if let Some(&idx) = local_idx.get(&cid)
                    && matches!(build.lanes[idx as usize].control, ControlKind::None)
                    && matches!(approach_controls[idx as usize], ApproachControl::Uncontrolled)
                {
                    build.lanes[idx as usize].control = ControlKind::RailGate {
                        crossing_id: rc.id,
                        stop_offset_m: rc.stop_line_setback_m.max(0.0),
                    };
                }
            }
        }
        for meter in &contract.traffic_graph.ramp_meters {
            for &cid in &meter.lane_ids {
                if meter.hov_bypass_lane_id == Some(cid) {
                    continue;
                }
                if let Some(&idx) = local_idx.get(&cid)
                    && matches!(build.lanes[idx as usize].control, ControlKind::None)
                    && matches!(approach_controls[idx as usize], ApproachControl::Uncontrolled)
                {
                    let len = geom::cumulative(&build.lanes[idx as usize].points)
                        .last()
                        .copied()
                        .unwrap_or(0.0);
                    let stop_offset_m = if meter.stop_s > 0.0 && meter.stop_s <= len {
                        (len - meter.stop_s).max(0.0)
                    } else {
                        0.0
                    };
                    build.lanes[idx as usize].control = ControlKind::RampMeter {
                        meter_id: meter.id,
                        stop_offset_m,
                    };
                }
            }
        }

        // Passing links between adjacent same-corridor, same-direction travel lanes on both sides.
        let pass_sign = contract.driving_side.passing_side_sign();
        for &(id_a, corr_a, dir_a, lvl_a, left_ok, right_ok, len_a, _) in &lane_meta {
            let a_idx = local_idx[&id_a];
            let lane_a = &build.lanes[a_idx as usize];
            if lane_a.role != LaneRole::Through && lane_a.role != LaneRole::ThroughOnly {
                continue;
            }
            let a0 = lane_a.points[0];
            let a1 = *lane_a.points.last().unwrap();
            let (dx, dz) = (a1[0] - a0[0], a1[1] - a0[1]);
            let l = dx.hypot(dz);
            if l <= 1e-3 {
                continue;
            }
            for (side_sign, is_right_pass) in [(pass_sign, false), (-pass_sign, true)] {
                let can_pass = if side_sign > 0.0 { left_ok } else { right_ok };
                if !can_pass {
                    continue;
                }
                let (px, pz) = ((dz / l) * side_sign, -(dx / l) * side_sign);
                let mut best: Option<(f64, LaneId)> = None;
                for &(id_b, corr_b, dir_b, lvl_b, ..) in &lane_meta {
                    if id_b == id_a || corr_b != corr_a || dir_b != dir_a || lvl_b != lvl_a {
                        continue;
                    }
                    let b_idx = local_idx[&id_b];
                    let lane_b = &build.lanes[b_idx as usize];
                    if lane_b.role.is_turn_only() || matches!(lane_b.role, LaneRole::BikeOnly | LaneRole::BusOnly) {
                        continue;
                    }
                    let b0 = lane_b.points[0];
                    let lat = (b0[0] - a0[0]) * px + (b0[1] - a0[1]) * pz;
                    if lat > 0.5 && lat <= dims.state_lane_m * 1.6 && best.is_none_or(|(d, _)| lat < d) {
                        best = Some((lat, b_idx));
                    }
                }
                if let Some((_, b_idx)) = best {
                    let pass = LanePass { to: b_idx, span: [0.0, len_a] };
                    if is_right_pass {
                        build.passing_right.push((a_idx, pass));
                    } else {
                        build.passing.push((a_idx, pass));
                    }
                }
            }
        }

        // 1->2 splits / turn-only pockets and 2->1 lane-drop zipper merges.
        let mut merged_drops: std::collections::HashSet<LaneId> = Default::default();
        for mz in &contract.traffic_graph.merges {
            if let (Some(&drop_idx), Some(&cont_idx)) = (
                local_idx.get(&mz.dropping_lane_id),
                local_idx.get(&mz.continuing_lane_id),
            ) {
                merged_drops.insert(drop_idx);
                build.zipper_merges.push(ZipperMerge {
                    dropping_lane: drop_idx,
                    continuing_lane: cont_idx,
                    merge_start_s: mz.start_s,
                    merge_end_s: mz.end_s,
                    priority: mz.priority,
                });
            }
        }
        for taper in &contract.traffic_graph.tapers {
            let Some(&from_idx) = local_idx.get(&taper.from_lane_id) else { continue };
            let from_len = geom::cumulative(&build.lanes[from_idx as usize].points)
                .last()
                .copied()
                .unwrap_or(0.0);
            match taper.kind {
                TaperKind::Split1To2 | TaperKind::TurnPocket | TaperKind::DecelLane => {
                    let taper_len = if taper.length_m > 0.0 { taper.length_m } else { dims.turn_bay_taper_m };
                    let preselect_start_s = taper.start_s.clamp(0.0, from_len);
                    let solid_line_s = (preselect_start_s + taper_len).clamp(preselect_start_s, from_len);
                    for to_cid in &taper.to_lane_ids {
                        if let Some(&to_idx) = local_idx.get(to_cid) {
                            if to_idx == from_idx {
                                continue;
                            }
                            let target_role = build.lanes[to_idx as usize].role;
                            build.split_pockets.push(SplitPocket {
                                from_lane: from_idx,
                                to_lane: to_idx,
                                target_role,
                                preselect_start_s,
                                solid_line_s,
                            });
                        }
                    }
                }
                TaperKind::Drop2To1 | TaperKind::ParallelAccelLane => {
                    if !merged_drops.contains(&from_idx)
                        && let Some(&to_idx) = taper.to_lane_ids.first().and_then(|id| local_idx.get(id))
                    {
                        let speed = build.lanes[from_idx as usize].max_speed;
                        let width = build.lanes[from_idx as usize].width;
                        let taper_len = if taper.length_m > 0.0 {
                            taper.length_m
                        } else {
                            dims.lane_drop_taper_m(width, speed)
                        };
                        let start_s = taper.start_s.clamp(0.0, from_len);
                        let end_s = (start_s + taper_len).clamp(start_s, from_len);
                        build.zipper_merges.push(ZipperMerge {
                            dropping_lane: from_idx,
                            continuing_lane: to_idx,
                            merge_start_s: start_s,
                            merge_end_s: end_s,
                            priority: taper.merge_priority,
                        });
                    }
                }
                TaperKind::WidthChange => {}
            }
        }

        // Verified emergency shoulders.
        for sh in &contract.traffic_graph.emergency_shoulders {
            if let Some(&idx) = local_idx.get(&sh.lane_id) {
                build.emergency_shoulders.push((
                    idx,
                    RuntimeShoulder {
                        curb_side: sh.curb_side,
                        offset_m: sh.offset_m,
                        width_m: sh.width_m,
                        level: sh.level_id,
                    },
                ));
            }
        }

        // Wire `ControlKind::Signal` + `JunctionInput`:
        // 1. Authoritative direct matching by `ApproachControl::Signal { junction_id, stop_offset_m, turn_on_red_allowed }`.
        // 2. Backward-compat spatial matching fallback ONLY for `ApproachControl::Uncontrolled` lanes
        //    when a `signal_plan` has no explicit `ApproachControl::Signal` approaches.
        let mut explicit_sig_by_jid: HashMap<u64, Vec<(usize, f64, bool)>> = HashMap::new();
        for (li, &ac) in approach_controls.iter().enumerate() {
            if let ApproachControl::Signal { junction_id, stop_offset_m, turn_on_red_allowed } = ac {
                explicit_sig_by_jid
                    .entry(junction_id)
                    .or_default()
                    .push((li, stop_offset_m.max(0.0), turn_on_red_allowed));
            }
        }

        let wire_signal_group = |build: &mut NetworkBuild,
                                 junction_id: u64,
                                 centre: P2,
                                 approaches: Vec<(usize, f64, Option<f64>, bool, bool)>| {
            // Tuple: (lane_idx, bearing, explicit_stop_offset_opt, turn_on_red, drawn)
            if approaches.is_empty() {
                return;
            }
            let base_b = approaches[0].1;
            let mut ax0 = Vec::new();
            let mut ax1 = Vec::new();
            for entry in approaches {
                let mut d = (entry.1 - base_b).abs() % std::f64::consts::PI;
                if d > std::f64::consts::FRAC_PI_2 {
                    d = std::f64::consts::PI - d;
                }
                if d <= std::f64::consts::FRAC_PI_4 {
                    ax0.push(entry);
                } else {
                    ax1.push(entry);
                }
            }
            let axis_groups: Vec<(f64, Vec<(usize, f64, Option<f64>, bool, bool)>)> = if ax1.is_empty() {
                vec![(base_b, ax0)]
            } else {
                vec![
                    (base_b, ax0),
                    ((base_b + std::f64::consts::FRAC_PI_2).rem_euclid(std::f64::consts::PI), ax1),
                ]
            };
            let j_idx = build.junctions.len() as JunctionId;
            let mut axes = Vec::with_capacity(axis_groups.len());
            let mut crossing_m = Vec::with_capacity(axis_groups.len());
            for (ai, (bearing, members_entries)) in axis_groups.into_iter().enumerate() {
                let mut members = Vec::with_capacity(members_entries.len());
                let mut span = 0.0f64;
                for (li, _, explicit_stop, turn_on_red, drawn) in members_entries {
                    let lane_len = geom::cumulative(&build.lanes[li].points).last().copied().unwrap_or(0.0);
                    let stop_offset = explicit_stop.unwrap_or_else(|| {
                        (dims.crosswalk_m + dims.limit_line_setback_m).min((lane_len * 0.30).max(0.5))
                    });
                    build.lanes[li].control = ControlKind::Signal {
                        junction: j_idx,
                        axis: ai as u8,
                        stop_offset_m: stop_offset,
                        bar_depth_m: dims.limit_line_width_m,
                        drawn,
                        turn_on_red,
                    };
                    span += build.lanes[li].width;
                    members.push(crate::signals::MemberInput {
                        lane: li as u32,
                        highway: build.lanes[li].highway.clone(),
                        posted_mps: build.lanes[li].max_speed,
                        recorded_mps: Some(build.lanes[li].max_speed),
                        stop_offset_m: stop_offset,
                        carriageway_half_m: Some(build.lanes[li].width),
                    });
                }
                axes.push(crate::signals::AxisInput { bearing, members });
                crossing_m.push(span.max(dims.city_lane_m * 2.0));
            }
            let j_tile = TileKey::of(centre[0], centre[1]);
            build.junctions.push(JunctionInput {
                signal_ids: vec![format!("contract-sig:{junction_id}")],
                centre,
                phase_offset: 0.0,
                orphan: false,
                axes,
                crossing_m,
                tile: Some((j_tile.x, j_tile.z)),
            });
        };

        let lane_bearing = |lb: &LaneBuild| -> Option<f64> {
            if lb.points.len() < 2 {
                return None;
            }
            let p_end = lb.points[lb.points.len() - 1];
            let p_prev = lb.points[lb.points.len() - 2];
            let dx = p_end[0] - p_prev[0];
            let dz = p_end[1] - p_prev[1];
            if dx.hypot(dz) < 1e-4 {
                return None;
            }
            Some(dx.atan2(dz).rem_euclid(std::f64::consts::PI))
        };

        for sp in &contract.signal_plans {
            if sp.phases.is_empty() {
                continue;
            }
            let c = sp.center_xz;
            if let Some(explicit_lanes) = explicit_sig_by_jid.remove(&sp.junction_id) {
                let approaches: Vec<_> = explicit_lanes
                    .into_iter()
                    .filter_map(|(li, stop_off, tor)| {
                        let b = lane_bearing(&build.lanes[li])?;
                        Some((li, b, Some(stop_off), tor, true))
                    })
                    .collect();
                wire_signal_group(&mut build, sp.junction_id, c, approaches);
                continue;
            }
            // Backward-compatibility spatial fallback: ONLY for `ApproachControl::Uncontrolled` lanes.
            let mut approaches = Vec::new();
            for (li, lb) in build.lanes.iter().enumerate() {
                if !matches!(approach_controls[li], ApproachControl::Uncontrolled)
                    || lb.level != 0
                    || lb.role == LaneRole::BikeOnly
                    || !matches!(lb.control, ControlKind::None)
                    || lb.points.len() < 2
                {
                    continue;
                }
                let p_end = lb.points[lb.points.len() - 1];
                let p_prev = lb.points[lb.points.len() - 2];
                let to_cx = c[0] - p_end[0];
                let to_cz = c[1] - p_end[1];
                let dist_c = to_cx.hypot(to_cz);
                if dist_c > 36.0 {
                    continue;
                }
                let dx = p_end[0] - p_prev[0];
                let dz = p_end[1] - p_prev[1];
                let dl = dx.hypot(dz);
                if dl < 1e-4 {
                    continue;
                }
                if dist_c > 0.5 && (dx * to_cx + dz * to_cz) / (dl * dist_c) < 0.40 {
                    continue;
                }
                let bearing = dx.atan2(dz).rem_euclid(std::f64::consts::PI);
                approaches.push((li, bearing, None, sp.turn_on_red_allowed, false));
            }
            if approaches.len() >= 2 {
                // Spatial fallback requires 2 distinct crossing axes (same as legacy contract ingest).
                let base_b = approaches[0].1;
                let has_cross = approaches.iter().any(|&(_, b, ..)| {
                    let mut d = (b - base_b).abs() % std::f64::consts::PI;
                    if d > std::f64::consts::FRAC_PI_2 {
                        d = std::f64::consts::PI - d;
                    }
                    d > std::f64::consts::FRAC_PI_4
                });
                if has_cross {
                    wire_signal_group(&mut build, sp.junction_id, c, approaches);
                }
            }
        }

        // Any explicit `ApproachControl::Signal` whose `junction_id` had no `IntersectionSignalPlan`
        // still gets a synchronized controller so its stop line and `turn_on_red` policy are enforced.
        if !explicit_sig_by_jid.is_empty() {
            let mut leftover: Vec<(u64, Vec<(usize, f64, bool)>)> = explicit_sig_by_jid.into_iter().collect();
            leftover.sort_by_key(|(jid, _)| *jid);
            for (jid, explicit_lanes) in leftover {
                let mut sum_x = 0.0;
                let mut sum_z = 0.0;
                let mut count = 0usize;
                let mut approaches = Vec::new();
                for (li, stop_off, tor) in explicit_lanes {
                    if let Some(b) = lane_bearing(&build.lanes[li]) {
                        let p_end = *build.lanes[li].points.last().unwrap();
                        sum_x += p_end[0];
                        sum_z += p_end[1];
                        count += 1;
                        approaches.push((li, b, Some(stop_off), tor, true));
                    }
                }
                if count > 0 {
                    let centre = [sum_x / count as f64, sum_z / count as f64];
                    wire_signal_group(&mut build, jid, centre, approaches);
                }
            }
        }

        let _ = lane_cids;
        self.add(build);

        // Merge contract-level parking, crosswalks, crossbikes, signal plans, rail crossings,
        // keep-clear boxes, ramp meters, and queue loops (deduped by ID).
        for bay in &contract.parking_map.bays {
            if !self.parking_map.bays.iter().any(|b| b.id == bay.id) {
                self.parking_map.bays.push(bay.clone());
            }
        }
        for mask in &contract.parking_map.no_park_masks {
            if !self.parking_map.no_park_masks.iter().any(|m| m.id == mask.id) {
                self.parking_map.no_park_masks.push(mask.clone());
            }
        }
        for cw in &contract.pedestrian_graph.crosswalks {
            if !self.contract_crosswalk_idx.contains_key(&cw.id) {
                let idx = self.contract_crosswalks.len();
                self.contract_crosswalks.push(cw.clone());
                self.contract_crosswalk_idx.insert(cw.id, idx);
            }
        }
        for cb in &contract.pedestrian_graph.crossbikes {
            if !self.contract_crossbike_idx.contains_key(&cb.id) {
                let idx = self.contract_crossbikes.len();
                self.contract_crossbikes.push(cb.clone());
                self.contract_crossbike_idx.insert(cb.id, idx);
            }
        }
        for sp in &contract.signal_plans {
            if !self.contract_signal_plans.iter().any(|p| p.junction_id == sp.junction_id) {
                self.contract_signal_plans.push(sp.clone());
            }
        }
        for rc in &contract.traffic_graph.rail_crossings {
            if !self.rail_crossings.iter().any(|x| x.id == rc.id) {
                self.rail_crossings.push(rc.clone());
            }
        }
        for kcb in &contract.traffic_graph.keep_clear_boxes {
            if !self.keep_clear_boxes.iter().any(|x| x.id == kcb.id) {
                self.keep_clear_boxes.push(kcb.clone());
            }
        }
        for rm in &contract.traffic_graph.ramp_meters {
            if !self.ramp_meters.iter().any(|x| x.id == rm.id) {
                self.ramp_meters.push(rm.clone());
            }
        }
        for ql in &contract.traffic_graph.queue_loops {
            if !self.queue_loops.iter().any(|x| x.id == ql.id) {
                self.queue_loops.push(ql.clone());
            }
        }

        let mut mapped = HashMap::with_capacity(contract_keys.len());
        for (cid, key) in contract_keys {
            if let Some(id) = self.lane_by_key(&key) {
                self.contract_lanes.insert(cid, id);
                mapped.insert(cid, id);
            }
        }

        // Stitch cross-tile `turn_arcs` cleanly as neighboring tiles arrive (preserving `legal`).
        for arc in &contract.traffic_graph.turn_arcs {
            if !self.pending_contract_arcs.contains(&(arc.from_lane_id, arc.to_lane_id)) {
                self.pending_contract_arcs.push((arc.from_lane_id, arc.to_lane_id));
            }
        }
        let mut relink_nodes: Vec<NodeId> = Vec::new();
        for &(from_cid, to_cid) in &self.pending_contract_arcs {
            let (Some(&from_id), Some(&to_id)) = (
                self.contract_lanes.get(&from_cid),
                self.contract_lanes.get(&to_cid),
            ) else {
                continue;
            };
            if !self.lanes[from_id as usize].alive || !self.lanes[to_id as usize].alive {
                continue;
            }
            let arc_legal = self.contract_arc_meta.get(&(from_cid, to_cid)).map_or(true, |m| m.legal);
            let to_key = format!("contract:{to_cid}");
            let explicit = self.lanes[from_id as usize].explicit.get_or_insert_with(Vec::new);
            let had_key = explicit.iter().any(|(k, _)| k == &to_key);
            if !had_key {
                explicit.push((to_key, Some(arc_legal)));
            }
            let already_linked = self.lanes[from_id as usize].links.iter().any(|l| l.to == to_id);
            if !had_key || !already_linked {
                relink_nodes.push(self.lanes[from_id as usize].end_node);
            }
        }
        if !relink_nodes.is_empty() {
            relink_nodes.sort_unstable();
            relink_nodes.dedup();
            self.relink_nodes(&relink_nodes);
        }
        if self.pending_contract_arcs.len() > 8192 {
            let live = &self.contract_lanes;
            let lanes = &self.lanes;
            self.pending_contract_arcs.retain(|&(f, t)| {
                let f_ok = live.get(&f).map_or(true, |&id| lanes[id as usize].alive);
                let t_ok = live.get(&t).map_or(true, |&id| lanes[id as usize].alive);
                f_ok && t_ok
            });
        }
        mapped
    }

    /// Withdraw one tile's lanes and footways. Agents on them are moved off by their regions.
    pub fn remove_tile(&mut self, tile: TileKey) -> usize {
        let Some(content) = self.tiles.remove(&tile) else { return 0 };
        let mut touched = vec![];
        for &id in &content.lanes {
            let lane = &mut self.lanes[id as usize];
            if !lane.alive {
                continue;
            }
            lane.alive = false;
            lane.links.clear();
            let (s, e, key) = (lane.start_node, lane.end_node, lane.key.clone());
            self.lane_by_key.remove(&key);
            self.nodes[s as usize].outgoing.retain(|&l| l != id);
            self.nodes[e as usize].incoming.retain(|&l| l != id);
            touched.push(s);
            touched.push(e);
            self.free_lanes.push(id);
        }
        for &id in &content.footways {
            let fw = &mut self.footways[id as usize];
            if !fw.alive {
                continue;
            }
            fw.alive = false;
            let nodes = [fw.ends[0].node, fw.ends[1].node];
            for n in nodes {
                if n == NONE {
                    continue;
                }
                let node = &mut self.foot_nodes[n as usize];
                node.ends.retain(|&(f, _)| f != id);
                if node.ends.is_empty() && !node.key.is_empty() {
                    let key = std::mem::take(&mut node.key);
                    node.signal = NONE;
                    self.foot_node_by_key.remove(&key);
                    self.free_foot_nodes.push(n);
                }
            }
            self.free_footways.push(id);
        }
        // A junction whose tile leaves controls nothing; its slot is reused.
        for &j in &content.junctions {
            let junction = &mut self.junctions[j as usize];
            junction.orphan = true;
            junction.degenerate = true;
            junction.axes.clear();
            self.free_junctions.push(j);
            for node in self.foot_nodes.iter_mut() {
                if node.signal == j {
                    node.signal = NONE;
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        self.relink_nodes(&touched);
        // Nodes nothing arrives at or leaves from any more are freed.
        for &n in &touched {
            let node = &mut self.nodes[n as usize];
            if node.incoming.is_empty() && node.outgoing.is_empty() && node.pos[0].is_finite() {
                self.node_by_key.remove(&node.key);
                node.pos = [f64::NAN, f64::NAN];
                node.movements.clear();
                node.conflicts.clear();
                self.free_nodes.push(n);
            }
        }
        content.lanes.len() + content.footways.len()
    }

    /// Re-derive successors, plans, the box conflict matrix and the junction
    /// holds for every lane arriving at these nodes.
    fn relink_nodes(&mut self, nodes: &[NodeId]) {
        for &n in nodes {
            let mut incoming = self.nodes[n as usize].incoming.clone();
            incoming.sort_by(|a, b| self.lanes[*a as usize].key.cmp(&self.lanes[*b as usize].key));
            for &lane in &incoming {
                self.relink_lane(lane);
            }
            if self.open_lanes {
                self.open_added_lanes(n);
            }
            self.rebuild_conflicts(n);
            self.rebuild_holds(&incoming);
        }
    }

    /// (`open_lanes`) Each lane leaving node `n` that no lane enters by a
    /// drivable link, where a through lane of another segment that keeps its
    /// own drivable through continuation reaches it by a straight sideways
    /// step of about a lane (at most `OPENING_LATERAL_SLACK` lane-change
    /// widths, `merge_max_lateral_m`), is entered from the nearest such lane on
    /// the merge curve (`geom::through_opening_plan`). One lane becoming two
    /// where one way meets the next left the new lane reachable only by
    /// spawning on it (1,251 lanes on the shipped map).
    fn open_added_lanes(&mut self, n: NodeId) {
        let incoming = self.nodes[n as usize].incoming.clone();
        let outgoing = self.nodes[n as usize].outgoing.clone();
        let max_lateral = self.merge_max_lateral_m * OPENING_LATERAL_SLACK;
        for &o in &outgoing {
            let out = &self.lanes[o as usize];
            if !out.alive
                || incoming.iter().any(|&i| self.lanes[i as usize].links.iter().any(|l| l.to == o && l.drivable))
            {
                continue;
            }
            let mut best: Option<(f64, &str, LaneId, usize, Plan)> = None;
            for &i in &incoming {
                let lane = &self.lanes[i as usize];
                if !lane.alive || lane.segment == out.segment
                    || !lane.links.iter().any(|l| l.drivable && l.movement == Movement::Through)
                {
                    continue;
                }
                let Some(k) = lane.links.iter().position(|l| l.to == o && l.movement == Movement::Through) else { continue };
                let Some(plan) = geom::through_opening_plan(&lane.pts, lane.length, &out.pts, out.length, max_lateral, f64::INFINITY) else {
                    continue;
                };
                let step = plan.lateral_step.abs();
                let nearer = best.as_ref().is_none_or(|(s, key, ..)| step < *s - 1e-9 || ((step - *s).abs() <= 1e-9 && lane.key.as_str() < *key));
                if nearer {
                    best = Some((step, lane.key.as_str(), i, k, plan));
                }
            }
            if let Some((_, _, i, k, plan)) = best {
                let link = &mut self.lanes[i as usize].links[k];
                link.plan = Some(plan);
                link.drivable = true;
                link.opening = true;
            }
        }
    }

    fn turns_from<'a>(&'a self, lane: &'a Lane) -> impl Iterator<Item = &'a TrafficTurn> {
        let at = self.nodes[lane.end_node as usize].pos;
        self.turn_restrictions.iter().filter(move |turn| {
            (turn.position[0] - at[0]).hypot(turn.position[1] - at[1]) <= NODE_TOLERANCE_M
                && source_way(&lane.key) == Some(turn.from_way.as_str())
        })
    }

    fn relink_lane(&mut self, id: LaneId) {
        let lane = &self.lanes[id as usize];
        if !lane.alive {
            return;
        }
        let mut succ: Vec<(LaneId, Option<bool>)> = match &lane.explicit {
            Some(list) => list.iter().filter_map(|(k, legal)| self.lane_by_key.get(k).map(|&l| (l, *legal))).collect(),
            None => {
                let mut v: Vec<LaneId> = self.nodes[lane.end_node as usize]
                    .outgoing
                    .iter()
                    .copied()
                    .filter(|&o| o != id && self.lanes[o as usize].segment != lane.segment)
                    .collect();
                v.sort_by(|a, b| self.lanes[*a as usize].key.cmp(&self.lanes[*b as usize].key));
                v.into_iter().map(|l| (l, None)).collect()
            }
        };
        let restrictions: Vec<_> = self.turns_from(lane).collect();
        let signed_continuation = restrictions.iter().any(|turn| turn.only);
        succ.retain(|(l, _)| {
            let exit = &self.lanes[*l as usize];
            if restrictions.iter().any(|turn| {
                let named_exit = source_way(&exit.key) == Some(turn.to_way.as_str());
                named_exit != turn.only
            }) {
                return false;
            }
            let separated = match (self.surface_clearance_m, lane.surface_at(lane.length), exit.surface_at(0.0)) {
                (Some(clearance), Some(a), Some(b)) => (a - b).abs() >= clearance,
                _ => false,
            };
            exit.alive && !separated
        });
        let lane = &self.lanes[id as usize];
        let siblings: Vec<SiblingExit> = succ
            .iter()
            .map(|(l, _)| {
                let o = &self.lanes[*l as usize];
                SiblingExit { points: &o.pts, length: o.length, allows_through: o.role.allows(Movement::Through) }
            })
            .collect();
        let curb_turn = self.driving_side.curb_turn();
        let report = self.model_footprints.as_ref().map(|(report, _)| report.as_ref());
        let mut links = Vec::with_capacity(succ.len());
        let mut curb_fits: Vec<Option<(bool, bool)>> = Vec::with_capacity(succ.len());
        for (k, (to, legal)) in succ.iter().enumerate() {
            let o = &self.lanes[*to as usize];
            let movement = if signed_continuation { Movement::Through } else { geom::classify_movement(&lane.pts, &o.pts) };
            let mut plan = geom::junction_plan(
                &lane.pts,
                lane.length,
                &o.pts,
                o.length,
                &siblings,
                k,
                lane.painted_through_mapped,
                self.merge_max_lateral_m,
                f64::INFINITY,
            );
            let mut curb_fit = None;
            if signed_continuation && let Some(fitted) = geom::view_area_continuation(&lane.pts, &o.pts, f64::INFINITY) {
                plan = Some(fitted);
            } else if movement == Movement::Through && let Some(pavement) = lane.through_bend_to(o)
                && let Some(bend) = plan.as_ref().and_then(|p| {
                    through_bend::select(lane, o, p, pavement, report)
                })
            {
                plan = Some(bend);
            } else if !signed_continuation
                && (movement == curb_turn || movement == Movement::Through)
                && let Some(pad) = lane.junction_to(o)
                && let Some(ordinary) = plan.as_ref().filter(|p| p.kind == geom::PlanKind::Arc && p.drivable())
            {
                let fit = through_bend::select_contained_turn(lane, o, ordinary, pad, report);
                if movement == curb_turn {
                    curb_fit = Some((fit.sedan_wheels_ok, fit.bus_wheels_ok));
                }
                plan = Some(fit.plan);
            }
            if let Some(p) = plan.as_mut().filter(|p| p.kind == geom::PlanKind::Line && p.drivable())
                && p.arc_len == geom::LEGACY_LINE_MIN_M
                && lane.continuous_heading && o.continuous_heading
            {
                let start = lane.pts[lane.pts.len() - 1];
                let end = o.pts[0];
                let approach_y = lane.surface_at(lane.length);
                let exit_y = o.surface_at(0.0);
                let same_level = lane.level == o.level;
                if same_level && start == end && approach_y == exit_y {
                    // Keep the movement and its claims. The aligned lanes already
                    // meet and have no intervening distance to spend at the node.
                    p.arc_len = 0.0;
                } else if let Some((a, b)) = approach_y.zip(exit_y) {
                    let distance = geom::hypot(end[0] - start[0], end[1] - start[1]);
                    let tolerance = crate::native::MOUTH_HEIGHT_MATCH_M;
                    // Release unused motion only across a measured continuous seam.
                    // A mismatched height keeps its existing transition profile.
                    if distance > 0.0 && distance < geom::LEGACY_LINE_MIN_M && (a - b).abs() <= tolerance
                        && (same_level || (lane.level == 0) != (o.level == 0) && distance <= NODE_TOLERANCE_M
                            && lane.drawn_grade_reaches(lane.length) && o.drawn_grade_reaches(0.0))
                        && lane.junction_to(o).is_none_or(|pad| [0.0, 0.5, 1.0].into_iter().all(|fraction| {
                            let (x, z, _) = p.pose_at(p.arc_len * fraction);
                            let expected = a + (b - a) * fraction;
                            pad.height_near([x, z], expected).is_none_or(|y| (y - expected).abs() <= tolerance)
                        }))
                    {
                        p.arc_len = distance;
                    }
                }
            }
            let mut drivable = plan.as_ref().is_none_or(|p| p.drivable());
            let mut legal = legal.unwrap_or_else(|| signed_continuation || lane.role.allows(movement));
            // TWLTL cannot be used as a continuous through-travel lane (neither exiting
            // straight through nor entering straight through from an upstream block).
            if movement == Movement::Through
                && (lane.role == LaneRole::TwoWayLeftTurn || o.role == LaneRole::TwoWayLeftTurn)
            {
                legal = false;
                if lane.contract_id.is_some() {
                    drivable = false;
                }
            }
            let (yields_to_crosswalks, yields_to_crossbikes, protected_arrow_only) =
                if let (Some(from_cid), Some(to_cid)) = (lane.contract_id, o.contract_id) {
                    if let Some(meta) = self.contract_arc_meta.get(&(from_cid, to_cid)) {
                        if !meta.legal {
                            legal = false;
                            drivable = false;
                        }
                        (
                            meta.yields_to_crosswalks.clone(),
                            meta.yields_to_crossbikes.clone(),
                            meta.protected_arrow_only,
                        )
                    } else {
                        (Vec::new(), Vec::new(), false)
                    }
                } else {
                    (Vec::new(), Vec::new(), false)
                };
            let weight = if legal { lane.role.route_weight(movement) } else { 0.0 };
            links.push(Link {
                to: *to,
                movement,
                legal,
                weight,
                drivable,
                plan,
                opening: false,
                yields_to_crosswalks,
                yields_to_crossbikes,
                protected_arrow_only,
            });
            curb_fits.push(curb_fit);
        }
        // Multi-lane outer-lane discipline (CVC §22100 / worldwide equivalent):
        // on unpainted 2+ lane same-direction approaches, the median-most lane
        // never crosses lanes for a curb turn (and the curb-most lane never
        // crosses lanes for a median turn) whenever another legal drivable exit
        // exists.
        if lane.explicit.is_none()
            && lane.role == LaneRole::Through
            && lane.outer_lane_side != 0
            && !signed_continuation
        {
            let forbidden = if lane.outer_lane_side < 0 {
                self.driving_side.curb_turn()
            } else {
                self.driving_side.median_turn()
            };
            if links.iter().any(|l| l.drivable && l.legal && l.movement != forbidden) {
                for l in &mut links {
                    if l.movement == forbidden {
                        l.legal = false;
                        l.weight = 0.0;
                    }
                }
            }
        }
        // Curb-turn carriageway containment: when a multi-lane receiving road
        // offers a wider receiving lane that clears the corner without mounting
        // the sidewalk, disallow tight curb-cutting sibling lanes; if even a
        // sedan's wheels climb the sidewalk on a tight acute corner, disallow
        // that link whenever another legal drivable exit exists.
        if lane.explicit.is_none() && !signed_continuation {
            let mut seg_best: HashMap<u32, (bool, bool)> = HashMap::new();
            for (idx, link) in links.iter().enumerate() {
                if link.drivable && link.legal && link.movement == curb_turn
                    && let Some((sedan_ok, bus_ok)) = curb_fits[idx]
                {
                    let seg = self.lanes[link.to as usize].segment;
                    let entry = seg_best.entry(seg).or_insert((false, false));
                    entry.0 |= sedan_ok;
                    entry.1 |= bus_ok;
                }
            }
            for (idx, link) in links.iter_mut().enumerate() {
                if !(link.drivable && link.legal && link.movement == curb_turn) {
                    continue;
                }
                let Some((sedan_ok, bus_ok)) = curb_fits[idx] else { continue };
                let seg = self.lanes[link.to as usize].segment;
                let (any_sedan, any_bus) = seg_best.get(&seg).copied().unwrap_or((false, false));
                if (any_bus && !bus_ok) || (!any_bus && any_sedan && !sedan_ok) {
                    link.legal = false;
                    link.weight = 0.0;
                }
            }
            for idx in 0..links.len() {
                if !(links[idx].drivable && links[idx].legal && links[idx].movement == curb_turn) {
                    continue;
                }
                let Some((sedan_ok, _)) = curb_fits[idx] else { continue };
                if !sedan_ok {
                    let has_other_legal = links.iter().enumerate().any(|(j, l)| {
                        j != idx && l.drivable && l.legal && curb_fits[j].is_none_or(|(s, _)| s)
                    });
                    if has_other_legal {
                        links[idx].legal = false;
                        links[idx].weight = 0.0;
                    }
                }
            }
        }
        let terminus = !links.iter().any(|l| l.drivable);
        let lane = &mut self.lanes[id as usize];
        lane.links = links;
        lane.terminus = terminus;
    }

    /// Two movements through one node conflict when their driven paths cross
    /// or pass within presented body width plus corner-swing margin of each
    /// other, or they land on the same lane - the box mutex then admits them
    /// one at a time. Movements from the same lane never conflict here (the
    /// queue on that lane orders them).
    fn rebuild_conflicts(&mut self, n: NodeId) {
        let max_w = f64::from(
            crate::consts::PRESENTED_WIDTH.into_iter().fold(0.0f32, f32::max),
        );
        // Use standard passenger-car length for the kind-agnostic static box
        // conflict bitset (heavy trucks and 12 m buses are additionally checked
        // per-body by `swept_claims_clear`, `turn_path_clear`, and `rebuild_holds`
        // so wide multi-lane arterials do not statically lock out parallel turns).
        let sweep_l = f64::from(crate::consts::PRESENTED_LENGTH[0]);
        let base_clearance = max_w + crate::consts::CROSS_LATERAL_MARGIN;
        let obb_w = max_w + crate::consts::CROSS_LATERAL_MARGIN * 0.5;

        let mut movements: Vec<(LaneId, u16)> = vec![];
        let mut paths: Vec<[P2; 9]> = vec![];
        let mut path_yaws: Vec<[f64; 9]> = vec![];
        let mut turning: Vec<bool> = vec![];
        let mut box_reach = 0.0f64;

        for &l in &self.nodes[n as usize].incoming {
            let lane = &self.lanes[l as usize];
            if !lane.alive {
                continue;
            }
            for (k, link) in lane.links.iter().enumerate() {
                if !link.drivable {
                    continue;
                }
                let mut samples = [[0.0; 2]; 9];
                let mut yaws = [0.0f64; 9];
                let out = &self.lanes[link.to as usize];
                for (i, (s, yaw)) in samples.iter_mut().zip(yaws.iter_mut()).enumerate() {
                    let u = i as f64 / 8.0;
                    match &link.plan {
                        Some(p) => {
                            let (x, z, y) = p.pose_at(u * p.arc_len);
                            *s = [x, z];
                            *yaw = y;
                        }
                        None => {
                            let a = lane.pts[lane.pts.len() - 1];
                            let b = out.pts[0];
                            *s = [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
                            *yaw = (b[0] - a[0]).atan2(b[1] - a[1]);
                        }
                    }
                }
                let is_turn = match &link.plan {
                    Some(p) if p.kind == geom::PlanKind::Arc && p.radius.is_finite() && p.radius > 0.0
                        && p.theta.abs() >= crate::consts::TURN_MIN_ANGLE =>
                    {
                        box_reach = box_reach.max(p.entry_setback).max(p.exit_arc);
                        true
                    }
                    Some(p) if p.kind == geom::PlanKind::Merge && p.radius.is_finite() && p.radius > 0.0 => {
                        let base_yaw = yaws[0];
                        let max_dev = yaws.iter().map(|&y| geom::wrap_pi(y - base_yaw).abs()).fold(0.0f64, f64::max);
                        if max_dev >= crate::consts::TURN_MIN_ANGLE {
                            box_reach = box_reach.max(p.entry_setback).max(p.exit_arc);
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                movements.push((l, k as u16));
                paths.push(samples);
                path_yaws.push(yaws);
                turning.push(is_turn);
            }
        }
        box_reach = box_reach.min(crate::consts::TURN_SETBACK_MAX);

        // Straight through movements can have near-zero `plan.arc_len` right at
        // the node while an adjacent turning vehicle swings its tail into their
        // approach/exit lane within `box_reach`. Sample those corridors once
        // with their tangent headings for swept-body OBB overlap tests.
        let corridors: Vec<Vec<(P2, f64)>> = movements
            .iter()
            .enumerate()
            .map(|(idx, &(l, k))| {
                if box_reach <= 0.0 || turning[idx] {
                    return Vec::new();
                }
                let lane = &self.lanes[l as usize];
                let link = &lane.links[k as usize];
                if link.plan.as_ref().is_some_and(|p| p.kind != geom::PlanKind::Line) {
                    return Vec::new();
                }
                let out = &self.lanes[link.to as usize];
                let mut pts = Vec::with_capacity(10);
                let in_span = box_reach.min(lane.length);
                let out_span = box_reach.min(out.length);
                for step in 1..=5 {
                    let d = in_span * (step as f64 / 5.0);
                    let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, (lane.length - d).max(0.0));
                    pts.push(([x, z], dx.atan2(dz)));
                }
                for step in 1..=5 {
                    let d = out_span * (step as f64 / 5.0);
                    let (x, z, dx, dz, _) = geom::at_arc(&out.pts, &out.cum, d.min(out.length));
                    pts.push(([x, z], dx.atan2(dz)));
                }
                pts
            })
            .collect();

        let obb_overlap = |pa: P2, ya: f64, pb: P2, yb: f64| -> bool {
            geom::obb_penetration(
                (pa[0], pa[1], ya, sweep_l, obb_w),
                (pb[0], pb[1], yb, sweep_l, obb_w),
            ) > 0.0
        };

        let m = movements.len();
        let words = m.div_ceil(64).max(1);
        let mut conflicts = vec![0u64; m * words];
        for a in 0..m {
            for b in (a + 1)..m {
                let (la, ka) = movements[a];
                let (lb, kb) = movements[b];
                if la == lb {
                    continue;
                }
                let ta = self.lanes[la as usize].links[ka as usize].to;
                let tb = self.lanes[lb as usize].links[kb as usize].to;
                let mut conflict = ta == tb;
                if !conflict {
                    'outer: for i in 0..8 {
                        for j in 0..8 {
                            if geom::segments_cross(paths[a][i], paths[a][i + 1], paths[b][j], paths[b][j + 1]) {
                                conflict = true;
                                break 'outer;
                            }
                        }
                    }
                }
                if !conflict {
                    let swept = turning[a] || turning[b];
                    'near: for (i, pa) in paths[a].iter().enumerate() {
                        for (j, pb) in paths[b].iter().enumerate() {
                            if geom::hypot(pa[0] - pb[0], pa[1] - pb[1]) < base_clearance
                                || (swept && obb_overlap(*pa, path_yaws[a][i], *pb, path_yaws[b][j]))
                            {
                                conflict = true;
                                break 'near;
                            }
                        }
                    }
                }
                if !conflict && turning[a] && !corridors[b].is_empty() {
                    'tail_a: for (i, pa) in paths[a].iter().enumerate() {
                        for &(pb, yb) in &corridors[b] {
                            if obb_overlap(*pa, path_yaws[a][i], pb, yb) {
                                conflict = true;
                                break 'tail_a;
                            }
                        }
                    }
                }
                if !conflict && turning[b] && !corridors[a].is_empty() {
                    'tail_b: for (j, pb) in paths[b].iter().enumerate() {
                        for &(pa, ya) in &corridors[a] {
                            if obb_overlap(pa, ya, *pb, path_yaws[b][j]) {
                                conflict = true;
                                break 'tail_b;
                            }
                        }
                    }
                }
                if conflict {
                    conflicts[a * words + b / 64] |= 1 << (b % 64);
                    conflicts[b * words + a / 64] |= 1 << (a % 64);
                }
            }
        }
        let node = &mut self.nodes[n as usize];
        node.movements = movements;
        node.conflicts = conflicts;
        node.words = words;
    }

    /// `junctionSamples(next, plan, body, clearance)`: the swept body of a
    /// movement, sampled every half metre through the fillet and one release
    /// length onto the exit lane. A held movement can include the return
    /// to the junction when the receiving lane loops back to it.
    pub(crate) fn junction_samples(
        &self, from: &Lane, next: LaneId, plan: &Plan, body: (f64, f64), clearance: f64, include_return: bool,
    ) -> (Vec<JunctionSample>, [f64; 4]) {
        let out = &self.lanes[next as usize];
        let available = (out.length - plan.exit_arc).max(0.0);
        let release = if include_return && out.end_node == from.end_node {
            available
        } else {
            available.min(body.0 / 2.0 + crate::consts::CLAIM_RELEASE_MARGIN_M + crate::consts::JUNCTION_SWEEP_STEP_M)
        };
        let total = plan.arc_len + release;
        let count = ((total / crate::consts::JUNCTION_SWEEP_STEP_M).ceil() as usize).max(1);
        let half_diag = geom::hypot(body.0, body.1) / 2.0;
        let mut stations: Vec<f64> = vec![0.0, plan.arc_len, total];
        for i in 0..=count {
            stations.push(total * i as f64 / count as f64);
        }
        for &arc in &out.cum {
            let d = plan.arc_len + arc - plan.exit_arc;
            if d > plan.arc_len && d < total {
                stations.push((d - 1e-7).max(plan.arc_len));
                stations.push((d + 1e-7).min(total));
            }
        }
        stations.sort_by(|a, b| a.total_cmp(b));
        stations.dedup();
        let motion = MovementPose::new(from, out, plan, body.0);
        let poses: Vec<(f64, f64, f64, f64)> = stations
            .iter()
            .map(|&d| {
                let (x, z, yaw) = motion.at(d);
                (x, z, yaw, d)
            })
            .collect();
        let mut samples = Vec::with_capacity(poses.len());
        let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for i in 0..poses.len() {
            let p = poses[i];
            let mut envelope = 0.0f64;
            for adj in [i.checked_sub(1), (i + 1 < poses.len()).then_some(i + 1)].into_iter().flatten() {
                let a = poses[adj];
                envelope = envelope.max((a.3 - p.3).abs() / 2.0 + half_diag * geom::wrap_pi(a.2 - p.2).abs() / 2.0);
            }
            let pad = envelope + clearance;
            let (w, l) = (body.1 + 2.0 * pad, body.0 + 2.0 * pad);
            let r = geom::hypot(w, l) / 2.0;
            samples.push(JunctionSample { body: (p.0, p.1, p.2, l, w), distance: p.3 });
            bounds = [bounds[0].min(p.0 - r), bounds[1].min(p.1 - r), bounds[2].max(p.0 + r), bounds[3].max(p.1 + r)];
        }
        (samples, bounds)
    }

    /// `junctionHoldFor(edge, car)` for every lane arriving at a node, every presented kind.
    fn rebuild_holds(&mut self, incoming: &[LaneId]) {
        let bus = (crate::consts::PRESENTED_LENGTH[3] as f64, crate::consts::PRESENTED_WIDTH[3] as f64);
        let mut sweeps = Vec::new();
        for &a in incoming {
            let lane = &self.lanes[a as usize];
            if !lane.alive {
                continue;
            }
            for link in &lane.links {
                if !link.drivable {
                    continue;
                }
                if let Some(plan) = &link.plan {
                    sweeps.push(self.junction_samples(lane, link.to, plan, bus, 0.3, false));
                }
            }
        }
        for &l in incoming {
            let lane = &self.lanes[l as usize];
            if !lane.alive {
                continue;
            }
            let mut hold = [0.0; 4];
            if !lane.links.is_empty() {
                for (kind, h) in hold.iter_mut().enumerate() {
                    let body = (crate::consts::PRESENTED_LENGTH[kind] as f64, crate::consts::PRESENTED_WIDTH[kind] as f64);
                    let radius = geom::hypot(body.1, body.0) / 2.0;
                    let mut setback = 0.0f64;
                    for (samples, b) in &sweeps {
                        for seg in 0..lane.pts.len() - 1 {
                            let (s, e) = (lane.pts[seg], lane.pts[seg + 1]);
                            let length = lane.cum[seg + 1] - lane.cum[seg];
                            if s[0].max(e[0]) + radius < b[0]
                                || s[0].min(e[0]) - radius > b[2]
                                || s[1].max(e[1]) + radius < b[1]
                                || s[1].min(e[1]) - radius > b[3]
                            {
                                continue;
                            }
                            let yaw = (e[0] - s[0]).atan2(e[1] - s[1]);
                            for sm in samples {
                                // The sample body as `presentedBody('bus', dims)` reads it.
                                let (x, z, heading, len, wid) = sm.body;
                                let (ol, ow) = (len.max(bus.0), wid.max(bus.1));
                                if let Some(gap) = crate::vehicles::cross_corridor_gap(
                                    s[0], s[1], yaw, body.0, body.1, x, z, heading, ol, ow, length,
                                ) {
                                    setback = setback.max(lane.length - lane.cum[seg] - gap);
                                }
                            }
                        }
                    }
                    *h = setback;
                }
            }
            self.lanes[l as usize].hold = hold;
        }
    }

    /// `cornerFilletFromArc(edge, next, arc)`: the plan a car at `arc` can still
    /// drive, re-planned with a smaller tangent when it is past the memoised entry.
    pub fn plan_from_arc(&self, lane: LaneId, link: usize, arc: f64) -> Option<Plan> {
        let l = &self.lanes[lane as usize];
        let k = l.links.get(link)?;
        if !k.drivable {
            return None;
        }
        let plan = k.plan.as_ref()?;
        let remaining = l.length - arc;
        if remaining >= plan.entry_setback - 1e-6 {
            return Some(plan.clone());
        }
        let o = &self.lanes[k.to as usize];
        if self.turns_from(l).any(|turn| turn.only) {
            return geom::view_area_continuation(&l.pts, &o.pts, remaining);
        }
        let cap = remaining + plan.along_in;
        if !(cap > 0.0) {
            return None;
        }
        if plan.kind == geom::PlanKind::Merge && let Some(pavement) = l.through_bend_to(o)
            && let Some(ordinary) = geom::corner_fillet(&l.pts, l.length, &o.pts, o.length, f64::INFINITY)
            && ordinary.kind == geom::PlanKind::Arc
        {
            return through_bend::replan(l, o, &ordinary, plan, remaining, pavement,
                self.model_footprints.as_ref().map(|(report, _)| report.as_ref()));
        }
        let siblings: Vec<SiblingExit> = l
            .links
            .iter()
            .map(|s| {
                let t = &self.lanes[s.to as usize];
                SiblingExit { points: &t.pts, length: t.length, allows_through: t.role.allows(Movement::Through) }
            })
            .collect();
        let replan = if k.opening {
            geom::through_opening_plan(&l.pts, l.length, &o.pts, o.length, self.merge_max_lateral_m * OPENING_LATERAL_SLACK, cap)?
        } else {
            geom::junction_plan(&l.pts, l.length, &o.pts, o.length, &siblings, link, l.painted_through_mapped, self.merge_max_lateral_m, cap)?
        };
        let steerable =
            matches!(replan.kind, geom::PlanKind::Arc | geom::PlanKind::Merge) && replan.radius >= crate::consts::TURN_RADIUS_MIN;
        if !(steerable && (replan.entry_setback - remaining).abs() <= 1e-6) {
            return None;
        }
        if k.movement == self.driving_side.curb_turn()
            && let Some(pad) = l.junction_to(o)
        {
            let report = self.model_footprints.as_ref().map(|(r, _)| r.as_ref());
            if through_bend::turn_wheels_fit(l, o, plan, pad, report)
                && !through_bend::turn_wheels_fit(l, o, &replan, pad, report)
            {
                return None;
            }
        }
        Some(replan)
    }

    /// Is link `link` of `lane` still drivable from `arc` (`cornerFilletFromArc` non-null)?
    pub fn link_reachable(&self, lane: LaneId, link: usize, arc: f64) -> bool {
        let l = &self.lanes[lane as usize];
        let Some(k) = l.links.get(link) else { return false };
        if !k.drivable {
            return false;
        }
        match &k.plan {
            Some(p) if l.length - arc >= p.entry_setback - 1e-6 => true,
            Some(_) => self.plan_from_arc(lane, link, arc).is_some(),
            None => true,
        }
    }

    /// `reachableSuccessors(edge, arc)` is non-empty.
    pub fn any_reachable(&self, lane: LaneId, arc: f64) -> bool {
        (0..self.lanes[lane as usize].links.len()).any(|k| self.link_reachable(lane, k, arc))
    }

    pub(crate) fn any_reachable_for(&self, lane: LaneId, arc: f64, length: f64, width: f64) -> bool {
        let from = &self.lanes[lane as usize];
        from.fits_vehicle(length, width) && from.links.iter().enumerate().any(|(k, link)| {
            self.lanes[link.to as usize].fits_vehicle(length, width) && self.link_reachable(lane, k, arc)
        })
    }

    pub(crate) fn any_reachable_for_kind(&self, lane: LaneId, arc: f64, kind: u16, length: f64, width: f64) -> bool {
        let from = &self.lanes[lane as usize];
        if !from.allows_vehicle(kind, length, width) {
            return false;
        }
        if let Some(zm) = from.zipper_merge {
            if arc < zm.merge_end_s && self.lanes[zm.continuing_lane as usize].allows_vehicle(kind, length, width) {
                return true;
            }
        }
        from.links.iter().enumerate().any(|(k, link)| {
            self.lanes[link.to as usize].allows_vehicle(kind, length, width) && self.link_reachable(lane, k, arc)
        })
    }

    /// Index of a movement in its node's table.
    pub fn movement_index(&self, node: NodeId, from: LaneId, link: u16) -> Option<usize> {
        self.nodes[node as usize].movements.iter().position(|&(l, k)| l == from && k == link)
    }

    #[inline]
    pub fn movements_conflict(&self, node: NodeId, a: usize, b: usize) -> bool {
        let n = &self.nodes[node as usize];
        n.conflicts[a * n.words + b / 64] & (1 << (b % 64)) != 0
    }

    pub fn lane_by_key(&self, key: &str) -> Option<LaneId> {
        self.lane_by_key.get(key).copied()
    }

    pub fn alive_lanes(&self) -> impl Iterator<Item = LaneId> + '_ {
        self.lanes.iter().enumerate().filter(|(_, l)| l.alive).map(|(i, _)| i as LaneId)
    }

    pub fn alive_footways(&self) -> impl Iterator<Item = FootwayId> + '_ {
        self.footways.iter().enumerate().filter(|(_, f)| f.alive).map(|(i, _)| i as FootwayId)
    }

    /// Tile contents within `radius` of a point.
    pub fn tiles_near(&self, x: f64, z: f64, radius: f64) -> impl Iterator<Item = &TileContent> + '_ {
        let lo = TileKey::of(x - radius, z - radius);
        let hi = TileKey::of(x + radius, z + radius);
        (lo.x..=hi.x).flat_map(move |tx| (lo.z..=hi.z).filter_map(move |tz| self.tiles.get(&TileKey { x: tx, z: tz })))
    }

    /// Is the point (at grade) inside a street carriageway by more than `inset` metres?
    pub fn on_carriageway(&self, x: f64, z: f64, inset: f64) -> bool {
        self.on_carriageway_at(x, z, inset, 0)
    }

    /// `on_carriageway` for a point on structure level `level`: only the
    /// carriageways of that level count.
    pub fn on_carriageway_at(&self, x: f64, z: f64, inset: f64, level: i8) -> bool {
        for t in self.tiles_near(x, z, 40.0) {
            for seg in &t.segments {
                if seg.level == level && geom::dist_to_polyline(&seg.points, x, z) < seg.half - inset {
                    return true;
                }
            }
        }
        false
    }

    /// The stop offset of a lane (`stopOffsetForEdge`): the painted bar of a controlled approach, else the legacy hold.
    #[inline]
    pub fn stop_offset(&self, lane: LaneId) -> f64 {
        match self.lanes[lane as usize].control {
            ControlKind::Signal { stop_offset_m, .. }
            | ControlKind::MappedStop { stop_offset_m, .. }
            | ControlKind::Yield { stop_offset_m, .. }
            | ControlKind::RampMeter { stop_offset_m, .. }
            | ControlKind::RailGate { stop_offset_m, .. } => stop_offset_m,
            _ => crate::consts::LEGACY_STOP_LINE,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::standards::{SignalTiming, Standards, StreetDims};
    use eo_data::sim_source::{TrafficJunction, TrafficSection};

    fn dims_and_timing() -> (StreetDims, SignalTiming) {
        let paths = eo_data::DataPaths::discover().unwrap();
        let stds = Standards::load(&paths).unwrap();
        (StreetDims::from_standards(&stds).unwrap(), SignalTiming::from_standards(&stds).unwrap())
    }

    fn lane_build(key: &str, segment: &str, width: f64, points: Vec<P2>, start_node: P2, end_node: P2) -> LaneBuild {
        LaneBuild {
            key: key.into(),
            segment: segment.into(),
            street: segment.into(),
            highway: "secondary".into(),
            role: LaneRole::Through,
            painted_through_mapped: false,
            width,
            points,
            start_node,
            end_node,
            max_speed: 10.0,
            control: ControlKind::None,
            outgoing: None,
            legal: None,
            tile: Some(TileKey::of(0.0, 0.0)),
            level: 0,
        }
    }

    fn section_rect(way: &str, a: P2, b: P2, half: f64) -> TrafficSection {
        TrafficSection {
            way: way.into(),
            points: vec![a, b],
            half,
            walks: [0.0; 2],
            walk_gaps: Default::default(),
            lanes: vec![],
            shared_bidirectional: false,
            paint_span: None,
            paint: vec![],
            crosses_road: false,
            surface: vec![],
            carriageway_spans: vec![],
            ribbon: None,
        }
    }

    fn drawn_pad(rim_xz: &[[f32; 2]], sections: &[TrafficSection]) -> Arc<JunctionSurface> {
        let tj = TrafficJunction {
            ways: vec!["in".into(), "out".into()],
            covered_ways: vec![],
            center: [0.0, 0.0, 0.0],
            rim: rim_xz.iter().map(|&[x, z]| [x, 0.0, z]).collect(),
            triangles: vec![],
        };
        let mut pad = JunctionSurface::from_drawn(&tj).expect("valid drawn pad");
        let refs: Vec<&TrafficSection> = sections.iter().collect();
        pad.register_approach_pavement(&refs);
        Arc::new(pad)
    }

    #[test]
    fn right_turn_tightens_fillet_to_keep_wheels_on_drawn_junction_surface() {
        let (dims, timing) = dims_and_timing();
        let lw = dims.city_lane_m;
        let half = lw;
        // Eastbound curb lane (z = +lw/2, curb at z = +lw) turning South (+Z)
        // onto Southbound curb lane (x = -lw/2, curb at x = -lw).
        // SW corner has a tight 1.2 m bevel: nominal 6.0 m fillet puts inner wheel
        // on the sidewalk, whereas a tightened fillet (>= TURN_RADIUS_MIN) clears.
        let h = half as f32;
        let bevel = 1.2f32;
        let rim = [
            [-h, -h],
            [h, -h],
            [h, h],
            [-h, h + bevel],
            [-h - bevel, h],
        ];
        let sections = [
            section_rect("in", [-50.0, 0.0], [-half, 0.0], half),
            section_rect("out", [0.0, half], [0.0, 50.0], half),
        ];
        let pad = drawn_pad(&rim, &sections);

        let build = NetworkBuild {
            tiles: vec![TileKey::of(0.0, 0.0)],
            lanes: vec![
                lane_build("in", "in", lw, vec![[-50.0, lw / 2.0], [0.0, lw / 2.0]], [-50.0, 0.0], [0.0, 0.0]),
                lane_build("out", "out", lw, vec![[-lw / 2.0, 0.0], [-lw / 2.0, 50.0]], [0.0, 0.0], [0.0, 50.0]),
            ],
            lane_junctions: vec![
                (0, [None, Some(Arc::clone(&pad))]),
                (1, [Some(Arc::clone(&pad)), None]),
            ],
            ..Default::default()
        };
        let mut net = Network::new(timing);
        net.add(build);
        let in_lane = &net.lanes[0];
        let out_lane = &net.lanes[1];
        let link = &in_lane.links[0];
        assert_eq!(link.movement, Movement::Right);
        assert!(link.legal && link.drivable);
        let plan = link.plan.as_ref().expect("right turn arc");
        let nominal = geom::corner_fillet(&in_lane.pts, in_lane.length, &out_lane.pts, out_lane.length, f64::INFINITY)
            .expect("nominal fillet");
        assert!(
            !through_bend::turn_wheels_fit(in_lane, out_lane, &nominal, &pad, None),
            "fixture must fail nominal 6.0 m fillet"
        );
        assert!(
            plan.radius < nominal.radius && plan.radius >= crate::consts::TURN_RADIUS_MIN,
            "expected tightened drivable radius < {}, got {}",
            nominal.radius, plan.radius
        );
        assert!(
            through_bend::turn_wheels_fit(in_lane, out_lane, plan, &pad, None),
            "selected right turn must keep sedan wheels strictly on carriageway"
        );
    }

    #[test]
    fn right_turn_prefers_wider_receiving_lane_and_disallows_impossible_acute_curb_cut() {
        let (dims, timing) = dims_and_timing();
        let lw = dims.city_lane_m;

        // Case A: 2-lane southbound receiving road with a tight SW corner.
        // Curb receiving lane (x = -1.5*lw) clips long-bus wheels even at tightest
        // fillet, while the wider interior receiving lane (x = -0.5*lw) clears.
        let in_half = lw;
        let out_half = 2.0 * lw;
        let ih = in_half as f32;
        let oh = out_half as f32;
        let rim_a = [
            [-oh, -ih],
            [oh, -ih],
            [oh, ih],
            [-oh, ih + 1.1],
            [-oh - 1.1, ih],
        ];
        let sections_a = [
            section_rect("in", [-50.0, 0.0], [-out_half, 0.0], in_half),
            section_rect("out", [0.0, in_half], [0.0, 50.0], out_half),
        ];
        let pad_a = drawn_pad(&rim_a, &sections_a);
        let build_a = NetworkBuild {
            tiles: vec![TileKey::of(0.0, 0.0)],
            lanes: vec![
                lane_build("in", "in", lw, vec![[-50.0, lw / 2.0], [0.0, lw / 2.0]], [-50.0, 0.0], [0.0, 0.0]),
                lane_build("out-curb", "out", lw, vec![[-1.5 * lw, 0.0], [-1.5 * lw, 50.0]], [0.0, 0.0], [0.0, 50.0]),
                lane_build("out-inner", "out", lw, vec![[-0.5 * lw, 0.0], [-0.5 * lw, 50.0]], [0.0, 0.0], [0.0, 50.0]),
            ],
            lane_junctions: vec![
                (0, [None, Some(Arc::clone(&pad_a))]),
                (1, [Some(Arc::clone(&pad_a)), None]),
                (2, [Some(Arc::clone(&pad_a)), None]),
            ],
            ..Default::default()
        };
        let mut net_a = Network::new(timing.clone());
        net_a.add(build_a);
        let curb_link = net_a.lanes[0].links.iter().find(|l| l.to == 1).unwrap();
        let inner_link = net_a.lanes[0].links.iter().find(|l| l.to == 2).unwrap();
        assert!(!curb_link.legal, "curb-cutting receiving lane should be disallowed when interior sibling clears");
        assert!(inner_link.legal, "wider receiving lane must remain legal");

        // Case B: impossible tight corner with zero curb return where even a sedan's
        // wheels climb the sidewalk at TURN_RADIUS_MIN, while a legal Through exit exists.
        let rim_b = [[-ih, -ih], [ih, -ih], [ih, ih], [-ih, ih]];
        let sections_b = [
            section_rect("in", [-50.0, 0.0], [-in_half, 0.0], in_half),
            section_rect("thru", [in_half, 0.0], [50.0, 0.0], in_half),
            section_rect("out", [0.0, in_half], [0.0, 50.0], in_half),
        ];
        let pad_b = drawn_pad(&rim_b, &sections_b);
        let build_b = NetworkBuild {
            tiles: vec![TileKey::of(0.0, 0.0)],
            lanes: vec![
                lane_build("in", "in", lw, vec![[-50.0, lw / 2.0], [0.0, lw / 2.0]], [-50.0, 0.0], [0.0, 0.0]),
                lane_build("thru", "thru", lw, vec![[0.0, lw / 2.0], [50.0, lw / 2.0]], [0.0, 0.0], [50.0, 0.0]),
                lane_build("out", "out", lw, vec![[-lw / 2.0, 0.0], [-lw / 2.0, 50.0]], [0.0, 0.0], [0.0, 50.0]),
            ],
            lane_junctions: vec![
                (0, [None, Some(Arc::clone(&pad_b))]),
                (1, [Some(Arc::clone(&pad_b)), None]),
                (2, [Some(Arc::clone(&pad_b)), None]),
            ],
            ..Default::default()
        };
        let mut net_b = Network::new(timing);
        net_b.add(build_b);
        let thru_link = net_b.lanes[0].links.iter().find(|l| l.movement == Movement::Through).unwrap();
        let right_link = net_b.lanes[0].links.iter().find(|l| l.movement == Movement::Right).unwrap();
        assert!(thru_link.legal);
        assert!(
            !right_link.legal,
            "impossible sidewalk-climbing right turn must be disallowed when a legal Through exit exists"
        );
    }

    #[test]
    fn rebuild_conflicts_marks_turning_tail_swing_without_blocking_parallel_straight_lanes() {
        let (dims, timing) = dims_and_timing();
        let lw = dims.city_lane_m;
        // 2-lane eastbound approach (z = -lw/2 and z = +lw/2) meeting a 2-lane
        // eastbound continuation and a southbound right-turn exit.
        let build = NetworkBuild {
            tiles: vec![TileKey::of(0.0, 0.0)],
            lanes: vec![
                lane_build("in-1", "in", lw, vec![[-50.0, -lw / 2.0], [0.0, -lw / 2.0]], [-50.0, 0.0], [0.0, 0.0]),
                lane_build("in-2", "in", lw, vec![[-50.0, lw / 2.0], [0.0, lw / 2.0]], [-50.0, 0.0], [0.0, 0.0]),
                lane_build("thru-1", "thru", lw, vec![[0.0, -lw / 2.0], [50.0, -lw / 2.0]], [0.0, 0.0], [50.0, 0.0]),
                lane_build("thru-2", "thru", lw, vec![[0.0, lw / 2.0], [50.0, lw / 2.0]], [0.0, 0.0], [50.0, 0.0]),
                lane_build("right", "right", lw, vec![[-lw / 2.0, 0.0], [-lw / 2.0, 50.0]], [0.0, 0.0], [0.0, 50.0]),
            ],
            ..Default::default()
        };
        let mut net = Network::new(timing);
        net.add(build);
        let node = net.lanes[0].end_node;
        let thru_1 = net.lanes[0].links.iter().position(|l| l.to == 2).unwrap() as u16;
        let thru_2 = net.lanes[1].links.iter().position(|l| l.to == 3).unwrap() as u16;
        let right_2 = net.lanes[1].links.iter().position(|l| l.to == 4).unwrap() as u16;
        let m_thru_1 = net.movement_index(node, 0, thru_1).unwrap();
        let m_thru_2 = net.movement_index(node, 1, thru_2).unwrap();
        let m_right_2 = net.movement_index(node, 1, right_2).unwrap();

        assert!(
            !net.movements_conflict(node, m_thru_1, m_thru_2),
            "parallel straight through lanes spaced by {lw} m must not falsely conflict"
        );
        assert!(
            net.movements_conflict(node, m_thru_1, m_right_2),
            "adjacent curb right turn whose tail swings across the straight corridor must conflict"
        );
    }
}
