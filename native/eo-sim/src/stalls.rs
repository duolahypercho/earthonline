//! Dynamic parking stall registry (`StallRegistry`) driven strictly by
//! California street standards (`eo_data::standards::CaStandards` / `Standards`).
//!
//! Legal curb bays can be ingested directly from `eo-props::parking` at runtime
//! (`StallRegistry::ingest_stalls`), or synthesized cleanly along at-grade
//! network edges (`StallRegistry::synthesize_from_network`) while enforcing
//! statutory setbacks (20 ft crosswalk daylighting, 30 ft signalized approach,
//! 15 ft fire hydrant clearance, desirable parallel stall pitch & width, and
//! SF off-street stall dimensions).
//!
//! Live resident vehicles reserve, occupy, and release stalls deterministically;
//! `StallRegistry::claimed_stall_ids` lets static `eo-props` parked cars skip
//! every claimed stall so live and static cars never overlap.

use anyhow::Result;
use std::collections::{HashMap, HashSet};

use eo_data::{CaStandards, groundscale};

use crate::geom::{self, P2};
use crate::network::{ControlKind, FootwayId, LaneId, NONE, Network};
use crate::output::STALL_NONE;
use crate::routing::{nearest_footway, nearest_lane};
use crate::standards::Standards;

pub type StallId = u64;

/// Spatial hash cell edge for stall queries, metres.
const STALL_CELL_M: f64 = 32.0;

/// Every parking dimension and statutory setback read through `CaStandards` / `Standards`.
/// Zero literal street dimensions exist in this module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParkingDims {
    /// Parallel parking stall width (`parking-stall-desirable-size.width`, 8 ft).
    pub curb_width_m: f64,
    /// Desirable parallel parking stall length (`parking-stall-desirable-size.length`, 24 ft).
    pub curb_length_m: f64,
    /// Minimum parallel parking stall length (`parking-stall-desirable-size.minLength`, 20 ft).
    pub curb_min_length_m: f64,
    /// End-stall length (`parking-space-marking-layout.endStall`, 20 ft).
    pub end_stall_length_m: f64,
    /// Maximum wheel-to-curb distance (`parking-curb-distance`, 18 in).
    pub curb_distance_m: f64,
    /// Fire hydrant no-parking clearance (`no-parking-fire-hydrant`, 15 ft).
    pub hydrant_clearance_m: f64,
    /// Crosswalk approach daylighting (`no-parking-crosswalk-daylighting.approachSide`, 20 ft).
    pub crosswalk_daylighting_m: f64,
    /// Signalized approach clearance (`no-parking-signalized-approach.nearSide`, 30 ft).
    pub signal_approach_m: f64,
    /// Driveway apron clearance (`no-parking-driveway`).
    pub driveway_clearance_m: f64,
    /// Off-street standard stall width (`parking-stall-off-street-sf.width`, 8 ft).
    pub off_street_width_m: f64,
    /// Off-street standard stall length (`parking-stall-off-street-sf.length`, 18 ft).
    pub off_street_length_m: f64,
}

impl ParkingDims {
    /// Read every parking clearance from `eo_data::CaStandards`.
    pub fn from_ca_standards(s: &CaStandards) -> Result<Self> {
        Ok(Self {
            curb_width_m: s.metric_key("parking-stall-desirable-size", "width")?,
            curb_length_m: s.metric_key("parking-stall-desirable-size", "length")?,
            curb_min_length_m: s.metric_key("parking-stall-desirable-size", "minLength")?,
            end_stall_length_m: s.metric_key("parking-space-marking-layout", "endStall")?,
            curb_distance_m: s.metric("parking-curb-distance")?,
            hydrant_clearance_m: s.metric("no-parking-fire-hydrant")?,
            crosswalk_daylighting_m: s.metric_key("no-parking-crosswalk-daylighting", "approachSide")?,
            signal_approach_m: s.metric_key("no-parking-signalized-approach", "nearSide")?,
            driveway_clearance_m: s.metric("no-parking-driveway")?,
            off_street_width_m: s.metric_key("parking-stall-off-street-sf", "width")?,
            off_street_length_m: s.metric_key("parking-stall-off-street-sf", "length")?,
        })
    }

    /// Read every parking clearance from `eo_sim::standards::Standards`.
    pub fn from_standards(s: &Standards) -> Result<Self> {
        Ok(Self {
            curb_width_m: s.metric_key("parking-stall-desirable-size", "width")?,
            curb_length_m: s.metric_key("parking-stall-desirable-size", "length")?,
            curb_min_length_m: s.metric_key("parking-stall-desirable-size", "minLength")?,
            end_stall_length_m: s.metric_key("parking-space-marking-layout", "endStall")?,
            curb_distance_m: s.metric("parking-curb-distance")?,
            hydrant_clearance_m: s.metric("no-parking-fire-hydrant")?,
            crosswalk_daylighting_m: s.metric_key("no-parking-crosswalk-daylighting", "approachSide")?,
            signal_approach_m: s.metric_key("no-parking-signalized-approach", "nearSide")?,
            driveway_clearance_m: s.metric("no-parking-driveway")?,
            off_street_width_m: s.metric_key("parking-stall-off-street-sf", "width")?,
            off_street_length_m: s.metric_key("parking-stall-off-street-sf", "length")?,
        })
    }

    /// Bundled California street standards table (never fails unless the checked-in table is corrupt).
    pub fn bundled() -> Result<Self> {
        let ca = CaStandards::bundled()?;
        Self::from_ca_standards(&ca)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StallKind {
    CurbParallel,
    OffStreetLot,
    GarageBay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallStatus {
    Free,
    Reserved { citizen_id: u32, vehicle_id: u32 },
    Occupied { citizen_id: u32, vehicle_id: u32 },
}

/// External stall descriptor fed from `eo-props::parking` (or an authored lot).
#[derive(Clone, Debug)]
pub struct StallInput {
    pub stall_id: StallId,
    pub pos: P2,
    /// Heading in `atan2(dx, dz)` radians (nose along travel direction).
    pub heading: f64,
    pub length: f64,
    pub width: f64,
    pub kind: StallKind,
    pub street_key: String,
}

/// One registered parking stall with dynamic ownership state.
#[derive(Clone, Debug)]
pub struct ParkingStall {
    pub id: StallId,
    pub pos: P2,
    pub heading: f64,
    pub length: f64,
    pub width: f64,
    pub lane: LaneId,
    pub lane_arc: f64,
    pub footway: FootwayId,
    pub footway_arc: f64,
    pub kind: StallKind,
    pub street_key: String,
    pub status: StallStatus,
}

impl ParkingStall {
    #[inline]
    pub fn is_free(&self) -> bool {
        self.status == StallStatus::Free
    }

    /// World-space standing point right outside the left-hand driver door.
    pub fn driver_door_stand_point(&self, vehicle_width: f64) -> P2 {
        // Heading `yaw = atan2(fx, fz)`: forward = (sin, cos), vehicle-left = (cos, -sin) in x-east, z-south.
        // Wait: right-handed check in (x east, y up, z south):
        // forward = (sin(yaw), 0, cos(yaw)); up = (0, 1, 0).
        // left = up x forward = (cos(yaw), 0, -sin(yaw))!
        // Check: yaw=0 -> forward=(0,0,+1) (south), left=(+1,0,0) (east) -> driver facing south has left side to east. Correct!
        let (s, c) = self.heading.sin_cos();
        let side_offset = vehicle_width * 0.5 + 0.65;
        let back_offset = -0.15;
        [
            self.pos[0] + c * side_offset + s * back_offset,
            self.pos[1] - s * side_offset + c * back_offset,
        ]
    }
}

/// A local player car already at this pose before residents are generated.
/// The app retains the only durable owner. A weak reference also works for
/// a simulation built asynchronously or rebuilt after regional travel.
#[derive(Debug)]
pub struct ParkedStart {
    pub stall_id: Option<StallId>,
    pub pos: P2,
    pub heading: f64,
    pub length: f64,
    pub width: f64,
}

impl ParkedStart {
    fn blocks(&self, stall: &ParkingStall) -> bool {
        self.stall_id == Some(stall.id) || self.intersects(stall.pos, stall.heading, stall.length, stall.width)
    }

    pub fn intersects(&self, pos: P2, heading: f64, length: f64, width: f64) -> bool {
        geom::obb_penetration(
            (self.pos[0], self.pos[1], self.heading, self.length, self.width),
            (pos[0], pos[1], heading, length, width),
        ) > 0.
    }
}

/// Dynamic registry of curb and off-street parking stalls.
#[derive(Clone, Debug)]
pub struct StallRegistry {
    parked_start: Option<std::sync::Weak<ParkedStart>>,
    pub dims: ParkingDims,
    stalls: Vec<ParkingStall>,
    by_id: HashMap<StallId, usize>,
    cells: HashMap<(i32, i32), Vec<usize>>,
    claimed: HashSet<StallId>,
    ingested_external: bool,
}

impl StallRegistry {
    pub fn new(dims: ParkingDims) -> Self {
        Self {
            dims,
            stalls: Vec::new(),
            by_id: HashMap::new(),
            cells: HashMap::new(),
            parked_start: None,
            claimed: HashSet::new(),
            ingested_external: false,
        }
    }

    #[inline]
    pub fn has_ingested_stalls(&self) -> bool {
        self.ingested_external
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.stalls.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stalls.is_empty()
    }

    #[inline]
    pub fn all(&self) -> &[ParkingStall] {
        &self.stalls
    }

    #[inline]
    pub fn get(&self, id: StallId) -> Option<&ParkingStall> {
        self.by_id.get(&id).map(|&idx| &self.stalls[idx])
    }

    /// Install before owner assignment. Do not remove, renumber or claim
    /// any stall, including those ingested later with a different ID.
    pub fn with_parked_start(mut self, start: Option<std::sync::Weak<ParkedStart>>) -> Self {
        self.parked_start = start;
        self
    }

    fn blocked_by_start(&self, stall: &ParkingStall) -> bool {
        self.parked_start.as_ref().and_then(std::sync::Weak::upgrade)
            .is_some_and(|p| p.blocks(stall))
    }

    /// All currently reserved or occupied stall IDs (passed to `eo-props` so static parked cars skip them).
    #[inline]
    pub fn claimed_stall_ids(&self) -> &HashSet<StallId> {
        &self.claimed
    }

    /// The stall and its owner persist across streaming. Only the local
    /// street handles expire. Departures can project the stall again.
    pub(crate) fn discard_removed_roads(&mut self, net: &Network) {
        for id in &self.claimed {
            let stall = &mut self.stalls[self.by_id[id]];
            if stall.lane != NONE && !net.lanes.get(stall.lane as usize).is_some_and(|l| l.alive) {
                stall.lane = NONE;
                stall.lane_arc = 0.;
            }
            if stall.footway != NONE && !net.footways.get(stall.footway as usize).is_some_and(|f| f.alive) {
                stall.footway = NONE;
                stall.footway_arc = 0.;
            }
        }
    }

    /// Free stalls can outlive the roads that supplied their initial projection.
    /// Validate only a stall being assigned or used for a departure, including
    /// the case where a recycled index is alive in another district.
    pub(crate) fn street_at(&mut self, net: &Network, id: StallId) -> Option<&ParkingStall> {
        let stall = &mut self.stalls[*self.by_id.get(&id)?];
        let pos = stall.pos;
        let near = |pts: &[P2], cum: &[f64], arc: f64| {
            let (x, z, ..) = geom::at_arc(pts, cum, arc);
            geom::hypot(x - pos[0], z - pos[1]) <= 24.
        };
        if !net.lanes.get(stall.lane as usize).is_some_and(|l| {
            l.alive && stall.lane_arc <= l.length && near(&l.pts, &l.cum, stall.lane_arc)
        }) {
            stall.lane = NONE;
            stall.lane_arc = 0.;
        }
        if !net.footways.get(stall.footway as usize).is_some_and(|f| {
            f.alive && stall.footway_arc <= f.length && near(&f.pts, &f.cum, stall.footway_arc)
        }) {
            stall.footway = NONE;
            stall.footway_arc = 0.;
        }
        Some(stall)
    }

    /// Ingest pre-validated legal curb/lot stalls (e.g. from `eo-props::parking`).
    /// Skips duplicates and any candidate whose OBB overlaps an already registered stall.
    pub fn ingest_stalls(&mut self, net: &Network, inputs: &[StallInput]) -> usize {
        let mut added = 0usize;
        for inp in inputs {
            if inp.stall_id == STALL_NONE || self.by_id.contains_key(&inp.stall_id) {
                continue;
            }
            if is_fillmore_geary_no_parking(inp.pos) {
                continue;
            }
            let len = inp.length.max(self.dims.off_street_length_m.min(self.dims.curb_min_length_m));
            let wid = inp.width.max(self.dims.curb_width_m * 0.8);
            if self.overlaps_any(inp.pos, inp.heading, len, wid) {
                continue;
            }
            let lane_snap = nearest_lane(net, inp.pos, 24.0, 4.5, 1.9);
            let foot_snap = nearest_footway(net, inp.pos, 24.0);
            let (lane, lane_arc) = lane_snap.map_or((NONE, 0.0), |lp| (lp.lane, lp.arc));
            let (footway, footway_arc) = foot_snap.map_or((NONE, 0.0), |fp| (fp.footway, fp.arc));
            self.insert_checked(ParkingStall {
                id: inp.stall_id,
                pos: inp.pos,
                heading: inp.heading,
                length: len,
                width: wid,
                lane,
                lane_arc,
                footway,
                footway_arc,
                kind: inp.kind,
                street_key: inp.street_key.clone(),
                status: StallStatus::Free,
            });
            added += 1;
        }
        if added > 0 {
            self.ingested_external = true;
        }
        added
    }

    /// Synthesize legal parallel curb stalls along parkable at-grade lanes in `net`,
    /// enforcing `CaStandards` daylighting, signal approach, and hydrant clearances.
    pub fn synthesize_from_network(&mut self, net: &Network, hydrants: &[P2]) -> usize {
        let gs = groundscale::scale();
        let stall_len = self.dims.curb_length_m;
        let stall_wid = self.dims.curb_width_m;
        let pitch = stall_len * gs.max(1.0);
        let daylight = self.dims.crosswalk_daylighting_m;
        let signal_clear = self.dims.signal_approach_m;
        let hydrant_clear = self.dims.hydrant_clearance_m;
        let curb_gap = self.dims.curb_distance_m * 0.5;

        let mut lane_ids: Vec<LaneId> = net.alive_lanes().collect();
        lane_ids.sort_unstable();

        let mut added = 0usize;
        for lid in lane_ids {
            let lane = &net.lanes[lid as usize];
            if lane.level != 0
                || !is_parkable_highway(&lane.highway)
                || matches!(lane.role, geom::LaneRole::BusOnly | geom::LaneRole::BikeOnly)
            {
                continue;
            }
            let start_clear = daylight;
            let end_clear = match lane.control {
                ControlKind::Signal { .. } => signal_clear.max(daylight),
                _ => daylight,
            };
            let usable = lane.length - start_clear - end_clear;
            if usable < stall_len {
                continue;
            }
            // Place stalls centered along the right-hand curb (offset to the right of lane direction).
            // In x-east, z-south: forward = (dx, dz), right = (-dz, dx).
            // Verify: yaw=0 -> forward=(0,+1) south, right=(-1,0) west. Correct!
            let lateral = lane.width * 0.5 + stall_wid * 0.5 + curb_gap;
            let count = (usable / pitch).floor() as usize;
            for k in 0..count {
                let arc = start_clear + stall_len * 0.5 + (k as f64) * pitch;
                if arc + stall_len * 0.5 > lane.length - end_clear {
                    break;
                }
                let (lx, lz, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, arc);
                let pos = [lx - dz * lateral, lz + dx * lateral];
                let heading = dx.atan2(dz);
                if is_fillmore_geary_no_parking(pos) {
                    continue;
                }

                // Statutory fire-hydrant clearance (15 ft).
                if hydrants
                    .iter()
                    .any(|h| geom::hypot(h[0] - pos[0], h[1] - pos[1]) < hydrant_clear + stall_len * 0.5)
                {
                    continue;
                }
                if self.overlaps_any(pos, heading, stall_len, stall_wid) {
                    continue;
                }
                // Do not sit on another lane's active carriageway.
                if self.blocks_other_lane(net, lid, pos, stall_wid * 0.45) {
                    continue;
                }
                let stall_id = hash_stall_id(&lane.key, k as u32);
                if stall_id == STALL_NONE || self.by_id.contains_key(&stall_id) {
                    continue;
                }
                let foot_snap = nearest_footway(net, pos, 14.0);
                let (footway, footway_arc) = foot_snap.map_or((NONE, 0.0), |fp| (fp.footway, fp.arc));
                self.insert_checked(ParkingStall {
                    id: stall_id,
                    pos,
                    heading,
                    length: stall_len,
                    width: stall_wid,
                    lane: lid,
                    lane_arc: arc,
                    footway,
                    footway_arc,
                    kind: StallKind::CurbParallel,
                    street_key: lane.key.clone(),
                    status: StallStatus::Free,
                });
                added += 1;
            }
        }
        added
    }

    /// Synthesize an off-street parking bay grid (e.g. beside the flagship supermarket)
    /// using SF off-street stall standards (`parking-stall-off-street-sf`).
    pub fn synthesize_off_street_lot(
        &mut self,
        net: &Network,
        lot_key: &str,
        origin: P2,
        heading: f64,
        cols: usize,
        rows: usize,
    ) -> usize {
        let w = self.dims.off_street_width_m;
        let l = self.dims.off_street_length_m;
        let aisle = l; // 18 ft circulation aisle between double-loaded rows
        let (s, c) = heading.sin_cos();
        let mut added = 0usize;
        let mut ord = 0u32;
        for r in 0..rows {
            let row_offset = (r as f64) * (l + aisle);
            for col in 0..cols {
                let col_offset = (col as f64) * (w + 0.15);
                let pos = [
                    origin[0] + c * col_offset + s * row_offset,
                    origin[1] - s * col_offset + c * row_offset,
                ];
                ord += 1;
                let stall_id = hash_stall_id(lot_key, ord);
                if stall_id == STALL_NONE || self.by_id.contains_key(&stall_id) || self.overlaps_any(pos, heading, l, w)
                {
                    continue;
                }
                let lane_snap = nearest_lane(net, pos, 40.0, 4.5, 1.9);
                let foot_snap = nearest_footway(net, pos, 40.0);
                let (lane, lane_arc) = lane_snap.map_or((NONE, 0.0), |lp| (lp.lane, lp.arc));
                let (footway, footway_arc) = foot_snap.map_or((NONE, 0.0), |fp| (fp.footway, fp.arc));
                self.insert_checked(ParkingStall {
                    id: stall_id,
                    pos,
                    heading,
                    length: l,
                    width: w,
                    lane,
                    lane_arc,
                    footway,
                    footway_arc,
                    kind: StallKind::OffStreetLot,
                    street_key: lot_key.to_string(),
                    status: StallStatus::Free,
                });
                added += 1;
            }
        }
        added
    }

    /// Find the nearest free stall within `max_radius` metres of `pos` fitting `min_length`.
    /// Deterministic: ties break by ascending `StallId`.
    pub fn find_nearest_free(&self, pos: P2, max_radius: f64, min_length: f64) -> Option<StallId> {
        self.find_nearest_free_where(pos, max_radius, min_length, |_| true)
    }

    /// Find the nearest free stall within `max_radius` metres of `pos` fitting `min_length`
    /// that also satisfies `pred`. Deterministic: ties break by ascending `StallId`.
    pub fn find_nearest_free_where<F: Fn(&ParkingStall) -> bool>(
        &self,
        pos: P2,
        max_radius: f64,
        min_length: f64,
        pred: F,
    ) -> Option<StallId> {
        let start = self.parked_start.as_ref().and_then(std::sync::Weak::upgrade);
        let r2 = if max_radius.is_finite() { max_radius * max_radius } else { f64::INFINITY };
        let (gx0, gz0) = stall_cell(pos[0] - max_radius, pos[1] - max_radius);
        let (gx1, gz1) = stall_cell(pos[0] + max_radius, pos[1] + max_radius);
        let mut best: Option<(f64, StallId)> = None;

        if max_radius.is_finite() && (gx1 - gx0 + 1) * (gz1 - gz0 + 1) <= 256 {
            for gx in gx0..=gx1 {
                for gz in gz0..=gz1 {
                    let Some(list) = self.cells.get(&(gx, gz)) else { continue };
                    for &idx in list {
                        let st = &self.stalls[idx];
                        if !st.is_free() || st.length + 0.25 < min_length || start.as_ref().is_some_and(|p| p.blocks(st)) || !pred(st) {
                            continue;
                        }
                        let d2 = (st.pos[0] - pos[0]).powi(2) + (st.pos[1] - pos[1]).powi(2);
                        if d2 <= r2 && best.is_none_or(|(bd, bi)| d2 < bd - 1e-9 || ((d2 - bd).abs() <= 1e-9 && st.id < bi)) {
                            best = Some((d2, st.id));
                        }
                    }
                }
            }
        } else {
            for st in &self.stalls {
                if !st.is_free() || st.length + 0.25 < min_length || start.as_ref().is_some_and(|p| p.blocks(st)) || !pred(st) {
                    continue;
                }
                let d2 = (st.pos[0] - pos[0]).powi(2) + (st.pos[1] - pos[1]).powi(2);
                if d2 <= r2 && best.is_none_or(|(bd, bi)| d2 < bd - 1e-9 || ((d2 - bd).abs() <= 1e-9 && st.id < bi)) {
                    best = Some((d2, st.id));
                }
            }
        }
        best.map(|(_, id)| id)
    }

    /// Reserve a free stall for an approaching resident vehicle.
    pub fn reserve(&mut self, stall_id: StallId, citizen_id: u32, vehicle_id: u32) -> bool {
        let Some(&idx) = self.by_id.get(&stall_id) else { return false };
        if self.stalls[idx].is_free() && self.blocked_by_start(&self.stalls[idx]) { return false; }
        let st = &mut self.stalls[idx];
        match st.status {
            StallStatus::Free => {
                st.status = StallStatus::Reserved { citizen_id, vehicle_id };
                self.claimed.insert(stall_id);
                true
            }
            StallStatus::Reserved { citizen_id: c, .. } if c == citizen_id => {
                st.status = StallStatus::Reserved { citizen_id, vehicle_id };
                true
            }
            _ => false,
        }
    }

    /// Mark a free or citizen-reserved stall as physically occupied by the parked vehicle.
    pub fn occupy(&mut self, stall_id: StallId, citizen_id: u32, vehicle_id: u32) -> bool {
        let Some(&idx) = self.by_id.get(&stall_id) else { return false };
        if self.stalls[idx].is_free() && self.blocked_by_start(&self.stalls[idx]) { return false; }
        let st = &mut self.stalls[idx];
        match st.status {
            StallStatus::Free => {
                st.status = StallStatus::Occupied { citizen_id, vehicle_id };
                self.claimed.insert(stall_id);
                true
            }
            StallStatus::Reserved { citizen_id: c, .. } | StallStatus::Occupied { citizen_id: c, .. }
                if c == citizen_id =>
            {
                st.status = StallStatus::Occupied { citizen_id, vehicle_id };
                self.claimed.insert(stall_id);
                true
            }
            _ => false,
        }
    }

    /// Release a stall previously reserved or occupied by `citizen_id`.
    pub fn release(&mut self, stall_id: StallId, citizen_id: u32) -> bool {
        let Some(&idx) = self.by_id.get(&stall_id) else { return false };
        let st = &mut self.stalls[idx];
        match st.status {
            StallStatus::Reserved { citizen_id: c, .. } | StallStatus::Occupied { citizen_id: c, .. }
                if c == citizen_id =>
            {
                st.status = StallStatus::Free;
                self.claimed.remove(&stall_id);
                true
            }
            _ => false,
        }
    }

    /// Check that no two registered stalls have overlapping footprints.
    pub fn has_no_overlaps(&self) -> bool {
        for (i, a) in self.stalls.iter().enumerate() {
            let (gx, gz) = stall_cell(a.pos[0], a.pos[1]);
            for dx in -1..=1 {
                for dz in -1..=1 {
                    let Some(list) = self.cells.get(&(gx + dx, gz + dz)) else { continue };
                    for &j in list {
                        if j <= i {
                            continue;
                        }
                        let b = &self.stalls[j];
                        if geom::obb_penetration(
                            (a.pos[0], a.pos[1], a.heading, a.length, a.width),
                            (b.pos[0], b.pos[1], b.heading, b.length, b.width),
                        ) > 1e-3
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn insert_checked(&mut self, stall: ParkingStall) {
        let idx = self.stalls.len();
        self.by_id.insert(stall.id, idx);
        self.cells.entry(stall_cell(stall.pos[0], stall.pos[1])).or_default().push(idx);
        self.stalls.push(stall);
    }

    fn overlaps_any(&self, pos: P2, heading: f64, len: f64, wid: f64) -> bool {
        let (gx, gz) = stall_cell(pos[0], pos[1]);
        for dx in -1..=1 {
            for dz in -1..=1 {
                let Some(list) = self.cells.get(&(gx + dx, gz + dz)) else { continue };
                for &idx in list {
                    let o = &self.stalls[idx];
                    let reach = (len.hypot(wid) + o.length.hypot(o.width)) * 0.5 + 0.1;
                    if geom::hypot(o.pos[0] - pos[0], o.pos[1] - pos[1]) > reach {
                        continue;
                    }
                    if geom::obb_penetration(
                        (pos[0], pos[1], heading, len + 0.05, wid + 0.05),
                        (o.pos[0], o.pos[1], o.heading, o.length, o.width),
                    ) > 0.0
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn blocks_other_lane(&self, net: &Network, own_lane: LaneId, pos: P2, half_wid: f64) -> bool {
        for tile in net.tiles_near(pos[0], pos[1], 16.0) {
            for &lid in &tile.lanes {
                if lid == own_lane {
                    continue;
                }
                let l = &net.lanes[lid as usize];
                if !l.alive || l.level != 0 {
                    continue;
                }
                if geom::dist_to_polyline(&l.pts, pos[0], pos[1]) < l.width * 0.5 + half_wid {
                    return true;
                }
            }
        }
        false
    }
}

#[inline]
fn stall_cell(x: f64, z: f64) -> (i32, i32) {
    ((x / STALL_CELL_M).floor() as i32, (z / STALL_CELL_M).floor() as i32)
}

fn is_parkable_highway(hw: &str) -> bool {
    matches!(
        hw,
        "residential"
            | "tertiary"
            | "tertiary_link"
            | "secondary"
            | "secondary_link"
            | "primary"
            | "primary_link"
            | "unclassified"
            | "living_street"
            | "service"
    )
}

pub(crate) fn fillmore_geary_detail_enabled() -> bool {
    static CLI_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CLI_ON.get_or_init(|| {
        let mut on = true;
        if let Ok(v) = std::env::var("EO_FILLMORE_GEARY_DETAIL") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => on = true,
                "0" | "false" | "off" | "no" => on = false,
                _ => {}
            }
        }
        for arg in std::env::args() {
            if arg == "--no-fillmore-geary-detail" {
                on = false;
            } else if arg == "--fillmore-geary-detail" {
                on = true;
            }
        }
        on
    })
}

/// Convert drawn world `(x, z)` metres into surveyed 1:1 Fillmore–Geary corridor local `(lx, lz)`
/// (`+X = East along Geary`, `+Z = South along Fillmore`, origin at Fillmore Bridge center).
/// Returns `None` outside the expanded Steiner–Webster AABB for O(1) city-wide fast reject.
#[inline]
pub(crate) fn fillmore_geary_local_xz(pos: P2) -> Option<(f64, f64)> {
    let inv_s = 1.0 / groundscale::scale().max(1e-6);
    let rx = pos[0] * inv_s;
    let rz = pos[1] * inv_s;
    // Expanded AABB covering Steiner St (`lx = -147`, `lz ∈ [-62, +62]`) through Webster St (`lx = +158`).
    if !(-1375.0..=-1010.0).contains(&rx) || !(-800.0..=-610.0).contains(&rz) {
        return None;
    }
    const S_END: [f64; 2] = [-1188.4, -687.5];
    const N_END: [f64; 2] = [-1193.7, -721.3];
    let ox = 0.5 * (S_END[0] + N_END[0]);
    let oz = 0.5 * (S_END[1] + N_END[1]);
    let sx = S_END[0] - N_END[0];
    let sz = S_END[1] - N_END[1];
    let span = sx.hypot(sz).max(1.0);
    let (vx, vz) = (sx / span, sz / span);
    let (ux, uz) = (vz, -vx);
    let (dx, dz) = (rx - ox, rz - oz);
    Some((dx * ux + dz * uz, dx * vx + dz * vz))
}

/// True when a lane polyline `pts` lies inside the NE or NW Geary North-curb `38/38R`
/// terracotta-red transit-only bus lane (`lx ∈ [-136, +135], lz ∈ [-20.5, -17.0]`, aligned E-W
/// along Geary Blvd). Strictly restricted to `KIND_BUS` when Fillmore–Geary detail is active.
pub(crate) fn is_fillmore_geary_north_red_bus_lane(pts: &[P2]) -> bool {
    if !fillmore_geary_detail_enabled() || pts.len() < 2 {
        return false;
    }
    let Some((lx0, lz0)) = fillmore_geary_local_xz(pts[0]) else {
        return false;
    };
    let Some((lx1, lz1)) = fillmore_geary_local_xz(*pts.last().unwrap()) else {
        return false;
    };
    let dlx = lx1 - lx0;
    let dlz = lz1 - lz0;
    let len = dlx.hypot(dlz);
    if len <= 1e-3 || (dlx.abs() / len) < 0.90 {
        return false;
    }
    let mut sx = 0.0;
    let mut sz = 0.0;
    let mut count = 0usize;
    for &p in pts {
        if let Some((lx, lz)) = fillmore_geary_local_xz(p) {
            sx += lx;
            sz += lz;
            count += 1;
        }
    }
    if count == 0 {
        return false;
    }
    let mid_lx = sx / count as f64;
    let mid_lz = sz / count as f64;
    (-136.0..=135.0).contains(&mid_lx) && (-20.5..=-17.0).contains(&mid_lz)
}

/// True when drawn world coordinate `pos` falls inside a surveyed Fillmore–Geary
/// no-parking zone across the Steiner–Fillmore–Webster corridor:
/// - The depressed Geary Blvd expressway trench, slim retaining walls, and Fillmore Bridge
///   (`|lz| <= 13.5 m`);
/// - The North Geary Rapid `38/38R` terracotta-red transit-only bus lane (`NO PARKING — TOW AWAY`,
///   `lx ∈ [-136.0, +135.0], lz ∈ [-22.5, -13.5]`);
/// - The SE Geary Rapid `38/38R` eastbound bus stop red zone & SE crosswalk (`lx ∈ [+6.4, +61.0], lz ∈ [+13.5, +23.5]`);
/// - The SW Fillmore×Geary crosswalk (`lx ∈ [-16.0, -7.4]`) plus a clean `>= 6.0 m` statutory
///   daylighting buffer (`lx ∈ [-22.0, -7.4], lz ∈ [+13.5, +23.5]`);
/// - Steiner St's green Class II bike lane & bike boxes (`lx ∈ [-153.5, -140.0], lz ∈ [-62.0, +62.0]`).
/// Legal metered curb stalls along SW Geary (The Fillmore `lx <= -22.5 m`) and SE Geary (Webster Tower
/// & Terrace, `lx >= +62 m`) remain permitted.
/// Honors `--no-fillmore-geary-detail` / `EO_FILLMORE_GEARY_DETAIL=0`.
pub fn is_fillmore_geary_no_parking(pos: P2) -> bool {
    if !fillmore_geary_detail_enabled() {
        return false;
    }
    let Some((lx, lz)) = fillmore_geary_local_xz(pos) else {
        return false;
    };
    // 0. Steiner St green Class II bike lanes & intersection bike boxes (`lx ∈ [-153.5, -140.0]`).
    if (-153.5..=-140.0).contains(&lx) && (-62.0..=62.0).contains(&lz) {
        return true;
    }
    if !(-136.0..=135.0).contains(&lx) {
        return false;
    }
    // 1. Sunken Geary expressway trench, slim retaining walls, and Fillmore Bridge deck.
    if lz.abs() <= 13.5 {
        return true;
    }
    // 2. North Geary Rapid terracotta-red bus lane (NO PARKING — TOW AWAY).
    if (-22.5..=-13.5).contains(&lz) {
        return true;
    }
    // 3. SW Fillmore×Geary crosswalk (`[-16.0, -7.4]`) + `>= 6.0 m` daylighting buffer (`[-22.0, -7.4]`).
    if (-22.0..=-7.4).contains(&lx) && (13.5..=23.5).contains(&lz) {
        return true;
    }
    // 4. SE Fillmore×Geary crosswalk & SE Geary Rapid 38/38R eastbound bus stop red zone.
    if (6.4..=61.0).contains(&lx) && (13.5..=23.5).contains(&lz) {
        return true;
    }
    false
}

/// Deterministic 64-bit FNV-1a stall ID from `(street_key, ordinal)`.
pub fn hash_stall_id(street_key: &str, ordinal: u32) -> StallId {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in street_key.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for b in ordinal.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == STALL_NONE { h ^ 1 } else { h }
}

#[cfg(test)]
mod fillmore_geary_stall_tests {
    use super::*;
    use crate::standards::{SignalTiming, Standards};

    fn world_fg(lx: f64, lz: f64) -> P2 {
        const S_END: [f64; 2] = [-1188.4, -687.5];
        const N_END: [f64; 2] = [-1193.7, -721.3];
        let ox = 0.5 * (S_END[0] + N_END[0]);
        let oz = 0.5 * (S_END[1] + N_END[1]);
        let sx = S_END[0] - N_END[0];
        let sz = S_END[1] - N_END[1];
        let span = sx.hypot(sz);
        let (vx, vz) = (sx / span, sz / span);
        let (ux, uz) = (vz, -vx);
        groundscale::plan([ox + ux * lx + vx * lz, oz + uz * lx + vz * lz])
    }

    #[test]
    fn starter_original_without_stall_id_blocks_later_occupant() {
        let net = Network::new(SignalTiming::from_standards(
            &Standards::load(&eo_data::DataPaths::discover().unwrap()).unwrap(),
        ).unwrap());
        let start = std::sync::Arc::new(ParkedStart {
            stall_id: None, pos: [1413.76,-1018.60], heading: 0., length: 4.85, width: 1.84,
        });
        let mut reg = StallRegistry::new(ParkingDims::bundled().unwrap())
            .with_parked_start(Some(std::sync::Arc::downgrade(&start)));
        let stall = StallInput { stall_id: 42, pos: [1413.76,-1018.60], heading: 0.,
            length: 6., width: 2.4, kind: StallKind::CurbParallel, street_key: "3rd".into() };
        assert_eq!(reg.ingest_stalls(&net,&[stall]),1);
        assert!(reg.find_nearest_free(start.pos,5.,4.).is_none());
        assert!(!reg.reserve(42,1,2));
        assert!(!reg.occupy(42,1,2));
        let at = start.pos;
        drop(start);
        assert_eq!(reg.find_nearest_free(at,5.,4.),Some(42));
        assert!(reg.occupy(42,1,2));
    }

    #[test]
    fn starter_parking_excludes_later_overlapping_stall_until_owner_leaves() {
        let net = Network::new(SignalTiming::from_standards(
            &Standards::load(&eo_data::DataPaths::discover().unwrap()).unwrap(),
        ).unwrap());
        let start = std::sync::Arc::new(ParkedStart {
            stall_id: Some(43), pos: [1413.76, -1018.60], heading: -2.8916321710600306, length: 4.85, width: 1.84,
        });
        let mut reg = StallRegistry::new(ParkingDims::bundled().unwrap())
            .with_parked_start(Some(std::sync::Arc::downgrade(&start)));
        let input = |id, x| StallInput { stall_id: id, pos: [x,-1018.6], heading: 0.,
            length: 6., width: 2.4, kind: StallKind::CurbParallel, street_key: "3rd".into() };
        assert_eq!(reg.ingest_stalls(&net, &[input(41, 1425.)]), 1);
        assert_eq!(reg.ingest_stalls(&net, &[input(42, 1414.)]), 1);
        // Also exclude a late duplicate ID projected at a different position.
        assert_eq!(reg.ingest_stalls(&net, &[input(43, 1440.)]), 1);
        assert_eq!(reg.len(), 3);
        assert!(!reg.reserve(43, 1, 2));
        for radius in [25., f64::INFINITY] {
            assert_eq!(reg.find_nearest_free(start.pos, radius, 4.), Some(41));
        }
        assert!(!reg.reserve(42, 1, 2));
        assert!(!reg.occupy(42, 1, 2));
        assert!(reg.claimed_stall_ids().is_empty());
        assert!(reg.occupy(41, 8, 9));
        let origin = start.pos;
        drop(start);
        assert_eq!(reg.find_nearest_free(origin, 25., 4.), Some(42));
        assert!(reg.reserve(42, 1, 2));
        assert!(reg.occupy(42, 1, 2));
        assert!(reg.claimed_stall_ids().contains(&41));
        assert_eq!(reg.find_nearest_free([1440.,-1018.6], 2., 4.), Some(43));
        assert_eq!(reg.claimed_stall_ids().len(), 2);
    }

    #[test]
    fn stall_registry_excludes_north_geary_bus_lane_and_trench_but_keeps_legal_south_stalls() {
        let dims = ParkingDims::bundled().expect("bundled parking dims");
        let standards = Standards::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let net = Network::new(SignalTiming::from_standards(&standards).unwrap());
        let mut reg = StallRegistry::new(dims);

        let inputs = vec![
            // Forbidden: sunken Geary WB & EB trench
            StallInput { stall_id: 1, pos: world_fg(-40.0, -6.0), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-wb-trench".into() },
            StallInput { stall_id: 2, pos: world_fg(35.0, 7.0), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-eb-trench".into() },
            // Forbidden: North Geary Rapid terracotta-red 38/38R bus lane (NW & NE)
            StallInput { stall_id: 3, pos: world_fg(-60.0, -19.2), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-nw-bus".into() },
            StallInput { stall_id: 4, pos: world_fg(55.0, -19.2), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-ne-bus".into() },
            // Forbidden: SE Geary Rapid 38/38R bus stop red zone
            StallInput { stall_id: 5, pos: world_fg(42.0, 19.5), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-se-bus-stop".into() },
            // Forbidden: Steiner St green Class II bike lane (West side by Bay Wheels & East side)
            StallInput { stall_id: 6, pos: world_fg(-151.5, 36.0), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "steiner-sw-bike".into() },
            StallInput { stall_id: 7, pos: world_fg(-142.0, -34.0), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "steiner-ne-bike".into() },
            // Forbidden: SW Fillmore×Geary crosswalk (`[-16.0, -7.4]`) & `>= 6.0 m` daylighting buffer (`[-22.0, -16.0]`)
            StallInput { stall_id: 8, pos: world_fg(-12.0, 20.0), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-sw-crosswalk".into() },
            StallInput { stall_id: 9, pos: world_fg(-19.5, 20.4), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-sw-daylight".into() },
            // Permitted: SW Geary metered stalls outside The Fillmore (Yellow loading) & SW block
            StallInput { stall_id: 10, pos: world_fg(-28.0, 20.4), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-sw-fillmore".into() },
            StallInput { stall_id: 11, pos: world_fg(-85.0, 20.4), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-sw-green".into() },
            // Permitted: SE Geary general metered stalls outside Webster Tower & Terrace
            StallInput { stall_id: 12, pos: world_fg(84.0, 20.4), heading: 0.0, length: 6.0, width: 2.4, kind: StallKind::CurbParallel, street_key: "geary-se-webster".into() },
        ];

        let added = reg.ingest_stalls(&net, &inputs);
        assert_eq!(added, 3, "only the 3 legal SW/SE curb stalls should be ingested");
        for forbidden in [1u64, 2, 3, 4, 5, 6, 7, 8, 9] {
            assert!(reg.get(forbidden).is_none(), "forbidden stall {forbidden} must be excluded");
        }
        for legal in [10u64, 11, 12] {
            assert!(reg.get(legal).is_some(), "legal stall {legal} must be retained");
        }
    }
}
